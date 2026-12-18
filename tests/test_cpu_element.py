"""Check CPU SDK requests after the API's actual image preparation."""

import asyncio
import base64
import io
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from openai import APIConnectionError, APIStatusError, APITimeoutError
from PIL import Image
from test_cpu_pipeline import CpuPipeline
from test_cpu_pipeline import resize_sdk  # noqa: F401 - shared fixture
from test_mcp_schema import FakePipeline
from test_mcp_tools import PNG
from test_pipeline_backend import FULL
from test_vllm_client import completion

import ocr_server
from ocrserver.config import Settings
from ocrserver.cpu_backend import completion_options
from ocrserver.element_ocr import TASK_PROMPTS, max_pixels_for_task
from ocrserver.vllm_client import BackendUnavailable, CircuitBreaker, VllmClient


def test_cpu_request_has_no_vllm_extension():
    assert completion_options(1_003_520) == {"max_tokens": 4096}
    with pytest.raises(ValueError):
        completion_options(0)


def sdk(create):
    return SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )


@pytest.mark.parametrize(
    "upstream,expected,ready",
    [
        (400, 502, True),
        (422, 502, True),
        (503, 503, False),
        (None, 503, False),
        ("timeout", 504, True),
    ],
)
async def test_element_failure_does_not_block_unrelated_documents(
    monkeypatch, upstream, expected, ready
):
    calls = []

    async def create(**kwargs):
        calls.append(kwargs)
        request = httpx.Request("POST", "http://model")
        if upstream == "timeout":
            raise APITimeoutError(request=request)
        if upstream is None:
            raise APIConnectionError(request=request)
        response = httpx.Response(upstream, request=request)
        raise APIStatusError("context exhausted", response=response, body=None)

    async def pause_poll(*args):
        await asyncio.Event().wait()

    client_sdk = sdk(create)
    client_sdk.close = AsyncMock()
    monkeypatch.setattr("ocrserver.vllm_client.AsyncOpenAI", lambda **kw: client_sdk)
    monkeypatch.setattr(ocr_server, "_backend_ready", AsyncMock(return_value=True))
    monkeypatch.setattr(ocr_server, "_poll_vllm", pause_poll)
    app = ocr_server.create_app(Settings(cpu_only=True), FakePipeline())
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app), base_url="http://test"
        ) as client,
    ):
        response = await client.post("/ocr", json={"image_base64": PNG, "task": "ocr"})
        assert response.status_code == expected
        assert len(calls) == 1
        assert "context exhausted" not in response.text
        parse = await client.post("/parse", json={"image_base64": PNG})
        assert parse.status_code == (200 if ready else 503)
        health = (await client.get("/health")).json()
        assert health["backend_status"] == ("reachable" if ready else "unreachable")


@pytest.mark.parametrize("error", [APIConnectionError, APITimeoutError])
async def test_failed_cpu_probe_releases_owner_and_slot(error):
    breaker = CircuitBreaker(threshold=1, open_seconds=0)
    breaker.record_connection_error()
    sem = asyncio.Semaphore(1)
    create = AsyncMock(side_effect=error(request=httpx.Request("POST", "http://model")))
    client = VllmClient(Settings(cpu_only=True), sem, breaker, _client=sdk(create))
    expected = APITimeoutError if error is APITimeoutError else BackendUnavailable
    with pytest.raises(expected):
        await client.recognize("image", "ocr", 1)
    create.assert_awaited_once()
    assert not sem.locked()
    assert breaker.state == ("half_open" if error is APITimeoutError else "open")
    owner = breaker.before_request()
    assert owner is not None
    breaker.release_probe(owner)


def test_spotting_grid_tracks_upright_original_after_exif():
    data = io.BytesIO()
    with Image.new("RGB", (1100, 1000), "white") as image:
        image.paste("black", (220, 100, 550, 400))
        exif = Image.Exif()
        exif[274] = 6
        image.save(data, format="PNG", exif=exif)
    encoded, size, original = ocr_server._prepare_element(
        data.getvalue(), "spotting", cpu_only=True
    )
    assert original == (1000, 1100)
    with Image.open(io.BytesIO(base64.b64decode(encoded))) as sent:
        assert size == sent.size
        assert sent.height > sent.width
        assert 1_003_520 < sent.height * sent.width <= max_pixels_for_task("spotting")
        gray = sent.convert("L")
        box = gray.point(lambda v: 255 if v < 128 else 0).getbbox()
        # A clockwise rotation takes x,y to (height-y),x in the upright image.
        mapped = [
            value * upright / actual
            for value, upright, actual in zip(
                box, (1000, 1100) * 2, sent.size * 2, strict=True
            )
        ]
        assert mapped == pytest.approx((600, 220, 900, 550), abs=1)


@pytest.mark.parametrize(
    "text,boxes,invalid",
    [
        ("label [[854,462,1708,924]]", [[854, 462, 1708, 924]], False),
        ("label [[854,462,1709,924]]", [], True),
        ("label [[854,462,1708,925]]", [], True),
        ("label [[854,462,854,924]]", [], True),
        ("label [[0,0,10,10]]", [], True),
        (
            "label<|LOC_0|><|LOC_0|><|LOC_10|><|LOC_0|><|LOC_10|><|LOC_10|><|LOC_0|><|LOC_10|>",
            [],
            True,
        ),
        ("[[854,462,1708,924]]", [], True),
        (
            "[[480,270,640,390]]\nok[[720,420,840,500]]",
            [[720, 420, 840, 500]],
            True,
        ),
        ("label", [], True),
        ("", [], False),
    ],
)
async def test_spotting_reports_sent_grid_and_loss_of_geometry(text, boxes, invalid):
    settings = Settings(cpu_only=True)
    create = AsyncMock(return_value=completion(text, "stop"))
    recognizer = VllmClient(
        settings, asyncio.Semaphore(1), CircuitBreaker(), _client=sdk(create)
    )
    app = ocr_server.create_app(settings, FakePipeline(), recognizer)
    data = io.BytesIO()
    with Image.new("RGB", (1696, 928), "white") as image:
        image.save(data, format="PNG")
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app), base_url="http://test"
    ) as client:
        response = await client.post(
            "/ocr",
            data={"task": "spotting"},
            files={"file": ("sample.png", data.getvalue())},
        )
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["result"] == text
    assert result["boxes"] == boxes
    assert [w["code"] for w in result["warnings"]] == (
        ["spotting_invalid_coordinates"] if invalid else []
    )
    assert result["spotting_input_size"] == [1708, 924]
    assert result["spotting_padding"] == [594, 325]
    create.assert_awaited_once()


@pytest.mark.parametrize("reason", [None, "error"])
async def test_gpu_unknown_finish_never_announces_success(reason):
    settings = Settings()
    create = AsyncMock(return_value=completion("partial", reason))
    recognizer = VllmClient(
        settings, asyncio.Semaphore(1), CircuitBreaker(), _client=sdk(create)
    )
    app = ocr_server.create_app(settings, FakePipeline(), recognizer)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app), base_url="http://test"
    ) as client:
        response = await client.post("/ocr", json={"image_base64": PNG})
    assert response.status_code == 200
    assert response.json()["result"] == "partial"
    assert [w["code"] for w in response.json()["warnings"]] == ["generation_unverified"]
    create.assert_awaited_once()


@pytest.mark.parametrize("task", TASK_PROMPTS)
@pytest.mark.parametrize("reason", ["stop", "length", None])
async def test_element_route_budget_and_finish(task, reason):
    calls = []
    text = "test"
    if task == "spotting":
        text += "".join(
            f"<|LOC_{n}|>" for n in (100, 200, 400, 200, 400, 500, 100, 500)
        )

    async def create(**kwargs):
        calls.append(kwargs)
        return completion(text, reason)

    settings = Settings(cpu_only=True)
    recognizer = VllmClient(
        settings, asyncio.Semaphore(1), CircuitBreaker(), _client=sdk(create)
    )
    app = ocr_server.create_app(settings, FakePipeline(), recognizer)
    data = io.BytesIO()
    with Image.new("RGB", (1100, 1000), "white") as image:
        image.save(data, format="PNG")
    body = {"task": task, "image_base64": base64.b64encode(data.getvalue()).decode()}
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app), base_url="http://test"
    ) as client:
        response = await client.post("/ocr", json=body)
    assert response.status_code == 200, response.text
    (call,) = calls
    assert call["temperature"] == 0 and call["model"] == "PaddleOCR-VL-0.9B"
    assert "extra_body" not in call and "max_completion_tokens" not in call
    assert (
        call["max_tokens"] == 4096 and 0 < call["timeout"] <= settings.request_timeout
    )
    image, prompt = call["messages"][0]["content"]
    assert prompt["text"] == TASK_PROMPTS[task]
    with Image.open(
        io.BytesIO(base64.b64decode(image["image_url"]["url"].split(",")[1]))
    ) as sent:
        assert sent.format == "PNG"
        assert sent.width * sent.height <= max_pixels_for_task(task)
        assert sent.width % 28 == sent.height % 28 == 0
        if task == "spotting":
            assert sent.width * sent.height > 1003520
            assert response.json()["boxes"] == [[100, 200, 400, 500]]
            assert response.json()["spotting_input_size"] == list(sent.size)
        else:
            assert "spotting_input_size" not in response.json()
            assert response.json()["boxes"] is None
    warnings = response.json()["warnings"]
    if reason == "stop":
        assert warnings == []
    else:
        (warning,) = warnings
        assert warning["target"] == {"field": "result"}
        assert warning["code"] == (
            "generation_truncated" if reason == "length" else "generation_unverified"
        )


@pytest.mark.parametrize("cancel", [True, False])
async def test_single_shared_slot_after_request_cancel(monkeypatch, cancel):
    entered, release = threading.Event(), threading.Event()
    element = asyncio.Event()

    def blocked():
        entered.set()
        release.wait(5)
        return "stop"

    async def create(**kwargs):
        assert release.is_set()
        element.set()
        return completion()

    raw = CpuPipeline(FULL, [blocked, "stop"])
    monkeypatch.setattr(
        ocr_server.PipelineBackend, "_ensure_pipeline", lambda self: raw
    )
    monkeypatch.setattr(
        "ocrserver.vllm_client.AsyncOpenAI", lambda **kwargs: sdk(create)
    )
    app = ocr_server.create_app(Settings(cpu_only=True))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app), base_url="http://test"
    ) as client:
        parse = asyncio.create_task(client.post("/parse", json={"image_base64": PNG}))
        try:
            assert await asyncio.to_thread(entered.wait, 3)
            if cancel:
                parse.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await parse
            ocr = asyncio.create_task(
                client.post("/ocr", json={"image_base64": PNG, "task": "ocr"})
            )
            await asyncio.sleep(0.1)
            assert not ocr.done() and not element.is_set()
        finally:
            release.set()
        if not cancel:
            assert (await parse).status_code == 200
        assert (await ocr).status_code == 200
        assert element.is_set()


async def test_element_processor_grid_is_measured_inside_slot(tmp_path):
    import json
    from scripts.verify_cpu_live import verify_trace

    key = "b" * 32
    log = tmp_path / "grids.log"
    log.touch()

    async def create(**kwargs):
        log.write_bytes(b"image_tokens->nx = 61\nimage_tokens->ny = 33\n")
        return completion("test", "stop")

    settings = Settings(cpu_only=True)
    recognizer = VllmClient(
        settings, asyncio.Semaphore(1), CircuitBreaker(), _client=sdk(create)
    )
    app = ocr_server.create_app(
        settings, FakePipeline(), recognizer, verification_dir=tmp_path
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app), base_url="http://test"
    ) as client:
        response = await client.post(
            "/ocr",
            json={"task": "spotting", "image_base64": PNG},
            headers={"X-SDM-Trial": key},
        )
        assert response.status_code == 200
    trace = json.loads((tmp_path / (key + ".jsonl")).read_bytes())
    assert trace["pages"][0]["grids"] == {"element": 2013}
    assert verify_trace(trace, key, "/ocr", 1) == (True, True)
    trace["pages"][0]["grids"].clear()
    assert verify_trace(trace, key, "/ocr", 1) != (True, True)
