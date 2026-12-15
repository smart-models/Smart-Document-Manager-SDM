"""Private GPU routes exercised through ASGI without Paddle, vLLM or GPUs."""

import asyncio
import base64
import io
import json
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import numpy as np
from PIL import Image
import pytest

from ocrserver.config import Settings
from ocrserver.gpu_wire import BLOCK, PAGE, WorkerError, decode_pages, encode_block
from ocrserver.pipeline_backend import PipelineBackend
from ocrserver.vllm_client import BackendUnavailable, CompletionResult

ROOT = "/internal/v1"
AUTH = {"Authorization": "Bearer fixture"}
BINARY = "application/octet-stream"


def headers(attempt=None, kind=BINARY):
    return {**AUTH, "X-SDM-Attempt": attempt or str(uuid4()), "Content-Type": kind}


def block(ms=10000, count=1):
    array = np.arange(18, dtype=np.uint8).reshape((2, 3, 3))
    return b"".join(encode_block([array] * count, 250, ms, True, True))


def element():
    buf = io.BytesIO()
    Image.new("RGB", (4, 3), "white").save(buf, format="PNG")
    return {
        "task": "spotting",
        "image_base64": base64.b64encode(buf.getvalue()).decode("ascii"),
        "budget_ms": 1500,
    }


async def chunks(data):
    for byte in data:
        yield bytes([byte])


def worker(backend=None, *, probe=None, observe=None, **options):
    from ocrserver.gpu_worker import create_worker_app

    backend = backend or SimpleNamespace(
        parse_document=AsyncMock(return_value=[{"markdown": "ok", "images": []}]),
        wait_idle=AsyncMock(),
    )
    client = SimpleNamespace(recognize=AsyncMock(return_value=CompletionResult("x")))
    app = create_worker_app(
        Settings(**options),
        gpu=2,
        uuid="GPU-fixture",
        secret="fixture",
        backend=backend,
        client=client,
        probe=probe or AsyncMock(return_value=True),
    )

    async def application(scope, receive, send):
        async def inspect(message):
            await send(message)
            if observe and scope["path"].endswith("/blocks"):
                await observe(message)

        await app(scope, receive, inspect)

    http = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=application), base_url="http://worker"
    )
    return http, backend, client


async def test_authentication_and_length_checks_precede_receive():
    http, backend, client = worker()

    async def forbidden():
        raise AssertionError("request body consumed")
        yield b""

    async with http:
        for path in ("blocks", "element"):
            for hdr, status in [
                ({}, 401),
                ({"Authorization": "Bearer incorrect"}, 401),
                ({**headers(), "Content-Encoding": "gzip"}, 400),
                ({**headers(), "Content-Length": "-1"}, 400),
                (headers("invalid"), 400),
                (
                    {
                        **headers(
                            kind=BINARY if path == "blocks" else "application/json"
                        ),
                        "Content-Length": str(1 << 34),
                    },
                    413,
                ),
            ]:
                res = await http.post(
                    f"{ROOT}/{path}", content=forbidden(), headers=hdr
                )
                assert res.status_code == status
        assert (await http.get(f"{ROOT}/ready")).status_code == 401
        assert (await http.delete(f"{ROOT}/attempts/{uuid4()}")).status_code == 401
        for path in ("/health", "/parse", "/docs", "/openapi.json"):
            assert (await http.get(path, headers=AUTH)).status_code == 404
    backend.parse_document.assert_not_called()
    client.recognize.assert_not_called()


async def test_only_healthy_worker_accepts_and_decode_respects_input_type():
    probe = AsyncMock(return_value=False)
    http, backend, _ = worker(probe=probe, pdf_max_page_pixels=5)
    async with http:
        assert (await http.get(f"{ROOT}/ready", headers=AUTH)).status_code == 503
        url = f"{ROOT}/blocks"
        assert (
            await http.post(url, content=block(), headers=headers())
        ).status_code == 503
        probe.return_value = True
        ready = await http.get(f"{ROOT}/ready", headers=AUTH)
        assert ready.status_code == 200 and ready.json() == {
            "gpu": 2,
            "uuid": "GPU-fixture",
            "version": 1,
            "model": Settings().vllm_served_model,
            "revision": Settings().vllm_model_revision,
            "ready": True,
            "idle": True,
            "element_slots": 16,
            "shared_slots": 16,
            "vl_lanes": 2,
        }
        assert (
            await http.post(url, content=block(), headers=headers())
        ).status_code == 413
        backend.parse_document.assert_not_called()
        raw = BLOCK.pack(b"SDM1", 1, 3, 0, 1000) + block()[16:]
        res = await http.post(url, content=chunks(raw), headers=headers())
        assert res.status_code == 200 and res.headers["content-type"] == BINARY
        assert await decode_pages(chunks(res.content), 1) == [
            {"markdown": "ok", "images": []}
        ]
        args, kwargs = backend.parse_document.await_args
        assert kwargs["dpi"] is None and kwargs["reread"] and kwargs["encode_images"]
        assert args[0][0].shape == (2, 3, 3)
        assert 0 < args[3] <= 1.0


async def test_invalid_uploads_restore_admission_before_inference():
    http, backend, _ = worker(request_timeout=0.1)
    async with http:
        url = f"{ROOT}/blocks"
        for data in [
            b"",
            block()[:-1],
            block() + b"x",
            block(1)[:16] + PAGE.pack(2, 3, 2, 18),
        ]:
            res = await http.post(url, content=chunks(data), headers=headers())
            assert res.status_code == 400

        async def late():
            yield block(ms=10)[:16]
            await asyncio.sleep(0.03)
            yield block()[16:]

        assert (
            await http.post(url, content=late(), headers=headers())
        ).status_code == 504
        backend.parse_document.assert_not_called()
        assert (await http.get(f"{ROOT}/ready", headers=AUTH)).json()["idle"]
        assert (
            await http.post(url, content=block(), headers=headers())
        ).status_code == 200


async def test_partial_pages_and_failure_are_sanitized():
    http, backend, _ = worker()
    first = {"markdown": "done", "images": [{"name": "a", "png": b"data"}]}

    async def parse(*args, on_page, **kwargs):
        on_page(first)
        raise RuntimeError("secret traceback")

    backend.parse_document.side_effect = parse
    async with http:
        res = await http.post(
            f"{ROOT}/blocks", content=block(count=2), headers=headers()
        )
        assert res.status_code == 200 and b"secret" not in res.content
        with pytest.raises(WorkerError) as failed:
            await decode_pages(chunks(res.content), 2)
        assert failed.value.pages == [first]
        assert failed.value.code == "backend_error"


async def test_page_failure_does_not_suppress_following_pages():
    http, backend, _ = worker()
    last = {"markdown": "last", "blocks": [], "images": []}
    backend.parse_document.return_value = [
        {"error": "private traceback", "elapsed": 0.1},
        {"error": "page timed out after 0.2s", "elapsed": 0.2},
        last,
    ]
    async with http:
        res = await http.post(
            f"{ROOT}/blocks", content=block(count=3), headers=headers()
        )
        assert res.status_code == 200 and b"private" not in res.content
        progress = []
        assert await decode_pages(chunks(res.content), 3, on_page=progress.append) == [
            {"error": "backend_error", "elapsed": 0.1},
            {"error": "request_timeout", "elapsed": 0.2},
            last,
        ]
        assert len(progress) == 3 and progress[-1] == last


async def test_next_block_can_start_immediately_when_eof_sent():
    next_result = []

    async def observe(message):
        if message.get("body") and not message.get("more_body") and not next_result:
            next_result.append(None)
            reply = await http.post(
                f"{ROOT}/blocks", content=block(), headers=headers()
            )
            next_result[0] = reply.status_code

    http, _, _ = worker(observe=observe)
    async with http:
        await http.post(f"{ROOT}/blocks", content=block(), headers=headers())
        assert next_result == [200]


async def test_cancel_after_page_sends_error_record_without_another_http_header():
    flushed = asyncio.Event()
    first = {"markdown": "ok", "images": []}

    async def observe(message):
        if message.get("body", b"").startswith(b"{"):
            flushed.set()

    async def parse(*args, on_page, **kwargs):
        on_page(first)
        await asyncio.Event().wait()

    http, backend, _ = worker(observe=observe)
    backend.parse_document.side_effect = parse
    async with http:
        key = str(uuid4())
        call = asyncio.create_task(
            http.post(f"{ROOT}/blocks", content=block(count=2), headers=headers(key))
        )
        await asyncio.wait_for(flushed.wait(), 1)
        await http.delete(f"{ROOT}/attempts/{key}", headers=AUTH)
        res = await asyncio.wait_for(call, 1)
        with pytest.raises(WorkerError) as failed:
            await decode_pages(chunks(res.content), 2)
        assert failed.value.pages == [first]


async def test_element_slot_is_separate_and_retained_until_completion():
    http, _, client = worker(element_max_slots=1)
    started, release = asyncio.Event(), asyncio.Event()

    async def hold(*args):
        started.set()
        await release.wait()
        return CompletionResult("ok")

    client.recognize.side_effect = hold
    async with http:
        url = f"{ROOT}/element"
        call = asyncio.create_task(
            http.post(url, json=element(), headers=headers(kind="application/json"))
        )
        try:
            await asyncio.wait_for(started.wait(), 1)
            res = await http.post(
                url, json=element(), headers=headers(kind="application/json")
            )
            assert res.status_code == 503
            data = await http.post(f"{ROOT}/blocks", content=block(), headers=headers())
            assert data.status_code == 200
        finally:
            release.set()
            await call


@pytest.mark.parametrize("how", ["delete", "disconnect", "timeout"])
async def test_admission_tracks_native_thread_after_request_ends(how):
    started, release = threading.Event(), threading.Event()

    def hung(*args, **kwargs):
        started.set()
        release.wait(5)
        return []

    backend = PipelineBackend(
        Settings(), "http://vl", _pipeline=SimpleNamespace(predict=hung)
    )
    http, _, _ = worker(backend)
    async with http:
        url, attempt = f"{ROOT}/blocks", str(uuid4())
        stop = f"{ROOT}/attempts/{attempt}"
        call = asyncio.create_task(
            http.post(
                url,
                content=block(150 if how == "timeout" else 5000),
                headers=headers(attempt),
            )
        )
        try:
            assert await asyncio.to_thread(started.wait, 2)
            if how == "disconnect":
                call.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await call
            elif how == "delete":
                assert (await http.delete(stop, headers=AUTH)).json() == {
                    "draining": True
                }
                await asyncio.wait_for(call, 1)
            else:
                result = await asyncio.wait_for(call, 1)
                if result.status_code == 200:
                    with pytest.raises(WorkerError) as err:
                        await decode_pages(chunks(result.content), 1)
                    assert err.value.code == "request_timeout"
                else:
                    assert result.status_code == 504
            ready = await http.get(f"{ROOT}/ready", headers=AUTH)
            assert ready.status_code == 200 and not ready.json()["idle"]
            assert (await http.delete(stop, headers=AUTH)).json() == {"draining": True}
            assert (
                await http.post(url, content=block(), headers=headers())
            ).status_code == 503
        finally:
            release.set()
            await asyncio.gather(call, return_exceptions=True)
        async with asyncio.timeout(1):
            while not (await http.get(f"{ROOT}/ready", headers=AUTH)).json()["idle"]:
                await asyncio.sleep(0.001)
        for _ in range(2):
            assert (await http.delete(stop, headers=AUTH)).json() == {"draining": False}
        assert (
            await http.delete(f"{ROOT}/attempts/{uuid4()}", headers=AUTH)
        ).status_code == 404


async def test_element_validates_payload_and_propagates_upstream_outcome():
    http, _, client = worker()
    client.recognize.side_effect = [
        CompletionResult("ok", "length"),
        BackendUnavailable("private info", 502),
    ]
    async with http:
        url = f"{ROOT}/element"
        body = element()
        for override in [
            {"task": "unknown"},
            {"image_base64": "!!!"},
            {"budget_ms": True},
            {"budget_ms": -1},
            {"unknown": "not allowed"},
        ]:
            res = await http.post(
                url, json={**body, **override}, headers=headers(kind="application/json")
            )
            assert res.status_code == 400
        client.recognize.assert_not_called()
        res = await http.post(
            url,
            content=chunks(json.dumps(body).encode()),
            headers=headers(kind="application/json"),
        )
        assert res.json() == {"text": "ok", "finish_reason": "length"}
        img, task, budget = client.recognize.await_args.args
        assert img == body["image_base64"] and task == "spotting" and 0 < budget <= 1.5
        fail = await http.post(url, json=body, headers=headers(kind="application/json"))
        assert fail.status_code == 502 and fail.json() == {"code": "backend_error"}


async def test_element_enforces_stream_and_pixel_memory_caps():
    http, _, client = worker(max_file_bytes=128, element_memory_bytes=100)
    async with http:
        url = f"{ROOT}/element"
        res = await http.post(
            url, json=element(), headers=headers(kind="application/json")
        )
        assert res.status_code == 503
        res = await http.post(
            url, content=chunks(b" " * 2048), headers=headers(kind="application/json")
        )
        assert res.status_code == 413
        client.recognize.assert_not_called()


async def test_element_accepts_prepared_png_larger_than_original_jpeg():
    pixels = np.random.default_rng(42).integers(0, 256, (64, 64, 3), dtype=np.uint8)
    original = io.BytesIO()
    Image.fromarray(pixels).save(original, "JPEG", quality=30)
    prepared = io.BytesIO()
    with Image.open(original) as image:
        image.save(prepared, "PNG")
    assert len(prepared.getvalue()) > len(original.getvalue())
    http, _, client = worker(
        max_file_bytes=len(original.getvalue()),
        element_memory_bytes=64 * 64 * 32,
        vl_max_inflight=3,
        vl_max_num_seqs=2,
    )
    async with http:
        payload = {
            "task": "ocr",
            "budget_ms": 1000,
            "image_base64": base64.b64encode(prepared.getvalue()).decode("ascii"),
        }
        res = await http.post(
            f"{ROOT}/element", json=payload, headers=headers(kind="application/json")
        )
        assert res.status_code == 200
        assert client.recognize.await_count == 1
        ready = await http.get(f"{ROOT}/ready", headers=AUTH)
        assert ready.json()["element_slots"] == 2


def managed_environment(tmp_path, monkeypatch):
    from ocrserver.autotune.tiers import DEFAULT_MODEL_REPO, DEFAULT_MODEL_REVISION

    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "runtime_id": "run-g2",
                "gpu": {
                    "uuid": "fixture",
                    "name": "card",
                    "vram_gb": 8,
                    "compute_capability": [8, 0],
                },
                "tier": {"max_num_seqs": 2},
                "vllm_version": "0.32.0",
                "model": DEFAULT_MODEL_REPO,
                "command": [
                    "vllm",
                    "serve",
                    DEFAULT_MODEL_REPO,
                    "--revision",
                    DEFAULT_MODEL_REVISION,
                    "--max-num-seqs",
                    "2",
                    "--served-model-name",
                    "PaddleOCR-VL-0.9B",
                ],
            }
        )
    )
    monkeypatch.setattr("subprocess.check_output", lambda *a, **k: "GPU-fixture")
    return {
        "SDM_GPU_INDEX": "2",
        "SDM_GPU_UUID": "GPU-fixture",
        "SDM_RUNTIME_ID": "run-g2",
        "OCR_VLLM_HARDWARE_FILE": str(manifest),
        "OCR_VLLM_URL": "http://vllm-paddleocr-g2:8080/v1",
        "FLAGS_gpu_memory_limit_mb": "3584",
    }


def test_worker_startup_binds_calibration_to_one_private_service(tmp_path, monkeypatch):
    from ocrserver import gpu_worker

    env = managed_environment(tmp_path, monkeypatch)
    calls = []
    monkeypatch.setattr(gpu_worker.os, "environ", env)
    monkeypatch.setattr(gpu_worker, "read_secret", lambda: "fixture")
    monkeypatch.setattr(
        "autotune_entrypoint.prepare", lambda: calls.append("calibrate")
    )
    monkeypatch.setattr(gpu_worker.os, "execvp", lambda exe, cmd: calls.append(cmd))
    gpu_worker.main()
    step, command = calls
    assert step == "calibrate"
    assert "ocrserver.gpu_worker:from_environment" in command
    assert command[command.index("--port") + 1] == "8022"
    assert "fixture" not in repr(command)
    assert command[command.index("--workers") + 1] == "1"
    for override in [
        {"SDM_GPU_UUID": "GPU-wrong"},
        {"OCR_VLLM_URL": "http://vllm-paddleocr-g0:8080/v1"},
        {"SDM_RUNTIME_ID": ""},
        {"SDM_GPU_INDEX": "02"},
        {"FLAGS_gpu_memory_limit_mb": ""},
        {"OCR_VLLM_SERVED_MODEL": "wrong"},
        {"OCR_VL_LANES": "3"},
    ]:
        monkeypatch.setattr(gpu_worker.os, "environ", {**env, **override})
        with pytest.raises(ValueError):
            gpu_worker.main()
    assert len(calls) == 2


async def test_worker_rechecks_model_and_warms_before_rejoining(tmp_path, monkeypatch):
    from ocrserver import gpu_worker

    env = managed_environment(tmp_path, monkeypatch)
    monkeypatch.setattr(gpu_worker.os, "environ", env)
    monkeypatch.setattr(gpu_worker, "read_secret", lambda: "fixture")
    model = "PaddleOCR-VL-0.9B"
    names = iter([model, model, "wrong", model, model])
    probe = AsyncMock(
        side_effect=lambda *a, **k: httpx.Response(
            200, json={"data": [{"id": next(names)}]}
        )
    )
    warm = AsyncMock(
        side_effect=[
            {"markdown": "ok"},
            RuntimeError("private"),
            {"markdown": "recovered"},
        ]
    )
    monkeypatch.setattr(PipelineBackend, "parse_page", warm)
    monkeypatch.setattr(httpx.AsyncClient, "get", probe)
    app = gpu_worker.from_environment()
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://worker"
        ) as http:
            for expected in [200, 200, 503, 503, 200]:
                result = await http.request("GET", f"{ROOT}/ready", headers=AUTH)
                assert result.status_code == expected
    assert warm.await_count == 3
    assert probe.call_args.args[0] == "http://vllm-paddleocr-g2:8080/v1/models"
    assert warm.call_args.args[0].startswith(b"\x89PNG")


async def test_warmup_does_not_block_health_poll_or_queue_multiple_predictions(
    tmp_path, monkeypatch
):
    from ocrserver import gpu_worker

    monkeypatch.setattr(
        gpu_worker.os, "environ", managed_environment(tmp_path, monkeypatch)
    )
    monkeypatch.setattr(gpu_worker, "read_secret", lambda: "fixture")
    release = asyncio.Event()
    started = asyncio.Event()

    async def hold(*args):
        started.set()
        await release.wait()
        return {"markdown": "ok"}

    warm = AsyncMock(side_effect=hold)
    monkeypatch.setattr(PipelineBackend, "parse_page", warm)
    monkeypatch.setattr(
        httpx.AsyncClient,
        "get",
        AsyncMock(
            return_value=httpx.Response(
                200, json={"data": [{"id": "PaddleOCR-VL-0.9B"}]}
            )
        ),
    )
    app = gpu_worker.from_environment()
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://worker"
        ) as http:

            async def ready():
                return await http.request("GET", f"{ROOT}/ready", headers=AUTH)

            first = asyncio.create_task(ready())
            try:
                await asyncio.wait_for(started.wait(), 1)
                assert (await asyncio.wait_for(ready(), 0.4)).status_code == 503
            finally:
                release.set()
                await first
            assert (await ready()).status_code == 200
            assert warm.await_count == 1
