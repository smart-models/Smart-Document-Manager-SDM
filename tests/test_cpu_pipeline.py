"""Verify the instance-local CPU adapter and both document HTTP routes."""

import asyncio
import base64
import json
import sys
import threading
from concurrent.futures import Future
from copy import deepcopy
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from PIL import Image
from test_chunk_api import InlineRuntime
from test_mcp_schema import FakeRecognizer
from test_mcp_tools import PNG
from test_parse_blocks import a4_pdf, use_engine_doubles
from test_pipeline_backend import FULL, PAGE, STUB, table_page
import test_pipeline_backend as fixtures

import ocr_server
from ocrserver import cpu_backend, cpu_evidence, pipeline_backend
from ocrserver.config import Settings
from ocrserver.cpu_backend import CpuPage, aligned, document_options, reread_bounds
from ocrserver.pipeline_backend import PipelineBackend

form_readings = fixtures.form_readings


@pytest.fixture(autouse=True)
def resize_sdk(monkeypatch):
    """Exercise real OpenCV when available, otherwise verify SDK geometry offline."""
    try:
        import cv2  # noqa: F401
    except ModuleNotFoundError:

        def resize(image, target, *, interpolation):
            assert interpolation == 2
            with Image.fromarray(image) as data:
                return np.asarray(data.resize(target, Image.Resampling.BICUBIC))

        monkeypatch.setitem(
            sys.modules, "cv2", SimpleNamespace(resize=resize, INTER_CUBIC=2)
        )


def test_dropped_figure_preserves_following_table_warning():
    page = CpuPage(0)
    page.observed = True
    page.trace.expect("table")
    page.trace.record("table", "length")
    page.sources["table"] = ("first", 2)
    page.positions = {0: 0, 2: 1}
    result = PipelineBackend._extract_result(table_page(FULL))
    page.bind(result, False)
    assert result["quality"]["generations"] == [
        {"stage": "first", "finish_reason": "length", "block_id": 1}
    ]


def test_cpu_constructor(monkeypatch):
    settings = Settings(cpu_only=True, layout_threads=4)
    options = {}

    def create(**kwargs):
        options.update(kwargs)
        return object()

    monkeypatch.setitem(sys.modules, "paddleocr", SimpleNamespace(PaddleOCRVL=create))
    monkeypatch.setattr(pipeline_backend.layout_filter, "install", lambda: None)
    PipelineBackend(settings, settings.vllm_url)._ensure_pipeline()
    assert options.items() >= document_options(settings).items()
    assert options["device"] == "cpu"
    assert options["vl_rec_backend"] == "llama-cpp-server"
    assert options["layout_detection_model_dir"] == "/models/layout"
    assert options["cpu_threads"] == 4 and options["vl_rec_max_concurrency"] == 1
    assert options["pipeline_version"] == "v1.8"
    assert options["vl_rec_api_model_name"] == "PaddleOCR-VL-0.9B"
    assert options["vl_rec_server_url"] == settings.vllm_url


def test_small_crop_and_footnote_need_different_bounds():
    assert reread_bounds("cut_repetition", 500, 300) == {
        "min_pixels": 2_007_040,
        "max_pixels": 2_007_040,
    }
    assert reread_bounds("footnote_overlap", 500, 300) == {"max_pixels": 1_003_520}


@pytest.mark.parametrize("size", [(500, 300), (1500, 1000), (2000, 1500)])
def test_grid_within_bounds(size):
    first = aligned(*size, 112896, 640 * 784)
    second = aligned(*size, 112896, 2007040)
    assert all(v % 28 == 0 for v in first + second)
    assert 112896 <= first[0] * first[1] <= 640 * 784
    assert second[0] * second[1] <= 2007040
    with pytest.raises(ValueError):
        aligned(*size, 112896, 2007041)
    with pytest.raises(ValueError):
        aligned(1, 100000000, 112896, 2007040)


class CpuPipeline:
    """Reproduce the installed SDK boundaries without importing Paddle."""

    def __init__(self, content, reasons, later=()):
        self.content, self.reasons = content, iter(reasons)
        self.later = iter(later)
        self.paddlex_pipeline = SimpleNamespace(_pipeline=self)
        self.vl_rec_model = self
        self.genai_client = self
        self.sent = []

    def create_chat_completion(self, text):
        status = next(self.reasons)
        if callable(status):
            status = status()
        future = Future()
        choice = SimpleNamespace(
            finish_reason=status, message=SimpleNamespace(content=text + "</s>")
        )
        future.set_result(SimpleNamespace(choices=[choice]))
        return future

    def _doc_vlm_genai_build_request_specs(self, client, data, fmt, *options):
        assert options[-2:] == (None, None)
        self.sent.append(data[0]["image"].shape)

    def _doc_vlm_genai_collect_responses(self, futures):
        return [f.result().choices[0].message.content for f in futures]

    def _paddleocr_vl_run_vl_recognition_batches(self, groups, spotting, kwargs):
        assert len(groups) == 1 and kwargs["max_new_tokens"] == 4096
        for batch in groups.values():
            image = batch["images"][0]
            self._doc_vlm_genai_build_request_specs(
                self,
                [{"image": image}],
                "PNG",
                4096,
                True,
                None,
                0,
                None,
                112896,
                1003520,
            )
            future = self.create_chat_completion(batch["block"].content)
            (answer,) = self._doc_vlm_genai_collect_responses([future])
            batch["block"].content = answer

    def predict(self, array, **kwargs):
        first = kwargs.get("use_layout_detection", True)
        page = table_page(
            self.content if first else next(self.later), (0, 0, 1500, 1500)
        )
        groups = {}
        for index, block in enumerate(page.blocks):
            if not first and not index:
                continue
            query = "Table Recognition:" if index else "OCR:"
            crop = PAGE[:1000, :1200] if index else PAGE[:20, :360]
            key = (112896, 1003520, index)
            groups[key] = dict(
                images=[crop], queries=[query], block=block, vlm_block_ids=[(0, index)]
            )
        self._paddleocr_vl_run_vl_recognition_batches(groups, False, kwargs)
        if not first:
            page.blocks.pop(0)
        return [page]


def test_dark_bands_are_not_form_rules():
    from ocrserver.cpu_backend import first_pass_options

    image = np.full((1792, 1543, 3), 255, dtype=np.uint8)
    for y in (5, 520, 1200):
        image[y : y + 60] = 100
    assert first_pass_options(image, "Table Recognition:") == {}
    image[:] = 255
    image[[5, 520, 1200]] = [255, 0, 255]
    assert first_pass_options(image, "Table Recognition:") == {}


def test_form_initial_grid_policy(monkeypatch):
    from benchmarks.cpu.probe import Probe
    from ocrserver.element_ocr import TASK_PROMPTS

    raw = CpuPipeline(FULL, ["stop"] * 8)
    received = []
    original = raw.create_chat_completion

    def observe(text, **kwargs):
        received.append(kwargs)
        return original(text)

    monkeypatch.setattr(raw, "create_chat_completion", observe)
    form = np.full((1792, 1543, 3), 255, dtype=np.uint8)
    form[[5, 520, 1780]] = 0
    groups = {}
    for i, (img, task) in enumerate(
        [
            (form, "table"),
            (form, "ocr"),
            (form[:1200], "table"),
            (form[10:-20], "table"),
        ]
    ):
        groups[(112896, 1003520, i)] = dict(
            images=[img],
            queries=[TASK_PROMPTS[task]],
            vlm_block_ids=[(0, i)],
            block=SimpleNamespace(content="value"),
        )
    with CpuPage(0).attach(raw):
        raw._paddleocr_vl_run_vl_recognition_batches(groups, False, {})
    assert raw.sent[0] == (756, 644, 3)
    expected = [dict(frequency_penalty=0.04), {}, {}, {}]
    assert received == expected
    received.clear()
    # The observer alone leaves the upstream pixel limits untouched.
    monkeypatch.setattr(raw, "_doc_vlm_genai_build_request_specs", lambda *a: None)
    with Probe("llama", compact_first_pass=True).attach(raw):
        raw._paddleocr_vl_run_vl_recognition_batches(groups, False, {})
    assert received == expected


async def test_capture_is_content_free_and_does_not_change_results(tmp_path):
    key = "a" * 32
    raw = CpuPipeline(FULL, ["stop"] * 8)
    settings = Settings(cpu_only=True, layout_rectify="auto")
    pipeline = PipelineBackend(settings, settings.vllm_url, _pipeline=raw)
    source = PAGE.copy()
    before = await pipeline.parse_document([source, source], 1, 120, 600)
    with cpu_evidence.capture(tmp_path, key, "/parse"):
        after = await pipeline.parse_document([source, source], 1, 120, 600)
    for result in before + after:
        result.pop("elapsed")
    assert before == after and np.array_equal(source, PAGE)
    evidence = (tmp_path / (key + ".jsonl")).read_text()
    assert "Intro" not in evidence and "Unit" not in evidence
    records = json.loads(evidence)["pages"]
    assert len(records) == 2
    for index, record in enumerate(records):
        assert record["grids"] == record["offsets"] == {}
        assert record["events"] == {
            f"first:{index}:1:0": "stop",
            f"first:{index}:2:1": "stop",
        }
        assert set(record["events"]) == set(record["expected"])
    await pipeline.wait_idle()
    events = native_events(tmp_path, key)
    assert sum(r["state"] == "completed" for r in events) == 4
    assert not any(r["state"] == "missing" for r in events)


def native_events(folder, key):
    rows = [
        json.loads(line)
        for line in (folder / (key + ".native")).read_bytes().splitlines()
    ]
    assert {row["request_id"] for row in rows} == {key}
    times = [row["time_ns"] for row in rows]
    assert times == sorted(times)
    return rows


async def test_late_reread_not_sent_without_spare_budget(tmp_path):
    key = "a" * 32
    raw = CpuPipeline(STUB, ["stop", "stop"])
    settings = Settings(cpu_only=True)
    pipeline = PipelineBackend(settings, settings.vllm_url, _pipeline=raw)
    with cpu_evidence.capture(tmp_path, key, "/parse"):
        (page,) = await pipeline.parse_document([PAGE], 1, 10, 10, reread=True)
    await pipeline.wait_idle()
    assert len(raw.sent) == 2 and STUB in page["markdown"]
    assert page["quality"]["generations"] == [
        {"stage": "reread", "block_id": 1, "finish_reason": "skipped"}
    ]
    events = native_events(tmp_path, key)
    assert [r["state"] for r in events if r.get("key") == "reread:0:1"] == [
        "expected",
        "missing",
    ]


def test_empty_page_requires_evidence():
    for observed in (False, True):
        trace = CpuPage(0)
        trace.observed = observed
        page = {"quality": {}, "blocks": []}
        trace.bind(page, False)
        assert bool(page["quality"]["generations"]) is not observed


async def test_no_duplicate_when_projector_grid_unchanged(monkeypatch):
    monkeypatch.setattr(cpu_backend, "aligned", lambda *args: (504, 308))
    raw = CpuPipeline(STUB, ["stop", "stop"], [FULL])
    settings = Settings(cpu_only=True)
    pipeline = PipelineBackend(settings, settings.vllm_url, _pipeline=raw)
    (page,) = await pipeline.parse_document([PAGE], 1, 120, 600, reread=True)
    assert len(raw.sent) == 2
    assert page["quality"]["suspects"][0]["skip_reason"] == "unchanged_grid"
    assert page["quality"]["generations"][0]["finish_reason"] == "skipped"
    assert STUB in page["markdown"]


@pytest.mark.parametrize("route", ["/parse", "/parse/chunks"])
@pytest.mark.parametrize("stage", ["first", "reread", "form_check"])
async def test_generation_warning_and_last_valid_text(
    route, stage, form_readings, monkeypatch
):
    stub, accepted, checked = form_readings
    reasons, later, original, expected = {
        "first": (["stop", "length"], [], FULL, FULL),
        "reread": (["stop", "stop", "length"], [FULL], STUB, STUB),
        "form_check": (
            ["stop", "stop", "stop", None],
            [accepted, checked],
            stub,
            accepted,
        ),
    }[stage]
    monkeypatch.setattr(
        pipeline_backend, "region_crop", lambda *args: PAGE[:1000, :1200]
    )
    raw = CpuPipeline(original, reasons, later)
    runtime = InlineRuntime()
    settings = Settings(cpu_only=True)
    pipeline = PipelineBackend(settings, settings.vllm_url, _pipeline=raw)
    app = ocr_server.create_app(
        settings, pipeline, FakeRecognizer(), chunk_runtime=runtime
    )
    use_engine_doubles(monkeypatch)
    body = {"pdf_base64": base64.b64encode(a4_pdf(1)).decode(), "dpi": 250}
    if route.endswith("chunks"):
        body["options"] = {"max_tokens": 4096}
    code = "generation_unverified" if stage == "form_check" else "generation_truncated"
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app), base_url="http://test"
    ) as client:
        response = await client.post(route, json=body)
        parsed = response.json()
        if route.endswith("chunks"):
            assert response.status_code == 422
            assert parsed["detail"]["code"] == "incomplete_ocr"
            assert parsed["detail"]["details"]["reason"] == code
            assert not runtime.calls
        else:
            assert response.status_code == 200, response.text
            (warning,) = [w for w in parsed["warnings"] if w["code"] == code]
            assert warning["target"] == {"field": "page", "index": 0}
            assert warning["details"]["stage"] == stage
            assert warning["details"]["block_id"] == 1
            assert expected in parsed["pages"][0]["markdown"]
            assert expected in parsed["pages"][0]["blocks"][1]["content"]
        assert raw.sent[0][0] > 28
        raw.content, raw.reasons = FULL, iter(["stop", "stop"])
        clean = await client.post("/parse", json={"image_base64": PNG})
        assert clean.status_code == 200
        assert clean.json()["warnings"] == []


@pytest.mark.parametrize("cancel", [False, True])
async def test_late_reread_keeps_slot(tmp_path, monkeypatch, cancel):
    entered, resume = threading.Event(), threading.Event()
    calls = 0

    def block():
        nonlocal calls
        calls += 1
        entered.set()
        assert resume.wait(5)
        return "stop"

    raw = CpuPipeline(STUB, ["stop", "stop", block, "stop", "stop"], [FULL])
    log = tmp_path / "grids.log"
    pair = b"image_tokens->nx = 12\nimage_tokens->ny = 12\n"
    log.touch()
    create = raw.create_chat_completion

    def measure(text):
        with log.open("ab") as out:
            out.write(pair)
        return create(text)

    monkeypatch.setattr(raw, "create_chat_completion", measure)
    monkeypatch.setattr(pipeline_backend, "REREAD_SECONDS", 4.5)
    settings = Settings(cpu_only=True)
    slot = asyncio.Semaphore(1)
    pipeline = PipelineBackend(settings, settings.vllm_url, slot, _pipeline=raw)
    key, following = "a" * 32, "b" * 32
    snapshot = tmp_path / (key + ".jsonl")
    try:
        with cpu_evidence.capture(tmp_path, key, "/parse"):
            task = asyncio.create_task(
                pipeline.parse_document([PAGE], 1, 5, 5, dpi=200, reread=True)
            )
            assert await asyncio.to_thread(entered.wait, 2)
            if cancel:
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            else:
                (page,) = await task
                assert STUB in page["markdown"]
                assert page["quality"]["generations"] == [
                    {"stage": "reread", "finish_reason": "skipped", "block_id": 1}
                ]
                delivered = deepcopy(page)
        frozen = snapshot.read_bytes()
        idle = asyncio.create_task(pipeline.wait_idle())
        raw.content = FULL
        with cpu_evidence.capture(tmp_path, following, "/parse"):
            pending = asyncio.create_task(pipeline.parse_document([PAGE], 1, 5, 5))
            await asyncio.sleep(0)
            assert not idle.done()
            assert calls == 1
            assert slot.locked() and not pending.done()
            assert len(raw.sent) == 3 and log.read_bytes() == pair * 3
            assert (tmp_path / (key + ".native")).exists()
            before = native_events(tmp_path, key)
            assert before[-1]["state"] == "sent"
            resume.set()
            await asyncio.wait_for(idle, 2)
            (second,) = await pending
            assert FULL in second["markdown"]
        await asyncio.wait_for(pipeline.wait_idle(), 2)
        assert not slot.locked() and calls == 1
        assert snapshot.read_bytes() == frozen
        if not cancel:
            assert page == delivered
            assert json.loads(frozen)["pages"][0]["events"]["reread:0:1"] == "skipped"
        first = native_events(tmp_path, key)
        later = native_events(tmp_path, following)
        assert first[-1]["state"] == later[-1]["state"] == "idle"
        assert first[-1]["time_ns"] <= later[0]["time_ns"]
        reread = [r for r in first if r.get("key") == "reread:0:1"]
        assert [r["state"] for r in reread] == ["expected", "sent", "completed"]
        assert reread[-1]["finish_reason"] == "stop"
        assert reread[-1]["tokens"] == 144
        assert reread[-1]["group"] == 3 and reread[-1]["block_id"] == 1
        for state in ("sent", "completed"):
            offsets = [r["offset"] for r in first + later if r["state"] == state]
            assert offsets == [i * len(pair) for i in range(5)]
        assert "Intro" not in str(first) and "Unit" not in str(first)
    finally:
        resume.set()
        assert await pipeline.aclose(2)


async def test_form_deadline_preserves_accepted_reading(monkeypatch, form_readings):
    stub, accepted, checked = form_readings
    resume = threading.Event()
    entered = threading.Event()

    def block():
        entered.set()
        resume.wait(3)
        return "stop"

    raw = CpuPipeline(stub, ["stop", "stop", "stop", block], [accepted, checked])
    settings = Settings(cpu_only=True)
    pipeline = PipelineBackend(settings, settings.vllm_url, _pipeline=raw)
    monkeypatch.setattr(pipeline_backend, "REREAD_SECONDS", 4.5)
    try:
        (page,) = await pipeline.parse_document([PAGE], 1, 5, 5, dpi=250, reread=True)
        assert entered.is_set() and accepted in page["markdown"]
        assert page["quality"]["generations"] == [
            {"stage": "form_check", "finish_reason": "skipped", "block_id": 1}
        ]
    finally:
        resume.set()
        assert await pipeline.aclose(2)


def test_wide_ocr_strip_preserves_pixels():
    from ocrserver.element_ocr import TASK_PROMPTS

    image = np.zeros((52, 1188, 3), dtype=np.uint8)
    result = cpu_backend._pad_text(image, TASK_PROMPTS["ocr"])
    assert result.shape == (198, 1188, 3)
    assert np.array_equal(result[73:125], image)
    assert (result[:73] == 255).all() and (result[125:] == 255).all()
    assert cpu_backend._pad_text(image, TASK_PROMPTS["table"]) is image


async def test_observed_grid_is_bound_to_one_serial_generation(tmp_path, monkeypatch):
    key = "a" * 32
    raw = CpuPipeline(STUB, ["stop"] * 3, [FULL])
    settings = Settings(cpu_only=True)
    pipeline = PipelineBackend(settings, settings.vllm_url, _pipeline=raw)
    create = raw.create_chat_completion
    grids = iter([(12, 12), (21, 20), (40, 40)])

    def measure(text):
        x, y = next(grids)
        with (tmp_path / "grids.log").open("a") as out:
            out.write(f"image_tokens->nx = {x}\nimage_tokens->ny = {y}\n")
        return create(text)

    monkeypatch.setattr(raw, "create_chat_completion", measure)
    (tmp_path / "grids.log").touch()
    with cpu_evidence.capture(tmp_path, key, "/parse"):
        await pipeline.parse_document([PAGE], 1, 300, 600, reread=True)
    page = json.loads((tmp_path / (key + ".jsonl")).read_text())["pages"][0]
    assert page["grids"] == {"first:0:1:0": 144, "first:0:2:1": 420, "reread:0:1": 1600}
    (check,) = page["checks"]
    assert check["original_tokens"] == 420 and check["sent_tokens"] == 1600
    assert check["source"] == "first:0:2:1" and check["event"] == "reread:0:1"
