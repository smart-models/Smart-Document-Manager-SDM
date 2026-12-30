"""Verify pipeline image conversion, inference orchestration and lifecycle."""

import asyncio
import io
import sys
import threading
from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import pytest
from PIL import Image

from ocrserver.config import Settings
from ocrserver import layout_filter, quality
from ocrserver.pipeline_backend import (
    PipelineBackend,
    image_to_png_bytes,
    normalize_blocks,
    rectify_for,
    to_bgr_ndarray,
)


@pytest.fixture
def paddle_pipeline_module(monkeypatch):
    """A stand-in for the PaddleX module layout_filter.install wraps."""
    module = SimpleNamespace(filter_overlap_boxes=lambda res, mode: res)
    monkeypatch.setitem(sys.modules, layout_filter.PADDLE_PIPELINE_MODULE, module)
    return module


def test_overlap_filter_is_wrapped_before_the_pipeline_is_built(
    monkeypatch, paddle_pipeline_module
):
    wrapped_at_build = []

    def create_pipeline(**kwargs):
        installed = paddle_pipeline_module.filter_overlap_boxes
        wrapped_at_build.append(hasattr(installed, "__wrapped__"))
        return SimpleNamespace()

    monkeypatch.setitem(sys.modules, "paddle", SimpleNamespace())
    monkeypatch.setitem(
        sys.modules, "paddleocr", SimpleNamespace(PaddleOCRVL=create_pipeline)
    )
    PipelineBackend(Settings(), "http://unused")._ensure_pipeline()
    assert wrapped_at_build == [True]


def test_layout_threads_are_constructor_options_not_global_paddle_state(
    monkeypatch, paddle_pipeline_module
):
    options = []
    pipelines = []

    def create_pipeline(**kwargs):
        options.append(kwargs)
        pipeline = SimpleNamespace()
        pipelines.append(pipeline)
        return pipeline

    monkeypatch.setitem(sys.modules, "paddle", SimpleNamespace())
    monkeypatch.setitem(
        sys.modules, "paddleocr", SimpleNamespace(PaddleOCRVL=create_pipeline)
    )
    for index, threads in enumerate((2, 4, None)):
        backend = PipelineBackend(Settings(), "http://unused", layout_threads=threads)
        assert backend._ensure_pipeline() is pipelines[index]
        assert backend._ensure_pipeline() is pipelines[index]
    assert len(options) == 3
    assert options[0]["cpu_threads"] == 2
    assert options[1]["cpu_threads"] == 4
    assert "cpu_threads" not in options[2]


def test_layout_threads_from_settings_reach_pipeline_constructor(
    monkeypatch, paddle_pipeline_module
):
    options = {}

    def create_pipeline(**kwargs):
        options.update(kwargs)
        return SimpleNamespace()

    monkeypatch.setitem(sys.modules, "paddle", SimpleNamespace())
    monkeypatch.setitem(
        sys.modules, "paddleocr", SimpleNamespace(PaddleOCRVL=create_pipeline)
    )
    backend = PipelineBackend(Settings(layout_threads=3), "http://unused")
    backend._ensure_pipeline()
    assert options["cpu_threads"] == 3


def test_pipeline_pins_version_and_geometry_defaults(
    monkeypatch, paddle_pipeline_module
):
    """SDM fixes the 1.8 pipeline and every optional stage, whatever Paddle defaults.

    Rectification is decided per call (use_layout_deform at predict time);
    the constructor value only sets the inherited default, which stays off.
    """
    options = {}

    def create_pipeline(**kwargs):
        options.update(kwargs)
        return SimpleNamespace()

    monkeypatch.setitem(sys.modules, "paddle", SimpleNamespace())
    monkeypatch.setitem(
        sys.modules, "paddleocr", SimpleNamespace(PaddleOCRVL=create_pipeline)
    )
    PipelineBackend(Settings(), "http://unused")._ensure_pipeline()
    assert options["pipeline_version"] == "v1.8"
    for flag in (
        "use_layout_deform",
        "use_chart_recognition",
        "use_seal_recognition",
        "use_doc_unwarping",
        "use_doc_orientation_classify",
    ):
        assert options[flag] is False, flag


def test_quad_feeds_polygon_when_contour_is_missing():
    quad = [[10, 20], [110, 30], [105, 80], [5, 70]]
    [block] = normalize_blocks(
        [
            {
                "block_label": "text",
                "block_bbox": [5, 20, 110, 80],
                "block_quad": quad,
                "block_content": "a",
            }
        ]
    )
    assert block.polygon == quad
    assert block.bbox == [5.0, 20.0, 110.0, 80.0]


@pytest.mark.parametrize(
    "bbox",
    [[10, 20, 110, 30, 105, 80, 5, 70], [[10, 20], [110, 30], [105, 80], [5, 70]]],
)
def test_quad_bbox_becomes_its_rectangle_and_keeps_its_vertices(bbox):
    [block] = normalize_blocks([{"block_label": "text", "block_bbox": bbox}])
    assert block.bbox == [5.0, 20.0, 110.0, 80.0]
    assert block.polygon == [[10.0, 20.0], [110.0, 30.0], [105.0, 80.0], [5.0, 70.0]]
    assert quality.megapixels(block.bbox) > 0


def test_specific_geometry_wins_over_bbox_vertices():
    quad = [[11, 21], [111, 31], [106, 81], [6, 71]]
    [block] = normalize_blocks(
        [
            {
                "block_label": "text",
                "block_bbox": [10, 20, 110, 30, 105, 80, 5, 70],
                "block_quad": quad,
            }
        ]
    )
    assert block.polygon == quad


def test_out_of_page_or_collinear_quad_keeps_its_coordinates_without_crashing():
    outside = [[-12, -4], [2100, -4], [2100, 3000], [-12, 3000]]
    collinear = [[0, 0], [10, 10], [20, 20], [30, 30]]
    first, second = normalize_blocks(
        [
            {"block_label": "text", "block_quad": outside},
            {"block_label": "text", "block_quad": collinear},
        ]
    )
    assert first.polygon == outside
    assert first.bbox == [-12.0, -4.0, 2100.0, 3000.0]
    assert second.polygon == collinear
    assert second.bbox == [0.0, 0.0, 30.0, 30.0]


def test_contour_wins_over_quad():
    contour = [[1, 2], [30, 2], [30, 40], [15, 45], [1, 40]]
    [block] = normalize_blocks(
        [
            {
                "block_label": "text",
                "block_bbox": [1, 2, 30, 45],
                "block_polygon_points": contour,
                "block_quad": [[1, 2], [30, 2], [30, 45], [1, 45]],
            }
        ]
    )
    assert block.polygon == contour


def test_block_content_and_markdown_drop_text_markers():
    class Result:
        markdown: ClassVar[dict] = {
            "markdown_texts": "<|TEXT_START|>Totale 12,40<|TEXT_END|>",
            "markdown_images": {},
        }
        json: ClassVar[dict] = {
            "res": {
                "parsing_res_list": [
                    {
                        "block_label": "text",
                        "block_content": "<|TEXT_START|>Totale 12,40<|TEXT_END|>",
                        "block_bbox": [1, 2, 30, 40],
                    }
                ]
            }
        }

    page = PipelineBackend._extract_result(Result())
    assert page["markdown"] == "Totale 12,40"
    assert page["blocks"][0].content == "Totale 12,40"


def test_extract_result_preserves_paddle_metadata_and_images():
    class Result:
        markdown: ClassVar[dict] = {
            "markdown_texts": "# Result",
            "markdown_images": {
                "imgs/figure.jpg": np.array([[[0, 0, 255]]], dtype=np.uint8)
            },
        }
        json: ClassVar[dict] = {
            "res": {
                "width": 1200,
                "height": 1684,
                "parsing_res_list": [
                    {
                        "block_label": "image",
                        "block_content": "",
                        "block_bbox": [1, 2, 30, 40],
                        "block_id": 7,
                        "block_order": None,
                        "group_id": 3,
                        "global_block_id": 9,
                        "global_group_id": 4,
                        "block_polygon_points": [[1, 2], [30, 2], [30, 40], [1, 40]],
                    }
                ],
            }
        }

    result = PipelineBackend._extract_result(Result())

    assert result["markdown"] == "# Result"
    assert (result["width"], result["height"]) == (1200, 1684)
    assert result["images"][0]["name"] == "imgs/figure.jpg"
    encoded = result["images"][0]["png"]
    assert encoded.startswith(b"\x89PNG\r\n\x1a\n")
    with Image.open(io.BytesIO(encoded)) as decoded:
        assert decoded.getpixel((0, 0)) == (255, 0, 0)
    block = result["blocks"][0]
    assert block.block_id == 7
    assert block.order is None
    assert block.group_id == 3
    assert block.global_block_id == 9
    assert block.global_group_id == 4
    assert block.polygon == [[1, 2], [30, 2], [30, 40], [1, 40]]


def test_image_to_png_bytes_converts_bgr_to_rgb():
    bgr_red = np.array([[[0, 0, 255]]], dtype=np.uint8)

    encoded = image_to_png_bytes(bgr_red)
    with Image.open(io.BytesIO(encoded)) as decoded:
        assert decoded.format == "PNG"
        assert decoded.convert("RGB").getpixel((0, 0)) == (255, 0, 0)


def test_bgr_arrays_are_not_swapped_and_invalid_arrays_are_rejected():
    bgr = np.array([[[0, 0, 255]]], dtype=np.uint8)
    assert to_bgr_ndarray(bgr) is bgr
    for bad in (np.zeros((2, 2)), np.zeros((2, 2, 4), dtype=np.uint8)):
        with pytest.raises(ValueError, match="BGR uint8"):
            to_bgr_ndarray(bad)


@pytest.mark.asyncio
@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize("cancel", [False, True])
async def test_worker_retains_slot_after_timeout_or_cancel(batch, cancel):
    entered = threading.Event()
    release = threading.Event()
    sem = asyncio.Semaphore(1)

    class Pipeline:
        def predict(self, *args, **kwargs):
            entered.set()
            release.wait(5)
            yield SimpleNamespace(markdown="done", json={})

    backend = PipelineBackend(Settings(), "http://unused", sem, _pipeline=Pipeline())
    image = np.zeros((1, 1, 3), dtype=np.uint8)
    call = (
        backend.parse_document([image], 1, 0.05, 0.05)
        if batch
        else backend.parse_page(image, 1, 0.05)
    )
    task = asyncio.create_task(call)
    try:
        assert await asyncio.to_thread(entered.wait, 2)
        if cancel:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        elif batch:
            assert "error" in (await task)[0]
        else:
            with pytest.raises(TimeoutError):
                await task
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(sem.acquire(), 0.03)
        await backend.aclose(0.01)
        assert sem.locked()
    finally:
        release.set()
        await backend.aclose(2)
    assert not sem.locked()
    assert not backend._workers


@pytest.mark.asyncio
async def test_timed_out_model_load_must_drain_before_another_measurement(monkeypatch):
    backend = PipelineBackend(Settings(), "http://unused")
    release = threading.Event()
    monkeypatch.setattr(backend, "_ensure_pipeline", lambda: release.wait(5))
    try:
        with pytest.raises(TimeoutError):
            await backend.initialize(0.05)
        assert not await backend.aclose(0.01)
    finally:
        release.set()
        assert await backend.aclose(2)


@pytest.mark.asyncio
async def test_short_batch_reports_failure_without_waiting_for_timeout():
    class Pipeline:
        def predict(self, *args, **kwargs):
            yield SimpleNamespace(markdown="first", json={})

    backend = PipelineBackend(Settings(), "http://unused", _pipeline=Pipeline())
    image = np.zeros((1, 1, 3), dtype=np.uint8)
    pages = await asyncio.wait_for(backend.parse_document([image, image], 1, 5, 10), 1)
    assert pages[0]["markdown"] == "first"
    assert "ended before" in pages[1]["error"]
    await backend.aclose(1)


@pytest.mark.asyncio
async def test_worker_exception_releases_slot():
    class Pipeline:
        def predict(self, *args, **kwargs):
            raise RuntimeError("fake error")

    sem = asyncio.Semaphore(1)
    backend = PipelineBackend(Settings(), "http://unused", sem, _pipeline=Pipeline())
    with pytest.raises(RuntimeError, match="fake error"):
        await backend.parse_page(np.zeros((1, 1, 3), dtype=np.uint8), 1, 1)
    assert not sem.locked()
    await backend.aclose(1)
    with pytest.raises(RuntimeError, match="closing"):
        await backend.parse_page(np.zeros((1, 1, 3), dtype=np.uint8), 1, 1)


@pytest.mark.asyncio
async def test_transferred_images_close_only_after_native_worker_finishes():
    release = threading.Event()

    class Pipeline:
        def predict(self, *args, **kwargs):
            release.wait(5)
            yield SimpleNamespace(markdown="done", json={})

    image = Image.new("RGB", (2, 2), "red")
    backend = PipelineBackend(Settings(), "http://unused", _pipeline=Pipeline())
    try:
        pages = await backend.parse_document([image], 1, 0.02, 0.02, close_images=True)
        assert "error" in pages[0]
        assert image.getpixel((0, 0)) == (255, 0, 0)
    finally:
        release.set()
        await backend.aclose(2)
    with pytest.raises(ValueError):
        image.getpixel((0, 0))


@pytest.mark.asyncio
async def test_cancellation_before_worker_admission_closes_transferred_images():
    backend = PipelineBackend(Settings(), "http://unused", asyncio.Semaphore(0))
    image = Image.new("RGB", (1, 1))
    task = asyncio.create_task(
        backend.parse_document([image], 1, 1, 1, close_images=True)
    )
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    with pytest.raises(ValueError):
        image.getpixel((0, 0))
    assert not backend._workers


@pytest.mark.asyncio
async def test_lazy_pipeline_creation_is_serialized_and_off_event_loop(monkeypatch):
    main_thread = threading.get_ident()
    calls = []
    backend = PipelineBackend(Settings(), "http://unused")

    class Pipeline:
        def predict(self, *args, **kwargs):
            yield SimpleNamespace(markdown="ok", json={})

    def ensure():
        assert threading.get_ident() != main_thread
        assert backend._predict_lock.locked()
        if backend._pipeline is None:
            calls.append(True)
            backend._pipeline = Pipeline()
        return backend._pipeline

    monkeypatch.setattr(backend, "_ensure_pipeline", ensure)
    image = np.zeros((1, 1, 3), dtype=np.uint8)
    await asyncio.gather(*(backend.parse_page(image, 1, 2) for _ in range(4)))
    await backend.aclose(1)
    assert calls == [True]


@pytest.mark.asyncio
@pytest.mark.parametrize("batch", [True, False])
async def test_admission_wait_obeys_budget_and_closes_owned_image(batch):
    backend = PipelineBackend(Settings(), "http://unused", asyncio.Semaphore(0))
    image = Image.new("RGB", (1, 1))
    if batch:
        pages = await asyncio.wait_for(
            backend.parse_document([image], 1, 0.02, 0.02, close_images=True), 0.5
        )
        assert "error" in pages[0]
    else:
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(
                backend.parse_page(image, 1, 0.02, close_image=True), 0.5
            )
    with pytest.raises(ValueError):
        image.getpixel((0, 0))
    assert not backend._workers


@pytest.mark.asyncio
async def test_abandoned_worker_waiting_for_predict_lock_skips_predict():
    calls = []

    class Pipeline:
        def predict(self, *args, **kwargs):
            calls.append(True)
            return []

    backend = PipelineBackend(Settings(), "http://unused", _pipeline=Pipeline())
    backend._predict_lock.acquire()
    try:
        pages = await backend.parse_document(
            [np.zeros((1, 1, 3), dtype=np.uint8)], 1, 0.02, 0.02
        )
        assert "error" in pages[0]
    finally:
        backend._predict_lock.release()
        await backend.aclose(1)
    assert calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("batch", [True, False])
async def test_timeout_during_initialization_does_not_start_inference(
    monkeypatch, batch
):
    entered, release = threading.Event(), threading.Event()
    calls = []

    class Pipeline:
        def predict(self, *args, **kwargs):
            calls.append(True)
            return []

    backend = PipelineBackend(Settings(), "http://unused")

    def initialize():
        entered.set()
        release.wait(2)
        return Pipeline()

    monkeypatch.setattr(backend, "_ensure_pipeline", initialize)
    image = Image.new("RGB", (1, 1))
    try:
        if batch:
            result = await backend.parse_document(
                [image], 1, 0.02, 0.02, close_images=True
            )
            assert "error" in result[0]
        else:
            with pytest.raises(TimeoutError):
                await backend.parse_page(image, 1, 0.02, close_image=True)
        assert entered.is_set()
    finally:
        release.set()
        await backend.aclose(2)
    assert calls == []
    with pytest.raises(ValueError):
        image.getpixel((0, 0))


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_request", [False, True])
async def test_http_parse_retains_native_slot_and_pdf_images(cancel_request):
    import base64
    import weakref
    import gc

    import httpx

    from ocr_server import create_app

    entered, release = threading.Event(), threading.Event()
    sem = asyncio.Semaphore(1)
    captured = []

    class NativePipeline:
        def predict(self, *args, **kwargs):
            entered.set()
            release.wait(3)
            yield SimpleNamespace(markdown="done", json={})

    class Backend(PipelineBackend):
        async def parse_document(self, images, *args, **kwargs):
            captured.extend(weakref.ref(image) for image in images)
            return await super().parse_document(images, *args, **kwargs)

    settings = Settings(request_timeout=2, page_timeout=0.2, parse_dpi=72)
    backend = Backend(settings, "http://unused", sem, _pipeline=NativePipeline())
    app = create_app(settings, pipeline=backend, vllm_client=SimpleNamespace())
    pdf = io.BytesIO()
    with Image.new("RGB", (20, 20), "red") as image:
        image.save(pdf, "PDF", resolution=72)
    source = base64.b64encode(pdf.getvalue()).decode()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app), base_url="http://test"
    ) as client:
        request = asyncio.create_task(
            client.post("/parse", json={"pdf_base64": source})
        )
        try:
            assert await asyncio.to_thread(entered.wait, 2)
            assert (await client.get("/health")).status_code == 200
            if cancel_request:
                request.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await request
            else:
                response = await request
                assert response.status_code == 200
                assert response.json()["pages"][0]["error"]
            assert sem.locked()
            assert captured[0]() is not None
            assert captured[0]().flags.owndata
            assert captured[0]()[10, 10, 2] > 240
        finally:
            release.set()
            await backend.aclose(2)
        assert not sem.locked()
        del request
        await asyncio.sleep(0)
        gc.collect()
        assert captured[0]() is None


@pytest.mark.asyncio
async def test_cancelled_preparation_closes_late_result_before_releasing_admission():
    from ocr_server import _Admission

    entered, release = threading.Event(), threading.Event()
    image = Image.new("RGB", (1, 1))
    sem = asyncio.Semaphore(1)
    admission = _Admission(sem, "queue_full", set())
    await admission.acquire(1)

    def work():
        entered.set()
        release.wait(3)
        return [image], []

    task = asyncio.create_task(admission.prepare(work, 2))
    try:
        assert await asyncio.to_thread(entered.wait, 1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        admission.finish()
        assert sem.locked()
        assert image.getpixel((0, 0)) == (0, 0, 0)
    finally:
        release.set()
        await asyncio.wait_for(sem.acquire(), 2)
    with pytest.raises(ValueError):
        image.getpixel((0, 0))


@pytest.mark.asyncio
async def test_parse_document_streams_pages_and_reports_each_one():
    class Pipeline:
        def predict(self, *args, **kwargs):
            raise AssertionError("predict() materializes; predict_iter() streams")

        def predict_iter(self, *args, **kwargs):
            yield SimpleNamespace(markdown="first", json={})
            yield SimpleNamespace(markdown="second", json={})

    seen = []
    backend = PipelineBackend(Settings(), "http://unused", _pipeline=Pipeline())
    image = np.zeros((1, 1, 3), dtype=np.uint8)
    pages = await backend.parse_document(
        [image, image], 1, 5, 10, on_page=lambda page: seen.append(page["markdown"])
    )
    assert [p["markdown"] for p in pages] == ["first", "second"]
    assert seen == ["first", "second"]
    await backend.aclose(1)


@pytest.mark.asyncio
async def test_abandoned_stream_is_closed_without_running_remaining_pages():
    produced = []
    closed = threading.Event()

    class Pipeline:
        def predict_iter(self, *args, **kwargs):
            try:
                produced.append("first")
                yield SimpleNamespace(markdown="first", json={})
                closed.wait(0.3)  # the caller times out meanwhile
                produced.append("second")
                yield SimpleNamespace(markdown="second", json={})
                produced.append("third")
                yield SimpleNamespace(markdown="third", json={})
            finally:
                closed.set()

    seen = []
    backend = PipelineBackend(Settings(), "http://unused", _pipeline=Pipeline())
    image = np.zeros((1, 1, 3), dtype=np.uint8)
    pages = await backend.parse_document(
        [image] * 3, 1, 0.1, 0.1, on_page=lambda page: seen.append(page["markdown"])
    )
    assert seen == ["first"]
    assert pages[0]["markdown"] == "first" and "error" in pages[1]
    await backend.aclose(2)
    assert closed.is_set()
    assert "third" not in produced  # the generator was closed, not drained


# --- quality: layout score, suspect blocks and their second reading ---

STUB = "<table><tr><td>Unit 1</td><td></td></tr></table>"
FULL = (
    "<table>"
    + "".join(
        f"<tr><td>Unit {n}</td><td>{n} bears</td><td>July {n}</td></tr>"
        for n in range(30)
    )
    + "</table>"
)
PAGE = np.zeros((2200, 1700, 3), dtype=np.uint8)
TWO_MEGAPIXELS = 2_007_040


class PaddleBlock:
    """What a PaddleOCRVLBlock exposes to the backend."""

    def __init__(self, label, bbox, content):
        self.label, self.bbox, self.content = label, bbox, content


class PaddlePage:
    """A PaddleX page result: JSON and Markdown are rebuilt on every access."""

    def __init__(self, *blocks, scores=(0.9,)):
        self.blocks = list(blocks)
        self.scores = scores

    def __getitem__(self, key):
        return {"parsing_res_list": self.blocks}[key]

    @property
    def json(self):
        return {
            "res": {
                "width": 1700,
                "height": 2200,
                "layout_det_res": {
                    "boxes": [{"label": "text", "score": s} for s in self.scores]
                },
                "parsing_res_list": [
                    {
                        "block_label": block.label,
                        "block_content": block.content,
                        "block_bbox": block.bbox,
                        "block_id": index,
                        "block_order": index,
                    }
                    for index, block in enumerate(self.blocks)
                ],
            }
        }

    @property
    def markdown(self):
        return {
            "markdown_texts": "\n\n".join(block.content for block in self.blocks),
            "markdown_images": {},
        }


def text_page(text):
    return PaddlePage(PaddleBlock("text", [0, 0, 100, 100], text))


def table_page(content, bbox=(100, 200, 1100, 1200)):
    return PaddlePage(
        PaddleBlock("text", [0, 0, 100, 100], "Intro"),
        PaddleBlock("table", list(bbox), content),
    )


class RereadPipeline:
    """Stream fixed pages; answer a second reading of a region with ``second``."""

    def __init__(self, pages, second=FULL):
        self.pages, self.second, self.rereads = pages, second, []

    def predict_iter(self, arrays, **kwargs):
        yield from self.pages

    def predict(self, crop, **kwargs):
        self.rereads.append((crop.shape, kwargs))
        if isinstance(self.second, Exception):
            raise self.second
        block = {"block_label": kwargs["prompt_label"], "block_content": self.second}
        return [SimpleNamespace(json={"res": {"parsing_res_list": [block]}})]


def reread_backend(pipeline):
    return PipelineBackend(Settings(), "http://unused", _pipeline=pipeline)


NOTE = "Cost of delivery within the city for 12 parcels is EUR 5.00 plus 1.00 tax"
PRICE_ROWS = (
    "<tr><td>Zone</td><td>Service</td><td>Price</td></tr>"
    "<tr><td>City</td><td>Express</td><td>EUR 8.00</td></tr>"
    "<tr><td>City</td><td>Standard</td><td>EUR 5.00</td></tr>"
)
PRICE_TABLE = f"<table>{PRICE_ROWS}</table>"
NOTE_ROW = (
    "<tr><td>Cost of delivery within the city for 12 parcels</td>"
    "<td>is EUR 5.00</td><td>plus 1.00 tax</td></tr>"
)
WITH_NOTE = f"<table>{PRICE_ROWS}{NOTE_ROW}</table>"


def overlapping_note(table=WITH_NOTE, note=NOTE, *, top=225):
    return PaddlePage(
        PaddleBlock("table", [30, 100, 1600, 245], table),
        PaddleBlock("vision_footnote", [30, top, 1500, top + 45], note),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "last_row",
    [
        NOTE_ROW,
        NOTE_ROW.replace(
            "Cost of delivery within the city", "Cst of dalivny wthin tbe cty"
        ),
    ],
    ids=["complete", "partially-visible"],
)
async def test_overlapping_footnote_is_verified_on_small_table_before_replacement(
    last_row,
):
    original = WITH_NOTE.replace(NOTE_ROW, last_row)
    pipeline = RereadPipeline([overlapping_note(original)], second=PRICE_TABLE)
    backend = reread_backend(pipeline)
    try:
        [page] = await backend.parse_document(
            [PAGE], 16, 120, 600, dpi=250, reread=True
        )
    finally:
        await backend.aclose(1)
    assert [b.content for b in page["blocks"]] == [PRICE_TABLE, NOTE]
    assert page["markdown"] == PRICE_TABLE + "\n\n" + NOTE
    [suspect] = page["quality"]["suspects"]
    assert suspect["reason"] == "footnote_overlap"
    assert suspect["reread"] == "kept"
    assert len(pipeline.rereads) == 1
    assert "min_pixels" not in pipeline.rereads[0][1]


@pytest.mark.parametrize(
    "page",
    [
        overlapping_note(top=245),
        overlapping_note(note=NOTE.replace("5.00", "6.00")),
        overlapping_note(note="Another delivery of 12 parcels for 5.00 and 1.00"),
        overlapping_note(table=WITH_NOTE.replace("<td>", '<td colspan="2">', 1)),
        overlapping_note(table=PRICE_TABLE),
    ],
)
def test_distinct_footnote_or_non_plain_grid_is_not_suspect(page):
    result = PipelineBackend._extract_result(page, dpi=250)
    assert not result["quality"]["suspects"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "second,enabled,expected",
    [
        (PRICE_TABLE.replace("5.00", "6.00"), True, "rejected"),
        (PRICE_TABLE.replace("Express", "Regular"), True, "rejected"),
        (PRICE_TABLE.replace("<td>", '<td rowspan="2">', 1), True, "rejected"),
        (WITH_NOTE, True, "rejected"),
        (RuntimeError("unavailable"), True, "skipped"),
        (PRICE_TABLE, False, "off"),
    ],
)
async def test_unconfirmed_overlap_preserves_the_original(second, enabled, expected):
    pipeline = RereadPipeline([overlapping_note()], second=second)
    backend = reread_backend(pipeline)
    try:
        [page] = await backend.parse_document(
            [PAGE], 4, 120, 600, dpi=250, reread=enabled
        )
    finally:
        await backend.aclose(1)
    assert [b.content for b in page["blocks"]] == [WITH_NOTE, NOTE]
    assert page["markdown"] == WITH_NOTE + "\n\n" + NOTE
    assert page["quality"]["suspects"][0]["reread"] == expected
    assert len(pipeline.rereads) == int(enabled)


@pytest.fixture
def form_readings():
    stub = "<table><tr><td>1</td><td>Tax due . .</td></tr></table>"
    incomplete = (
        "<table>"
        + "".join(
            f"<tr><td>{n}</td><td>Year&#x27;s tax</td><td>{n}</td></tr>"
            for n in range(1, 17)
        )
        + "<tr><td>17</td><td>Refund or credit</td><td></td></tr></table>"
    )
    complete = (
        incomplete.replace("</tr>", "<td></td></tr>")
        .replace("Refund or credit", "☐ Refund or ☐ credit")
        .replace("&#x27;", "’")
    )

    return stub, incomplete, complete


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["complete", "failed", "changed"])
async def test_cut_numbered_form_recovers_blank_column_and_checkboxes(
    form_readings, outcome
):
    """A fluent reread can omit both the input column and the controls."""
    stub, incomplete, complete = form_readings
    verification = {
        "complete": complete,
        "failed": RuntimeError("unavailable"),
        "changed": complete.replace("17", "18"),
    }[outcome]

    class FormPipeline(RereadPipeline):
        def predict(self, crop, **kwargs):
            self.second = {2_007_040: incomplete, 1_003_520: verification}[
                kwargs["max_pixels"]
            ]
            return super().predict(crop, **kwargs)

    pipeline = FormPipeline([table_page(stub, bbox=(0, 0, 1500, 1500))])
    backend = reread_backend(pipeline)
    [page] = await backend.parse_document([PAGE], 16, 120, 600, dpi=250, reread=True)
    await backend.aclose(1)

    expected = complete if outcome == "complete" else incomplete
    assert page["blocks"][1].content == expected
    assert expected in page["markdown"]
    assert page["quality"]["suspects"][0]["reread"] == "kept"
    assert [opts["max_pixels"] for _, opts in pipeline.rereads] == [
        2_007_040,
        1_003_520,
    ]


@pytest.mark.asyncio
async def test_form_verification_deadline_preserves_accepted_reread_and_order(
    monkeypatch, form_readings
):
    from ocrserver import pipeline_backend

    monkeypatch.setattr(pipeline_backend, "REREAD_SECONDS", 0.4)
    stub, incomplete, complete = form_readings
    finished = threading.Event()

    class SlowVerification(RereadPipeline):
        def predict(self, crop, **kwargs):
            if self.rereads:
                finished.wait(2)
                self.second = complete
            return super().predict(crop, **kwargs)

    pipeline = SlowVerification([table_page(stub), text_page("next")], incomplete)
    backend = reread_backend(pipeline)
    try:
        pages = await backend.parse_document([PAGE] * 2, 16, 0.6, 1.2, reread=True)
    finally:
        finished.set()
        await backend.aclose(3)

    assert len(pipeline.rereads) == 2
    assert pages[0]["blocks"][1].content == incomplete
    assert pages[0]["quality"]["suspects"][0]["reread"] == "kept"
    assert pages[1]["markdown"] == "next"


def test_extract_result_reports_layout_score_and_suspect_blocks():
    page = table_page(STUB)
    page.scores = (0.31, 0.35, 0.44)

    result = PipelineBackend._extract_result(page)

    assert result["quality"] == {
        "layout_score": 0.35,
        "suspects": [
            {
                "block_id": 1,
                "block_type": "table",
                "reason": "low_density",
                "megapixels": 1.0,
                "chars": len(STUB),
            }
        ],
    }
    scaled = PipelineBackend._extract_result(page, 250)["quality"]["suspects"]
    assert scaled[0]["megapixels"] == 0.64


@pytest.mark.parametrize("layout", [None, [], {"boxes": None}, [{"boxes": []}]])
def test_extract_result_without_layout_boxes_has_no_score(layout):
    data = {} if layout is None else {"res": {"layout_det_res": layout}}

    result = PipelineBackend._extract_result(SimpleNamespace(markdown="x", json=data))

    assert result["quality"] == {"layout_score": None, "suspects": []}


@pytest.mark.asyncio
async def test_suspect_table_is_read_again_and_the_kept_reading_replaces_it():
    pipeline = RereadPipeline([text_page("one"), table_page(STUB), text_page("three")])
    backend = reread_backend(pipeline)
    seen = []

    pages = await backend.parse_document(
        [PAGE] * 3,
        1,
        120,
        600,
        reread=True,
        on_page=lambda page: seen.append(page["markdown"]),
    )

    ((shape, options),) = pipeline.rereads
    assert shape == (1000, 1000, 3)
    assert options == {
        "temperature": 0.0,
        "use_layout_detection": False,
        "prompt_label": "table",
        "min_pixels": TWO_MEGAPIXELS,
        "max_pixels": TWO_MEGAPIXELS,
    }
    assert pages[1]["blocks"][1].content == FULL
    assert FULL in pages[1]["markdown"] and STUB not in pages[1]["markdown"]
    assert pages[1]["quality"]["suspects"] == [
        {
            "block_id": 1,
            "block_type": "table",
            "reason": "low_density",
            "megapixels": 1.0,
            "chars": len(STUB),
            "reread": "kept",
        }
    ]
    assert [page["markdown"] for page in pages][::2] == ["one", "three"]
    assert seen == [page["markdown"] for page in pages]
    await backend.aclose(1)


@pytest.mark.asyncio
async def test_large_list_block_is_read_again_as_text_without_enlarging():
    listing = "\n".join(f"{n} CFR {n}.....{60000 + n}" for n in range(150))
    page = PaddlePage(PaddleBlock("content", [0, 0, 1500, 1400], "Contents ..."))
    pipeline = RereadPipeline([page], second=listing)
    backend = reread_backend(pipeline)

    pages = await backend.parse_document([PAGE], 1, 120, 600, reread=True)

    ((shape, options),) = pipeline.rereads
    assert shape == (1400, 1500, 3)
    assert options["prompt_label"] == "ocr"
    assert options["max_pixels"] == TWO_MEGAPIXELS and "min_pixels" not in options
    assert pages[0]["blocks"][0].content == listing
    assert pages[0]["quality"]["suspects"][0]["reason"] == "cut_repetition"
    await backend.aclose(1)


@pytest.mark.asyncio
async def test_second_reading_that_is_no_better_leaves_the_first():
    pipeline = RereadPipeline([table_page(STUB)], second=STUB)
    backend = reread_backend(pipeline)

    pages = await backend.parse_document([PAGE], 1, 120, 600, reread=True)

    assert len(pipeline.rereads) == 1
    assert pages[0]["blocks"][1].content == STUB
    assert STUB in pages[0]["markdown"]
    assert pages[0]["quality"]["suspects"][0]["reread"] == "rejected"
    await backend.aclose(1)


@pytest.mark.asyncio
async def test_failed_second_reading_keeps_the_page():
    pipeline = RereadPipeline([table_page(STUB)], second=RuntimeError("vllm"))
    backend = reread_backend(pipeline)

    pages = await backend.parse_document([PAGE], 1, 120, 600, reread=True)

    assert "error" not in pages[0]
    assert pages[0]["blocks"][1].content == STUB
    assert pages[0]["quality"]["suspects"][0]["reread"] == "skipped"
    await backend.aclose(1)


@pytest.mark.asyncio
async def test_second_reading_is_made_only_on_request():
    pipeline = RereadPipeline([table_page(STUB)])
    backend = reread_backend(pipeline)

    pages = await backend.parse_document([PAGE], 1, 120, 600)

    assert pipeline.rereads == []
    assert pages[0]["blocks"][1].content == STUB
    assert pages[0]["quality"]["suspects"][0]["reread"] == "off"
    await backend.aclose(1)


@pytest.mark.asyncio
async def test_second_reading_is_skipped_without_time_left():
    pipeline = RereadPipeline([table_page(STUB)])
    backend = reread_backend(pipeline)

    pages = await backend.parse_document([PAGE], 1, 5, 10, reread=True)

    assert pipeline.rereads == []
    assert pages[0]["blocks"][1].content == STUB
    assert pages[0]["quality"]["suspects"][0]["reread"] == "skipped"
    await backend.aclose(1)


@pytest.mark.asyncio
async def test_document_without_suspect_blocks_streams_as_before():
    delivered = threading.Event()
    waited = []

    class Pipeline(RereadPipeline):
        def predict_iter(self, arrays, **kwargs):
            yield self.pages[0]
            # The first page reaches the caller before the second is read.
            waited.append(delivered.wait(2))
            yield self.pages[1]

    pipeline = Pipeline([text_page("one"), table_page(FULL)])
    backend = reread_backend(pipeline)

    pages = await backend.parse_document(
        [PAGE] * 2, 1, 120, 600, reread=True, on_page=lambda page: delivered.set()
    )

    assert waited == [True]
    assert pipeline.rereads == []
    assert [page["quality"]["suspects"] for page in pages] == [[], []]
    assert pages[1]["blocks"][1].content == FULL
    await backend.aclose(1)


@pytest.mark.asyncio
async def test_pages_before_a_suspect_one_are_not_held_back():
    delivered = threading.Event()
    waited = []

    class Pipeline(RereadPipeline):
        def predict_iter(self, arrays, **kwargs):
            yield self.pages[0]
            waited.append(delivered.wait(2))
            yield from self.pages[1:]

    pipeline = Pipeline([text_page("one"), table_page(STUB), text_page("three")])
    backend = reread_backend(pipeline)

    pages = await backend.parse_document(
        [PAGE] * 3, 1, 120, 600, reread=True, on_page=lambda page: delivered.set()
    )

    assert waited == [True]
    assert [page["markdown"].split("\n")[0] for page in pages] == [
        "one",
        "Intro",
        "three",
    ]
    await backend.aclose(1)


@pytest.mark.asyncio
async def test_held_pages_are_delivered_when_the_deadline_falls_in_a_stream_gap(
    monkeypatch,
):
    from ocrserver import pipeline_backend

    monkeypatch.setattr(pipeline_backend, "REREAD_SECONDS", 0.4)
    closed = threading.Event()

    class Pipeline(RereadPipeline):
        def predict_iter(self, arrays, **kwargs):
            try:
                yield self.pages[0]  # suspect: held, 1.2 s are left
                yield self.pages[1]  # held behind it
                closed.wait(1.6)  # no third page before the deadline
            finally:
                closed.set()

    pipeline = Pipeline([table_page(STUB), text_page("two")])
    backend = reread_backend(pipeline)

    pages = await backend.parse_document([PAGE] * 3, 1, 0.4, 1.2, reread=True)

    assert ["error" in page for page in pages] == [False, False, True]
    assert pages[0]["blocks"][1].content == STUB
    assert pages[0]["quality"]["suspects"][0]["reread"] == "skipped"
    assert pages[1]["markdown"] == "two"
    await backend.aclose(3)
    assert pipeline.rereads == []


@pytest.mark.asyncio
async def test_second_reading_that_outlives_the_budget_costs_no_page(monkeypatch):
    from ocrserver import pipeline_backend

    monkeypatch.setattr(pipeline_backend, "REREAD_SECONDS", 0.4)
    finished = threading.Event()

    class Pipeline(RereadPipeline):
        def predict(self, crop, **kwargs):
            finished.wait(1.6)  # the second reading runs past the deadline
            return super().predict(crop, **kwargs)

    pipeline = Pipeline([table_page(STUB), text_page("two"), text_page("three")])
    backend = reread_backend(pipeline)

    pages = await backend.parse_document([PAGE] * 3, 1, 0.4, 1.2, reread=True)

    assert ["error" in page for page in pages] == [False, False, False]
    # The late second reading is dropped: the page keeps its first one.
    assert pages[0]["blocks"][1].content == STUB
    assert pages[0]["quality"]["suspects"][0]["reread"] == "skipped"
    assert [page["markdown"] for page in pages[1:]] == ["two", "three"]
    finished.set()
    await backend.aclose(3)
    assert len(pipeline.rereads) == 1
    assert pages[0]["quality"]["suspects"][0]["reread"] == "skipped"


@pytest.mark.asyncio
async def test_failure_while_applying_a_second_reading_keeps_every_page():
    class Unwritable(PaddlePage):
        def __getitem__(self, key):
            raise KeyError(key)

    flagged = Unwritable(
        PaddleBlock("text", [0, 0, 100, 100], "Intro"),
        PaddleBlock("table", [100, 200, 1100, 1200], STUB),
    )
    pipeline = RereadPipeline([flagged, text_page("two")])
    backend = reread_backend(pipeline)

    pages = await backend.parse_document([PAGE] * 2, 1, 120, 600, reread=True)

    assert len(pipeline.rereads) == 1
    assert ["error" in page for page in pages] == [False, False]
    assert pages[0]["blocks"][1].content == STUB
    assert pages[0]["quality"]["suspects"][0]["reread"] == "skipped"
    assert pages[1]["markdown"] == "two"
    await backend.aclose(1)


@pytest.mark.asyncio
async def test_page_results_are_kept_only_for_pages_read_again():
    import gc
    import weakref

    waiting = []
    alive = []

    class Pipeline(RereadPipeline):
        def predict_iter(self, arrays, **kwargs):
            yield table_page(STUB)
            page = text_page("two")  # held behind the suspect page
            waiting.append(weakref.ref(page))
            yield page
            del page
            yield text_page("three")

        def predict(self, crop, **kwargs):
            gc.collect()
            alive.append(waiting[0]() is not None)
            return super().predict(crop, **kwargs)

    pipeline = Pipeline([])
    backend = reread_backend(pipeline)

    pages = await backend.parse_document([PAGE] * 3, 1, 120, 600, reread=True)

    assert [page["markdown"].split("\n")[0] for page in pages] == [
        "Intro",
        "two",
        "three",
    ]
    # The PaddleX result of a page with nothing to read again was let go.
    assert alive == [False]
    await backend.aclose(1)


@pytest.mark.asyncio
async def test_pages_held_for_a_second_reading_survive_a_failing_stream():
    class Pipeline(RereadPipeline):
        def predict_iter(self, arrays, **kwargs):
            yield self.pages[0]
            raise RuntimeError("vllm went away")

    pipeline = Pipeline([table_page(STUB)])
    backend = reread_backend(pipeline)

    pages = await backend.parse_document([PAGE] * 2, 1, 120, 600, reread=True)

    assert "error" not in pages[0] and pages[0]["blocks"][1].content == STUB
    assert pages[0]["quality"]["suspects"][0]["reread"] == "skipped"
    assert "vllm went away" in pages[1]["error"]
    assert pipeline.rereads == []
    await backend.aclose(1)


@pytest.mark.asyncio
async def test_departed_caller_gets_no_second_reading():
    yielded = threading.Event()
    departed = threading.Event()

    class Pipeline(RereadPipeline):
        def predict_iter(self, arrays, **kwargs):
            yield self.pages[0]  # suspect: held for a second reading
            yielded.set()
            departed.wait(5)  # the stream ends only after the caller left

    pipeline = Pipeline([table_page(STUB)])
    backend = reread_backend(pipeline)

    call = asyncio.ensure_future(
        backend.parse_document([PAGE] * 2, 1, 120, 600, reread=True)
    )
    assert await asyncio.to_thread(yielded.wait, 5)
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call
    departed.set()

    await backend.aclose(5)
    assert pipeline.rereads == []


@pytest.mark.parametrize(
    ("mode", "dpi", "expected"),
    [
        ("auto", None, True),
        ("auto", 250, False),
        ("on", 250, True),
        ("on", None, True),
        ("off", None, False),
        ("off", 250, False),
    ],
)
def test_rectify_policy(mode, dpi, expected):
    assert rectify_for(mode, dpi) is expected


class RecordingPipeline:
    """Record the keyword arguments of every Paddle predict call."""

    def __init__(self):
        self.kwargs = []

    def predict_iter(self, arrays, **kwargs):
        self.kwargs.append(kwargs)
        for _ in arrays:
            yield SimpleNamespace(markdown="page", json={})

    def predict(self, array, **kwargs):
        self.kwargs.append(kwargs)
        return [SimpleNamespace(markdown="page", json={})]


@pytest.mark.parametrize(("dpi", "expected"), [(None, True), (250, False)])
async def test_parse_document_passes_the_policy_to_paddle(dpi, expected):
    pipeline = RecordingPipeline()
    backend = PipelineBackend(
        Settings(layout_rectify="auto"), "http://unused", _pipeline=pipeline
    )
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    await backend.parse_document([image], 1, 5, 10, dpi=dpi)
    assert pipeline.kwargs[0]["use_layout_deform"] is expected
    await backend.aclose(1)


async def test_parse_page_applies_the_image_policy():
    pipeline = RecordingPipeline()
    backend = PipelineBackend(
        Settings(layout_rectify="auto"), "http://unused", _pipeline=pipeline
    )
    await backend.parse_page(np.zeros((4, 4, 3), dtype=np.uint8), 1, 5)
    assert pipeline.kwargs[0]["use_layout_deform"] is True
    await backend.aclose(1)


def _geometry_result(model_settings=None, warp_params=None, blocks=()):
    """A fake PaddleX page result carrying rectification metadata."""
    layout = {"boxes": []}
    if warp_params is not None:
        layout["warp_params"] = warp_params
    res = {"parsing_res_list": list(blocks), "layout_det_res": layout}
    if model_settings is not None:
        res["model_settings"] = model_settings
    return SimpleNamespace(markdown="", json={"res": res})


def test_geometry_reports_requested_flag_and_five_warp_params():
    page = PipelineBackend._extract_result(
        _geometry_result({"use_layout_deform": True}, [3.5, 0.97, 0.4, 0.01, 0.0])
    )
    assert page["geometry"] == {
        "rectify_requested": True,
        "warp_params": [3.5, 0.97, 0.4, 0.01, 0.0],
    }


def test_non_finite_warp_params_become_null_and_json_stays_valid():
    import json
    import math

    page = PipelineBackend._extract_result(
        _geometry_result(
            {"use_layout_deform": True}, [math.nan, 0.95, math.inf, 0.0, -math.inf]
        )
    )
    assert page["geometry"]["warp_params"] == [None, 0.95, None, 0.0, None]
    json.dumps(page["geometry"], allow_nan=False)


def test_quarter_turn_page_keeps_bbox_and_polygon_in_received_coordinates():
    quad = [[100, 50], [400, 50], [400, 900], [100, 900]]
    page = PipelineBackend._extract_result(
        _geometry_result(
            {"use_layout_deform": True},
            [90.0, 0.95, 0.0, 0.0, 0.0],
            [
                {
                    "block_label": "text",
                    "block_bbox": [100, 50, 400, 900],
                    "block_quad": quad,
                }
            ],
        )
    )
    assert page["blocks"][0].bbox == [100.0, 50.0, 400.0, 900.0]
    assert page["blocks"][0].polygon == quad


def test_geometry_absent_when_paddle_reports_nothing():
    assert PipelineBackend._extract_result(_geometry_result())["geometry"] is None


def test_geometry_without_warp_params_keeps_the_request_flag():
    page = PipelineBackend._extract_result(
        _geometry_result({"use_layout_deform": False})
    )
    assert page["geometry"] == {"rectify_requested": False, "warp_params": None}


# A 500 x 500 table (0.25 megapixels, the smallest judged) needs 125 characters
# to pass the density rule. The first reading ends in a cut dot leader.
CUT_FIRST = "<table><tr><td>" + "a" * 86 + " . .</td></tr></table>"
SHORT_SECOND = "<table><tr><td>" + "b" * 72 + "</td></tr></table>"
MARKED = "<|TEXT_START|>{}<|TEXT_END|>"


@pytest.mark.asyncio
async def test_second_look_judges_the_reading_without_text_markers():
    """Markers must not make a shorter, sparser second reading win (audit 07:05)."""
    assert (len(CUT_FIRST), len(SHORT_SECOND)) == (123, 105)
    pipeline = RereadPipeline(
        [table_page(CUT_FIRST, bbox=(100, 200, 600, 700))],
        second=MARKED.format(SHORT_SECOND),
    )
    backend = reread_backend(pipeline)

    [page] = await backend.parse_document([PAGE], 1, 120, 600, reread=True)

    assert [s["reread"] for s in page["quality"]["suspects"]] == ["rejected"]
    assert page["blocks"][1].content == CUT_FIRST
    await backend.aclose(1)


@pytest.mark.asyncio
async def test_kept_second_reading_is_stored_without_text_markers():
    pipeline = RereadPipeline([table_page(STUB)], second=MARKED.format(FULL))
    backend = reread_backend(pipeline)

    [page] = await backend.parse_document([PAGE], 1, 120, 600, reread=True)

    assert [s["reread"] for s in page["quality"]["suspects"]] == ["kept"]
    assert page["blocks"][1].content == FULL
    await backend.aclose(1)


@pytest.mark.asyncio
async def test_second_look_reads_the_region_returned_by_region_crop(monkeypatch):
    """The second reading reuses the first reading's crop geometry (page_geometry)."""
    calls = []
    region = np.full((37, 53, 3), 255, dtype=np.uint8)

    def fake_region_crop(page, block, geometry):
        calls.append((page.shape, block.type, geometry))
        return region

    monkeypatch.setattr("ocrserver.pipeline_backend.region_crop", fake_region_crop)
    pipeline = RereadPipeline([table_page(STUB)])
    backend = reread_backend(pipeline)

    await backend.parse_document([PAGE], 1, 120, 600, reread=True)

    assert [(block_type, geometry) for _, block_type, geometry in calls] == [
        ("table", None)
    ]
    ((shape, _options),) = pipeline.rereads
    assert shape == (37, 53, 3)
    await backend.aclose(1)


@pytest.mark.asyncio
async def test_a_failed_crop_of_one_block_leaves_the_page_other_rereads(monkeypatch):
    calls = []

    def fail_first(page, block, geometry):
        calls.append(tuple(block.bbox))
        if len(calls) == 1:
            raise RuntimeError("degenerate quad")
        return np.full((37, 53, 3), 255, dtype=np.uint8)

    monkeypatch.setattr("ocrserver.pipeline_backend.region_crop", fail_first)
    page = PaddlePage(
        PaddleBlock("table", [100, 200, 1100, 1200], STUB),
        PaddleBlock("table", [100, 1300, 1100, 2100], STUB),
    )
    pipeline = RereadPipeline([page])
    backend = reread_backend(pipeline)

    [result] = await backend.parse_document([PAGE], 1, 120, 600, reread=True)

    assert len(calls) == 2
    assert len(pipeline.rereads) == 1
    # "skipped": the reading failed (quality docstring), the first one stays.
    assert [s["reread"] for s in result["quality"]["suspects"]] == ["skipped", "kept"]
    assert result["blocks"][1].content == FULL
    await backend.aclose(1)


def test_skip_png(monkeypatch):
    from types import SimpleNamespace
    import ocrserver.pipeline_backend as backend

    def unexpected(image):
        raise AssertionError("PNG encoding was not requested")

    monkeypatch.setattr(backend, "image_to_png_bytes", unexpected)
    res = SimpleNamespace(
        markdown={"markdown_texts": "abc", "markdown_images": {"a": object()}},
        json={},
    )
    page = backend.PipelineBackend._extract_result(res, encode_images=False)
    assert page["images"] == [] and page["markdown"] == "abc"
