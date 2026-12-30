"""PaddleOCRVL pipeline wrapper and blocks normalization."""

from __future__ import annotations

import asyncio
import io
import logging
import math
import threading
from contextvars import copy_context
import time
from collections.abc import Callable
from typing import Any

import numpy as np
from PIL import Image

from ocrserver import layout_filter, quality
from ocrserver.config import Settings
from ocrserver.cpu_backend import CpuPage, UnchangedGrid, cpu_stream, document_options
from ocrserver.cpu_evidence import batch_context, native_event, native_log
from ocrserver.element_ocr import check_pixel_limit, strip_text_markers, upright_rgb
from ocrserver.metrics import GPU_PIPELINE_SECONDS
from ocrserver.page_geometry import region_crop
from ocrserver.schemas import PIPELINE_VERSION, Block

logger = logging.getLogger(__name__)

# Second readings are made only while more than this much of a call's budget is
# left; then the pages still waiting go out with their first reading. It leaves
# the caller time to collect them. A second reading that loops again runs to
# the token cap: 25 s on the 8 GB card it was measured on.
REREAD_SECONDS = 60.0


def _read_crop(
    pipeline: Any, crop: np.ndarray, label: str, options: dict[str, int]
) -> str:
    """Read an already oriented region without layout or length-inflating markers."""
    results = list(
        pipeline.predict(
            crop,
            temperature=0.0,
            use_layout_detection=False,
            prompt_label="table" if label == "table" else "ocr",
            **options,
        )
    )
    data = results[0].json
    data = data.get("res", data)
    return strip_text_markers(data["parsing_res_list"][0].get("block_content") or "")


def to_bgr_ndarray(image: bytes | Image.Image | np.ndarray) -> np.ndarray:
    """Normalize a page to BGR; ndarray inputs must already be BGR uint8."""
    if isinstance(image, np.ndarray):
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("page arrays must be BGR uint8 with three channels")
        return image
    if isinstance(image, bytes):
        with Image.open(io.BytesIO(image)) as decoded:
            check_pixel_limit(decoded)
            return to_bgr_ndarray(decoded)
    converted = upright_rgb(image)
    try:
        return np.array(converted)[:, :, ::-1].copy()
    finally:
        converted.close()


def rectify_for(mode: str, dpi: int | None) -> bool:
    """Whether to request PP-DocLayoutV4 page rectification for a page.

    ``mode`` is ``Settings.layout_rectify``. ``dpi`` is the resolution a PDF
    or converted Office page was rasterized at, ``None`` for an image
    upload: ``auto`` requests rectification for images only, ``on`` always,
    ``off`` never. Paddle still decides per page whether to apply it.
    """
    return mode == "on" or (mode == "auto" and dpi is None)


def _geometry(res_data: dict, layout: Any) -> dict | None:
    """Page rectification provenance from a PaddleX page result, or ``None``.

    ``model_settings.use_layout_deform`` says whether rectification was
    requested; ``layout_det_res.warp_params`` holds PP-DocLayoutV4's five
    page estimates ``[roll_deg, quadrant_conf, shear_deg, kx, ky]``. Each
    non-finite estimate becomes ``None`` so the response stays valid JSON;
    any other shape is dropped rather than failing the page.
    """
    model_settings = res_data.get("model_settings")
    requested = (
        model_settings.get("use_layout_deform")
        if isinstance(model_settings, dict)
        else None
    )
    raw = layout.get("warp_params") if isinstance(layout, dict) else None
    warp = None
    if raw is not None:
        try:
            values = [float(value) for value in raw]
        except (TypeError, ValueError):
            values = []
        if len(values) == 5:
            warp = [value if math.isfinite(value) else None for value in values]
        else:
            logger.warning("ignoring malformed layout warp_params")
    if requested is None and warp is None:
        return None
    return {"rectify_requested": bool(requested), "warp_params": warp}


def _points(value: list) -> list[list[float]]:
    """Vertices as ``[[x, y], ...]`` from pairs or a flat ``[x1, y1, x2, ...]``."""
    if value and not isinstance(value[0], (list, tuple)):
        value = [value[i : i + 2] for i in range(0, len(value) - 1, 2)]
    return [[float(x), float(y)] for x, y in value]


def _rectangle(points: list) -> list[float]:
    """Axis-aligned ``[x1, y1, x2, y2]`` enclosing the given vertices."""
    vertices = _points(points)
    xs = [x for x, _ in vertices]
    ys = [y for _, y in vertices]
    return [min(xs), min(ys), max(xs), max(ys)]


def normalize_blocks(raw_blocks: list[dict]) -> list[Block]:
    """Map pipeline JSON blocks to the stable Block schema.

    Unknown labels pass through verbatim (non-exhaustive enum by design).

    Geometry: ``bbox`` is always the rectangle ``[x1, y1, x2, y2]``, in the
    pixels of the page the layout model received. PP-DocLayoutV4 regresses a
    quadrilateral per region; PaddleX serializes it as ``block_quad`` and, when
    a contour exists, ``block_polygon_points``. ``polygon`` keeps the contour
    when present, otherwise the quadrilateral. A ``block_bbox`` carrying flat
    or paired vertices becomes its enclosing rectangle and, when no
    more specific geometry exists, also the block's ``polygon``; a block with
    no rectangle at all gets the one enclosing its polygon. Coordinates
    are kept as Paddle gave them, even outside the page: they are provenance.
    """
    blocks: list[Block] = []
    for i, raw in enumerate(raw_blocks):
        # PaddleOCR-VL emits block_label/block_content/block_bbox; keep the
        # generic label/coordinate/bbox keys as fallbacks.
        coord = raw.get("block_bbox") or raw.get("coordinate") or raw.get("bbox") or []
        quad = raw.get("block_quad")
        polygon = raw.get("block_polygon_points") or (_points(quad) if quad else None)
        if len(coord) > 4 or (coord and isinstance(coord[0], (list, tuple))):
            bbox = _rectangle(coord)
            polygon = polygon or _points(coord)
        elif coord:
            bbox = [float(c) for c in coord]
        else:
            bbox = _rectangle(polygon) if polygon else []
        if "block_order" in raw:
            order = raw["block_order"]
        else:
            order = raw.get("order", i)
        blocks.append(
            Block(
                type=raw.get("block_label") or raw.get("label", "unknown"),
                bbox=bbox,
                content=strip_text_markers(
                    raw.get("block_content", raw.get("content", "")) or ""
                ),
                order=int(order) if order is not None else None,
                block_id=raw.get("block_id"),
                group_id=raw.get("group_id"),
                global_block_id=raw.get("global_block_id"),
                global_group_id=raw.get("global_group_id"),
                polygon=polygon or None,
            )
        )
    return blocks


def image_to_png_bytes(image: Any) -> bytes:
    """Encode a Paddle markdown crop as PNG without changing its colours."""
    if isinstance(image, bytes):
        pil_image = Image.open(io.BytesIO(image))
        owns_image = True
    elif isinstance(image, Image.Image):
        pil_image = image
        owns_image = False
    elif isinstance(image, np.ndarray):
        array = image
        if array.ndim == 3 and array.shape[2] == 3:
            array = array[:, :, ::-1]
        elif array.ndim == 3 and array.shape[2] == 4:
            array = array[:, :, [2, 1, 0, 3]]
        pil_image = Image.fromarray(np.ascontiguousarray(array))
        owns_image = True
    else:
        raise TypeError(f"unsupported markdown image type: {type(image)!r}")
    output = io.BytesIO()
    try:
        pil_image.save(output, format="PNG", optimize=True)
    finally:
        if owns_image:
            pil_image.close()
    return output.getvalue()


def _block_id(block: Block, position: int) -> int:
    """PaddleX numbers a page's blocks by position; fall back to it."""
    return position if block.block_id is None else block.block_id


def _page_dimension(value: Any) -> int | None:
    if isinstance(value, list):
        value = value[0] if value else None
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


class PipelineBackend:
    """Wraps PaddleOCRVL with vl_rec_backend='vllm-server'."""

    def __init__(
        self,
        settings: Settings,
        vllm_url: str,
        vl_inflight: asyncio.Semaphore | None = None,
        _pipeline: Any | None = None,
        vl_lanes: int | None = None,
        layout_threads: int | None = None,
    ) -> None:
        """Configure lazy pipeline construction and serialized native inference.

        Args:
            settings: API limits and default pipeline concurrency settings.
            vllm_url: OpenAI-compatible endpoint used by the VL recognizer.
            vl_inflight: Optional shared admission semaphore for native workers.
            _pipeline: Optional injected pipeline for isolated inference tests.
            vl_lanes: Explicit block-recognition concurrency, overriding settings.
            layout_threads: Explicit local layout thread count, overriding settings.
        """
        self._settings = settings
        self._vllm_url = vllm_url
        self._vl_inflight = vl_inflight
        self._pipeline = _pipeline
        # Real concurrency knobs. vl_lanes bounds how many block-level VL
        # requests paddleocr fires at vLLM concurrently (its genai client uses
        # asyncio.Semaphore(vl_rec_max_concurrency)); layout_threads sets paddle
        # CPU intra-op threads for the local layout model.
        self._vl_lanes = vl_lanes if vl_lanes is not None else settings.vl_lanes
        self._layout_threads = (
            layout_threads if layout_threads is not None else settings.layout_threads
        )
        # paddle's AnalysisPredictor (local layout model) is NOT thread-safe;
        # concurrent predict() calls on the shared pipeline segfault. Serialize
        # every predict through this lock.
        self._predict_lock = threading.Lock()
        self._workers: set[asyncio.Task] = set()
        self._closing = False

    async def _start_worker(self, work: Callable[[], Any]) -> asyncio.Task:
        """Admit native work and retain its slot until its thread exits.

        A daemon thread permits bounded application shutdown even when a
        native library hangs. Cancellation of a caller never cancels work.
        """
        if self._closing:
            raise RuntimeError("pipeline is closing")
        if self._vl_inflight is not None:
            await self._vl_inflight.acquire()
        if self._closing:
            if self._vl_inflight is not None:
                self._vl_inflight.release()
            raise RuntimeError("pipeline is closing")
        loop = asyncio.get_running_loop()
        completed = loop.create_future()
        log = native_log()

        def finish(outcome: tuple[bool, Any]) -> None:
            if self._vl_inflight is not None:
                self._vl_inflight.release()
            native_event(log, "idle")
            if not completed.done():
                completed.set_result(outcome)

        def run() -> None:
            try:
                native_event(log, "admitted")
                outcome = (True, work())
            except BaseException as exc:  # noqa: BLE001 - forward native worker failures
                outcome = (False, exc)
            try:
                loop.call_soon_threadsafe(finish, outcome)
            except RuntimeError:
                # The bounded shutdown expired and the event loop is closed.
                pass

        async def wait_for_worker() -> Any:
            success, value = await asyncio.shield(completed)
            if not success:
                raise value
            return value

        def consume(task: asyncio.Task) -> None:
            self._workers.discard(task)
            if not task.cancelled():
                task.exception()

        task = asyncio.create_task(wait_for_worker())
        self._workers.add(task)
        task.add_done_callback(consume)
        try:
            threading.Thread(
                target=copy_context().run, args=(run,), daemon=True, name="ocr-pipeline"
            ).start()
        except BaseException as exc:
            finish((False, exc))
            raise
        return task

    async def wait_idle(self) -> None:
        """Wait for admitted native work without closing future admission."""
        if self._workers:
            await asyncio.wait(tuple(self._workers))

    async def aclose(self, timeout: float) -> bool:
        """Stop admission; return whether native workers drained within timeout."""
        self._closing = True
        if self._workers:
            _, pending = await asyncio.wait(tuple(self._workers), timeout=timeout)
            if pending:
                logger.warning(
                    "shutdown left %d native OCR workers running", len(pending)
                )
            return not pending
        return True

    async def initialize(self, timeout: float) -> None:
        """Load the calibration predictor before the first page deadline starts."""

        def load() -> None:
            with self._predict_lock:
                self._ensure_pipeline()

        async with asyncio.timeout(timeout):
            await asyncio.shield(await self._start_worker(load))

    def _ensure_pipeline(self) -> Any:
        if self._pipeline is not None:
            return self._pipeline
        from paddleocr import PaddleOCRVL

        # A weaker text box must not take a confident table's place in
        # PaddleX's overlap filter (layout_filter); wrapped before any page.
        layout_filter.install()

        # PaddleOCR forwards this common option to the local PaddleX CPU
        # engine. Keep it per pipeline so tuning candidates remain independent;
        # omitting it preserves PaddleOCR's own default (currently 10).
        options = (
            document_options(self._settings)
            if self._settings.cpu_only
            else dict(
                vl_rec_backend="vllm-server", vl_rec_max_concurrency=self._vl_lanes
            )
        )
        if self._layout_threads is not None and not self._settings.cpu_only:
            options["cpu_threads"] = self._layout_threads
        self._pipeline = PaddleOCRVL(
            pipeline_version=PIPELINE_VERSION,
            # Pin every optional stage so a changed PaddleOCR default cannot
            # change SDM's output silently. Page rectification
            # (PP-DocLayoutV4 deformation head) is chosen per predict call;
            # this only fixes the inherited default. Chart and seal regions
            # stay images, as in 1.6. UVDoc unwarping and whole-page
            # orientation classification stay off: they would change the
            # raster the layout boxes refer to.
            use_layout_deform=False,
            use_chart_recognition=False,
            use_seal_recognition=False,
            use_doc_unwarping=False,
            use_doc_orientation_classify=False,
            vl_rec_server_url=self._vllm_url,
            # Must match vLLM's --served-model-name; otherwise paddleocr sends
            # the local model name ("PaddleOCR-VL-1.8-0.9B") and vLLM 404s, which
            # crashes the native vlm worker under concurrency.
            vl_rec_api_model_name=self._settings.vllm_served_model,
            **options,
        )
        return self._pipeline

    @staticmethod
    def _extract_result(
        res: Any, dpi: int | None = None, *, encode_images: bool = True
    ) -> dict:
        """Turn a PaddleX page result into the page dict the API works with.

        ``quality`` carries what ocrserver.quality finds: the median score of
        the layout boxes, and the table or list blocks that look like a reading
        loop. ``dpi`` is the resolution the page was rendered at, if any.
        """
        markdown_result = getattr(res, "markdown", "") or ""
        markdown_images: dict = {}
        if isinstance(markdown_result, dict):
            # PaddleOCR-VL returns a MarkdownResult dict; the text is
            # under "markdown_texts".
            markdown = strip_text_markers(
                markdown_result.get("markdown_texts", "") or ""
            )
            if encode_images:
                markdown_images = markdown_result.get("markdown_images", {}) or {}
        else:
            markdown = strip_text_markers(str(markdown_result))
        raw_json = getattr(res, "json", {}) or {}
        res_data = raw_json.get("res", raw_json) if isinstance(raw_json, dict) else {}
        raw_blocks = res_data.get("parsing_res_list") or res_data.get("blocks", [])
        images: list[dict] = []
        for name, image in markdown_images.items():
            try:
                images.append({"name": str(name), "png": image_to_png_bytes(image)})
            except (OSError, TypeError, ValueError):
                logger.warning("could not encode Paddle markdown image %s", name)
        blocks = normalize_blocks(raw_blocks)
        suspects = []
        for position, block in enumerate(blocks):
            reason = quality.suspect_reason(block.type, block.bbox, block.content, dpi)
            if not reason and block.type == "table" and position + 1 < len(blocks):
                note = blocks[position + 1]
                if note.type == "vision_footnote" and quality.overlaps_footnote(
                    block.bbox, block.content, note.bbox, note.content
                ):
                    reason = "footnote_overlap"
            if reason:
                suspects.append(
                    {
                        "block_id": _block_id(block, position),
                        "block_type": block.type,
                        "reason": reason,
                        "megapixels": round(quality.megapixels(block.bbox, dpi), 3),
                        "chars": len(block.content),
                    }
                )
        layout = res_data.get("layout_det_res")
        boxes = layout.get("boxes") if isinstance(layout, dict) else None
        score = quality.layout_score(boxes or [])
        return {
            "markdown": markdown,
            "blocks": blocks,
            "images": images,
            "width": _page_dimension(res_data.get("width")),
            "height": _page_dimension(res_data.get("height")),
            "geometry": _geometry(res_data, layout),
            "quality": {
                "layout_score": None if score is None else round(score, 3),
                "suspects": suspects,
            },
        }

    def _second_look(
        self,
        pipeline: Any,
        array: np.ndarray,
        res: Any,
        page: dict,
        dpi: int | None,
        wanted: Callable[[], bool],
        save_recovery: Callable[[dict], None],
        encode_images: bool = True,
        cpu: CpuPage | None = None,
    ) -> dict:
        """Recover suspect blocks, checking ambiguous numbered forms in isolation.

        Runs after the stream ended, under the predict lock: only then is a
        second predict safe. Each crop is read without layout detection, at the
        size quality.reread_options gives. A reading quality.keeps_reread
        accepts is written into the PaddleX block, and the page is extracted
        again so that blocks and Markdown both carry it; anything else leaves
        the first reading. ``reread`` on each suspect says which: ``kept``,
        ``rejected`` or ``skipped`` (the reading failed, or ``wanted`` said the
        page no longer waits for it). ``page`` itself is never changed: it is
        the first reading, which parse_document may deliver at any moment.
        """
        positions = {
            _block_id(block, position): position
            for position, block in enumerate(page["blocks"])
        }
        suspects = [dict(suspect) for suspect in page["quality"]["suspects"]]

        def recovered_page() -> dict:
            result = self._extract_result(res, dpi, encode_images=encode_images)
            result["quality"] = {
                **page["quality"],
                "suspects": [dict(s) for s in suspects],
            }
            return cpu.snapshot(result) if cpu else result

        kept = False
        for suspect in suspects:
            if not wanted():
                break
            block_id = suspect["block_id"]
            position = positions[block_id]
            if cpu:
                check_key = f"reread:{cpu.index}:{block_id}"
            block = page["blocks"][position]
            # One block's failure, its crop included, keeps its first reading
            # and leaves the page's other suspects to be read again.
            try:
                # Same region, orientation and rectification as the first
                # reading.
                crop = region_crop(array, block, page.get("geometry"))
                if not crop.size:
                    continue
                options = (
                    {"max_pixels": quality.READ_MAX_PIXELS}
                    if suspect["reason"] == "footnote_overlap"
                    else quality.reread_options(crop.shape[1], crop.shape[0])
                )
                second = (
                    cpu.read(
                        pipeline,
                        _read_crop,
                        crop,
                        block.type,
                        "reread",
                        block_id,
                        suspect["reason"],
                    )
                    if cpu
                    else _read_crop(pipeline, crop, block.type, options)
                )
            except UnchangedGrid:
                suspect["skip_reason"] = "unchanged_grid"
                continue
            except Exception as exc:  # noqa: BLE001 - the first reading stays
                logger.warning(
                    "second reading of a block failed: %s", type(exc).__name__
                )
                continue
            if not quality.keeps_reread(
                suspect["reason"], block.content, second, block.type, block.bbox, dpi
            ):
                suspect["reread"] = "rejected"
                if cpu:
                    cpu.checks[check_key]["decision"] = "rejected"
                continue
            target = res["parsing_res_list"][position]
            target.content = second
            suspect["reread"] = "kept"
            if cpu:
                cpu.checks[check_key]["decision"] = "kept"
            kept = True
            if (
                block.type == "table"
                and suspect["reason"] == "cut_repetition"
                and quality.needs_form_check(second)
            ):
                # The timer can release the page during the optional check.
                # Preserve the successful reread even if that check stalls.
                if cpu:
                    form_key = cpu.require("form_check", block_id, "form_check")
                save_recovery(recovered_page())
                if not wanted():
                    break
                try:
                    options = {"max_pixels": quality.READ_MAX_PIXELS}
                    if cpu:
                        check = cpu.read(
                            pipeline,
                            _read_crop,
                            crop,
                            block.type,
                            "form_check",
                            block_id,
                            "form_check",
                        )
                        cpu.checks[form_key]["decision"] = "rejected"
                    else:
                        check = _read_crop(pipeline, crop, block.type, options)
                    if not quality.restores_form_fields(second, check):
                        continue
                    if quality.keeps_reread(
                        suspect["reason"],
                        block.content,
                        check,
                        block.type,
                        block.bbox,
                        dpi,
                    ):
                        target.content = check
                        if cpu:
                            cpu.checks[form_key]["decision"] = "kept"
                except Exception as exc:  # noqa: BLE001 - keep the accepted reread
                    logger.warning("form verification failed: %s", type(exc).__name__)
            if cpu:
                save_recovery(recovered_page())
        # PaddleX rebuilds JSON and Markdown from its blocks on every access.
        if kept:
            return recovered_page()
        result = dict(page)
        result["quality"] = {**page["quality"], "suspects": suspects}
        return cpu.snapshot(result) if cpu else result

    async def parse_document(
        self,
        images: list[bytes | Image.Image | np.ndarray],
        lanes: int,
        page_timeout: float,
        total_budget: float,
        *,
        close_images: bool = False,
        on_page: Callable[[dict], None] | None = None,
        dpi: int | None = None,
        reread: bool = False,
        encode_images: bool = True,
    ) -> list[dict]:
        """Run the pipeline on all pages with ONE streaming predict call.

        A single multi-image call lets paddleocr's internal queued pipeline
        (use_queues) overlap layout analysis of one 8-page layout batch with VL
        recognition of the previous one — per-page calls serialize the stages.

        PaddleOCR 3.6.0 predict() materializes the complete result list;
        predict_iter() yields each page as VL recognition finishes it, so it is
        preferred and on_page is called (on the event loop) for every page as it
        arrives. The returned list keeps page order. Each page gets
        {"markdown", "blocks", "elapsed"} or {"error", "elapsed"}.

        Timeouts: the queued pipeline may buffer stages and deliver the first
        result long after later pages started, so arrival gaps are bounded by
        the AGGREGATE budget min(total_budget, page_timeout * n_pages) — never
        by page_timeout alone (for a single page that reduces to the old
        per-page semantics). On timeout/error the remaining pages are marked
        failed. The worker retains its slot until native work ends. With
        close_images=True, ownership of PIL inputs transfers to this call.

        Each page also carries "quality" (see _extract_result); dpi, the
        resolution the pages were rendered at, scales its thresholds. With
        reread=True (the API and PDF calibration pass OCR_TABLE_REREAD)
        a page holding a suspect table or list block is
        kept back, together with the pages after it, until the stream ends;
        its suspect blocks are then recovered (_second_look) and the
        pages are delivered in order. That lasts only while more than
        REREAD_SECONDS of the budget above are left: at that point a timer
        delivers the latest complete reading of every waiting page. Work
        still running is dropped, and nothing more is kept back. So a waiting
        page is never lost to the second look, and a budget of REREAD_SECONDS
        or less means no second reading at all. A document with no suspect
        block streams exactly as before.
        """
        if not images:
            return []
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()
        abandoned = threading.Event()
        allowed = min(total_budget, page_timeout * len(images))
        trial = batch_context()
        deadline = time.monotonic() + allowed

        def deliver(kind: str, payload: Any) -> None:
            if not abandoned.is_set():
                queue.put_nowait((kind, payload))

        def emit(kind: str, payload: Any = None) -> None:
            if not abandoned.is_set():
                try:
                    loop.call_soon_threadsafe(deliver, kind, payload)
                except RuntimeError:
                    abandoned.set()

        # Pages waiting for a second reading, in page order: every page from the
        # first one with a suspect block on, so that pages keep their order.
        # Each already holds its complete first reading and must never be lost
        # to the second look: release() delivers them all as they are.
        held: list[tuple[int, Any, dict]] = []
        guard = threading.Lock()
        holding = threading.Event()

        def save_recovery(recovered: dict) -> None:
            # Only the worker handling the head of the queue can publish here.
            with guard:
                if held:
                    index, res, _ = held[0]
                    held[0] = (index, res, recovered)

        def release() -> None:
            with guard:
                holding.clear()
                for _, _, waiting in held:
                    emit("page", waiting)
                held.clear()

        def _worker() -> None:
            timer: threading.Timer | None = None
            cpu_pages: list[CpuPage] = []
            try:
                with self._predict_lock:
                    if abandoned.is_set():
                        return
                    pipeline = self._ensure_pipeline()
                    if abandoned.is_set():
                        return
                    with GPU_PIPELINE_SECONDS.labels(phase="prepare_bgr").time():
                        arrays = [to_bgr_ndarray(img) for img in images]
                    if abandoned.is_set():
                        return
                    iterate = (
                        getattr(pipeline, "predict_iter", None) or pipeline.predict
                    )
                    deform = rectify_for(self._settings.layout_rectify, dpi)
                    stream = (
                        cpu_stream(
                            pipeline, arrays, deform, abandoned, cpu_pages, trial
                        )
                        if self._settings.cpu_only
                        else iterate(arrays, temperature=0.0, use_layout_deform=deform)
                    )
                    # Pages are kept back only while more than REREAD_SECONDS of
                    # the budget are left. The timer ends that on its own, with
                    # no page needed to arrive: a stalled stream or a slow
                    # second reading cannot take a waiting page past the deadline.
                    spare = deadline - REREAD_SECONDS - time.monotonic()
                    if reread and spare > 0:
                        holding.set()
                        timer = threading.Timer(spare, release)
                        timer.daemon = True
                        timer.start()
                    try:
                        for index, res in enumerate(stream):
                            if abandoned.is_set():
                                # A departed caller: stop instead of running
                                # layout and VL for the rest of the block.
                                break
                            with GPU_PIPELINE_SECONDS.labels(phase="extract").time():
                                page = self._extract_result(
                                    res, dpi, encode_images=encode_images
                                )
                            suspects = page["quality"]["suspects"]
                            for suspect in suspects:
                                suspect["reread"] = "skipped" if reread else "off"
                            if self._settings.cpu_only:
                                cpu_pages[index].bind(page, reread)
                            with guard:
                                if holding.is_set() and (held or suspects):
                                    # The PaddleX result, which holds the page
                                    # image, is kept only to read a block again.
                                    waits = res if suspects else None
                                    held.append((index, waits, page))
                                else:
                                    emit("page", page)
                    except Exception:
                        # The stream failed: hand over what it read before.
                        release()
                        raise
                    finally:
                        close = getattr(stream, "close", None)
                        if close is not None:
                            close()
                    # The stream is over and the pipeline idle: a second predict
                    # is safe now. Pages leave in order, one at a time.
                    while not abandoned.is_set():
                        with guard:
                            if not held:
                                break
                            index, res, page = held[0]
                        result = None
                        if res is not None:
                            try:
                                with GPU_PIPELINE_SECONDS.labels(phase="reread").time():
                                    result = self._second_look(
                                        pipeline,
                                        arrays[index],
                                        res,
                                        page,
                                        dpi,
                                        lambda: (
                                            holding.is_set() and not abandoned.is_set()
                                        ),
                                        save_recovery,
                                        encode_images=encode_images,
                                        cpu=cpu_pages[index] if cpu_pages else None,
                                    )
                            except Exception as exc:  # noqa: BLE001 - first reading stays
                                logger.warning(
                                    "second look at a page failed: %s",
                                    type(exc).__name__,
                                )
                        with guard:
                            if not held:
                                # The timer already delivered the waiting pages.
                                break
                            _, _, saved = held.pop(0)
                            emit("page", result if result is not None else saved)
            except Exception as exc:  # noqa: BLE001 — forwarded to the caller
                emit("error", exc)
            finally:
                if timer is not None:
                    timer.cancel()
                for cpu in cpu_pages:
                    cpu.record_missing()
                if close_images:
                    for image in images:
                        if isinstance(image, Image.Image):
                            image.close()
                emit("done")

        try:
            async with asyncio.timeout(allowed):
                await self._start_worker(_worker)
        except TimeoutError:
            if close_images:
                for image in images:
                    if isinstance(image, Image.Image):
                        image.close()
            return [
                {"error": "request timeout exceeded", "elapsed": allowed}
                for _ in images
            ]
        except BaseException:
            if close_images:
                for image in images:
                    if isinstance(image, Image.Image):
                        image.close()
            raise
        try:
            pages: list[dict] = []
            failure: str | None = None
            for _ in images:
                page_start = time.monotonic()
                timeout = deadline - page_start
                if failure is None and timeout > 0:
                    try:
                        kind, payload = await asyncio.wait_for(queue.get(), timeout)
                    except asyncio.TimeoutError:
                        failure = f"page timed out after {timeout:.1f}s"
                    else:
                        if kind == "error":
                            failure = str(payload)
                        elif kind == "done":
                            failure = "pipeline ended before all pages were returned"
                    if failure is None:
                        if evidence := payload.pop("_cpu_evidence", None):
                            from ocrserver.cpu_evidence import record_page

                            record_page(*evidence)
                        payload["elapsed"] = time.monotonic() - page_start
                        pages.append(payload)
                        if on_page is not None:
                            on_page(payload)
                        continue
                elif failure is None:
                    failure = "request timeout exceeded"
                pages.append(
                    {"error": failure, "elapsed": time.monotonic() - page_start}
                )
            return pages
        finally:
            abandoned.set()
            while not queue.empty():
                queue.get_nowait()

    async def parse_page(
        self,
        image: bytes | Image.Image | np.ndarray,
        lanes: int,
        page_timeout: float,
        *,
        close_image: bool = False,
    ) -> dict:
        """Run the full pipeline on a single page image.

        Acquires one shared API admission slot for the native worker. Its
        internal VL fan-out is bounded separately by vl_lanes.

        Returns {"markdown": str, "blocks": list[Block]}.
        """
        if self._settings.cpu_only:
            (page,) = await self.parse_document(
                [image], lanes, page_timeout, page_timeout, close_images=close_image
            )
            return page
        abandoned = threading.Event()
        deadline = time.monotonic() + page_timeout

        def _sync() -> dict:
            try:
                with self._predict_lock:
                    if abandoned.is_set():
                        return {"markdown": "", "blocks": []}
                    pipeline = self._ensure_pipeline()
                    if abandoned.is_set():
                        return {"markdown": "", "blocks": []}
                    arr = to_bgr_ndarray(image)
                    if abandoned.is_set():
                        return {"markdown": "", "blocks": []}
                    # A single page is always an image (calibration and
                    # warm-up): no rasterization DPI.
                    results = list(
                        pipeline.predict(
                            arr,
                            temperature=0.0,
                            use_layout_deform=rectify_for(
                                self._settings.layout_rectify, None
                            ),
                        )
                    )
                    if not results:
                        return {"markdown": "", "blocks": []}
                    return self._extract_result(results[0])
            finally:
                if close_image and isinstance(image, Image.Image):
                    image.close()

        try:
            async with asyncio.timeout(page_timeout):
                worker = await self._start_worker(_sync)
        except BaseException:
            if close_image and isinstance(image, Image.Image):
                image.close()
            raise
        try:
            return await asyncio.wait_for(
                asyncio.shield(worker), timeout=max(0, deadline - time.monotonic())
            )
        finally:
            abandoned.set()
