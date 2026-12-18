"""Experimental, single-lane PaddleX 3.8 adapter for the expanded CPU projector."""

from __future__ import annotations

import math
from collections import deque
from contextlib import contextmanager

import numpy as np
from PIL import Image

from ocrserver import quality
from ocrserver.config import Settings
from ocrserver.cpu_evidence import grid_start, native_event, native_log, observed_tokens
from ocrserver.cpu_trace import GenerationTrace
from ocrserver.element_ocr import DEFAULT_MIN_PIXELS, TASK_PROMPTS, max_pixels_for_task

PIXELS_PER_TOKEN = 28**2
FIRST_PASS = 640 * PIXELS_PER_TOKEN
MAX_TOKENS = 4096


def completion_options(max_pixels: int) -> dict:
    """Keep the request portable and set the one CPU completion limit."""
    if max_pixels <= 0:
        raise ValueError("Invalid image budget")
    return {"max_tokens": MAX_TOKENS}


def prepare_element(image: Image.Image, task: str) -> Image.Image:
    """Match the trial's cubic resize without changing normalized LOC coordinates."""
    import cv2

    grid = aligned(*image.size, DEFAULT_MIN_PIXELS, max_pixels_for_task(task))
    if image.size == grid:
        return image
    pixels = cv2.resize(np.asarray(image), grid, interpolation=cv2.INTER_CUBIC)
    return Image.fromarray(pixels)


def document_options(settings: Settings) -> dict:
    """Keep local layout and a single remote recognizer lane."""
    return dict(
        device="cpu",
        layout_detection_model_dir="/models/layout",
        vl_rec_backend="llama-cpp-server",
        cpu_threads=settings.layout_threads,
        vl_rec_max_concurrency=1,
    )


def reread_bounds(reason: str, width: int, height: int) -> dict[str, int]:
    """Isolate a footnote or form at normal resolution."""
    if reason in ("footnote_overlap", "form_check"):
        return {"max_pixels": quality.READ_MAX_PIXELS}
    return quality.reread_options(width, height)


def aligned(width: int, height: int, minimum: int, maximum: int) -> tuple[int, int]:
    """Reproduce the candidate's grid and guard the final allocation."""
    if min(width, height) <= 0 or not (
        DEFAULT_MIN_PIXELS <= minimum <= maximum <= quality.REREAD_PIXELS
    ):
        raise ValueError("Invalid image budget")
    w, h = (max(1, round(n / 28)) for n in (width, height))
    if w * h * PIXELS_PER_TOKEN > maximum or minimum == maximum:
        scale = math.sqrt(maximum / (width * height)) / 28
        w, h = (max(1, math.floor(n * scale)) for n in (width, height))
    elif w * h * PIXELS_PER_TOKEN < minimum:
        scale = math.sqrt(minimum / (width * height)) / 28
        w, h = (math.ceil(n * scale) for n in (width, height))
    if not DEFAULT_MIN_PIXELS <= w * h * PIXELS_PER_TOKEN <= maximum:
        raise ValueError("Cannot fit projector grid")
    return w * 28, h * 28


def first_pass_options(image, query):
    """Reduce runaway dot leaders on large, ruled portrait tables only."""
    h, w = image.shape[:2]
    if query == TASK_PROMPTS["table"] and h > w and w * h > quality.REREAD_PIXELS:
        # Exclude shaded header bands and strongly coloured backgrounds.
        dark = (image.max(axis=2) < 180).mean(axis=1) >= 0.9
        edges = np.flatnonzero(np.diff(dark, prepend=False, append=False))
        if np.count_nonzero(edges[1::2] - edges[::2] <= w / 100) >= 3:
            return {"frequency_penalty": 0.04}
    return {}


def first_table(image):
    """Give small landscape tables context without shrinking their content."""
    h, w = image.shape[:2]
    if 3 * h <= 2 * w <= 4 * h and w * h >= DEFAULT_MIN_PIXELS:
        y, x = round(h * 0.08), round(w * 0.08)
        if (w + 2 * x) * (h + 2 * y) <= FIRST_PASS:
            image = np.pad(image, ((y, y), (x, x), (0, 0)), constant_values=255)
    return image, FIRST_PASS


def _pad_text(image, query):
    h, w = image.shape[:2]
    padded = math.ceil(w / 6)
    if query != TASK_PROMPTS["ocr"] or w < 12 * h or padded * w > FIRST_PASS:
        return image
    margin = padded - h
    top = margin // 2
    return np.pad(image, ((top, margin - top), (0, 0), (0, 0)), constant_values=255)


class UnchangedGrid(Exception):
    """An enlarged reread would submit exactly the same grid."""


class CpuPage:
    """Correlate groups, futures and checks under the predictor lock."""

    def __init__(self, index: int, grid_log=None):
        """Allocate metadata for one page, never shared across requests."""
        self.index = index
        self.trace = GenerationTrace()
        self.sources = {}
        self.positions = None
        self.grids = {}
        self.grid_log = grid_log
        self.native = native_log()
        self.outstanding = set()
        self.actual = {}
        self.offsets = {}
        self.first = {}
        self.checks = {}
        self.group = 0
        self.observed = False

    def _event(self, state, key, **fields):
        if self.native is None:
            return
        stage, block = self.sources[key]
        if state == "expected":
            self.outstanding.add(key)
        elif state == "completed":
            self.outstanding.discard(key)
        group = self.group if state in ("sent", "completed") else None
        native_event(
            self.native,
            state,
            key=key,
            page=self.index,
            group=int(key.split(":")[2]) if stage == "first" else group,
            block_id=block if stage != "first" else None,
            **fields,
        )

    def record_missing(self):
        """Close outstanding expectations only when the worker has drained."""
        for key in sorted(self.outstanding):
            self._event("missing", key)

    def require(self, stage, block, reason):
        """Register each check before the caller decides whether time remains."""
        key = f"{stage}:{self.index}:{block}"
        self.trace.expect(key)
        self.sources[key] = (stage, block)
        self._event("expected", key)
        self.checks[key] = dict(
            kind=reason,
            decision="skipped",
            event=key,
            source=self.first.get(block),
            original_tokens=self.actual.get(self.first.get(block)),
            sent_tokens=None,
            planned_tokens=None,
            isolated=reason in ("footnote_overlap", "form_check"),
        )
        return key

    def snapshot(self, page):
        """Freeze only metadata. A deadline must never publish a mutable trace."""
        events = {key: self.trace.events.get(key, "skipped") for key in self.sources}
        page["quality"]["generations"] = [
            {"stage": stage, "block_id": block, "finish_reason": events[key]}
            for key, (stage, block) in self.sources.items()
            if events[key] != "stop"
        ]
        page["_cpu_evidence"] = (
            events,
            set(self.trace.expected),
            [dict(check) for check in self.checks.values()],
            dict(self.actual),
            {key: block for key, (_, block) in self.sources.items()},
            dict(self.offsets),
        )
        return page

    def bind(self, page, reread):
        """Translate pre-assembly block positions into public IDs once."""
        blocks = page["blocks"]
        if not self.observed or (not self.sources and any(b.content for b in blocks)):
            self.trace.expect("unverified")
            self.sources["unverified"] = ("first", None)
            self.trace.record("unverified", "unknown")
        for key, (_, pos) in self.sources.items():
            if pos is None:
                continue
            if self.positions is not None:
                pos = self.positions.get(pos, -1)
            if not 0 <= pos < len(blocks):
                self.sources[key] = ("first", None)
                self.trace.events[key] = "unknown"
                continue
            block = blocks[pos].block_id
            block = pos if block is None else block
            self.sources[key] = ("first", block)
            self.first[block] = key
            self.grids[block] = self.grids.pop(key, None)
        if reread:
            for suspect in page["quality"]["suspects"]:
                self.require("reread", suspect["block_id"], suspect["reason"])
        self.snapshot(page)

    @contextmanager
    def attach(self, pipeline, recovery=None, bounds=None):
        """Adapt only the locked pipeline instance for this synchronous predict."""
        core = pipeline.paddlex_pipeline._pipeline
        predictor = core.vl_rec_model
        client = predictor.genai_client
        run = core._paddleocr_vl_run_vl_recognition_batches
        build = predictor._doc_vlm_genai_build_request_specs
        collect = predictor._doc_vlm_genai_collect_responses
        create = client.create_chat_completion
        pending = deque()
        dispatch = deque()
        sampling = {}

        def serial(groups, spotting, kwargs):
            self.observed = True
            for limits, batch in groups.items():
                self.group += 1
                for (page, pos), image, query in zip(
                    batch["vlm_block_ids"],
                    batch["images"],
                    batch["queries"],
                    strict=True,
                ):
                    if page != 0:
                        raise ValueError("CPU recognition requires a single page")
                    key = recovery
                    if key is None:
                        key = f"first:{self.index}:{self.group}:{pos}"
                        sampling[key] = first_pass_options(image, query)
                        self.trace.expect(key)
                        self.sources[key] = ("first", pos)
                        self._event("expected", key, **sampling[key])
                    pending.append((key, image.shape, query, limits))
                run(
                    {limits: batch},
                    spotting,
                    dict(kwargs or {}, max_new_tokens=MAX_TOKENS),
                )
                if pending or dispatch:
                    raise ValueError("Missing CPU request")

        def prepare(client, data, fmt, *args, **kwargs):
            key, shape, query, limits = pending.popleft()
            if fmt != "PNG" or len(data) != 1 or data[0]["image"].shape != shape:
                raise ValueError("Unexpected CPU crop")
            image = data[0]["image"]
            if recovery is None:
                if query == TASK_PROMPTS["table"]:
                    image, cap = first_table(image)
                else:
                    image, cap = _pad_text(image, query), FIRST_PASS
                low = limits[0] or DEFAULT_MIN_PIXELS
                high = min(limits[1] or cap, cap)
            else:
                low = bounds.get("min_pixels", DEFAULT_MIN_PIXELS)
                high = bounds["max_pixels"]
            h, w = image.shape[:2]
            grid = aligned(w, h, low, high)
            tokens = grid[0] * grid[1] // PIXELS_PER_TOKEN
            if recovery is None:
                self.grids[key] = tokens
            else:
                check = self.checks[key]
                check["planned_tokens"] = tokens
                if not check["isolated"] and tokens == self.grids.get(
                    self.sources[key][1]
                ):
                    raise UnchangedGrid()
            if grid != (w, h):
                import cv2

                image = cv2.resize(image, grid, interpolation=cv2.INTER_CUBIC)
            dispatch.append(key)
            # PaddleX forwards these bounds only to vLLM. We already consumed
            # them here, before PNG encoding, on the pinned 3.8 signature.
            if len(args) == 7:
                args = (*args[:5], None, None)
            return build(client, [dict(data[0], image=image)], fmt, *args, **kwargs)

        def completion(*args, **kwargs):
            key = dispatch.popleft()
            kwargs.update(sampling.pop(key, {}))
            offset = grid_start(self.grid_log)
            self._event("sent", key, offset=offset)
            future = create(*args, **kwargs)
            self.trace.observe(key, future)
            if offset is not None:
                self.offsets[key] = offset
                future.result()
                tokens = observed_tokens(self.grid_log, offset)
                self.actual[key] = tokens
                reason = getattr(future.result().choices[0], "finish_reason", None)
                self._event(
                    "completed",
                    key,
                    offset=offset,
                    tokens=tokens,
                    finish_reason=reason
                    if reason in ("stop", "length", "error")
                    else "unknown",
                )
                if key in self.checks:
                    self.checks[key]["sent_tokens"] = tokens
            return future

        def responses(futures):
            answers = collect(futures)
            result = []
            for future, answer in zip(futures, answers, strict=True):
                choice = future.result().choices[0]
                if choice.message.content != answer:
                    raise ValueError("Unexpected PaddleX response conversion")
                if getattr(choice, "finish_reason", None) == "stop":
                    answer = answer.removesuffix("</s>")
                result.append(answer)
            return result

        hooks = (
            (core, "_paddleocr_vl_run_vl_recognition_batches", serial),
            (predictor, "_doc_vlm_genai_build_request_specs", prepare),
            (predictor, "_doc_vlm_genai_collect_responses", responses),
            (client, "create_chat_completion", completion),
        )
        name = "_paddleocr_vl_assemble_parsing_results"
        if recovery is None and hasattr(core, name):
            assemble = getattr(core, name)

            def projected(blocks, groups, keys, dropped, visual):
                # Figures embedded in tables can disappear during assembly.
                # Keep the predictor position distinct from the final page ID.
                if dropped:
                    from paddlex.inference.pipelines.layout_parsing.utils import (
                        construct_img_path,
                    )

                    self.positions = {}
                    for pos, entry in enumerate(blocks[0]):
                        if (
                            entry["label"] in visual
                            and entry["img"] is not None
                            and construct_img_path(entry["label"], entry["box"])
                            in dropped
                        ):
                            continue
                        self.positions[pos] = len(self.positions)
                return assemble(blocks, groups, keys, dropped, visual)

            hooks += ((core, name, projected),)
        saved = []
        try:
            for obj, name, method in hooks:
                saved.append((obj, name, vars(obj).get(name)))
                setattr(obj, name, method)
            yield
        finally:
            for obj, name, old in reversed(saved):
                if old is None:
                    delattr(obj, name)
                else:
                    setattr(obj, name, old)
            self.trace.finish()
            for key in self.outstanding.intersection(self.trace.events):
                self._event(
                    "completed",
                    key,
                    offset=self.offsets.get(key),
                    tokens=None,
                    finish_reason=self.trace.events[key],
                )

    def read(self, pipeline, read_crop, crop, label, stage, block, reason):
        """Validate recovery completion before any result replaces page content."""
        key = f"{stage}:{self.index}:{block}"
        bounds = reread_bounds(reason, crop.shape[1], crop.shape[0])
        try:
            with self.attach(pipeline, key, bounds):
                text = read_crop(pipeline, crop, label, bounds)
        except UnchangedGrid:
            raise
        except Exception:
            self.trace.events[key] = "error"
            raise
        if self.trace.events.get(key) != "stop":
            raise ValueError("Incomplete CPU generation")
        return text


def cpu_stream(pipeline, arrays, deform, abandoned, pages, trial):
    """Use one full PaddleX call per page to preserve source offsets across batches."""
    offset, grid_log = trial
    for index, array in enumerate(arrays, offset):
        if abandoned.is_set():
            break
        page = CpuPage(index, grid_log)
        pages.append(page)
        with page.attach(pipeline):
            (result,) = pipeline.predict(
                array,
                temperature=0.0,
                use_layout_deform=deform,
                max_new_tokens=MAX_TOKENS,
            )
        yield result
