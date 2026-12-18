"""Private, one-shot inference requests to the configured per-device workers."""

from __future__ import annotations

import asyncio
import json
import math
import time
from pathlib import Path
from uuid import uuid4

import httpx

from ocrserver import gpu_wire
from ocrserver.engine_metrics import selection_digest, valid_counters
from ocrserver.gpu_pool import DocumentPool, Report
from ocrserver.metrics import BACKEND_UP, VLLM_UP
from ocrserver.pdf_utils import BLOCK_MAX_PIXELS
from ocrserver.pipeline_backend import to_bgr_ndarray
from ocrserver.schemas import Block, PageGeometry
from ocrserver.vllm_client import BackendUnavailable, CompletionResult


def document_slots(settings, count):
    """Bound simultaneous input, response and conversion buffers by the cgroup."""
    # Keep one quarter available for Python, chunking, HTTP and storage.
    limit = 4 << 30
    for path in (
        "/sys/fs/cgroup/memory.max",
        "/sys/fs/cgroup/memory/memory.limit_in_bytes",
    ):
        try:
            limit = min(1 << 50, int(Path(path).read_text()))
            break
        except (OSError, ValueError):
            continue
    budget = limit * 3 // 4 - settings.element_memory_bytes
    per_document = (
        2 * BLOCK_MAX_PIXELS * 3 + gpu_wire.RESPONSE_LIMIT + settings.max_file_bytes
    )
    slots = min(count, budget // per_document)
    if slots < 1:
        raise ValueError("Insufficient coordinator memory for one raster block")
    return slots


def _url(gpu, route):
    return f"http://ocr-worker-g{gpu}:8022/internal/v1/{route}"


def _length(response, content_type):
    response.raise_for_status()
    if (
        response.headers.get("content-type", "").split(";")[0] != content_type
        or response.headers.get("content-encoding", "identity") != "identity"
    ):
        raise ValueError("Unexpected worker response")
    raw = response.headers.get("content-length")
    return None if raw is None else int(raw)


async def _json(response, limit):
    length = _length(response, "application/json")
    if length is not None and not 0 <= length <= limit:
        raise ValueError("Invalid worker response length")
    body = bytearray()
    async for piece in response.aiter_bytes():
        if len(piece) > limit - len(body):
            raise ValueError("Worker response too large")
        body.extend(piece)
    if length is not None and len(body) != length:
        raise ValueError("Truncated worker response")
    value = json.loads(body.decode("utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Expected worker object")
    return value


async def _body(arrays, dpi, ms, reread, encode_images):
    for frame in gpu_wire.encode_block(arrays, dpi, ms, reread, encode_images):
        # Keep individual transport writes small, including under backpressure.
        for start in range(0, len(frame), 65536):
            yield bytes(frame[start : start + 65536])


def _page(page):
    if "error" in page:
        return page
    if not isinstance(page.get("markdown"), str) or not isinstance(
        page.get("blocks"), list
    ):
        raise ValueError("Invalid worker page")
    for field in ("width", "height"):
        value = page.get(field)
        if value is not None and (type(value) is not int or value < 1):
            raise ValueError("Invalid worker dimensions")
    elapsed = page.get("elapsed", 0)
    quality = page.get("quality", {})
    if (
        type(elapsed) not in (int, float)
        or not 0 <= elapsed < math.inf
        or not isinstance(quality, dict)
    ):
        raise ValueError("Invalid worker measurements")
    score = quality.get("layout_score")
    suspects = quality.get("suspects", [])
    if (
        score is not None
        and (type(score) not in (int, float) or not -math.inf < score < math.inf)
    ) or (
        not isinstance(suspects, list)
        or any(
            not isinstance(s, dict)
            or not {"block_id", "block_type"} <= s.keys()
            or not isinstance(s.get("reason"), str)
            for s in suspects
        )
    ):
        raise ValueError("Invalid worker quality information")
    page["blocks"] = [Block.model_validate(block) for block in page["blocks"]]
    if page.get("geometry") is not None:
        page["geometry"] = PageGeometry.model_validate(page["geometry"])
    for image in page["images"]:
        image["png"] = bytes(image["png"])
    return page


class GpuGroup:
    """One HTTP client and one independent admission pool per coordinator."""

    def __init__(self, settings, devices, secret, *, transport=None):
        """Use only the service credential, never proxies or external bearer tokens."""
        self.settings = settings
        self.devices = dict(devices)
        self.pool = DocumentPool(tuple(devices))
        self.document_slots = document_slots(settings, len(devices))
        self._client = httpx.AsyncClient(
            headers={
                "Authorization": f"Bearer {secret}",
                "Accept-Encoding": "identity",
            },
            transport=transport,
            trust_env=False,
            follow_redirects=False,
        )
        self._cleanup = set()

        self._metrics_lock = asyncio.Lock()

    async def _engine_counters(self, gpu):
        try:
            async with (
                asyncio.timeout(3),
                self._client.stream("GET", _url(gpu, "engine-metrics")) as reply,
            ):
                body = await _json(reply, 4096)
            if (
                type(body.get("gpu")) is int
                and body["gpu"] == gpu
                and body.get("uuid") == self.devices[gpu]
            ):
                return valid_counters(body.get("counters"))
        except (httpx.HTTPError, TimeoutError, ValueError, RecursionError):
            pass
        return {}

    async def engine_snapshot(self):
        """Read counters concurrently with one bounded fan-out per coordinator."""
        if self._metrics_lock.locked():
            return {}
        async with self._metrics_lock:
            return {
                "selection": selection_digest(self.devices.values()),
                "slots": await asyncio.gather(
                    *(self._engine_counters(i) for i in self.devices)
                ),
            }

    async def _probe(self, gpu):
        try:
            async with (
                asyncio.timeout(3),
                self._client.stream("GET", _url(gpu, "ready")) as r,
            ):
                body = await _json(r, 4096)
            slots = body.get("element_slots")
            shared = body.get("shared_slots")
            lanes = body.get("vl_lanes")
            if (
                body.get("ready") is True
                and type(body.get("gpu")) is int
                and body["gpu"] == gpu
                and body.get("uuid") == self.devices[gpu]
                and type(body.get("version")) is int
                and body["version"] == 1
                and body.get("model") == self.settings.vllm_served_model
                and body.get("revision") == self.settings.vllm_model_revision
                and type(slots) is int
                and type(shared) is int
                and type(lanes) is int
                and 0 < slots <= shared
                and 0 < lanes <= shared
                and type(body.get("idle")) is bool
            ):
                return Report(
                    True,
                    body["idle"],
                    min(slots, self.settings.element_max_slots),
                    shared,
                    lanes,
                )
        except (httpx.HTTPError, TimeoutError, ValueError, RecursionError):
            pass
        return Report(False, False)

    async def refresh(self):
        """Publish one consistent snapshot, including per-device model identity."""
        probe_id = self.pool.begin_probe()
        states = await asyncio.gather(*(self._probe(i) for i in self.devices))
        await self.pool.update(
            dict(zip(self.devices, states, strict=True)), probe_id=probe_id
        )
        ready = float(self.pool.stats["gpu_workers_ready"] > 0)
        VLLM_UP.set(ready)
        BACKEND_UP.set(ready)

    async def poll(self):
        """Probe every worker independently, even during capacity loss."""
        while True:
            await self.refresh()
            await asyncio.sleep(3)

    async def _cancel(self, gpu, attempt):
        try:
            async with (
                asyncio.timeout(2),
                self._client.stream("DELETE", _url(gpu, f"attempts/{attempt}")),
            ):
                pass
        except (httpx.HTTPError, TimeoutError):
            pass

    def cancel(self, gpu, attempt):
        """Request cancellation once. Only a later idle poll restores capacity."""
        task = asyncio.create_task(self._cancel(gpu, attempt))
        self._cleanup.add(task)
        task.add_done_callback(self._cleanup.discard)

    async def aclose(self):
        """Drain bounded cancellation messages before closing connections."""
        await asyncio.gather(*self._cleanup, return_exceptions=True)
        await self._client.aclose()

    async def reserve(self):
        """Pin subsequent blocks of one document to one healthy worker."""
        try:
            gpu = await self.pool.acquire()
        except RuntimeError as exc:
            raise BackendUnavailable() from exc
        return RemoteDocument(self, gpu)

    async def recognize(self, image_b64, task, timeout):
        """Post an already prepared element once within the original time limit."""
        deadline = time.monotonic() + timeout
        try:
            async with asyncio.timeout(timeout):
                gpu = await self.pool.acquire_element()
        except RuntimeError as exc:
            raise BackendUnavailable() from exc
        started = time.monotonic()
        attempt = str(uuid4())
        uncertain = True
        try:
            async with asyncio.timeout_at(
                asyncio.get_running_loop().time() + deadline - started
            ):
                async with self._client.stream(
                    "POST",
                    _url(gpu, "element"),
                    headers={"X-SDM-Attempt": attempt},
                    timeout=timeout,
                    json={
                        "image_base64": image_b64,
                        "task": task,
                        "budget_ms": max(1, int((deadline - started) * 1000)),
                    },
                ) as r:
                    body = await _json(r, gpu_wire.META_LIMIT)
                reason = body.get("finish_reason")
                if not isinstance(body.get("text"), str) or (
                    reason is not None and not isinstance(reason, str)
                ):
                    raise ValueError("Invalid completion")
                uncertain = False
                return CompletionResult(body["text"], reason)
        except httpx.TimeoutException as exc:
            raise TimeoutError from exc
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            if status == 504:
                raise TimeoutError from exc
            raise BackendUnavailable(status_code=502 if status == 502 else 503) from exc
        except (httpx.HTTPError, ValueError, RecursionError) as exc:
            raise BackendUnavailable() from exc
        finally:
            if uncertain:
                self.cancel(gpu, attempt)
            await self.pool.release_element(
                gpu, time.monotonic() - started, uncertain=uncertain
            )


class RemoteDocument:
    """Exclusive reservation covering every block of one public request."""

    def __init__(self, group, gpu):
        """Remember the exact destination and measurements for this document."""
        self.group = group
        self.gpu = gpu
        self.uncertain = False
        self.draining = False
        self.pages = 0
        self.received = 0
        self.remaining_bytes = gpu_wire.RESPONSE_LIMIT
        self.seconds = 0.0

    async def release(self):
        """Quarantine workers whose last native call may still be running."""
        await self.group.pool.release(
            self.gpu,
            draining=self.uncertain or self.draining,
            pages=self.pages,
            seconds=self.seconds,
        )

    def _mark_draining(self):
        self.draining = True

    async def _wait_for_idle(self):
        while self.draining:
            state = await self.group._probe(self.gpu)
            if not state.ready:
                raise httpx.TransportError("Worker unavailable during drain")
            if state.idle:
                self.draining = False
                return
            await asyncio.sleep(0.05)

    async def parse_document(
        self,
        images,
        lanes,
        page_timeout,
        total_budget,
        *,
        close_images=False,
        on_page=None,
        dpi=None,
        reread=False,
        encode_images=True,
    ):
        """Validate streamed pages and retain completed results on interruption."""
        started = time.monotonic()
        budget = min(page_timeout * len(images), total_budget)
        attempt = str(uuid4())
        complete = []
        sent = False

        def deliver(page):
            complete.append(_page(page))
            if len(complete) < len(images) and on_page and not page.get("error"):
                on_page(page)

        try:
            if self.uncertain:
                return [
                    {"error": "backend_unavailable", "elapsed": 0.0} for _ in images
                ]
            async with asyncio.timeout(budget):
                await self._wait_for_idle()
                arrays = [to_bgr_ndarray(image) for image in images]
                left = budget - (time.monotonic() - started)
                if left <= 0:
                    raise TimeoutError
                sent = True
                async with self.group._client.stream(
                    "POST",
                    _url(self.gpu, "blocks"),
                    headers={
                        "X-SDM-Attempt": attempt,
                        "Content-Type": "application/octet-stream",
                    },
                    content=_body(
                        arrays, dpi, max(1, int(left * 1000)), reread, encode_images
                    ),
                    timeout=left,
                ) as response:
                    length = _length(response, "application/octet-stream")

                    async def bounded_pages():
                        async for data in response.aiter_bytes():
                            self.remaining_bytes -= len(data)
                            if self.remaining_bytes < 0:
                                raise gpu_wire.TooLarge(
                                    "Document response budget exceeded"
                                )
                            yield data

                    await gpu_wire.decode_pages(
                        bounded_pages(),
                        len(images),
                        limit=self.remaining_bytes,
                        content_length=length,
                        on_page=deliver,
                        on_draining=self._mark_draining,
                    )
                sent = False
                if on_page and not complete[-1].get("error"):
                    on_page(complete[-1])
                self.received += len(complete)
                self.pages += sum(not page.get("error") for page in complete)
                self.seconds += time.monotonic() - started
                return complete
        except (
            httpx.HTTPError,
            TimeoutError,
            ValueError,
            TypeError,
            RecursionError,
        ) as exc:
            if len(complete) == len(images):
                # The last page cannot be committed without a valid end marker.
                complete.pop()
            status = (
                exc.response.status_code
                if isinstance(exc, httpx.HTTPStatusError)
                else None
            )
            if isinstance(exc, gpu_wire.WorkerError):
                code = exc.code
            elif status == 504 or isinstance(
                exc, (TimeoutError, httpx.TimeoutException)
            ):
                code = "request_timeout"
            elif status == 503 or isinstance(exc, httpx.TransportError):
                code = "backend_unavailable"
            else:
                code = "backend_error"
            if not complete and not self.received:
                if code == "request_timeout":
                    raise TimeoutError from exc
                raise BackendUnavailable(
                    status_code=503 if code == "backend_unavailable" else 502
                ) from exc
            return complete + [
                {"error": code, "elapsed": 0.0}
                for _ in range(len(images) - len(complete))
            ]
        finally:
            if sent:
                self.uncertain = True
                self.group.cancel(self.gpu, attempt)
            if close_images:
                for image in images:
                    if hasattr(image, "close"):
                        image.close()
