"""Private single-device inference service for the SDM coordinator."""

from __future__ import annotations

import asyncio
import base64
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass
import hmac
import io
import json
import os
from pathlib import Path
import re
from uuid import UUID

import httpx
from openai import APITimeoutError
from PIL import Image
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.requests import ClientDisconnect, Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from ocrserver.autotune.fingerprint import build_fingerprint
from ocrserver.autotune.profile import AutotuneConfig, load_profile, profile_matches
from ocrserver.autotune.runtime import RuntimeEnvironment
from ocrserver.autotune.tiers import DEFAULT_MODEL_REVISION, detect_gpu
from ocrserver.config import load_settings
from ocrserver.element_ocr import TASK_PROMPTS, ImageTooLargeError, check_pixel_limit
from ocrserver.engine_metrics import parse_vllm_metrics
from ocrserver.gpu_wire import (
    END,
    END_DRAINING,
    META_LIMIT,
    RESPONSE_LIMIT,
    PageEncoder,
    TooLarge,
    decode_block,
    read_secret,
)
from ocrserver.pdf_utils import BLOCK_MAX_PIXELS
from ocrserver.pipeline_backend import PipelineBackend
from ocrserver.vllm_client import BackendUnavailable, CircuitBreaker, VllmClient

PREFIX = "/internal/v1"
BINARY = "application/octet-stream"
BLOCK_BYTES = 3 * BLOCK_MAX_PIXELS + RESPONSE_LIMIT + 2 * META_LIMIT


def _failure(status, code):
    return JSONResponse({"code": code}, status_code=status)


class _Authenticate:
    def __init__(self, app, secret):
        self.app = app
        self.expected = f"Bearer {secret}".encode("ascii")

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            auth = [v for k, v in scope["headers"] if k == b"authorization"]
            if len(auth) != 1 or not hmac.compare_digest(auth[0], self.expected):
                return await _failure(401, "unauthorized")(scope, receive, send)
        await self.app(scope, receive, send)


def _valid_attempt(value):
    try:
        parsed = UUID(value)
    except ValueError:
        return False
    return parsed.version == 4 and str(parsed) == value


def _headers(request, document):
    headers = request.headers
    content_type = BINARY if document else "application/json"
    ids = headers.getlist("x-sdm-attempt")
    if (
        len(ids) != 1
        or not _valid_attempt(ids[0])
        or headers.getlist("content-type") != [content_type]
        or "content-encoding" in headers
    ):
        raise ValueError("Invalid request")
    lengths = headers.getlist("content-length")
    if lengths and (
        len(lengths) != 1 or not lengths[0].isascii() or not lengths[0].isdecimal()
    ):
        raise ValueError("Invalid content length")
    return ids[0], int(lengths[0]) if lengths else None


def _memory_limit():
    # Reserve at least half the process limit for Paddle and native scratch.
    limit = 4 << 30
    for path in (
        "/sys/fs/cgroup/memory.max",
        "/sys/fs/cgroup/memory/memory.limit_in_bytes",
    ):
        try:
            limit = min(limit, int(Path(path).read_text()))
        except (ValueError, OSError):
            continue
    return limit // 2


def _check_element(image_b64, max_bytes):
    # The coordinator already applied EXIF rotation and spotting enlargement.
    # Validate its PNG without ever applying either transformation a second time.
    raw = base64.b64decode(image_b64, validate=True)
    if len(raw) > max_bytes:
        raise TooLarge("File too large")
    try:
        with Image.open(io.BytesIO(raw), formats=["PNG"]) as image:
            check_pixel_limit(image)
            if getattr(image, "n_frames", 1) != 1:
                raise ValueError("Expected one image")
            size = image.width * image.height * 32
            image.verify()
            return size
    except (Image.DecompressionBombError, ImageTooLargeError) as exc:
        raise TooLarge("Image too large") from exc
    except (OSError, SyntaxError) as exc:
        raise ValueError("Invalid image") from exc


@dataclass
class _Attempt:
    document: bool
    reserved: int
    pixels: int = 0
    task: asyncio.Task | None = None
    preparation: asyncio.Task | None = None
    cancelled: bool = False
    disconnected: bool = False
    native: bool = False
    idle_check: asyncio.Task | None = None

    def cancel(self):
        if self.task and not self.cancelled:
            self.cancelled = True
            self.task.cancel()


class _Worker:
    """Own all attempts on one event loop, including response sends and drain."""

    def __init__(self, settings, gpu, uuid, backend, client, probe):
        self.settings = settings
        self.gpu = gpu
        self.uuid = uuid
        self.backend = backend
        self.client = client
        self.probe = probe
        self.healthy = None
        self.active = {}
        self.completed = deque(maxlen=1024)
        self.limit = _memory_limit()
        self.pending = set()
        self.shared_slots = min(settings.vl_max_inflight, settings.vl_max_num_seqs)
        self.element_slots = min(settings.element_max_slots, self.shared_slots)
        # max_file_bytes limits the original upload on the coordinator. A
        # re-encoded RGB PNG may grow. Bound RGB, row filters and compression
        # overhead by the same 32 bytes/pixel admission as the public route.
        pixels = settings.element_memory_bytes // 32
        if Image.MAX_IMAGE_PIXELS:
            pixels = min(pixels, Image.MAX_IMAGE_PIXELS)
        self.png_limit = 5 * pixels + 256
        self.json_limit = 4 * ((self.png_limit + 2) // 3) + 1024

    async def ready(self, request):
        self.healthy = await self.probe()
        return JSONResponse(
            {
                "ready": self.healthy,
                "idle": not self.active,
                "gpu": self.gpu,
                "uuid": self.uuid,
                "version": 1,
                "model": self.settings.vllm_served_model,
                "revision": self.settings.vllm_model_revision,
                "element_slots": self.element_slots,
                "shared_slots": self.shared_slots,
                "vl_lanes": min(self.shared_slots, self.settings.vl_lanes),
            },
            status_code=200 if self.healthy else 503,
        )

    async def cancel(self, request):
        key = request.path_params["attempt"]
        if not _valid_attempt(key):
            return _failure(400, "invalid_attempt")
        if key in self.active:
            self.active[key].cancel()
            return JSONResponse({"draining": True})
        if key in self.completed:
            return JSONResponse({"draining": False})
        return _failure(404, "unknown_attempt")

    def _reserve(self, key, document, length):
        if key in self.active or key in self.completed:
            raise ValueError("Duplicate attempt")
        # Reserve all transport buffers up front. Never wait holding partial
        # memory. Element JSON, ASCII, decoded bytes and SDK copies coexist.
        if document:
            reserved = BLOCK_BYTES
        else:
            if length is not None and length > self.json_limit:
                raise TooLarge("Oversized upload")
            reserved = (
                5 * (length if length is not None else self.json_limit) + 2 * META_LIMIT
            )
        slots = 1 if document else self.element_slots
        if (
            sum(a.document == document for a in self.active.values()) >= slots
            or reserved + sum(a.reserved for a in self.active.values()) > self.limit
        ):
            raise BackendUnavailable()
        attempt = self.active[key] = _Attempt(document, reserved)
        return attempt

    def _release(self, key):
        self.active.pop(key).task = None
        self.completed.append(key)

    async def _drain(self, key, attempt):
        if attempt.idle_check is not None:
            await attempt.idle_check
        elif attempt.native:
            await self.backend.wait_idle()
        if attempt.preparation:
            await asyncio.gather(attempt.preparation, return_exceptions=True)
        self._release(key)

    async def __call__(self, scope, receive, send):
        request = Request(scope, receive)
        document = scope["path"].endswith("/blocks")
        try:
            key, length = _headers(request, document)
            if self.healthy is None:
                self.healthy = await self.probe()
            if not self.healthy:
                raise BackendUnavailable()
            attempt = self._reserve(key, document, length)
        except TooLarge:
            return await _failure(413, "file_too_large")(scope, receive, send)
        except ValueError:
            return await _failure(400, "invalid_request")(scope, receive, send)
        except BackendUnavailable:
            return await _failure(503, "backend_unavailable")(scope, receive, send)
        response = _Response(request, send)
        try:
            attempt.task = asyncio.create_task(
                self._run(request, key, attempt, length, response)
            )
            await attempt.task
        except asyncio.CancelledError:
            if not attempt.cancelled:
                raise
            if not attempt.disconnected:
                await response.fail(504, "request_timeout")
        finally:
            attempt.task = None
            # A cancelled coroutine can leave a Paddle thread owning the input.
            # Keep its slot and reservation until native completion is observed.
            if self.active.get(key) is attempt:
                if attempt.native or attempt.preparation:
                    drain = asyncio.create_task(self._drain(key, attempt))
                    self.pending.add(drain)
                    drain.add_done_callback(self.pending.discard)
                else:
                    self._release(key)

    async def _run(self, request, key, attempt, length, response):
        loop = asyncio.get_running_loop()
        start = loop.time()
        timeout = asyncio.timeout_at(start + self.settings.request_timeout)

        def clamp(ms):
            deadline = min(timeout.when(), start + ms / 1000)
            if deadline <= loop.time():
                raise TimeoutError
            timeout.reschedule(deadline)

        async def watch_disconnect():
            if (await request.receive())["type"] == "http.disconnect":
                attempt.disconnected = True
                attempt.cancel()

        async with response:
            async with timeout:
                if attempt.document:
                    block = await decode_block(
                        request.stream(),
                        max_page=self.settings.pdf_max_page_pixels,
                        max_image_pixels=Image.MAX_IMAGE_PIXELS or BLOCK_MAX_PIXELS,
                        max_pages=self.settings.max_pages,
                        content_length=length,
                        timeout_ms=max(1, int(self.settings.request_timeout * 1000)),
                        on_budget=clamp,
                    )
                else:
                    payload = await self._element_body(request, length)
                    clamp(payload["budget_ms"])
                watcher = asyncio.create_task(watch_disconnect())
                try:
                    if attempt.document:
                        attempt.native = True
                        await self._document(block, timeout, response)
                        del block
                        # A timed-out reread may leave valid original pages.
                        # Give wait_idle one turn, without spending the response
                        # budget on native work that can no longer change them.
                        attempt.idle_check = asyncio.create_task(
                            self.backend.wait_idle()
                        )
                        await asyncio.sleep(0)
                        if attempt.idle_check.done():
                            attempt.idle_check.result()
                            self._release(key)
                            await response.end(END)
                        else:
                            await response.end(END_DRAINING)
                    else:
                        await self._element(payload, timeout, attempt, response)
                finally:
                    watcher.cancel()

    async def _element_body(self, request, length):
        body = bytearray()
        async for part in request.stream():
            received = len(body) + len(part)
            if received > self.json_limit:
                raise TooLarge("Oversized upload")
            if length is not None and received > length:
                raise ValueError("Wrong length")
            body.extend(part)
        if length is not None and len(body) != length:
            raise ValueError("Wrong length")
        value = json.loads(body.decode("utf-8"))
        if (
            not isinstance(value, dict)
            or set(value) != {"task", "image_base64", "budget_ms"}
            or not isinstance(value["image_base64"], str)
            or not isinstance(value["task"], str)
            or value["task"] not in TASK_PROMPTS
            or type(value["budget_ms"]) is not int
            or not 1 <= value["budget_ms"] <= 0xFFFFFFFF
        ):
            raise ValueError("Invalid element")
        return value

    async def _element(self, payload, timeout, attempt, response):
        image = payload["image_base64"]
        attempt.preparation = asyncio.create_task(
            asyncio.to_thread(_check_element, image, self.png_limit)
        )
        amount = await asyncio.shield(attempt.preparation)
        attempt.preparation = None
        if (
            amount + sum(a.pixels for a in self.active.values())
            > self.settings.element_memory_bytes
            or amount + sum(a.reserved for a in self.active.values()) > self.limit
        ):
            raise BackendUnavailable()
        attempt.pixels = amount
        attempt.reserved += amount
        budget = timeout.when() - asyncio.get_running_loop().time()
        if budget <= 0:
            raise TimeoutError
        result = await self.client.recognize(image, payload["task"], budget)
        reply = JSONResponse(
            {"text": result.text, "finish_reason": result.finish_reason}
        )
        if len(reply.body) > META_LIMIT:
            raise TooLarge("Response too large")
        await response.json(reply)

    async def _document(self, block, timeout, response):
        queue = asyncio.Queue()

        async def predict():
            try:
                budget = timeout.when() - asyncio.get_running_loop().time()
                if budget <= 0:
                    raise TimeoutError
                return await self.backend.parse_document(
                    block.arrays,
                    self.settings.vl_lanes,
                    self.settings.page_timeout,
                    budget,
                    dpi=block.dpi,
                    reread=block.reread,
                    encode_images=block.encode_images,
                    on_page=queue.put_nowait,
                )
            finally:
                queue.put_nowait(None)

        prediction = asyncio.create_task(predict())
        try:
            while (page := await queue.get()) is not None:
                await response.page(page)
            results = await prediction
            for page in results[response.encoder.index - 1 :]:
                await response.page(page)
            if response.encoder.index != len(block.arrays) + 1:
                raise BackendUnavailable(status_code=502)
        finally:
            if not prediction.done():
                prediction.cancel()
            await asyncio.gather(prediction, return_exceptions=True)


class _Response:
    """Emit safe HTTP errors before sending pages, terminal records after."""

    def __init__(self, request, send):
        self.request = request
        self.send = send
        self.encoder = PageEncoder()
        self.started = False

    async def __aenter__(self):
        return self

    async def json(self, response):
        await response(self.request.scope, self.request.receive, self.send)

    async def page(self, page):
        parts = self.encoder.page(page)
        if not self.started:
            await self.send(
                {
                    "type": "http.response.start",
                    "status": 200,
                    "headers": [(b"content-type", BINARY.encode("ascii"))],
                }
            )
            self.started = True
        for part in parts:
            await self.send(
                {"type": "http.response.body", "body": part, "more_body": True}
            )

    async def end(self, record):
        await self.send({"type": "http.response.body", "body": record})

    async def fail(self, status, code):
        if self.started:
            await self.end(self.encoder.error(code))
        else:
            await self.json(_failure(status, code))

    async def __aexit__(self, kind, exc, tb):
        if exc is None or not isinstance(exc, Exception):
            return False
        if isinstance(exc, ClientDisconnect):
            return True
        if isinstance(exc, (TimeoutError, APITimeoutError)):
            status, code = 504, "request_timeout"
        elif isinstance(exc, BackendUnavailable) and exc.status_code == 503:
            status, code = 503, "backend_unavailable"
        elif isinstance(exc, TooLarge):
            status, code = (
                413,
                "response_too_large" if self.started else "file_too_large",
            )
        elif isinstance(exc, (ValueError, RecursionError)) and not self.started:
            status, code = 400, "invalid_request"
        else:
            status, code = 502, "backend_error"
        await self.fail(status, code)
        return True


def create_worker_app(
    settings,
    *,
    gpu,
    uuid,
    secret,
    backend,
    client,
    probe,
    lifespan=None,
    metrics_http=None,
):
    """Construct private routes with admission ahead of body reads."""
    if not secret:
        raise ValueError("Missing GPU service credential")
    worker = _Worker(settings, gpu, uuid, backend, client, probe)

    async def engine_metrics(request):
        # The model address is bound to this worker at startup. Never forward
        # coordinator headers or return metric labels to callers.
        if metrics_http is None:
            return _failure(503, "backend_unavailable")
        url = httpx.URL(settings.vllm_url).copy_with(path="/metrics")
        try:
            async with (
                asyncio.timeout(2),
                metrics_http.stream(
                    "GET", url, headers={"Accept-Encoding": "identity"}
                ) as reply,
            ):
                reply.raise_for_status()
                if reply.headers.get("content-encoding", "identity") != "identity":
                    raise ValueError("Unexpected metrics encoding")
                data = bytearray()
                async for part in reply.aiter_bytes():
                    if len(data) + len(part) > 4 << 20:
                        raise ValueError("Metrics response too large")
                    data.extend(part)
            values = parse_vllm_metrics(data.decode("utf-8"))
        except (TimeoutError, httpx.HTTPError, ValueError):
            return _failure(503, "backend_unavailable")
        return JSONResponse({"gpu": gpu, "uuid": uuid, "counters": values})

    return Starlette(
        lifespan=lifespan,
        middleware=[Middleware(_Authenticate, secret=secret)],
        routes=[
            Route(f"{PREFIX}/ready", worker.ready),
            Route(f"{PREFIX}/engine-metrics", engine_metrics),
            Route(f"{PREFIX}/attempts/{{attempt}}", worker.cancel, methods=["DELETE"]),
            Route(f"{PREFIX}/blocks", worker, methods=["POST"]),
            Route(f"{PREFIX}/element", worker, methods=["POST"]),
        ],
    )


def _worker_settings(*, load_cached=False):
    env = RuntimeEnvironment(os.environ)
    index = env.get("SDM_GPU_INDEX", "")
    uuid = env.get("SDM_GPU_UUID", "")
    if not re.fullmatch(r"0|[1-9][0-9]*", index) or not env.get("SDM_RUNTIME_ID"):
        raise ValueError("Missing or invalid managed GPU selection")
    # RuntimeEnvironment already checked that exactly this one UUID is visible
    # inside the container. Check the operator's selection against it as well.
    if not uuid or uuid.removeprefix("GPU-") != env.manifest.get("gpu", {}).get(
        "uuid", ""
    ).removeprefix("GPU-"):
        raise ValueError(f"GPU {index} UUID does not match the model")
    config = AutotuneConfig.from_env(env)
    profile = None
    if (
        load_cached
        and config.profile_path
        and env.get("OCR_AUTOTUNE_ACTION") in {"reused", "calibrated"}
    ):
        existing = load_profile(Path(config.profile_path))
        if existing and profile_matches(
            existing,
            build_fingerprint(detect_gpu(), env),
            config.mode,
            config.objective,
        ):
            profile = existing
    try:
        settings = load_settings(env, profile)
    except ValueError as exc:
        raise ValueError(f"GPU {index} has incompatible settings: {exc}") from exc
    command = env.manifest["command"]
    flag = "--served-model-name"
    if (
        settings.vllm_url != f"http://vllm-paddleocr-g{index}:8080/v1"
        or settings.vllm_model_revision != DEFAULT_MODEL_REVISION
        or command.count(flag) != 1
        or command[command.index(flag) + 1 : command.index(flag) + 2]
        != [settings.vllm_served_model]
        or not re.fullmatch(r"[1-9][0-9]*", env.get("FLAGS_gpu_memory_limit_mb", ""))
    ):
        raise ValueError(f"GPU {index} has incompatible model or layout settings")
    return settings, int(index), uuid


def from_environment():
    """Load this GPU's validated profile in a clean process after calibration."""
    settings, index, uuid = _worker_settings(load_cached=True)
    secret = read_secret()
    slots = asyncio.Semaphore(min(settings.vl_max_inflight, settings.vl_max_num_seqs))
    backend = PipelineBackend(settings, settings.vllm_url, slots)
    client = VllmClient(settings, slots, CircuitBreaker())
    http = httpx.AsyncClient(trust_env=False, timeout=2)
    lock = asyncio.Lock()
    warmed = False
    warmup = None

    async def warm():
        fixture = Path(__file__).resolve().parents[1] / "calibration"
        try:
            result = await backend.parse_page(
                (fixture / "plain_text.png").read_bytes(),
                settings.vl_lanes,
                settings.page_timeout,
            )
            return bool(result.get("markdown"))
        except Exception:
            return False
        finally:
            await backend.wait_idle()

    async def probe():
        nonlocal warmed, warmup
        if lock.locked():
            return warmed
        async with lock:
            try:
                reply = await http.get(f"{settings.vllm_url}/models")
                if reply.status_code != 200 or not any(
                    model["id"] == settings.vllm_served_model
                    for model in reply.json()["data"]
                ):
                    warmed = False
                elif not warmed:
                    # A cold predictor can take longer than the health probe
                    # budget. Keep exactly one warm-up across successive polls.
                    if warmup is None:
                        warmup = asyncio.create_task(warm())
                    await asyncio.wait({warmup}, timeout=0.1)
                    if warmup.done():
                        warmed = warmup.result()
                        warmup = None
            except Exception:
                # Fail closed without logging model responses or image content.
                warmed = False
            return warmed

    @asynccontextmanager
    async def lifespan(app):
        try:
            yield
        finally:
            if warmup is not None:
                warmup.cancel()
            await backend.aclose(timeout=8)
            await client.aclose()
            await http.aclose()

    return create_worker_app(
        settings,
        gpu=index,
        uuid=uuid,
        secret=secret,
        backend=backend,
        client=client,
        probe=probe,
        lifespan=lifespan,
        metrics_http=http,
    )


def main():
    """Calibrate only the assigned GPU, then discard calibration's CUDA state."""
    from autotune_entrypoint import prepare

    _worker_settings()
    read_secret()
    prepare()
    command = [
        "uvicorn",
        "ocrserver.gpu_worker:from_environment",
        "--factory",
        "--host",
        "0.0.0.0",
        "--port",
        "8022",
        "--workers",
        "1",
        "--timeout-graceful-shutdown",
        "10",
        "--no-access-log",
    ]
    os.execvp(command[0], command)


if __name__ == "__main__":
    main()
