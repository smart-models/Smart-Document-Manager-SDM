"""Exercise the public API through isolated mocked GPU workers."""

import asyncio
import json
from uuid import UUID

import httpx
import pytest
from test_mcp_tools import PNG

from ocr_server import create_app
from ocrserver.config import Settings, coordinator_devices
from ocrserver.gpu_client import GpuGroup
from ocrserver.gpu_wire import decode_block, encode_pages
from ocrserver.vllm_client import BackendUnavailable


@pytest.mark.parametrize(
    "indices,uuids",
    [
        ("2", "GPU-A"),
        ("2,2", "GPU-A,GPU-B"),
        ("2,0", "GPU-A,GPU-A"),
        ("2,0", ""),
        ("0,1", "GPU-A"),
        ("02,3", "GPU-A,GPU-X"),
        ("0,1", "GPU-A,"),
    ],
)
def test_bad_identity_fails_before_client_creation(indices, uuids):
    with pytest.raises(ValueError):
        coordinator_devices({"OCR_GPU_DEVICES": indices, "SDM_GPU_UUIDS": uuids})


def test_managed_devices_only():
    assert coordinator_devices({}) == {}
    env = {"OCR_GPU_DEVICES": "2,0", "SDM_GPU_UUIDS": "GPU-B,GPU-A"}
    assert coordinator_devices(env) == {2: "GPU-B", 0: "GPU-A"}
    assert not coordinator_devices(dict(env, OCR_ARCHIVE_ONLY="true"))


class Workers:
    """Instrument calls to a pair of different engines."""

    def __init__(self):
        self.online = {0, 2}
        self.busy = set()
        self.requests = []
        self.cancelled = []
        self.barrier = None
        self.fail = None
        self.ids = {0: "GPU-A", 2: "GPU-B"}
        self.settings = Settings(api_tokens="external:browser")
        self.group = GpuGroup(
            self.settings,
            dict(self.ids),
            "private",
            transport=httpx.MockTransport(self.request),
        )

    async def request(self, req):
        assert req.headers["authorization"] == "Bearer private"
        assert req.url.host in {"ocr-worker-g0", "ocr-worker-g2"}
        gpu = int(req.url.host[-1])
        assert req.url.port == 8022
        if req.method == "GET":
            assert req.url.path == "/internal/v1/ready"
            return httpx.Response(
                200,
                json=dict(
                    gpu=gpu,
                    ready=gpu in self.online,
                    uuid=self.ids[gpu],
                    idle=gpu not in self.busy,
                    version=1,
                    element_slots=1,
                    shared_slots=1,
                    vl_lanes=1,
                    model=self.settings.vllm_served_model,
                    revision=self.settings.vllm_model_revision,
                ),
            )
        if req.method == "DELETE":
            self.cancelled.append(req.url.path.split("/")[-1])
            return httpx.Response(200, json={"draining": True})
        assert UUID(req.headers["X-SDM-Attempt"]).version == 4
        self.requests.append((gpu, req.url.path, req.headers["X-SDM-Attempt"]))
        if self.fail:
            return await self.fail(req)
        if req.url.path == "/internal/v1/element":
            assert json.loads(req.content)["task"] == "ocr"
            return httpx.Response(
                200, json={"text": "result", "finish_reason": "length"}
            )
        assert req.url.path == "/internal/v1/blocks"
        block = await decode_block(req.stream, max_page=25_000_000)
        assert len(block.arrays) == 1
        assert gpu not in self.busy
        self.busy.add(gpu)
        if self.barrier and len(self.requests) <= 2:
            await asyncio.wait_for(self.barrier.wait(), 3)
        self.busy.remove(gpu)
        page = {
            "markdown": "page",
            "blocks": [dict(type="text", content="page", order=1, bbox=[0, 0, 1, 1])],
            "images": [],
        }
        return httpx.Response(
            200,
            content=b"".join(encode_pages([page])),
            headers={"content-type": "application/octet-stream"},
        )

    def api(self):
        app = create_app(self.settings, gpu_group=self.group)
        return httpx.AsyncClient(
            transport=httpx.ASGITransport(app),
            base_url="http://client",
            headers={"Authorization": "Bearer external"},
        )


async def test_real_routes_and_group_health():
    w = Workers()
    async with w.api() as client:
        for online, expected in [
            ({2}, False),
            ({0}, False),
            ({0, 2}, True),
            ({2}, True),
            (set(), False),
            ({0}, True),
        ]:
            w.online = online
            await w.group.refresh()
            health = (await client.get("/health")).json()
            assert (health["status"] == "healthy") == expected
            assert "GPU-" not in str(health) and "gpu_workers_total" not in str(health)
            stats = (await client.get("/stats")).json()
            assert stats["gpu_workers_ready"] == len(online)
            assert stats["gpu_workers_total"] == 2
            assert (
                f"ocr_gpu_workers_ready {len(online)}.0"
                in (await client.get("/metrics")).text
            )
            before = len(w.requests)
            r = await client.post("/ocr", json={"image_base64": PNG, "task": "ocr"})
            assert len(w.requests) == before + int(expected)
            if expected:
                assert r.json()["result"] == "result"
                assert r.json()["warnings"][0]["code"] == "generation_truncated"
                assert w.requests[-1][0] in online
            else:
                assert r.status_code == 503
                assert (await client.post("/parse", content=b"x")).status_code == 503
                assert (
                    await client.post("/parse/chunks", content=b"x")
                ).status_code == 503
        w.ids[0] = "GPU-B"
        await w.group.refresh()
        assert not w.group.pool.available
    await w.group.aclose()


async def test_three_documents_run_on_two_workers():
    w = Workers()
    w.barrier = asyncio.Barrier(2)
    await w.group.refresh()
    async with w.api() as client:
        results = await asyncio.gather(
            *[
                client.post("/parse", json={"image_base64": PNG, "output": "both"})
                for _ in range(3)
            ]
        )
        assert [r.status_code for r in results] == [200] * 3
        assert all(
            r.json()["pages"][0]["blocks"][0]["content"] == "page" for r in results
        )
        assert {gpu for gpu, *_ in w.requests[:2]} == {0, 2}
        assert len(set(row[2] for row in w.requests)) == 3
        assert w.group.pool.stats["gpu_workers_busy"] == 0
    await w.group.aclose()


async def test_element_timeout_never_reposts():
    async def hang(req):
        raise httpx.ReadTimeout("no reply")

    w = Workers()
    await w.group.refresh()
    w.fail = hang
    with pytest.raises((BackendUnavailable, TimeoutError)):
        await w.group.recognize(PNG, "ocr", 1)
    assert len(w.requests) == 1
    await w.group.aclose()
    assert w.cancelled == [w.requests[0][2]]


@pytest.mark.parametrize(
    "change",
    [
        None,
        {"quality": "bad"},
        {"elapsed": "bad"},
        {"width": "bad"},
        {"quality": {"suspects": [{"block_id": 1, "block_type": "text"}]}},
        {"quality": {"suspects": [{"block_id": 1, "block_type": "text", "reason": 2}]}},
    ],
)
async def test_bad_next_block_retains_previous_progress(change):
    import numpy as np
    from ocrserver.gpu_wire import RECORD

    w = Workers()
    await w.group.refresh()
    lease = await w.group.reserve()
    records = []

    async def broken(request):
        body = b"".join(
            encode_pages([{"markdown": "later", "blocks": [], **(change or {})}])
        )
        if change is None:
            body = body[: -RECORD.size]
        return httpx.Response(
            200, headers={"content-type": "application/octet-stream"}, content=body
        )

    try:
        image = np.zeros((1, 1, 3), dtype=np.uint8)
        await lease.parse_document([image], 1, 2, 2, on_page=records.append)
        w.fail = broken
        pages = await lease.parse_document([image], 1, 2, 2, on_page=records.append)
        assert pages[0]["error"] == "backend_error"
        assert len(records) == 1 and records[0]["markdown"] == "page"
    finally:
        await lease.release()
        await w.group.aclose()


async def test_completed_document_quarantines_pending_native_work_without_cancel():
    import numpy as np
    from ocrserver.gpu_wire import END_DRAINING, PageEncoder

    w = Workers()
    await w.group.refresh()
    lease = await w.group.reserve()

    async def recovered(req):
        w.busy.add(lease.gpu)
        page = {"markdown": "original", "blocks": []}
        return httpx.Response(
            200,
            headers={"content-type": "application/octet-stream"},
            content=b"".join([*PageEncoder().page(page), END_DRAINING]),
        )

    w.fail = recovered
    pages = await lease.parse_document([np.zeros((1, 1, 3), dtype=np.uint8)], 1, 2, 2)
    assert pages[0]["markdown"] == "original"
    await lease.release()
    await w.group.refresh()
    assert w.group.pool.stats["gpu_workers_ready"] == 1
    w.busy.clear()
    await w.group.refresh()
    assert w.group.pool.stats["gpu_workers_ready"] == 2
    await w.group.aclose()
    assert not w.cancelled


async def test_cancelled_document_quarantined_until_idle():
    entered = asyncio.Event()

    async def hang(req):
        entered.set()
        await asyncio.Event().wait()

    w = Workers()
    w.fail = hang
    await w.group.refresh()
    async with w.api() as client:
        task = asyncio.create_task(client.post("/parse", json={"image_base64": PNG}))
        await asyncio.wait_for(entered.wait(), 3)
        w.busy.add(w.requests[0][0])
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await w.group.refresh()
        assert w.group.pool.stats["gpu_workers_ready"] == 1
        w.busy.clear()
        await w.group.refresh()
        assert w.group.pool.stats["gpu_workers_ready"] == 2
    await w.group.aclose()
    assert w.cancelled == [w.requests[0][2]]


@pytest.mark.parametrize("drain", [False, True])
async def test_real_private_http_roundtrip_and_pinning(drain):
    from unittest.mock import AsyncMock
    from test_mcp_schema import FakePipeline, FakeRecognizer
    from ocrserver.gpu_worker import create_worker_app
    from ocrserver.schemas import Block
    import numpy as np

    settings = Settings()
    peers = {}
    pipelines = {}
    idle = asyncio.Event()
    if not drain:
        idle.set()

    class Pipeline(FakePipeline):
        broken = False

        async def wait_idle(self):
            await idle.wait()

        async def parse_document(self, *args, **kwargs):
            callback = kwargs.pop("on_page")
            pages = await super().parse_document(*args, **kwargs)
            if self.broken:
                return [{"error": "page timed out after 3.0s", "elapsed": 0.1}]
            for page in pages:
                page["blocks"] = [
                    Block(
                        type="text",
                        content="real private contract",
                        bbox=[0, 0, 1, 1],
                        order=1,
                    )
                ]
                callback(page)
            return pages

    devices = {0: "GPU-A", 2: "GPU-B"}
    for i, uid in devices.items():
        pipelines[i] = Pipeline()
        peers[f"ocr-worker-g{i}"] = httpx.ASGITransport(
            app=create_worker_app(
                settings,
                gpu=i,
                uuid=uid,
                secret="fixture",
                backend=pipelines[i],
                client=FakeRecognizer(),
                probe=AsyncMock(return_value=True),
            )
        )

    class RouteByHost(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request):
            return await peers[request.url.host].handle_async_request(request)

    g = GpuGroup(settings, devices, "fixture", transport=RouteByHost())
    await g.refresh()
    assert g.pool.available
    lease = await g.reserve()
    try:
        for count in range(2):
            image = np.zeros((2, 2, 3), dtype=np.uint8)
            if count and drain:
                # The next block stays pinned while the previous reread drains.
                pending = asyncio.create_task(lease.parse_document([image], 1, 2, 2))
                await asyncio.sleep(0.02)
                assert not pending.done() and len(pipelines[lease.gpu].calls) == 1
                idle.set()
                assert (await pending)[0]["blocks"][
                    0
                ].content == "real private contract"
                continue
            pages = await lease.parse_document([image], 1, 0.3, 0.3)
            assert pages[0]["blocks"][0].content == "real private contract"
    finally:
        idle.set()
        await lease.release()
    assert sorted(len(p.calls) for p in pipelines.values()) == [0, 2]
    app = create_app(settings, gpu_group=g)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app), base_url="http://client"
    ) as client:
        for route in ["/parse", "/ocr"]:
            result = await client.post(route, json={"image_base64": PNG})
            assert result.status_code == 200, result.text
        assert (await client.get("/internal/v1/ready")).status_code == 404
        Pipeline.broken = True
        key = "0f8fad5b-d9cb-469f-a165-70867728950e"
        result = await client.post(
            "/parse", json={"image_base64": PNG, "progress_id": key}
        )
        assert result.status_code == 200
        assert result.json()["pages"][0]["error"] == "request_timeout"
        progress = (await client.get("/parse/progress/" + key)).json()
        assert progress["pages_failed"] == 1 and progress["pages_done"] == 0
    await g.aclose()


async def test_response_deadline_and_slots():
    w = Workers()
    await w.group.refresh()
    first, second = await asyncio.gather(
        w.group.pool.acquire_element(), w.group.pool.acquire_element()
    )
    assert {first, second} == {0, 2}
    with pytest.raises(TimeoutError):
        await w.group.recognize(PNG, "ocr", 0.01)
    assert w.requests == []
    for gpu in [first, second]:
        await w.group.pool.release_element(gpu, 0.2, uncertain=False)
    await w.group.aclose()


async def test_per_worker_error_after_one_page_is_preserved():
    import numpy as np
    from ocrserver.gpu_wire import PageEncoder

    w = Workers()

    async def partial(req):
        encoder = PageEncoder()
        parts = encoder.page(dict(markdown="completed", blocks=[], images=[]))
        return httpx.Response(
            200,
            headers={"content-type": "application/octet-stream"},
            content=b"".join([*parts, encoder.error("backend_error")]),
        )

    w.fail = partial
    await w.group.refresh()
    lease = await w.group.reserve()
    try:
        pages = await lease.parse_document(
            [np.zeros((1, 1, 3), dtype=np.uint8)] * 2, 1, 3, 3
        )
        assert pages[0]["markdown"] == "completed"
        assert pages[1]["error"] == "backend_error"
    finally:
        await lease.release()
        await w.group.aclose()
    assert len(w.requests) == 1


def test_coordinator_import_ignores_local_manifest_and_profile(monkeypatch):
    import ocr_server
    from ocrserver import gpu_wire

    monkeypatch.setenv("OCR_GPU_DEVICES", "0,2")
    monkeypatch.setenv("SDM_GPU_UUIDS", "GPU-A,GPU-B")
    monkeypatch.setenv("SDM_RUNTIME_ID", "unused")
    monkeypatch.setattr(
        ocr_server, "_load_and_validate_profile", lambda *a: pytest.fail("local tuning")
    )
    monkeypatch.setattr(
        ocr_server, "PipelineBackend", lambda *a: pytest.fail("local Paddle")
    )
    monkeypatch.setattr(gpu_wire, "read_secret", lambda: "fixture")
    app = ocr_server._build_app()
    assert not any(path.startswith("/internal/") for path in app.openapi()["paths"])


def test_group_plans_tiff_from_actual_dimensions_without_predecoding(monkeypatch):
    import io
    from PIL import Image
    import ocr_server

    frames = [Image.new("RGB", (4, 3), color=c) for c in ("white", "black", "blue")]
    data = io.BytesIO()
    frames[0].save(data, format="TIFF", save_all=True, append_images=frames[1:])
    monkeypatch.setattr(ocr_server, "BLOCK_MAX_PIXELS", 20)
    monkeypatch.setattr(
        ocr_server, "load_image_pages", lambda *a: pytest.fail("decoded the whole file")
    )
    plan, _ = ocr_server._prepare_document(
        data.getvalue(), 250, 3, False, Settings(pdf_max_page_pixels=5), remote=True
    )
    assert plan.blocks == [range(0, 1), range(1, 2), range(2, 3)]
    result = plan.render(plan.blocks[2])
    assert len(result) == 1
    assert result[0][0, 0].tolist() == [255, 0, 0]
    plan.close()


def test_page_failure_remains_a_page_result():
    from ocrserver.gpu_client import _page

    assert _page({"error": "backend_error", "elapsed": 0.0})["error"] == "backend_error"


@pytest.mark.parametrize(
    "status,code",
    [(502, "backend_error"), (504, "request_timeout"), (503, "backend_unavailable")],
)
async def test_real_document_error_identity(status, code):
    w = Workers()

    async def unavailable(req):
        return httpx.Response(status, json={"code": code})

    w.fail = unavailable
    await w.group.refresh()
    async with w.api() as client:
        result = await client.post("/parse", json={"image_base64": PNG})
        assert result.status_code == status
        assert result.json()["detail"]["code"] == code
    await w.group.aclose()
    assert len(w.requests) == 1
