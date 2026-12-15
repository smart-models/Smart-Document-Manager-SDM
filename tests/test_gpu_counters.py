"""End-to-end counter collection with no live model or GPU."""

import httpx
import benchmark
from ocr_server import create_app
from ocrserver.config import Settings
from ocrserver.gpu_client import GpuGroup


KEY = "vllm:request_success_total"
UUIDS = ["GPU-abc", "GPU-def"]


async def test_coordinator_collects_one_snapshot_per_worker_only_on_request():
    settings = Settings(api_tokens="external:operator")
    calls = []

    async def route(req):
        calls.append(req.url.host)
        assert req.headers["authorization"] == "Bearer fixture"
        assert req.url.path == "/internal/v1/engine-metrics"
        i = int(req.url.host[-1])
        if i == 2 and len(calls) > 2:
            return httpx.Response(503)
        return httpx.Response(
            200,
            json={
                "gpu": i,
                "uuid": UUIDS[i // 2],
                "counters": {KEY: i + 1, "other": 45},
            },
        )

    group = GpuGroup(
        settings,
        dict(zip([0, 2], UUIDS)),
        "fixture",
        transport=httpx.MockTransport(route),
    )
    app = create_app(settings, gpu_group=group)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app), base_url="http://api"
    ) as client:
        assert (await client.get("/stats?gpu_engines=true")).status_code == 401
        client.headers["authorization"] = "Bearer external"
        assert "gpu_engines" not in (await client.get("/stats")).json()
        assert not calls
        result = await benchmark._fetch_group_snapshot(client, "http://api", UUIDS)
        assert result == [{KEY: 1}, {KEY: 3}]
        after = await benchmark._fetch_group_snapshot(client, "http://api", UUIDS)
        assert after == [{KEY: 1}, {}]
        assert await benchmark._fetch_group_snapshot(
            client, "http://api", UUIDS[::-1]
        ) == [{}, {}]
    await group.aclose()


async def test_worker_metrics_only_returns_allowed_counters(monkeypatch, tmp_path):
    from test_gpu_worker import managed_environment
    from ocrserver import gpu_worker

    env = managed_environment(tmp_path, monkeypatch)
    monkeypatch.setattr(gpu_worker.os, "environ", env)
    monkeypatch.setattr(gpu_worker, "read_secret", lambda: "fixture")

    async def engine(req):
        assert "Authorization" not in req.headers
        assert str(req.url) == "http://vllm-paddleocr-g2:8080/metrics"
        return httpx.Response(200, text=f'{KEY}{{model_name="private"}} 4\nother 10\n')

    factory = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: factory(transport=httpx.MockTransport(engine), **kw),
    )
    app = gpu_worker.from_environment()
    async with (
        app.router.lifespan_context(app),
        factory(transport=httpx.ASGITransport(app), base_url="http://worker") as c,
    ):
        path = "/internal/v1/engine-metrics"
        assert (await c.get(path)).status_code == 401
        result = await c.get(path, headers={"Authorization": "Bearer fixture"})
        assert result.status_code == 200
        assert result.json() == {"gpu": 2, "uuid": "GPU-fixture", "counters": {KEY: 4}}
