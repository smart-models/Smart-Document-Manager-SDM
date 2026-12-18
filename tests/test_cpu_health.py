"""CPU availability requires an explicit model probe."""

import httpx
import pytest
from test_mcp_schema import FakePipeline, FakeRecognizer

import ocr_server
from ocrserver.config import Settings


@pytest.mark.parametrize("alias,ready", [("other", False), ("PaddleOCR-VL-0.9B", True)])
async def test_alias_is_required(alias, ready):
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda req: httpx.Response(200, json={"data": [{"id": alias}]})
        )
    ) as client:
        assert await ocr_server._backend_ready(client, Settings(cpu_only=True)) is ready


async def test_cpu_health_and_recovery(monkeypatch):
    state = False

    async def probe(*args):
        return state

    monkeypatch.setattr(ocr_server, "_backend_ready", probe)
    app = ocr_server.create_app(
        Settings(cpu_only=True), FakePipeline(), FakeRecognizer()
    )
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client,
    ):
        for state in (False, True, False):
            await app.state.probe_backend()
            body = (await client.get("/health")).json()
            assert body["status"] == ("healthy" if state else "degraded")
            assert body["backend_status"] == ("reachable" if state else "unreachable")
            assert body["inference_backend"] == "llama.cpp"
            assert body["ocr_enabled"] and body["vllm"] == "disabled"
            assert body["autotune"]["action"] == "disabled"
            assert ocr_server.VLLM_UP._value.get() == 0
            if not state:
                assert (await client.post("/parse")).status_code == 503
