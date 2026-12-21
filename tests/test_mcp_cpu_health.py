"""MCP CPU preflight must not confuse disabled vLLM with archives."""

import httpx
from test_mcp_tools import HEALTH, PNG, harness
from ocr_mcp.responses import HealthPayload
from ocr_mcp.tools.health import archive_only

CPU = dict(
    HEALTH,
    mode="ocr",
    ocr_enabled=True,
    vllm="disabled",
    inference_backend="llama.cpp",
    backend_status="reachable",
)


def test_cpu_is_not_archive_only():
    health = HealthPayload.model_validate(CPU).model_dump()
    assert health["inference_backend"] == "llama.cpp" and not archive_only(health)


async def test_degraded_cpu_prevents_inference():
    def offline(req):
        return httpx.Response(
            200, json=dict(CPU, status="degraded", backend_status="unreachable")
        )

    async with harness(offline) as (client, calls):
        result = await client.call_tool(
            "ocr_recognize_image", {"params": {"image_base64": PNG}}
        )
        assert result.is_error
        assert [(r.method, r.url.path) for r in calls] == [("GET", "/health")]


def test_invalid_backend_is_rejected():
    import pytest

    with pytest.raises(ValueError):
        HealthPayload.model_validate(dict(CPU, backend_status="unknown"))
