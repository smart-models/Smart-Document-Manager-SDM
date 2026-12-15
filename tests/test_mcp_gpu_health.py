"""MCP continues in reduced capacity only after readiness."""

import pytest
from types import SimpleNamespace
from unittest.mock import AsyncMock


@pytest.mark.parametrize("status,available", [("healthy", True), ("degraded", False)])
async def test_mcp_pool_preflight(status, available):
    from ocr_mcp.tools.health import require_healthy, ToolError

    payload = dict(
        status=status,
        mode="ocr",
        ocr_enabled=True,
        vllm="reachable",
        version="1.1.0",
        model="PaddlePaddle/PaddleOCR-VL-1.8",
        pipeline_version="v1.8",
        autotune={"action": "per_worker"},
    )
    client = SimpleNamespace(request=AsyncMock(return_value=payload))
    ctx = SimpleNamespace(client=client)
    if available:
        await require_healthy(ctx)
    else:
        with pytest.raises(ToolError):
            await require_healthy(ctx)
    client.request.assert_awaited_once_with("GET", "/health")


async def test_mcp_explains_and_preserves_partial_capacity():
    import httpx
    from test_mcp_tools import HEALTH, LOCAL_LIMITS, harness

    health = {**HEALTH, "autotune": {"action": "per_worker"}}
    stats = {
        "queue_size": 1.0,
        "active": 1.0,
        "gpu_workers_total": 2,
        "gpu_workers_ready": 1,
        "gpu_workers_busy": 1,
    }

    def upstream(req):
        assert req.method == "GET" and not req.url.query
        return httpx.Response(
            200, json={"/health": health, "/stats": stats}[req.url.path]
        )

    async with harness(upstream) as (client, _calls):
        descriptions = {
            t.name: t.description for t in (await client.list_tools()).tools
        }
        result = await client.call_tool("ocr_check_health", {"params": {}})
        assert result.structured_content == {**health, "mcp": LOCAL_LIMITS}
        for fmt in ("markdown", "json"):
            result = await client.call_tool(
                "ocr_get_stats", {"params": {"response_format": fmt}}
            )
            assert result.structured_content == stats
        assert "per_worker" in descriptions["ocr_check_health"]
        for key in stats:
            assert key in descriptions["ocr_get_stats"]


@pytest.mark.parametrize(
    "tool,route",
    [
        ("ocr_parse_document", "/parse"),
        ("ocr_recognize_image", "/ocr"),
        ("ocr_create_rag_chunks", "/parse/chunks"),
    ],
)
async def test_mcp_group_transitions_timeout_never_reposts(tool, route):
    import httpx
    from test_mcp_tools import HEALTH, PNG, harness
    from ocrserver.gpu_pool import pool_health

    def upstream(req):
        if req.url.path == "/health":
            return httpx.Response(
                200, json={**HEALTH, **state, "autotune": {"action": "per_worker"}}
            )
        assert req.url.path == route
        raise httpx.ReadTimeout("response interrupted")

    started = False
    params = {"image_base64": PNG}
    if route == "/parse/chunks":
        params["options"] = {"max_tokens": 512}
    async with harness(upstream) as (client, calls):
        for count, allowed in [(1, False), (2, True), (1, True), (0, False), (1, True)]:
            started, state = pool_health(count, 2, started)
            calls.clear()
            result = await client.call_tool(tool, {"params": params})
            assert result.is_error
            assert [(r.method, r.url.path) for r in calls] == [("GET", "/health")] + (
                [("POST", route)] if allowed else []
            )
