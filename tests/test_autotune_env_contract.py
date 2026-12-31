"""Regression coverage for the autotune environment contract."""

import json

import pytest

import autotune_entrypoint
from ocrserver.autotune.fingerprint import build_fingerprint
from ocrserver.autotune.profile import AutotuneConfig
from ocrserver.autotune.runner import run
from ocrserver.config import Settings


@pytest.mark.parametrize(
    "key,value",
    [
        ("OCR_PARSE_DPI", "400"),
        ("OCR_LAYOUT_THREADS", "1"),
        ("OCR_VL_LANES", "3"),
        ("OCR_PAGE_TIMEOUT", "20"),
    ],
)
def test_measurement_settings_invalidate_profile(monkeypatch, key, value):
    monkeypatch.setattr("ocrserver.autotune.fingerprint._source_digest", lambda: "same")
    assert build_fingerprint(None, {}) != build_fingerprint(None, {key: value})


def test_resolved_defaults_and_secrets_do_not_invalidate_profile(monkeypatch):
    monkeypatch.setattr("ocrserver.autotune.fingerprint._source_digest", lambda: "same")
    assert build_fingerprint(None, {}) == build_fingerprint(
        None,
        {
            "OCR_PARSE_DPI": "250",
            "OCR_SERVER_API_TOKENS": "not-a-real-token:test",
        },
    )


def test_engine_command_invalidation(monkeypatch, tmp_path):
    path = tmp_path / "hardware.json"
    manifest = {
        "schema_version": 1,
        "gpu": None,
        "tier": {},
        "vllm_version": "test",
        "command": ["vllm", "--max-model-len", "16384"],
    }
    path.write_text(json.dumps(manifest))
    env = {"OCR_VLLM_HARDWARE_FILE": str(path)}
    before = build_fingerprint(None, env)
    manifest["command"][-1] = "8192"
    path.write_text(json.dumps(manifest))
    assert before != build_fingerprint(None, env)


def test_manual_axes_are_measured_and_not_swept():
    seen = []

    def measure(candidate, items):
        seen.append(dict(candidate))
        return {
            "pages_per_min": 10.0,
            "p95_seconds": 1.0,
            "outputs": ["stable"] * len(items),
            "cers": [0.1] * len(items),
            "durations_seconds": [1.0] * len(items),
            "kv_cache_pct": 0.1,
            "metric_samples": 1,
        }

    result = run(
        AutotuneConfig(),
        {},
        {
            "OCR_VL_LANES": "3",
            "OCR_LAYOUT_THREADS": "1",
        },
        measure_fn=measure,
    )
    assert result["action"] == "calibrated"
    assert seen == [{"vl_lanes": 3, "page_parallelism": 1, "layout_threads": 1}] * 2
    assert result["decisions"] == seen[0]


def test_fallback_does_not_load_previous_profile(monkeypatch):
    import ocr_server

    monkeypatch.setenv("OCR_AUTOTUNE_PROFILE", "previous-profile.json")
    monkeypatch.setenv("OCR_AUTOTUNE_ACTION", "fallback")

    def forbidden(*_args):
        raise AssertionError("fallback attempted to load old profile")

    monkeypatch.setattr("ocrserver.autotune.profile.load_profile", forbidden)
    assert ocr_server._load_and_validate_profile() is None


def test_nonserial_pages_are_rejected():
    with pytest.raises(ValueError, match="page_parallelism"):
        Settings(page_parallelism=2)


@pytest.mark.asyncio
async def test_measurement_uses_effective_pdf_and_timeout_settings(monkeypatch):
    from PIL import Image

    calls = []
    image = Image.new("RGB", (1, 1))

    def rasterize(raw, **kwargs):
        calls.append(kwargs)
        return [image]

    async def fetch(_url):
        return {"kv_cache_pct": 0.1, "preemption_total": 0}

    async def monitor(_url, stop):
        await stop.wait()
        return {"peak_kv_cache_pct": 0.1, "preemption_total": 0, "samples": 1}

    class Pipeline:
        async def parse_document(self, pages, lanes, page_timeout, timeout, **kwargs):
            calls.append((lanes, page_timeout, timeout))
            for page in pages:
                page.close()
            return [{"markdown": "expected"}]

    monkeypatch.setattr("ocrserver.pdf_utils.rasterize_pdf_bgr", rasterize)
    monkeypatch.setattr(autotune_entrypoint, "_fetch_vllm_metrics", fetch)
    monkeypatch.setattr(autotune_entrypoint, "_monitor_vllm_metrics", monitor)
    settings = Settings(
        parse_dpi=300,
        max_pages=10,
        pdf_max_page_pixels=50_000_000,
        page_timeout=25,
        request_timeout=70,
    )
    await autotune_entrypoint._measure_workload(
        Pipeline(),
        {"vl_lanes": 3},
        [("pdf", b"pdf", "expected")],
        settings.vllm_url,
        settings,
    )
    assert calls == [
        {
            "dpi": 300,
            "max_pages": 10,
            "max_page_pixels": 50_000_000,
        },
        (3, 25, 70),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("table_reread", [True, False])
async def test_calibration_reads_pdf_tables_again_as_parse_does(
    monkeypatch, table_reread
):
    """Calibration measures the /parse pipeline, second readings included.

    PaddleOCR-VL 1.8 can loop on the dot leaders of the IRS form's table;
    /parse reads such a block again (OCR_TABLE_REREAD), so calibration must
    too, or it scores a reading /parse never serves.
    """
    from PIL import Image

    from ocrserver.metrics import GPU_PIPELINE_SECONDS

    rereads = []
    timer = GPU_PIPELINE_SECONDS.labels(phase="reread")
    timer.observe(2.0)  # Previous candidate, outside the measurement.

    async def fetch(_url):
        return {"kv_cache_pct": 0.1, "preemption_total": 0}

    async def monitor(_url, stop):
        await stop.wait()
        return {"peak_kv_cache_pct": 0.1, "preemption_total": 0, "samples": 1}

    class Pipeline:
        async def parse_document(self, pages, *args, reread=False, **kwargs):
            rereads.append(reread)
            if reread:
                timer.observe(0.25)
            for page in pages:
                page.close()
            return [{"markdown": "expected"}]

    monkeypatch.setattr(
        "ocrserver.pdf_utils.rasterize_pdf_bgr",
        lambda raw, **kwargs: [Image.new("RGB", (1, 1))],
    )
    monkeypatch.setattr(autotune_entrypoint, "_fetch_vllm_metrics", fetch)
    monkeypatch.setattr(autotune_entrypoint, "_monitor_vllm_metrics", monitor)
    settings = Settings(table_reread=table_reread)
    result = await autotune_entrypoint._measure_workload(
        Pipeline(),
        {"vl_lanes": 2},
        [("pdf", b"pdf", "expected")],
        settings.vllm_url,
        settings,
    )
    assert rereads == [table_reread]
    assert result["reread_seconds"] == pytest.approx([0.25 if table_reread else 0.0])


@pytest.mark.asyncio
async def test_layout_initialization_precedes_page_warmup(monkeypatch):
    import httpx
    from types import SimpleNamespace

    calls = []

    class Pipeline:
        def __init__(self, *args, **kwargs):
            pass

        async def initialize(self, timeout):
            calls.append(("load", timeout))

        async def parse_page(self, raw, lanes, timeout):
            calls.append(("page", timeout))
            return {"markdown": "ok"}

        async def aclose(self, timeout):
            calls.append(("closed", timeout))

    factory = httpx.AsyncClient
    transport = httpx.MockTransport(lambda _: httpx.Response(200))
    monkeypatch.setattr(httpx, "AsyncClient", lambda: factory(transport=transport))
    monkeypatch.setattr("ocrserver.pipeline_backend.PipelineBackend", Pipeline)
    item = SimpleNamespace(
        name="plain", kind="text", path="plain_text.png", ground_truth="ok"
    )
    result = await autotune_entrypoint._async_measure(
        {"vl_lanes": 2},
        [item],
        "http://test/v1",
        "model",
        Settings(request_timeout=600, page_timeout=20),
    )
    assert calls == [("load", 600), ("page", 20), ("page", 20), ("closed", 5)]
    assert result["load_seconds"] >= 0


@pytest.mark.asyncio
async def test_undrained_predictor_invalidates_measurement(monkeypatch):
    import httpx
    from types import SimpleNamespace

    class Pipeline:
        def __init__(self, *args, **kwargs):
            pass

        async def initialize(self, timeout):
            pass

        async def aclose(self, timeout):
            return False

    async def measure(*_args, **_kwargs):
        return {"measurement": "completed"}

    factory = httpx.AsyncClient
    transport = httpx.MockTransport(lambda _: httpx.Response(200))
    monkeypatch.setattr(httpx, "AsyncClient", lambda: factory(transport=transport))
    monkeypatch.setattr("ocrserver.pipeline_backend.PipelineBackend", Pipeline)
    monkeypatch.setattr(autotune_entrypoint, "_measure_workload", measure)
    item = SimpleNamespace(
        name="plain", kind="text", path="plain_text.png", ground_truth="expected"
    )
    with pytest.raises(RuntimeError, match="native work"):
        await autotune_entrypoint._async_measure(
            {"vl_lanes": 2}, [item], "http://test/v1", "model"
        )


def test_sweep_stops_after_loss_of_measurement_isolation():
    from ocrserver.autotune.runner import MeasurementIsolationError

    seen = []

    def measure(candidate, items):
        seen.append(candidate["vl_lanes"])
        if candidate["vl_lanes"] != 2:
            raise MeasurementIsolationError("native work remains")
        return {
            "pages_per_min": 10.0,
            "p95_seconds": 1.0,
            "outputs": ["stable"] * len(items),
            "cers": [0.1] * len(items),
            "durations_seconds": [1.0] * len(items),
            "kv_cache_pct": 0.1,
            "metric_samples": 1,
        }

    result = run(AutotuneConfig(mode="full"), {}, {}, measure_fn=measure)
    assert result["action"] == "fallback"
    assert "native work" in result["reason"]
    assert seen == [2, 2, 4]


def test_consumed_autotune_environment_has_a_documented_contract():
    import ast
    import re
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    files = [root / "autotune_entrypoint.py", root / "vllm/stage1_entrypoint.py"]
    files.extend((root / "ocrserver/autotune").glob("*.py"))
    consumed = set()
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for call in ast.walk(tree):
            if not isinstance(call, ast.Call):
                continue
            name = getattr(call.func, "attr", getattr(call.func, "id", ""))
            if name not in {"get", "_env_str", "_env_int", "_env_bool", "_env_float"}:
                continue
            for arg in call.args[:2]:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    if arg.value.startswith(("OCR_", "VLLM_")):
                        consumed.add(arg.value)
    public = set(
        re.findall(r"^\s*#?\s*(OCR_\w+)\s*=", (root / ".env.example").read_text(), re.M)
    )
    internal = {
        "OCR_AUTOTUNE_PROFILE",
        "OCR_VLLM_HARDWARE_FILE",
        "OCR_VLLM_PORT",
        "VLLM_USE_V2_MODEL_RUNNER",
    }
    assert consumed - public - internal == set()
    compose = (root / "compose.yml").read_text()
    assert all(key in compose for key in internal)


def test_all_api_settings_are_declared_in_environment_template():
    import re
    from pathlib import Path

    from ocrserver.config import _ENV_KEYS

    template = (Path(__file__).resolve().parents[1] / ".env.example").read_text()
    declared = set(re.findall(r"^\s*#?\s*([A-Z][A-Z0-9_]*)\s*=", template, re.M))
    assert set(_ENV_KEYS.values()) <= declared


def _ocr_api_service() -> str:
    from pathlib import Path

    compose = (Path(__file__).resolve().parents[1] / "compose.yml").read_text()
    start = compose.index("\n  ocr-api:\n")
    end = compose.index("\n  ocr-mcp:\n", start)
    return compose[start:end]


def test_table_reread_default_is_set_in_settings_alone():
    import re
    from pathlib import Path

    from ocrserver.config import Settings

    # Compose and the template pass an empty value, so flipping the default is
    # one line in ocrserver/config.py.
    assert "OCR_TABLE_REREAD: ${OCR_TABLE_REREAD:-}" in _ocr_api_service()
    template = (Path(__file__).resolve().parents[1] / ".env.example").read_text()
    assert re.search(r"^OCR_TABLE_REREAD=$", template, re.M)
    assert Settings().table_reread is True


def test_ocr_api_runs_layout_on_the_gpu_with_a_memory_cap():
    service = _ocr_api_service()
    assert "driver: nvidia" in service and "capabilities: [gpu]" in service
    assert "FLAGS_gpu_memory_limit_mb: ${OCR_LAYOUT_GPU_MEMORY_MB:-3584}" in service


def test_vllm_and_layout_reserve_the_same_selected_gpu():
    from pathlib import Path

    compose = (Path(__file__).resolve().parents[1] / "compose.yml").read_text()
    assert "count: all" not in compose
    assert compose.count('device_ids: ["${OCR_GPU_DEVICE:-0}"]') == 2


def test_api_and_vllm_resolve_the_same_default_revision():
    """An empty OCR_VLLM_MODEL_REVISION must land both services on one snapshot.

    Compose passes the variable through unchanged to ocr-api and to vLLM; each
    service resolves an empty value to DEFAULT_MODEL_REVISION itself. A
    hard-coded Compose default for one service only would let vLLM serve one
    revision while ocr-api looks for the tokenizer of another.
    """
    from pathlib import Path

    from ocrserver.autotune.tiers import (
        DEFAULT_MODEL_REPO,
        DEFAULT_MODEL_REVISION,
        build_vllm_command,
        select_tier,
    )
    from ocrserver.config import load_settings

    compose = (Path(__file__).resolve().parents[1] / "compose.yml").read_text()
    assert compose.count("OCR_VLLM_MODEL_REVISION: ${OCR_VLLM_MODEL_REVISION:-}") == 2
    env = {"OCR_VLLM_MODEL_REVISION": ""}
    assert load_settings(env, None).vllm_model_revision == DEFAULT_MODEL_REVISION
    command = build_vllm_command(select_tier(None, {}), DEFAULT_MODEL_REPO, 8080, env)
    assert command[command.index("--revision") + 1] == DEFAULT_MODEL_REVISION


def test_compose_passes_layout_rectify_to_ocr_api():
    import re
    from pathlib import Path

    # Like OCR_TABLE_REREAD: an empty value, so the default lives in config.py.
    assert "OCR_LAYOUT_RECTIFY: ${OCR_LAYOUT_RECTIFY:-}" in _ocr_api_service()
    template = (Path(__file__).resolve().parents[1] / ".env.example").read_text()
    assert re.search(r"^OCR_LAYOUT_RECTIFY=$", template, re.M)


@pytest.mark.asyncio
async def test_calibration_uses_the_served_policy(monkeypatch):
    """Calibration rasterized PDFs carry their DPI, images none, as /parse does."""
    from types import SimpleNamespace

    import numpy as np

    from ocrserver.pipeline_backend import PipelineBackend
    from test_mcp_tools import PNG

    class Recording:
        def __init__(self):
            self.kwargs = []

        def predict_iter(self, arrays, **kwargs):
            self.kwargs.append(kwargs)
            for _ in arrays:
                yield SimpleNamespace(markdown="expected", json={})

        def predict(self, array, **kwargs):
            self.kwargs.append(kwargs)
            return [SimpleNamespace(markdown="expected", json={})]

    async def fetch(_url):
        return {"kv_cache_pct": 0.1, "preemption_total": 0}

    async def monitor(_url, stop):
        await stop.wait()
        return {"peak_kv_cache_pct": 0.1, "preemption_total": 0, "samples": 1}

    monkeypatch.setattr(
        "ocrserver.pdf_utils.rasterize_pdf_bgr",
        lambda raw, **kwargs: [np.zeros((4, 4, 3), dtype=np.uint8)],
    )
    monkeypatch.setattr(autotune_entrypoint, "_fetch_vllm_metrics", fetch)
    monkeypatch.setattr(autotune_entrypoint, "_monitor_vllm_metrics", monitor)
    import base64

    settings = Settings(layout_rectify="auto")
    paddle = Recording()
    backend = PipelineBackend(settings, "http://unused", _pipeline=paddle)
    await autotune_entrypoint._measure_workload(
        backend,
        {"vl_lanes": 1},
        [
            ("pdf", b"pdf", "expected"),
            ("image", base64.b64decode(PNG), "expected"),
        ],
        settings.vllm_url,
        settings,
    )
    await backend.aclose(1)
    # Warm-up image, then the PDF (rasterized: not rectified), then the image.
    assert [call["use_layout_deform"] for call in paddle.kwargs] == [True, False, True]


def test_fingerprint_reuses_one_rectify_mode_and_invalidates_another(monkeypatch):
    monkeypatch.setattr("ocrserver.autotune.fingerprint._source_digest", lambda: "same")
    off = {"OCR_LAYOUT_RECTIFY": "off"}
    assert build_fingerprint(None, off) == build_fingerprint(None, off)
    assert build_fingerprint(None, off) != build_fingerprint(
        None, {"OCR_LAYOUT_RECTIFY": "on"}
    )


def test_fingerprint_reuses_one_table_reread_setting_and_invalidates_another(
    monkeypatch,
):
    # Calibration reads looping tables again only when OCR_TABLE_REREAD is on,
    # so a profile measured with one setting must not be reused with the other.
    monkeypatch.setattr("ocrserver.autotune.fingerprint._source_digest", lambda: "same")
    on = {"OCR_TABLE_REREAD": "true"}
    assert build_fingerprint(None, on) == build_fingerprint(None, on)
    assert build_fingerprint(None, on) != build_fingerprint(
        None, {"OCR_TABLE_REREAD": "false"}
    )


def test_verified_engine_cap_and_fallback(tmp_path, monkeypatch):
    from ocrserver.config import load_settings
    from ocrserver.autotune.tiers import DEFAULT_MODEL_REPO, DEFAULT_MODEL_REVISION

    path = tmp_path / "runtime.json"
    env = {
        "OCR_VLLM_HARDWARE_FILE": str(path),
        "SDM_RUNTIME_ID": "current",
        "OCR_VLLM_MAX_NUM_SEQS": "",
    }
    state = {
        "schema_version": 2,
        "runtime_id": "current",
        "gpu": {
            "uuid": "GPU-1",
            "name": "card",
            "vram_gb": 8,
            "compute_capability": [8, 0],
        },
        "tier": {"max_num_seqs": 1},
        "vllm_version": "0.33.0",
        "model": DEFAULT_MODEL_REPO,
        "command": [
            "vllm",
            "serve",
            DEFAULT_MODEL_REPO,
            "--revision",
            DEFAULT_MODEL_REVISION,
            "--max-num-seqs",
            "1",
        ],
    }
    path.write_text(json.dumps(state))
    monkeypatch.setattr("subprocess.check_output", lambda *a, **k: "GPU-other")
    with pytest.raises(ValueError, match="UUID"):
        load_settings(dict(env, OCR_AUTOTUNE="off"), None)
    monkeypatch.setattr("subprocess.check_output", lambda *a, **k: "GPU-1")
    for action in ("disabled", "fallback", "reused"):
        settings = load_settings(
            dict(env, OCR_AUTOTUNE_ACTION=action),
            {"decisions": {"vl_lanes": 8, "layout_threads": 4}},
        )
        assert (
            settings.vl_lanes == settings.vl_max_num_seqs == 1
            and settings.layout_threads is None
        )
    for key in ("OCR_VL_LANES", "OCR_VLLM_MAX_NUM_SEQS"):
        with pytest.raises(ValueError):
            load_settings({**env, key: "8"}, None)
    fp = build_fingerprint(None, env)
    result = run(AutotuneConfig(mode="full"), fp, env, measure_fn=None)
    assert result["decisions"]["vl_lanes"] == 1
    for delta in (
        {"runtime_id": "other"},
        {"model": "other"},
        {"command": []},
        {"tier": {"max_num_seqs": 2}},
    ):
        path.write_text(json.dumps({**state, **delta}))
        with pytest.raises(ValueError):
            load_settings(env, None)
    path.unlink()
    with pytest.raises(ValueError):
        load_settings(env, None)
    assert load_settings({}, None).vl_max_num_seqs == 16


def test_live_objective_argument():
    from scripts.verify_autotune_live import parse_args

    base = ["--output", "trial.json", "--mode", "full"]
    assert parse_args(base).objective == "balanced"
    assert parse_args(base + ["--objective", "throughput"]).objective == "throughput"
    with pytest.raises(SystemExit):
        parse_args(base + ["--objective", "wrong"])


def test_one_sequence_failure_is_bounded():
    def failed(candidate, items):
        raise RuntimeError("no measurement")

    result = run(
        AutotuneConfig(mode="full"),
        {"layout_device_type": "gpu", "resolved_seq_limit": 1},
        {"OCR_VLLM_MAX_NUM_SEQS": "1"},
        measure_fn=failed,
    )
    assert result["action"] == "fallback" and result["decisions"]["vl_lanes"] == 1
