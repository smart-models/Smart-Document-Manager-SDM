"""GPU transition tests against a simulated host and Docker project."""

import json

import pytest

from scripts import gpu_launch
from scripts.stack_core import ConfigurationError


@pytest.fixture
def host(tmp_path, monkeypatch):
    rows = []
    events = []
    for service in ("ocr-api", "ocr-worker-g0", "vllm-paddleocr-g0", "unrelated"):
        name = "smart-document-manager" if service == "ocr-api" else service
        rows.append(
            {
                "Name": "/" + name,
                "Id": f"id-{service}",
                "State": {"Running": True},
                "Config": {
                    "Labels": {
                        "com.docker.compose.project": "sdm",
                        "com.docker.compose.service": service,
                    }
                },
            }
        )
    status = ["idle"]

    def command(tool, operation, *args, timeout=30):
        assert timeout > 0
        if tool == "nvidia-smi":
            return "0, GPU-0\n2, GPU-2"
        assert tool == "docker"
        if operation == "info":
            assert args == ("--format", "{{.NCPU}}")
            return "3"
        if operation == "ps":
            assert "label=com.docker.compose.project=sdm" in args
            return "\n".join(row["Id"] for row in rows)
        if operation == "inspect":
            return json.dumps(rows)
        if operation == "exec":
            assert args[0] == "id-ocr-api"
            return status[0]
        events.append((operation, *args))
        return ""

    monkeypatch.setattr(gpu_launch, "command", command)
    monkeypatch.setattr(gpu_launch, "STATE", tmp_path)
    gpu_launch.atomic_write(
        tmp_path / "projects" / "sdm.json",
        json.dumps(
            {
                "version": 1,
                "devices": [0, 2],
                "uuids": ["GPU-0", "GPU-2"],
                "services": [
                    "ocr-api",
                    "ocr-worker-g0",
                    "ocr-worker-g2",
                    "vllm-paddleocr-g0",
                    "vllm-paddleocr-g2",
                ],
            }
        ),
    )
    return rows, events, status


def test_group_to_single_drains_only_current_project_before_recording(host):
    _, events, _ = host
    requested = {
        "version": 1,
        "devices": [2],
        "uuids": ["GPU-2"],
        "services": ["ocr-api", "vllm-paddleocr"],
    }
    gpu_launch.activate("sdm", requested, None, 60)
    assert events == [
        ("stop", "--time", "-1", "id-ocr-api"),
        ("rm", "id-ocr-api"),
        ("stop", "--time", "-1", "id-ocr-worker-g0"),
        ("rm", "id-ocr-worker-g0"),
        ("stop", "--time", "-1", "id-vllm-paddleocr-g0"),
        ("rm", "id-vllm-paddleocr-g0"),
    ]
    assert gpu_launch.read_active("sdm") == {**requested, "version": 2, "mode": "gpu"}
    assert gpu_launch.read_active("other-project") is None


@pytest.mark.parametrize("reason", ["busy", "owner", "device", "name", "service"])
def test_failed_transition_keeps_the_active_group(host, reason):
    rows, events, status = host
    if reason == "busy":
        status[0] = "busy"
    if reason == "owner":
        rows[2]["Config"]["Labels"]["com.docker.compose.project"] = "other"
    if reason == "service":
        rows[2]["Config"]["Labels"]["com.docker.compose.service"] = "other"
    if reason == "name":
        rows[2]["Name"] = "/foreign"
    requested = {
        "version": 1,
        "devices": [2],
        "uuids": ["GPU-1" if reason == "device" else "GPU-2"],
        "services": ["ocr-api", "vllm-paddleocr"],
    }
    with pytest.raises(ConfigurationError):
        gpu_launch.activate("sdm", requested, None, 60)
    assert events == []
    assert gpu_launch.read_active("sdm")["devices"] == [0, 2]


CPU = {
    "version": 2,
    "mode": "cpu",
    "devices": [],
    "uuids": [],
    "services": ["ocr-api", "ocr-cpu-vl"],
}


@pytest.mark.parametrize(
    "change",
    [
        {"mode": "archive_only"},
        {"mode": "unknown"},
        {"mode": "gpu"},
        {"mode": "gpu_group", "devices": [0], "uuids": ["GPU-0"]},
        {"devices": [0], "uuids": ["GPU-0"]},
        {"devices": ""},
        {"uuids": ["GPU-0"]},
        {"services": ["ocr-api", "ocr-cpu-vl", "ocr-api"]},
        {"services": ["ocr-api", "vllm-paddleocr"]},
        {"services": ["ocr-api", "ocr-cpu-vl", "unrelated"]},
        {"version": 1, "services": ["ocr-api"]},
        {"version": 3},
    ],
)
def test_cpu_state_rejects_mismatched_topology(change):
    with pytest.raises(ConfigurationError):
        gpu_launch.check_state({**CPU, **change})


def test_cpu_round_trip_drains_old_inference_only(host):
    rows, events, _ = host
    for model in ("vllm-paddleocr", "ocr-cpu-vl"):
        rows.append(
            {
                "Name": "/" + model,
                "Id": "id-" + model,
                "State": {"Running": True},
                "Config": {
                    "Labels": {
                        "com.docker.compose.project": "sdm",
                        "com.docker.compose.service": model,
                    }
                },
            }
        )
    gpu = {
        "version": 2,
        "mode": "gpu",
        "devices": [2],
        "uuids": ["GPU-2"],
        "services": ["ocr-api", "vllm-paddleocr"],
    }
    archive = {**CPU, "mode": "archive_only", "services": ["ocr-api"]}
    for new_state, old_models in [
        (CPU, ["ocr-worker-g0", "vllm-paddleocr-g0"]),
        (gpu, ["ocr-cpu-vl"]),
        (CPU, ["vllm-paddleocr"]),
        (archive, ["ocr-cpu-vl"]),
        (CPU, []),
        (gpu, ["ocr-cpu-vl"]),
    ]:
        events.clear()
        gpu_launch.activate("sdm", new_state, None, 60)
        assert events == [
            event
            for service in ["ocr-api", *old_models]
            for event in [
                ("stop", "--time", "-1", "id-" + service),
                ("rm", "id-" + service),
            ]
        ]
        assert gpu_launch.read_active("sdm") == new_state


def test_cpu_drain_timeout_leaves_v1_recoverable(host, monkeypatch):
    state = gpu_launch.STATE / "projects/sdm.json"
    old = state.read_bytes()
    assert gpu_launch.read_active("sdm")["mode"] == "gpu_group"
    assert state.read_bytes() == old
    ticks = iter([1, 62])
    monkeypatch.setattr(gpu_launch.time, "monotonic", lambda: next(ticks))
    with pytest.raises(ConfigurationError, match="deadline"):
        gpu_launch.activate("sdm", CPU, None, 60)
    assert state.read_bytes() == old
    assert not state.with_suffix(".yml").exists()


def test_cpu_uses_process_then_file_without_discovery(host, monkeypatch):
    monkeypatch.delenv("OCR_GPU_DEVICE", raising=False)
    monkeypatch.delenv("OCR_GPU_DEVICES", raising=False)
    monkeypatch.setattr(gpu_launch, "discover", lambda *_: pytest.fail("GPU probe"))
    monkeypatch.setenv("OCR_CPU_ONLY", "true")
    cli = {"command": "up", "project-name": "sdm"}
    plan = gpu_launch.prepare({"OCR_CPU_ONLY": "false"}, cli.copy())
    assert plan.resolved["mode"] == "cpu"
    assert plan.steps[1].argv[3] == "activate"
    state = json.loads(bytes.fromhex(plan.steps[1].argv[5]))
    assert state == {**CPU, "services": [*CPU["services"], "ocr-mcp"]}
    monkeypatch.setenv("OCR_CPU_ONLY", "false")
    plan = gpu_launch.prepare({"OCR_CPU_ONLY": "true"}, {"command": "config"})
    assert plan.resolved["mode"] == "gpu"
    plan = gpu_launch.prepare({}, {**cli, "flag-cpu-only": "true", "no-build": "true"})
    assert plan.steps[0].argv[3] == "activate"
    gpu_launch.activate("sdm", state, None, 60)
    assert gpu_launch.read_active("sdm") == state


@pytest.mark.parametrize(
    ("cpus", "env", "api", "model"),
    [
        ("1", {}, "1", "1"),
        ("6", {"OCR_API_CPUS": "", "OCR_CPU_VL_CPUS": ""}, "4", "6"),
        ("24", {}, "4", "8"),
        ("12", {"OCR_API_CPUS": "5.5", "OCR_CPU_VL_CPUS": "10"}, "5.5", "10"),
        ("2", {"OCR_CPU_VL_CPUS": "1.25"}, "2", "1.25"),
    ],
)
def test_cpu_up_limits_blank_quotas_to_docker(monkeypatch, cpus, env, api, model):
    monkeypatch.setattr(gpu_launch, "command", lambda *args: cpus)
    plan = gpu_launch.prepare(env.copy(), {"command": "up", "flag-cpu-only": "true"})
    resolved = {**env, **plan.environment}
    assert resolved.get("OCR_API_CPUS") == api
    assert resolved.get("OCR_CPU_VL_CPUS") == model


@pytest.mark.parametrize(
    ("cpus", "env"),
    [
        ("0", {}),
        ("bad", {}),
        ("4", {"OCR_CPU_VL_CPUS": "8"}),
        ("4", {"OCR_API_CPUS": "8"}),
        ("1", {"COMPOSE_PROFILES": "storage"}),
    ],
)
def test_cpu_up_rejects_impossible_limits_before_build(monkeypatch, cpus, env):
    monkeypatch.setattr(gpu_launch, "command", lambda *args: cpus)
    with pytest.raises(ConfigurationError):
        gpu_launch.prepare(env, {"command": "up", "flag-cpu-only": "true"})


def test_saved_gpu_state_rejects_empty_uuid_components():
    with pytest.raises(ConfigurationError):
        gpu_launch.check_state(
            {
                "version": 2,
                "mode": "gpu",
                "devices": [0],
                "uuids": ["GPU---"],
                "services": ["ocr-api", "vllm-paddleocr"],
            }
        )
