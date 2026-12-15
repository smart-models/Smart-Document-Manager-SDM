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
    assert gpu_launch.read_active("sdm") == requested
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
