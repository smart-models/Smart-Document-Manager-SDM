"""Resolve the actual GPU overlay offline, without Docker daemon or hardware."""

import json
import os
import shutil
import subprocess
import sys
from copy import deepcopy

import pytest

from scripts.gpu_topology import render_overlay
from scripts.verify_compose_security import validate_config


def resolve(overlay, storage=False, **variables):
    """Keep local settings and credentials out of Compose and test diagnostics."""
    if (
        not shutil.which("docker")
        or subprocess.run(
            ["docker", "compose", "version"], capture_output=True
        ).returncode
    ):
        pytest.skip("Compose CLI is unavailable")
    command = [
        "docker",
        "compose",
        "--env-file",
        ".env.example",
        "-f",
        "compose.yml",
        "-f",
        "-",
    ]
    if storage:
        command += ["--profile", "storage"]
    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("COMPOSE_", "OCR_", "MCP_", "SDM_", "UPSTREAM_"))
    }
    result = subprocess.run(
        [*command, "config", "--format", "json"],
        text=True,
        input=overlay,
        capture_output=True,
        env=dict(environment, **variables),
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def mounts(service):
    return {entry["target"]: entry for entry in service["volumes"]}


@pytest.mark.parametrize("devices", [(0, 2), (0, 2, 4), (1, 3, 5, 7)])
def test_gpu_group_thread_and_memory_limits(devices, monkeypatch):
    from ocrserver.config import Settings
    from ocrserver.gpu_client import document_slots

    config = resolve(render_overlay(devices))
    for name in ("vllm-paddleocr", "ocr-worker"):
        service = config["services"][f"{name}-g{devices[0]}"]
        threads = str(max(1, int(float(service["cpus"]))))
        assert service["environment"]["OPENBLAS_NUM_THREADS"] == threads
        assert service["environment"]["OMP_NUM_THREADS"] == threads
    limit = int(config["services"]["ocr-api"]["mem_limit"])
    monkeypatch.setattr("pathlib.Path.read_text", lambda path: str(limit))
    assert document_slots(Settings(), len(devices)) == len(devices)
    if len(devices) == 2:
        assert limit == 4 << 30


@pytest.mark.parametrize(
    "uuids",
    [
        {0: "GPU-abc"},
        {0: "GPU-abc", 2: "GPU-abc"},
        {0: "GPU-abc", 2: "unknown"},
        {0: "GPU-abc", 2: "${TOKEN}"},
    ],
)
def test_invalid_live_identities_rejected_before_render(uuids):
    with pytest.raises(ValueError):
        render_overlay((0, 2), uuids)


@pytest.mark.parametrize("storage", [False, True])
def test_parallel_compose_isolates_each_worker_and_engine(storage):
    overlay = render_overlay((0, 2))
    assert overlay == render_overlay((0, 2))
    config = resolve(overlay, storage, SDM_RUNTIME_ID="generation")
    services = config["services"]
    assert "vllm-paddleocr" not in services
    assert ("storage-init" in services) == storage
    api = services["ocr-api"]
    assert not api.get("deploy")
    assert api["environment"]["OCR_GPU_DEVICES"] == "0,2"
    assert "FLAGS_gpu_memory_limit_mb" not in api["environment"]
    assert "SDM_RUNTIME_ID" not in api["environment"]
    assert "OCR_VL_LANES" not in api["environment"]
    assert "OCR_VLLM_MAX_NUM_SEQS" not in api["environment"]
    assert mounts(api)["/app/model_cache/hf"]["read_only"]
    assert "ocr_server:app" in api["entrypoint"]
    assert set(api["depends_on"]) == {"ocr-worker-g0", "ocr-worker-g2"}
    writable = set()
    for i in (0, 2):
        worker = services[f"ocr-worker-g{i}"]
        model = services[f"vllm-paddleocr-g{i}"]
        assert worker["entrypoint"] == ["python", "-m", "ocrserver.gpu_worker"]
        assert worker["image"] == api["image"]
        env = worker["environment"]
        assert env["OCR_VLLM_URL"] == f"http://vllm-paddleocr-g{i}:8080/v1"
        assert env["SDM_GPU_INDEX"] == str(i)
        assert "OCR_GPU_DEVICES" not in env
        assert not any(key.startswith("OCR_S3_") or "TOKEN" in key for key in env)
        runtime = mounts(worker)["/app/runtime"]
        assert runtime["read_only"]
        assert runtime["source"] == mounts(model)["/app/runtime"]["source"]
        for service in (worker, model):
            assert not service.get("ports")
            reserved = service["deploy"]["resources"]["reservations"]["devices"]
            assert [item["device_ids"] for item in reserved] == [[str(i)]]
            assert service["environment"]["SDM_RUNTIME_ID"] == f"generation-g{i}"
            for mount in service["volumes"]:
                if not mount.get("read_only"):
                    assert mount["source"] not in writable
                    writable.add(mount["source"])
    assert validate_config(config, devices=(0, 2)) == []


@pytest.fixture(scope="module")
def group():
    return resolve(render_overlay((2, 0), {0: "GPU-abc", 2: "GPU-def"}), storage=True)


def test_group_identity_follows_selection_order(group):
    env = group["services"]["ocr-api"]["environment"]
    assert env["SDM_GPU_UUIDS"] == "GPU-def,GPU-abc"
    assert not validate_config(group, devices=(2, 0))
    assert validate_config(group, devices=(0, 2))
    assert validate_config(group)


@pytest.mark.parametrize(
    "change",
    [
        "swapped URLs",
        "shared profile",
        "volume alias",
        "unknown service",
        "extra GPU",
        "host port",
        "API credentials",
        "storage credentials",
        "shared worker network",
        "model secret",
        "missing secret",
        "model image",
        "reused runtime id",
        "wrong UUID",
        "worker calibration bind",
        "network alias",
        "public model name",
        "worker image",
        "worker secret path",
        "device override",
        "model environment",
        "unpinned revision",
    ],
)
def test_security_verifier_rejects_crossed_or_public_inference(group, change):
    config = deepcopy(group)
    services = config["services"]
    worker = services["ocr-worker-g0"]
    other = services["ocr-worker-g2"]
    model = services["vllm-paddleocr-g0"]
    env = worker["environment"]
    match change:
        case "swapped URLs":
            remote = other["environment"]
            env["OCR_VLLM_URL"], remote["OCR_VLLM_URL"] = (
                remote["OCR_VLLM_URL"],
                env["OCR_VLLM_URL"],
            )
        case "shared profile":
            mounts(worker)["/app/model_cache/autotune"]["source"] = "profile-g2"
        case "volume alias":
            config["volumes"]["profile-g2"]["name"] = "ocr-profile-g0"
        case "unknown service":
            services["vllm-paddleocr-g9"] = model
        case "extra GPU":
            model["deploy"]["resources"]["reservations"]["devices"][0][
                "device_ids"
            ].append("1")
        case "host port":
            worker["ports"] = services["ocr-api"]["ports"]
        case "API credentials":
            env["OCR_SERVER_API_TOKENS"] = "sensitive"
        case "storage credentials":
            env["OCR_S3_BROWSER_SECRET_KEY"] = "sensitive"
        case "shared worker network":
            other["networks"]["worker-g0"] = None
        case "model secret":
            model["secrets"] = worker["secrets"]
        case "missing secret":
            worker.pop("secrets")
        case "model image":
            model["image"] = "example:latest"
        case "reused runtime id":
            env["SDM_RUNTIME_ID"] = other["environment"]["SDM_RUNTIME_ID"]
        case "wrong UUID":
            env["SDM_GPU_UUID"] = other["environment"]["SDM_GPU_UUID"]
        case "worker calibration bind":
            mounts(worker)["/app/calibration"]["source"] = "/outside"
        case "network alias":
            config["networks"]["worker-g2"]["name"] = config["networks"]["worker-g0"][
                "name"
            ]
        case "public model name":
            model["environment"]["OCR_VLLM_SERVED_MODEL_NAME"] = "other"
        case "worker image":
            worker["image"] = services["ocr-api"]["image"] = "example:latest"
        case "worker secret path":
            config["secrets"]["ocr_gpu_internal"]["file"] = "/app/ocrserver/file"
            worker["secrets"][0]["target"] = "/tmp/key"
        case "device override":
            model["environment"]["NVIDIA_VISIBLE_DEVICES"] = "all"
        case "model environment":
            model["environment"]["OCR_SEAWEED_ADMIN_PASSWORD"] = "sensitive"
        case "unpinned revision":
            for service in services.values():
                if "OCR_VLLM_MODEL_REVISION" in service.get("environment", {}):
                    service["environment"]["OCR_VLLM_MODEL_REVISION"] = "main"
    errors = validate_config(config, devices=(2, 0))
    assert errors
    assert "sensitive" not in str(errors)


def test_preflight_validates_the_actual_generated_overlay(tmp_path, group):
    overlay = tmp_path / "overlay.yml"
    text = render_overlay((2, 0))
    command = [
        sys.executable,
        "scripts/verify_compose_security.py",
        "--env-file",
        ".env.example",
        "--overlay",
        str(overlay),
    ]
    env = dict(os.environ, OCR_GPU_DEVICES="2,0")
    overlay.write_text(text)
    assert subprocess.run(command, env=env).returncode == 0
    overlay.write_text(text.replace("http://vllm-paddleocr-g0:", "http://bad:"))
    assert subprocess.run(command, env=env).returncode == 1


def test_fixed_limits_follow_uuid_across_reordered_devices(tmp_path):
    settings = tmp_path / "overrides.json"
    settings.write_text(
        json.dumps(
            {
                "GPU-abc": {
                    "OCR_VLLM_MAX_NUM_SEQS": 8,
                    "OCR_VL_LANES": 4,
                    "OCR_VLLM_GPU_MEM_UTIL": 0.6,
                    "OCR_LAYOUT_GPU_MEMORY_MB": 3072,
                    "OCR_VL_MAX_INFLIGHT": 8,
                    "OCR_ELEMENT_MAX_SLOTS": 3,
                }
            }
        )
    )
    ids = {2: "GPU-abc", 0: "GPU-def", 5: "GPU-fed"}
    overlay = render_overlay((5, 0, 2), ids, overrides_file=settings)
    config = resolve(overlay)
    assert not validate_config(config, devices=(5, 0, 2))
    services = config["services"]
    model = services["vllm-paddleocr-g2"]["environment"]
    worker = services["ocr-worker-g2"]["environment"]
    assert worker["OCR_VLLM_MAX_NUM_SEQS"] == model["OCR_VLLM_MAX_NUM_SEQS"] == "8"
    assert (
        worker["FLAGS_gpu_memory_limit_mb"]
        == model["OCR_LAYOUT_GPU_MEMORY_MB"]
        == "3072"
    )
    assert model["OCR_VLLM_GPU_MEM_UTIL"] == "0.6"
    assert worker["OCR_VL_LANES"] == "4"
    assert worker["OCR_VL_MAX_INFLIGHT"] == "8"
    assert worker["OCR_ELEMENT_MAX_SLOTS"] == "3"
    assert services["ocr-worker-g0"]["environment"]["OCR_VL_LANES"] == ""
    assert services["vllm-paddleocr-g5"]["environment"]["OCR_VLLM_MAX_NUM_SEQS"] == ""
    conflict = resolve(overlay, OCR_VLLM_MAX_NUM_SEQS="2", OCR_VL_LANES="8")
    assert any("GPU 0" in e for e in validate_config(conflict, devices=(5, 0, 2)))


@pytest.mark.parametrize(
    "setting",
    [
        {"OCR_S3_SECRET_KEY": "private"},
        {"OCR_VLLM_MAX_NUM_SEQS": 0},
        {"OCR_VLLM_MAX_NUM_SEQS": 1, "OCR_VL_LANES": 2},
        {"OCR_LAYOUT_GPU_MEMORY_MB": True},
        {"OCR_VLLM_GPU_MEM_UTIL": 1.1},
        {"OCR_VL_LANES": "${UNTRUSTED}"},
        {"OCR_VLLM_MAX_NUM_SEQS": 65},
    ],
)
def test_fixed_limits_allow_only_valid_numeric_capacity_settings(tmp_path, setting):
    settings = tmp_path / "overrides.json"
    settings.write_text(json.dumps({"GPU-abc": setting}))
    with pytest.raises(ValueError) as error:
        render_overlay((2, 0), {2: "GPU-abc", 0: "GPU-def"}, overrides_file=settings)
    assert "private" not in str(error.value)
