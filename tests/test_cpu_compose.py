"""Resolved CPU Compose boundaries, without starting a daemon or loading models."""

from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest

from cpu.assets import assets
from scripts import gpu_launch
from scripts.stack_core import parse_input
from scripts.verify_compose_security import validate_config


@pytest.fixture(scope="module", params=[False, True], ids=["base", "storage"])
def cpu_config(request):
    return render_config(storage=request.param)


def render_config(*, overlay="compose.cpu.yml", storage=False, **overrides):
    if (
        not shutil.which("docker")
        or subprocess.run(
            ["docker", "compose", "version"], capture_output=True
        ).returncode
    ):
        pytest.skip("Requires Docker Compose for offline configuration rendering")
    args = [
        "docker",
        "compose",
        "--env-file",
        ".env.example",
        "-f",
        "compose.yml",
    ]
    if overlay:
        args += ["-f", overlay]
    if storage:
        args += ["--profile", "storage"]
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("OCR_", "MCP_", "COMPOSE_", "SDM_", "UPSTREAM_"))
    }
    env.update(overrides)
    return json.loads(
        subprocess.check_output(
            [*args, "config", "--format", "json"], env=env, timeout=30
        )
    )


def test_cpu_compose_has_no_gpu(cpu_config):
    assert not validate_config(cpu_config, cpu_only=True)
    services = cpu_config["services"]
    assert "vllm-paddleocr" not in services
    for service in services.values():
        resources = service.get("deploy", {}).get("resources", {})
        assert not resources.get("reservations", {}).get("devices")
        assert not service.get("gpus")
    model = services["ocr-cpu-vl"]
    assert model["image"] == "ocr-cpu-vl:latest"
    assert not model.get("ports")
    assert model["environment"] == {"OCR_CPU_VL_THREADS": ""}
    assert float(model["cpus"]) == 8
    assert int(model["mem_limit"]) == 8 * 1024**3
    assert model["healthcheck"]["test"] == [
        "CMD",
        "curl",
        "-fsS",
        "http://127.0.0.1:8080/health",
    ]
    api = services["ocr-api"]
    assert api["environment"]["OCR_LAYOUT_THREADS"] == ""
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        assert key not in api["environment"]
    assert api["environment"]["OCR_VLLM_URL"] == "http://ocr-cpu-vl:8080/v1"
    assert api["environment"]["OCR_HF_CACHE_DIR"] == "/models/hf"
    assert api["environment"]["OCR_AUTOTUNE"] == "off"
    assert api["image"] == "ocr-api:cpu"
    assert not api.get("volumes")
    if "storage-init" in services:
        bootstrap = services["storage-init"]
        assert bootstrap["image"] == api["image"]
        assert bootstrap["build"] == api["build"]
        assert bootstrap["command"] == ["python3", "-m", "storage.bootstrap"]
        assert "OCR_S3_ADMIN_SECRET_KEY" in bootstrap["environment"]


def _deadlines(services):
    api = services["ocr-api"]["environment"]
    mcp = services["ocr-mcp"]["environment"]
    return (
        api["OCR_PAGE_TIMEOUT"],
        api["OCR_REQUEST_TIMEOUT"],
        mcp["MCP_HTTP_TIMEOUT"],
        mcp["MCP_CHUNK_HTTP_TIMEOUT"],
    )


@pytest.mark.parametrize("overlay", [None, "compose.archive-only.yml"])
def test_cpu_deadlines_do_not_change_gpu_or_archive(overlay):
    config = render_config(overlay=overlay, OCR_CPU_REQUEST_TIMEOUT="2000")
    assert _deadlines(config["services"]) == ("120", "600", "660", "780")


def test_cpu_deadline_precedence(cpu_config):
    assert _deadlines(cpu_config["services"]) == ("300", "1800", "1860", "1980")
    config = render_config(
        OCR_PAGE_TIMEOUT="110",
        OCR_CPU_PAGE_TIMEOUT="320",
        OCR_CPU_REQUEST_TIMEOUT="2000",
        MCP_CPU_HTTP_TIMEOUT="2060",
        MCP_CPU_CHUNK_HTTP_TIMEOUT="2180",
    )
    assert _deadlines(config["services"]) == ("320", "2000", "2060", "2180")
    assert not validate_config(config, cpu_only=True)
    config["services"]["ocr-mcp"]["environment"]["MCP_CHUNK_HTTP_TIMEOUT"] = "2149"
    assert validate_config(config, cpu_only=True)


@pytest.mark.parametrize("overlay", [None, "compose.archive-only.yml"])
def test_cpu_defaults_preserve_gpu_and_archive_quotas(overlay):
    services = render_config(overlay=overlay)["services"]
    assert float(services["ocr-api"]["cpus"]) == 4
    if not overlay:
        assert float(services["vllm-paddleocr"]["cpus"]) == 8


def test_gpu_thread_limits_ignore_host_environment():
    config = render_config(
        overlay=None, OPENBLAS_NUM_THREADS="64", OMP_NUM_THREADS="64"
    )
    for name, threads in (("vllm-paddleocr", "8"), ("ocr-api", "4")):
        service = config["services"][name]
        assert service["environment"]["OPENBLAS_NUM_THREADS"] == threads
        assert service["environment"]["OMP_NUM_THREADS"] == threads
        assert service["pids_limit"] == 200


def test_cpu_launch_caps_reach_both_services_on_a_small_vm(monkeypatch):
    monkeypatch.setattr(gpu_launch, "command", lambda *args: "3")
    env, _ = parse_input(Path(".env.example").read_text(encoding="utf-8"))
    plan = gpu_launch.prepare(env, {"command": "up", "flag-cpu-only": "true"})
    config = render_config(**plan.environment)
    assert not validate_config(config, cpu_only=True)
    for service in ("ocr-api", "ocr-cpu-vl"):
        assert float(config["services"][service]["cpus"]) == 3


def test_cpu_compose_preserves_explicit_reference():
    config = render_config(OCR_CPU_VL_THREADS="8", OCR_LAYOUT_THREADS="2")
    assert not validate_config(config, cpu_only=True)
    services = config["services"]
    assert services["ocr-cpu-vl"]["environment"] == {"OCR_CPU_VL_THREADS": "8"}
    assert services["ocr-api"]["environment"]["OCR_LAYOUT_THREADS"] == "2"


@pytest.mark.parametrize(
    ("name", "change"),
    [
        ("ocr-cpu-vl", dict(environment={"OCR_CPU_VL_THREADS": None})),
        ("ocr-cpu-vl", dict(environment={"OCR_CPU_VL_THREADS": "-1"})),
        (
            "ocr-cpu-vl",
            dict(ports=[dict(host_ip="127.0.0.1", target=8080, published="8080")]),
        ),
        ("ocr-cpu-vl", dict(networks={"ocr-storage-internal": {}})),
        (
            "ocr-cpu-vl",
            dict(
                environment={"OCR_CPU_VL_THREADS": "8", "OCR_S3_SECRET_KEY": "hidden"}
            ),
        ),
        ("ocr-cpu-vl", dict(secrets=[{"source": "private"}])),
        ("ocr-cpu-vl", dict(volumes=[{"target": "/models"}])),
        ("ocr-cpu-vl", dict(command=["another-server"])),
        (
            "ocr-api",
            dict(
                deploy={
                    "resources": {"reservations": {"devices": [{"driver": "nvidia"}]}}
                }
            ),
        ),
        ("ocr-api", dict(gpus=[{"count": "all"}])),
        ("ocr-api", dict(depends_on={"vllm-paddleocr": {}})),
        ("ocr-api", dict(tmpfs=["/models/hf"])),
        ("ocr-api", dict(image="ocr-api:latest")),
        ("ocr-api", dict(volumes=[{"target": "/models/layout"}])),
        ("ocr-mcp", dict(runtime="nvidia")),
    ],
)
def test_cpu_mutations_rejected(cpu_config, name, change):
    config = deepcopy(cpu_config)
    config["services"][name].update(change)
    errors = validate_config(config, cpu_only=True)
    assert errors and "hidden" not in str(errors)


def test_cpu_target_asset_contract():
    from cpu_server import command, server_assets

    inventory = server_assets()
    assert {p.parts[0] for p in assets("api")} == {"layout", "hf"}
    assert len(assets("api")) == 4
    assert len(inventory) == 2
    assert {item["sha256"] for item in inventory.values()} == {
        "3bcc960898a6a978783638682ba2edc26c175c46e8135bdc5d875aa622fac0b0",
        "01583c92c074f87c87b6b79f40097848fdc79c752eb312dd77dfed4af61414ac",
    }
    args = command("8")
    assert args == [
        "llama-server",
        "--host",
        "0.0.0.0",
        "--port",
        "8080",
        "--model",
        "/models/gguf/PaddleOCR-VL-1.8-GGUF.gguf",
        "--mmproj",
        "/models/gguf/SDM-metadata-only-2560-mmproj.gguf",
        "--alias",
        "PaddleOCR-VL-0.9B",
        "--ctx-size",
        "16384",
        "--parallel",
        "1",
        "--n-gpu-layers",
        "0",
        "--no-mmproj-offload",
        "--special",
        "--threads",
        "8",
    ]
    assert {Path(a).relative_to("/models") for a in args if a.endswith(".gguf")} == set(
        inventory
    )
    for value in ("0", "-1", "3.5", " ", "2 --parallel 4", "１", "99999999999"):
        with pytest.raises(ValueError):
            command(value)


def test_cpu_server_cannot_use_diagnostic_build_variant():
    recipe = Path("Dockerfile.cpu").read_text().split("FROM base AS cpu-server\n")[1]
    recipe = recipe.split("FROM assets AS api-assets")[0]
    assert 'test "$CPU_VISION_TRIAL" = fast' in recipe
    assert "LLAMA_ARG_FLASH_ATTN=on" in recipe
    assert "OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=3000" in recipe
    assert "OPENBLAS_THREAD_TIMEOUT=1" in recipe
    assert "OCR_CPU_VL_THREADS=" not in recipe
    assert 'CMD ["python", "cpu_server.py"]' in recipe


@pytest.mark.parametrize(
    "env",
    [
        {"OCR_VLLM_SERVED_MODEL": "other"},
        {"OCR_VLLM_MODEL_REVISION": "latest"},
        {"NVIDIA_VISIBLE_DEVICES": "all"},
        {"OCR_VLLM_HARDWARE_FILE": ""},
        {"OCR_GPU_DEVICES": ""},
    ],
)
def test_cpu_rejects_gpu_environment_and_wrong_model_identity(cpu_config, env):
    config = deepcopy(cpu_config)
    config["services"]["ocr-api"]["environment"].update(env)
    assert validate_config(config, cpu_only=True)


def test_cpu_preserves_storage_network_isolation(cpu_config):
    if "storage-init" in cpu_config["services"]:
        config = deepcopy(cpu_config)
        config["networks"]["ocr-storage-internal"]["name"] = config["networks"][
            "ocr-private"
        ]["name"]
        assert validate_config(config, cpu_only=True)
        for key in ("image", "command", "networks"):
            config = deepcopy(cpu_config)
            config["services"]["storage-init"].pop(key)
            assert validate_config(config, cpu_only=True)


def test_cpu_builds_must_use_the_compose_root(cpu_config, tmp_path):
    for name, service in cpu_config["services"].items():
        config = deepcopy(cpu_config)
        changed = config["services"][name]
        if "build" in service:
            changed["build"]["context"] = "/unrelated"
        else:
            changed["build"] = {"context": str(Path.cwd())}
        assert validate_config(config, cpu_only=True), name

    # A launcher may point at a different checkout.
    relocated = deepcopy(cpu_config)
    for service in relocated["services"].values():
        if "build" in service:
            service["build"]["context"] = str(tmp_path)
    assert not validate_config(relocated, root=tmp_path, cpu_only=True)
    assert validate_config(relocated, cpu_only=True)


def test_cpu_services_cannot_request_docker_api_socket(cpu_config):
    for name in cpu_config["services"]:
        config = deepcopy(cpu_config)
        config["services"][name]["use_api_socket"] = True
        assert validate_config(config, cpu_only=True), name


def test_cpu_service_network_sets_are_exact(cpu_config):
    for name, service in cpu_config["services"].items():
        for network in ("ocr-private", "ocr-storage-internal"):
            config = deepcopy(cpu_config)
            attached = config["services"][name]["networks"]
            if network in service["networks"]:
                del attached[network]
            else:
                attached[network] = {}
            assert validate_config(config, cpu_only=True), (name, network)
        config = deepcopy(cpu_config)
        config["services"][name]["network_mode"] = "none"
        assert validate_config(config, cpu_only=True), name
    if "seaweedfs" in cpu_config["services"]:
        config = deepcopy(cpu_config)
        config["services"]["seaweedfs"]["networks"] = {"ocr-private": {}}
        assert validate_config(config, cpu_only=True)
