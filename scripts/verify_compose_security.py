"""Check actual OCR Compose publications/hardening without contacting the daemon."""

from __future__ import annotations

import argparse
import ipaddress
from itertools import product
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Mapping

if __package__:
    from .gpu_topology import (
        COORDINATOR,
        GPU_UUID,
        SECRET,
        WORKER_DEFAULTS,
        render_overlay,
    )
    from .stack_core import parse_gpu_devices
    from .verify_token_config import validate_cpu_deadlines, validate_cpu_settings
else:
    from gpu_topology import (
        COORDINATOR,
        GPU_UUID,
        SECRET,
        WORKER_DEFAULTS,
        render_overlay,
    )
    from stack_core import parse_gpu_devices
    from verify_token_config import validate_cpu_deadlines, validate_cpu_settings

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_ONLY_OVERLAY = "compose.archive-only.yml"
CPU_OVERLAY = "compose.cpu.yml"
CPU_SERVICE = "ocr-cpu-vl"
MODEL_SERVICE = "vllm-paddleocr"
BASE_SERVICES = {"ocr-api", "ocr-mcp", MODEL_SERVICE}
STORAGE_SERVICES = {"seaweedfs", "storage-gateway", "storage-init"}
MODEL_ENVIRONMENT = {
    "HF_HOME",
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "PYTHONPATH",
    "OCR_VLLM_PORT",
    "OCR_LAYOUT_GPU_MEMORY_MB",
    "OCR_TUNING_OBJECTIVE",
    "SDM_GPU_INDEX",
    "SDM_GPU_UUID",
    "SDM_RUNTIME_ID",
    "OCR_VLLM_GPU_MEM_UTIL",
    "OCR_VLLM_MAX_NUM_SEQS",
    "OCR_VLLM_ENFORCE_EAGER",
    "OCR_VLLM_MAX_NUM_BATCHED_TOKENS",
    "OCR_VLLM_SERVED_MODEL_NAME",
    "OCR_VLLM_MAX_MODEL_LEN",
    "OCR_VLLM_MM_PROCESSOR_CACHE_GB",
    "OCR_VLLM_MODEL_REVISION",
    "OCR_VLLM_HARDWARE_FILE",
    "VLLM_USE_V2_MODEL_RUNNER",
}


def _device_reservations(service: Mapping[str, Any]) -> list:
    """Return the GPU/device reservations a resolved service declares."""
    deploy = service.get("deploy") or {}
    if not isinstance(deploy, dict):
        return [deploy]
    reservations = (deploy.get("resources") or {}).get("reservations") or {}
    return list(reservations.get("devices") or []) if reservations else []


def _validate_group(config, devices, root):
    """Prove each private hop, reservation and mount against the selected indices."""
    services = config["services"]
    api = services["ocr-api"]
    public = api["environment"]
    uuids = public.get("SDM_GPU_UUIDS", "").split(",")
    if uuids == [""]:
        uuids = [""] * len(devices)  # offline config, before an NVIDIA probe
    elif (
        len(uuids) != len(devices)
        or len(set(uuids)) != len(uuids)
        or not all(GPU_UUID.fullmatch(uuid) for uuid in uuids)
    ):
        return ["Invalid coordinator GPU identities."]
    workers = {f"ocr-worker-g{i}" for i in devices}
    models = {f"vllm-paddleocr-g{i}" for i in devices}
    channels = {f"worker-g{i}" for i in devices}
    networks = config["networks"]
    errors = []
    if (
        public.get("OCR_GPU_DEVICES") != ",".join(map(str, devices))
        or {
            "SDM_RUNTIME_ID",
            "FLAGS_gpu_memory_limit_mb",
            "OCR_VLLM_URL",
            "OCR_VLLM_HARDWARE_FILE",
            "OCR_VL_LANES",
            "OCR_VLLM_MAX_NUM_SEQS",
        }
        & public.keys()
        or api["image"] != "ocr-api:latest"
        or api.get("entrypoint") != COORDINATOR
        or public.get("OCR_AUTOTUNE") != "off"
        or public.get("OCR_VLLM_MODEL_REVISION")
        not in {"", "104b2c073daf3dd0fa96d2f1eca46c5002f0e6f5"}
        or set(api["networks"]) != channels | {"ocr-private"}
        or set(api["depends_on"]) != workers
        or len({n["name"] for n in networks.values()}) != len(networks)
        or not config.get("secrets", {}).get(SECRET, {}).get("file")
    ):
        errors.append("Invalid GPU coordinator, dependencies or secret.")
    for name, service in services.items():
        attached = set(service.get("networks", {}))
        if name != "ocr-api" and name not in workers | models:
            if attached - {"ocr-private", "ocr-storage-internal"}:
                errors.append("Unexpected connection to private GPU networks.")
        if name not in workers | models and _device_reservations(service):
            errors.append("Only the selected GPU pairs may reserve devices.")
        if service.get("gpus") or service.get("devices") or service.get("runtime"):
            errors.append("Unexpected GPU runtime or device passthrough.")
        expected = (
            [{"source": SECRET, "target": f"/run/secrets/{SECRET}"}]
            if name in workers | {"ocr-api"}
            else []
        )
        if (service.get("secrets") or []) != expected:
            errors.append("Invalid GPU service secret mount.")

    def check_mounts(name, volumes, binds):
        mounts = services[name]["volumes"]
        allowed = {
            ("volume", source, target, ro) for target, (source, ro) in volumes.items()
        } | {("bind", str(root / path), target, True) for target, path in binds.items()}
        actual = {
            (m["type"], m["source"], m["target"], m.get("read_only", False))
            for m in mounts
        }
        if actual != allowed or len(mounts) != len(allowed):
            errors.append(f"Unexpected {name} volume source or permissions.")

    check_mounts(
        "ocr-api",
        {"/app/model_cache/hf": (f"model-g{devices[0]}", True)},
        {"/app/frontend/dist": "frontend/dist"},
    )
    for i, uuid in zip(devices, uuids, strict=True):
        worker, model = f"ocr-worker-g{i}", f"vllm-paddleocr-g{i}"
        w, m = services[worker], services[model]
        we, me = w["environment"], m["environment"]
        channel, engine = f"worker-g{i}", f"inference-g{i}"
        if (
            not networks[channel].get("internal")
            or networks[engine].get("driver") != "bridge"
            or networks[channel].get("external")
            or networks[engine].get("external")
            or set(w["networks"]) != {channel, engine}
            or set(m["networks"]) != {engine}
            or set(w["depends_on"]) != {model}
            or api["depends_on"][worker]["condition"] != "service_healthy"
            or w["depends_on"][model]["condition"] != "service_healthy"
            or we.get("OCR_VLLM_URL") != f"http://{model}:8080/v1"
            or w.get("entrypoint") != ["python", "-m", "ocrserver.gpu_worker"]
            or w["image"] != api["image"]
            or m.get("entrypoint") != ["python3", "/app/launcher/stage1_entrypoint.py"]
            or m["image"] != "ocr-vllm:0.33.0-security"
        ):
            errors.append(f"GPU {i} has an unexpected image, network or model route.")
        if (
            we.keys()
            - WORKER_DEFAULTS.keys()
            - {
                "OPENBLAS_NUM_THREADS",
                "OMP_NUM_THREADS",
                "SDM_GPU_INDEX",
                "SDM_GPU_UUID",
                "SDM_RUNTIME_ID",
                "OCR_VLLM_URL",
                "OCR_VLLM_SERVED_MODEL",
                "OCR_VLLM_HARDWARE_FILE",
                "OCR_AUTOTUNE_PROFILE",
                "FLAGS_gpu_memory_limit_mb",
            }
            or me.keys() != MODEL_ENVIRONMENT
            or (me["OCR_VLLM_SERVED_MODEL_NAME"] or "PaddleOCR-VL-0.9B")
            != we["OCR_VLLM_SERVED_MODEL"]
            or we["OCR_AUTOTUNE_PROFILE"]
            != "/app/model_cache/autotune/hardware-profile.json"
            or we["OCR_VLLM_HARDWARE_FILE"] != "/app/runtime/vllm-hardware.json"
            or me["OCR_VLLM_HARDWARE_FILE"] != "/app/runtime/vllm-hardware.json"
            or we["OCR_VLLM_MODEL_REVISION"] != me["OCR_VLLM_MODEL_REVISION"]
            or we["OCR_VLLM_MODEL_REVISION"] != public["OCR_VLLM_MODEL_REVISION"]
            or we["OCR_VLLM_SERVED_MODEL"] != public["OCR_VLLM_SERVED_MODEL"]
            or we["FLAGS_gpu_memory_limit_mb"] != me["OCR_LAYOUT_GPU_MEMORY_MB"]
            or we["OCR_VLLM_MAX_NUM_SEQS"] != me["OCR_VLLM_MAX_NUM_SEQS"]
        ):
            errors.append(f"Unexpected environment for GPU {i}.")
        runtime = m["labels"]["sdm.runtime-id"]
        try:
            lanes = int(we["OCR_VL_LANES"] or "1")
            seqs = int(me["OCR_VLLM_MAX_NUM_SEQS"] or "64")
            if not 1 <= lanes <= seqs <= 64:
                raise ValueError
        except (ValueError, TypeError):
            errors.append(f"GPU {i} has incompatible VL lanes and sequence limits.")
        for service in (w, m):
            env = service["environment"]
            if (
                _device_reservations(service)
                != [
                    {
                        "driver": "nvidia",
                        "device_ids": [str(i)],
                        "capabilities": ["gpu"],
                    }
                ]
                or env.get("SDM_GPU_INDEX") != str(i)
                or env.get("SDM_GPU_UUID") != uuid
                or env.get("SDM_RUNTIME_ID") != runtime
                or not runtime.endswith(f"-g{i}")
            ):
                errors.append(f"GPU {i} reservation or runtime identity mismatch.")
        check_mounts(
            worker,
            {
                "/app/model_cache/hf": (f"model-g{i}", True),
                "/app/runtime": (f"runtime-g{i}", True),
                "/app/model_cache/autotune": (f"profile-g{i}", False),
                "/home/appuser/.paddlex": (f"paddle-g{i}", False),
            },
            {"/app/calibration": "calibration"},
        )
        check_mounts(
            model,
            {
                "/root/.cache/huggingface": (f"model-g{i}", False),
                "/app/runtime": (f"runtime-g{i}", False),
            },
            {"/app/launcher": "vllm", "/app/ocrserver": "ocrserver"},
        )
        for kind in ("runtime", "profile", "model", "paddle"):
            key = f"{kind}-g{i}"
            if config["volumes"][key] != {"name": f"ocr-{key}"}:
                errors.append(f"GPU {i} has an unexpected {kind} volume.")
    return errors


def _validate_cpu(config: Mapping[str, Any], root: Path) -> list[str]:
    """Keep the CPU model private, credential-free and isolated from GPU state."""
    errors = []
    services = config["services"]
    networks = config["networks"]
    private = networks["ocr-private"]
    if private.get("external") or private["driver"] != "bridge":
        errors.append("CPU inference requires a private bridge network.")
    api, model = services["ocr-api"], services[CPU_SERVICE]
    expected_networks = {
        "ocr-api": {"ocr-private"},
        "ocr-mcp": {"ocr-private"},
        CPU_SERVICE: {"ocr-private"},
        "storage-init": {"ocr-storage-internal"},
        "seaweedfs": {"ocr-storage-internal"},
        "storage-gateway": {"ocr-private", "ocr-storage-internal"},
    }
    for name, service in services.items():
        if service.get("use_api_socket"):
            errors.append(f"CPU service {name} must not request the Docker API socket.")
        if (
            service.get("network_mode")
            or set(service["networks"]) != expected_networks[name]
        ):
            errors.append(f"CPU service {name} has unexpected network attachments.")
        if name in {"seaweedfs", "storage-gateway"}:
            if "build" in service:
                errors.append(f"CPU service {name} must use its prebuilt image.")
        elif Path(service["build"]["context"]) != root:
            errors.append(f"CPU service {name} must build from the Compose root.")
        if (
            _device_reservations(service)
            or any(
                service.get(key)
                for key in ("gpus", "devices", "runtime", "device_cgroup_rules")
            )
            or any(
                key.startswith(("NVIDIA_", "CUDA_"))
                for key in service.get("environment", {})
            )
        ):
            errors.append(f"CPU service {name} has a device or runtime override.")
    allowed_tmpfs = {
        "ocr-api": {"/tmp", "/home/appuser/.cache"},
        "storage-init": {"/tmp"},
        CPU_SERVICE: set(),
    }
    for name, image, target in (
        ("ocr-api", "ocr-api:cpu", "ocr-api-cpu"),
        ("storage-init", "ocr-api:cpu", "ocr-api-cpu"),
        (CPU_SERVICE, "ocr-cpu-vl:latest", "cpu-server"),
    ):
        if name not in services:
            continue
        service = services[name]
        build = service["build"]
        expected_command = (
            ["python3", "-m", "storage.bootstrap"] if name == "storage-init" else None
        )
        if (
            service["image"] != image
            or build["dockerfile"] != "Dockerfile.cpu"
            or build["target"] != target
            or build.get("args")
            or service.get("command") != expected_command
            or service.get("entrypoint") is not None
            or service.get("user") != "1000:1000"
            or any(
                service.get(key)
                for key in (
                    "volumes",
                    "volumes_from",
                    "secrets",
                    "configs",
                )
            )
            or any(
                m.split(":")[0] not in allowed_tmpfs[name]
                for m in service.get("tmpfs", [])
            )
        ):
            errors.append(
                f"CPU service {name} has unexpected image, command or mounts."
            )
    env = api["environment"]
    errors.extend(validate_cpu_settings(env, resolved=True))
    mcp = services["ocr-mcp"]["environment"]
    errors.extend(
        validate_cpu_deadlines(
            {
                **env,
                "MCP_HTTP_TIMEOUT": mcp.get("MCP_HTTP_TIMEOUT"),
                "MCP_CHUNK_HTTP_TIMEOUT": mcp.get("MCP_CHUNK_HTTP_TIMEOUT"),
            },
            resolved=True,
        )
    )
    expected = {
        "OCR_CPU_ONLY": "true",
        "OCR_ARCHIVE_ONLY": "false",
        "OCR_AUTOTUNE": "off",
        "OCR_VLLM_SERVED_MODEL": "PaddleOCR-VL-0.9B",
        "OCR_VLLM_URL": "http://ocr-cpu-vl:8080/v1",
        "OCR_HF_CACHE_DIR": "/models/hf",
        "OCR_VL_LANES": "1",
        "OCR_VL_MAX_INFLIGHT": "1",
        "OCR_VLLM_MAX_NUM_SEQS": "1",
        "OCR_PAGE_PARALLELISM": "1",
        "OCR_TABLE_REREAD": "true",
    }
    if (
        any(env.get(k) != v for k, v in expected.items())
        or set(api["depends_on"]) != {CPU_SERVICE}
        or api["depends_on"][CPU_SERVICE]["condition"] != "service_healthy"
        or not api["depends_on"][CPU_SERVICE].get("required", True)
    ):
        errors.append("Unexpected CPU model route, dependency or API settings.")
    model_env = model["environment"]
    quota = float(model["cpus"])
    if (
        set(model_env) != {"OCR_CPU_VL_THREADS"}
        or not isinstance(model_env["OCR_CPU_VL_THREADS"], str)
        or validate_cpu_settings(model_env)
        or model.get("depends_on")
        or model.get("container_name") != CPU_SERVICE
        or model.get("env_file")
        or model["healthcheck"].get("disable")
        or model["healthcheck"]["test"]
        != ["CMD", "curl", "-fsS", "http://127.0.0.1:8080/health"]
        or not math.isfinite(quota)
        or quota <= 0
        or int(model["mem_limit"]) <= 0
        or int(model["pids_limit"]) <= 0
    ):
        errors.append(
            "CPU model service has unexpected settings, network or environment."
        )
    if "storage-init" in services and (
        services["storage-init"]["build"] != api["build"]
        or not networks["ocr-storage-internal"].get("internal")
        or networks["ocr-storage-internal"].get("external")
        or networks["ocr-storage-internal"]["name"] == private["name"]
    ):
        errors.append("CPU storage bootstrap has unexpected build or network.")
    return errors


def validate_config(
    config: Mapping[str, Any],
    *,
    archive_only: bool = False,
    devices: tuple[int, ...] = (),
    root: Path = ROOT,
    cpu_only: bool = False,
) -> list[str]:
    """Enforce the repository boundary, with one explicit upstream vLLM exception.

    The archive-only shape (compose.yml plus compose.archive-only.yml) must
    hold the same hardening and, on top, prove its zero-VRAM promise: no model
    server in the model, no API dependency on it and no device reservation on
    any service.
    """
    services = config.get("services")
    if cpu_only and (devices or archive_only):
        return ["CPU Compose cannot include GPU pairs or archive-only mode."]
    if devices and archive_only:
        return ["Archive-only Compose cannot contain GPU pairs."]
    models = {f"vllm-paddleocr-g{i}" for i in devices}
    workers = {f"ocr-worker-g{i}" for i in devices}
    required = (
        BASE_SERVICES - {MODEL_SERVICE} if archive_only or devices else BASE_SERVICES
    )
    required = required | models | workers
    if cpu_only:
        required = required - {MODEL_SERVICE} | {CPU_SERVICE}
    if not isinstance(services, dict) or not required <= services.keys():
        return [
            "Resolved Compose must contain OCR API and MCP services"
            + (
                " and CPU model."
                if cpu_only
                else " (archive-only)."
                if archive_only
                else " and vLLM."
            )
        ]
    errors = []
    if set(services) - required - STORAGE_SERVICES:
        errors.append(
            "Unexpected Compose services; update the security inventory "
            "before deployment."
        )
    if cpu_only:
        try:
            errors.extend(_validate_cpu(config, root))
        except (KeyError, AttributeError, ValueError, TypeError, OverflowError):
            errors.append("Malformed or incomplete CPU topology.")
    if devices:
        try:
            parse_gpu_devices(",".join(map(str, devices)))
            errors.extend(_validate_group(config, devices, root))
        except (KeyError, AttributeError, ValueError, TypeError):
            errors.append("Malformed or incomplete GPU topology.")
    if archive_only:
        if MODEL_SERVICE in services:
            errors.append("Archive-only Compose must not define vllm-paddleocr.")
        depends = services["ocr-api"].get("depends_on") or {}
        if MODEL_SERVICE in depends:
            errors.append("Archive-only ocr-api must not depend on vllm-paddleocr.")
        for name, service in services.items():
            if isinstance(service, dict) and _device_reservations(service):
                errors.append(f"Archive-only service {name} must not reserve a GPU.")
    if (
        STORAGE_SERVICES.intersection(services)
        and not STORAGE_SERVICES <= services.keys()
    ):
        errors.append("The storage profile must include all three storage services.")
    try:
        mcp_port = int(
            services["ocr-mcp"].get("environment", {}).get("MCP_PORT", "8021")
        )
    except (ValueError, TypeError):
        return ["MCP_PORT must be a valid port."]
    expected = {
        "ocr-api": [8020],
        "ocr-mcp": [mcp_port],
        "vllm-paddleocr": [8080],
        "storage-gateway": [8333, 23646],
    }
    for name, service in services.items():
        if not isinstance(service, dict):
            errors.append(f"Service {name} must be an object.")
            continue
        if service.get("network_mode") == "host" or service.get("privileged"):
            errors.append(
                f"Service {name} must not use host networking or privileged mode."
            )
        if service.get("cap_add") or set(service.get("cap_drop") or []) != {"ALL"}:
            errors.append(f"Service {name} must drop ALL capabilities and add none.")
        security = {
            value.replace("=", ":") for value in service.get("security_opt", [])
        }
        if "no-new-privileges:true" not in security:
            errors.append(f"Service {name} must set no-new-privileges:true.")
        # Upstream vLLM currently writes under /root and reports hardware into a
        # shared volume. Non-root/read-only operation needs separate GPU testing.
        if name != "vllm-paddleocr" and name not in models:
            user = str(service.get("user", "")).split(":")[0]
            if user in {"", "0", "root"} or service.get("read_only") is not True:
                errors.append(
                    f"Service {name} must use an explicit non-root user and "
                    "read-only root filesystem."
                )
        targets = []
        for port in service.get("ports", []):
            if not isinstance(port, dict):
                errors.append(f"Service {name} has an unresolved port publication.")
                continue
            try:
                if not ipaddress.ip_address(port.get("host_ip", "")).is_loopback:
                    raise ValueError
            except ValueError:
                errors.append(f"Service {name} must publish only on host loopback.")
            try:
                target, published = int(port["target"]), int(port["published"])
                if not (1 <= target <= 65535 and 1 <= published <= 65535):
                    raise ValueError
                targets.append(target)
            except (KeyError, ValueError, TypeError):
                errors.append(f"Service {name} has an invalid published port.")
        if sorted(targets) != sorted(expected.get(name, [])):
            errors.append(
                f"Service {name} has missing, duplicate or unexpected published ports."
            )
    return errors


def main() -> int:
    """Resolve both Compose profile states and validate security invariants."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path, required=True)
    parser.add_argument("--compose-file", type=Path, default=ROOT / "compose.yml")
    parser.add_argument("--overlay", type=Path)
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--project-name")
    args = parser.parse_args()
    selection = os.environ.get("OCR_GPU_DEVICES", "")
    try:
        devices = parse_gpu_devices(selection) if selection or args.overlay else ()
    except ValueError:
        print("[ERROR] Invalid or missing OCR_GPU_DEVICES.", file=sys.stderr)
        return 1
    if args.cpu_only and devices:
        print("[ERROR] CPU mode cannot include GPU pairs.", file=sys.stderr)
        return 1
    errors = []
    # Always check the two standard modes, plus any selected topology.
    modes = ["gpu", "archive_only"]
    if devices:
        modes.append("gpu_group")
    if args.cpu_only:
        modes.append("cpu")
    for mode, storage in product(modes, (False, True)):
        command = ["docker", "compose", "--file", str(args.compose_file)]
        stdin = None
        if mode == "archive_only":
            overlay = args.compose_file.with_name(ARCHIVE_ONLY_OVERLAY)
            command += ["--file", str(overlay)]
        elif mode == "cpu":
            command += ["--file", str(args.compose_file.with_name(CPU_OVERLAY))]
        elif mode == "gpu_group":
            command += ["--file", str(args.overlay or "-")]
            if not args.overlay:
                stdin = render_overlay(devices)
        command += ["--env-file", str(args.env_file)]
        if args.project_name:
            command += ["--project-name", args.project_name]
        if storage:
            command += ["--profile", "storage"]
        command += ["config", "--format", "json"]
        try:
            result = subprocess.run(
                command,
                input=stdin,
                capture_output=True,
                text=True,
                encoding="utf-8",
                env={**os.environ, "COMPOSE_PROFILES": ""},
                timeout=60,
            )
            if result.returncode:
                errors.append(
                    "Cannot resolve Compose security configuration; "
                    "expanded output withheld."
                )
                continue
            config = json.loads(result.stdout)
            errors.extend(
                validate_config(
                    config,
                    archive_only=mode == "archive_only",
                    cpu_only=mode == "cpu",
                    devices=devices if mode == "gpu_group" else (),
                    root=args.compose_file.resolve().parent,
                )
            )
        except (OSError, subprocess.TimeoutExpired, ValueError):
            errors.append(
                "Cannot inspect Compose security configuration; "
                "sensitive output withheld."
            )
    for error in dict.fromkeys(errors):
        print(f"[ERROR] {error}", file=sys.stderr)
    if not errors:
        print(
            "Compose security: OK (base, storage, archive-only and CPU shapes)."
            if args.cpu_only
            else "Compose security: OK (base, storage and archive-only shapes; "
            "named vLLM user/filesystem exception)."
        )
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
