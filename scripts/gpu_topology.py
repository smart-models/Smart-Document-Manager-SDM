"""Generate the private Compose overlay without resolving operator credentials."""

from __future__ import annotations

import json
from pathlib import Path
import re

if __package__:
    from .stack_core import ConfigurationError, parse_gpu_devices
else:
    from stack_core import ConfigurationError, parse_gpu_devices


SECRET = "ocr_gpu_internal"
GPU_UUID = re.compile(r"GPU-[a-fA-F0-9-]+")
OVERRIDES = Path(__file__).resolve().parents[1] / ".sdm-gpu" / "overrides.json"
LIMIT_KEYS = {
    "OCR_VLLM_MAX_NUM_SEQS",
    "OCR_VL_LANES",
    "OCR_VL_MAX_INFLIGHT",
    "OCR_ELEMENT_MAX_SLOTS",
    "OCR_VLLM_GPU_MEM_UTIL",
    "OCR_LAYOUT_GPU_MEMORY_MB",
}
COORDINATOR = [
    "python",
    "-m",
    "uvicorn",
    "ocr_server:app",
    "--host",
    "0.0.0.0",
    "--port",
    "8020",
]
PROBE = (
    "import urllib.request as u; "
    "token=open('/run/secrets/ocr_gpu_internal',encoding='ascii').read().strip(); "
    "u.urlopen(u.Request('http://127.0.0.1:8022/internal/v1/ready',"
    "headers={'Authorization':'Bearer '+token}),timeout=5).close()"
)

# Explicit allowlist. Extending ocr-api must never forward its environment
# (particularly user credentials and object storage access) to a worker.
WORKER_DEFAULTS = {
    "OCR_AUTOTUNE": "quick",
    "OCR_AUTOTUNE_FORCE": "false",
    "OCR_AUTOTUNE_MAX_SECONDS": "",
    "OCR_TUNING_OBJECTIVE": "balanced",
    "OCR_VL_LANES": "",
    "OCR_VL_MAX_INFLIGHT": "16",
    "OCR_VLLM_MAX_NUM_SEQS": "",
    "OCR_LAYOUT_THREADS": "",
    "OCR_PAGE_PARALLELISM": "",
    "OCR_TABLE_REREAD": "",
    "OCR_LAYOUT_RECTIFY": "",
    "OCR_VLLM_MODEL_REVISION": "",
    "OCR_ELEMENT_MAX_SLOTS": "32",
    "OCR_ELEMENT_MEMORY_BYTES": "536870912",
    "OCR_REQUEST_TIMEOUT": "600",
    "OCR_PAGE_TIMEOUT": "120",
    "OCR_PARSE_DPI": "250",
    "OCR_PDF_MAX_PAGE_PIXELS": "25000000",
    "OCR_MAX_PAGES": "50",
    "MAX_FILE_BYTES": "31457280",
    "OCR_MAX_EMBEDDED_IMAGE_BYTES": "20971520",
}


def _read_limits(path: Path) -> dict[str, dict[str, str]]:
    try:
        values = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        raise ConfigurationError("Cannot read GPU overrides.json") from exc
    invalid = "Expected a UUID map of numeric GPU limits in overrides.json"
    if not isinstance(values, dict):
        raise ConfigurationError(invalid)
    for uuid, limits in values.items():
        if (
            not GPU_UUID.fullmatch(uuid)
            or not isinstance(limits, dict)
            or limits.keys() - LIMIT_KEYS
        ):
            raise ConfigurationError(invalid)
        for key, value in limits.items():
            if key == "OCR_VLLM_GPU_MEM_UTIL":
                valid = type(value) in (float, int) and 0 < value <= 1
            else:
                valid = type(value) is int and value > 0
                if key != "OCR_LAYOUT_GPU_MEMORY_MB":
                    valid = valid and value <= 64
            if not valid:
                raise ConfigurationError(invalid)
        if limits.get("OCR_VL_LANES", 1) > limits.get("OCR_VLLM_MAX_NUM_SEQS", 64):
            raise ConfigurationError("GPU override requests more lanes than sequences")
    return {
        uuid: {key: str(value) for key, value in sorted(limits.items())}
        for uuid, limits in values.items()
    }


def _pair(index: int, count: int, uuid: str, limits: dict[str, str]) -> str:
    model = f"vllm-paddleocr-g{index}"
    worker = f"ocr-worker-g{index}"
    runtime = f"${{SDM_RUNTIME_ID:-offline}}-g{index}"
    env = {key: f"${{{key}:-{default}}}" for key, default in WORKER_DEFAULTS.items()}
    env.update(
        SDM_GPU_INDEX=str(index),
        SDM_GPU_UUID=uuid,
        SDM_RUNTIME_ID=runtime,
        OCR_VLLM_URL=f"http://{model}:8080/v1",
        OCR_VLLM_SERVED_MODEL="${OCR_VLLM_SERVED_MODEL_NAME:-PaddleOCR-VL-0.9B}",
        OCR_VLLM_HARDWARE_FILE="/app/runtime/vllm-hardware.json",
        OCR_AUTOTUNE_PROFILE="/app/model_cache/autotune/hardware-profile.json",
        FLAGS_gpu_memory_limit_mb="${OCR_LAYOUT_GPU_MEMORY_MB:-3584}",
    )
    env.update({k: v for k, v in limits.items() if k in WORKER_DEFAULTS})
    model_limits = {
        k: v
        for k, v in limits.items()
        if k.startswith("OCR_VLLM_") or k == "OCR_LAYOUT_GPU_MEMORY_MB"
    }
    if "OCR_LAYOUT_GPU_MEMORY_MB" in limits:
        env["FLAGS_gpu_memory_limit_mb"] = limits["OCR_LAYOUT_GPU_MEMORY_MB"]
    model_limits.update(
        SDM_RUNTIME_ID=runtime, SDM_GPU_UUID=uuid, SDM_GPU_INDEX=str(index)
    )
    worker_cpus, model_cpus = 4 / count, 8 / count
    for service_env, cpus in ((env, worker_cpus), (model_limits, model_cpus)):
        threads = str(max(1, int(cpus)))
        service_env.update(OPENBLAS_NUM_THREADS=threads, OMP_NUM_THREADS=threads)
    device = {"driver": "nvidia", "device_ids": [str(index)], "capabilities": ["gpu"]}
    deploy = json.dumps({"resources": {"reservations": {"devices": [device]}}})
    # Share the previous CPU ceilings between replicas. Keep an independent
    # memory/PID bound per process. Only the model bridge needs outbound access
    # for cold weight and Paddle downloads. It has no host port or other peers.
    return f"""
  {model}:
    extends: {{file: compose.yml, service: vllm-paddleocr}}
    container_name: {model}
    ports: !override []
    networks: !override [inference-g{index}]
    deploy: !override {deploy}
    labels:
      sdm.runtime-id: "{runtime}"
    environment: {json.dumps(model_limits)}
    volumes: !override
      - model-g{index}:/root/.cache/huggingface
      - runtime-g{index}:/app/runtime
      - ./vllm:/app/launcher:ro
      - ./ocrserver:/app/ocrserver:ro
    mem_limit: 16g
    cpus: {model_cpus:.3f}
  {worker}:
    extends: {{file: compose.yml, service: ocr-api}}
    container_name: {worker}
    entrypoint: [python, -m, ocrserver.gpu_worker]
    ports: !override []
    networks: !override [worker-g{index}, inference-g{index}]
    deploy: !override {deploy}
    depends_on: !override
      {model}: {{condition: service_healthy}}
    environment: !override {json.dumps(env)}
    volumes: !override
      - profile-g{index}:/app/model_cache/autotune
      - paddle-g{index}:/home/appuser/.paddlex
      - model-g{index}:/app/model_cache/hf:ro
      - runtime-g{index}:/app/runtime:ro
      - ./calibration:/app/calibration:ro
    secrets: [{SECRET}]
    cpus: {worker_cpus:.3f}
    healthcheck: !override
      test: {json.dumps(["CMD", "python", "-c", PROBE])}
      interval: 15s
      timeout: 10s
      retries: 3
      start_period: ${{OCR_HEALTH_START_PERIOD:-1500s}}
"""


def render_overlay(
    devices: tuple[int, ...],
    uuids: dict[int, str] | None = None,
    *,
    overrides_file: Path = OVERRIDES,
) -> str:
    """Render a deterministic overlay, leaving binding and secrets to Compose."""
    csv = ",".join(map(str, devices))
    parse_gpu_devices(csv)
    if uuids is not None and (
        any(not GPU_UUID.fullmatch(uuids.get(i, "")) for i in devices)
        or len({uuids[i] for i in devices}) != len(devices)
    ):
        raise ConfigurationError("Missing or duplicate GPU UUID")
    depends = {f"ocr-worker-g{i}": {"condition": "service_healthy"} for i in devices}
    networks = {f"worker-g{i}": {"internal": True} for i in devices}
    api_networks = ["ocr-private", *networks]
    networks.update({f"inference-g{i}": {"driver": "bridge"} for i in devices})
    volumes = {
        f"{kind}-g{i}": {"name": f"ocr-{kind}-g{i}"}
        for i in devices
        for kind in ("model", "profile", "runtime", "paddle")
    }
    limits = _read_limits(overrides_file) if uuids else {}
    identities = [uuids[i] if uuids else "" for i in devices]
    pairs = "".join(
        _pair(i, len(devices), uuid, limits.get(uuid, {}))
        for i, uuid in zip(devices, identities, strict=True)
    )
    # One GiB for each active document and half a GiB for element buffers.
    # Keep one quarter for the rest of the API, rounding up to whole GiB.
    api_gib = max(4, (4 * len(devices) + 4) // 3)
    return f"""services:
  vllm-paddleocr:
    profiles: [ocr-inference]
  ocr-api:
    mem_limit: {api_gib}g
    deploy: !reset {{}}
    depends_on: !override {json.dumps(depends)}
    entrypoint: {json.dumps(COORDINATOR)}
    environment:
      OCR_GPU_DEVICES: "{csv}"
      SDM_GPU_UUIDS: "{",".join(identities) if uuids else ""}"
      SDM_RUNTIME_ID: !reset null
      FLAGS_gpu_memory_limit_mb: !reset null
      OCR_VL_LANES: !reset null
      OCR_VLLM_MAX_NUM_SEQS: !reset null
      OCR_AUTOTUNE: "off"
      OCR_AUTOTUNE_PROFILE: !reset null
      OCR_VLLM_HARDWARE_FILE: !reset null
      OCR_VLLM_URL: !reset null
      OCR_HF_CACHE_DIR: /app/model_cache/hf
    networks: !override {json.dumps(api_networks)}
    volumes: !override
      - model-g{devices[0]}:/app/model_cache/hf:ro
      - ./frontend/dist:/app/frontend/dist:ro
    secrets: [{SECRET}]
{pairs}
networks: {json.dumps(networks)}
volumes: {json.dumps(volumes)}
secrets:
  {SECRET}:
    file: "${{OCR_GPU_INTERNAL_SECRET_FILE:-.gpu-secret-unconfigured}}"
"""
