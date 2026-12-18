"""One Stage-1 snapshot for capacity resolution and cache validation."""

from __future__ import annotations

import json
import logging
import math
import subprocess
from collections.abc import Mapping
from pathlib import Path
from ocrserver.autotune.tiers import DEFAULT_MODEL_REPO, DEFAULT_MODEL_REVISION
from ocrserver.config import cpu_mode

logger = logging.getLogger(__name__)


def _validate_launch(value, env):
    command = value["command"]
    gpu = value["gpu"]
    tier = value["tier"]
    revision = env.get("OCR_VLLM_MODEL_REVISION", "").strip() or DEFAULT_MODEL_REVISION
    if (
        not isinstance(command, list)
        or not all(isinstance(s, str) for s in command)
        or command[:3] != ["vllm", "serve", DEFAULT_MODEL_REPO]
        or value["model"] != DEFAULT_MODEL_REPO
        or not gpu
        or not gpu["uuid"]
        or gpu["uuid"] == "unknown"
        or tuple(gpu["compute_capability"]) < (7, 5)
        or not isinstance(value.get("runtime_id"), str)
    ):
        raise ValueError("Invalid launch identity")
    for flag, expected in (
        ("--revision", revision),
        ("--max-num-seqs", str(tier["max_num_seqs"])),
    ):
        if command.count(flag) != 1 or command[command.index(flag) + 1] != expected:
            raise ValueError("Command and manifest differ")
    for name in ("total_bytes", "free_bytes"):
        n = gpu.get(name)
        if n is not None and (type(n) is not int or n < 0):
            raise ValueError("Invalid GPU byte count")


def _read_file(env: Mapping[str, str]) -> dict:
    """Read validated public Stage-1 metadata, treating absent data as unknown.

    Reject malformed GPU identity, nonfinite memory and invalid launch limits.
    Return an empty mapping for missing/unreadable manifests; warn without
    echoing file contents when an existing manifest cannot be trusted.
    """
    path = Path(env.get("OCR_VLLM_HARDWARE_FILE", "/app/runtime/vllm-hardware.json"))
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict) or value.get("schema_version") not in (1, 2):
            raise ValueError("invalid runtime manifest schema")
        gpu = value.get("gpu")
        if gpu is not None:
            if not isinstance(gpu, dict):
                raise ValueError("invalid GPU object")
            if any(not isinstance(gpu.get(key), str) for key in ("name", "uuid")):
                raise ValueError("invalid GPU identity")
            cc = gpu.get("compute_capability")
            if (
                not isinstance(cc, list)
                or len(cc) != 2
                or any(type(part) is not int or part < 0 for part in cc)
            ):
                raise ValueError("invalid GPU compute capability")
            for key in ("vram_gb", "vram_free_gb", "vram_total_gb"):
                number = gpu.get(key)
                if number is None and key != "vram_gb":
                    continue
                if (
                    isinstance(number, bool)
                    or not isinstance(number, (int, float))
                    or not math.isfinite(number)
                    or number < 0
                ):
                    raise ValueError("invalid GPU memory")
        tier = value.get("tier")
        if not isinstance(tier, dict) or not isinstance(value.get("vllm_version"), str):
            raise ValueError("invalid runtime tier/version")  # noqa: TRY004 - invalid manifest
        for key in ("max_num_seqs", "max_model_len"):
            if key in tier and (type(tier[key]) is not int or tier[key] <= 0):
                raise ValueError("invalid runtime tier limit")
        if "gpu_memory_utilization" in tier:
            utilization = tier["gpu_memory_utilization"]
            if (
                isinstance(utilization, bool)
                or not isinstance(utilization, (int, float))
                or not 0 < utilization <= 1
            ):
                raise ValueError("invalid runtime GPU utilization")
        if "enforce_eager" in tier and type(tier["enforce_eager"]) is not bool:
            raise ValueError("invalid runtime eager flag")
        if value["schema_version"] == 2:
            _validate_launch(value, env)
        json.dumps(value, allow_nan=False)
        return value
    except FileNotFoundError:
        return {}
    except (OSError, ValueError, TypeError, IndexError, KeyError, OverflowError):
        logger.warning("Ignoring invalid or unreadable vLLM runtime manifest")
        return {}


def _read_manifest(env):
    if cpu_mode(env):
        return {}
    if env.get("OCR_GPU_DEVICES") or env.get(
        "OCR_ARCHIVE_ONLY", ""
    ).strip().lower() in {"1", "true", "yes", "on"}:
        return {}
    value = _read_file(env)
    managed = env.get("SDM_RUNTIME_ID", "").strip()
    if managed and (
        value.get("schema_version") != 2 or managed != value.get("runtime_id")
    ):
        raise ValueError("Missing or stale managed vLLM runtime manifest")
    if managed:
        try:
            visible = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=5,
            ).strip()
        except (OSError, subprocess.SubprocessError) as exc:
            raise ValueError("Cannot verify managed GPU UUID") from exc
        if not visible or visible.removeprefix("GPU-") != value["gpu"][
            "uuid"
        ].removeprefix("GPU-"):
            raise ValueError("Managed GPU UUID mismatch")
    elif value.get("runtime_id"):
        return {}
    return value


class RuntimeEnvironment(dict):
    """Keep the same manifest for all readers within one startup phase."""

    def __init__(self, env):
        """Snapshot settings before admission, calibration or Uvicorn startup."""
        super().__init__(env)
        self.manifest = _read_manifest(self)


def read_runtime_manifest(env):
    """Reuse the startup snapshot when present."""
    return env.manifest if isinstance(env, RuntimeEnvironment) else _read_manifest(env)


def resolve_seq_limit(env, runtime):
    """Reject explicit conflicts and use legacy metadata only to reduce capacity."""
    raw = env.get("OCR_VLLM_MAX_NUM_SEQS", "").strip()
    explicit = int(raw) if raw else None
    if explicit is not None and explicit < 1:
        raise ValueError("Invalid OCR_VLLM_MAX_NUM_SEQS")
    actual = runtime.get("tier", {}).get("max_num_seqs")
    if runtime.get("schema_version") == 2:
        if explicit and explicit != actual:
            raise ValueError("OCR_VLLM_MAX_NUM_SEQS differs from the engine")
        return actual
    return explicit or min(16, actual or 16)
