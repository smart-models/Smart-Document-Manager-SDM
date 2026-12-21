"""Hardware/software fingerprint for autotune profile invalidation."""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
from collections.abc import Mapping
from pathlib import Path

from ocrserver.autotune.runtime import RuntimeEnvironment, read_runtime_manifest
from ocrserver.autotune.tiers import DEFAULT_MODEL_REPO, DEFAULT_MODEL_REVISION, GpuInfo

# Alias kept for existing importers; the pin lives in ocrserver.autotune.tiers.
MODEL_REPOSITORY = DEFAULT_MODEL_REPO


def _version_str(modname: str) -> str:
    try:
        mod = __import__(modname)
        return getattr(mod, "__version__", "unknown")
    except ImportError:
        return "missing"


def _source_digest(root: Path | None = None) -> str:
    """Hash sorted source identities and every declared calibration asset."""
    from calibration.generate import load_ground_truth

    h = hashlib.sha256()
    root = root or Path(__file__).resolve().parents[2]
    paths = set((root / "ocrserver").rglob("*.py"))
    paths.update(
        root / name
        for name in (
            "ocr_server.py",
            "autotune_entrypoint.py",
            "vllm/stage1_entrypoint.py",
            "calibration/generate.py",
            "calibration/ground_truth.json",
            "calibration/manifest.json",
            "calibration/fonts/DejaVuSans.ttf",
            "calibration/fonts/LICENSE",
        )
    )
    items = load_ground_truth(root / "calibration" / "ground_truth.json")
    paths.update(root / "calibration" / item.path for item in items)
    for path in sorted(paths, key=lambda value: value.relative_to(root).as_posix()):
        name = path.relative_to(root).as_posix()
        h.update(name.encode("utf-8") + b"\0")
        h.update(hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()


def _read_runtime_manifest(env: Mapping[str, str]) -> dict:
    return read_runtime_manifest(env)


def _layout_device_type() -> str:
    try:
        from paddlex.utils.device import get_default_device, parse_device

        device_type, _ = parse_device(get_default_device())
    except (ImportError, RuntimeError, ValueError, OSError):
        return "unknown"
    return device_type


def _effective_cpu_count(logical_count: int) -> int:
    quota = None
    period = None
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()[:2]
    except (OSError, ValueError):
        try:
            quota = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text().strip()
            period = Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text().strip()
        except OSError:
            return logical_count

    try:
        if quota not in (None, "max", "-1") and period is not None:
            available = math.ceil(int(quota) / int(period))
            return max(1, min(logical_count, available))
    except (ValueError, ZeroDivisionError):
        return logical_count
    return logical_count


def _memory_limit_gb(host_memory_gb: int) -> int:
    try:
        raw = Path("/sys/fs/cgroup/memory.max").read_text().strip()
    except OSError:
        try:
            raw = (
                Path("/sys/fs/cgroup/memory/memory.limit_in_bytes").read_text().strip()
            )
        except OSError:
            return host_memory_gb

    try:
        if raw != "max":
            limit_bytes = int(raw)
            # cgroup v1 uses a huge page-aligned signed-long value for unlimited.
            if limit_bytes >= (1 << 60) or limit_bytes <= 0:
                return host_memory_gb
            limit = max(1, math.ceil(limit_bytes / (1024**3)))
            return min(host_memory_gb, limit) if host_memory_gb else limit
    except ValueError:
        return host_memory_gb
    return host_memory_gb


def build_fingerprint(gpu: GpuInfo | None, env: Mapping[str, str]) -> dict:
    """Describe hardware, runtime, source and measurement settings for cache reuse.

    Resolve settings without a saved profile. Use Stage-1 runtime GPU metadata
    when local GPU detection is unavailable, retaining effective resource limits.
    """
    from ocrserver.config import load_settings

    if not isinstance(env, RuntimeEnvironment):
        env = RuntimeEnvironment(env)
    settings = load_settings(env, None)
    try:
        import psutil

        cpu_count = psutil.cpu_count(logical=True) or 0
        memory_gb = int(psutil.virtual_memory().total // (1024**3))
    except ImportError:
        cpu_count = os.cpu_count() or 0
        memory_gb = 0

    runtime = _read_runtime_manifest(env)
    external_gpu = runtime.get("gpu") or {}
    if gpu and runtime.get("schema_version") == 2 and gpu.uuid != external_gpu["uuid"]:
        raise ValueError("GPU UUID differs from the vLLM runtime")
    gpu_name = gpu.name if gpu else external_gpu.get("name", "none")
    gpu_uuid = gpu.uuid if gpu else external_gpu.get("uuid", "none")
    gpu_vram = gpu.vram_gb if gpu else external_gpu.get("vram_gb", 0)
    gpu_cc = (
        list(gpu.compute_capability)
        if gpu
        else list(external_gpu.get("compute_capability", [0, 0]))
    )
    return {
        "gpu_name": gpu_name,
        "gpu_total_bytes": gpu.total_bytes if gpu else external_gpu.get("total_bytes"),
        "gpu_driver": runtime.get("driver", "unknown"),
        "resolved_seq_limit": settings.vl_max_num_seqs,
        # An explicit baseline value also disables the lane sweep.
        "vl_lanes_override": (
            settings.vl_lanes if env.get("OCR_VL_LANES", "").strip() else None
        ),
        "layout_device_type": _layout_device_type(),
        "paddlex_version": _version_str("paddlex"),
        "layout_memory_mb": env.get("FLAGS_gpu_memory_limit_mb", "").strip(),
        "gpu_uuid": gpu_uuid,
        "gpu_vram_gb": gpu_vram,
        "gpu_compute_capability": gpu_cc,
        "cpu_count": cpu_count,
        "effective_cpu_count": _effective_cpu_count(cpu_count),
        "memory_gb": memory_gb,
        "effective_memory_gb": _memory_limit_gb(memory_gb),
        "model_repository": MODEL_REPOSITORY,
        "model_revision": env.get("OCR_VLLM_MODEL_REVISION", "").strip()
        or DEFAULT_MODEL_REVISION,
        "paddleocr_version": _version_str("paddleocr"),
        "paddlepaddle_version": _version_str("paddle"),
        "python_version": platform.python_version(),
        "vllm_version": runtime.get("vllm_version") or _version_str("vllm"),
        "vllm_tier": runtime.get("tier", {}),
        "vllm_command_sha256": fingerprint_digest(
            {"command": runtime.get("command", [])}
        ),
        "vllm_model_runner_v2": runtime.get("model_runner_v2", "unknown"),
        "measurement_settings": {
            name: getattr(settings, name)
            for name in (
                "parse_dpi",
                "max_pages",
                "pdf_max_page_pixels",
                "page_timeout",
                "request_timeout",
                "vl_lanes",
                "layout_threads",
                "vl_max_inflight",
                "vl_max_num_seqs",
                "vllm_url",
                "vllm_served_model",
                # Rectification changes the crops the recognizer reads.
                "layout_rectify",
                # Calibration reads looping tables again only when it is on.
                "table_reread",
            )
        },
        "source_digest": _source_digest(),
    }


def fingerprint_digest(fp: dict) -> str:
    """Hash sorted finite JSON so fingerprint dictionary insertion order is moot."""
    canonical = json.dumps(fp, sort_keys=True, allow_nan=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


def fingerprints_match(a: dict, b: dict) -> bool:
    """Compare canonical fingerprint digests, rejecting nonfinite JSON values."""
    return fingerprint_digest(a) == fingerprint_digest(b)
