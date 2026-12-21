"""Stage-1 vLLM entrypoint: fingerprint GPU, select tier, exec vllm serve."""

from __future__ import annotations

import json
import logging
import os
import sys
import subprocess
import tempfile
from collections.abc import Mapping
from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ocrserver.autotune.tiers import (
    DEFAULT_MODEL_REPO,
    _env_int,
    build_vllm_command,
    detect_gpu,
    select_tier,
)

logger = logging.getLogger(__name__)
# Alias kept for existing importers; the pin lives in ocrserver.autotune.tiers.
MODEL = DEFAULT_MODEL_REPO
DEFAULT_PORT = 8080


def require_supported_device(gpu):
    """Refuse an unknown or unsupported GPU before attempting live inference."""
    if gpu is None:
        raise RuntimeError("GPU detection unavailable")
    if gpu.compute_capability < (7, 5):
        raise RuntimeError("Unsupported GPU compute capability, need 7.5 or later")
    return gpu


def _driver_version():
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
            timeout=5,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def select_and_build(
    env: Mapping[str, str], *, write_manifest: bool = False
) -> list[str]:
    """Select GPU launch settings and optionally persist the runtime manifest."""
    gpu = detect_gpu()
    if write_manifest:
        gpu = require_supported_device(gpu if gpu is not None else detect_gpu())
    tier = select_tier(gpu, env)
    port = _env_int(env, "OCR_VLLM_PORT")
    if port is None:
        port = DEFAULT_PORT
    cmd = build_vllm_command(tier, MODEL, port, dict(env))
    logger.info("Stage-1 tier: %s", tier)
    logger.info("vLLM command: %s", " ".join(cmd))
    if write_manifest:
        _write_runtime_manifest(gpu, tier, cmd, env=env)
    return cmd


def _write_runtime_manifest(gpu, tier: dict, command: list[str], *, env=None) -> None:
    """Atomically publish public GPU and launch metadata for the API container.

    Managed launches require successful publication before the model can serve.
    """
    env = os.environ if env is None else env
    path = Path(env.get("OCR_VLLM_HARDWARE_FILE", "/app/runtime/vllm-hardware.json"))
    try:
        vllm_version = version("vllm")
    except PackageNotFoundError:
        vllm_version = "unknown"
    manifest = {
        "schema_version": 2 if gpu else 1,
        "runtime_id": env.get("SDM_RUNTIME_ID", ""),
        "driver": _driver_version() if gpu else "unknown",
        "gpu": asdict(gpu) if gpu else None,
        "tier": {
            **tier,
            "max_model_len": int(command[command.index("--max-model-len") + 1]),
        }
        if gpu
        else tier,
        "model": MODEL,
        "vllm_version": vllm_version,
        "command": command,
        "model_runner_v2": env.get("VLLM_USE_V2_MODEL_RUNNER", "0"),
    }
    temporary = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if manifest["runtime_id"]:
            _check_restart(path.with_name(path.name + ".previous"), manifest)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(json.dumps(manifest, sort_keys=True, allow_nan=False))
            handle.flush()
            os.fsync(handle.fileno())
        # vLLM writes as root; the API reads these public metadata as UID 1000.
        # NamedTemporaryFile starts at 0600, which os.replace would preserve.
        os.chmod(temporary, 0o644)
        os.replace(temporary, path)
    except OSError as exc:
        if env.get("SDM_RUNTIME_ID"):
            raise
        logger.warning("Could not write vLLM runtime manifest %s: %s", path, exc)
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass


def _check_restart(previous: Path, manifest: dict) -> None:
    """Keep the live peer's engine contract across automatic model restarts."""
    try:
        old = json.loads(previous.read_bytes())
    except FileNotFoundError:
        return
    if old.get("runtime_id") != manifest["runtime_id"]:
        return
    fields = ("command", "model_runner_v2", "vllm_version")
    if old["gpu"]["uuid"] != manifest["gpu"]["uuid"] or any(
        old.get(key) != manifest[key] for key in fields
    ):
        raise RuntimeError(
            "Engine capacity or identity changed within a managed generation. "
            "Drain and restart the pair together with a fresh launcher up."
        )


def main() -> int:
    """Persist Stage-1 runtime metadata and replace this process with vLLM."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
    )
    values = dict(os.environ)
    path = Path(values.get("OCR_VLLM_HARDWARE_FILE", "/app/runtime/vllm-hardware.json"))
    if values.get("SDM_RUNTIME_ID"):
        # Invalidate the public file before detection. Retain the last good
        # contract privately even across repeated failed Docker restarts.
        if path.exists():
            path.replace(path.with_name(path.name + ".previous"))
    else:
        path.unlink(missing_ok=True)
    cmd = select_and_build(values, write_manifest=True)
    os.execvp(cmd[0], cmd)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
