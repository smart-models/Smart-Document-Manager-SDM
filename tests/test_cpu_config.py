"""CPU startup must never interpret GPU state as local capacity."""

import os
from pathlib import Path
import runpy
import sys

import pytest

import autotune_entrypoint
import cpu.assets
import ocr_server
from ocrserver.autotune import runtime
from ocrserver.config import Settings, load_settings


@pytest.fixture
def cpu_limits(monkeypatch):
    files = {"/sys/fs/cgroup/cpu.max": "400000 100000"}
    read_text = Path.read_text

    def read(path, *args, **kwargs):
        if path.as_posix().startswith("/sys/"):
            if path.as_posix() not in files:
                raise FileNotFoundError
            return files[path.as_posix()]
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read)
    monkeypatch.setattr(
        os, "sched_getaffinity", lambda pid: set(range(16)), raising=False
    )
    monkeypatch.setattr(os, "cpu_count", lambda: 16)
    return files


def test_cpu_ignores_saved_gpu_capacity(cpu_limits):
    profile = {"decisions": {"vl_lanes": 8, "layout_threads": 9}}
    settings = load_settings({"OCR_CPU_ONLY": "true"}, profile)
    assert settings == Settings(cpu_only=True)
    assert (
        settings.vl_lanes == settings.vl_max_num_seqs == settings.vl_max_inflight == 1
    )
    assert settings.layout_threads == 2
    assert settings.vllm_url == "http://ocr-cpu-vl:8080/v1"
    assert load_settings({"OCR_CPU_ONLY": "false"}, None) == Settings()


@pytest.mark.parametrize(
    ("quota", "override", "expected"),
    [
        ("600000 100000", "", "3"),
        ("75000 100000", "", "1"),
        ("75000 100000", "2", "2"),
    ],
)
def test_cpu_api_exports_layout_before_uvicorn(
    monkeypatch, cpu_limits, quota, override, expected
):
    cpu_limits["/sys/fs/cgroup/cpu.max"] = quota
    env = {"OCR_CPU_ONLY": "true", "OCR_LAYOUT_THREADS": override}
    monkeypatch.setattr(os, "environ", env)
    assert load_settings(env, None).layout_threads == int(expected)
    calls = []
    monkeypatch.setattr(os, "execvp", lambda exe, args: calls.append(args))
    autotune_entrypoint.main()
    assert calls[0][:2] == ["uvicorn", "ocr_server:app"]
    for key in (
        "OCR_LAYOUT_THREADS",
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
    ):
        assert env[key] == expected


@pytest.mark.parametrize(
    ("limit", "affinity", "override", "expected"),
    [
        ("800000 100000", set(range(16)), "", "8"),
        ("350000 100000", set(range(16)), "", "3"),
        ("50000 100000", set(range(16)), "", "1"),
        ("max 100000", {1, 2, 9, 10}, "", "2"),
        ("bad", {1, 2, 3}, "", "3"),
        (None, set(range(16)), "", "5"),
        (None, {1, 2, 3}, "8", "8"),
    ],
)
def test_cpu_server_uses_available_cores(
    monkeypatch, cpu_limits, limit, affinity, override, expected
):
    if limit is None:
        cpu_limits.clear()
        cpu_limits["/sys/fs/cgroup/cpu/cpu.cfs_quota_us"] = "500000"
        cpu_limits["/sys/fs/cgroup/cpu/cpu.cfs_period_us"] = "100000"
    else:
        cpu_limits["/sys/fs/cgroup/cpu.max"] = limit
    for cpu_id in affinity:
        path = f"/sys/devices/system/cpu/cpu{cpu_id}/topology/thread_siblings_list"
        cpu_limits[path] = f"{cpu_id % 8},{cpu_id % 8 + 8}"
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: affinity)
    env = {"OCR_CPU_VL_THREADS": override}
    monkeypatch.setattr(os, "environ", env)
    monkeypatch.setattr(sys, "argv", ["cpu_server.py"])
    monkeypatch.setattr(cpu.assets, "verify", lambda *args: None)
    calls = []
    monkeypatch.setattr(os, "execvp", lambda exe, args: calls.append(args))
    runpy.run_module("cpu_server", run_name="__main__")
    args = calls[0]
    assert args[args.index("--threads") + 1] == expected
    assert args[args.index("--parallel") + 1] == "1"
    assert env["OPENBLAS_NUM_THREADS"] == expected
    assert env["OMP_NUM_THREADS"] == expected


@pytest.mark.parametrize(
    "key",
    [
        "OCR_GPU_DEVICE",
        "OCR_GPU_DEVICES",
        "SDM_GPU_INDEX",
        "SDM_GPU_UUID",
        "SDM_GPU_UUIDS",
        "SDM_RUNTIME_ID",
        "OCR_ARCHIVE_ONLY",
        "OCR_VL_LANES",
        "OCR_VLLM_MAX_NUM_SEQS",
        "OCR_VL_MAX_INFLIGHT",
    ],
)
def test_conflicting_cpu_modes_are_rejected(key):
    value = {"OCR_ARCHIVE_ONLY": "true", "OCR_VL_MAX_INFLIGHT": "0"}.get(key, "2")
    with pytest.raises(ValueError):
        load_settings({"OCR_CPU_ONLY": "true", key: value}, None)


def test_cpu_explicit_settings():
    env = {
        "OCR_CPU_ONLY": "yes",
        "OCR_LAYOUT_THREADS": "3",
        "OCR_VLLM_URL": "http://test:8080/v1",
        "OCR_VL_MAX_INFLIGHT": "16",
    }
    settings = load_settings(env, None)
    assert settings.layout_threads == 3
    assert settings.vllm_url == env["OCR_VLLM_URL"]
    assert settings.vl_max_inflight == 1


def test_cpu_startup_no_gpu(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("unexpected GPU startup")

    monkeypatch.setattr(runtime, "_read_file", forbidden)
    monkeypatch.setattr(ocr_server, "_load_and_validate_profile", forbidden)
    for name in ("detect_gpu", "build_fingerprint", "run_autotune"):
        monkeypatch.setattr(autotune_entrypoint, name, forbidden)
    monkeypatch.setenv("OCR_CPU_ONLY", "on")
    monkeypatch.setenv("OCR_AUTOTUNE_PROFILE", "old.json")
    monkeypatch.setenv("OCR_AUTOTUNE_ACTION", "stale")
    monkeypatch.setenv("OCR_AUTOTUNE_REASON", "stale")
    assert autotune_entrypoint.prepare()["action"] == "disabled"
    monkeypatch.setattr(ocr_server, "create_app", lambda settings, **kw: settings)
    assert ocr_server._build_app().cpu_only
    for factory in (runtime.RuntimeEnvironment, autotune_entrypoint.prepare):
        with pytest.raises(ValueError, match="OCR_CPU_ONLY"):
            factory({"OCR_CPU_ONLY": "invalid"})
