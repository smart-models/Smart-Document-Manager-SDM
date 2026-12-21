"""Exercise the synthetic reread diagnostic without running Paddle."""

import hashlib
from io import BytesIO
import json
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("args,expected", [([], 2), (["--cpu-threads", "8"], 8)])
def test_layout_thread_count_applies_before_loading_paddle(monkeypatch, args, expected):
    from benchmarks.cpu import reread
    from benchmarks.cpu.trial import THREAD_VARIABLES

    for key in THREAD_VARIABLES:
        monkeypatch.setenv(key, "1")
    monkeypatch.setattr(sys, "argv", ["reread", *args])

    def stop_before_inference(*args):
        import os

        assert all(os.environ[key] == str(expected) for key in THREAD_VARIABLES)
        raise RuntimeError("before inference")

    monkeypatch.setattr(reread.socket, "gethostbyname", stop_before_inference)
    with pytest.raises(RuntimeError, match="before inference"):
        reread.main()


def test_stress_fixture_matches_original_qualification():
    from PIL import Image

    from benchmarks.cpu.reread import enlarge

    data = enlarge(Path("calibration/simple_table.png").read_bytes())
    # The compressed PNG stream differs between Windows and Linux.
    with Image.open(BytesIO(data)) as image:
        assert image.size == (2400, 3000)
        assert hashlib.sha256(image.tobytes()).hexdigest() == (
            "3cbffe7ac78112e3d54608811b51ac606f0ff31f8dd495d5384feb2826a21e2b"
        )


def test_page_timeout_retains_both_registrations_without_ocr(monkeypatch, capsys):
    from benchmarks.cpu import reread

    def blocked(*args, on_group, **kwargs):
        on_group([{"id": "first"}])
        on_group([{"id": "reread"}])
        timer.callback()

    class Timer:
        def __init__(self, budget, callback):
            nonlocal timer
            timer = self
            assert budget == 120
            self.callback = callback

        def start(self):
            pass

        def cancel(self):
            pass

        def join(self):
            pass

    timer = None
    monkeypatch.setattr(reread, "Timer", Timer)
    monkeypatch.setattr(reread, "run_case", blocked)
    monkeypatch.setattr(reread, "resources", lambda path: {})
    monkeypatch.setattr(reread, "_exit", sys.exit)

    with pytest.raises(SystemExit) as exc:
        reread.measure(None, b"secret input", 120, sys.stdout)
    assert exc.value.code == 124
    output = capsys.readouterr().out
    assert "secret" not in output
    row = json.loads(output)
    assert row["event"] == "timeout"
    assert row["registered"] == [{"id": "first"}, {"id": "reread"}]
    assert len(row["dispatch"]) == 2


def test_stress_check_requires_same_crop_and_real_second_pass():
    from benchmarks.cpu.reread import check_reread

    first = dict(
        id="first:0:1:0",
        sha256="input",
        prompt_sha256="prompt",
        requested_pixels=[112896, 1003520],
    )
    second = dict(first, id="reread:0:2:0", requested_pixels=[2007040, 2007040])
    result = dict(
        generation_complete=True,
        table_matches=True,
        rereads=["rejected"],
        crops=[first, second],
        sent_grids=[
            dict(id=first["id"], target=[2016, 364]),
            dict(id=second["id"], target=[3304, 588]),
        ],
    )
    check_reread(result)
    for bad in [
        dict(generation_complete=False),
        dict(table_matches=False),
        dict(rereads=["skipped"]),
        dict(crops=[first]),
        dict(crops=[first, dict(second, sha256="other")]),
        dict(crops=[first, dict(second, prompt_sha256="other")]),
        dict(crops=[first, dict(second, requested_pixels=[112896, 1003520])]),
        dict(sent_grids=result["sent_grids"][:1] * 2),
    ]:
        with pytest.raises(RuntimeError):
            check_reread({**result, **bad})


@pytest.mark.parametrize("duration", [119.99, 120.0])
def test_deadline_is_decided_at_page_completion(duration, monkeypatch, capsys):
    from benchmarks.cpu import reread

    clock = iter([0.0, duration, 121.0])
    monkeypatch.setattr(reread, "perf_counter", lambda: next(clock))
    monkeypatch.setattr(reread, "run_case", lambda *a, **k: {})
    monkeypatch.setattr(reread, "resources", lambda path: {})
    monkeypatch.setattr(reread, "_exit", sys.exit)
    if duration < 120:
        reread.measure(None, b"page", 120, sys.stdout)
    else:
        with pytest.raises(SystemExit) as exc:
            reread.measure(None, b"page", 120, sys.stdout)
        assert exc.value.code == 124
    row = json.loads(capsys.readouterr().out)
    assert row["event"] == ("response" if duration < 120 else "timeout")
    assert row["elapsed"] == duration
