"""Search cost and promotion safety at the real runner boundary."""

from collections import Counter
import json

import pytest

from ocrserver.autotune.gates import table_signature
from ocrserver.autotune.profile import AutotuneConfig, load_profile
from ocrserver.autotune.runner import run


@pytest.mark.parametrize("objective", ["balanced", "throughput", "latency"])
def test_full_search_repeats_only_the_best_contender(tmp_path, objective):
    calls = Counter()

    def measure(candidate, items):
        key = (candidate["vl_lanes"], candidate["layout_threads"])
        calls[key] += 1
        ppm = 13.0 if key == (4, 2) else 10.0
        return {
            "pages_per_min": ppm,
            "cers": [0.0] * len(items),
            "outputs": [item.ground_truth for item in items],
            "durations_seconds": [60 / ppm] * len(items),
            "p95_seconds": 60 / ppm,
            "kv_cache_pct": 0.1,
            "metric_samples": 2,
            "had_preemption": False,
            "warmup_seconds": 1.0,
        }

    path = tmp_path / "profile.json"
    result = run(
        AutotuneConfig(mode="full", objective=objective, profile_path=str(path)),
        {"effective_cpu_count": 4},
        {},
        measure_fn=measure,
    )
    assert result["decisions"] == {
        "vl_lanes": 4,
        "layout_threads": 2,
        "page_parallelism": 1,
    }
    assert sum(calls.values()) == 10
    assert calls[(2, None)] == calls[(4, 2)] == 2
    assert len(calls) == 8  # Includes CPU-only tuning of baseline VL concurrency.
    assert load_profile(path) is not None
    assert all(m["repetitions"] >= 2 for m in result["measurements"] if m["accepted"])
    previous_calls = calls.copy()
    reused = run(
        AutotuneConfig(mode="full", objective=objective, profile_path=str(path)),
        {"effective_cpu_count": 4},
        {},
        measure_fn=measure,
    )
    assert reused["action"] == "reused"
    assert calls == previous_calls


def test_full_search_can_promote_only_a_layout_thread_change():
    calls = Counter()

    def measure(candidate, items):
        key = (candidate["vl_lanes"], candidate["layout_threads"])
        calls[key] += 1
        ppm = 14.0 if key == (2, 2) else 10.0
        return {
            "pages_per_min": ppm,
            "cers": [0.0] * len(items),
            "outputs": ["expected"] * len(items),
            "durations_seconds": [60 / ppm] * len(items),
            "p95_seconds": 60 / ppm,
            "kv_cache_pct": 0.1,
            "metric_samples": 2,
        }

    result = run(
        AutotuneConfig(mode="full"), {"effective_cpu_count": 4}, {}, measure_fn=measure
    )
    assert result["decisions"] == {
        "vl_lanes": 2,
        "page_parallelism": 1,
        "layout_threads": 2,
    }
    assert calls[(2, 2)] == calls[(2, None)] == 2


@pytest.mark.parametrize("failure", ["output", "memory", "unstable", "exception"])
def test_failed_finalist_tries_next_candidate(failure):
    calls = Counter()

    def measure(candidate, items):
        lanes = candidate["vl_lanes"]
        calls[lanes] += 1
        ppm = {2: 10, 4: 16, 8: 14, 16: 9}[lanes]
        result = {
            "pages_per_min": ppm,
            "cers": [0.0] * len(items),
            "outputs": ["expected"] * len(items),
            "durations_seconds": [60 / ppm] * len(items),
            "p95_seconds": 60 / ppm,
            "kv_cache_pct": 0.1,
            "metric_samples": 2,
            "had_preemption": False,
        }
        if lanes == 4 and calls[lanes] == 2:
            if failure == "exception":
                raise RuntimeError("finalist failed")
            if failure == "output":
                result["outputs"] = ["corrupted"] * len(items)
            if failure == "memory":
                result["kv_cache_pct"] = None
            if failure == "unstable":
                result["pages_per_min"] = 1
        return result

    result = run(AutotuneConfig(mode="full"), {}, {}, measure_fn=measure)
    assert result["decisions"]["vl_lanes"] == 8
    assert calls == {2: 2, 4: 2, 8: 2, 16: 1}
    assert not result["measurements"][1]["accepted"]


def test_full_budget_reserves_time_to_confirm(monkeypatch):
    clock = [0.0]
    calls = []
    monkeypatch.setattr("ocrserver.autotune.runner.time.monotonic", lambda: clock[0])

    def measure(candidate, items):
        calls.append(candidate["vl_lanes"])
        clock[0] += 10
        return {
            "pages_per_min": candidate["vl_lanes"] * 10,
            "cers": [0.0] * len(items),
            "outputs": ["expected"] * len(items),
            "durations_seconds": [1.0] * len(items),
            "p95_seconds": 1.0,
            "kv_cache_pct": 0.1,
            "metric_samples": 2,
            "had_preemption": False,
        }

    result = run(
        AutotuneConfig(mode="full", max_seconds=41),
        {},
        {},
        measure_fn=measure,
    )
    assert calls == [2, 2, 4, 4]
    assert result["decisions"]["vl_lanes"] == 4


def test_replica_aggregation_uses_total_time_and_worst_quality():
    from ocrserver.autotune.runner import _measure_candidate

    replicas = iter(
        [
            {
                "pages_per_min": 10,
                "cers": [0.0],
                "outputs": ["same"],
                "durations_seconds": [6.0],
                "p95_seconds": 6.0,
                "kv_cache_pct": 0.1,
                "metric_samples": 2,
            },
            {
                "pages_per_min": 20,
                "cers": [0.1],
                "outputs": ["same"],
                "durations_seconds": [3.0],
                "p95_seconds": 3.0,
                "kv_cache_pct": 0.1,
                "metric_samples": 2,
            },
        ]
    )
    result = _measure_candidate(lambda *_: next(replicas), {}, [object()], 2)
    assert result["pages_per_min"] == pytest.approx(2 * 60 / 9)
    assert result["cers"] == [0.1]
    assert result["p95_seconds"] == 6.0


def test_gpu_layout():
    from ocrserver.autotune.runner import _search_space

    fp = {
        "effective_cpu_count": 4,
        "layout_device_type": "gpu",
        "vllm_tier": {"max_num_seqs": 16},
    }
    assert _search_space(fp, "full", "throughput")["layout_threads"] == [None]
    assert _search_space(fp, "full", "throughput")["vl_lanes"] == [2, 4, 8, 12, 16]
    assert _search_space(fp, "quick", "balanced")["vl_lanes"] == [4, 8]
    for cap in (1, 8, 16, 32, 64):
        fp["vllm_tier"]["max_num_seqs"] = cap
        values = _search_space(fp, "full", "throughput")["vl_lanes"]
        assert values == [x for x in (2, 4, 8, 12, 16, 24, 32, 48, 64) if x <= cap]
    for device in ("cpu", "unknown"):
        fp["layout_device_type"] = device
        assert _search_space(fp, "full", "throughput")["layout_threads"] == [None, 2]


@pytest.mark.parametrize(
    "cap,unique,calls", [(1, 1, 2), (8, 3, 5), (16, 5, 7), (32, 7, 9), (64, 9, 11)]
)
def test_gpu_runner_budget(cap, unique, calls):
    from ocrserver.autotune.runner import run
    from ocrserver.autotune.profile import AutotuneConfig

    seen = []

    def measure(candidate, items):
        n = candidate["vl_lanes"]
        if len(items) > 1:
            seen.append(n)
        ppm = 13.0 if n == 4 else 10.0
        return dict(
            pages_per_min=ppm,
            cers=[0.0] * len(items),
            outputs=[item.ground_truth for item in items],
            durations_seconds=[60 / ppm] * len(items),
            p95_seconds=60 / ppm,
            kv_cache_pct=0.1,
            metric_samples=2,
            had_preemption=False,
            warmup_seconds=1.0,
        )

    fp = {
        "layout_device_type": "gpu",
        "effective_cpu_count": 4,
        "resolved_seq_limit": cap,
        "vllm_tier": {"max_num_seqs": cap},
    }
    result = run(
        AutotuneConfig(mode="full", objective="throughput"),
        fp,
        {"OCR_VLLM_MAX_NUM_SEQS": str(cap)},
        measure_fn=measure,
    )
    assert result["decisions"]["vl_lanes"] == min(4, cap)
    assert len(set(seen)) == unique and len(seen) == calls
    assert max(seen) <= cap


@pytest.mark.parametrize(
    "cap,balanced,throughput",
    [
        (1, 1, 1),
        (2, 2, 2),
        (7, 3, 7),
        (8, 4, 8),
        (16, 8, 16),
        (32, 16, 32),
        (64, 32, 64),
        (128, 64, 64),
    ],
)
@pytest.mark.parametrize("mode", ["quick", "full"])
def test_gpu_objectives_follow_engine_capacity(mode, cap, balanced, throughput):
    fp = {"layout_device_type": "gpu", "resolved_seq_limit": cap}
    for objective, limit in (("balanced", balanced), ("throughput", throughput)):
        report = run(
            AutotuneConfig(mode=mode, objective=objective),
            fp,
            {"OCR_VLLM_MAX_NUM_SEQS": str(cap)},
            dry_run=True,
        )
        lanes = report["search_space"]["vl_lanes"]
        baseline = report["baseline_candidate"]["vl_lanes"]
        assert baseline == min(2, cap)
        assert lanes == sorted(set(lanes))
        assert max([baseline, *lanes]) == limit
        assert report["search_space"]["layout_threads"] == [None]
        if mode == "quick":
            assert len(lanes) <= 3


def _gpu_measure(n, count, text="stable"):
    return {
        "pages_per_min": float(n),
        "durations_seconds": [60 / n] * count,
        "cers": [0.0] * count,
        "outputs": [text] * count,
        "kv_cache_pct": 0.1,
        "metric_samples": 1,
    }


@pytest.mark.parametrize("mode", ["quick", "full"])
@pytest.mark.parametrize("objective", ["balanced", "throughput"])
def test_variable_form_is_checked_separately_and_never_ranks_lanes(
    tmp_path, mode, objective
):
    seen = Counter()

    def measure(candidate, items):
        lanes = candidate["vl_lanes"]
        if len(items) != 1:
            assert len(items) == 7 and all(i.name != "irs_form_943" for i in items)
            return _gpu_measure(lanes, len(items))
        assert items[0].name == "irs_form_943"
        seen[lanes] += 1
        # Both lanes produced the same two readings, in opposite order.
        digit = (seen[lanes] + int(lanes == 2)) % 2
        return _gpu_measure(0.01 if lanes > 2 else 1, 1, f"private {digit}")

    path = tmp_path / "profile.json"
    cfg = AutotuneConfig(mode=mode, objective=objective, profile_path=str(path))
    fp = {"layout_device_type": "gpu"}
    result = run(cfg, fp, {}, measure_fn=measure)
    winner = 8 if objective == "balanced" else 16
    assert result["decisions"]["vl_lanes"] == winner
    assert seen == {2: 2, winner: 2}
    profile = load_profile(path)
    assert "private" not in str(profile)
    assert profile["measurements"][0]["form_check"]["variable"]
    best = next(m for m in profile["measurements"] if m["promoted"])
    assert best["form_check"]["passed"]
    assert best["p95_seconds"] == 60 / winner
    assert run(cfg, fp, {}, measure_fn=measure)["action"] == "reused"
    assert seen == {2: 2, winner: 2}
    del best["form_check"]
    path.write_text(json.dumps(profile), encoding="utf-8")
    assert load_profile(path) is None


@pytest.mark.parametrize("mode", ["quick", "full"])
@pytest.mark.parametrize(
    "failure", ["digits", "shape", "cer", "table", "memory", "error", "repeats"]
)
def test_form_check_does_not_promote_a_regression(mode, failure):
    seen = Counter()

    def measure(candidate, items):
        lanes = candidate["vl_lanes"]
        if len(items) > 1:
            return _gpu_measure(lanes, len(items))
        seen[lanes] += 1
        result = _gpu_measure(10, 1, "line 1")
        result["_table_signatures"] = ["same"]
        if failure == "repeats" and lanes != 8 and seen[lanes] == 1:
            result["outputs"] = ["line 2"]
        if lanes == 8 and seen[lanes] == 2:
            if failure == "digits":
                result["outputs"] = ["line 3"]
            if failure == "shape":
                result["_table_signatures"] = ["lost column"]
            if failure == "cer":
                result["cers"] = [0.02]
            if failure == "table":
                result["unresolved_tables"] = 1
            if failure == "memory":
                result["kv_cache_pct"] = 0.96
            if failure == "error":
                raise TimeoutError("private")
        return result

    report = run(
        AutotuneConfig(mode=mode), {"layout_device_type": "gpu"}, {}, measure_fn=measure
    )
    assert report["decisions"]["vl_lanes"] == 4
    assert seen == {2: 2, 4: 2, 8: 2}
    rejected = report["measurements"][-1]
    assert not rejected["accepted"] and "irs_form_943" in str(
        rejected["rejection_reasons"]
    )
    assert "private" not in str(report)


def _form_table(*, fields):
    """Build the main Form 943 table, with or without its input fields."""
    rows = [[str(n), f"Line {n} & tax", str(n)] for n in range(1, 16)]
    rows.append(["16a", "Overpayment", ""])
    rows.append(["16b", "Check one: Apply to next return. Send a refund.", ""])
    if fields:
        rows = [[*row, ""] for row in rows]
        rows[-1][1] = "Check one: ☐ Apply to next return. &#x2610; Send a refund."
    cells = ("".join(f"<td>{cell}</td>" for cell in row) for row in rows)
    return "<table>" + "".join(f"<tr>{row}</tr>" for row in cells) + "</table>"


LOST = _form_table(fields=False)
COMPLETE = _form_table(fields=True)
OTHER = "<table><tr><td>Name</td><td>☐</td></tr></table>"


def _form_reading(table, other=OTHER):
    """Return a private form reading whose normalized text never changes."""
    reading = _gpu_measure(10, 1, "line 1")
    reading["_table_signatures"] = [table_signature(table + other)]
    reading["_form_tables"] = [(0, 5, table), (1, 2, other)]
    return reading


def _run_form_check(baseline, candidate, mode="quick"):
    """Calibrate with scripted form readings; lanes above two share a script."""
    seen = Counter()

    def measure(params, items):
        lanes = params["vl_lanes"]
        if len(items) > 1:
            return _gpu_measure(lanes, len(items))
        readings = baseline if lanes == 2 else candidate
        seen[lanes] += 1
        return readings[seen[lanes] - 1]

    return run(
        AutotuneConfig(mode=mode), {"layout_device_type": "gpu"}, {}, measure_fn=measure
    )


@pytest.mark.parametrize("mode", ["quick", "full"])
@pytest.mark.parametrize(
    "baseline,candidate,reason",
    [
        ((LOST, COMPLETE), (COMPLETE, COMPLETE), None),
        ((COMPLETE, LOST), (COMPLETE, COMPLETE), None),
        ((LOST, LOST), (COMPLETE, COMPLETE), None),
        ((LOST, COMPLETE), (COMPLETE, LOST), None),
        ((LOST, LOST), (LOST, COMPLETE), "new variation"),
        ((LOST, LOST), (COMPLETE, LOST), "new variation"),
        ((COMPLETE, COMPLETE), (LOST, COMPLETE), "differ from baseline"),
        ((COMPLETE, COMPLETE), (COMPLETE, LOST), "differ from baseline"),
        ((COMPLETE, COMPLETE), (LOST, LOST), "differ from baseline"),
        ((LOST, COMPLETE), (LOST, LOST), "differ from baseline"),
    ],
)
def test_form_check_admits_restored_fields_but_not_lost_ones(
    mode, baseline, candidate, reason
):
    report = _run_form_check(
        [_form_reading(table) for table in baseline],
        [_form_reading(table) for table in candidate],
        mode,
    )
    assert report["decisions"]["vl_lanes"] == (2 if reason else 8)
    if reason:
        assert reason in str(report["measurements"][-1]["rejection_reasons"])
    # Form contents stay in memory and never reach the saved evidence.
    assert "<td>" not in str(report) and "_form_tables" not in str(report)


@pytest.mark.parametrize(
    "table",
    [
        COMPLETE.replace("☐ Apply", "Apply"),
        COMPLETE.replace("☐ Apply", "☐ ☐ Apply"),
        COMPLETE.replace("☐ Apply to", "Apply ☐ to"),
        COMPLETE.replace("☐ Apply", "Apply").replace("Line 3", "☐ Line 3"),
        COMPLETE.replace("☐ Apply", "☑ Apply"),
        COMPLETE.replace("<td></td></tr>", "<td>0</td></tr>", 1),
        COMPLETE.replace("<td></td></tr>", "</tr>", 1),
        COMPLETE.replace("Line 3 &", "Line 3 -"),
        COMPLETE.replace(
            "<tr><td>7</td><td>Line 7 & tax</td><td>7</td><td></td></tr>", ""
        ),
        COMPLETE.replace("<td>7</td>", '<td colspan="2">7</td>', 1),
    ],
)
def test_form_check_admits_only_the_known_form_fields(table):
    assert table != COMPLETE
    report = _run_form_check(
        [_form_reading(LOST), _form_reading(LOST)],
        [_form_reading(table), _form_reading(table)],
    )
    assert report["decisions"]["vl_lanes"] == 2


AMOUNTS = "<table><tr><td>Jan.</td><td>-10</td><td></td></tr></table>"


@pytest.mark.parametrize("mode", ["quick", "full"])
@pytest.mark.parametrize(
    "before,after,lanes",
    [
        ("", "", 8),
        ("-10", "10", 2),
        ("-10", "(10)", 2),
        ("Jan.", "Jan", 2),
        ("<td>-10</td><td></td>", "<td></td><td>-10</td>", 2),
    ],
)
def test_restored_form_fields_cannot_mask_changed_cells_elsewhere(
    mode, before, after, lanes
):
    # Normalized text and table shape stay equal in every case.
    changed = AMOUNTS.replace(before, after)
    assert (changed == AMOUNTS) is (lanes == 8)
    assert table_signature(changed) == table_signature(AMOUNTS)
    report = _run_form_check(
        [_form_reading(LOST, AMOUNTS), _form_reading(LOST, AMOUNTS)],
        [_form_reading(COMPLETE, changed), _form_reading(COMPLETE, changed)],
        mode,
    )
    assert report["decisions"]["vl_lanes"] == lanes


@pytest.mark.parametrize("change", ["other table", "missing", "moved", "digits", "cer"])
def test_restored_form_fields_cannot_mask_another_change(change):
    readings = [_form_reading(COMPLETE), _form_reading(COMPLETE)]
    for reading in readings:
        if change == "other table":
            reading.update(_form_reading(COMPLETE, OTHER.replace("☐", "☑")))
        if change == "missing":
            del reading["_form_tables"]
        if change == "moved":
            reading["_form_tables"] = [(1, 5, COMPLETE), (1, 2, OTHER)]
        if change == "digits":
            reading["outputs"] = ["line 2"]
        if change == "cer":
            reading["cers"] = [0.02]
    report = _run_form_check([_form_reading(LOST), _form_reading(LOST)], readings)
    assert report["decisions"]["vl_lanes"] == 2


@pytest.mark.parametrize(
    "failure", ["timeout", "missing", "suspect", "memory", "cer", "isolation"]
)
def test_incomplete_form_cannot_replace_a_profile(tmp_path, failure):
    from ocrserver.autotune.runner import MeasurementIsolationError

    path = tmp_path / "profile.json"
    path.write_bytes(b"old")

    def measure(candidate, items):
        trial = _gpu_measure(candidate["vl_lanes"], len(items))
        if len(items) == 1:
            if failure == "timeout":
                raise TimeoutError("private")
            if failure == "missing":
                trial["outputs"] = [""]
            if failure == "suspect":
                trial["unresolved_tables"] = 1
            if failure == "memory":
                trial["kv_cache_pct"] = 0.95
            if failure == "cer":
                trial["cers"] = [0.61]
            if failure == "isolation" and candidate["vl_lanes"] > 2:
                raise MeasurementIsolationError("private")
        return trial

    result = run(
        AutotuneConfig(profile_path=str(path)),
        {"layout_device_type": "gpu"},
        {},
        measure_fn=measure,
    )
    assert result["action"] == "fallback"
    assert "irs_form_943" in result["reason"]
    assert "private" not in str(result)
    assert path.read_bytes() == b"old"


def test_form_reserve_prevents_unchecked_promotion(monkeypatch):
    now = [0.0]
    monkeypatch.setattr("ocrserver.autotune.runner.time.monotonic", lambda: now[0])

    def measure(candidate, items):
        n = candidate["vl_lanes"]
        now[0] += (5 if n == 2 else 15) if len(items) == 1 else 1
        return _gpu_measure(n, len(items))

    result = run(
        AutotuneConfig(max_seconds=27),
        {"layout_device_type": "gpu"},
        {},
        measure_fn=measure,
    )
    assert result["action"] == "calibrated"
    assert result["decisions"]["vl_lanes"] == 2
    assert result["measurements"][0]["promoted"]
    assert not any(m["promoted"] for m in result["measurements"][1:])


@pytest.mark.parametrize("mode", ["quick", "full"])
def test_gpu_objective_promotes_measured_winner_and_revalidates_cache(tmp_path, mode):
    from ocrserver.autotune.profile import profile_matches

    fp = {"layout_device_type": "gpu", "resolved_seq_limit": 16}
    path = tmp_path / "profile.json"

    def measure(candidate, items):
        return _gpu_measure(candidate["vl_lanes"], len(items))

    for objective, expected in (("throughput", 16), ("balanced", 8)):
        cfg = AutotuneConfig(mode=mode, objective=objective, profile_path=str(path))
        result = run(cfg, fp, {}, measure_fn=measure)
        assert result["action"] == "calibrated"
        assert result["decisions"]["vl_lanes"] == expected
        assert run(cfg, fp, {})["action"] == "reused"
        if objective == "throughput":
            existing = load_profile(path)
            existing["objective"] = "balanced"
            assert not profile_matches(existing, fp, mode, "balanced")


def test_manual_lanes_override_balanced_ceiling_and_invalidate_cache(
    tmp_path, monkeypatch
):
    from ocrserver.autotune import fingerprint

    monkeypatch.setattr(fingerprint, "_layout_device_type", lambda: "gpu")
    cfg = AutotuneConfig(profile_path=str(tmp_path / "profile.json"))
    auto = fingerprint.build_fingerprint(None, {})
    for n in (2, 13):
        env = {"OCR_VL_LANES": str(n)}
        fp = fingerprint.build_fingerprint(None, env)
        assert fp != auto
        report = run(
            cfg, fp, env, measure_fn=lambda c, items: _gpu_measure(n, len(items))
        )
        assert [m["candidate"]["vl_lanes"] for m in report["measurements"]] == [n]
        assert run(cfg, fp, env)["action"] == "reused"
        assert run(cfg, auto, {})["action"] == "fallback"


@pytest.mark.parametrize("failure", ["digits", "second", "memory", "table", "slower"])
def test_quick_gpu_rejects_high_fanout_when_unfit(failure):
    calls = Counter()

    def measure(candidate, items):
        n = candidate["vl_lanes"]
        calls[n] += 1
        result = _gpu_measure(n, len(items), "x" * 2000 + "12")
        if n == 16:
            if failure == "digits" or (failure == "second" and calls[n] == 2):
                result["outputs"][0] += "3"
            if failure == "memory":
                result["kv_cache_pct"] = 0.99
            if failure == "table" and calls[n] == 1:
                result["unresolved_tables"] = 1
            if failure == "slower":
                result["pages_per_min"] = 5
        return result

    report = run(
        AutotuneConfig(objective="throughput"),
        {"layout_device_type": "gpu"},
        {},
        measure_fn=measure,
    )
    assert calls[16] == 2
    assert report["decisions"]["vl_lanes"] == 8
    assert "x" * 2000 not in str(report)


@pytest.mark.parametrize("failure", ["digits", "table"])
def test_baseline_quality_failure_is_not_cached(tmp_path, failure):
    path = tmp_path / "profile.json"
    runs = iter(("1", "2"))

    def measure(candidate, items):
        result = _gpu_measure(
            2, len(items), "x" * 2000 + (next(runs) if failure == "digits" else "1")
        )
        result["unresolved_tables"] = int(failure == "table")
        return result

    report = run(
        AutotuneConfig(profile_path=str(path)),
        {"layout_device_type": "gpu"},
        {},
        measure_fn=measure,
    )
    assert report["action"] == "fallback"
    assert not path.exists()


@pytest.mark.parametrize(
    "device,objective",
    [("gpu", "latency"), ("cpu", "throughput"), ("unknown", "balanced")],
)
def test_quick_legacy_search_for_latency_and_non_gpu_layout(device, objective):
    result = run(
        AutotuneConfig(objective=objective),
        {"layout_device_type": device, "resolved_seq_limit": 64},
        {"OCR_VLLM_MAX_NUM_SEQS": "64"},
        dry_run=True,
    )
    assert result["search_space"]["vl_lanes"] == [4, 8]


@pytest.mark.parametrize(
    "total,free,expected",
    [
        (8, 8, [4, 8, 16]),
        (24, 10, [8, 16, 32]),
        (24, 24, [16, 32, 64]),
        (48, 8, [4, 8, 16]),
        (96, 80, [16, 32, 64]),
    ],
)
def test_quick_throughput_uses_cold_tier_once(total, free, expected):
    from ocrserver.autotune.tiers import GpuInfo, select_tier

    gpu = GpuInfo(
        "test",
        "id",
        total,
        (8, 9),
        free,
        total,
        total_bytes=total << 30,
        free_bytes=free << 30,
    )
    tier = select_tier(gpu, {"OCR_TUNING_OBJECTIVE": "throughput"})
    cap = tier["max_num_seqs"]
    report = run(
        AutotuneConfig(objective="throughput"),
        {"layout_device_type": "gpu", "vllm_tier": tier, "resolved_seq_limit": cap},
        {"OCR_VLLM_MAX_NUM_SEQS": str(cap)},
        dry_run=True,
    )
    assert report["search_space"]["vl_lanes"] == expected


@pytest.mark.parametrize("mode", ["quick", "full"])
def test_parallel_pdfs_influence_gpu_ranking_despite_slow_form(mode):
    def measure(candidate, items):
        n = candidate["vl_lanes"]
        # A slow form is timed separately, outside the speed comparison.
        times = [
            90.0
            if i.name == "irs_form_943"
            else (2.0 if n >= 8 else 4.0)
            if i.gpu_only
            else 1.0
            for i in items
        ]
        return {
            **_gpu_measure((180 if len(items) == 1 else 540) / sum(times), len(items)),
            "durations_seconds": times,
        }

    report = run(
        AutotuneConfig(mode=mode, objective="throughput"),
        {"layout_device_type": "gpu"},
        {},
        measure_fn=measure,
    )
    assert report["decisions"]["vl_lanes"] == 8
    base = report["measurements"][0]
    best = next(m for m in report["measurements"] if m["promoted"])
    assert best["pages_per_min"] == pytest.approx(540 / 9)
    assert best["form_check"]["durations_seconds"] == [90, 90]
    assert best["geomean_documents_per_min"] / base[
        "geomean_documents_per_min"
    ] == pytest.approx(2 ** (2 / 3))
    assert best["score"] / base["score"] == pytest.approx(2)
    assert best["p95_seconds"] == 2
    assert best["image_p95_seconds"] == 1


@pytest.mark.parametrize("mode", ["quick", "full"])
def test_throughput_measures_parallel_reports_but_guards_timed_pdfs(mode):
    def measure(candidate, items):
        lanes = candidate["vl_lanes"]
        report = 10 if lanes == 2 else 9 if lanes == 4 else 8
        # A small serial PDF slows down. A much larger loss at 8 lanes
        # must block promotion even when the total workload gets faster.
        serial = 1 if lanes == 2 else 1.1 if lanes == 4 else 2
        times = [
            report if i.gpu_only else serial if i.name == "multipage" else 10
            for i in items
        ]
        return {
            **_gpu_measure(540 / sum(times), len(items)),
            "durations_seconds": times,
        }

    report = run(
        AutotuneConfig(mode=mode, objective="throughput"),
        {"layout_device_type": "gpu"},
        {},
        measure_fn=measure,
    )
    assert report["decisions"]["vl_lanes"] == 4
    assert report["measurements"][1]["score"] == pytest.approx(60 / 9)
    assert "PDF" in " ".join(report["measurements"][2]["rejection_reasons"])


@pytest.mark.parametrize(
    "device,objective",
    [("cpu", "throughput"), ("unknown", "balanced"), ("gpu", "latency")],
)
def test_original_six_items_for_legacy_objectives(device, objective):
    def measure(candidate, items):
        assert len(items) == 6 and all(not i.gpu_only for i in items)
        return _gpu_measure(10, len(items))

    report = run(
        AutotuneConfig(objective=objective),
        {"layout_device_type": device},
        {},
        measure_fn=measure,
    )
    assert report["action"] == "calibrated"
    assert "image_p95_seconds" not in report["measurements"][0]


@pytest.mark.parametrize("failure", ["aggregate", "unstable", "images", "digits"])
def test_gpu_document_speedup_cannot_hide_regressions(failure):
    seen = Counter()

    def measure(candidate, items):
        n = candidate["vl_lanes"]
        seen[n] += 1
        times = [4] * len(items)
        result = _gpu_measure(1, len(items))
        if n > 2:
            for index, item in enumerate(items):
                if item.gpu_only:
                    times[index] = 0.5 if failure == "unstable" and seen[n] == 2 else 2
                    if failure == "digits":
                        result["outputs"][index] += "9"
                if item.name == "multipage" and failure == "aggregate":
                    times[index] = 24
                if item.kind != "pdf" and failure == "images":
                    times[index] = 6
        return {**result, "pages_per_min": 540 / sum(times), "durations_seconds": times}

    report = run(
        AutotuneConfig(), {"layout_device_type": "gpu"}, {}, measure_fn=measure
    )
    assert report["action"] == "calibrated"
    assert report["decisions"]["vl_lanes"] == 2
    if failure != "images":
        assert not report["measurements"][1]["accepted"]


@pytest.mark.parametrize("broken", ["legacy", "document", "unstable"])
def test_gpu_baseline_requires_valid_original_and_new_readings(broken):
    seen = Counter()

    def measure(candidate, items):
        seen[candidate["vl_lanes"]] += 1
        result = _gpu_measure(20, len(items))
        for index, item in enumerate(items):
            if broken == "legacy" and not item.gpu_only:
                result["cers"][index] = 0.7
            if broken == "document" and item.name == "field_report":
                result["cers"][index] = 0.8
            if broken == "unstable" and item.gpu_only and seen[2] == 2:
                result["durations_seconds"][index] = 0.6
        return result

    report = run(
        AutotuneConfig(), {"layout_device_type": "gpu"}, {}, measure_fn=measure
    )
    assert report["action"] == "fallback"
    assert seen == {2: 2}


@pytest.mark.parametrize(
    "case,expected_passes,expected_action",
    [
        ("recover", 3, "calibrated"),
        ("persistent", 3, "fallback"),
        ("bad_digit", 3, "fallback"),
        ("bad_memory", 2, "fallback"),
        ("no_budget", 2, "fallback"),
    ],
)
def test_gpu_rechecks_only_isolated_baseline_timing_noise(
    case, expected_passes, expected_action, tmp_path, monkeypatch
):
    seen = Counter()
    now = [0.0]
    monkeypatch.setattr("ocrserver.autotune.runner.time.monotonic", lambda: now[0])

    def measure(candidate, items):
        if len(items) == 1:
            return _gpu_measure(10, 1)
        n = candidate["vl_lanes"]
        seen[n] += 1
        delay = 30
        if n == 2:
            delay = [44, 22, 65 if case == "persistent" else 30][seen[n] - 1]
        times = [4 + delay, *([4] * (len(items) - 1))]
        now[0] += sum(times)
        result = _gpu_measure(540 / sum(times), len(items))
        if case == "bad_memory":
            result["kv_cache_pct"] = 0.96
        if case == "bad_digit" and seen[n] == 3:
            result["outputs"][-1] += "9"
        return {**result, "durations_seconds": times}

    config = AutotuneConfig(
        objective="throughput",
        profile_path=str(tmp_path / "profile.json"),
        max_seconds=150 if case == "no_budget" else 600,
    )
    fp = {"layout_device_type": "gpu"}
    result = run(config, fp, {}, measure_fn=measure)
    assert seen[2] == expected_passes
    assert result["action"] == expected_action
    if expected_action == "calibrated":
        baseline = result["measurements"][0]
        assert baseline["repetitions"] == 3
        assert baseline["measurement_seconds"] == 180
        assert baseline["pages_per_min"] == pytest.approx(9)
        assert len(baseline["durations_seconds"]) == 21
        assert run(config, fp, {})["action"] == "reused"
    else:
        assert not (tmp_path / "profile.json").exists()


@pytest.mark.parametrize(
    "cap,expected",
    [
        (1, [1, 1]),
        (8, [2, 2, 8, 4, 4, 8]),
        (16, [2, 2, 16, 8, 4, 4, 8, 16]),
        (24, [2, 2, 24, 16, 8, 8, 16, 24]),
        (64, [2, 2, 64, 32, 16, 16, 32, 64]),
    ],
)
def test_quick_gpu_throughput_balances_when_each_candidate_runs(cap, expected):
    seen = []

    def measure(candidate, items):
        n = candidate["vl_lanes"]
        if len(items) > 1:
            seen.append(n)
        # Linear drift is shared equally by the mirrored pairs.
        return _gpu_measure(n / (1 + len(seen) / 100), len(items))

    result = run(
        AutotuneConfig(objective="throughput"),
        {"layout_device_type": "gpu", "resolved_seq_limit": cap},
        {"OCR_VLLM_MAX_NUM_SEQS": str(cap)},
        measure_fn=measure,
    )
    assert seen == expected
    assert result["decisions"]["vl_lanes"] == cap
    assert [r["candidate"]["vl_lanes"] for r in result["measurements"]] == sorted(
        set(expected)
    )
    assert all(r["repetitions"] == 2 for r in result["measurements"])


@pytest.mark.parametrize(
    "case,passes,winner",
    [
        ("recover", 3, 16),
        ("two_contenders", 3, 16),
        ("persistent", 3, 8),
        ("changed_output", 3, 8),
        ("memory", 3, 8),
        ("error", 3, 8),
        ("no_budget", 2, 8),
        ("unrecoverable", 2, 8),
        ("initial_error", 2, 8),
        ("below_margin", 2, 8),
    ],
)
def test_quick_gpu_rechecks_only_one_recoverable_contender(
    tmp_path, monkeypatch, case, passes, winner
):
    seen = Counter()
    now = [0.0]
    monkeypatch.setattr("ocrserver.autotune.runner.time.monotonic", lambda: now[0])

    def measure(candidate, items):
        if len(items) == 1:
            return _gpu_measure(10, 1)
        now[0] += 10
        n = candidate["vl_lanes"]
        seen[n] += 1
        delay = 40
        if n == 16 or (case == "two_contenders" and n == 8):
            delay = [40, 10 if case == "unrecoverable" else 22, 30][seen[n] - 1]
            if seen[n] == 3 and case == "persistent":
                delay = 70
        report = {2: 5, 4: 4, 8: 3, 16: 2.9 if case == "below_margin" else 2}[n]
        times = [report if i.gpu_only else 4 for i in items]
        times[0] += delay
        result = _gpu_measure(540 / sum(times), len(items))
        if n == 16 and case == "initial_error":
            result["unresolved_tables"] = 1
        if seen[n] == 3:
            if case == "changed_output":
                result["outputs"][-1] += "9"
            if case == "memory":
                result["kv_cache_pct"] = 0.96
            if case == "error":
                raise ValueError("unavailable")
        return {**result, "durations_seconds": times}

    config = AutotuneConfig(
        objective="throughput",
        profile_path=str(tmp_path / "profile.json"),
        max_seconds=86 if case == "no_budget" else 600,
    )
    fp = {"layout_device_type": "gpu", "resolved_seq_limit": 16}
    result = run(config, fp, {}, measure_fn=measure)
    assert seen == {2: 2, 4: 2, 8: 2, 16: passes}
    assert result["decisions"]["vl_lanes"] == winner
    records = result["measurements"]
    assert [r["candidate"]["vl_lanes"] for r in records if r["promoted"]] == [winner]
    if case == "recover":
        assert records[-1]["repetitions"] == 3
        assert records[-1]["measurement_seconds"] == 30
        assert records[-1]["pages_per_min"] == pytest.approx(1620 / (64 + 46 + 54))
        assert len(records[-1]["durations_seconds"]) == 21
    assert run(config, fp, {})["action"] == "reused"


def test_interrupted_mirrored_passes_cannot_win(tmp_path, monkeypatch):
    now = [0.0]
    monkeypatch.setattr("ocrserver.autotune.runner.time.monotonic", lambda: now[0])

    def measure(candidate, items):
        n = candidate["vl_lanes"]
        now[0] += 300 if n == 4 else 10
        return _gpu_measure(n, len(items))

    config = AutotuneConfig(
        objective="throughput", profile_path=str(tmp_path / "profile.json")
    )
    fp = {"layout_device_type": "gpu"}
    report = run(config, fp, {}, measure_fn=measure)
    assert report["decisions"]["vl_lanes"] == 2
    partial = [m for m in report["measurements"] if m.get("phase") == "incomplete"]
    assert {m["candidate"]["vl_lanes"] for m in partial} == {8, 16}
    assert all(not m["accepted"] and not m["promoted"] for m in partial)
    assert run(config, fp, {})["action"] == "reused"


@pytest.mark.parametrize("pass_seconds,winner", [(65, 16), (90, 8)])
def test_gpu_quick_budget_never_promotes_a_partial_document_run(
    monkeypatch, tmp_path, pass_seconds, winner
):
    clock = [0.0]
    monkeypatch.setattr("ocrserver.autotune.runner.time.monotonic", lambda: clock[0])
    path = tmp_path / "profile.json"

    def measure(candidate, items):
        if len(items) == 1:
            return _gpu_measure(10, 1)
        assert len(items) == 7
        clock[0] += pass_seconds
        return _gpu_measure(candidate["vl_lanes"], len(items))

    config = AutotuneConfig(objective="throughput", profile_path=str(path))
    result = run(config, {"layout_device_type": "gpu"}, {}, measure_fn=measure)
    assert result["decisions"]["vl_lanes"] == winner
    profile = load_profile(path)
    promoted = next(m for m in profile["measurements"] if m["promoted"])
    assert len(promoted["durations_seconds"]) == 14
    assert len(promoted["output_sha256"]) == 7
    assert "outputs" not in promoted
    assert not any(
        m["candidate"]["vl_lanes"] > winner and m["accepted"]
        for m in profile["measurements"]
    )


@pytest.mark.parametrize("mode", ["quick", "full"])
@pytest.mark.parametrize("changed", [2, 8])
def test_table_change_on_confirmation_rejects_baseline_or_finalist(mode, changed):
    seen = Counter()

    def measure(candidate, items):
        n = candidate["vl_lanes"]
        seen[n] += 1
        result = _gpu_measure(n, len(items))
        shapes = ["same"] * len(items)
        if n == changed and seen[n] == 2:
            shapes[-1] = "lost column"
        result["_table_signatures"] = shapes
        return result

    result = run(
        AutotuneConfig(mode=mode), {"layout_device_type": "gpu"}, {}, measure_fn=measure
    )
    assert "_table_signatures" not in str(result)
    if changed == 2:
        assert result["action"] == "fallback"
        assert "table structure" in result["reason"]
    else:
        assert result["decisions"]["vl_lanes"] == 4
        rejected = next(
            m for m in result["measurements"] if m["candidate"]["vl_lanes"] == 8
        )
        assert not rejected["accepted"]
        assert "table structure" in " ".join(rejected["rejection_reasons"])
