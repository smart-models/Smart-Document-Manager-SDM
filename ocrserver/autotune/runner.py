"""Stage-2 measured autotune sweep (pre-start, --dry-run supported).

Model: measure the safe-default configuration first (baseline). A valid
baseline already yields a calibrated profile — the sweep only promotes a
higher-throughput candidate that does not regress quality. Fallback happens
only when the baseline itself cannot be measured (vLLM down / broken output).

Only knobs with a real runtime effect are swept: vl_lanes (paddleocr's
vl_rec_max_concurrency, i.e. concurrent block-level VL requests to vLLM) and
layout_threads (paddle CPU threads). page_parallelism is fixed at 1 — the
server processes pages serially and the paddle layout predictor is not
thread-safe, so it has no effect.
"""

from __future__ import annotations

import hashlib
import logging
import math
import statistics
import time
from collections.abc import Callable, Mapping
from pathlib import Path

from ocrserver.autotune.fingerprint import fingerprint_digest
from ocrserver.autotune.gates import (
    cer,
    deadline_gate,
    finite_number,
    memory_gate,
    output_equivalence_gate,
    quality_gate_absolute,
    quality_gate_relative,
    restores_form_943,
    stability_gate,
)
from ocrserver.autotune.profile import (
    FORM_NAME,
    AutotuneConfig,
    lane_limit,
    load_profile,
    make_profile,
    profile_matches,
    save_profile,
    separate_form,
)

logger = logging.getLogger(__name__)

SAFE_DEFAULTS = {"vl_lanes": 2, "page_parallelism": 1, "layout_threads": None}

QUICK_LANES = [4, 8]
FULL_LANES = [2, 4, 8, 16]
PROMOTION_MARGIN = 0.05
MAX_CORPUS_REGRESSION = 0.05


class MeasurementIsolationError(RuntimeError):
    """Native work outlived a measurement; no subsequent run is isolated."""


def _layout_thread_candidates(cpu_count: int) -> list[int | None]:
    # None = paddle default. Add a half-core variant to probe CPU-bound layout.
    if cpu_count <= 1:
        return [None]
    return [None, max(1, cpu_count // 2)]


def _search_space(fingerprint: dict, mode: str, objective: str) -> dict:
    cpu = fingerprint.get("effective_cpu_count", fingerprint.get("cpu_count", 0))
    gpu_layout = fingerprint.get("layout_device_type") == "gpu"
    cap = lane_limit(fingerprint, objective)
    lanes = FULL_LANES if mode == "full" else QUICK_LANES
    if gpu_layout and mode == "full":
        lanes = (2, 4, 8, 12, 16, 24, 32, 48, 64)
    lanes = [n for n in lanes if n <= cap]
    if gpu_layout and objective != "latency" and cap > 2:
        if mode == "quick":
            # Probe at most three points, including the actual engine boundary.
            lanes = [n for n in (4, 8, 16, 32, 64) if n < cap][-2:] + [cap]
        elif cap not in lanes:
            lanes.append(cap)
    layout = (
        _layout_thread_candidates(cpu) if mode == "full" and not gpu_layout else [None]
    )
    return {
        "vl_lanes": lanes,
        "page_parallelism": [1],
        "layout_threads": layout,
    }


def _sweep_candidates(space: dict) -> list[dict]:
    candidates: list[dict] = []
    for lanes in space["vl_lanes"]:
        for lt in space["layout_threads"]:
            candidates.append(
                {"vl_lanes": lanes, "page_parallelism": 1, "layout_threads": lt}
            )
    return candidates


def _quick_pair_count(baseline: dict, candidates: int, remaining: float) -> int:
    """Reserve time for both passes before spreading them across the sweep."""
    seconds = baseline["measurement_seconds"] / baseline["repetitions"]
    if seconds <= 0:
        return candidates
    return sum(2 * n * seconds < remaining for n in range(1, candidates + 1))


def _document_metrics(measurement: dict, items: list, objective: str) -> None:
    """Track all PDFs and, for throughput, the multi-region reports separately."""
    pdfs = [i for i, item in enumerate(items) if item.kind == "pdf"]
    images = [i for i, item in enumerate(items) if item.kind != "pdf"]
    if not pdfs or not images:
        raise ValueError("GPU calibration requires both documents and images")
    runs = [r["durations_seconds"] for r in measurement["_replicas"]]

    # Average time for each PDF before combining them. Comparing these rates
    # is equivalent to taking the geometric mean of the per-PDF speedups.
    def rates(indices: list[int]) -> tuple[float, list[float]]:
        times = [statistics.mean(run[i] for run in runs) for i in indices]
        return 60 / statistics.geometric_mean(times), [
            60 / statistics.geometric_mean(run[i] for i in indices) for run in runs
        ]

    measurement["geomean_documents_per_min"], measurement["_document_rates"] = rates(
        pdfs
    )
    if objective == "throughput":
        reports = [i for i in pdfs if items[i].gpu_only]
        measurement["report_documents_per_min"], measurement["_report_rates"] = rates(
            reports
        )
    rank = math.ceil(0.95 * len(images)) - 1
    measurement["image_p95_seconds"] = max(
        sorted(run[i] for i in images)[rank] for run in runs
    )


def _score_candidate(measurement: dict, objective: str, items: list) -> float:
    if any(item.gpu_only for item in items):
        _document_metrics(measurement, items, objective)
        if objective == "throughput":
            score = measurement["report_documents_per_min"]
        else:
            score = measurement["geomean_documents_per_min"] / max(
                measurement["image_p95_seconds"], 0.001
            )
    elif objective == "throughput":
        score = measurement["pages_per_min"]
    elif objective == "latency":
        score = -measurement["p95_seconds"]
    else:
        score = measurement["pages_per_min"] / max(measurement["p95_seconds"], 0.001)
    if not math.isfinite(score):
        raise ValueError("candidate score must be finite")
    return score


def _validate_replica(result: object, item_count: int) -> dict:
    if not isinstance(result, dict) or result.get("error"):
        raise ValueError("measurement failed or returned an invalid object")
    if item_count <= 0:
        raise ValueError("calibration workload is empty")
    for key in ("outputs", "cers", "durations_seconds"):
        values = result.get(key)
        if not isinstance(values, list) or len(values) != item_count:
            raise ValueError(f"{key} does not cover the complete calibration workload")
    if any(not isinstance(value, str) for value in result["outputs"]):
        raise ValueError("outputs must contain strings")
    if any(not finite_number(value) or value > 1 for value in result["cers"]):
        raise ValueError("CER samples must be finite and within [0, 1]")
    for value in [result.get("pages_per_min"), *result["durations_seconds"]]:
        if not finite_number(value) or value <= 0:
            raise ValueError("throughput and durations must be finite and positive")
    for key in ("load_seconds", "warmup_seconds"):
        if not finite_number(result.get(key, 0)):
            raise ValueError(f"{key} must be finite and nonnegative")
    p95 = result.get("p95_seconds")
    result = dict(result)
    if not finite_number(p95) or p95 <= 0:
        durations = sorted(result["durations_seconds"])
        result["p95_seconds"] = durations[math.ceil(0.95 * len(durations)) - 1]
    return result


def _measure_candidate(
    measure_fn: Callable,
    candidate: dict,
    items: list,
    samples: int,
    *,
    deadline: float | None = None,
    initial_results: list[dict] | None = None,
) -> dict:
    """Complete bounded replicas and aggregate conservative candidate evidence.

    Reuse supplied initial results and check the deadline before each remaining
    replica. Combine throughput harmonically, retain worst per-item CER and
    latency, and trust memory usage only when every replica has valid samples.
    """
    started = time.monotonic()
    results = list(initial_results or [])
    for _ in range(samples - len(results)):
        if deadline is not None and time.monotonic() >= deadline:
            raise ValueError("time budget exhausted before completing repetitions")
        results.append(_validate_replica(measure_fn(candidate, items), len(items)))
    ppms = [r["pages_per_min"] for r in results]
    agg = dict(results[-1])
    # Every replica covers the same pages: aggregate pages / aggregate time.
    agg["pages_per_min"] = statistics.harmonic_mean(ppms)
    all_durations = [
        float(duration)
        for result in results
        for duration in result.get("durations_seconds", [])
    ]
    agg["p95_seconds"] = max(result["p95_seconds"] for result in results)
    agg["durations_seconds"] = all_durations
    if "reread_seconds" in agg:
        agg["reread_seconds"] = [
            seconds for result in results for seconds in result["reread_seconds"]
        ]
    agg["cers"] = [
        max(result["cers"][index] for result in results) for index in range(len(items))
    ]
    baseline_outputs = results[0].get("outputs", [])
    agg["output_variation_cer"] = max(
        (
            cer(reference, candidate_output)
            for result in results[1:]
            for reference, candidate_output in zip(
                baseline_outputs, result.get("outputs", [])
            )
        ),
        default=0.0,
    )
    agg["outputs"] = baseline_outputs
    agg["unresolved_tables"] = sum(r.get("unresolved_tables", 0) for r in results)
    memory_verified = all(
        finite_number(result.get("kv_cache_pct"))
        and result["kv_cache_pct"] <= 1
        and type(result.get("metric_samples")) is int
        and result["metric_samples"] > 0
        for result in results
    )
    agg["kv_cache_pct"] = (
        max(result["kv_cache_pct"] for result in results) if memory_verified else None
    )
    agg["had_preemption"] = any(r.get("had_preemption", False) for r in results)
    agg["metric_samples"] = (
        sum(result["metric_samples"] for result in results) if memory_verified else 0
    )
    agg["warmup_seconds"] = statistics.mean(
        float(r.get("warmup_seconds", 0.0)) for r in results
    )
    agg["candidate"] = candidate
    agg["_ppm_samples"] = ppms
    agg["_replicas"] = results
    agg["repetitions"] = len(results)
    agg["measurement_seconds"] = time.monotonic() - started
    return agg


def _reading_rejections(
    measurement: dict, baseline: dict, items: list, *, confirmed: bool
) -> list[str]:
    """Keep the original CER guard and check each additional PDF separately."""
    reasons = []
    original = []
    for item, value in zip(items, measurement["cers"], strict=True):
        if not item.gpu_only:
            original.append(value)
        elif not quality_gate_absolute([value]).passed:
            reasons.append(f"unreliable OCR on {item.name}")
    quality = quality_gate_absolute(original)
    if not quality.passed:
        reasons.append(quality.reason)
    if confirmed:
        for key, label in (
            ("_ppm_samples", "whole corpus"),
            ("_document_rates", "PDF"),
            ("_report_rates", "multi-region PDF"),
        ):
            if key in measurement:
                gate = stability_gate(measurement[key])
                if not gate.passed:
                    reasons.append(f"{label} {gate.reason}")
    if measurement["unresolved_tables"]:
        reasons.append("unresolved table suspects")
    reference_tables = baseline["_replicas"][0].get("_table_signatures")
    if any(
        replica.get("_table_signatures") != reference_tables
        for replica in measurement["_replicas"]
    ):
        reasons.append("table structure or checkboxes differ from baseline")
    for result in measurement["_replicas"]:
        gate = output_equivalence_gate(result["outputs"], baseline["outputs"])
        if not gate.passed:
            reasons.append(gate.reason)
            break
    if measurement["output_variation_cer"] > 0.002:
        reasons.append("candidate output changed across repetitions")
    return reasons


def _baseline_rejections(
    measurement: dict, items: list, elapsed: float, budget: float
) -> list[str]:
    gates = (
        memory_gate(measurement["kv_cache_pct"], measurement["had_preemption"]),
        deadline_gate(elapsed, budget),
    )
    reasons = [gate.reason for gate in gates if not gate.passed]
    reasons.extend(_reading_rejections(measurement, measurement, items, confirmed=True))
    return reasons


def _candidate_rejections(
    measurement: dict,
    baseline: dict,
    items: list,
    elapsed: float,
    budget: float,
    *,
    confirmed: bool,
    incumbent: dict,
) -> list[str]:
    gates = [
        quality_gate_relative(
            measurement["cers"], baseline["cers"], max_worsening=0.01
        ),
        memory_gate(measurement["kv_cache_pct"], measurement["had_preemption"]),
        deadline_gate(elapsed, budget),
    ]
    reasons = [gate.reason for gate in gates if not gate.passed]
    if "_document_rates" in measurement:
        # Bound total runtime loss even when several short PDFs get faster.
        reference = max(baseline["pages_per_min"], incumbent["pages_per_min"])
        if measurement["pages_per_min"] < reference * (1 - MAX_CORPUS_REGRESSION):
            reasons.append(
                f"whole-corpus throughput loss exceeds {MAX_CORPUS_REGRESSION:.0%}"
            )
        if "_report_rates" in measurement:
            metric = "geomean_documents_per_min"
            reference = max(baseline[metric], incumbent[metric])
            if measurement[metric] < reference * (1 - MAX_CORPUS_REGRESSION):
                reasons.append(
                    f"PDF throughput loss exceeds {MAX_CORPUS_REGRESSION:.0%}"
                )
    reasons.extend(
        _reading_rejections(measurement, baseline, items, confirmed=confirmed)
    )
    return reasons


def _quick_recheck(
    measurements: list[dict], best_score: float, remaining: float
) -> list[dict]:
    """Spend at most one extra pass on a recoverable, faster GPU candidate."""
    for m in sorted(measurements[1:], key=lambda x: x.get("score", 0), reverse=True):
        if m.get("score", 0) <= best_score * (1 + PROMOTION_MARGIN):
            break
        if (
            m.get("repetitions") != 2
            or len(m["rejection_reasons"]) != 1
            or remaining <= m["measurement_seconds"] / 2
        ):
            continue
        rates = m["_ppm_samples"]
        if stability_gate(rates).passed:
            continue  # The rejection was for something other than overall timing.
        # With two positive observations, adding sum(x²)/sum(x) minimizes
        # the three-sample CV. Use it only to rule out impossible recoveries.
        optimum = sum(x * x for x in rates) / sum(rates)
        if stability_gate([*rates, optimum]).passed:
            return [m]
    return []


def _measurement_record(measurement: dict) -> dict:
    """Strip raw OCR text while retaining auditable output identities."""
    record = {
        key: value
        for key, value in measurement.items()
        if key != "outputs" and not key.startswith("_")
    }
    record["output_sha256"] = [
        hashlib.sha256(output.encode("utf-8")).hexdigest()
        for output in measurement.get("outputs", [])
    ]
    return record


def _check_form(
    measure_fn: Callable,
    measurement: dict,
    form: list,
    deadline: float,
    reference: list[dict] | None = None,
) -> list[dict]:
    """Compare two complete form readings without using their speed for ranking."""
    try:
        trial = _measure_candidate(
            measure_fn, measurement["candidate"], form, 2, deadline=deadline
        )
    except MeasurementIsolationError:
        raise
    except Exception as exc:
        measurement["rejection_reasons"] = [
            f"{FORM_NAME}: check failed ({type(exc).__name__})"
        ]
        return []
    readings = trial["_replicas"]
    reasons = []
    for gate in (
        memory_gate(trial["kv_cache_pct"]),
        quality_gate_absolute(trial["cers"]),
    ):
        if not gate.passed:
            reasons.append(gate.reason)
    if time.monotonic() >= deadline:
        reasons.append("deadline exceeded")
    if trial["unresolved_tables"]:
        reasons.append("unresolved table suspects")
    if any(not r["outputs"][0].strip() for r in readings):
        reasons.append("empty reading")

    def same_text(actual: dict, expected: dict) -> bool:
        return (
            output_equivalence_gate(actual["outputs"], expected["outputs"]).passed
            and quality_gate_relative(actual["cers"], expected["cers"], 0.01).passed
        )

    def same_tables(actual: dict, expected: dict) -> bool:
        return actual.get("_table_signatures") == expected.get("_table_signatures")

    def matches(actual: dict, expected: dict) -> bool:
        return same_tables(actual, expected) and same_text(actual, expected)

    def admits(actual: dict, expected: dict) -> bool:
        """Match the baseline, or keep form fields that its reading lost."""
        return same_text(actual, expected) and (
            same_tables(actual, expected)
            or restores_form_943(
                expected.get("_form_tables", []), actual.get("_form_tables", [])
            )
        )

    def varies(pair: list[dict]) -> bool:
        left, right = pair
        return not matches(left, right) or not matches(right, left)

    # Restored fields still count as variation: both readings must agree.
    variable = varies(readings)
    # Each baseline reading can explain only one result, in either order.
    if reference is not None:
        if not any(
            admits(readings[0], left) and admits(readings[1], right)
            for left, right in (reference, reference[::-1])
        ):
            reasons.append("text, digits, table structure or CER differ from baseline")
        elif variable and not varies(reference):
            reasons.append("new variation between readings")
    if variable:
        logger.warning(
            "Variable OCR on %s at %s lanes",
            form[0].name,
            measurement["candidate"]["vl_lanes"],
        )
    measurement["form_check"] = {
        "name": form[0].name,
        "variable": variable,
        "passed": not reasons,
        "durations_seconds": trial["durations_seconds"],
        "kv_cache_pct": trial["kv_cache_pct"],
        "cers": [r["cers"][0] for r in readings],
        "output_sha256": [
            hashlib.sha256(r["outputs"][0].encode("utf-8")).hexdigest()
            for r in readings
        ],
    }
    if "reread_seconds" in trial:
        measurement["form_check"]["reread_seconds"] = trial["reread_seconds"]
    if reasons:
        measurement["rejection_reasons"] = [
            f"{form[0].name}: {reason}" for reason in reasons
        ]
    return readings


def run(
    config: AutotuneConfig,
    fingerprint: dict,
    env: Mapping[str, str],
    *,
    dry_run: bool = False,
    measure_fn: Callable | None = None,
) -> dict:
    """Reuse a compatible profile or calibrate bounded candidates through gates.

    Args:
        config: Calibration mode, objective, deadline and persistence policy.
        fingerprint: Current hardware, runtime and source identity.
        env: Explicit settings that constrain the candidate search space.
        dry_run: Return the proposed search space without running calibration.
        measure_fn: Optional measurement callback for candidate evaluation.

    Returns:
        An action report describing disabled, reused, calibrated or fallback
        behavior, or a dry-run search-space report.
    """
    if config.mode == "off":
        return {"action": "disabled", "reason": "autotune is off"}

    from ocrserver.config import load_settings

    settings = load_settings(env, None)
    cap = settings.vl_max_num_seqs
    if fingerprint.get("resolved_seq_limit", cap) != cap:
        raise ValueError("Fingerprint and effective sequence limit differ")
    space = _search_space(
        {**fingerprint, "resolved_seq_limit": cap}, config.mode, config.objective
    )
    baseline_candidate = {**SAFE_DEFAULTS, "vl_lanes": settings.vl_lanes}
    for field, key in (
        ("vl_lanes", "OCR_VL_LANES"),
        ("layout_threads", "OCR_LAYOUT_THREADS"),
    ):
        if env.get(key, "").strip():
            baseline_candidate[field] = getattr(settings, field)
            space[field] = [getattr(settings, field)]

    if dry_run:
        return {
            "action": "dry-run",
            "search_space": space,
            "baseline_candidate": baseline_candidate,
            "fingerprint_sha256": fingerprint_digest(fingerprint),
        }

    if not config.force and config.profile_path:
        path = Path(config.profile_path)
        existing = load_profile(path)
        if existing and profile_matches(
            existing, fingerprint, config.mode, config.objective
        ):
            return {
                "action": "reused",
                "decisions": existing["decisions"],
                "profile_path": str(path),
            }

    if measure_fn is None:
        return {
            "action": "fallback",
            "reason": "no measure_fn provided (real measurement requires live vLLM)",
            "decisions": dict(baseline_candidate),
        }

    from calibration.generate import load_ground_truth

    cal_dir = Path(__file__).resolve().parent.parent.parent / "calibration"
    gt_path = cal_dir / "ground_truth.json"
    calibration_items = load_ground_truth(gt_path)
    form = []
    if not separate_form(fingerprint, config.objective):
        calibration_items = [item for item in calibration_items if not item.gpu_only]
    else:
        form = [item for item in calibration_items if item.name == FORM_NAME]
        if len(form) != 1:
            raise ValueError("Missing IRS form for GPU calibration")
        calibration_items.remove(form[0])

    samples = 2
    start = time.monotonic()
    # 1. Baseline: the safe default must be measurable and not catastrophic.
    try:
        first = _validate_replica(
            measure_fn(dict(baseline_candidate), calibration_items),
            len(calibration_items),
        )
        # Only the first load (which can download weights) and warm-up are free.
        startup = min(
            first.get("load_seconds", 0) + first.get("warmup_seconds", 0),
            time.monotonic() - start,
        )
        start += startup
        deadline = start + config.max_seconds
        baseline = _measure_candidate(
            measure_fn,
            dict(baseline_candidate),
            calibration_items,
            samples,
            deadline=deadline,
            initial_results=[first],
        )
        baseline["measurement_seconds"] = time.monotonic() - start
        best_score = _score_candidate(baseline, config.objective, calibration_items)
        reasons = _baseline_rejections(
            baseline, calibration_items, time.monotonic() - start, config.max_seconds
        )
        # Retry isolated timing noise only. All three samples must pass.
        if (
            "_report_rates" in baseline
            and len(reasons) == 1
            and not stability_gate(baseline["_ppm_samples"]).passed
            and deadline - time.monotonic() > baseline["measurement_seconds"] / samples
        ):
            previous = baseline
            baseline = _measure_candidate(
                measure_fn,
                dict(baseline_candidate),
                calibration_items,
                samples + 1,
                deadline=deadline,
                initial_results=previous["_replicas"],
            )
            baseline["measurement_seconds"] += previous["measurement_seconds"]
            best_score = _score_candidate(baseline, config.objective, calibration_items)
            reasons = _baseline_rejections(
                baseline,
                calibration_items,
                time.monotonic() - start,
                config.max_seconds,
            )
    except Exception as exc:  # noqa: BLE001 - a failed backend measurement rejects tuning
        logger.warning("Baseline measurement rejected (%s)", type(exc).__name__)
        return {
            "action": "fallback",
            "reason": "baseline measurement is incomplete or invalid",
            "decisions": dict(baseline_candidate),
        }
    baseline["startup_seconds"] = startup
    # Reserve one form comparison before scheduling additional speed trials.
    final_deadline = deadline
    form_isolation_failure = {
        "action": "fallback",
        "reason": f"native work remains after {FORM_NAME} check",
        "decisions": dict(baseline_candidate),
    }
    reference = None
    if form and not reasons:
        before = time.monotonic()
        try:
            reference = _check_form(measure_fn, baseline, form, deadline)
            reasons = baseline.get("rejection_reasons", [])
        except MeasurementIsolationError:
            return form_isolation_failure
        deadline -= time.monotonic() - before
    if reasons:
        return {
            "action": "fallback",
            "reason": "baseline failed gates: " + "; ".join(reasons),
            "decisions": dict(baseline_candidate),
            "measurements": [_measurement_record(baseline)],
        }

    best = baseline
    leaders = []
    baseline["score"] = best_score
    baseline["accepted"] = True
    baseline["promoted"] = False
    baseline["phase"] = "confirmed"
    measurements: list[dict] = [baseline]

    # 2. Sweep: promote a candidate only if it beats the baseline score without
    #    regressing quality/stability/memory, and within the time budget.
    candidates = [c for c in _sweep_candidates(space) if c != baseline_candidate]
    paired = 0
    if config.mode == "quick" and "_report_rates" in baseline:
        paired = _quick_pair_count(
            baseline, len(candidates), deadline - time.monotonic()
        )
    # Mirror the candidate order to spread thermal drift across the pairs.
    # The smallest pair runs back to back in the middle. Confirm and rank
    # in ascending order, preserving the promotion margin and tie policy.
    first_passes: dict[int, dict] = {}
    failed: set[int] = set()
    schedule = [*range(paired - 1, 0, -1), *range(len(candidates))]
    for index in schedule:
        if index in failed:
            continue
        candidate = candidates[index]
        elapsed = time.monotonic() - start
        remaining = deadline - time.monotonic()
        if remaining <= 0 or (
            form
            and config.mode == "quick"
            and remaining <= baseline["measurement_seconds"] / baseline["repetitions"]
        ):
            logger.warning("autotune deadline reached after %.1fs", elapsed)
            break

        if config.mode == "full":
            # Reserve a second pass before spending the remaining budget on
            # another screening pass. This is admission control, not a hard
            # timeout for a native predictor already running.
            pass_estimate = max(
                m.get("measurement_seconds", 0) / m.get("repetitions", 1)
                for m in measurements
            )
            if remaining < 2 * pass_estimate:
                logger.info("Reserving remaining autotune budget for confirmation")
                break

        first = first_passes.pop(index, None)
        opening = 0 < index < paired and first is None
        try:
            logger.info("Measuring autotune candidate %s", candidate)
            m = _measure_candidate(
                measure_fn,
                candidate,
                calibration_items,
                1 if opening or config.mode == "full" else samples,
                deadline=deadline,
                initial_results=first["_replicas"] if first else None,
            )
            if opening:
                first_passes[index] = m
                continue
            if first:
                m["measurement_seconds"] += first["measurement_seconds"]
            score = _score_candidate(m, config.objective, calibration_items)
        except MeasurementIsolationError:
            return {
                "action": "fallback",
                "reason": "native work remains after measurement cleanup",
                "decisions": dict(baseline_candidate),
            }
        except Exception as exc:  # noqa: BLE001 - retain the verified baseline on failure
            logger.warning("Candidate measurement rejected (%s)", type(exc).__name__)
            failed.add(index)
            measurements.append(
                {
                    "candidate": candidate,
                    "accepted": False,
                    "promoted": False,
                    "rejection_reasons": ["measurement is incomplete or invalid"],
                }
            )
            continue

        confirmed = config.mode != "full"
        reasons = _candidate_rejections(
            m,
            baseline,
            calibration_items,
            time.monotonic() - start,
            deadline - start,
            confirmed=confirmed,
            incumbent=best,
        )
        m["accepted"] = confirmed and not reasons
        m["phase"] = "confirmed" if confirmed else "screened"
        m["rejection_reasons"] = reasons
        m["score"] = score
        m["promoted"] = False
        measurements.append(m)
        if reasons:
            logger.info("candidate %s rejected: %s", candidate, "; ".join(reasons))
        elif confirmed and score > best_score + abs(best_score) * PROMOTION_MARGIN:
            best = m
            best_score = score
            leaders.append(m)

    for partial in first_passes.values():
        partial.update(
            accepted=False,
            promoted=False,
            phase="incomplete",
            rejection_reasons=["time budget exhausted before confirmation"],
        )
        measurements.append(partial)

    # Full mode confirms in score order, so a failed form check can still
    # leave time to confirm the next contender.
    if config.mode == "full" or "_report_rates" in baseline:
        contenders = (
            sorted(
                (
                    m
                    for m in measurements[1:]
                    if m.get("_replicas") and not m["rejection_reasons"]
                ),
                key=lambda m: m["score"],
                reverse=True,
            )
            if config.mode == "full"
            else _quick_recheck(measurements, best_score, deadline - time.monotonic())
        )
        for m in contenders:
            if m["score"] <= best_score + abs(best_score) * PROMOTION_MARGIN:
                m["rejection_reasons"] = ["screening score below promotion margin"]
                continue
            try:
                logger.info("Confirming autotune candidate %s", m["candidate"])
                confirmed = _measure_candidate(
                    measure_fn,
                    m["candidate"],
                    calibration_items,
                    m["repetitions"] + 1,
                    deadline=deadline,
                    initial_results=m["_replicas"],
                )
                score = _score_candidate(confirmed, config.objective, calibration_items)
            except MeasurementIsolationError:
                return {
                    "action": "fallback",
                    "reason": "native work remains after confirmation cleanup",
                    "decisions": dict(baseline_candidate),
                }
            except Exception as exc:  # noqa: BLE001 - retain verified incumbent
                logger.warning("Confirmation rejected (%s)", type(exc).__name__)
                m["rejection_reasons"] = ["confirmation is incomplete or invalid"]
                continue
            confirmed["measurement_seconds"] += m["measurement_seconds"]
            m.update(confirmed)
            m["phase"] = "confirmed"
            m["score"] = score
            reasons = _candidate_rejections(
                m,
                baseline,
                calibration_items,
                time.monotonic() - start,
                deadline - start,
                confirmed=True,
                incumbent=best,
            )
            m["accepted"] = not reasons
            m["rejection_reasons"] = reasons
            if not reasons and score > best_score + abs(best_score) * PROMOTION_MARGIN:
                if form and config.mode == "full":
                    try:
                        _check_form(measure_fn, m, form, final_deadline, reference)
                    except MeasurementIsolationError:
                        return form_isolation_failure
                    if m["rejection_reasons"]:
                        m["accepted"] = False
                        continue
                best, best_score = m, score
                leaders.append(m)

    if form and config.mode == "quick":
        for finalist in reversed(leaders):
            try:
                _check_form(measure_fn, finalist, form, final_deadline, reference)
            except MeasurementIsolationError:
                return form_isolation_failure
            if not finalist["rejection_reasons"]:
                best = finalist
                break
            finalist["accepted"] = False
            logger.warning(
                "Rejected %s: %s", finalist["candidate"], finalist["rejection_reasons"]
            )
        else:
            best = baseline
    best["promoted"] = True

    decisions = {
        "vl_lanes": best["candidate"]["vl_lanes"],
        "page_parallelism": best["candidate"]["page_parallelism"],
        "layout_threads": best["candidate"]["layout_threads"],
    }

    recorded_measurements = [_measurement_record(item) for item in measurements]
    profile = make_profile(
        fingerprint=fingerprint,
        decisions=decisions,
        measurements=recorded_measurements,
        warmup_seconds=best.get("warmup_seconds", 0.0),
        mode=config.mode,
        objective=config.objective,
    )
    if config.profile_path:
        save_profile(Path(config.profile_path), profile)

    return {
        "action": "calibrated",
        "decisions": decisions,
        "measurements": recorded_measurements,
        "warmup_seconds": best.get("warmup_seconds", 0.0),
        "profile_path": config.profile_path,
        "elapsed_seconds": time.monotonic() - start,
    }
