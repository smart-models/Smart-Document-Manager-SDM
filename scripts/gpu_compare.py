"""Acceptance rules for paired, isolated GPU measurements."""

from decimal import Decimal
from math import comb, isfinite
from statistics import median


def speed_verdict(ratios: list[float], *, gpu: str = "H200") -> str:
    """Check five paired throughput ratios against the selected GPU threshold."""
    if gpu not in ("H200", "4060") or any(not isfinite(x) or x <= 0 for x in ratios):
        raise ValueError("Invalid GPU or throughput ratio")
    if len(ratios) < 5:
        return "inconclusive"
    if len(ratios) != 5:
        raise ValueError("Use exactly five pairs")
    if gpu == "4060":
        passed = median(ratios) >= 1.0
    else:
        passed = median(ratios) >= 1.05 and sum(x > 1 for x in ratios) >= 4
    return "pass" if passed else "fail"


def quality_verdict(reference: dict, candidate: dict, noise: dict) -> list[str]:
    """List components whose loss exceeds both noise and 0.10 points."""
    if (
        not reference
        or reference.keys() != candidate.keys()
        or reference.keys() != noise.keys()
    ):
        raise ValueError("Mismatched quality components")
    failed = []
    for name in reference:
        baseline, score, variation = (
            Decimal(str(d[name])) for d in (reference, candidate, noise)
        )
        if (
            not all(x.is_finite() for x in (baseline, score, variation))
            or variation < 0
        ):
            raise ValueError("Invalid quality data")
        if baseline - score > max(Decimal("0.10"), variation):
            failed.append(name)
    return failed


def defect_verdict(ref_bad: int, ref_n: int, cand_bad: int, cand_n: int) -> bool:
    """One-sided Fisher exact test for an increased candidate defect rate."""
    if not (
        0 <= ref_bad <= ref_n and 0 <= cand_bad <= cand_n and min(ref_n, cand_n) > 0
    ):
        raise ValueError("Invalid defect counts")
    bad = ref_bad + cand_bad
    tail = sum(
        comb(cand_n, k) * comb(ref_n, bad - k)
        for k in range(cand_bad, min(cand_n, bad) + 1)
    )
    return 20 * tail >= comb(ref_n + cand_n, bad)
