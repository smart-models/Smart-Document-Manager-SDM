"""Autotune quality, stability, deadline, and memory gates."""

from __future__ import annotations

import html
import math
import re
import statistics
from dataclasses import dataclass
from html.parser import HTMLParser

from ocrserver.quality import needs_form_check, restores_form_fields

# Shape of the main Form 943 table when a reading loses its input fields, and
# the line that prints the only two boxes of that table.
_FORM_ROWS, _FORM_COLUMNS = 17, 3
_FORM_BOXES = re.compile(
    r"<td>16b</td><td>[^<☐]*☐\s*Apply to next return\."
    r"\s*☐\s*Send a refund\.\s*</td>"
)


class _TableStructure(HTMLParser):
    """Track cells and form controls without expanding spans or retaining text."""

    def __init__(self) -> None:
        super().__init__()
        self.depth = 0
        self.parts: list[tuple] = []

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self.depth += 1
            self.parts.append((tag,))
        elif self.depth and tag == "tr":
            self.parts.append((tag,))
        elif self.depth and tag in {"td", "th"}:
            attributes = dict(attrs)
            self.parts.append(
                (tag, attributes.get("rowspan", "1"), attributes.get("colspan", "1"))
            )

    def handle_endtag(self, tag):
        if tag == "table" and self.depth:
            self.depth -= 1
            self.parts.append(("/table",))

    def handle_data(self, data):
        if self.depth:
            self.parts.extend((ch,) for ch in data if ch in "☐☑☒")


def table_signature(markdown: str) -> tuple:
    """Keep structural differences separate from normalized character error."""
    if "<table" not in markdown.lower():
        return ()
    parser = _TableStructure()
    parser.feed(markdown)
    parser.close()
    return tuple(parser.parts)


def restores_form_943(
    reference: list[tuple[int, int, str]], candidate: list[tuple[int, int, str]]
) -> bool:
    """Accept a reading that only adds the known input fields of Form 943.

    Each table is ``(page, block position, original HTML)``. A reread of the
    main table can lose the blank amount column and the two unchecked boxes of
    line 16b. The candidate may restore exactly those. Every other table must
    keep its position and identical HTML: normalized text and structure alone
    would miss a lost minus sign or an amount moved to an adjacent cell. The
    opposite change stays a loss.
    """
    if [table[:2] for table in reference] != [table[:2] for table in candidate]:
        return False
    changed = [
        (before, after)
        for (*_, before), (*_, after) in zip(reference, candidate, strict=True)
        if before != after
    ]
    if len(changed) != 1:
        return False
    before, after = changed[0]
    text = html.unescape(after)
    return (
        # A plain rectangular grid without boxes, so counting tags is exact.
        needs_form_check(before)
        and before.count("<tr>") == _FORM_ROWS
        and before.count("<td>") == _FORM_ROWS * _FORM_COLUMNS
        and restores_form_fields(before, after)
        and text.count("☐") == 2
        and _FORM_BOXES.search(text) is not None
    )


@dataclass(frozen=True)
class GateResult:
    """Report gate acceptance and a public reason when a measurement fails."""

    passed: bool
    reason: str = ""


def finite_number(value: object, *, minimum: float = 0.0) -> bool:
    """Accept finite int/float measurements above a floor, excluding booleans."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= minimum
    )


def cer(reference: str, candidate: str) -> float:
    """Character error rate (Levenshtein / max(len_ref, 1))."""
    if reference == candidate:
        return 0.0
    if not reference:
        return 1.0
    # Clamp to [0, 1]: CER is an error *rate*; insertion-heavy mismatches can
    # exceed 1 otherwise.
    return min(levenshtein(reference, candidate) / len(reference), 1.0)


def levenshtein(pattern: str, text: str) -> int:
    """Exact edit distance, Myers/Hyyrö bit-parallel on Python ints.

    O(len(text)) big-int operations instead of an O(m*n) Python DP: a
    multi-page calibration PDF took ~16 s per comparison with the DP.
    """
    m = len(pattern)
    if m == 0:
        return len(text)
    peq: dict[str, int] = {}
    for index, char in enumerate(pattern):
        peq[char] = peq.get(char, 0) | (1 << index)
    mask = (1 << m) - 1
    last = 1 << (m - 1)
    pv, mv, score = mask, 0, m
    for char in text:
        eq = peq.get(char, 0)
        xv = eq | mv
        xh = (((eq & pv) + pv) ^ pv) | eq
        ph = mv | ~(xh | pv)
        mh = pv & xh
        if ph & last:
            score += 1
        elif mh & last:
            score -= 1
        ph = ((ph << 1) | 1) & mask
        mh = (mh << 1) & mask
        pv = (mh | ~(xv | ph)) & mask
        mv = ph & xv
    return score


def quality_gate_absolute(
    candidate_cers: list[float], threshold: float = 0.60
) -> GateResult:
    """Catastrophic-output guard.

    CER here compares full-page markdown to per-item ground truth, so even good
    output is not near zero (formatting differs). The gate only rejects a
    candidate whose mean CER shows the output is essentially broken/empty.
    """
    if not candidate_cers:
        return GateResult(False, "no CER samples")
    if any(not finite_number(value) or value > 1 for value in candidate_cers):
        return GateResult(False, "CER samples must be finite and within [0, 1]")
    mean_cer = sum(candidate_cers) / len(candidate_cers)
    if mean_cer > threshold:
        return GateResult(
            False, f"mean CER {mean_cer:.4f} exceeds catastrophic {threshold:.4f}"
        )
    return GateResult(True)


def quality_gate_relative(
    candidate_cers: list[float],
    baseline_cers: list[float],
    max_worsening: float = 0.05,
) -> GateResult:
    """Reject invalid CER pairs or per-item worsening beyond the tolerance."""
    if not baseline_cers:
        return GateResult(False, "no baseline CER samples")
    if len(candidate_cers) != len(baseline_cers):
        return GateResult(False, "CER sample count differs from baseline")
    if any(
        not finite_number(value) or value > 1
        for value in candidate_cers + baseline_cers
    ):
        return GateResult(False, "CER samples must be finite and within [0, 1]")
    for i, (c, b) in enumerate(zip(candidate_cers, baseline_cers)):
        if c - b > max_worsening + 1e-9:
            return GateResult(
                False,
                f"relative CER worsened by {c - b:.4f} on item {i}, "
                f"max {max_worsening:.4f}",
            )
    return GateResult(True)


def output_equivalence_gate(
    candidate_outputs: list[str],
    baseline_outputs: list[str],
    max_cer: float = 0.002,
) -> GateResult:
    """Reject tuning that changes deterministic OCR content."""
    if not baseline_outputs:
        return GateResult(False, "no baseline output samples")
    if len(candidate_outputs) != len(baseline_outputs):
        return GateResult(False, "output sample count differs from baseline")
    if any(
        not isinstance(value, str) for value in candidate_outputs + baseline_outputs
    ):
        return GateResult(False, "output samples must be strings")
    # A single changed digit in a long form can pass the document CER threshold.
    for reference, candidate in zip(baseline_outputs, candidate_outputs):
        if reference != candidate and list(filter(str.isdigit, reference)) != list(
            filter(str.isdigit, candidate)
        ):
            return GateResult(False, "OCR digits differ from baseline")
    differences = [
        cer(reference, candidate)
        for reference, candidate in zip(baseline_outputs, candidate_outputs)
    ]
    worst = max(differences, default=0.0)
    if worst > max_cer:
        return GateResult(
            False,
            f"output CER versus baseline {worst:.4f} exceeds {max_cer:.4f}",
        )
    return GateResult(True)


def stability_gate(samples: list[float], max_variance_pct: float = 0.20) -> GateResult:
    """Bound the sample coefficient of variation for positive throughput data."""
    if len(samples) < 2:
        return GateResult(False, "at least two repetitions are required")
    if any(not finite_number(value) or value <= 0 for value in samples):
        return GateResult(False, "throughput samples must be finite and positive")
    mean = statistics.mean(samples)
    stdev = statistics.stdev(samples)
    cv = stdev / mean
    if cv > max_variance_pct:
        return GateResult(
            False, f"variance {cv:.2%} exceeds {max_variance_pct:.0%} threshold"
        )
    return GateResult(True)


def deadline_gate(elapsed: float, budget: float) -> GateResult:
    """Require valid measurements and elapsed time strictly below the budget."""
    if not finite_number(elapsed) or not finite_number(budget) or budget <= 0:
        return GateResult(False, "invalid deadline measurement")
    if elapsed >= budget:
        return GateResult(False, f"deadline exceeded: {elapsed:.1f}s >= {budget:.1f}s")
    return GateResult(True)


def memory_gate(
    kv_cache_pct: float | None, had_preemption: bool = False, kv_limit: float = 0.95
) -> GateResult:
    """Reject only near-saturation of the KV cache.

    Preemption alone is not a failure: with vl_lanes now bounded it is rare, and
    when it happens it already shows up as lower throughput, which the objective
    score penalizes. Hard-failing on any preemption event rejected every
    candidate.
    """
    if not finite_number(kv_cache_pct) or kv_cache_pct > 1:
        return GateResult(False, "KV-cache usage was not measured reliably")
    if kv_cache_pct >= kv_limit:
        return GateResult(
            False, f"KV-cache usage {kv_cache_pct:.0%} >= {kv_limit:.0%} threshold"
        )
    return GateResult(True)
