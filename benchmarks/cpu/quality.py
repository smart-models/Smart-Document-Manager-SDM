"""Content-free diagnostic scores for the single-element development corpus."""

import math
import re
from decimal import Decimal

from ocrserver.autotune.gates import levenshtein
from ocrserver.element_ocr import (
    SPOTTING_UPSCALE_THRESHOLD,
    parse_spotting_for_image,
    spotting_text,
    strip_text_markers,
)


def repeated_suffix(text: str, finish_reason: str) -> bool:
    """Flag a saturated single-character tail without modifying the answer."""
    return (
        finish_reason == "length" and len(text) >= 2048 and len(set(text[-2048:])) == 1
    )


def _formula(text):
    text = text.strip()
    for left, right in (("$$", "$$"), (r"\[", r"\]"), (r"\(", r"\)"), ("$", "$")):
        if text.startswith(left) and text.endswith(right):
            text = text[len(left) : -len(right)]
            break
    return re.findall(r"\\[a-zA-Z]+|\S", text)


def _value(cell):
    number = re.fullmatch(
        r"([<>]=?)?\s*([+-]?\d+(?:\.\d+)?)\s*(?:%|[a-zA-Z]+)?", cell.strip()
    )
    return (number[1], Decimal(number[2])) if number else None


def _chart(text, reference):
    rows = [
        [s.strip() for s in line.strip("| ").split("|")] for line in text.splitlines()
    ]
    expected = reference["table"]
    matches = total = 0
    for label, *values in expected[1:]:
        candidates = list({tuple(row) for row in rows[1:] if row[0] == label})
        for j, value in enumerate(values, 1):
            total += 1
            if len(candidates) != 1 or len(candidates[0]) <= j:
                continue
            if len(values) > 1 and (len(rows[0]) <= j or rows[0][j] != expected[0][j]):
                continue
            actual = _value(candidates[0][j])
            matches += actual is not None and actual == _value(str(value))
    return dict(matches=matches, total=total)


def _original_box(text, size, prepared_size):
    if prepared_size is None:
        scale = 2 if max(size) < SPOTTING_UPSCALE_THRESHOLD else 1
        prepared_size = (size[0] * scale, size[1] * scale)
    boxes, incomplete, invalid = parse_spotting_for_image(text, prepared_size)
    if incomplete or invalid or len(boxes) != 1:
        return None
    width, height = (1000, 1000) if "<|LOC_" in text else prepared_size
    a, b, c, d = boxes[0]
    return (
        a * size[0] / width,
        b * size[1] / height,
        c * size[0] / width,
        d * size[1] / height,
    )


def score_spotting(text, reference, *, size, prepared_size=None, padding=None):
    """Score one region on the upright image, using the sent PNG for legacy pixels."""
    text = strip_text_markers(text)
    dx, dy = padding or (0, 0)
    w, h = size
    box = _original_box(text, (w + 2 * dx, h + 2 * dy), prepared_size)
    if box is None:
        return dict(matches=False, invalid=True, iou=0.0)
    xs, ys = zip(*reference["quad_px"], strict=True)
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    a, b, c, d = (
        max(0, box[0] - dx),
        max(0, box[1] - dy),
        min(w, box[2] - dx),
        min(h, box[3] - dy),
    )
    if c <= a or d <= b:
        return dict(matches=False, invalid=True, iou=0.0)
    overlap = max(0, min(c, x1) - max(a, x0)) * max(0, min(d, y1) - max(b, y0))
    union = (c - a) * (d - b) + (x1 - x0) * (y1 - y0) - overlap
    iou = overlap / union if union else 0
    return dict(
        matches=spotting_text(text) == reference["text"] and iou >= 0.5,
        invalid=False,
        iou=iou,
    )


def valid_teds(score):
    """TEDS is a normalized similarity, including both endpoints."""
    return type(score) in (float, int) and 0 <= score <= 1


def score_element(task, text, reference, *, size=None, table_score=None):
    """Apply identical criteria to the candidate and stored GPU response."""
    if task == "spotting" and size:
        return score_spotting(text, reference, size=size)
    cleaned = strip_text_markers(text).strip()
    if task in ("ocr", "seal"):
        truth = reference["text"].strip()
        if not truth:
            raise ValueError("Empty text reference")
        return dict(errors=levenshtein(truth, cleaned), characters=len(truth))
    if task == "formula":
        return dict(matches=_formula(cleaned) == _formula(reference["latex"]))
    if task == "chart":
        return _chart(cleaned, reference)
    if task == "table" and table_score:
        score = table_score(cleaned, reference["html"])
        if not valid_teds(score):
            raise ValueError("Invalid TEDS")
        return dict(teds=score)
    raise ValueError("Missing task or required evaluator input")


def compare_task(task, expected, rows, *, timeout):
    """Report a paired diagnostic only for a complete fixed roster of crops."""
    names = set(expected)
    if not names or task not in {
        "ocr",
        "seal",
        "spotting",
        "chart",
        "formula",
        "table",
    }:
        raise ValueError("Missing or unknown task cohort")
    observed = set()
    valid = []
    for row in rows:
        key = row["name"]
        if row["task"] != task or key in observed or key not in names:
            raise ValueError("Unknown or duplicate crop")
        observed.add(key)
        seconds = row.get("inference_seconds")
        if (
            row["event"] == "result"
            and row.get("generation_complete") is True
            and row.get("nonempty") is True
            and type(seconds) in (float, int)
            and math.isfinite(seconds)
            and 0 < seconds <= timeout
            and row.get("reasons") == {"element:0:1:0": "stop"}
        ):
            valid.append(row)
    result = dict(
        total=len(names),
        valid=len(valid),
        complete=len(valid) == len(names),
        excluded=sorted(names - {r["name"] for r in valid}),
        candidate=None,
        reference=None,
        within_tolerance=False,
    )
    if not result["complete"]:
        return result

    def aggregate(key):
        scores = [row[key] for row in valid]
        if task in ("ocr", "seal"):
            return sum(s["errors"] / s["characters"] for s in scores) / len(scores)
        if task == "table":
            if not all(valid_teds(s.get("teds")) for s in scores):
                raise ValueError("Invalid TEDS")
            return sum(s["teds"] for s in scores) / len(scores)
        return sum(s["matches"] for s in scores)

    cpu = aggregate("score")
    gpu = aggregate("base")
    if task in ("ocr", "seal"):
        ok = cpu <= gpu + 0.005
    elif task == "table":
        ok = cpu >= gpu - 0.01
    else:
        ok = cpu >= gpu
    for row in valid:
        if row["score"].get("residual_marker"):
            ok = False
        if task == "spotting" and row["score"]["invalid"]:
            ok = False
    result.update(candidate=cpu, reference=gpu, within_tolerance=ok)
    return result
