"""Structural validation independent of OCR quality and generation status."""

from benchmark import page_counts


def complete_parse(status: int, payload: dict, expected: int) -> bool:
    """Check structure only against the page count of the original PDF."""
    if status != 200 or not page_counts(payload, expected)[1]:
        return False
    warnings = payload.get("warnings", [])
    blocked = {"page_failed", "pages_truncated", "pages_unprocessed"}
    return (
        isinstance(warnings, list)
        and all(
            isinstance(w, dict)
            and isinstance(w.get("code"), str)
            and w["code"] not in blocked
            for w in warnings
        )
        and all(
            p.get("error") is None and isinstance(p.get("blocks"), list)
            for p in payload["pages"]
        )
    )
