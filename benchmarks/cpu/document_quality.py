"""Content-free comparisons of aligned OCR table cells in CPU trials."""

from collections import Counter
import re
import unicodedata

from ocrserver.autotune.gates import levenshtein

_NUMBER = re.compile(r"[+-]?[0-9]+(?:[.,][0-9]+)*%?")


def _normalize(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def _grid(rows: list[list[str]]) -> list[list[str]]:
    if any(not isinstance(row, (list, tuple)) or not row for row in rows):
        raise ValueError("Expected rows of cells")
    cells = [[_normalize(value) for value in row] for row in rows]
    if not any(any(row) for row in cells):
        raise ValueError("Missing table content")
    return cells


def _digits(numbers: list[str]) -> list[str]:
    return [re.sub("[^0-9]", "", n) for n in numbers]


def compare_cells(
    baseline: list[list[str]],
    candidate: list[list[str]],
    expected_numbers: list[str],
) -> dict:
    """Compare pre-extracted grids without inferring currency or decimal locale.

    Positions are zero-based. Numeric overlap counts occurrences, not field
    assignments. Only supply grids with matching cell spans for positional use.
    """
    before, after = _grid(baseline), _grid(candidate)
    expected = Counter(_normalize(value) for value in expected_numbers)
    if not all(_NUMBER.fullmatch(value) for value in expected):
        raise ValueError("Expected numeric references")

    def hits(grid):
        found = Counter(
            n for row in grid for cell in row for n in _NUMBER.findall(cell)
        )
        return (expected & found).total()

    aligned = list(map(len, before)) == list(map(len, after))
    report = dict(
        expected=expected.total(),
        matched=[hits(before), hits(after)],
        shape_matches=aligned,
        changes=None,
    )
    if not aligned:
        return report
    changes = []
    for i, (left, right) in enumerate(zip(before, after, strict=True)):
        for j, (a, b) in enumerate(zip(left, right, strict=True)):
            if a == b:
                continue
            old, new = _NUMBER.findall(a), _NUMBER.findall(b)
            changes.append(
                dict(
                    row=i,
                    column=j,
                    edits=levenshtein(a, b),
                    numbers_changed=old != new,
                    digits_changed=_digits(old) != _digits(new),
                )
            )
    report["changes"] = changes
    return report
