"""Signs that the layout model or the reading model failed on a page.

Pure rules over what PaddleOCR-VL returns: no model, no I/O. They mark a page
whose layout boxes all scored low, and a table or list block that the reading
model looped on until its token cap, which PaddleX then cuts to a stub.

The reading-loop thresholds were measured on 13,860 Federal
Register pages parsed at 200 dpi (31 looping blocks, 66 healthy ones read
again, 1,198 healthy stored ones). That evidence, with the scripts that
reproduce each figure, is kept outside this repository in the 3S workspace:
``docs/benchmark-federal-register/ocr-diagnosis-2026-11-13/`` and its
``probe-2026-11-14/`` folder. ``LAYOUT_SCORE_MIN`` was measured again for
PP-DocLayoutV4 on OmniDocBench. That record is the gitignored
``docs/verification/paddleocr-vl-1.8/layout-scores.md``. They are constants,
not settings, until a second corpus disagrees with them. The separate
footnote check addresses overlapping boxes observed on a native PDF and
requires an independent reading before accepting a shorter table.
"""

from __future__ import annotations

import html
import re
import statistics
from collections import Counter
from collections.abc import Iterable, Sequence
from difflib import SequenceMatcher

INCOMPLETE_GENERATION = {"generation_truncated", "generation_unverified"}
_PARTIAL_CODES = INCOMPLETE_GENERATION | {
    "page_failed",
    "pages_unprocessed",
    "pages_truncated",
    "spotting_invalid_coordinates",
    "spotting_incomplete_coordinates",
}


def partial_ocr(codes: Iterable[str], *, failed_page: bool) -> bool:
    """Report known omissions independently of transport or archive success."""
    return failed_page or not _PARTIAL_CODES.isdisjoint(codes)


# Median score of the layout boxes under which a page loses text. Measured
# again for PP-DocLayoutV4 (PaddleOCR-VL 1.8) on the 146 OmniDocBench tuning
# pages read through the PDF path at 250 dpi: 0 of 134 healthy pages (text edit
# distance <= 0.1) fall below it (their lowest is 0.554). Under PP-DocLayoutV3
# the Federal Register pages gave 0.5 (0 of 101 below, lowest 0.58).
LAYOUT_SCORE_MIN = 0.55
# Running heads, folios and footers score high even on a page whose body does not.
MARGINAL_LABELS = frozenset({"number", "header", "footer"})

# The reading loops were all found on tables and on lists ("content" blocks).
SUSPECT_LABELS = frozenset({"table", "content"})
# Resolution the areas and the density below were measured at.
REFERENCE_DPI = 200
MIN_MEGAPIXELS = 0.25
# Characters of block content per megapixel: 0 of 1,198 healthy blocks are under.
MIN_DENSITY = 500.0
# Identical rows in a row, or rows at the end that copy earlier ones.
REPEATED_ROWS = 4
# PaddleX reads a crop at this many pixels at most; a smaller crop is sent as is.
READ_MAX_PIXELS = 1_003_520
# A second reading at this size leaves the loop in 29 of 31 cases.
REREAD_PIXELS = 2_007_040

_ROW = re.compile(r"<tr[^>]*>(.*?)</tr>", re.DOTALL)
_CELL = re.compile(r"<t[dh][^>]*>(.*?)</t[dh]>", re.DOTALL)
_TAG = re.compile(r"<[^>]+>")
# A structural comparison by cell index is safe only for a plain grid.
_PLAIN_GRID = re.compile(r"<table>(?:<tr>(?:<td>[^<]*</td>)+</tr>)+</table>")
# What PaddleX's cut leaves of a dot leader that never stopped: it removes the
# repeated unit five times over, so at most four leader characters stay after
# the label. A printed leader is longer, and a sentence ends without the space.
_CUT_LEADER = re.compile(r"[^\s.]\s+\.(?:\s?\.){0,3}\s*$")


def layout_score(boxes: Iterable[dict]) -> float | None:
    """Median score of a page's layout boxes, marginal labels left out.

    None when the page has no scored body box, so nothing can be said.
    """
    scores = [
        float(box["score"])
        for box in boxes
        if box.get("label") not in MARGINAL_LABELS
        and isinstance(box.get("score"), (int, float))
    ]
    return statistics.median(scores) if scores else None


def megapixels(bbox: Sequence[float], dpi: int | None = None) -> float:
    """Area of a block in megapixels of a 200 dpi page.

    ``dpi`` is the resolution the page was rendered at; an image input has
    none and its pixels are taken as they are.
    """
    if len(bbox) != 4:
        return 0.0
    area = max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1])
    if dpi:
        area *= (REFERENCE_DPI / dpi) ** 2
    return area / 1e6


def _rows(content: str) -> list[list[str]]:
    """Rows of cells: of an HTML table, else one cell for each text line."""
    if "<table" in content:
        return [
            [" ".join(html.unescape(_TAG.sub(" ", cell)).split()) for cell in cells]
            for cells in (_CELL.findall(row) for row in _ROW.findall(content))
        ]
    return [[line.strip()] for line in content.splitlines() if line.strip()]


def overlaps_footnote(
    bbox: Sequence[float],
    content: str,
    note_bbox: Sequence[float],
    note: str,
) -> bool:
    """Check whether a table's last row also appears as a separate note.

    A short table can capture the top of a footnote in its crop, even below
    the size threshold for reading loops. Only request a verification when
    the adjacent note crosses the lower edge and repeats the numeric text.
    """
    if len(bbox) != 4 or len(note_bbox) != 4:
        return False
    left, top, right, bottom = bbox
    x1, y1, x2, y2 = note_bbox
    if not (top < y1 < bottom < y2 and max(left, x1) < min(right, x2)):
        return False
    if not _PLAIN_GRID.fullmatch(content):
        return False
    rows = _rows(content)
    if len(rows) < 3 or len(rows[-1]) < 2:
        return False
    last = " ".join(rows[-1]).casefold()
    note = html.unescape(_TAG.sub(" ", note)).casefold()
    numbers = re.findall(r"\d+", last)
    if len(numbers) < 2 or numbers != re.findall(r"\d+", note):
        return False
    # A partially visible line can corrupt most words while retaining their
    # character order. The observed duplicate matched 76% of the note. Bound
    # the quadratic comparison and never use similarity to edit a cell.
    row_text, note_text = (
        " ".join(re.findall(r"[^\W_]+", value)) for value in (last, note)
    )
    if max(len(row_text), len(note_text)) > 512:
        return False
    if min(sum(c.isalpha() for c in s) for s in (row_text, note_text)) < 24:
        return False
    return SequenceMatcher(None, row_text, note_text, autojunk=False).ratio() >= 0.70


def needs_form_check(content: str) -> bool:
    """Spot a numbered form whose reread may have lost the input column.

    The line number is printed on both sides of the description. Seeing
    several distinct numbers at both edges, without any form controls, is
    a reason to check the crop, never a reason to synthesize blank cells.
    """
    if not _PLAIN_GRID.fullmatch(content):
        return False
    rows = _rows(content)
    if len({len(row) for row in rows}) != 1:
        return False
    if any(ch in "☐☑☒" for ch in html.unescape(content)):
        return False
    numbers = {
        row[0]
        for row in rows
        if len(row) >= 3 and row[0].isdecimal() and row[0] == row[-1]
    }
    return len(numbers) >= 2


def restores_form_fields(current: str, candidate: str) -> bool:
    """Accept only a blank trailing column and unchecked boxes over the same text."""
    if not _PLAIN_GRID.fullmatch(candidate):
        return False
    before, after = _rows(current), _rows(candidate)
    if len(before) != len(after) or "☐" not in html.unescape(candidate):
        return False
    for old, new in zip(before, after, strict=True):
        if len(new) != len(old) + 1 or new[-1]:
            return False
        for left, right in zip(old, new[:-1], strict=True):
            # HTML entities are already decoded by _rows. Retain punctuation,
            # signs, digit groups and any indication of a selected option.
            text = " ".join(right.replace("☐", " ").split())
            if left.replace("’", "'") != text.replace("’", "'"):
                return False
    return True


def _repeats(rows: list[list[str]]) -> bool:
    """Whole rows repeated the way a reading loop repeats them.

    A loop runs until the token cap, so its copies are consecutive or sit at
    the end of the text; the last row is ignored because the cap may cut it.
    """
    flat = [" | ".join(row) for row in rows]
    run, previous = 0, None
    for row in flat:
        run = run + 1 if row == previous and row.strip(" |") else 1
        if run >= REPEATED_ROWS:
            return True
        previous = row
    seen = Counter(flat[:-1])
    tail = 0
    for row in reversed(flat[:-1]):
        if seen[row] < 2 or not row.strip(" |"):
            break
        tail += 1
    return tail >= REPEATED_ROWS


def suspect_reason(
    label: str, bbox: Sequence[float], content: str, dpi: int | None = None
) -> str | None:
    """Why a block looks like a reading loop, or None.

    Only table and list blocks of 0.25 megapixels or more are judged.
    ``repeated_rows``: the loop's text is still there. ``cut_repetition``: the
    text ends where PaddleX cut a runaway dot leader. ``low_density``: so few
    characters for the block's size that most of it is missing.
    """
    size = megapixels(bbox, dpi)
    if label not in SUSPECT_LABELS or size < MIN_MEGAPIXELS:
        return None
    rows = _rows(content)
    if _repeats(rows):
        return "repeated_rows"
    cells = [cell for row in rows for cell in row if cell]
    if cells and _CUT_LEADER.search(cells[-1]):
        return "cut_repetition"
    if len(content) / size < MIN_DENSITY:
        return "low_density"
    return None


def reread_options(width: int, height: int) -> dict[str, int]:
    """Pixel bounds of the second reading of a crop: two megapixels.

    A crop within the reader's own limit is enlarged to that size, because
    sent again unchanged it is the same request and loops the same way.
    """
    options = {"max_pixels": REREAD_PIXELS}
    if width * height <= READ_MAX_PIXELS:
        options = {"min_pixels": REREAD_PIXELS, **options}
    return options


def keeps_reread(
    reason: str,
    first: str,
    second: str,
    label: str,
    bbox: Sequence[float],
    dpi: int | None = None,
) -> bool:
    """Whether a second reading replaces the first.

    It must leave every rule silent and say more than the first reading. The
    length is not compared after ``repeated_rows``: there the first reading is
    long because of the loop.
    """
    if suspect_reason(label, bbox, second, dpi) is not None:
        return False
    if reason == "footnote_overlap":
        # Never remove a row ourselves. An isolated reading must reproduce
        # every other cell and its structure with just the final row absent.
        return (
            label == "table"
            and _PLAIN_GRID.fullmatch(first) is not None
            and _PLAIN_GRID.fullmatch(second) is not None
            and first.rpartition("<tr>")[0] == second.removesuffix("</table>")
        )
    return reason == "repeated_rows" or len(second) > len(first)
