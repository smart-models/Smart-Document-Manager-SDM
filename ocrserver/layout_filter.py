"""Keep a confident table that a weaker text box would otherwise replace.

PaddleOCR-VL 1.8 runs PP-DocLayoutV4 with a 0.3 score threshold, then drops the
smaller of two layout boxes that overlap by more than 70% (PaddleX
``filter_boxes``, reached through ``paddleocr_vl.pipeline.filter_overlap_boxes``).
Scores play no part there. On a sparse page PP-DocLayoutV4 can add a low-scored
text box over nearly the whole page around a confident table: the table is the
smaller box, so it is dropped and its rows are read twice inside the text
(calibration ``simple_table``: text 0.347 on CPU and 0.358 on GPU over a table
at 0.938; CER 0 -> 0.722).

``drop_weaker_table_holders`` removes such a holder before Paddle's filter runs:
a box that is not itself a framing region (table, image, chart, seal, header or
footer image), holds 90% or more of a table and scores below that table. On the
GPU, over 1,418 OmniDocBench holdout pages, 152 tuning pages, 50 Real5 images
and 88 native PDF pages, the rule changed no page but ``simple_table``
(``docs/verification/paddleocr-vl-1.8/layout-holder.md``, gitignored). Raising
the text threshold instead also removed small real text boxes, and PaddleX's
``small`` merge mode for tables replaced confident tables by their inner
fragments.

This is the only module that touches that PaddleX internal. ``install`` wraps it
once per process; ``tests/test_layout_filter_paddlex.py`` pins the patch point
and the upstream behaviour inside the ocr-api image.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Sequence
from types import ModuleType
from typing import Any

# The PaddleX module whose ``filter_overlap_boxes`` both page-preparation paths
# of the PaddleOCR-VL pipeline call (the parallel and the serial one).
PADDLE_PIPELINE_MODULE = "paddlex.inference.pipelines.paddleocr_vl.pipeline"

# Regions that legitimately frame a table: a table in a figure or a chart, a
# nested table. Those overlaps stay with Paddle's own rules.
FRAMING_LABELS = frozenset(
    {"table", "image", "chart", "seal", "header_image", "footer_image"}
)

# Share of a table's rectangle a box must cover to hold it.
HELD_SHARE = 0.9

_MARK = "_sdm_drops_weaker_table_holders"


def _area(rect: Sequence[float]) -> float:
    return max(0.0, rect[2] - rect[0]) * max(0.0, rect[3] - rect[1])


def _intersection(a: Sequence[float], b: Sequence[float]) -> float:
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    return max(0.0, width) * max(0.0, height)


def _holds_a_stronger_table(candidate: dict, tables: list[dict]) -> bool:
    """Whether ``candidate`` covers 90% of a table that outscores it."""
    rect = candidate["coordinate"]
    return any(
        float(candidate["score"]) < float(table["score"])
        and _intersection(rect, table["coordinate"])
        >= HELD_SHARE * _area(table["coordinate"])
        for table in tables
    )


def drop_weaker_table_holders(boxes: list[dict]) -> list[dict]:
    """Layout boxes without the non-framing boxes that hold a stronger table.

    ``boxes`` are PaddleX layout boxes (``label``, ``score``, ``coordinate`` as
    ``[x1, y1, x2, y2]``). The order of the kept boxes is unchanged.
    """
    # A table without area (a degenerate box) holds nothing: 90% of zero would
    # make every weaker box, however far, its holder.
    tables = [
        candidate
        for candidate in boxes
        if candidate["label"] == "table" and _area(candidate["coordinate"]) > 0
    ]
    if not tables:
        return boxes
    return [
        candidate
        for candidate in boxes
        if candidate["label"] in FRAMING_LABELS
        or not _holds_a_stronger_table(candidate, tables)
    ]


def _keeping_stronger_tables(original: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap Paddle's ``filter_overlap_boxes(layout_det_res, layout_shape_mode)``.

    Paddle filters a deep copy; the page's own ``layout_det_res`` keeps every
    detected box (SDM's layout score reads it), so the holder is left out only
    for the duration of the call.
    """

    def filter_overlap_boxes(layout_det_res: Any, layout_shape_mode: str) -> Any:
        boxes = layout_det_res["boxes"]
        kept = drop_weaker_table_holders(boxes)
        if len(kept) == len(boxes):
            return original(layout_det_res, layout_shape_mode)
        layout_det_res["boxes"] = kept
        try:
            return original(layout_det_res, layout_shape_mode)
        finally:
            layout_det_res["boxes"] = boxes

    setattr(filter_overlap_boxes, _MARK, True)
    filter_overlap_boxes.__wrapped__ = original  # type: ignore[attr-defined]
    return filter_overlap_boxes


def install(module: ModuleType | Any | None = None) -> None:
    """Wrap the PaddleOCR-VL pipeline's overlap filter, once per process.

    ``module`` defaults to the PaddleX pipeline module; tests pass a stand-in.
    """
    if module is None:
        module = importlib.import_module(PADDLE_PIPELINE_MODULE)
    if getattr(module.filter_overlap_boxes, _MARK, False):
        return
    module.filter_overlap_boxes = _keeping_stronger_tables(module.filter_overlap_boxes)
