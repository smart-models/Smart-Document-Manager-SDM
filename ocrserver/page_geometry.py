"""Reproduce the first reading's crop of a block for its second reading.

PaddleOCR-VL 1.8 crops every layout region with PaddleX's ``CropByBoxes``:
with PP-DocLayoutV4 it whitens the pixels outside the region's quadrilateral
(``layout_shape_mode="auto"``) and, when page rectification was requested,
applies the page plan ``plan_page_correction`` chose from the layout model's
``warp_params`` (a homography or a bare quarter turn, or nothing at low
confidence or on non-finite estimates). A suspect block read a second time
(``PipelineBackend._second_look``) must see the same region with the same
orientation, or it could read a still-skewed table sideways or include a
neighbouring row.

This is the only module that imports those PaddleX helpers. They are internal
to PaddleX 3.8, so the import is lazy (the API runs without paddlex in tests)
and ``tests/test_page_geometry.py`` pins their signatures inside the image.
"""

from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np

from ocrserver.schemas import Block

# The region shape PaddleOCRVL crops by (its default; SDM never sets it).
# plan_page_correction is called with PaddleX's default thresholds, equal to
# the PaddleOCR-VL-1.8 pipeline config (layout_deform_conf_thresh 0.9,
# min_roll/min_shear/min_keystone 2 degrees), which SDM never overrides either.
LAYOUT_SHAPE_MODE = "auto"

logger = logging.getLogger(__name__)
# Whether the degraded fallback (paddlex present, CropByBoxes missing) was
# already reported: once per process is enough to be seen.
_warned = False


def _box_info(page: np.ndarray, block: Block) -> dict[str, Any]:
    """The PaddleX box entry for ``block``, clamped to the page.

    A four-point ``polygon`` is PP-DocLayoutV4's quadrilateral (``quad``); a
    longer outline is a mask contour (``polygon_points``). Coordinates outside
    the page are clamped so the crop never wraps around a NumPy edge.
    """
    height, width = page.shape[:2]
    x1, y1, x2, y2 = block.bbox[:4]
    box = [
        min(max(x1, 0.0), width),
        min(max(y1, 0.0), height),
        min(max(x2, 0.0), width),
        min(max(y2, 0.0), height),
    ]
    info: dict[str, Any] = {"cls_id": 0, "coordinate": box, "label": block.type}
    if block.polygon and len(block.polygon) >= 3:
        key = "quad" if len(block.polygon) == 4 else "polygon_points"
        info[key] = [[float(x), float(y)] for x, y in block.polygon]
    return info


def _page_correction(page: np.ndarray, geometry: dict | None) -> Any:
    """PaddleX's page plan for this page, or ``None`` for plain crops.

    ``null`` warp estimates (non-finite in Paddle's output) become NaN again,
    so ``plan_page_correction`` makes the same "keep the plain crops" decision
    it made during the first reading.
    """
    if not geometry or not geometry.get("rectify_requested"):
        return None
    warp = geometry.get("warp_params")
    if not warp:
        return None
    from paddlex.inference.pipelines.components.common.page_rectify import (
        plan_page_correction,
    )

    values = [math.nan if value is None else float(value) for value in warp]
    return plan_page_correction(page.shape, values)


def region_crop(page: np.ndarray, block: Block, geometry: dict | None) -> np.ndarray:
    """The crop of ``block`` exactly as the first reading cut it from ``page``.

    ``page`` is the BGR array the layout model received; ``geometry`` is the
    page's ``geometry`` dict (``rectify_requested``, ``warp_params``) or
    ``None``. An empty region yields an empty array, which the caller skips.

    Without paddlex (only the offline test environment; the pipeline itself
    cannot run without it) this returns the plain clamped ``bbox`` crop. If
    paddlex is installed but ``CropByBoxes`` cannot be imported (a PaddleX
    upgrade moved it), it returns the same plain crop and warns once: second
    readings then no longer match the first reading's crop.
    """
    info = _box_info(page, block)
    x1, y1, x2, y2 = (int(value) for value in info["coordinate"])
    if x2 <= x1 or y2 <= y1:
        return np.empty((0, 0, 3), dtype=page.dtype)
    try:
        from paddlex.inference.pipelines.components import CropByBoxes
    except ImportError as exc:
        # Only the paddlex package itself missing is the offline case; a
        # missing paddlex submodule means PaddleX moved the cropper.
        absent = isinstance(exc, ModuleNotFoundError) and exc.name == "paddlex"
        global _warned
        if not absent and not _warned:
            _warned = True
            logger.warning(
                "PaddleX CropByBoxes is unavailable (%s); second readings use "
                "a plain bbox crop instead of the first reading's crop",
                exc,
            )
        return np.ascontiguousarray(page[y1:y2, x1:x2])
    correction = _page_correction(page, geometry)
    kwargs = {}
    if correction is not None:
        kwargs = {
            "page_homography": correction.homography,
            "rot90_k": correction.rot90_k,
        }
    [crop] = CropByBoxes()(page, [info], LAYOUT_SHAPE_MODE, **kwargs)
    return np.ascontiguousarray(crop["img"])
