"""The second reading crops a block exactly as PaddleX's first reading did.

These tests need paddlex (PaddleOCR 3.8): they are skipped offline and run in
the ocr-api image (see docs/verification/paddleocr-vl-1.8/runtime.md). The
oracle is PaddleX's own CropByBoxes with the plan plan_page_correction picks,
so region_crop is held to the first reading pixel for pixel, including the
pixels outside the quadrilateral that Paddle whitens even without rectifying.
"""

import inspect
import math

import numpy as np
import pytest

pytest.importorskip("paddlex")

from paddlex.inference.pipelines.components import CropByBoxes  # noqa: E402
from paddlex.inference.pipelines.components.common.page_rectify import (  # noqa: E402
    plan_page_correction,
)

from ocrserver.page_geometry import region_crop  # noqa: E402
from ocrserver.schemas import Block  # noqa: E402

TABLE_INK = (50, 50, 50)
ROW_INK = (0, 0, 200)


def _rotated_quad(cx, cy, w, h, degrees):
    """Corners of a w x h rectangle centred on (cx, cy), rotated by degrees."""
    angle = math.radians(degrees)
    cos, sin = math.cos(angle), math.sin(angle)
    corners = [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)]
    return [[cx + x * cos - y * sin, cy + x * sin + y * cos] for x, y in corners]


def _page_with_tilted_table():
    """A white page: a table tilted 8 degrees and, 6 px below it, another row."""
    import cv2

    page = np.full((400, 600, 3), 255, dtype=np.uint8)
    quad = _rotated_quad(300, 180, 360, 120, 8)
    cv2.fillPoly(page, [np.array(quad, dtype=np.int32)], TABLE_INK)
    row = _rotated_quad(300, 180 + 60 + 6 + 10, 360, 20, 8)
    cv2.fillPoly(page, [np.array(row, dtype=np.int32)], ROW_INK)
    xs, ys = [x for x, _ in quad], [y for _, y in quad]
    block = Block(
        type="table",
        bbox=[min(xs), min(ys), max(xs), max(ys)],
        content="",
        order=0,
        polygon=quad,
    )
    return page, block


def _paddle_crop(page, block, geometry):
    """The crop PaddleX's first reading produces for this block and page."""
    correction = None
    if geometry and geometry["rectify_requested"] and geometry["warp_params"]:
        warp = [math.nan if v is None else v for v in geometry["warp_params"]]
        correction = plan_page_correction(page.shape, warp)
    kwargs = {}
    if correction is not None:
        kwargs = {
            "page_homography": correction.homography,
            "rot90_k": correction.rot90_k,
        }
    h, w = page.shape[:2]
    x1, y1, x2, y2 = block.bbox
    box = [max(0, x1), max(0, y1), min(w, x2), min(h, y2)]
    info = {"cls_id": 0, "coordinate": box, "label": block.type, "quad": block.polygon}
    return CropByBoxes()(page, [info], "auto", **kwargs)[0]["img"]


CASES = {
    "quarter_turn_axis_aligned_quad": [90.0, 0.95, 0.0, 0.0, 0.0],
    "low_confidence_tilted_quad": [8.0, 0.899, 0.0, 0.0, 0.0],
    "homography_tilted_quad": [8.0, 0.97, 0.0, 0.0, 0.0],
    "non_finite_params": [None, 0.97, None, 0.0, 0.0],
}


@pytest.mark.parametrize("case", [*CASES, "rectify_not_requested"])
def test_region_crop_matches_paddle_first_reading_crop(case):
    page, block = _page_with_tilted_table()
    if case == "quarter_turn_axis_aligned_quad":
        block = Block(
            type="table",
            bbox=[100, 80, 500, 300],
            content="",
            order=0,
            polygon=[[100, 80], [500, 80], [500, 300], [100, 300]],
        )
    geometry = (
        None
        if case == "rectify_not_requested"
        else {"rectify_requested": True, "warp_params": CASES[case]}
    )
    assert np.array_equal(
        region_crop(page, block, geometry), _paddle_crop(page, block, geometry)
    )


def test_quarter_turn_rotates_the_crop():
    page, _ = _page_with_tilted_table()
    block = Block(
        type="table",
        bbox=[100, 80, 500, 300],
        content="",
        order=0,
        polygon=[[100, 80], [500, 80], [500, 300], [100, 300]],
    )
    geometry = {
        "rectify_requested": True,
        "warp_params": CASES["quarter_turn_axis_aligned_quad"],
    }
    assert region_crop(page, block, geometry).shape[:2] == (400, 220)


def test_tilted_table_crop_excludes_the_neighbouring_row():
    page, block = _page_with_tilted_table()
    geometry = {
        "rectify_requested": True,
        "warp_params": CASES["homography_tilted_quad"],
    }
    crop = region_crop(page, block, geometry)
    assert crop.size
    assert not np.all(crop == ROW_INK, axis=-1).any()


def test_crop_is_clamped_to_the_page():
    page, _ = _page_with_tilted_table()
    block = Block(
        type="text",
        bbox=[-40, -20, 900, 700],
        content="",
        order=0,
        polygon=[[-40, -20], [900, -20], [900, 700], [-40, 700]],
    )
    crop = region_crop(page, block, None)
    assert crop.shape[:2] == page.shape[:2]


def test_paddlex_rectify_helpers_keep_their_expected_signature():
    assert list(inspect.signature(plan_page_correction).parameters) == [
        "shape",
        "warp_params",
        "conf_thresh",
        "min_roll",
        "min_shear",
        "min_keystone",
    ]
    params = inspect.signature(CropByBoxes.__call__).parameters
    assert {"img", "boxes", "layout_shape_mode", "page_homography", "rot90_k"} <= set(
        params
    )


def test_the_pipeline_crops_with_cropbyboxes_in_the_shape_mode_sdm_replays():
    from pathlib import Path

    import paddlex
    import yaml
    from paddlex.inference.pipelines.paddleocr_vl import pipeline as paddle_pipeline

    from ocrserver.page_geometry import LAYOUT_SHAPE_MODE

    source = inspect.getsource(paddle_pipeline._PaddleOCRVLPipeline)
    assert "self.crop_by_boxes = CropByBoxes()" in source
    predict = inspect.signature(paddle_pipeline._PaddleOCRVLPipeline.predict)
    assert predict.parameters["layout_shape_mode"].default == LAYOUT_SHAPE_MODE

    # region_crop calls plan_page_correction with its defaults: they must still
    # be the thresholds the PaddleOCR-VL-1.8 pipeline config applies.
    config = yaml.safe_load(
        (
            Path(paddlex.__file__).parent / "configs/pipelines/PaddleOCR-VL-1.8.yaml"
        ).read_text(encoding="utf-8")
    )
    defaults = inspect.signature(plan_page_correction).parameters
    for key, parameter in (
        ("layout_deform_conf_thresh", "conf_thresh"),
        ("layout_deform_min_roll", "min_roll"),
        ("layout_deform_min_shear", "min_shear"),
        ("layout_deform_min_keystone", "min_keystone"),
    ):
        assert config[key] == defaults[parameter].default, key
