"""layout_filter wraps the overlap filter PaddleX 3.8's pipeline really calls.

These tests need paddlex (PaddleOCR 3.8): they are skipped offline and run in
the ocr-api image (see docs/verification/paddleocr-vl-1.8/runtime.md). They pin
the patch point (both page-preparation paths of the PaddleOCR-VL pipeline call
the module's ``filter_overlap_boxes``) and the upstream behaviour the wrapper
corrects, with the two boxes PP-DocLayoutV4 returns for simple_table.
"""

import inspect

import pytest

pytest.importorskip("paddlex")

from paddlex.inference.pipelines.paddleocr_vl import (  # noqa: E402
    pipeline as paddle_pipeline,
)

from ocrserver import layout_filter  # noqa: E402

# calibration/simple_table.png on the GPU: a whole-page text box and the table.
TEXT = {
    "cls_id": 22,
    "label": "text",
    "score": 0.358,
    "coordinate": [1.0, 18.0, 798.0, 996.0],
    "quad": [[1.0, 18.0], [798.0, 26.0], [798.0, 996.0], [0.0, 991.0]],
}
TABLE = {
    "cls_id": 21,
    "label": "table",
    "score": 0.939,
    "coordinate": [27.0, 34.0, 703.0, 157.0],
    "quad": [[27.0, 34.0], [703.0, 34.0], [703.0, 157.0], [27.0, 157.0]],
}


def _unwrapped():
    current = paddle_pipeline.filter_overlap_boxes
    return getattr(current, "__wrapped__", current)


def test_both_page_paths_call_the_module_overlap_filter():
    cls = paddle_pipeline._PaddleOCRVLPipeline
    parallel = inspect.getsource(cls._paddleocr_vl_prepare_page_core)
    serial = inspect.getsource(cls._paddleocr_vl_filter_overlap_boxes)
    assert "filter_overlap_boxes(" in parallel
    assert "return filter_overlap_boxes(" in serial
    assert list(inspect.signature(_unwrapped()).parameters) == [
        "layout_det_res",
        "layout_shape_mode",
    ]


def test_paddle_drops_the_table_and_the_wrapped_filter_keeps_it(monkeypatch):
    original = _unwrapped()
    page = {"boxes": [dict(TEXT), dict(TABLE)]}
    assert [b["label"] for b in original(page, "auto")["boxes"]] == ["text"]

    monkeypatch.setattr(paddle_pipeline, "filter_overlap_boxes", original)
    layout_filter.install(paddle_pipeline)

    kept = paddle_pipeline.filter_overlap_boxes(page, "auto")["boxes"]
    assert [b["label"] for b in kept] == ["table"]
    assert [b["label"] for b in page["boxes"]] == ["text", "table"]
