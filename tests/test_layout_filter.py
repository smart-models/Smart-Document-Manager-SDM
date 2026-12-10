"""A weaker non-framing box never takes a confident table's place.

PaddleOCR-VL 1.8 drops the smaller of two heavily overlapping layout boxes. On
the calibration page simple_table, PP-DocLayoutV4 adds a whole-page text box
(score 0.347 on CPU, 0.358 on GPU) around the table (0.938): the table was
dropped and its rows read twice inside the text. ``layout_filter`` removes such
a holder before Paddle's overlap filter runs. These tests use plain box dicts
and a stand-in for the PaddleX module; tests/test_layout_filter_paddlex.py runs
the real PaddleX filter inside the ocr-api image.
"""

from types import SimpleNamespace

from ocrserver import layout_filter
from ocrserver.layout_filter import drop_weaker_table_holders


def box(label, score, coordinate):
    return {"label": label, "score": score, "coordinate": coordinate}


# The two boxes PP-DocLayoutV4 returns for calibration/simple_table.png (GPU).
WHOLE_PAGE_TEXT = box("text", 0.358, [1, 18, 798, 996])
TABLE = box("table", 0.939, [27, 34, 703, 157])


def test_whole_page_text_box_holding_a_confident_table_is_dropped():
    assert drop_weaker_table_holders([WHOLE_PAGE_TEXT, TABLE]) == [TABLE]


def test_text_box_scored_above_the_table_stays():
    strong_text = box("text", 0.95, [1, 18, 798, 996])
    assert drop_weaker_table_holders([strong_text, TABLE]) == [strong_text, TABLE]


def test_framing_boxes_holding_a_table_stay():
    # An image or chart may frame a table, and a table may hold a nested
    # table: those cases stay with Paddle's own overlap rules.
    framing = [
        box(label, 0.4, [1, 18, 798, 996])
        for label in ("image", "chart", "table", "seal", "header_image")
    ]
    assert drop_weaker_table_holders([*framing, TABLE]) == [*framing, TABLE]


def test_box_holding_less_than_ninety_percent_of_a_table_stays():
    # Covers the table's left 80%: an overlap, not a holder.
    partial = box("text", 0.3, [0, 0, 568, 400])
    assert drop_weaker_table_holders([partial, TABLE]) == [partial, TABLE]


def test_boxes_without_a_table_are_returned_unchanged():
    boxes = [
        box("text", 0.31, [0, 0, 10, 10]),
        box("paragraph_title", 0.9, [0, 0, 5, 5]),
    ]
    assert drop_weaker_table_holders(boxes) == boxes


def _paddle_module():
    """A stand-in for paddlex...paddleocr_vl.pipeline recording what it filters."""
    seen = []

    def filter_overlap_boxes(layout_det_res, layout_shape_mode):
        seen.append((list(layout_det_res["boxes"]), layout_shape_mode))
        return {"boxes": list(layout_det_res["boxes"])}

    return SimpleNamespace(filter_overlap_boxes=filter_overlap_boxes), seen


def test_installed_filter_hands_paddle_the_boxes_without_the_weaker_holder():
    module, seen = _paddle_module()
    layout_filter.install(module)
    page = {"boxes": [WHOLE_PAGE_TEXT, TABLE], "input_path": None}

    filtered = module.filter_overlap_boxes(page, "auto")

    assert seen == [([TABLE], "auto")]
    assert filtered == {"boxes": [TABLE]}
    # The page's own layout result keeps every detected box.
    assert page["boxes"] == [WHOLE_PAGE_TEXT, TABLE]


def test_install_wraps_paddle_only_once():
    module, seen = _paddle_module()
    layout_filter.install(module)
    installed = module.filter_overlap_boxes
    layout_filter.install(module)
    assert module.filter_overlap_boxes is installed
    module.filter_overlap_boxes({"boxes": [WHOLE_PAGE_TEXT, TABLE]}, "auto")
    assert len(seen) == 1


def test_a_table_without_area_holds_nothing_and_drops_nothing():
    # A degenerate table (zero width) must not make every weaker box its holder.
    flat_table = box("table", 0.9, [300, 500, 300, 560])
    far_text = box("text", 0.5, [0, 0, 100, 40])
    assert drop_weaker_table_holders([far_text, flat_table]) == [far_text, flat_table]
