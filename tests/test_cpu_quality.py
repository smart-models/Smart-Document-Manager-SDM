"""Diagnostic scores for paired CPU and GPU recognition on development crops."""

from pathlib import Path

import pytest

from benchmarks.cpu.quality import score_element


def test_spotting_skill_example_maps_padded_regions_to_source_pixels():
    from benchmarks.cpu.quality import score_spotting

    skill = Path(__file__).parents[1] / "ocr-skill/smart-document-manager"
    reference = (skill / "references/reference.md").read_text(encoding="utf-8")
    assert "spotting_padding" in reference
    assert "x / units * (width + 2 * pad_x) - pad_x" in reference
    assert "x = 420 on a 1680 px PNG maps to 127 px" in reference
    score = score_spotting(
        "A[[420,308,1680,616]]",
        dict(text="A", quad_px=[[127, 201], [1696, 201], [1696, 727], [127, 727]]),
        size=(1696, 928),
        prepared_size=(1680, 924),
        padding=(594, 325),
    )
    assert score["iou"] == 1


def test_spotting_padding_maps_both_coordinate_systems():
    from benchmarks.cpu.quality import score_spotting

    ref = dict(text="A", quad_px=[[0, 0], [600, 0], [600, 300], [0, 300]])
    loc = "A" + "".join(
        f"<|LOC_{i}|>" for i in [200, 200, 800, 200, 800, 800, 200, 800]
    )
    for text in (loc, "A[[100,40,400,160]]"):
        assert (
            score_spotting(
                text, ref, size=(600, 300), prepared_size=(500, 200), padding=(200, 100)
            )["iou"]
            == 1
        )


def test_seal_distance_preserves_insertion_errors_above_one():
    row = score_element("seal", "abcd", {"text": "a"})
    assert row["errors"] == 3 and row["characters"] == 1
    assert score_element("ocr", "a", {"text": "a"})["errors"] == 0


def test_formula_removes_wrappers_but_preserves_math_symbols():
    ref = {"latex": "$$x + y$$"}
    assert score_element("formula", r"\[ x+y \]", ref)["matches"]
    assert not score_element("formula", "x-y", ref)["matches"]


def test_chart_associates_values_with_labels_and_no_double_counting():
    ref = {"table": [["Label", "Value"], ["A", "1.5"], ["B", "2"]]}
    assert score_element("chart", "X|Y\nB|2%\nA|1.50\nA|1.50", ref)["matches"] == 2
    assert score_element("chart", "X|Y\nB|1.5\nA|2", ref)["matches"] == 0


@pytest.mark.parametrize(
    "value, matches",
    [("< 0.010%", 1), ("0.01%", 0), (">0.01%", 0), ("<0.02%", 0), ("<=0.01%", 0)],
)
def test_chart_preserves_the_comparison_operator(value, matches):
    ref = {"table": [["Label", "Value"], ["A", "<0.01"]]}
    score = score_element("chart", f"X|Y\nA|{value}", ref)
    assert score == {"matches": matches, "total": 1}


def test_spotting_converts_from_local_pixels_and_requires_text_and_iou():
    ref = {"text": "x", "quad_px": [[0, 0], [20, 0], [20, 10], [0, 10]]}
    box = "".join(f"<|LOC_{i}|>" for i in [0, 0, 500, 0, 500, 500, 0, 500])
    for text, size, matches in [
        ("x", (40, 20), True),
        ("z", (40, 20), False),
        ("x", (20, 10), False),
    ]:
        score = score_element("spotting", text + box, ref, size=size)
        assert score["matches"] is matches
    assert score_element("spotting", "x" + box[:-10], ref, size=(40, 20))["invalid"]
    assert score_element("spotting", "x" + box + box, ref, size=(40, 20))["invalid"]


def test_table_scorer_requires_an_evaluator_and_does_not_log_text():
    ref = {"html": "<table/>"}
    with pytest.raises(ValueError):
        score_element("table", "private", ref)
    row = score_element("table", "private", ref, table_score=lambda p, t: 0.7)
    assert row["teds"] == 0.7 and "private" not in str(row)
    with pytest.raises(ValueError):
        score_element("table", "private", ref, table_score=lambda p, t: float("nan"))


def _row(task, name, candidate, baseline):
    return dict(
        name=name,
        task=task,
        event="result",
        nonempty=True,
        inference_seconds=1,
        generation_complete=True,
        reasons={"element:0:1:0": "stop"},
        score=candidate,
        base=baseline,
    )


@pytest.mark.parametrize("side", ["score", "base"])
def test_table_comparison_rejects_invalid_teds_before_averaging(side):
    from benchmarks.cpu.quality import compare_task

    rows = [_row("table", name, {"teds": 0.5}, {"teds": 0.5}) for name in "ab"]
    rows[0][side]["teds"] = 1.5
    with pytest.raises(ValueError, match="Invalid TEDS"):
        compare_task("table", {"a", "b"}, rows, timeout=600)


def test_diagnostics_separate_coverage_from_quality_and_use_macro_cer():
    from benchmarks.cpu.quality import compare_task

    clean = dict(errors=0, characters=3)
    wrong = dict(errors=2, characters=1)
    rows = [
        _row("seal", "a", clean, clean),
        _row("seal", "b", wrong, dict(errors=1, characters=1)),
    ]
    result = compare_task("seal", {"a", "b"}, rows, timeout=600)
    assert result["candidate"] == 1.0 and result["reference"] == 0.5
    assert result["complete"] and not result["within_tolerance"]
    for change in (
        {"event": "timeout"},
        {"generation_complete": False},
        {"generation_complete": "false"},
        {"nonempty": False},
        {"nonempty": "false"},
        {"inference_seconds": 0},
        {"inference_seconds": float("nan")},
        {"inference_seconds": float("inf")},
        {"inference_seconds": True},
        {"inference_seconds": 601},
        {"reasons": {"reread:0:1:0": "stop"}},
        {"reasons": {"id": "length"}},
        {"reasons": {}},
    ):
        result = compare_task(
            "seal", {"a", "b"}, [rows[0], dict(rows[1], **change)], timeout=600
        )
        assert not result["complete"] and result["valid"] == 1
        assert result["candidate"] is None and not result["within_tolerance"]
    assert not compare_task("seal", {"a", "b"}, [rows[0]], timeout=600)["complete"]
    with pytest.raises(ValueError):
        compare_task("seal", {"a", "b"}, [rows[0], rows[0]], timeout=600)


@pytest.mark.parametrize(
    "task,candidate,baseline,ok",
    [
        ("table", dict(teds=0.89), dict(teds=0.90), True),
        ("table", dict(teds=0.88), dict(teds=0.90), False),
        ("formula", dict(matches=False), dict(matches=True), False),
        ("chart", dict(matches=2, total=3), dict(matches=1, total=3), True),
        (
            "spotting",
            dict(matches=False, invalid=True),
            dict(matches=False, invalid=False),
            False,
        ),
        (
            "ocr",
            dict(errors=0, characters=1, residual_marker=True),
            dict(errors=0, characters=1),
            False,
        ),
    ],
)
def test_task_specific_limits(task, candidate, baseline, ok):
    from benchmarks.cpu.quality import compare_task

    result = compare_task(
        task, {"a"}, [_row(task, "a", candidate, baseline)], timeout=600
    )
    assert result["within_tolerance"] is ok


def test_two_invalid_localizations_do_not_pass_by_tying():
    from benchmarks.cpu.quality import compare_task

    invalid = dict(matches=False, invalid=True, iou=0.0)
    row = _row("spotting", "a", invalid, invalid)
    result = compare_task("spotting", {"a"}, [row], timeout=600)
    assert result["candidate"] == result["reference"] == 0
    assert not result["within_tolerance"]


def test_preserve_latex_command_boundaries():
    assert not score_element("formula", r"\sinx", {"latex": r"\sin x"})["matches"]


def test_spotting_requires_valid_original_box():
    ref = {"text": "x", "quad_px": [[0, 0], [20, 0], [20, 10], [0, 10]]}
    loc = "".join(f"<|LOC_{i}|>" for i in [0, 0, 1000, 0, 1000, 1000, 0, 1000])
    pixels = "[[0, 0, 40, 20]]"
    for bad in (
        "",
        "x",
        loc,
        pixels,
        "x<|LOC_0|>",
        "x[[0,0,0,20]]",
        "x[[0,0,41,20]]",
        "x[[0,0,40,21]]",
        "x[[0,0,1000,1000]]",
        "x" + loc.replace("1000", "1001"),
        "x" + pixels + pixels,
        "x" + loc + pixels,
    ):
        score = score_element("spotting", bad, ref, size=(20, 10))
        assert score["invalid"] and not score["matches"], bad
    for box in (loc, pixels):
        score = score_element("spotting", "x" + box, ref, size=(20, 10))
        assert score["matches"] and score["iou"] == 1


def test_spotting_scales_prepared_pixels_per_axis_without_rescaling_loc():
    from benchmarks.cpu.quality import _original_box, score_spotting

    size = (1696, 928)
    prepared = (1708, 924)
    ref = {"text": "x", "quad_px": [[848, 464], [1696, 464], [1696, 928], [848, 928]]}
    loc = "".join(f"<|LOC_{i}|>" for i in [500, 500, 1000, 500, 1000, 1000, 500, 1000])
    for box in ("[[854,462,1708,924]]", loc):
        text = "<|TEXT_START|>x<|TEXT_END|>" + box
        score = score_spotting(text, ref, size=size, prepared_size=prepared)
        assert score["matches"] and score["iou"] == 1
        assert _original_box(text, size, prepared) == pytest.approx(
            (848, 464, 1696, 928), abs=1
        )


@pytest.mark.parametrize("long_side,scale", [(1499, 2), (1500, 1)])
def test_spotting_legacy_fallback_uses_upright_size(long_side, scale):
    import io

    from PIL import Image

    from ocrserver.element_ocr import load_element_image

    data = io.BytesIO()
    exif = Image.Exif()
    exif[274] = 6
    with Image.new("RGB", (long_side, 400)) as image:
        image.save(data, format="PNG", exif=exif)
    with load_element_image(data.getvalue()) as image:
        assert image.size == (400, long_side)
        ref = {
            "text": "x",
            "quad_px": [[0, 0], [400, 0], [400, long_side], [0, long_side]],
        }
        text = f"x[[0,0,{400 * scale},{long_side * scale}]]"
        score = score_element("spotting", text, ref, size=image.size)
        assert score["matches"] and score["iou"] == 1


def test_repeated_suffix_is_not_a_valid_long_table():
    from benchmarks.cpu.quality import repeated_suffix

    assert repeated_suffix("head" + "x" * 2048, "length")
    assert not repeated_suffix("x" * 2047, "length")
    table = "<fcel>1<fcel>42<nl>" * 2048
    assert not repeated_suffix(table, "stop")
