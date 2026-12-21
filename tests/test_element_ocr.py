"""Verify spotting coordinate parsing and incomplete region handling."""

import httpx

from ocr_server import create_app
from ocrserver.config import Settings
from ocrserver.element_ocr import (
    parse_spotting_boxes,
    parse_spotting_output,
    strip_text_markers,
)
from ocrserver.vllm_client import CompletionResult
from test_mcp_schema import FakePipeline
from test_mcp_tools import PNG


def locs(*values):
    return "".join(f"<|LOC_{value}|>" for value in values)


def test_whitespace_wrapped_region_and_legacy_boxes():
    text = "[[1, 2, 3, 4]]\nregion " + locs(1, 2, 5, 2) + "\n " + locs(5, 7, 1, 7)
    boxes, incomplete, invalid = parse_spotting_output(text)
    assert boxes == [[1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 5.0, 7.0]]
    assert incomplete == 0
    assert parse_spotting_boxes(text) == boxes


def test_next_regions_text_does_not_complete_previous_fragment():
    text = "first " + locs(1, 2, 3) + "\nsecond " + locs(10, 20, 30, 20, 30, 40, 10, 40)
    boxes, incomplete, invalid = parse_spotting_output(text)
    assert boxes == [[10.0, 20.0, 30.0, 40.0]]
    assert incomplete == 3


def test_each_incomplete_sequence_is_counted_without_deduplication():
    text = locs(1, 2) + " text " + locs(3, 4, 5)
    assert parse_spotting_output(text) == ([], 5, 0)
    quad = locs(1, 2, 3, 2, 3, 4, 1, 4)
    assert parse_spotting_boxes(quad + "\n" + quad) == [[1.0, 2.0, 3.0, 4.0]] * 2


def test_loc_units_and_legacy_values_are_preserved():
    quad = locs(100, 200, 900, 200, 900, 800, 100, 800)
    assert parse_spotting_boxes(quad) == [[100.0, 200.0, 900.0, 800.0]]
    assert parse_spotting_boxes("[[100,200,1800,2200]]") == [
        [100.0, 200.0, 1800.0, 2200.0]
    ]


def test_degenerate_spotting_boxes_are_discarded():
    for bad in (
        "[[1,2,1,4]]",
        "[[1,2,3,2]]",
        locs(0, 0, 1, 1, 2, 2, 3, 3),
        locs(0, 0, 5, 0, 5, 0, 0, 5),
        locs(0, 0, 5, 5, 5, 0, 0, 5),
    ):
        text = "bad " + bad + " good " + locs(1, 2, 3, 2, 3, 4, 1, 4)
        assert parse_spotting_output(text) == ([[1, 2, 3, 4]], 0, 1)


def test_spotting_for_image_checks_legacy_bounds_and_text():
    from ocrserver.element_ocr import parse_spotting_for_image

    size = (1708, 924)
    assert parse_spotting_for_image("", size) == ([], 0, 0)
    assert parse_spotting_for_image("word" + locs(1), size) == ([], 1, 0)
    for bad in ("word", "[[0,0,1,1]]", "x[[0,0,1709,924]]", "x[[0,0,1708,925]]"):
        assert parse_spotting_for_image(bad, size) == ([], 0, 1)
    quad = locs(0, 0, 1000, 0, 1000, 1000, 0, 1000)
    assert parse_spotting_for_image("x[[0,0,1708,924]] y" + quad, size) == (
        [[0, 0, 1708, 924], [0, 0, 1000, 1000]],
        0,
        0,
    )


def test_unlocated_line_does_not_hide_behind_another_region():
    from ocrserver.element_ocr import parse_spotting_for_image

    size = (1708, 924)
    for coords in ("[[1,2,3,4]]", locs(1, 2, 3, 2, 3, 4, 1, 4)):
        for value in (
            "ok" + coords + "\nmissing",
            "missing\nok" + coords,
            "ok" + coords + " missing",
        ):
            assert parse_spotting_for_image(value, size) == ([[1, 2, 3, 4]], 0, 1)
        assert parse_spotting_for_image("ok\n" + coords, size)[1:] == (0, 0)


def test_spotting_rejects_each_unlabelled_region_but_keeps_wrapped_labels():
    from ocrserver.element_ocr import parse_spotting_for_image

    size = (100, 100)
    legacy = "[[1,2,3,4]]"
    quad = locs(5, 6, 7, 6, 7, 8, 5, 8)
    for orphan in (legacy, quad):
        for valid in (
            "ok\n" + legacy,
            "ok" + locs(1, 2, 3, 2) + "\n" + locs(3, 4, 1, 4),
        ):
            for value in (orphan + "\n" + valid, valid + "\n" + orphan, valid + orphan):
                assert parse_spotting_for_image(value, size) == ([[1, 2, 3, 4]], 0, 1)
    assert parse_spotting_for_image("a" + quad + " b" + legacy, size) == (
        [[1, 2, 3, 4], [5, 6, 7, 8]],
        0,
        0,
    )


def test_malformed_coordinates_warn_even_next_to_a_valid_box():
    for bad in ("[[-1,0,10,20]]", "[[0,0,10]]", "<|LOC_-1|>", "<|LOC_12"):
        assert parse_spotting_output("x[[1,2,3,4]] " + bad) == ([[1, 2, 3, 4]], 0, 1)


def test_element_images_follow_exif_orientation():
    """Phone photos store rotation in EXIF: recognize them upright, as shown."""
    import io

    from PIL import Image

    from ocrserver.element_ocr import load_element_image

    source = io.BytesIO()
    exif = Image.Exif()
    exif[0x0112] = 6  # stored sideways, displayed rotated 90° clockwise
    Image.new("RGB", (40, 20)).save(source, format="JPEG", exif=exif)
    assert load_element_image(source.getvalue()).size == (20, 40)
    plain = io.BytesIO()
    Image.new("RGB", (40, 20)).save(plain, format="PNG")
    assert load_element_image(plain.getvalue()).size == (40, 20)


def _encoded(image, fmt, **kwargs):
    import io

    buffer = io.BytesIO()
    image.save(buffer, format=fmt, **kwargs)
    return buffer.getvalue()


def test_parse_pages_follow_exif_like_element_ocr():
    """/parse decodes through to_bgr_ndarray: same upright pixels as /ocr."""
    from PIL import Image

    from ocrserver.pipeline_backend import to_bgr_ndarray

    exif = Image.Exif()
    exif[0x0112] = 6
    data = _encoded(Image.new("RGB", (40, 20)), "JPEG", exif=exif)
    assert to_bgr_ndarray(data).shape[:2] == (40, 20)


def test_transparent_background_is_flattened_to_white():
    from PIL import Image

    from ocrserver.element_ocr import load_element_image
    from ocrserver.pipeline_backend import to_bgr_ndarray

    image = Image.new("RGBA", (4, 4), (0, 0, 0, 0))
    image.putpixel((1, 1), (0, 0, 0, 255))
    data = _encoded(image, "PNG")
    loaded = load_element_image(data)
    assert loaded.getpixel((0, 0)) == (255, 255, 255)
    assert loaded.getpixel((1, 1)) == (0, 0, 0)
    assert to_bgr_ndarray(data)[0, 0].tolist() == [255, 255, 255]


def test_multipage_tiff_yields_every_frame_up_to_the_cap():
    from PIL import Image

    from ocrserver.element_ocr import load_image_pages

    frames = [Image.new("RGB", (10, 10), (i * 60, 0, 0)) for i in range(3)]
    data = _encoded(frames[0], "TIFF", save_all=True, append_images=frames[1:])
    pages, total = load_image_pages(data, 2)
    assert total == 3
    assert [page.getpixel((0, 0))[0] for page in pages] == [0, 60]


def test_pixel_limit_is_enforced_before_decoding(monkeypatch):
    import pytest
    from PIL import Image

    from ocrserver.element_ocr import ImageTooLargeError, load_element_image

    data = _encoded(Image.new("RGB", (20, 20)), "PNG")
    # Between 1x and 2x the limit Pillow only warns and would decode it all.
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 300)
    with pytest.raises(ImageTooLargeError):
        load_element_image(data)


def test_invalid_geometry_is_dropped_without_losing_valid_boxes():
    text = "[[" + "9" * 400 + ",1,2,3]] [[3,2,1,4]] [[1,2,1800,2200]] bad "
    text += locs(0, 0, 1500, 0, 1500, 1000, 0, 1000)
    text += " good " + locs(1, 2, 3, 2, 3, 4, 1, 4)
    assert parse_spotting_output(text) == (
        [[1.0, 2.0, 1800.0, 2200.0], [1.0, 2.0, 3.0, 4.0]],
        0,
        3,
    )


def test_text_markers_are_removed_and_loc_tokens_kept():
    assert strip_text_markers(
        "<|TEXT_START|>Totale<|TEXT_END|>" + locs(1)
    ) == "Totale" + locs(1)


def test_text_without_markers_is_returned_unchanged():
    assert strip_text_markers("a <b> |c| <|LOC_3|>") == "a <b> |c| <|LOC_3|>"


async def test_ocr_route_returns_text_and_spotting_boxes_without_markers():
    class MarkedRecognizer:
        async def recognize(self, image, task, timeout):
            text = "<|TEXT_START|>Totale<|TEXT_END|>"
            if task == "spotting":
                text += locs(1, 2, 5, 2, 5, 7, 1, 7)
            return CompletionResult(text, "stop")

    app = create_app(Settings(), FakePipeline(), MarkedRecognizer())
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app), base_url="http://test"
    ) as client:
        plain = await client.post("/ocr", json={"image_base64": PNG, "task": "ocr"})
        spotted = await client.post(
            "/ocr", json={"image_base64": PNG, "task": "spotting"}
        )
    assert plain.json()["result"] == "Totale"
    assert spotted.json()["result"] == "Totale" + locs(1, 2, 5, 2, 5, 7, 1, 7)
    assert len(spotted.json()["boxes"]) == 1
