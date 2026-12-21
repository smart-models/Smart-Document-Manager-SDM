"""CPU qualification tests for protocol."""

import pytest

from benchmarks.cpu.protocol import complete_parse
from ocrserver.config import Settings
from ocrserver.pdf_utils import page_pixels, plan_blocks


def page(n):
    return {"page": n, "markdown": "ok", "blocks": []}


def test_complete_is_structural_only():
    body = {"pages": [page(1)], "warnings": [{"code": "generation_truncated"}]}
    assert complete_parse(200, body, 1)
    assert not complete_parse(200, body, 2)
    assert not complete_parse(503, body, 1)


@pytest.mark.parametrize(
    "warnings",
    [
        [{"code": name}]
        for name in ("page_failed", "pages_truncated", "pages_unprocessed")
    ]
    + [None, {}, [None], [{}], [{"code": 1}]],
)
def test_invalid_or_partial_warning(warnings):
    assert not complete_parse(200, {"pages": [page(1)], "warnings": warnings}, 1)


@pytest.mark.parametrize(
    "pages",
    [
        [page(2), page(1)],
        [page(1), page(1)],
        [page(1), None],
        [page(1), dict(page(2), error="failed")],
        [page(1), dict(page(2), blocks=None)],
        [page(1), {"page": 2, "blocks": []}],
        [page(1), dict(page(2), error="")],
    ],
)
def test_incomplete_pages(pages):
    assert not complete_parse(200, {"pages": pages}, 2)


@pytest.mark.parametrize(
    "dpi,twenty,more", [(200, [20], [24, 1]), (250, [16, 4], [16, 9])]
)
def test_a4_reference(dpi, twenty, more):
    pixels = page_pixels(210 * 72 / 25.4, 297 * 72 / 25.4, dpi)
    for count, expected in [(20, twenty), (25, more)]:
        assert (
            list(
                map(len, plan_blocks([pixels] * count, Settings().pdf_max_page_pixels))
            )
            == expected
        )


def test_local_and_remote_limits():
    pixels = [60_000_000] * 2
    assert sum(pixels) * 3 == 360_000_000
    assert list(map(len, plan_blocks(pixels, 120_000_000))) == [2]
    assert list(map(len, plan_blocks(pixels, 100_000_000))) == [1, 1]
