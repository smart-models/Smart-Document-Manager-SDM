"""Protocol invariants with tiny payloads and no live service."""

import numpy as np
import pytest


def test_valid_frame():
    from ocrserver.gpu_wire import PAGE, checked_page

    value = PAGE.pack(1, 3, 2, 18)
    assert checked_page(value, 1, 8, 6) == (3, 2, 18)


@pytest.mark.parametrize(
    "fields",
    [
        (2, 3, 2, 18),
        (1, 0, 2, 0),
        (1, 3, 2, 17),
        (1, 3, 3, 27),
        (1, 2**32 - 1, 2**32 - 1, 0),
    ],
)
def test_reject_frame_before_allocation(fields):
    from ocrserver.gpu_wire import PAGE, checked_page

    with pytest.raises(ValueError):
        checked_page(PAGE.pack(*fields), 1, 8, 6)


async def pieces(data, size):
    for i in range(0, len(data), size):
        yield data[i : i + size]


@pytest.mark.parametrize("size", [1, 2, 7, 128])
async def test_roundtrip_fragmented(size):
    from ocrserver.gpu_wire import decode_block, encode_block

    arrays = [np.arange(18, dtype=np.uint8).reshape((2, 3, 3)) for _ in range(2)]
    payload = b"".join(encode_block(arrays, 250, 4500, True, False))
    block = await decode_block(pieces(payload, size), max_page=6, max_pixels=12)
    assert block.reread and not block.encode_images and block.dpi == 250
    for actual, expected in zip(block.arrays, arrays, strict=True):
        np.testing.assert_array_equal(actual, expected)
        assert actual.flags.c_contiguous


async def test_bounded_streaming():
    from ocrserver.gpu_wire import decode_block, encode_block

    arrays = [np.zeros((2, 3, 3), dtype=np.uint8)] * 2
    raw = b"".join(encode_block(arrays, 250, 4500, True, False))
    for payload in [
        raw[:-1],
        raw + b"x",
        b"bad!" + raw[4:],
        raw[:6] + b"\x00\x10" + raw[8:],
    ]:
        with pytest.raises(ValueError):
            await decode_block(pieces(payload, 1), max_page=6, max_pixels=12)
    with pytest.raises(ValueError):
        await decode_block(pieces(raw, 20), max_page=6, max_pixels=11)
    for n in (1, len(raw) - 1, len(raw) + 1, -1, 2**40):
        with pytest.raises(ValueError):
            await decode_block(
                pieces(raw, 5), max_page=6, max_pixels=12, content_length=n
            )


async def test_response_records():
    from ocrserver.gpu_wire import encode_pages, decode_pages

    page = {"markdown": "ok", "images": [{"name": "img", "png": b"abc"}], "blocks": []}
    raw = b"".join(encode_pages([page]))
    assert await decode_pages(pieces(raw, 1), 1) == [page]
    for payload in [raw[:-1], raw + b"tail", raw[:-9], raw.replace(b"abc", b"x")]:
        with pytest.raises(ValueError):
            await decode_pages(pieces(payload, 2), 1)


async def test_draining_requires_complete_stream_and_explicit_receiver():
    from ocrserver.gpu_wire import END_DRAINING, PageEncoder, decode_pages

    page = {"markdown": "ok", "images": []}
    payload = b"".join([*PageEncoder().page(page), END_DRAINING])
    events = []
    with pytest.raises(ValueError):
        await decode_pages(pieces(payload, 1), 1)
    with pytest.raises(ValueError):
        await decode_pages(
            pieces(payload + b"x", 1), 1, on_draining=lambda: events.append(1)
        )
    assert not events
    result = await decode_pages(
        pieces(payload, 1), 1, on_draining=lambda: events.append(1)
    )
    assert events == [1] and result == [page]


async def test_error_records_preserve_only_complete_pages_and_progress():
    from ocrserver.gpu_wire import PageEncoder, WorkerError, decode_pages

    page = {"markdown": "ok", "images": [{"name": "a", "png": b"data"}]}
    encoder = PageEncoder()
    payload = b"".join([*encoder.page(page), encoder.error("backend_error")])
    progress = []
    with pytest.raises(WorkerError) as failed:
        await decode_pages(pieces(payload, 1), 2, on_page=progress.append)
    assert failed.value.code == "backend_error"
    assert failed.value.pages == progress == [page]
    with pytest.raises(ValueError, match="trailing"):
        await decode_pages(pieces(payload + b"x", 1), 2)


@pytest.mark.parametrize(
    "index,body",
    [
        (0, b'{"code":"backend_error"}'),
        (1, b'{"code":"arbitrary"}'),
        (1, b'{"code":"backend_error","trace":"oops"}'),
        (1, b'{"code":"backend_error"}' + b" " * 4096),
    ],
    ids=["wrong-index", "unsafe-code", "unexpected-trace", "too-large"],
)
async def test_reject_invalid_error_records(index, body):
    from ocrserver.gpu_wire import RECORD, WorkerError, decode_pages

    with pytest.raises(ValueError) as exc:
        await decode_pages(pieces(RECORD.pack(4, index, len(body)) + body, 1), 1)
    assert not isinstance(exc.value, WorkerError)


async def test_page_caps_and_deadline_applied_before_first_raster():
    from ocrserver.gpu_wire import BLOCK, PAGE, TooLarge, decode_block

    times = []
    raw = BLOCK.pack(b"SDM1", 1, 0, 0, 9999) + PAGE.pack(1, 2, 2, 12)
    with pytest.raises(TooLarge):
        await decode_block(
            pieces(raw, 1),
            max_page=5,
            max_image_pixels=3,
            timeout_ms=1234,
            on_budget=times.append,
        )
    assert times == [1234]
    with pytest.raises(ValueError, match="header"):
        await decode_block(pieces(BLOCK.pack(b"SDM1", 1, 0, 401, 1), 1), max_page=1)


def test_internal_secret_validation(tmp_path):
    from ocrserver.gpu_wire import read_secret

    path = tmp_path / "secret"
    path.write_bytes(b"fixture\n")
    assert read_secret(path) == "fixture"
    for data in [
        b"",
        b"   ",
        b"one two",
        b"one\ntwo",
        b"\xff",
        b"a" * 4097,
        b" spaced",
        b"trailing ",
        b"two-newlines\n\n",
    ]:
        path.write_bytes(data)
        with pytest.raises(ValueError):
            read_secret(path)


async def test_image_metadata_rejects_embedded_image_data():
    from ocrserver.gpu_wire import RECORD, decode_pages

    body = b'{"images":[{"name":"img","length":1,"base64":"eA=="}]}'
    raw = (
        RECORD.pack(1, 1, len(body))
        + body
        + RECORD.pack(2, 1, 1)
        + b"x"
        + RECORD.pack(3, 0, 0)
    )
    with pytest.raises(ValueError, match="descriptor"):
        await decode_pages(pieces(raw, 1), 1)


@pytest.mark.parametrize(
    "body",
    [
        b'{"page_error":"internal details","images":[],"elapsed":1}',
        b'{"page_error":"backend_error","images":[],"elapsed":-1}',
        b'{"page_error":"backend_error","images":[],"elapsed":1,"private":"details"}',
    ],
)
async def test_failed_page_metadata_is_strict(body):
    from ocrserver.gpu_wire import RECORD, decode_pages

    raw = RECORD.pack(1, 1, len(body)) + body + RECORD.pack(3, 0, 0)
    with pytest.raises(ValueError):
        await decode_pages(pieces(raw, 1), 1)
