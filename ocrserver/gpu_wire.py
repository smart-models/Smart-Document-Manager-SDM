"""Bounded streaming codec for the private SDM GPU worker protocol."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from struct import Struct

import numpy as np

from ocrserver.pdf_utils import BLOCK_MAX_PIXELS, MAX_BLOCK_PAGES


BLOCK = Struct("!4sHHII")
PAGE = Struct("!IIII")
RECORD = Struct("!BII")
END = RECORD.pack(3, 0, 0)
END_DRAINING = RECORD.pack(5, 0, 0)
META_LIMIT = 16 << 20
PNG_LIMIT = 64 << 20
RESPONSE_LIMIT = 320 << 20
ERROR_LIMIT = 4096
ERROR_CODES = {
    "backend_error",
    "backend_unavailable",
    "request_timeout",
    "response_too_large",
}


class TooLarge(ValueError):
    """Input exceeds a configured byte or pixel limit."""


class WorkerError(ValueError):
    """A terminal error record with any fully received preceding pages."""

    def __init__(self, code: str, pages: list[dict]):
        """Retain a safe machine code without exposing backend details."""
        super().__init__(code)
        self.code = code
        self.pages = pages


def read_secret(path: Path = Path("/run/secrets/ocr_gpu_internal")) -> str:
    """Read the dedicated, bounded ASCII service credential from its mount."""
    with path.open("rb") as stream:
        raw = stream.read(4097)
    token = raw.removesuffix(b"\n").removesuffix(b"\r")
    if not token or len(raw) > 4096 or any(not 33 <= b <= 126 for b in token):
        raise ValueError("Invalid GPU service credential")
    return token.decode("ascii")


def checked_page(
    header: bytes, index: int, max_page: int, remaining_pixels: int
) -> tuple[int, int, int]:
    """Check page identity and sizes before allocating any pixel buffers."""
    if len(header) != PAGE.size:
        raise ValueError("Incomplete header")
    number, width, height, size = PAGE.unpack(header)
    if number != index or width == 0 or height == 0:
        raise ValueError("Invalid page")
    pixels = width * height
    if pixels > min(max_page, remaining_pixels):
        raise TooLarge("Raster exceeds pixel budget")
    if size != pixels * 3:
        raise ValueError("Invalid raster size")
    return width, height, size


@dataclass(frozen=True)
class RasterBlock:
    """One validated block with its remaining time and requested output."""

    arrays: list[np.ndarray]
    dpi: int | None
    budget_ms: int
    reread: bool
    encode_images: bool


class _Reader:
    """Consume only bounded slices of the current transport chunk."""

    def __init__(self, stream, limit, length=None):
        if length is not None and (type(length) is not int or length < 0):
            raise ValueError("Invalid content length")
        if length is not None and length > limit:
            raise TooLarge("Body too large")
        self.stream = aiter(stream)
        self.length = length
        self.limit = length if length is not None else limit
        self.received = 0
        self.pending = memoryview(b"")

    async def more(self):
        while not self.pending:
            chunk = await anext(self.stream, None)
            if chunk is None:
                return False
            self.received += len(chunk)
            if self.received > self.limit:
                if self.length is not None:
                    raise ValueError("Wrong content length")
                raise TooLarge("Body too large")
            self.pending = memoryview(chunk)
        return True

    async def read(self, size):
        if size > self.limit - self.received + len(self.pending):
            raise ValueError("Field exceeds remaining budget")
        data = bytearray(size)
        dest = memoryview(data)
        while dest:
            if not await self.more():
                raise ValueError("Truncated frame")
            n = min(len(self.pending), len(dest))
            dest[:n] = self.pending[:n]
            dest = dest[n:]
            self.pending = self.pending[n:]
        return data

    async def end(self):
        if await self.more() or (
            self.length is not None and self.received != self.length
        ):
            raise ValueError("Unexpected trailing data or wrong length")


def encode_block(arrays, dpi, budget_ms, reread, encode_images):
    """Emit contiguous BGR page data without joining the whole document."""
    if not 1 <= len(arrays) <= MAX_BLOCK_PAGES or not 1 <= budget_ms <= 0xFFFFFFFF:
        raise ValueError("Invalid block")
    yield BLOCK.pack(
        b"SDM1", len(arrays), int(reread) | int(encode_images) << 1, dpi or 0, budget_ms
    )
    remaining = BLOCK_MAX_PIXELS
    for i, array in enumerate(arrays, 1):
        if (
            array.dtype != np.uint8
            or array.ndim != 3
            or array.shape[2] != 3
            or not array.flags.c_contiguous
        ):
            raise ValueError("Expected contiguous BGR uint8")
        h, w, _ = array.shape
        if not h or not w or h * w > remaining:
            raise ValueError("Invalid dimensions")
        remaining -= h * w
        yield PAGE.pack(i, w, h, array.nbytes)
        yield memoryview(array).cast("B")


async def decode_block(
    stream,
    *,
    max_page,
    max_image_pixels=None,
    max_pixels=BLOCK_MAX_PIXELS,
    max_pages=MAX_BLOCK_PAGES,
    content_length=None,
    timeout_ms=600000,
    on_budget=None,
):
    """Read each raster into a single owned buffer inside the reserved quota."""
    remaining = min(max_pixels, BLOCK_MAX_PIXELS)
    reader = _Reader(
        stream, BLOCK.size + MAX_BLOCK_PAGES * PAGE.size + remaining * 3, content_length
    )
    magic, count, flags, dpi, ms = BLOCK.unpack(await reader.read(BLOCK.size))
    if (
        magic != b"SDM1"
        or not count
        or (dpi != 0 and not 50 <= dpi <= 400)
        or flags & ~3
        or ms == 0
        or timeout_ms <= 0
    ):
        raise ValueError("Invalid block header")
    if count > min(max_pages, MAX_BLOCK_PAGES):
        raise TooLarge("Too many pages")
    if not dpi and max_image_pixels is not None:
        max_page = max_image_pixels
    ms = min(ms, timeout_ms)
    if on_budget:
        on_budget(ms)
    if content_length is not None and (
        content_length > BLOCK.size + count * PAGE.size + remaining * 3
    ):
        raise TooLarge("Oversized block")
    arrays = []
    for i in range(1, count + 1):
        w, h, size = checked_page(await reader.read(PAGE.size), i, max_page, remaining)
        remaining -= w * h
        raster = await reader.read(size)
        arrays.append(np.frombuffer(raster, dtype=np.uint8).reshape((h, w, 3)))
    await reader.end()
    return RasterBlock(arrays, dpi or None, ms, bool(flags & 1), bool(flags & 2))


class PageEncoder:
    """Validate all records of one page before starting to send it."""

    def __init__(self):
        """Reserve room for a terminal record even at the quota boundary."""
        self.remaining = RESPONSE_LIMIT - RECORD.size - ERROR_LIMIT
        self.index = 1

    def error(self, code: str) -> bytes:
        """End the stream at the first page that could not be completed."""
        if code not in ERROR_CODES:
            raise ValueError("Unknown worker error")
        body = json.dumps({"code": code}).encode("utf-8")
        return RECORD.pack(4, self.index, len(body)) + body

    def page(self, page: dict):
        """Return the record slices for one complete page, reusing PNG buffers."""
        index = self.index
        if index > MAX_BLOCK_PAGES:
            raise ValueError("Too many pages")
        if "error" in page:
            message = str(page["error"])
            timed_out = "timeout" in message or "timed out" in message
            page = {
                "page_error": "request_timeout" if timed_out else "backend_error",
                "elapsed": page.get("elapsed", 0.0),
            }
        images = page.get("images") or []
        descriptors = [
            {"name": item["name"], "length": len(item["png"])} for item in images
        ]
        body = json.dumps(
            {**page, "images": descriptors},
            ensure_ascii=False,
            allow_nan=False,
            default=lambda obj: obj.model_dump(mode="json"),
        ).encode("utf-8")
        if len(body) > META_LIMIT or any(
            not 0 < x["length"] <= PNG_LIMIT for x in descriptors
        ):
            raise TooLarge("Invalid page size")
        self.remaining -= (
            RECORD.size
            + len(body)
            + sum(RECORD.size + x["length"] for x in descriptors)
        )
        if self.remaining < 0:
            raise TooLarge("Response exceeds block quota")
        chunks = [RECORD.pack(1, index, len(body)), body]
        for image in images:
            chunks.extend([RECORD.pack(2, index, len(image["png"])), image["png"]])
        self.index += 1
        return chunks


def encode_pages(pages):
    """Emit JSON page metadata and PNG records in page order."""
    encoder = PageEncoder()
    for page in pages:
        yield from encoder.page(page)
    yield END


async def decode_pages(
    stream,
    expected,
    *,
    content_length=None,
    limit=RESPONSE_LIMIT,
    on_page=None,
    on_draining=None,
):
    """Check all record types, PNG lengths and the mandatory end marker."""
    if not 1 <= expected <= MAX_BLOCK_PAGES:
        raise ValueError("Invalid page count")
    reader = _Reader(stream, min(limit, RESPONSE_LIMIT), content_length)
    result = []
    for number in range(1, expected + 1):
        kind, index, size = RECORD.unpack(await reader.read(RECORD.size))
        if (kind, index) == (4, number) and 0 < size <= ERROR_LIMIT:
            error = json.loads((await reader.read(size)).decode("utf-8"))
            if (
                not isinstance(error, dict)
                or set(error) != {"code"}
                or not isinstance(error["code"], str)
                or error["code"] not in ERROR_CODES
            ):
                raise ValueError("Invalid worker error")
            await reader.end()
            raise WorkerError(error["code"], result)
        if (kind, index) != (1, number) or not 0 < size <= META_LIMIT:
            raise ValueError("Invalid metadata record")
        page = json.loads((await reader.read(size)).decode("utf-8"))
        if (
            not isinstance(page, dict)
            or "error" in page
            or not isinstance(page.get("images"), list)
        ):
            raise ValueError("Invalid page")
        images = []
        for desc in page["images"]:
            if (
                not isinstance(desc, dict)
                or set(desc) != {"name", "length"}
                or not isinstance(desc.get("name"), str)
            ):
                raise ValueError("Invalid image descriptor")
            kind, index, size = RECORD.unpack(await reader.read(RECORD.size))
            if (
                (kind, index) != (2, number)
                or not 0 < size <= PNG_LIMIT
                or type(desc.get("length")) is not int
                or size != desc["length"]
            ):
                raise ValueError("Invalid PNG record")
            images.append({"name": desc["name"], "png": await reader.read(size)})
        if "page_error" in page:
            elapsed = page.get("elapsed")
            if (
                set(page) != {"page_error", "images", "elapsed"}
                or page["page_error"] not in ("backend_error", "request_timeout")
                or images
                or type(elapsed) not in (int, float)
                or not 0 <= elapsed < math.inf
            ):
                raise ValueError("Invalid page error")
            result.append({"error": page["page_error"], "elapsed": elapsed})
        else:
            result.append({**page, "images": images})
        if on_page:
            on_page(result[-1])
    marker = await reader.read(RECORD.size)
    if marker != END and (marker != END_DRAINING or on_draining is None):
        raise ValueError("Missing end marker")
    await reader.end()
    if marker == END_DRAINING:
        on_draining()
    return result
