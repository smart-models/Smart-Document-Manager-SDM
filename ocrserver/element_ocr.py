"""Element-level task prompts, spotting preprocessing, and box parsing.

The CPU trial adds context to tightly cropped, large landscape labels. The task
prompts and preprocessing rules come from that card,
https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8, published by
PaddlePaddle under the Apache License 2.0 (see NOTICE).
"""

from __future__ import annotations

import io
import math
import re

from PIL import Image, ImageOps

TASK_PROMPTS: dict[str, str] = {
    "ocr": "OCR:",
    "table": "Table Recognition:",
    "formula": "Formula Recognition:",
    "chart": "Chart Recognition:",
    "spotting": "Spotting:",
    "seal": "Seal Recognition:",
}

SPOTTING_UPSCALE_THRESHOLD = 1500
DEFAULT_MIN_PIXELS = 112896
DEFAULT_MAX_PIXELS = 1280 * 28 * 28
SPOTTING_MAX_PIXELS = 2048 * 28 * 28

_BOX_RE = re.compile(
    r"\[\[(\d+(?:\.\d+)?),\s*(\d+(?:\.\d+)?),\s*(\d+(?:\.\d+)?),\s*(\d+(?:\.\d+)?)\]\]"
)
_LOC_RE = re.compile(r"<\|LOC_(\d+)\|>")
# PaddleOCR-VL 1.8 adds <|TEXT_START|> and <|TEXT_END|> to its vocabulary
# (added_tokens.json). They delimit recognized text in the model's protocol and
# are never document content.
_TEXT_MARKER_RE = re.compile(r"<\|TEXT_(?:START|END)\|>")


def strip_text_markers(text: str) -> str:
    """Remove the 1.8 TEXT delimiters, keeping literal text and LOC tokens.

    Applied to every recognizer output SDM returns: /ocr results (before
    spotting boxes are parsed), block content and page Markdown.
    """
    return _TEXT_MARKER_RE.sub("", text)


def max_pixels_for_task(task: str) -> int:
    """Select the model's larger pixel allowance only for the spotting task."""
    return SPOTTING_MAX_PIXELS if task == "spotting" else DEFAULT_MAX_PIXELS


class ImageTooLargeError(ValueError):
    """Pixel count above Pillow's decompression-bomb limit."""


def check_pixel_limit(image: Image.Image) -> None:
    """Reject from the header, before decoding, what PIL would only warn about."""
    limit = Image.MAX_IMAGE_PIXELS
    if limit and image.width * image.height > limit:
        raise ImageTooLargeError(f"{image.width}x{image.height} exceeds {limit} pixels")


def upright_rgb(image: Image.Image) -> Image.Image:
    """EXIF-upright RGB copy; transparency is flattened onto white.

    Phone photos often store pixels sideways plus a rotation tag, and viewers
    show them upright, so the model (and every bbox) must see the same. A plain
    RGB conversion turns transparent pixels black, hiding black text.
    """
    upright = ImageOps.exif_transpose(image)
    try:
        if upright.mode in ("RGBA", "LA", "PA") or (
            upright.mode == "P" and "transparency" in upright.info
        ):
            rgba = upright.convert("RGBA")
            flat = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            flat.alpha_composite(rgba)
            rgba.close()
            converted = flat.convert("RGB")
            flat.close()
            return converted
        return upright.convert("RGB")
    finally:
        if upright is not image:
            upright.close()


class MultiframeImageError(ValueError):
    """Element recognition accepts exactly one frame."""


def load_element_image(data: bytes, reserve=None) -> Image.Image:
    """Decode an upload as upright RGB (see upright_rgb)."""
    with Image.open(io.BytesIO(data)) as source:
        check_pixel_limit(source)
        if getattr(source, "n_frames", 1) > 1:
            raise MultiframeImageError("Use /parse for multi-frame images")
        if reserve is not None:
            reserve(source)
        return upright_rgb(source)


def load_image_pages(data: bytes, max_pages: int) -> tuple[list[Image.Image], int]:
    """Decode every frame of a multi-page image (TIFF), up to max_pages.

    Returns the upright RGB pages and the total frame count.
    """
    with Image.open(io.BytesIO(data)) as source:
        check_pixel_limit(source)
        total = max(1, getattr(source, "n_frames", 1))
        pages = []
        try:
            for index in range(min(total, max_pages)):
                source.seek(index)
                check_pixel_limit(source)
                pages.append(upright_rgb(source))
        except BaseException:
            for page in pages:
                page.close()
            raise
        return pages, total


def spotting_padding(size: tuple[int, int]) -> tuple[int, int] | None:
    """Keep the original pixel density on small labels and full-page scans."""
    w, h = size
    if (
        w >= SPOTTING_UPSCALE_THRESHOLD
        and 3 * h <= 2 * w <= 6 * h
        and DEFAULT_MAX_PIXELS < w * h <= 2 * DEFAULT_MAX_PIXELS
    ):
        return round(w * 0.35), round(h * 0.35)
    return None


def preprocess_for_spotting(img: Image.Image, padding=None) -> Image.Image:
    """2x LANCZOS upscale when both sides < 1500 px (model card spec)."""
    w, h = img.size
    if padding:
        return ImageOps.expand(img, border=padding, fill="white")
    if w < SPOTTING_UPSCALE_THRESHOLD and h < SPOTTING_UPSCALE_THRESHOLD:
        try:
            resample = Image.Resampling.LANCZOS
        except AttributeError:
            resample = Image.LANCZOS
        return img.resize((w * 2, h * 2), resample)
    return img


def parse_spotting_boxes(text: str) -> list[list[float]]:
    """Return complete spotting boxes; see parse_spotting_output for warnings."""
    return parse_spotting_output(text)[0]


def parse_spotting_output(text: str) -> tuple[list[list[float]], int, int]:
    """Extract [x1,y1,x2,y2] boxes from spotting output.

    PaddleOCR-VL emits one text region per line followed by 8 <|LOC_n|>
    tokens (quadrilateral corners); the box is the axis-aligned envelope of
    the quad in normalized 0-1000 LOC units, not original-image pixels.
    Legacy [[x1,y1,x2,y2]] rectangles retain their original coordinate values.
    Returns boxes, incomplete token count, and discarded invalid box count.
    """
    return parse_spotting_for_image(text, None)


def spotting_text(text: str) -> str:
    """Extract the recognized label without either coordinate syntax."""
    return _BOX_RE.sub("", _LOC_RE.sub("", text)).strip()


def parse_spotting_for_image(
    text: str, size: tuple[int, int] | None, *, source: tuple[int, int] | None = None
) -> tuple[list[list[float]], int, int]:
    """With a PNG size, also check legacy bounds and require text with geometry."""
    boxes = []
    margins = spotting_padding(source) if source else None

    def intersects(box, units):
        if not margins:
            return True
        for i, pad in enumerate(margins):
            edge = units[i] * pad / (source[i] + 2 * pad)
            if box[i + 2] <= edge or box[i] >= units[i] - edge:
                return False
        return True

    label = spotting_text(text)
    invalid = len(re.findall(r"\[\[\s*[+-]?\d|<\|LOC_", label))
    for match in _BOX_RE.finditer(text):
        box = [float(match[i]) for i in range(1, 5)]
        if (
            all(math.isfinite(v) for v in box)
            and box[0] < box[2]
            and box[1] < box[3]
            and (size is None or (box[2] <= size[0] and box[3] <= size[1]))
            and (size is None or intersects(box, size))
        ):
            boxes.append(box)
        else:
            invalid += 1
    incomplete = 0

    def append_sequence(coords: list[float]) -> None:
        nonlocal incomplete, invalid
        incomplete += len(coords) % 8
        for i in range(0, len(coords) - len(coords) % 8, 8):
            if not all(math.isfinite(v) and 0 <= v <= 1000 for v in coords[i : i + 8]):
                invalid += 1
                continue
            xs = coords[i : i + 8 : 2]
            ys = coords[i + 1 : i + 8 : 2]
            # A convex text quad turns strictly in one direction at every corner.
            turns = [
                (xs[k - 1] - xs[k - 2]) * (ys[k] - ys[k - 1])
                - (ys[k - 1] - ys[k - 2]) * (xs[k] - xs[k - 1])
                for k in range(4)
            ]
            if min(turns) <= 0 <= max(turns):
                invalid += 1
                continue
            box = [min(xs), min(ys), max(xs), max(ys)]
            if intersects(box, (1000, 1000)):
                boxes.append(box)
            else:
                invalid += 1

    coords: list[float] = []
    last_end = 0
    for match in _LOC_RE.finditer(text):
        if text[last_end : match.start()].strip():
            append_sequence(coords)
            coords = []
        coords.append(float(match[1]))
        last_end = match.end()
    append_sequence(coords)
    if size is not None:
        if boxes and not label:
            return [], incomplete, invalid + len(boxes)
        if label and not (boxes or incomplete or invalid):
            invalid = 1
        if boxes and not (incomplete or invalid):
            # A label may wrap onto the next line's coordinate sequence.
            lines = [line.strip() for line in text.splitlines() if line.strip()]
            for i, line in enumerate(lines):
                if line.endswith(("|>", "]]")) and (
                    _LOC_RE.search(line) or _BOX_RE.search(line)
                ):
                    continue
                if i + 1 == len(lines) or spotting_text(lines[i + 1]):
                    invalid += 1
    return boxes, incomplete, invalid
