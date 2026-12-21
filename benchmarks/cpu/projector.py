"""Check actual llama.cpp image grids on non-sensitive synthetic inputs only."""

import base64
import io
import json
import re
import sys
from collections.abc import Iterable
from urllib.request import Request, urlopen

from PIL import Image

from benchmarks.cpu.trial import SERVER

# Each probe group uses a single aspect ratio. Only the pixel dimensions vary.
SIZES = (
    (500, 300),
    (1829, 1097),
    (1500, 1000),
    (2000, 1500),
    (1636, 1227),
    (1000, 1500),
    (1600, 1000),
    (1000, 1600),
)


def observed_grids(lines: Iterable[str]) -> list[tuple[int, int]]:
    """Read patch counts from a serial diagnostic server with debug logs."""
    grids = []
    width = None
    for line in lines:
        match = re.search(r"image_tokens->n([xy]) = ([0-9]+)", line)
        if not match:
            continue
        axis, count = match.groups()
        pixels = int(count) * 28
        if not pixels or (axis == "x") != (width is None):
            raise ValueError("Invalid image grid sequence")
        if axis == "x":
            width = pixels
        else:
            grids.append((width, pixels))
            width = None
    if width is not None or not grids:
        raise ValueError("Missing visual grid")
    return grids


def increased(first: tuple[int, int], second: tuple[int, int]) -> bool:
    """Compare actual visual areas, independent of orientation."""
    return first[0] * first[1] < second[0] * second[1]


def vision_profile(lines: Iterable[str], *, checked: bool) -> list[dict]:
    """Validate one serial trace from the pinned 27-layer vision graph."""
    rows = []
    axes = []
    checks = 0
    pattern = re.compile(
        r"vision_us wall=(\d+) attention=(\d+) matmul=(\d+) other=(\d+) "
        r"attn_ops=27 matmul_ops=165$"
    )
    for line in lines:
        if "image_tokens->n" in line:
            axes.append(line)
        elif "vision72 checked" in line:
            if len(axes) != 2 or not checked:
                raise ValueError("Unexpected attention comparison")
            checks += 1
        elif "vision_us" in line:
            match = pattern.search(line.strip())
            if not match or len(axes) != 2 or checks != (27 if checked else 0):
                raise ValueError("Incomplete vision graph evidence")
            (grid,) = observed_grids(axes)
            wall, attention, matmul, other = map(int, match.groups())
            if min(attention, matmul) == 0 or attention + matmul + other > wall:
                raise ValueError("Inconsistent vision graph timings")
            rows.append(
                dict(
                    grid=grid,
                    wall=wall,
                    attention=attention,
                    matmul=matmul,
                    other=other,
                    checks=checks,
                )
            )
            axes.clear()
            checks = 0
    if axes or not rows:
        raise ValueError("Missing vision profile")
    return rows


def probe():
    """Request a single token per synthetic image. This is not a quality test."""
    for index, size in enumerate(SIZES):
        stream = io.BytesIO()
        Image.new("RGB", size, (index, 127, 255)).save(stream, format="PNG")
        url = "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode()
        content = [
            dict(type="image_url", image_url=dict(url=url)),
            dict(type="text", text="OCR:"),
        ]
        body = dict(
            model="PaddleOCR-VL-0.9B",
            temperature=0,
            max_tokens=1,
            messages=[dict(role="user", content=content)],
        )
        request = Request(
            SERVER + "/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(request, timeout=120) as response:
            result = json.load(response)
        print(
            json.dumps(dict(size=size, reason=result["choices"][0]["finish_reason"])),
            flush=True,
        )


if __name__ == "__main__":
    if sys.argv[1:] == ["--read-log"]:
        grids = observed_grids(sys.stdin)
        if len(grids) != len(SIZES):
            raise ValueError("Expected one fresh trace per image")
        print(
            json.dumps(
                dict(
                    grids=grids,
                    small=increased(*grids[:2]),
                    large=increased(*grids[3:5]),
                )
            )
        )
    elif sys.argv[1:] in (["--read-reference"], ["--read-checked"]):
        print(
            json.dumps(
                vision_profile(sys.stdin, checked=sys.argv[1] == "--read-checked")
            )
        )
    elif not sys.argv[1:]:
        probe()
    else:
        raise SystemExit(
            "Expected --read-log, --read-reference, --read-checked or no arguments"
        )
