"""Prepare and run the experimental 2,560-token CPU vision server."""

import os
from pathlib import Path
import re
import shutil
import struct
import sys

from cpu.assets import assets, verify
from cpu.capacity import available_cores

MODEL = Path("gguf/PaddleOCR-VL-1.8-GGUF.gguf")
ORIGINAL = Path("gguf/PaddleOCR-VL-1.8-GGUF-mmproj.gguf")
PROJECTOR = Path("gguf/SDM-metadata-only-2560-mmproj.gguf")
DERIVED_SHA256 = "3bcc960898a6a978783638682ba2edc26c175c46e8135bdc5d875aa622fac0b0"
ROOT = Path("/models")


def server_assets() -> dict[Path, dict]:
    """The embedded chat template is used. No external template is needed."""
    spec = assets("server")
    return {
        MODEL: spec[MODEL],
        PROJECTOR: dict(size=spec[ORIGINAL]["size"], sha256=DERIVED_SHA256),
    }


def prepare(root: Path) -> None:
    """Replace only the pinned uint32 image_max_pixels field at build time."""
    verify(root, assets("server"))
    with (root / ORIGINAL).open("rb") as source:
        header = source.read(1550)
        expected = struct.pack(
            "<Q28sII", 28, b"clip.vision.image_max_pixels", 4, 1_003_520
        )
        if header[1506:] != expected:
            raise ValueError("Unexpected projector metadata")
        with (root / PROJECTOR).open("xb") as target:
            target.write(header[:-4] + struct.pack("<I", 2_007_040))
            shutil.copyfileobj(source, target, length=1024**2)
    (root / PROJECTOR).chmod(0o444)
    verify(root, server_assets())


def command(threads: str) -> list[str]:
    """Only pass a positive integer in llama.cpp's signed CPU thread field."""
    if not re.fullmatch(r"[1-9][0-9]{0,9}", threads) or int(threads) > 2**31 - 1:
        raise ValueError("Invalid OCR_CPU_VL_THREADS")
    return [
        "llama-server",
        "--host",
        "0.0.0.0",
        "--port",
        "8080",
        "--model",
        (ROOT / MODEL).as_posix(),
        "--mmproj",
        (ROOT / PROJECTOR).as_posix(),
        "--alias",
        "PaddleOCR-VL-0.9B",
        "--ctx-size",
        "16384",
        "--parallel",
        "1",
        "--n-gpu-layers",
        "0",
        "--no-mmproj-offload",
        "--special",
        "--threads",
        threads,
    ]


if __name__ == "__main__":
    if sys.argv[1:] == ["prepare"]:
        prepare(ROOT)
    elif not sys.argv[1:]:
        threads = os.environ.get("OCR_CPU_VL_THREADS") or str(available_cores())
        args = command(threads)
        verify(ROOT, server_assets())
        os.environ.update(OPENBLAS_NUM_THREADS=threads, OMP_NUM_THREADS=threads)
        os.execvp(args[0], args)
    else:
        raise SystemExit("Unexpected server arguments")
