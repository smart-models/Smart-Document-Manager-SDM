"""Reproduce the expanded-projector table reread in a disposable trial client."""

import argparse
from contextlib import redirect_stdout
from hashlib import sha256
from io import BytesIO
import json
import os
from os import _exit
from pathlib import Path
import socket
import sys
from threading import Timer
from time import perf_counter

from .trial import (
    DEFAULT_CPU_THREADS,
    SERVER,
    build_pipeline,
    configure_threads,
    resources,
    run_case,
)


def enlarge(data: bytes) -> bytes:
    """Recreate the stress input without changing the calibration corpus."""
    from PIL import Image

    with Image.open(BytesIO(data)) as original:
        image = original.resize(
            (original.width * 3, original.height * 3), Image.Resampling.LANCZOS
        )
        stream = BytesIO()
        image.save(stream, format="PNG")
        return stream.getvalue()


def measure(pipeline, data: bytes, budget: float, output) -> dict:
    """Bound one page, including layout, rereads and quality decisions."""
    groups = []
    digest = sha256(data).hexdigest()

    def observe(crops):
        groups.append((perf_counter() - start, crops))

    def emit(event, elapsed, **fields):
        snapshot = groups.copy()
        row = dict(
            event=event,
            sha256=digest,
            budget=budget,
            elapsed=elapsed,
            registered=[crop for _, crops in snapshot for crop in crops],
            dispatch=[stamp for stamp, _ in snapshot],
            **fields,
            **resources(Path("/sys/fs/cgroup")),
        )
        print(json.dumps(row), file=output, flush=True)

    def timeout(elapsed=None):
        # A client deadline does not cancel an in-flight llama.cpp generation.
        try:
            emit("timeout", perf_counter() - start if elapsed is None else elapsed)
        finally:
            _exit(124)

    timer = Timer(budget, timeout)
    start = perf_counter()
    timer.start()
    try:
        result = run_case(
            pipeline,
            data,
            "document",
            "llama",
            4096,
            250,
            "off",
            expanded_projector=True,
            on_group=observe,
        )
        elapsed = perf_counter() - start
    finally:
        timer.cancel()
        timer.join()
    if elapsed >= budget:
        timeout(elapsed)
    emit("response", elapsed, **result)
    return result


def check_reread(result: dict) -> None:
    """Validate the client-side evidence for this specific synthetic input."""
    crops = result["crops"]
    if len(crops) != 2:
        raise RuntimeError("Expected one first pass and one reread")
    first, second = crops
    expected = [
        dict(id="first:0:1:0", target=[2016, 364]),
        dict(id="reread:0:2:0", target=[3304, 588]),
    ]
    if (
        not result["generation_complete"]
        or not result["table_matches"]
        or result["rereads"] not in (["kept"], ["rejected"])
        or first["sha256"] != second["sha256"]
        or first["prompt_sha256"] != second["prompt_sha256"]
        or first["requested_pixels"] != [112896, 1003520]
        or second["requested_pixels"] != [2007040, 2007040]
        or [crop["id"] for crop in crops] != [grid["id"] for grid in expected]
        or result["sent_grids"] != expected
    ):
        raise RuntimeError("Incomplete or incorrect table reread")


def main():
    """Warm the layout and recognizer before running the enlarged table."""
    from cpu.assets import assets, verify
    from cpu.offline import offline_guard
    from ocrserver.config import Settings

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=DEFAULT_CPU_THREADS,
        help="Layout CPU threads",
    )
    args = parser.parse_args()
    try:
        threads = configure_threads(args.cpu_threads, os.environ)
    except ValueError as exc:
        parser.error(str(exc))
    output = sys.stdout
    data = Path("calibration/simple_table.png").read_bytes()
    with redirect_stdout(sys.stderr), offline_guard(socket.gethostbyname("ocr-cpu-vl")):
        verify(Path("/models"), assets("trial"))
        import paddle
        from paddleocr import PaddleOCRVL

        pipeline = build_pipeline("llama", SERVER, PaddleOCRVL, cpu_threads=threads)
        predictor = pipeline.paddlex_pipeline._pipeline.vl_rec_model
        if (
            paddle.device.get_device() != "cpu"
            or predictor.model_name != "PaddleOCR-VL-1.8-0.9B"
        ):
            raise RuntimeError("Unexpected device or recognizer")
        budget = Settings().page_timeout
        warm = measure(pipeline, data, budget, output)
        if not warm["generation_complete"] or not warm["table_matches"]:
            raise RuntimeError("Failed calibration warmup")
        result = measure(pipeline, enlarge(data), budget, output)
        check_reread(result)


if __name__ == "__main__":
    main()
