"""Opt-in 2,560-token projector experiment, restricted to the CPU trial."""

from contextlib import contextmanager
import hashlib
import math
import os
from pathlib import Path
import re
import shutil
import signal
import struct
import subprocess
import time
from unittest.mock import patch

from cpu.assets import assets, destination, verify

SOURCE = Path("gguf/PaddleOCR-VL-1.8-GGUF-mmproj.gguf")
DERIVED_SHA256 = "3bcc960898a6a978783638682ba2edc26c175c46e8135bdc5d875aa622fac0b0"
_MAX = 2_007_040
_MIN = 112_896
_SIZE = 28
_COMPACT_PIXELS = 640 * _SIZE**2


def prepare(root: Path, dest: Path) -> None:
    """Copy the exact pinned file, replacing one uint32 metadata value only."""
    original = destination(root, SOURCE)
    spec = assets("server")[SOURCE]
    with original.open("rb") as src:
        if (
            original.stat().st_size != spec["size"]
            or hashlib.file_digest(src, "sha256").hexdigest() != spec["sha256"]
        ):
            raise ValueError("Unexpected original projector")
        src.seek(0)
        # GGUF v3 at the pinned revision only. Fail on any schema change.
        prefix = src.read(1550)
        expected = (
            struct.pack("<Q", 28)
            + b"clip.vision.image_max_pixels"
            + struct.pack("<II", 4, 1_003_520)
        )
        if prefix[:8] != b"GGUF" + struct.pack("<I", 3) or prefix[1506:] != expected:
            raise ValueError("Unexpected projector metadata")
        out = dest.open("x+b")
        try:
            with out:
                out.write(prefix[:-4] + struct.pack("<I", _MAX))
                shutil.copyfileobj(src, out, length=1024**2)
                out.seek(0)
                if hashlib.file_digest(out, "sha256").hexdigest() != DERIVED_SHA256:
                    raise ValueError("Unverified projector derivative")
        except BaseException:
            dest.unlink(missing_ok=True)
            raise


def aligned(width: int, height: int, minimum: int, maximum: int) -> tuple[int, int]:
    """Bound a sent grid, rounding increased rereads down to the pixel cap."""
    if min(width, height) <= 0 or not _MIN <= minimum <= maximum <= _MAX:
        raise ValueError("Unexpected pixel bounds")
    w, h = (max(1, round(n / _SIZE)) for n in (width, height))
    if w * h * _SIZE**2 > maximum or minimum == maximum:
        scale = math.sqrt(maximum / (width * height)) / _SIZE
        w, h = (max(1, math.floor(n * scale)) for n in (width, height))
    elif w * h * _SIZE**2 < minimum:
        scale = math.sqrt(minimum / (width * height)) / _SIZE
        w, h = (math.ceil(n * scale) for n in (width, height))
    if not _MIN <= w * h * _SIZE**2 <= maximum:
        raise ValueError("Cannot fit projector grid")
    return w * _SIZE, h * _SIZE


def _pad_text_strip(image, spec):
    """Keep the original pixels and bound the intermediate white canvas."""
    h, w = image.shape[:2]
    padded_height = math.ceil(w / 6)
    limit = _COMPACT_PIXELS if spec.get("compact_first_pass") else _MIN
    if w < 12 * h or padded_height * w > limit:
        return image
    from ocrserver.element_ocr import TASK_PROMPTS

    if (
        spec["prompt_sha256"]
        != hashlib.sha256(TASK_PROMPTS["ocr"].encode()).hexdigest()
    ):
        return image
    import numpy as np

    margin = padded_height - h
    top = margin // 2
    return np.pad(image, ((top, margin - top), (0, 0), (0, 0)), constant_values=255)


@contextmanager
def adapt(predictor, crops, *, compact_first_pass=False, pad_text_strips=False):
    """Resize before PNG encoding and keep location tokens through collection."""
    build = predictor._doc_vlm_genai_build_request_specs
    collect = predictor._doc_vlm_genai_collect_responses
    sent = []

    def prepare_request(client, data, fmt, *args, **kwargs):
        if len(sent) >= len(crops) or len(data) != 1 or fmt != "PNG":
            raise ValueError("Unmatched CPU crop")
        spec = crops[len(sent)]
        item = data[0]
        image = item["image"]
        if list(image.shape) != spec["shape"]:
            raise ValueError("Unexpected CPU crop dimensions")
        low, high = spec["requested_pixels"]
        ceiling = high or 1_003_520
        observation = dict(id=spec["id"])
        if spec["id"].startswith("first:"):
            if compact_first_pass:
                from ocrserver.cpu_backend import first_table
                from ocrserver.element_ocr import TASK_PROMPTS

                cap = _COMPACT_PIXELS
                if (
                    spec.get("prompt_sha256")
                    == hashlib.sha256(TASK_PROMPTS["table"].encode()).hexdigest()
                ):
                    image, cap = first_table(image)
                    if image is not item["image"]:
                        observation["padded_shape"] = list(image.shape)
                ceiling = min(ceiling, cap)
            if pad_text_strips:
                image = _pad_text_strip(
                    image, dict(spec, compact_first_pass=compact_first_pass)
                )
                if image is not item["image"]:
                    observation["padded_shape"] = list(image.shape)
        h, w = image.shape[:2]
        target = aligned(w, h, low or _MIN, ceiling)
        if target != (w, h):
            import cv2

            image = cv2.resize(image, target, interpolation=cv2.INTER_CUBIC)
        sent.append(dict(**observation, target=list(target)))
        return build(client, [dict(item, image=image)], fmt, *args, **kwargs)

    def responses(futures):
        from .quality import repeated_suffix

        answers = collect(futures)
        result = []
        for future, answer in zip(futures, answers, strict=True):
            choice = future.result().choices[0]
            if choice.message.content != answer:
                raise ValueError("Unexpected PaddleX response conversion")
            if repeated_suffix(answer, choice.finish_reason):
                sent[len(sent) - len(answers) + len(result)]["repeated_suffix"] = True
            if choice.finish_reason == "stop":
                answer = answer.removesuffix("</s>")
            result.append(answer)
        return result

    with (
        patch.object(predictor, "_doc_vlm_genai_build_request_specs", prepare_request),
        patch.object(predictor, "_doc_vlm_genai_collect_responses", responses),
    ):
        yield sent
        if len(sent) != len(crops):
            raise ValueError("Not every CPU crop reached the expanded projector")


def profile_server(command: list[str]) -> int:
    """Keep only timing and grid diagnostics from a serial synthetic trial."""
    metric = re.compile(
        rb"image_tokens->n[xy] = \d+|image_max_pixels:\s*\d+"
        rb"|encoding mtmd batch|encoding image slice|image slice encoded in \d+ ms"
        rb"|vision_us wall=\d+ attention=\d+ matmul=\d+ other=\d+"
        rb" attn_ops=\d+ matmul_ops=\d+\b|vision72 checked\b"
        rb"|decoding image batch \d+/\d+|image decoded \(batch \d+/\d+\) in \d+ ms"
        rb"|(?:prompt )?eval time\s*=\s*\d+(?:\.\d+)? ms"
        rb"|flash attention is (?:enabled|disabled)|using (?:CPU|BLAS) backend"
        rb"|n_threads(?:_batch)?\s*=\s*\d+"
    )
    start = time.monotonic()
    with subprocess.Popen(
        command,
        env={**os.environ, "LLAMA_ARG_LOG_VERBOSITY": "5"},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    ) as server:
        previous = signal.signal(signal.SIGTERM, lambda *_: server.terminate())
        try:
            for line in server.stdout:
                if match := metric.search(line):
                    print(
                        f"{time.monotonic() - start:.3f}",
                        match.group().decode("ascii"),
                        flush=True,
                    )
            return server.wait()
        finally:
            signal.signal(signal.SIGTERM, previous)
            if server.poll() is None:
                server.kill()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", action="store_true", help=profile_server.__doc__)
    args = parser.parse_args()

    root = Path("/models")
    verify(root, assets("server"))
    dest = Path("/tmp/SDM-metadata-only-2560-mmproj.gguf")
    prepare(root, dest)
    print("Verified experimental 2560 projector", DERIVED_SHA256, flush=True)
    command = [
        "llama-server",
        "--host",
        "0.0.0.0",
        "--port",
        "8080",
        "--model",
        str(root / "gguf/PaddleOCR-VL-1.8-GGUF.gguf"),
        "--mmproj",
        str(dest),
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
        os.environ.get("OCR_CPU_VL_THREADS") or "4",
    ]
    if args.profile:
        raise SystemExit(profile_server(command))
    os.execvp(command[0], command)
