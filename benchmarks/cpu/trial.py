"""Isolated CPU qualification. All standard output is JSONL."""

import hashlib
import json
import math
from contextlib import ExitStack
from html.parser import HTMLParser
from pathlib import Path
from time import perf_counter

from ocrserver import layout_filter

SERVER = "http://ocr-cpu-vl:8080/v1"
DEFAULT_CPU_THREADS = 2
THREAD_VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")


def configure_threads(count: int | None, env) -> int:
    """Set a trial-wide thread count before importing Paddle or NumPy."""
    if count is None:
        return DEFAULT_CPU_THREADS
    if count < 1:
        raise ValueError("Expected a positive CPU thread count")
    env.update(dict.fromkeys(THREAD_VARIABLES, str(count)))
    return count


def pipeline_options(
    engine: str, url: str, *, cpu_threads: int = DEFAULT_CPU_THREADS
) -> dict:
    """Select the pinned local model or the isolated trial server."""
    options = dict(
        device="cpu",
        pipeline_version="v1.8",
        cpu_threads=cpu_threads,
        layout_detection_model_dir="/models/layout",
        use_layout_deform=False,
        use_chart_recognition=False,
        use_seal_recognition=False,
        use_doc_unwarping=False,
        use_doc_orientation_classify=False,
    )
    if engine == "llama" and url == SERVER:
        options.update(
            vl_rec_backend="llama-cpp-server",
            vl_rec_server_url=url,
            vl_rec_api_model_name="PaddleOCR-VL-0.9B",
            vl_rec_max_concurrency=1,
        )
    elif engine == "native" and not url:
        options["vl_rec_model_dir"] = "/models/native"
    else:
        raise ValueError("Invalid trial engine or URL")
    return options


def predicted_grid(width: int, height: int) -> tuple[int, int]:
    """Estimate the default projector dimensions for diagnostic comparisons."""
    if min(width, height) <= 0:
        raise ValueError("Invalid crop")
    w = max(1, math.floor(width / 28 + 0.5)) * 28
    h = max(1, math.floor(height / 28 + 0.5)) * 28
    if w * h > 1_003_520:
        beta = math.sqrt(width * height / 1_003_520)
        w = max(1, math.floor(width / beta / 28)) * 28
        h = max(1, math.floor(height / beta / 28)) * 28
    elif w * h < 112_896:
        beta = math.sqrt(112_896 / (width * height))
        w = math.ceil(width * beta / 28) * 28
        h = math.ceil(height * beta / 28) * 28
    return w, h


def build_pipeline(engine, url, factory, *, cpu_threads=DEFAULT_CPU_THREADS):
    """Install the SDM overlap filter before constructing PaddleOCRVL."""
    options = pipeline_options(engine, url, cpu_threads=cpu_threads)
    layout_filter.install()
    return factory(**options)


def same_crops(first: list[dict], second: list[dict]) -> bool:
    """Require identical ordered metadata and hashes on both paths."""
    return bool(first) and first == second


class TableRows(HTMLParser):
    """Collect table cells from the recognition HTML."""

    def __init__(self):
        """Initialize the HTML parser and its row buffer."""
        super().__init__()
        self.rows = []
        self.cell = None

    def handle_starttag(self, tag, attrs):
        """Start a row or cell."""
        if tag == "tr":
            self.rows.append([])
        elif tag in ("td", "th"):
            self.cell = ""

    def handle_data(self, data):
        """Accumulate text inside cell markup."""
        if self.cell is not None:
            self.cell += data

    def handle_endtag(self, tag):
        """Finish the current cell."""
        if tag in ("td", "th") and self.cell is not None and self.rows:
            self.rows[-1].append(self.cell.strip())
            self.cell = None


def table_matches(blocks) -> bool:
    """Check the single table against the four calibration rows."""
    truth = json.loads(Path("calibration/ground_truth.json").read_bytes())
    markdown = next(
        row["ground_truth"] for row in truth if row["name"] == "simple_table"
    )
    expected = [
        [cell.strip() for cell in row.strip("|").split("|")]
        for row in markdown.splitlines()
        if "---" not in row
    ]
    tables = [b for b in blocks if b.type == "table"]
    if len(tables) != 1:
        return False
    parser = TableRows()
    parser.feed(tables[0].content)
    return parser.rows == expected


def calibration_cer(data: bytes, markdown: str) -> float | None:
    """Compare only known text fixtures with the normalized SDM reference."""
    from calibration.generate import load_ground_truth, normalize_text
    from ocrserver.autotune.gates import cer

    root = Path("calibration")
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    hashes = {f["path"]: f["sha256"] for f in manifest["fixtures"]["files"]}
    digest = hashlib.sha256(data).hexdigest()
    if digest not in hashes.values():
        return None
    truth = root / "ground_truth.json"
    if hashlib.sha256(truth.read_bytes()).hexdigest() != hashes[truth.name]:
        raise ValueError("Calibration ground truth does not match manifest")
    for item in load_ground_truth(truth):
        if item.kind == "text" and hashes[item.path] == digest:
            return cer(normalize_text(item.ground_truth), normalize_text(markdown))
    return None


def native_element_text(text, task, complete, eos):
    """Keep location and cell tokens, dropping only a proven final EOS."""
    if task in ("table", "spotting") and complete and eos:
        return text.removesuffix(eos)
    return text


def run_case(
    pipeline,
    data,
    task,
    engine,
    limit,
    dpi,
    rectify,
    *,
    native_threads=None,
    decode_threads=None,
    split_groups=False,
    expanded_projector=False,
    compact_first_pass=False,
    pad_text_strips=False,
    evaluate_element=None,
    on_group=None,
):
    """Measure one document page or isolated task without returning content."""
    started = perf_counter()
    from ocrserver.config import Settings
    from ocrserver.element_ocr import (
        DEFAULT_MIN_PIXELS,
        TASK_PROMPTS,
        load_element_image,
        max_pixels_for_task,
        preprocess_for_spotting,
        spotting_padding,
        strip_text_markers,
    )
    from ocrserver.pdf_utils import is_pdf, rasterize_pdf_bgr
    from ocrserver.pipeline_backend import PipelineBackend, rectify_for, to_bgr_ndarray

    from .probe import Probe

    if task not in TASK_PROMPTS and task != "document":
        raise ValueError("Invalid trial task")
    if (compact_first_pass or pad_text_strips) and (
        task != "document" or not expanded_projector
    ):
        raise ValueError("First-pass options require an expanded document trial")
    core = pipeline.paddlex_pipeline._pipeline
    probe = Probe(
        engine,
        limit,
        native_threads=native_threads,
        decode_threads=decode_threads,
        compact_first_pass=compact_first_pass,
    )
    facts = {}
    with ExitStack() as experiment, probe.attach(core, on_group=on_group):
        if expanded_projector:
            if engine != "llama":
                raise ValueError("Expanded projector requires llama.cpp")
            from .expanded import adapt

            facts["sent_grids"] = experiment.enter_context(
                adapt(
                    core.vl_rec_model,
                    probe.crops,
                    compact_first_pass=compact_first_pass,
                    pad_text_strips=pad_text_strips,
                )
            )
            facts["compact_first_pass"] = compact_first_pass
            facts["pad_text_strips"] = pad_text_strips
        if split_groups:
            if engine != "native":
                raise ValueError("Split attention requires native CPU inference")
            from .attention import split_attention

            facts["split_attention"] = experiment.enter_context(
                split_attention(core.vl_rec_model.infer)
            )
        if task == "document":
            page_dpi = dpi if is_pdf(data) else None
            if page_dpi:
                # The trial API is page-scoped, never silently truncate a PDF.
                from ocrserver.pdf_utils import pdf_page_count

                if pdf_page_count(data) != 1:
                    raise ValueError("Expected a single-page trial input")
                image = rasterize_pdf_bgr(data, dpi)[0]
            else:
                with load_element_image(data) as frame:
                    image = to_bgr_ndarray(frame)
            (result,) = pipeline.predict(
                image,
                temperature=0.0,
                use_layout_deform=rectify_for(rectify, page_dpi),
                max_new_tokens=limit,
            )
            backend = PipelineBackend(Settings(), "", _pipeline=pipeline)
            page = backend._extract_result(result, page_dpi, encode_images=False)
            facts["layout"] = [[b.type, b.bbox] for b in page["blocks"]]
            suspects = page["quality"]["suspects"]
            rereads = []
            for suspect in suspects:
                # Isolate one suspect to preserve the original block ID even
                # when crop preparation fails before a model request exists.
                block = suspect["block_id"]
                suspect["reread"] = "skipped"
                page["quality"]["suspects"] = [suspect]
                with probe.recovery("reread", block), ExitStack() as checks:
                    # SDM saves an accepted reread just before the form check.
                    page = backend._second_look(
                        pipeline,
                        image,
                        result,
                        page,
                        page_dpi,
                        lambda: True,
                        lambda saved: checks.enter_context(
                            probe.recovery("form_check", block)
                        ),
                        encode_images=False,
                    )
                rereads.append(page["quality"]["suspects"][0]["reread"])
            facts.update(
                block_count=len(page["blocks"]),
                table_matches=table_matches(page["blocks"]),
                rereads=rereads,
            )
        else:
            image = load_element_image(data)
            if task == "spotting":
                padding = spotting_padding(image.size) if expanded_projector else None
                image = preprocess_for_spotting(image, padding)
                if padding:
                    facts["spotting_padding"] = list(padding)
            array = to_bgr_ndarray(image)
            query = TASK_PROMPTS[task]
            limits = (DEFAULT_MIN_PIXELS, max_pixels_for_task(task))
            probe.stage = "element"
            probe.register(
                dict(images=[array], queries=[query], vlm_block_ids=[(0, 0)]), limits
            )
            kwargs = (
                dict(min_pixels=limits[0], max_pixels=limits[1])
                if engine == "native"
                else {}
            )
            (answer,) = core.vl_rec_model.predict(
                [dict(image=array, query=query)],
                temperature=0.0,
                max_new_tokens=limit,
                skip_special_tokens=task not in ("spotting", "table"),
                **kwargs,
            )
            text = answer["result"]
            if engine == "native" and task in ("table", "spotting"):
                text = native_element_text(
                    text,
                    task,
                    probe.trace.complete(),
                    core.vl_rec_model.processor.tokenizer.eos_token,
                )
            text = strip_text_markers(text).strip()
            facts["nonempty"] = bool(text)
    result = dict(
        **facts,
        crops=probe.crops,
        grids=probe.grids,
        mkl_calls=probe.mkl_calls,
        reasons=probe.trace.finish(),
        generation_complete=probe.trace.complete()
        and "skipped" not in facts.get("rereads", []),
    )
    result["inference_seconds"] = perf_counter() - started
    if task == "document":
        result["calibration_cer"] = calibration_cer(data, page["markdown"])
    elif evaluate_element is not None:
        evaluate_element(text)
    return result


def pair_matches(first: dict, second: dict) -> bool:
    """Compare two engines only when the request and actual crops agree."""
    keys = ("input_sha256", "task", "dpi", "rectify", "max_tokens")
    if first["task"] == "document" and (
        not first.get("layout") or first["layout"] != second.get("layout")
    ):
        return False
    return (
        {first["engine"], second["engine"]} == {"native", "llama"}
        and all(first[k] == second[k] for k in keys)
        and same_crops(first["crops"], second["crops"])
    )


def resources(root: Path) -> dict:
    """Read cumulative cgroup v1 or v2 counters for the current container."""

    def read(name):
        path = root / name
        return path.read_text().strip() if path.is_file() else None

    if (root / "cpu/cpu.stat").is_file():
        stats = dict(line.split() for line in read("cpu/cpu.stat").splitlines())
        quota = read("cpu/cpu.cfs_quota_us")
        period = read("cpu/cpu.cfs_period_us")
        peak = read("memory/memory.max_usage_in_bytes")
        return dict(
            cpu_quota=f"{quota} {period}" if quota and period else None,
            memory_limit=read("memory/memory.limit_in_bytes"),
            cgroup_peak=int(peak) if peak else None,
            throttled_usec=int(stats["throttled_time"]) // 1000
            if "throttled_time" in stats
            else None,
        )
    stats = dict(line.split() for line in (read("cpu.stat") or "").splitlines())
    peak = read("memory.peak")
    return dict(
        cpu_quota=read("cpu.max"),
        memory_limit=read("memory.max"),
        cgroup_peak=int(peak) if peak else None,
        throttled_usec=int(stats["throttled_usec"])
        if "throttled_usec" in stats
        else None,
    )


def main():
    """Emit one cold record followed by the requested warm replicas."""
    import argparse
    import os
    import socket
    import sys
    from contextlib import redirect_stdout
    from importlib.metadata import version

    import psutil

    from cpu.assets import assets, verify
    from cpu.offline import offline_guard
    from ocrserver.element_ocr import TASK_PROMPTS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=("native", "llama"), required=True)
    parser.add_argument("--url", default="")
    parser.add_argument("--cpu-threads", type=int, help="Paddle and BLAS threads")
    parser.add_argument("--split-attention", action="store_true")
    parser.add_argument("--expanded-projector", action="store_true")
    parser.add_argument(
        "--pad-text-strips",
        action="store_true",
        help="Add vertical margins to small, wide first-pass OCR regions",
    )
    parser.add_argument(
        "--compact-first-pass",
        action="store_true",
        help="Cap initial document crops at 640 visual tokens in the expanded trial",
    )
    parser.add_argument(
        "--decode-threads", type=int, help="Native threads after prefill"
    )
    parser.add_argument(
        "--input", type=Path, default=Path("calibration/simple_table.png")
    )
    parser.add_argument(
        "--task", choices=["document", *TASK_PROMPTS], default="document"
    )
    parser.add_argument("--dpi", type=int, choices=[200, 250], default=250)
    parser.add_argument("--rectify", choices=["on", "off", "auto"], default="off")
    parser.add_argument("--replicas", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=4096)
    args = parser.parse_args()
    pipeline_options(args.engine, args.url)
    if not args.expanded_projector or args.task != "document":
        for flag in ("compact_first_pass", "pad_text_strips"):
            if getattr(args, flag):
                parser.error(
                    f"--{flag.replace('_', '-')} requires "
                    "--expanded-projector and document"
                )
    if args.expanded_projector and args.engine != "llama":
        parser.error("--expanded-projector requires llama.cpp")
    if args.split_attention and args.engine != "native":
        parser.error("--split-attention requires native CPU inference")
    if args.decode_threads is not None and (
        args.engine != "native"
        or not args.cpu_threads
        or not 1 <= args.decode_threads <= args.cpu_threads
    ):
        parser.error("--decode-threads requires native and 1..--cpu-threads")
    try:
        threads = configure_threads(args.cpu_threads, os.environ)
    except ValueError as exc:
        parser.error(str(exc))
    if args.replicas < 1 or not 1 <= args.max_tokens <= 4096:
        parser.error("Invalid replica or token count")
    server_ip = socket.gethostbyname("ocr-cpu-vl") if args.engine == "llama" else None
    data = args.input.read_bytes()
    output = sys.stdout
    started = perf_counter()
    with redirect_stdout(sys.stderr), offline_guard(server_ip):
        verify(Path("/models"), assets("trial"))
        import paddle
        from paddleocr import PaddleOCRVL

        pipeline = build_pipeline(
            args.engine, args.url, PaddleOCRVL, cpu_threads=threads
        )
        core = pipeline.paddlex_pipeline._pipeline
        if (
            paddle.device.get_device() != "cpu"
            or core.vl_rec_model.model_name != "PaddleOCR-VL-1.8-0.9B"
        ):
            raise RuntimeError("Unexpected device or recognizer")
        startup = perf_counter() - started
        for i in range(args.replicas + 1):
            facts = run_case(
                pipeline,
                data,
                args.task,
                args.engine,
                args.max_tokens,
                args.dpi,
                args.rectify,
                native_threads=args.cpu_threads if args.engine == "native" else None,
                decode_threads=args.decode_threads,
                split_groups=args.split_attention,
                expanded_projector=args.expanded_projector,
                compact_first_pass=args.compact_first_pass,
                pad_text_strips=args.pad_text_strips,
            )
            elapsed = facts.pop("inference_seconds")
            print(
                json.dumps(
                    dict(
                        engine=args.engine,
                        cpu_threads=threads,
                        thread_env={key: os.getenv(key) for key in THREAD_VARIABLES},
                        task=args.task,
                        input_sha256=hashlib.sha256(data).hexdigest(),
                        replica=i,
                        cold=i == 0,
                        seconds=elapsed,
                        startup_seconds=startup,
                        rss=psutil.Process().memory_info().rss,
                        versions={
                            pkg: version(pkg)
                            for pkg in ("paddlepaddle", "paddleocr", "paddlex")
                        },
                        manifest_sha256=hashlib.sha256(
                            Path("cpu/models.json").read_bytes()
                        ).hexdigest(),
                        **resources(Path("/sys/fs/cgroup")),
                        dpi=args.dpi if data.startswith(b"%PDF") else None,
                        rectify=args.rectify,
                        max_tokens=args.max_tokens,
                        **facts,
                    )
                ),
                file=output,
                flush=True,
            )


if __name__ == "__main__":
    main()
