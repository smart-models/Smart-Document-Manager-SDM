"""Measure native documents and independent element requests through SDM HTTP."""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys
import time

import httpx

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from benchmark import _percentile, page_counts  # noqa: E402
from scripts import gpu_trial  # noqa: E402


@dataclass(frozen=True)
class Item:
    """One local input with its independently computed page count."""

    path: Path
    task: str
    expected: int


def page_count(path):
    """Count PDF pages. The pinned pypdfium2 has no document context manager."""
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(path)
    try:
        return len(pdf)
    finally:
        pdf.close()


def corpus(root, scenario):
    """Validate the frozen workload before making any requests."""
    docs = []
    crops = []
    if scenario != "crops":
        for path in sorted((root / "native-pdf").glob("*.pdf")):
            docs.append(Item(path, "parse", min(page_count(path), 20)))
        if len(docs) != 5 or sum(d.expected for d in docs) != 88:
            raise ValueError("Expected five native PDFs with 88 selected pages")
    if scenario != "native":
        crops = [
            Item(path, path.parent.name, 1)
            for path in sorted((root / "crops").glob("*/*.png"))
        ]
        if len(crops) != 30:
            raise ValueError("Expected thirty crops")
    return docs, crops


def repeat_crop(crops, prefix, count):
    """Select exactly one crop by SHA-256 prefix before scheduling reads."""
    if not prefix or not count or count < 1:
        raise ValueError("Expected a crop ID and positive repeat count")
    matches = [
        item
        for item in crops
        if hashlib.sha256(item.path.read_bytes()).hexdigest().startswith(prefix.lower())
    ]
    if len(matches) != 1:
        raise ValueError("Expected a unique crop ID")
    return matches * count


def warning_error(body):
    """Detect incomplete generation without retaining response content."""
    warnings = body.get("warnings", [])
    if not isinstance(warnings, list) or any(not isinstance(w, dict) for w in warnings):
        return "invalid_response"
    for code in ("generation_truncated", "generation_unverified"):
        if any(w.get("code") == code for w in warnings):
            return code
    return None


async def measure(client, item, scenario, occurrence):
    """Make exactly one POST, retaining only an opaque input ID and metrics."""
    doc = item.task == "parse"
    data = (
        {
            "max_pages": str(item.expected) if scenario == "document" else "20",
            "dpi": "250",
            "output": "both",
            "include_images": "false",
        }
        if doc
        else {"task": item.task}
    )
    payload = item.path.read_bytes()
    uid = hashlib.sha256(payload).hexdigest() + f"-{occurrence}"
    start = time.perf_counter()
    status = valid = 0
    error = None
    try:
        response = await client.post(
            "/parse" if doc else "/ocr",
            data=data,
            files={"file": (item.path.name, payload)},
        )
        status = response.status_code
        if status != 200:
            error = f"http_{status}"
        else:
            body = response.json()
            if doc:
                valid, complete = page_counts(body, item.expected)
                if not complete:
                    error = "incomplete_document"
                else:
                    error = warning_error(body)
                    for page in body["pages"]:
                        error = error or warning_error(page)
            elif not isinstance(body, dict) or not isinstance(body.get("result"), str):
                error = "invalid_result"
            else:
                error = warning_error(body)
                valid = int(error is None)
    except httpx.TimeoutException:
        error = "timeout"
    except (httpx.HTTPError, ValueError, TypeError):
        error = "invalid_response"
    return dict(
        id=uid,
        scenario=scenario,
        task=item.task,
        status=status,
        expected=item.expected,
        valid=valid,
        seconds=time.perf_counter() - start,
        error=error,
    )


def summarize(rows, seconds):
    """Keep document completeness and element latency separate from page rate."""
    docs = [r for r in rows if r["task"] == "parse"]
    valid = sum(r["valid"] for r in docs)
    latency = {}
    for task in sorted({r["task"] for r in rows}):
        times = [r["seconds"] for r in rows if r["task"] == task and not r["error"]]
        latency[task] = {
            f"p{p}": _percentile(times, p / 100) if times else None for p in (50, 95)
        }
    return dict(
        wall_seconds=seconds,
        valid_pages=valid,
        crop_reads=len(rows) - len(docs),
        crop_truncations=sum(
            r["task"] != "parse" and r["error"] == "generation_truncated" for r in rows
        ),
        complete_documents=sum(not r["error"] for r in docs),
        failed=sum(bool(r["error"]) for r in rows),
        latency_seconds=latency,
        pages_per_minute=valid * 60 / seconds if docs and seconds > 0 else None,
    )


def trial_target(args):
    """Resolve the loopback target and prove it belongs to this trial."""
    url, token, state = gpu_trial.trial_target(args)
    return url, token, state["run_identity"]


async def run(args):
    """Time one reproducible scenario with bounded clients and separate clocks."""
    if args.scenario == "document":
        if not args.pdf or not args.expected_pages or args.expected_pages < 1:
            raise ValueError("Expected a PDF and positive page count")
        if page_count(args.pdf) != args.expected_pages:
            raise ValueError("Unexpected PDF page count")
        docs, crops = [Item(args.pdf, "parse", args.expected_pages)], []
    else:
        docs, crops = corpus(args.corpus, args.scenario)
        if args.scenario == "repeat":
            crops = repeat_crop(crops, args.crop_id, args.repeat)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    url, token, before = trial_target(args)
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    rows = []
    spans = []
    async with httpx.AsyncClient(
        base_url=url, headers=headers, timeout=660, trust_env=False
    ) as client:
        response = await client.get("/health", timeout=10)
        response.raise_for_status()
        health = response.json()
        if health.get("status") != "healthy" or health.get("ocr_enabled") is False:
            raise RuntimeError("OCR unavailable")
        start = time.perf_counter()
        with (args.output_dir / "requests.jsonl").open(
            "x", encoding="utf-8"
        ) as journal:

            async def group(items):
                for i, item in items:
                    begin = time.perf_counter() - start
                    row = await measure(client, item, args.scenario, i)
                    end = time.perf_counter() - start
                    spans.append((begin, end, item.task))
                    rows.append(row)
                    journal.write(json.dumps(row) + "\n")
                    journal.flush()
                return time.perf_counter() - start

            count = args.clients if crops else 1
            tasks = list(enumerate(crops * (4 if args.scenario == "mixed" else 1)))
            elapsed = await asyncio.gather(
                group(enumerate(docs)), *(group(tasks[n::count]) for n in range(count))
            )
    if trial_target(args)[2] != before:
        raise ValueError("Trial changed during measurement")
    summary = summarize(rows, max(elapsed))
    summary["run_identity"] = before
    pdf_spans = [(a, b) for a, b, task in spans if task == "parse"]
    overlaps = [
        task
        for a, b, task in spans
        if task != "parse" and any(a < y and b > x for x, y in pdf_spans)
    ]
    summary.update(
        effective=health.get("autotune", {}).get("effective"),
        pdf_seconds=elapsed[0] if docs else None,
        crop_seconds=max(elapsed[1:]) if crops else None,
        overlapping_crops=len(overlaps),
        overlapping_ocr=overlaps.count("ocr"),
    )
    summary["complete"] = not summary["failed"] and (
        (args.scenario != "mixed" or overlaps.count("ocr") >= 20)
        and (args.scenario != "repeat" or len(overlaps) == args.repeat)
    )
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return 0 if summary["complete"] else 1


def main():
    """Execute a fresh named workload without retrying inference."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scenario",
        choices=("native", "crops", "mixed", "document", "repeat"),
        required=True,
    )
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--env-file", type=Path, default=ROOT / ".env")
    parser.add_argument("--pdf", type=Path)
    parser.add_argument("--expected-pages", type=int)
    parser.add_argument("--crop-id")
    parser.add_argument("--repeat", type=int)
    parser.add_argument("--clients", type=int, default=4)
    parser.add_argument("--corpus", type=Path, default=ROOT / "docs/corpus-1.8")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.clients < 1 or args.clients > 120:
        parser.error("--clients must be between 1 and 120")
    return asyncio.run(run(args))


if __name__ == "__main__":
    sys.exit(main())
