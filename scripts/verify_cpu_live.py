"""Collect isolated CPU API evidence. A smoke run alone cannot authorize release."""

import argparse
import base64
from collections import Counter
from contextlib import closing
import hashlib
import json
import math
import os
import re
from pathlib import Path
import statistics
import time
from uuid import uuid4

from dotenv import dotenv_values
import httpx
import pypdfium2

from benchmarks.cpu.protocol import complete_parse
from benchmarks.cpu.quality import valid_teds
from ocrserver.cpu_evidence import grid_tokens
from ocrserver.cpu_trace import generations_ok
from ocrserver.element_ocr import TASK_PROMPTS, max_pixels_for_task
from ocrserver.quality import partial_ocr
from ocrserver.schemas import RagResponse
from benchmarks.cpu.trial import TableRows
from scripts.stack_core import live_timeout

ROOT = Path(__file__).resolve().parents[1]
GROUP = (
    "engine",
    "revision",
    "projector",
    "sha256",
    "route",
    "task",
    "dpi",
    "rectify",
    "threads",
    "reread",
    "concurrency",
)
REQUIRED = {
    "omnidocbench",
    "real5",
    "geometry",
    "reread",
    "spotting-grid",
    "office",
    "tiff",
    "mcp",
    "storage-on",
    "storage-off",
    "archive-read",
    "chunk",
    "parse-chunks",
    "cpu-only-host",
    "soak",
    "rollback",
    "backend-down",
    "context-exhaustion",
    "cancellation",
    "recovery",
    "trace-disabled",
    "calibration",
    "pdf-200",
    "pdf-250",
    *(f"element-{task}" for task in TASK_PROMPTS),
    *(f"load-{n}" for n in (1, 4, 16, 20, 25)),
}


def complete_trial(structural: bool, generation: bool, checks: bool) -> bool:
    """No implicit success from a missing warning."""
    return structural is True and generation is True and checks is True


def summarize(rows: list[dict], *, wall_seconds: float | None = None) -> dict:
    """Compute throughput only within one configuration and workload."""
    if not rows or any(
        not math.isfinite(r["seconds"])
        or r["seconds"] <= 0
        or type(r["pages"]) is not int
        or r["pages"] < 1
        for r in rows
    ):
        raise ValueError("Invalid trial duration or pages")
    if any(any(r.get(k) != rows[0].get(k) for k in GROUP) for r in rows):
        raise ValueError("Mixed series")
    if wall_seconds is None and rows[0].get("concurrency", 1) > 1:
        raise ValueError("Missing wall time")
    if wall_seconds is not None and (
        not math.isfinite(wall_seconds) or wall_seconds <= 0
    ):
        raise ValueError("Invalid wall time")
    ok = [r for r in rows if r["complete"] is True]
    seconds = wall_seconds or sum(r["seconds"] for r in ok)
    return dict(
        attempts=len(rows),
        completed=len(ok),
        ppm=60 * sum(r["pages"] for r in ok) / seconds if ok else None,
    )


def distribution(rows, *, wall_seconds=None):
    """Keep failures in the denominator and avoid sparse tail estimates."""
    stats = summarize(rows, wall_seconds=wall_seconds)
    stats["completion_rate"] = stats["completed"] / stats["attempts"]
    times = [r["seconds"] for r in rows if r["complete"] is True]
    if times:
        stats["median"] = statistics.median(times)
    if len(times) >= 2:
        low, _, high = statistics.quantiles(times, n=4, method="inclusive")
        stats["iqr"] = high - low
    if len(times) >= 100:
        stats["p95"] = statistics.quantiles(times, n=100, method="inclusive")[94]
    return stats


def _check(check):
    if check.get("decision") not in ("kept", "rejected"):
        return False
    actual = check.get("sent_tokens")
    if type(actual) is not int or not 0 < actual <= 2560:
        return False
    if check.get("kind") in ("form_check", "footnote_overlap"):
        return check.get("isolated") is True and actual <= 1280
    if check.get("kind") not in ("cut_repetition", "repeated_rows", "low_density"):
        return False
    before = check.get("original_tokens")
    return type(before) is int and 0 < before < actual


def verify_trace(row, key, route, pages):
    """Check page coverage, generation identities and observed visual budgets."""
    if (
        row.get("id") != key
        or row.get("route") != route
        or len(row.get("pages", [])) != pages
    ):
        return False, False
    if route != "/ocr":
        batches = row.get("batches", [])
        if any(b["stage"] not in ("sent", "admitted", "completed") for b in batches):
            return False, False
        for stage in ("admitted", "sent", "completed"):
            if [
                i for b in batches if b["stage"] == stage for i in b["indices"]
            ] != list(range(pages)):
                return False, False
    checks = True
    for index, page in enumerate(row["pages"]):
        if page.get("index") != index:
            return False, False
        expected = page["expected"]
        if len(set(expected)) != len(expected) or not generations_ok(
            set(expected),
            list(page["events"].items()),
            empty_page=route != "/ocr" and page.get("verified_empty") is True,
        ):
            return False, False
        grids = page.get("grids", {})
        if set(grids) != set(expected):
            checks = False
            continue
        if route == "/ocr":
            if expected != ["element"] or page["checks"]:
                return False, False
            tokens = grids["element"]
            task = row.get("task")
            if (
                task not in TASK_PROMPTS
                or type(tokens) is not int
                or not 0 < tokens * 784 <= max_pixels_for_task(task)
            ):
                checks = False
            continue
        blocks = page.get("blocks", {})
        if set(blocks) != set(expected):
            checks = False
            continue
        required = set()
        positions = set()
        first_blocks = set()
        for event in expected:
            block = blocks[event]
            if type(block) is not int or block < 0:
                return False, False
            first = re.fullmatch(rf"first:{index}:[1-9]\d*:(0|[1-9]\d*)", event)
            if first:
                if first[1] in positions or block in first_blocks:
                    return False, False
                positions.add(first[1])
                first_blocks.add(block)
            else:
                if event not in (
                    f"reread:{index}:{block}",
                    f"form_check:{index}:{block}",
                ):
                    return False, False
                required.add(event)
            if type(grids[event]) is not int or not 0 < grids[event] <= (
                640 if first else 2560
            ):
                checks = False
        by_event = {c.get("event"): c for c in page["checks"]}
        if set(by_event) != required or len(page["checks"]) != len(required):
            checks = False
            continue
        for check in page["checks"]:
            event, source = check.get("event"), check.get("source")
            if (
                event not in required
                or source not in grids
                or not source.startswith("first:")
                or blocks[source] != blocks[event]
                or check.get("original_tokens") != grids[source]
                or check.get("sent_tokens") != grids[event]
                or (check.get("kind") == "form_check")
                != event.startswith("form_check:")
                or not _check(check)
            ):
                checks = False
                continue
            if check["kind"] == "form_check":
                reread = f"reread:{index}:{blocks[event]}"
                parent = by_event.get(reread, {})
                offsets = page.get("offsets", {})
                order = [offsets.get(k) for k in (source, reread, event)]
                if (
                    parent.get("source") != source
                    or parent.get("kind") != "cut_repetition"
                    or parent.get("decision") != "kept"
                    or not all(type(n) is int for n in order)
                    or not 0 <= order[0] < order[1] < order[2]
                ):
                    checks = False
    return True, checks


def release_errors(expected, rows, evidence):
    """Audit the acceptance manifest independently of measurement speed."""
    errors = []
    if not REQUIRED.issubset(expected) or len(set(expected)) != len(expected):
        errors.append("Incomplete or duplicate acceptance matrix")
    if Counter(r["id"] for r in rows) != Counter(expected):
        errors.append("Missing, unexpected or duplicate observations")
    for field in ("complete", "trace_ok", "quality_ok"):
        if not rows or any(r.get(field) is not True for r in rows):
            errors.append("Failed or missing " + field)
    for field in ("qualified", "gpu_equivalent", "host_without_nvidia", "resources_ok"):
        if evidence.get(field) is not True:
            errors.append("Missing " + field)
    if not re.fullmatch("[0-9a-f]{40}", evidence.get("gpu_revision") or ""):
        errors.append("Missing GPU reference")
    duration = evidence.get("duration_seconds", 0)
    if not math.isfinite(duration) or duration < 3600:
        errors.append("Missing 60 minute soak")
    return errors


def campaign_errors(protocol, evidence, rows):
    """Bind independently collected observations to the frozen inputs and HTTP run."""
    errors = release_errors(
        protocol.get("expected", []), evidence.get("observations", []), evidence
    )
    fingerprint = hashlib.sha256(
        json.dumps(protocol, sort_keys=True).encode()
    ).hexdigest()
    if evidence.get("protocol_sha256") != fingerprint:
        errors.append("Missing or different frozen protocol")
    counts = protocol.get("expected_counts")
    if (
        not isinstance(counts, dict)
        or set(counts) != set(protocol.get("expected", []))
        or any(type(n) is not int or n < 1 for n in counts.values())
    ):
        errors.append("Invalid frozen case counts")
        counts = {}
    for field in ("model_sha256", "references_sha256"):
        digest = protocol.get(field)
        if (
            not isinstance(digest, str)
            or not re.fullmatch("[0-9a-f]{64}", digest)
            or evidence.get(field) != digest
        ):
            errors.append("Missing or different " + field)
    requests = [r["id"] for r in rows]
    if (
        not rows
        or evidence.get("requests") != requests
        or len(set(requests)) != len(requests)
    ):
        errors.append("Missing or stale request IDs")
    build = protocol.get("build")
    if not re.fullmatch("[0-9a-f]{64}", build or ""):
        errors.append("Missing build fingerprint")
    observations = evidence.get("observations", [])
    requests_sha256 = hashlib.sha256("\n".join(requests).encode()).hexdigest()
    seen = set()
    traces = set()
    for r in rows + observations:
        key = r.get("request_id", r["id"])
        trace = r.get("trace_sha256")
        seconds = r.get("seconds")
        if (
            not re.fullmatch("[0-9a-f]{32}", key or "")
            or key in seen
            or not re.fullmatch("[0-9a-f]{64}", trace or "")
            or trace in traces
            or r.get("build") != build
            or r.get("protocol_sha256") != fingerprint
            or type(seconds) not in (int, float)
            or not math.isfinite(seconds)
            or seconds <= 0
        ):
            errors.append("Unbound or duplicate measurement")
        seen.add(key)
        traces.add(trace)
    for r in observations:
        count = r.get("expected_count")
        if (
            not r.get("request_id")
            or r.get("requests_sha256") != requests_sha256
            or not re.fullmatch("[0-9a-f]{64}", r.get("input_sha256") or "")
            or protocol.get("inputs", {}).get(r["id"]) != r["input_sha256"]
            or type(count) is not int
            or count != counts.get(r["id"])
            or type(r.get("observed_count")) is not int
            or count != r["observed_count"]
            or type(r.get("errors")) is not int
            or r["errors"] != 0
            or (r["id"] == "soak" and (r.get("seconds") or 0) < 3600)
        ):
            errors.append("Missing case measurements for " + r["id"])
    if any(
        r.get("status") != 200
        or r.get("structural_complete") is not True
        or r.get("payload_complete") is not True
        or r.get("trace_ok") is not True
        for r in rows
    ):
        errors.append("Incomplete HTTP measurements")
    if not rows or protocol.get("fixtures") != {
        r["fixture"]: r["sha256"] for r in rows
    }:
        errors.append("Calibration inputs differ")
    if any(r["complete"] is not True or r["quality_ok"] is not True for r in rows):
        errors.append("Calibration quality failed or unverified")
    reference = protocol.get("gpu", {})
    scores = evidence.get("cpu", {})
    for task in (
        "ocr",
        "seal",
        "table",
        "chart",
        "formula",
        "spotting",
        "omnidocbench",
        "real5",
    ):
        a, b = reference.get(task), scores.get(task)
        if task == "table" and not (valid_teds(a) and valid_teds(b)):
            errors.append("Invalid TEDS")
            continue
        if not all(
            type(x) in (float, int) and math.isfinite(x) and x >= 0 for x in (a, b)
        ):
            errors.append("Missing scores for " + task)
            continue
        if task in ("ocr", "seal"):
            good = b <= a + 0.005
        else:
            good = b >= a - (0.01 if task == "table" else 0)
        if not good:
            errors.append("Quality regression for " + task)
    return errors


def _structural(route, response, n):
    if response.status_code != 200:
        return False
    payload = response.json()
    if route == "/parse":
        return complete_parse(200, payload, n)
    if route == "/ocr":
        text = payload.get("result")
        return (
            isinstance(text, str) and bool(text.strip()) and not payload.get("warnings")
        )
    chunks = RagResponse.model_validate(payload).chunks
    if not chunks or response.headers.get("X-OCR-Scope") not in (
        None,
        "complete_document",
    ):
        return False
    context = chunks[0].document_context
    if (
        not context
        or context.scope.kind != "complete_document"
        or context.scope.total_pages != n
        or context.scope.selected_pages != list(range(1, n + 1))
    ):
        return False
    return all(
        c.source_spans
        and (not c.document_context or c.document_context.scope == context.scope)
        and all(
            1 <= s.page <= n
            and s.start < s.end
            and s.text_start < s.text_end <= len(c.text)
            for s in c.source_spans
        )
        for c in chunks
    ) and not partial_ocr(
        (
            d.code
            for c in chunks
            for d in c.diagnostics
            + (c.document_context.diagnostics if c.document_context else [])
        ),
        failed_page=False,
    )


def fixtures():
    """Freeze the eight local fixtures before making the first request."""
    directory = ROOT / "calibration"
    for item in json.loads((directory / "manifest.json").read_text())["fixtures"][
        "files"
    ]:
        path = directory / item["path"]
        if path.suffix not in (".pdf", ".png"):
            continue
        if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError("Calibration hash mismatch")
        pdf = path.suffix == ".pdf"
        count = 1
        if pdf:
            with closing(pypdfium2.PdfDocument(path)) as doc:
                count = len(doc)
        for dpi in (250, 200) if pdf else (None,):
            yield dict(
                route="/parse",
                task="document",
                dpi=dpi,
                fixture=path.name,
                pages=count,
                sha256=item["sha256"],
            )
        if path.name == "simple_table.png":
            for task in ("table", "chunks"):
                yield dict(
                    route="/ocr" if task == "table" else "/parse/chunks",
                    task=task,
                    dpi=None,
                    fixture=path.name,
                    pages=1,
                    sha256=item["sha256"],
                )


def cases():
    """Assign fresh request IDs only at collection time."""
    for fixture in fixtures():
        yield dict(fixture, id=uuid4().hex)


def _table_quality(route, payload):
    """Match the four rows after decoding the route's representation."""
    if route == "/parse":
        tables = [
            b["content"] for b in payload["pages"][0]["blocks"] if b["type"] == "table"
        ]
        if len(tables) != 1:
            return False
        text = tables[0]
    elif route == "/ocr":
        text = payload["result"]
    else:
        text = "\n".join(c["text"] for c in payload["chunks"])

    def rows(markdown):
        if markdown.startswith("<fcel>"):
            if not markdown.endswith("<nl>"):
                return []
            return [
                line.split("<fcel>")[1:] if line.startswith("<fcel>") else []
                for line in markdown[:-4].split("<nl>")
            ]
        if "<table" in markdown.lower():
            parser = TableRows()
            parser.feed(markdown)
            return parser.rows
        return [
            [v.strip() for v in line.strip().strip("|").split("|")]
            for line in markdown.splitlines()
            if "|" in line and "---" not in line
        ]

    truth = json.loads((ROOT / "calibration/ground_truth.json").read_bytes())
    return rows(text) == rows(
        next(c["ground_truth"] for c in truth if c["name"] == "simple_table")
    )


def measure(client, case, folder):
    """Discard responses after checking the relevant route contract."""
    key = case["id"]
    data = (ROOT / "calibration" / case["fixture"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != case["sha256"]:
        raise ValueError("Input changed")
    payload = {
        "pdf_base64" if case["dpi"] else "image_base64": base64.b64encode(data).decode()
    }
    route = case["route"]
    if route == "/parse":
        payload.update(output="both", max_pages=case["pages"])
        if case["dpi"]:
            payload.update(dpi=case["dpi"])
    elif route == "/ocr":
        payload.update(task=case["task"])
    else:
        payload.update(options={"max_tokens": 512})
    start = time.monotonic()
    structural = payload_complete = generation = checks = False
    result = dict(case, quality_ok=None)
    try:
        response = client.post(route, json=payload, headers={"X-SDM-Trial": key})
        result["status"] = response.status_code
        structural = _structural(route, response, case["pages"])
        payload_complete = structural
        if structural and route == "/parse":
            payload = response.json()
            payload_complete = not partial_ocr(
                (w["code"] for w in payload.get("warnings", [])), failed_page=False
            )
            result["page_hashes"] = [
                hashlib.sha256(" ".join(page["markdown"].split()).encode()).hexdigest()
                for page in payload["pages"]
            ]
        if structural and case["fixture"] == "simple_table.png":
            result["quality_ok"] = _table_quality(route, response.json())
        raw = (folder / (key + ".jsonl")).read_bytes()
        trace = json.loads(raw, object_pairs_hook=_unique)
        result["build"] = trace.get("build")
        result["trace_sha256"] = hashlib.sha256(raw).hexdigest()
        generation, checks = verify_trace(trace, key, route, case["pages"])
        result["reasons"] = dict(
            Counter(v for p in trace["pages"] for v in p["events"].values())
        )
        result["rereads"] = dict(
            Counter(c["decision"] for p in trace["pages"] for c in p["checks"])
        )
    except (
        httpx.HTTPError,
        OSError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
    ) as exc:
        result["error"] = type(exc).__name__
    return dict(
        result,
        seconds=time.monotonic() - start,
        structural_complete=structural,
        payload_complete=payload_complete,
        generation_complete=generation,
        required_checks_ok=checks,
        trace_ok=generation and checks,
        complete=complete_trial(payload_complete, generation, checks),
    )


def _unique(items):
    result = dict(items)
    if len(items) != len(result):
        raise ValueError("Duplicate JSON key")
    return result


def collect(out, protocol, fingerprint, smoke):
    """Write calibration inputs and observations once per output directory."""
    if (out / "risultati.jsonl").exists() or (out / "attesi.json").exists():
        raise FileExistsError("Use --evaluate-only for existing measurements")
    config = {**dotenv_values(ROOT / ".env"), **os.environ}
    url = config.get("OCR_API_BASE_URL") or "http://127.0.0.1:" + (
        config.get("OCR_SERVER_PORT") or "8020"
    )
    token = config.get("UPSTREAM_CLIENT_TOKEN")
    matrix = [c for c in cases() if not smoke or c["fixture"] == "simple_table.png"]

    with (out / "attesi.json").open("x", encoding="utf-8") as file:
        json.dump(matrix, file, indent=2)
    errors = []
    folder = out / "traces"
    headers = {"Authorization": "Bearer " + token} if token else {}
    with httpx.Client(
        base_url=url,
        headers=headers,
        timeout=live_timeout(dict(config, OCR_CPU_ONLY="true")),
        trust_env=False,
    ) as client:
        try:
            response = client.get("/health", timeout=5)
            response.raise_for_status()
            health = response.json()
            if (
                health.get("status") != "healthy"
                or health.get("inference_backend") != "llama.cpp"
                or health.get("backend_status") != "reachable"
            ):
                errors.append("CPU backend unavailable")
        except (httpx.HTTPError, ValueError):
            errors.append("Health probe failed")
        if not folder.is_dir():
            errors.append("Missing trace directory")
        if not errors:
            with (out / "risultati.jsonl").open("x", encoding="utf-8") as file:
                for case in matrix:
                    row = measure(client, case, folder)
                    row["protocol_sha256"] = fingerprint
                    if row["complete"] and row["quality_ok"] is None:
                        # Additional calibration cases need an exact, pre-frozen
                        # comparison of the normalized page content.
                        key = f"{case['fixture']}@{case['dpi']}"
                        expected = protocol.get("page_hashes", {}).get(key)
                        if expected:
                            row["quality_ok"] = row.get("page_hashes") == expected
                    file.write(json.dumps(row) + "\n")
                    file.flush()
    return errors


def _processor_log(folder):
    """Index the private server's original axis pairs by byte offset."""
    records = {}
    path = folder / "grids.log"
    if path.exists():
        with path.open("rb") as stream:
            while True:
                offset = stream.tell()
                x = stream.readline()
                if not x:
                    break
                tokens = grid_tokens((x + stream.readline()).replace(b"\r\n", b"\n"))
                if not tokens:
                    raise ValueError("Invalid processor grid")
                records[offset] = tokens
    return records


def evaluate(out, protocol, evidence, errors):
    """Reconcile saved inputs, outcomes, raw processor grids and independent runs."""
    matrix = json.loads((out / "attesi.json").read_bytes(), object_pairs_hook=_unique)
    results = out / "risultati.jsonl"
    rows = (
        [
            json.loads(line, object_pairs_hook=_unique)
            for line in results.read_bytes().splitlines()
        ]
        if results.exists()
        else []
    )
    expected = list(fixtures())
    smoke = len(matrix) != len(expected)
    if smoke:
        expected = [f for f in expected if f["fixture"] == "simple_table.png"]
    keys = [case["id"] for case in matrix]
    if (
        len(set(keys)) != len(keys)
        or [r["id"] for r in rows] != keys
        or [{k: v for k, v in c.items() if k != "id"} for c in matrix] != expected
    ):
        errors.append("Missing or different calibration observations")
    folder = out / "traces"
    if {p.stem for p in folder.glob("*.jsonl")} != set(keys):
        errors.append("Missing or unexpected traces")
    processor = _processor_log(folder)
    previous = -1
    for case, row in zip(matrix, rows):
        key = case["id"]
        ok = False
        if re.fullmatch("[a-f0-9]{32}", key) and all(
            row.get(k) == v for k, v in case.items()
        ):
            try:
                raw = (folder / (key + ".jsonl")).read_bytes()
                trace = json.loads(raw, object_pairs_hook=_unique)
                generation, checks = verify_trace(
                    trace, key, case["route"], case["pages"]
                )
                offsets = []
                for page in trace["pages"]:
                    if set(page.get("offsets", {})) != set(page["expected"]):
                        checks = False
                    for event in page["expected"]:
                        offset = page["offsets"][event]
                        if (
                            type(offset) is not int
                            or offset <= previous
                            or processor.pop(offset) != page["grids"][event]
                        ):
                            checks = False
                        offsets.append(offset)
                previous = max(offsets, default=previous)
                ok = (
                    hashlib.sha256(raw).hexdigest() == row.get("trace_sha256")
                    and trace.get("build") == row.get("build") == protocol.get("build")
                    and (case["route"] != "/ocr" or trace.get("task") == case["task"])
                    and row.get("status") == 200
                    and row.get("payload_complete") is True
                    and row.get("complete") is True
                    and row.get("generation_complete") is True
                    and row.get("required_checks_ok") is True
                    and complete_trial(
                        row.get("structural_complete"), generation, checks
                    )
                )
            except (OSError, ValueError, TypeError, KeyError, AttributeError):
                pass
        if not ok:
            errors.append("Incomplete calibration")
        if case["fixture"] != "simple_table.png":
            hashes = protocol.get("page_hashes", {}).get(
                f"{case['fixture']}@{case['dpi']}"
            )
            if (
                not hashes
                or hashes != row.get("page_hashes")
                or len(hashes) != case["pages"]
            ):
                errors.append("Missing or different page reference")
    if processor:
        errors.append("Unmatched processor grids")
    observations = evidence.get("observations", [])
    if {p.stem for p in (out / "prove").glob("*.json")} != {
        r.get("request_id") for r in observations
    }:
        errors.append("Missing or unexpected case evidence")
    for record in observations:
        request = record.get("request_id", "")
        if not re.fullmatch("[a-f0-9]{32}", request):
            errors.append("Missing measurement ID")
            continue
        try:
            raw = (out / "prove" / (request + ".json")).read_bytes()
            if hashlib.sha256(raw).hexdigest() != record.get(
                "trace_sha256"
            ) or json.loads(raw, object_pairs_hook=_unique) != {
                k: v for k, v in record.items() if k != "trace_sha256"
            }:
                errors.append("Different case evidence")
        except OSError:
            errors.append("Missing case evidence")
    if not rows or any(not r["complete"] for r in rows):
        errors.append("Incomplete calibration")
    if smoke:
        errors.append("Smoke only")

    errors.extend(campaign_errors(protocol, evidence, rows))
    return rows


def _record_evaluation(out, report, decision, code):
    history = out / "valutazioni"
    history.mkdir(exist_ok=True)
    number = 1 + max(
        (int(p.name) for p in history.iterdir() if p.name.isdigit()), default=0
    )
    target = history / f"{number:04d}"
    target.mkdir()
    paths = [
        out / name
        for name in (
            "protocollo.json",
            "misure.json",
            "attesi.json",
            "risultati.jsonl",
            "traces/grids.log",
        )
    ]
    paths.extend((out / "traces").glob("*.jsonl"))
    paths.extend((out / "prove").glob("*.json"))
    hashes = {}
    for path in sorted(paths):
        if path.is_file():
            with path.open("rb") as stream:
                hashes[path.relative_to(out).as_posix()] = hashlib.file_digest(
                    stream, "sha256"
                ).hexdigest()
    (target / "manifest.json").write_text(
        json.dumps({"exit": code, "inputs": hashes}, indent=2), encoding="utf-8"
    )
    for directory in (target, out):
        (directory / "valutazione.json").write_text(report, encoding="utf-8")
        (directory / "decisione.md").write_text(decision, encoding="utf-8")


def main(argv=None):
    """Report a release verdict without changing closed measurements."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--evaluate-only",
        action="store_true",
        help="Recheck saved evidence without HTTP",
    )
    mode.add_argument(
        "--smoke", action="store_true", help="Only exercise the calibration table"
    )
    args = parser.parse_args(argv)
    out = args.output
    if not args.evaluate_only:
        out.mkdir(parents=True, exist_ok=True)
    elif not out.is_dir():
        parser.error("Missing measurement directory")

    def read(name):
        path = out / name
        return (
            json.loads(path.read_bytes(), object_pairs_hook=_unique)
            if path.is_file()
            else {}
        )

    rows = []
    errors = []
    try:
        protocol = read("protocollo.json")
        if not args.evaluate_only:
            fingerprint = hashlib.sha256(
                json.dumps(protocol, sort_keys=True).encode()
            ).hexdigest()
            errors.extend(collect(out, protocol, fingerprint, args.smoke))
        rows = evaluate(out, protocol, read("misure.json"), errors)
    except (
        OSError,
        ValueError,
        OverflowError,
        TypeError,
        KeyError,
        AttributeError,
        IndexError,
    ) as exc:
        errors.append("Invalid measurement set: " + type(exc).__name__)
    errors = list(dict.fromkeys(errors))
    report = json.dumps(
        dict(
            engine="llama.cpp",
            attempts=len(rows),
            complete=sum(r.get("complete") is True for r in rows),
            errors=errors,
        ),
        indent=2,
    )
    decision = "NO GO" if errors else "GO"
    _record_evaluation(
        out,
        report,
        "# " + decision + "\n\n" + "\n".join("- " + e for e in errors) + "\n",
        int(bool(errors)),
    )
    print(decision, *errors, sep="\n")
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
