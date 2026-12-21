"""Verify benchmark sampling, metrics, resumability and result naming."""

from __future__ import annotations

import asyncio
import hashlib
import json
from argparse import Namespace
from pathlib import Path

import httpx
import pytest
import yaml

import benchmark
from benchmark import (
    Sample,
    _real5_output_name,
    parse_vllm_metrics,
    prepare_split,
    stratified_tuning_names,
    summarize_run,
    validate_run_args,
    write_eval_config,
)


def _samples(root: Path, count: int = 20) -> list[Sample]:
    return [
        Sample(
            image_name=f"page-{index}.png",
            image_path=root / f"page-{index}.png",
            subset="base" if index < 15 else "hard",
            language="english" if index % 2 else "chinese",
            layout="single" if index % 3 else "double",
            data_source="book" if index % 4 else "paper",
        )
        for index in range(count)
    ]


def test_stratified_split_is_deterministic_and_disjoint(tmp_path: Path) -> None:
    samples = _samples(tmp_path)
    first = stratified_tuning_names(samples, 7, "seed")
    second = stratified_tuning_names(list(reversed(samples)), 7, "seed")
    holdout = {
        sample.image_name for sample in samples if sample.image_name not in first
    }
    assert first == second
    assert len(first) == 7
    assert first.isdisjoint(holdout)
    assert first | holdout == {sample.image_name for sample in samples}


def test_prepare_split_validates_and_writes_manifest(tmp_path: Path) -> None:
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    annotations = []
    for sample in _samples(image_dir, 10):
        sample.image_path.write_bytes(b"image")
        annotations.append(
            {
                "page_info": {
                    "image_path": sample.image_name,
                    "page_attribute": {
                        "subset": sample.subset,
                        "language": sample.language,
                        "layout": sample.layout,
                        "data_source": sample.data_source,
                    },
                }
            }
        )
    (tmp_path / "OmniDocBench.json").write_text(json.dumps(annotations))
    output = tmp_path / "split.json"
    manifest = prepare_split(tmp_path, output, 3, "seed", "revision")
    assert manifest["counts"] == {"full": 10, "tuning": 3, "holdout": 7}
    assert set(manifest["tuning"]).isdisjoint(manifest["holdout"])
    assert output.is_file()


def test_summarize_uses_latest_record_per_image(tmp_path: Path) -> None:
    (tmp_path / "predictions").mkdir()
    (tmp_path / "responses").mkdir()
    for name in ("a", "b"):
        (tmp_path / "predictions" / f"{name}.md").write_text("content")
        (tmp_path / "responses" / f"{name}.json").write_text(
            json.dumps({"pages": [{"markdown": "content"}]})
        )
    (tmp_path / "run.json").write_text(
        json.dumps(
            {
                "selected": 2,
                "wall_seconds": 4.0,
                "gpu_run": {"samples": 1},
                "timing_version": 2,
                "segment_open": False,
                "timing_complete": True,
                "segments": [
                    {
                        "id": "s1",
                        "verified": True,
                        "pending_at_start": 2,
                        "images": ["a.png", "b.png"],
                        "wall_seconds": 3,
                    },
                    {
                        "id": "s2",
                        "verified": True,
                        "pending_at_start": 1,
                        "images": ["a.png"],
                        "wall_seconds": 1,
                    },
                ],
            }
        )
    )
    records = [
        {
            "image": "a.png",
            "segment_id": "s1",
            "status": 500,
            "elapsed_seconds": 2,
            "error": "old",
        },
        {
            "image": "a.png",
            "segment_id": "s2",
            "status": 200,
            "elapsed_seconds": 1,
            "error": None,
        },
        {
            "image": "b.png",
            "segment_id": "s1",
            "status": 200,
            "elapsed_seconds": 3,
            "error": None,
        },
    ]
    (tmp_path / "requests.jsonl").write_text(
        "\n".join(json.dumps(record) for record in records)
    )
    summary = summarize_run(tmp_path)
    assert summary["successful"] == 2
    assert summary["failed"] == 0
    assert summary["pages_per_minute"] == 30.0
    assert summary["latency_seconds"]["p95"] == 3.0


def test_eval_config_can_disable_cdm(tmp_path: Path) -> None:
    output = tmp_path / "eval.yaml"
    predictions = tmp_path / "predictions"
    predictions.mkdir()
    (predictions / "page-1.md").write_text("prediction", encoding="utf-8")
    ground_truth = tmp_path / "ground-truth.json"
    ground_truth.write_text(
        json.dumps(
            [
                {"page_info": {"image_path": "images/page-1.png"}},
                {"page_info": {"image_path": "images/page-2.png"}},
            ]
        ),
        encoding="utf-8",
    )

    write_eval_config(
        ground_truth,
        predictions,
        output,
        include_cdm=False,
    )

    config = yaml.safe_load(output.read_text(encoding="utf-8"))["end2end_eval"]
    assert config["metrics"]["display_formula"] == {"metric": ["Edit_dist"]}
    assert (
        config["dataset"]["prediction"]["data_path"] == predictions.resolve().as_posix()
    )
    subset = json.loads((tmp_path / "ground-truth-subset.json").read_text())
    assert subset == [{"page_info": {"image_path": "images/page-1.png"}}]


def test_parse_vllm_metrics_aggregates_label_series():
    metrics = """
# HELP vllm:request_success_total Completed requests.
vllm:request_success_total{finished_reason="stop"} 4
vllm:request_success_total{finished_reason="length"} 1
vllm:prompt_tokens_total{engine="0"} 123
vllm:kv_cache_usage_perc{engine="0"} 0.5
"""

    parsed = parse_vllm_metrics(metrics)

    assert parsed["vllm:request_success_total"] == 5.0
    assert parsed["vllm:prompt_tokens_total"] == 123.0
    assert "vllm:kv_cache_usage_perc" not in parsed


def test_real5_output_names_are_short_stable_and_condition_specific():
    source = "a very long unicode document ä¸­æ–‡_page_001.png"

    first = _real5_output_name("skew", source)
    second = _real5_output_name("warping", source)

    assert first == _real5_output_name("skew", source)
    assert first.startswith("skew__")
    assert first.endswith(".png")
    assert first != second
    assert len(first) < 40


def run_args(**updates):
    return Namespace(
        **(
            {
                "concurrency": 1,
                "limit": 0,
                "warmup": 0,
                "timeout": 30.0,
                "gpu_sample_interval": 0.5,
                "dpi": 200,
                "source_dpi": 200,
            }
            | updates
        )
    )


@pytest.mark.parametrize(
    "key,value",
    [
        ("concurrency", 0),
        ("limit", -1),
        ("warmup", -1),
        ("timeout", 0),
        ("timeout", float("nan")),
        ("gpu_sample_interval", float("inf")),
        ("dpi", 0),
        ("source_dpi", -1),
    ],
)
@pytest.mark.asyncio
async def test_invalid_run_arguments_fail_before_io(key, value):
    args = run_args(**{key: value})
    with pytest.raises(ValueError, match=key):
        await benchmark.run_benchmark(args)


def test_zero_limit_means_no_limit():
    validate_run_args(run_args(limit=0))


@pytest.fixture
def benchmark_env(tmp_path, monkeypatch):
    dataset = tmp_path / "dataset"
    images = dataset / "images"
    images.mkdir(parents=True)
    samples = _samples(images, 2)
    annotations = []
    for sample in samples:
        sample.image_path.write_bytes(b"image")
        annotations.append({"page_info": {"image_path": sample.image_name}})
    annotation = dataset / "OmniDocBench.json"
    annotation.write_text(json.dumps(annotations), encoding="utf-8")
    split = tmp_path / "split.json"
    split.write_text(
        json.dumps(
            {
                "annotation_sha256": hashlib.sha256(
                    annotation.read_bytes()
                ).hexdigest(),
                "source_revision": "fake",
            }
        ),
        encoding="utf-8",
    )
    args = run_args(
        dataset_root=str(dataset),
        split_manifest=str(split),
        split="full",
        output_dir=str(tmp_path / "run"),
        url="http://api",
        token="",
        input_format="image",
        order_seed=1,
        vllm_metrics_url="http://api/metrics",
        resume=True,
    )
    monitors = []

    class Monitor:
        def __init__(self, _interval):
            self.started = False
            self.stopped = False
            monitors.append(self)

        def start(self):
            self.started = True

        def freeze(self):
            self.frozen = True

        def stop(self):
            self.stopped = True
            return {"samples": 0}

    monkeypatch.setattr(benchmark, "GpuMonitor", Monitor)
    monkeypatch.setattr(benchmark, "_nvidia_snapshot", lambda: {"available": False})
    return args, monitors


async def test_sampling_stops_before_untimed_metrics(benchmark_env, monkeypatch):
    args, monitors = benchmark_env

    async def metrics(*args):
        if monitors:
            assert monitors[0].frozen
        return {}

    async def post(request):
        return httpx.Response(200, json={"pages": [{"page": 1, "markdown": "ok"}]})

    monkeypatch.setattr(benchmark, "_fetch_vllm_snapshot", metrics)
    mock_http(monkeypatch, post)
    await benchmark.run_benchmark(args)
    assert monitors[0].stopped


def test_monitor_counts_failed_polls_by_uuid_and_discards_late_samples(monkeypatch):
    monitor = benchmark.GpuMonitor(0.001)
    monitor.uuids = ["A", "B"]
    polls = iter(
        ["0,A,10,5\n1,B,20,1", "1,B,N/A,20\n0,A,12,8", "0,A,11,0", "fail", "late"]
    )

    def run(*args, **kwargs):
        value = next(polls)
        if value == "fail":
            raise OSError
        if value == "late":
            monitor.freeze()
            value = "0,A,999,1"
        return Namespace(stdout=value)

    monkeypatch.setattr(benchmark.subprocess, "run", run)
    monitor._run()
    devices = monitor.stop()["devices"]
    assert devices["A"]["peak_memory_mib"] == 12
    for uuid, missing in (("A", 1), ("B", 3)):
        assert devices[uuid]["polls"] == 4
        assert devices[uuid]["missing"] == missing
        assert devices[uuid]["samples"] == 4 - missing


def test_telemetry_needs_closed_nonempty_consistent_series():
    stats = {"polls": 1, "missing": 0, "samples": 1, "series": [[20, 3]]}
    devices = {"A": stats, "B": stats}
    run = {"gpu_uuids": ["A", "B"], "segments": [{"gpu_run": {"devices": devices}}]}
    check = benchmark._gpu_samples_complete
    assert check(run, True)
    assert not check(run, False)
    assert not check({**run, "segments": []}, True)
    for change in (
        {"polls": 2},
        {"missing": 1},
        {"series": []},
        {"series": [[1, 200]]},
    ):
        devices["B"] = {**stats, **change}
        assert not check(run, True)
    del devices["B"]
    assert not check(run, True)


def mock_http(monkeypatch, post):
    factory = httpx.AsyncClient

    async def handler(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "healthy"})
        if request.url.path == "/metrics":
            return httpx.Response(200, text="")
        return await post(request)

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kwargs: factory(transport=transport, **kwargs)
    )


@pytest.mark.asyncio
async def test_empty_valid_ocr_is_completed_and_resume_skips_it(
    benchmark_env, monkeypatch
):
    args, monitors = benchmark_env
    calls = []

    async def post(request):
        calls.append(request)
        return httpx.Response(200, json={"pages": [{"page": 1, "markdown": ""}]})

    mock_http(monkeypatch, post)
    await benchmark.run_benchmark(args)
    await benchmark.run_benchmark(args)
    assert len(calls) == 2
    assert all(monitor.stopped for monitor in monitors)
    records = benchmark._request_records(Path(args.output_dir) / "requests.jsonl")
    assert all(record["completed"] for record in records.values())
    assert benchmark.summarize_run(Path(args.output_dir))["successful"] == 2


@pytest.mark.asyncio
async def test_failed_page_in_http_200_is_retried(benchmark_env, monkeypatch):
    args, _monitors = benchmark_env
    calls = []

    async def post(request):
        calls.append(request)
        return httpx.Response(
            200, json={"pages": [{"markdown": "", "error": "page_failed"}]}
        )

    mock_http(monkeypatch, post)
    await benchmark.run_benchmark(args)
    await benchmark.run_benchmark(args)
    assert len(calls) == 4
    records = benchmark._request_records(Path(args.output_dir) / "requests.jsonl")
    assert all(not record["completed"] for record in records.values())
    assert benchmark.summarize_run(Path(args.output_dir))["successful"] == 0


@pytest.mark.parametrize(
    "code",
    [
        "generation_truncated",
        "generation_unverified",
        "page_failed",
        "pages_truncated",
        "pages_unprocessed",
        "spotting_invalid_coordinates",
        "spotting_incomplete_coordinates",
        "layout_low_confidence",
    ],
)
async def test_incomplete_generation_is_never_reusable(tmp_path, code):
    complete = code == "layout_low_confidence"
    payload = {"pages": [{"page": 1, "markdown": "ok"}], "warnings": [{"code": code}]}
    sample = _samples(tmp_path, 1)[0]
    sample.image_path.write_bytes(b"image")
    transport = httpx.MockTransport(lambda _: httpx.Response(200, json=payload))
    async with httpx.AsyncClient(transport=transport) as client:
        record, body = await benchmark._request_sample(
            client, asyncio.Semaphore(1), "http://api", sample, 30
        )
    assert body == payload
    assert benchmark.page_counts(body, 1) == (1, True)
    assert (record["error"] is None) is complete

    (tmp_path / "predictions").mkdir()
    (tmp_path / "responses").mkdir()
    record["error"] = None  # Persistence must check the payload independently.
    benchmark._persist_sample(tmp_path, record, body)
    assert record["completed"] is complete

    # Older runs could mark partial results complete with matching hashes.
    prediction = tmp_path / "predictions/page-0.md"
    response = tmp_path / "responses/page-0.json"
    prediction.write_text("ok")
    response.write_text(json.dumps(body))
    record.update(
        completed=True,
        prediction_sha256=benchmark._sha256(prediction),
        response_sha256=benchmark._sha256(response),
    )
    assert benchmark._sample_completed(tmp_path, record) is complete
    (tmp_path / "run.json").write_text('{"selected": 1}')
    (tmp_path / "requests.jsonl").write_text(json.dumps(record))
    assert summarize_run(tmp_path)["successful"] == int(complete)
    legacy = {"image": sample.image_name, "status": 200, "elapsed_seconds": 1}
    (tmp_path / "requests.jsonl").write_text(json.dumps(legacy))
    assert summarize_run(tmp_path)["successful"] == int(complete)


@pytest.mark.parametrize("warnings", [None, {}, [None], [{}], [{"code": []}]])
def test_invalid_warnings_cannot_prove_completion(warnings):
    payload = {"pages": [{"page": 1, "markdown": "ok"}], "warnings": warnings}
    assert benchmark._payload_error(payload)


@pytest.mark.parametrize("ids", [(2,), (1, 1), (1, 2), (True,), (None,)])
def test_legacy_sample_must_still_cover_original_page(tmp_path, ids):
    payload = {"pages": [{"page": i, "markdown": "ok"} for i in ids]}
    record = {"image": "x.png", "status": 200}
    (tmp_path / "predictions").mkdir()
    (tmp_path / "responses").mkdir()
    (tmp_path / "predictions/x.md").write_text("\n\n".join(["ok"] * len(ids)))
    (tmp_path / "responses/x.json").write_text(json.dumps(payload))
    assert not benchmark._sample_completed(tmp_path, record)
    benchmark._persist_sample(tmp_path, record, payload)
    assert not record["completed"]


def test_interrupted_artifact_pair_cannot_mark_completion(tmp_path, monkeypatch):
    (tmp_path / "predictions").mkdir()
    (tmp_path / "responses").mkdir()
    record = {"image": "x.png", "status": 200, "error": None}
    payload = {"pages": [{"markdown": "content"}]}
    original = benchmark._atomic_write_text

    def fail_response(path, text):
        if path.suffix == ".json":
            raise OSError("disk full")
        original(path, text)

    monkeypatch.setattr(benchmark, "_atomic_write_text", fail_response)
    with pytest.raises(OSError, match="disk full"):
        benchmark._persist_sample(tmp_path, record, payload)
    assert record["completed"] is False
    assert not benchmark._sample_completed(tmp_path, record)
    assert not benchmark._sample_completed(tmp_path, {"image": "x.png", "status": 200})


@pytest.mark.asyncio
async def test_cancelled_run_drains_requests_and_stops_monitor(
    benchmark_env, monkeypatch
):
    args, monitors = benchmark_env
    entered = asyncio.Event()
    active = []

    async def post(_request):
        active.append(True)
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            active.pop()

    mock_http(monkeypatch, post)
    task = asyncio.create_task(benchmark.run_benchmark(args))
    await asyncio.wait_for(entered.wait(), timeout=1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not active
    assert monitors[0].stopped


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["open", "flush"])
async def test_record_io_failure_stops_monitor(benchmark_env, monkeypatch, failure):
    args, monitors = benchmark_env

    async def post(_request):
        return httpx.Response(200, json={"pages": [{"page": 1, "markdown": "content"}]})

    mock_http(monkeypatch, post)
    original = Path.open

    class BrokenStream:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

        def write(self, _value):
            pass

        def flush(self):
            raise OSError("flush failed")

    def broken_open(path, mode="r", *positional, **kwargs):
        if path.name == "requests.jsonl" and mode == "a":
            if failure == "open":
                raise OSError("open failed")
            return BrokenStream()
        return original(path, mode, *positional, **kwargs)

    monkeypatch.setattr(Path, "open", broken_open)
    with pytest.raises(OSError, match=failure):
        await benchmark.run_benchmark(args)
    assert monitors[0].stopped


@pytest.mark.asyncio
async def test_error_record_preserves_input_format_and_dpi(tmp_path):
    sample = _samples(tmp_path, 1)[0]
    async with httpx.AsyncClient() as client:
        record, payload = await benchmark._request_sample(
            client,
            asyncio.Semaphore(1),
            "http://api",
            sample,
            30,
            "pdf",
            144,
            180,
        )
    assert payload is None
    assert record["input_format"] == "pdf"
    assert record["dpi"] == 144
    assert record["source_dpi"] == 180
    assert record["completed"] is False


@pytest.mark.asyncio
async def test_resume_incompatible_options_are_rejected(benchmark_env, monkeypatch):
    args, _monitors = benchmark_env

    async def post(_request):
        return httpx.Response(200, json={"pages": [{"page": 1, "markdown": "content"}]})

    mock_http(monkeypatch, post)
    await benchmark.run_benchmark(args)
    args.concurrency = 2
    with pytest.raises(ValueError, match="resume settings differ"):
        await benchmark.run_benchmark(args)


def test_incomplete_timing(tmp_path):
    import json
    from benchmark import summarize_run

    (tmp_path / "run.json").write_text(
        json.dumps(
            {
                "selected": 2,
                "wall_seconds": 4.0,
                "timing_complete": False,
                "vllm_metrics_delta": {"vllm:generation_tokens_total": 40},
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "requests.jsonl").write_text("", encoding="utf-8")
    result = summarize_run(tmp_path)
    assert result["timing_complete"] is False
    assert result["pages_per_minute"] is None
    assert result["vllm"]["generation_tokens_per_second"] is None


def test_coverage_chain():
    from benchmark import _timing_covered

    first = dict(id="a", verified=True, pending_at_start=2, wall_seconds=3.0)
    last = dict(id="b", verified=True, pending_at_start=1, wall_seconds=1.0)
    valid = dict(
        timing_version=2,
        timing_complete=True,
        segment_open=False,
        selected=2,
        wall_seconds=4.0,
        segments=[first, last],
    )
    counts = {"a": 2, "b": 1}
    assert _timing_covered(valid, counts)
    assert not _timing_covered(valid, {"b": 1})
    for change in (
        dict(segment_open=True),
        dict(timing_complete=False),
        dict(wall_seconds=3.0),
        dict(segments=[last]),
        dict(segments=[dict(first, legacy=True), last]),
    ):
        assert not _timing_covered({**valid, **change}, counts)
    legacy = dict(
        selected=1491,
        pending_at_start=792,
        wall_seconds=4027,
        segments=[dict(legacy=True, wall_seconds=4027)],
    )
    assert not _timing_covered(legacy, counts)


def test_partial_document_earns_two_pages():
    from benchmark import page_counts

    a, b = {"page": 1, "markdown": "ok"}, {"page": 3, "markdown": ""}
    err = {"page": 2, "error": "timeout"}
    assert page_counts({"pages": [a, err, b]}, 3) == (2, False)
    assert page_counts({"pages": [a, a, b]}, 3) == (1, False)
    assert page_counts({"pages": [a]}, 1) == (1, True)
    assert page_counts({"pages": [b, a]}, 3) == (2, False)


def test_gpu_selection_tracks_uuid_even_if_order_changes():
    snapshot = {"csv": "0, A, GPU-A, 4096, 1, 8.0\n2, B, GPU-B, 8192, 1, 8.0"}
    rows = ["0, GPU-A, 3500, 20", "2, GPU-B, 7000, 87"]
    assert benchmark._gpu_selection(snapshot, "2") == ["GPU-B"]
    for sample in (rows, rows[::-1]):
        assert benchmark.selected_gpu_samples(sample, {"GPU-B"}) == {
            "GPU-B": (7000, 87)
        }
    with pytest.raises(ValueError):
        benchmark._gpu_selection(snapshot, "1")


async def test_timing_resume_and_corrupt_evidence(benchmark_env, monkeypatch):
    args, _ = benchmark_env

    async def post(request):
        return httpx.Response(200, json={"pages": [{"page": 1, "markdown": "ok"}]})

    mock_http(monkeypatch, post)
    folder = Path(args.output_dir)
    await benchmark.run_benchmark(args)
    assert benchmark.summarize_run(folder)["timing_complete"]
    await benchmark.run_benchmark(args)
    manifest = json.loads((folder / "run.json").read_text())
    assert len(manifest["segments"]) == 1
    args.resume = False
    with pytest.raises(ValueError):
        await benchmark.run_benchmark(args)
    args.resume = True
    journal = folder / "requests.jsonl"
    original = journal.read_text()
    for change in (
        original + "{",
        original + original,
        original.replace('"image": "', '"image": "other'),
    ):
        journal.write_text(change)
        assert not benchmark.summarize_run(folder)["timing_complete"]
    journal.write_text(original)
    (folder / "run.json").write_text(json.dumps({**manifest, "segment_open": True}))
    for artifact in sorted((folder / "predictions").glob("*.md")):
        artifact.write_text("changed")
        await benchmark.run_benchmark(args)
        assert benchmark.summarize_run(folder)["pages_per_minute"] is None


async def test_one_page_rejects_extraneous_pages(benchmark_env, monkeypatch):
    args, _ = benchmark_env

    async def post(request):
        return httpx.Response(200, json={"pages": [{"page": 2, "markdown": "wrong"}]})

    mock_http(monkeypatch, post)
    await benchmark.run_benchmark(args)
    assert benchmark.summarize_run(Path(args.output_dir))["successful"] == 0


def test_missing_or_reset_counter_never_creates_a_rate():
    key = "vllm:generation_tokens_total"
    assert benchmark._counter_delta({}, {key: 12345}) == {}
    assert benchmark._counter_delta({key: 100}, {key: 2}) == {}
    assert benchmark._counter_delta({key: 100}, {key: 112}) == {key: 12}
    assert benchmark._add_metric_sets({key: 3}, {}) == {}


def test_invalid_utf8_tail_keeps_valid_rows(tmp_path):
    path = tmp_path / "requests.jsonl"
    path.write_bytes(b'{"image":"first"}\n{"image":"\xe2\x82')
    assert set(benchmark._request_records(path)) == {"first"}


async def test_trial_binds_both_endpoints_and_rejects_restarted_service(
    benchmark_env, monkeypatch
):
    from scripts import gpu_trial

    args, _ = benchmark_env
    args.campaign = Path(args.output_dir).parent
    args.variant = "A"
    args.env_file = args.campaign / "test.env"
    args.env_file.write_text("OCR_SERVER_PORT=8087\nUPSTREAM_CLIENT_TOKEN=offline\n")
    args.device = 0
    args.gpu_devices = "0"
    monkeypatch.delenv("OCR_SERVER_PORT", raising=False)
    monkeypatch.delenv("UPSTREAM_CLIENT_TOKEN", raising=False)
    monkeypatch.setattr(
        benchmark, "_nvidia_snapshot", lambda: {"csv": "0, A, GPU-A, 4096, 1, 8.0"}
    )
    observed = iter(["run1", "run2"])
    monkeypatch.setattr(
        gpu_trial,
        "main",
        lambda argv: {
            "port": 8087,
            "model_port": 8088,
            "uuid": "GPU-A",
            "run_identity": next(observed),
            "identity_ok": True,
        },
    )

    async def handler(request):
        if request.url.path == "/metrics":
            assert request.url.port == 8088
            assert "Authorization" not in request.headers
            return httpx.Response(200, text="")
        assert request.url.port == 8087
        assert request.headers["Authorization"] == "Bearer offline"
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "healthy"})
        return httpx.Response(200, json={"pages": [{"page": 1, "markdown": "ok"}]})

    cls = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: cls(transport=httpx.MockTransport(handler), **kw),
    )
    with pytest.raises(ValueError, match="Trial changed"):
        await benchmark.run_benchmark(args)
    assert not benchmark.summarize_run(Path(args.output_dir))["timing_complete"]


@pytest.mark.parametrize(
    "after,total", [([12, 25], 7), ([12, 3], None), ([12, None], None)]
)
async def test_group_never_reads_single_engine_or_masks_missing_deltas(
    benchmark_env, monkeypatch, after, total
):
    KEY = "vllm:request_success_total"
    UUIDS = ["GPU-abc", "GPU-def"]

    args, _ = benchmark_env
    args.gpu_devices = "0,2"
    args.token = "external"
    monkeypatch.setattr(
        benchmark, "_nvidia_snapshot", lambda: {"csv": "0,a,GPU-abc\n2,b,GPU-def"}
    )
    replies = iter([[10, 20], after])

    async def snapshot(client, url, ids):
        assert ids == UUIDS
        return [{KEY: n} if n is not None else {} for n in next(replies)]

    async def single(*args):
        pytest.fail("A parked single model must not contribute")

    monkeypatch.setattr(benchmark, "_fetch_group_snapshot", snapshot)
    monkeypatch.setattr(benchmark, "_fetch_vllm_snapshot", single)

    async def post(request):
        return httpx.Response(200, json={"pages": [{"page": 1, "markdown": "ok"}]})

    mock_http(monkeypatch, post)
    await benchmark.run_benchmark(args)

    run = json.loads((Path(args.output_dir) / "run.json").read_bytes())
    assert run["vllm_metrics_delta"].get(KEY) == total
    segment = run["segments"][0]
    assert segment["engine_deltas"]["GPU-abc"][KEY] == 2
    assert segment["engine_deltas"]["GPU-def"].get(KEY) == (5 if total else None)
