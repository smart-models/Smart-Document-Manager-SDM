"""CPU qualification tests for trial."""

from pathlib import Path

import pytest

from benchmarks.cpu.trial import (
    build_pipeline,
    pipeline_options,
    same_crops,
    table_matches,
)
from ocrserver import layout_filter


def test_trial_measures_reading_order_only_on_exact_calibration_text():
    from benchmarks.cpu.trial import calibration_cer
    from calibration.generate import load_ground_truth

    root = Path("calibration")
    items = load_ground_truth(root / "ground_truth.json")
    reference = next(item.ground_truth for item in items if item.name == "dense_page")
    data = (root / "dense_page.png").read_bytes()
    assert calibration_cer(data, reference.upper()) == 0
    assert calibration_cer(data, "") == 1
    assert calibration_cer(data, "\n".join(reversed(reference.splitlines()))) > 0
    assert calibration_cer(data + b"x", reference) is None
    assert calibration_cer((root / "simple_table.png").read_bytes(), "") is None


def test_single_page_trial_rejects_multiframe_document():
    from io import BytesIO
    from types import SimpleNamespace

    from PIL import Image

    from benchmarks.cpu.trial import run_case
    from ocrserver.element_ocr import MultiframeImageError

    data = BytesIO()
    Image.new("RGB", (20, 20)).save(
        data, "TIFF", save_all=True, append_images=[Image.new("RGB", (20, 20), "red")]
    )
    core = SimpleNamespace(
        vl_rec_model=SimpleNamespace(
            genai_client=SimpleNamespace(create_chat_completion=None)
        ),
        _paddleocr_vl_run_vl_recognition_batches=None,
    )
    pipeline = SimpleNamespace(
        paddlex_pipeline=SimpleNamespace(_pipeline=core),
        predict=lambda *a, **kw: pytest.fail("Only the first frame would be sent"),
    )
    with pytest.raises(MultiframeImageError):
        run_case(pipeline, data.getvalue(), "document", "llama", 4096, 250, "off")


def test_trial_stops_inference_clock_before_scoring(monkeypatch):
    from types import SimpleNamespace

    from benchmarks.cpu import trial

    now = [0]
    client = SimpleNamespace(create_chat_completion=None)
    core = SimpleNamespace(
        vl_rec_model=SimpleNamespace(genai_client=client),
        _paddleocr_vl_run_vl_recognition_batches=None,
    )

    def predict(*args, **kwargs):
        now[0] += 2
        return [SimpleNamespace(markdown="", json={})]

    def score(data, markdown):
        now[0] += 7
        return 1.0

    monkeypatch.setattr(trial, "perf_counter", lambda: now[0])
    monkeypatch.setattr(trial, "calibration_cer", score)
    pipeline = SimpleNamespace(
        paddlex_pipeline=SimpleNamespace(_pipeline=core), predict=predict
    )
    data = Path("calibration/dense_page.png").read_bytes()
    result = trial.run_case(pipeline, data, "document", "llama", 4096, 250, "off")
    assert result["calibration_cer"] == 1.0
    assert result["inference_seconds"] == 2


def test_native_has_no_remote_recognizer():
    native = pipeline_options("native", "")
    remote = pipeline_options("llama", "http://ocr-cpu-vl:8080/v1")
    assert native["device"] == remote["device"] == "cpu"
    assert "vl_rec_server_url" not in native
    assert native["vl_rec_model_dir"] == "/models/native"
    assert "vl_rec_model_dir" not in remote
    assert remote["vl_rec_backend"] == "llama-cpp-server"
    assert remote["vl_rec_max_concurrency"] == 1


@pytest.mark.parametrize("threads", [1, 4, 8])
def test_trial_thread_budget_reaches_paddle_and_numeric_libraries(threads, monkeypatch):
    from benchmarks.cpu.trial import configure_threads

    monkeypatch.setattr(layout_filter, "install", lambda: None)
    env = {"OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "UNRELATED": "x"}
    count = configure_threads(threads, env)
    options = build_pipeline("native", "", lambda **kw: kw, cpu_threads=count)
    assert options["cpu_threads"] == threads
    assert env == {
        "OMP_NUM_THREADS": str(threads),
        "MKL_NUM_THREADS": str(threads),
        "OPENBLAS_NUM_THREADS": str(threads),
        "UNRELATED": "x",
    }


def test_trial_default_keeps_existing_library_settings():
    from benchmarks.cpu.trial import configure_threads

    env = {"MKL_NUM_THREADS": "4"}
    assert configure_threads(None, env) == 2
    assert env == {"MKL_NUM_THREADS": "4"}


@pytest.mark.parametrize("threads", [0, -1])
def test_trial_invalid_thread_count_leaves_environment_intact(threads):
    from benchmarks.cpu.trial import configure_threads

    env = {}
    with pytest.raises(ValueError):
        configure_threads(threads, env)
    assert env == {}


def test_projector_can_erase_a_resize():
    from benchmarks.cpu.trial import predicted_grid

    assert predicted_grid(500, 300) == (504, 308)
    assert predicted_grid(1829, 1097) == (1288, 756)
    assert predicted_grid(1500, 1000) == (1204, 812)
    assert predicted_grid(2000, 1500) == predicted_grid(1636, 1227) == (1148, 840)


@pytest.mark.parametrize(
    "engine,url",
    [
        ("native", "url"),
        ("llama", ""),
        ("unknown", ""),
        ("llama", "http://external.invalid"),
    ],
)
def test_invalid_backend(engine, url):
    with pytest.raises(ValueError):
        pipeline_options(engine, url)


def test_filter_installed_before_construction(monkeypatch):
    calls = []
    monkeypatch.setattr(layout_filter, "install", lambda: calls.append("filter"))

    def factory(**kw):
        calls.append(kw["device"])

    build_pipeline("native", "", factory)
    assert calls == ["filter", "cpu"]


def test_resource_evidence(tmp_path):
    from benchmarks.cpu.trial import resources

    (tmp_path / "cpu.stat").write_text("usage_usec 104\nthrottled_usec 7\n")
    (tmp_path / "cpu.max").write_text("400000 100000")
    (tmp_path / "memory.max").write_text("8589934592")
    (tmp_path / "memory.peak").write_text("4100")
    row = resources(tmp_path)
    assert row["cpu_quota"] == "400000 100000"
    assert row["throttled_usec"] == 7
    assert row["cgroup_peak"] == 4100
    assert row["memory_limit"] == "8589934592"


def test_docker_desktop_cgroup_v1(tmp_path):
    from benchmarks.cpu.trial import resources

    cpu = tmp_path / "cpu"
    memory = tmp_path / "memory"
    cpu.mkdir()
    memory.mkdir()
    (cpu / "cpu.stat").write_text("throttled_time 72000\n")
    (cpu / "cpu.cfs_quota_us").write_text("800000")
    (cpu / "cpu.cfs_period_us").write_text("100000")
    (memory / "memory.limit_in_bytes").write_text("17179869184")
    (memory / "memory.max_usage_in_bytes").write_text("9468289024")
    result = resources(tmp_path)
    assert result["throttled_usec"] == 72
    assert result["cpu_quota"] == "800000 100000"
    assert result["memory_limit"] == "17179869184"
    assert result["cgroup_peak"] == 9468289024


def test_unpaired_inputs_are_rejected():
    from benchmarks.cpu.trial import pair_matches

    row = dict(
        engine="llama",
        task="ocr",
        input_sha256="doc",
        dpi=None,
        rectify="off",
        max_tokens=4096,
        crops=[{"sha256": "image"}],
    )
    other = dict(row, engine="native")
    assert pair_matches(row, other)
    for key, value in (
        ("engine", "llama"),
        ("dpi", 250),
        ("max_tokens", 1),
        ("task", "chart"),
        ("input_sha256", "other"),
        ("crops", []),
    ):
        assert not pair_matches(row, {**other, key: value})


def test_comparison_checks_order_hash_and_presence():
    a, b = {"sha256": "a"}, {"sha256": "b"}
    assert same_crops([a, b], [a, b])
    assert not same_crops([a, b], [b, a])
    assert not same_crops([a], [b])
    assert not same_crops([], [])


def test_identical_document_crops_require_matching_layout_and_order():
    from benchmarks.cpu.trial import pair_matches

    row = dict(
        engine="llama",
        task="document",
        input_sha256="doc",
        dpi=250,
        rectify="off",
        max_tokens=4096,
        crops=[{"sha256": "image"}],
    )
    other = dict(row, engine="native")
    assert not pair_matches(row, other)
    labels = [["text", [0, 0, 10, 10]], ["text", [20, 20, 30, 30]]]
    row["layout"] = labels
    assert pair_matches(row, dict(other, layout=labels))
    assert not pair_matches(row, dict(other, layout=labels[::-1]))
    assert not pair_matches(
        row, dict(other, layout=[["title", labels[0][1]], labels[1]])
    )


def test_simple_table_case_requires_all_rows_and_table_label():
    from types import SimpleNamespace

    rows = [
        ["Name", "Value", "Unit"],
        ["Alpha", "100", "kg"],
        ["Beta", "250", "m"],
        ["Gamma", "3.14", "rad"],
    ]
    html = (
        "<table>"
        + "".join(
            "<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows
        )
        + "</table>"
    )
    assert table_matches([SimpleNamespace(type="table", content=html)])
    assert not table_matches([SimpleNamespace(type="text", content=html)])
    assert not table_matches(
        [SimpleNamespace(type="table", content=html.replace("100", "110"))]
    )


@pytest.mark.parametrize(
    "task,complete,expected",
    [
        ("spotting", True, "x</s><|LOC_0|>"),
        ("table", True, "x</s><|LOC_0|>"),
        ("ocr", True, "x</s><|LOC_0|></s>"),
        ("spotting", False, "x</s><|LOC_0|></s>"),
    ],
)
def test_native_special_tokens_keep_locations_and_remove_only_confirmed_eos(
    task, complete, expected
):
    from benchmarks.cpu.trial import native_element_text

    assert native_element_text("x</s><|LOC_0|></s>", task, complete, "</s>") == expected
