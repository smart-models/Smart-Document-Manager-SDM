"""An invalid or changed reference cannot enter a timed trial."""

from pathlib import Path

import pytest

from scripts import gpu_trial as trial


@pytest.mark.parametrize(
    "name,value",
    [
        ("OCR_LAYOUT_RECTIFY", "on"),
        ("OCR_TABLE_REREAD", "false"),
        ("OCR_VLLM_SERVED_MODEL", "test"),
        ("OCR_PAGE_PARALLELISM", "2"),
        ("OCR_PARSE_DPI", "200"),
        ("OCR_PDF_MAX_PAGE_PIXELS", "1"),
        ("OCR_VLLM_MODEL_REVISION", "other"),
        ("OCR_PAGE_TIMEOUT", "90"),
    ],
)
def test_trial_rejects_workload_overrides(name, value):
    with pytest.raises(ValueError, match=name):
        trial.workload({name: value})


def test_trial_records_normalized_workload_and_allowlisted_profile():
    explicit = {
        "OCR_TABLE_REREAD": "YES",
        "OCR_LAYOUT_RECTIFY": "off",
        "OCR_PAGE_PARALLELISM": "1",
        "OCR_VLLM_SERVED_MODEL": "PaddleOCR-VL-0.9B",
        "OCR_SERVER_API_TOKENS": "private",
    }
    data = trial.workload(explicit)
    assert data == trial.workload({"OCR_TABLE_REREAD": "", "OCR_LAYOUT_RECTIFY": ""})
    assert data["OCR_TABLE_REREAD"] is True and "private" not in repr(data)
    state = {
        "action": "reused",
        "mode": "quick",
        "objective": "balanced",
        "effective": {"vl_lanes": 8, "page_parallelism": 1, "layout_threads": 2},
        "reason": "private",
    }
    fingerprint = trial.profile_identity(state)
    assert fingerprint == trial.profile_identity({**state, "reason": "ignored"})
    assert fingerprint != trial.profile_identity({**state, "objective": "throughput"})
    assert fingerprint != trial.profile_identity(
        {**state, "decisions": {"vl_lanes": 8}}
    )
    with pytest.raises(ValueError):
        trial.profile_identity(
            {**state, "effective": {**state["effective"], "page_parallelism": 2}}
        )


@pytest.mark.parametrize("field", ["image", "mount", "uuid", "profile", "restart"])
def test_wrong_identity_stops_trial(field):
    expected = dict(image="sha256:a", mount="base", uuid="A", profile="p", restart=0)
    trial.check_identity(expected, expected)
    with pytest.raises(ValueError, match=field):
        trial.check_identity(expected, {**expected, field: "other"})
    with pytest.raises(ValueError):
        trial.check_identity({field: ""}, {})


def test_source_seal_tracks_mounts_and_rejects_extras(tmp_path):
    src = tmp_path / "vllm"
    src.mkdir()
    target = src / "stage1_entrypoint.py"
    target.write_bytes(b"a")
    sealed = trial.source_manifest(tmp_path)
    target.write_bytes(b"b")
    assert trial.source_manifest(tmp_path) != sealed
    (tmp_path / ".env").touch()
    with pytest.raises(ValueError):
        trial.source_manifest(tmp_path)


def test_distinct_trials_no_global_resources(tmp_path):
    first = trial.project_name(tmp_path, "A", 0)
    assert (
        len(
            {
                first,
                trial.project_name(tmp_path, "B", 0),
                trial.project_name(tmp_path, "A", 2),
            }
        )
        == 3
    )
    for invalid in ("../A", "", "a b", "a:1"):
        with pytest.raises(ValueError):
            trial.project_name(tmp_path, invalid, 0)
    overlay = Path("benchmarks/gpu/compose.trial.yml").read_text(encoding="utf-8")
    assert "latest" not in overlay
    assert overlay.count("build: !reset null") >= 3
    for name in (
        "ocr-runtime-profile",
        "ocr-autotune-profile",
        "vllm-model-cache",
        "ocr-paddlex-cache",
        "ocr-private",
    ):
        assert "${TRIAL_NAME:?}-" + name in overlay


def test_bind_requires_frozen_read_only_source(tmp_path):
    target = tmp_path / "vllm"
    target.mkdir()
    mount = dict(Type="bind", Source=str(target), Destination="/app/launcher", RW=False)
    trial.check_mounts([mount], tmp_path, {"/app/launcher": "vllm"})
    for wrong in (
        dict(RW=True),
        dict(Source=str(tmp_path)),
        dict(Destination="/app/x"),
    ):
        with pytest.raises(ValueError):
            trial.check_mounts(
                [{**mount, **wrong}], tmp_path, {"/app/launcher": "vllm"}
            )
    with pytest.raises(ValueError):
        trial.check_mounts([], tmp_path, {"/app/launcher": "vllm"})


def test_wrong_project_cannot_be_stopped():
    tags = {
        "com.docker.compose.project": "production",
        "com.docker.compose.service": "ocr-api",
    }
    with pytest.raises(ValueError):
        trial.check_owner(tags, "sdm-trial", "ocr-api")


def test_secrets_are_not_recorded():
    with pytest.raises(RuntimeError) as err:
        trial.command(["python", "-c", "import sys; sys.exit('private')"])
    assert "private" not in str(err.value)


def test_cli_blocks_reference_override_and_bad_paths(tmp_path):
    for extra in (
        ["--recipe", "Dockerfile.vllm-036"],
        ["--lanes", "4"],
        ["--slots", "1"],
    ):
        with pytest.raises(ValueError):
            trial.main(
                [
                    "freeze",
                    "--campaign",
                    str(tmp_path),
                    "--variant",
                    "A",
                    "--source",
                    str(tmp_path),
                    *extra,
                ]
            )


def test_stop_scoped_to_owned_containers(monkeypatch):
    commands = []

    def command(args):
        commands.append(args)
        if args[1] == "ps":
            return "container"
        if args[1] == "inspect":
            return '[{"Config":{"Labels":{"com.docker.compose.project":"production"}}}]'

    monkeypatch.setattr(trial, "command", command)
    with pytest.raises(ValueError):
        trial.stop("isolated")
    assert all(c[1] not in ("stop", "rm") for c in commands)


def test_candidate_additions_allow_only_declared_application_files(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(trial, "command", lambda *a, **kw: "Dockerfile\0")
    src = tmp_path / "ocrserver"
    src.mkdir()
    module = src / "gpu_pool.py"
    module.write_text("pass")
    with pytest.raises(ValueError):
        trial.verify_source(tmp_path, "B")
    trial.verify_source(tmp_path, "B", ["ocrserver/gpu_pool.py"])
    (tmp_path / "private.txt").write_text("no")
    with pytest.raises(ValueError):
        trial.verify_source(tmp_path, "B", ["ocrserver/gpu_pool.py", "private.txt"])


@pytest.mark.parametrize("name", ["field_report.pdf", "operations_bulletin.pdf"])
def test_candidate_calibration_requires_explicit_matching_fixture(
    tmp_path, monkeypatch, name
):
    monkeypatch.setattr(trial, "command", lambda *a, **kw: "calibration/manifest.json")
    root = tmp_path / "calibration"
    root.mkdir()
    (root / "manifest.json").write_bytes(Path("calibration/manifest.json").read_bytes())
    fixture = root / name
    fixture.write_bytes((Path("calibration") / name).read_bytes())
    with pytest.raises(ValueError):
        trial.verify_source(tmp_path, "B")
    allowed = [f"calibration/{name}"]
    trial.verify_source(tmp_path, "B", allowed)
    manifest = root / "manifest.json"
    original = manifest.read_bytes()
    manifest.write_bytes(original + b"\n")
    with pytest.raises(ValueError, match="manifest"):
        trial.verify_source(tmp_path, "B", allowed)
    manifest.write_bytes(original)
    fixture.write_bytes(b"changed")
    with pytest.raises(ValueError):
        trial.verify_source(tmp_path, "B", allowed)
    fixture.rename(root / "private.pdf")
    with pytest.raises(ValueError):
        trial.verify_source(tmp_path, "B", ["calibration/private.pdf"])


def test_wrong_profile_volume_cannot_pass_even_in_same_project():
    sample = dict(
        Type="volume",
        Name="project-ocr-runtime-profile",
        Destination="/app/model_cache/autotune",
    )
    with pytest.raises(ValueError):
        trial.check_volumes([sample], "project", trial.API)


@pytest.mark.parametrize(
    "env,engine,expected",
    [
        ({"OCR_VL_MAX_INFLIGHT": "32", "OCR_VLLM_MAX_NUM_SEQS": "16"}, 64, 16),
        ({"OCR_VL_MAX_INFLIGHT": "32", "OCR_VLLM_MAX_NUM_SEQS": ""}, 8, 8),
        ({"OCR_VL_MAX_INFLIGHT": "4"}, 8, 4),
    ],
)
def test_effective_slots(env, engine, expected):
    assert trial.effective_slots(env, engine) == expected


def test_manifest_identity_required():
    trial.check_runtime({"schema_version": 1, "gpu": {"uuid": "A"}}, "GPU-A", "project")
    for uuid, run in [("A", "wrong"), ("B", "project")]:
        with pytest.raises(ValueError):
            trial.check_runtime(
                {"schema_version": 2, "gpu": {"uuid": uuid}, "runtime_id": run},
                "GPU-A",
                "project",
            )


def test_composed_mounts_checked_before_start(tmp_path):
    source = tmp_path / "vllm"
    source.mkdir()
    mounts = [
        dict(type="bind", source=str(tmp_path / v), target=k, read_only=True)
        for k, v in trial.BINDS[trial.MODEL].items()
    ]
    mounts += [
        dict(type="volume", source="ocr-runtime-profile", target="/app/runtime"),
        dict(
            type="volume", source="vllm-model-cache", target="/root/.cache/huggingface"
        ),
    ]
    trial.check_composed_mounts(mounts, tmp_path, trial.MODEL)
    for n, change in (
        (0, dict(read_only=False)),
        (1, dict(source=str(tmp_path))),
        (2, dict(source="ocr-autotune-profile")),
    ):
        changed = mounts.copy()
        changed[n] = {**mounts[n], **change}
        with pytest.raises(ValueError):
            trial.check_composed_mounts(changed, tmp_path, trial.MODEL)


def test_shared_api_requires_engine_only_differences(tmp_path, monkeypatch):
    import json

    folder = tmp_path / "R32"
    folder.mkdir()
    api = {"tag": "ref", "id": "sha256:abc"}
    files = {"ocrserver/autotune/tiers.py": "old", "ocrserver/quality.py": "same"}
    state = dict(
        project=trial.project_name(tmp_path, "R32", 0),
        uuid="GPU",
        files=files,
        source=trial.identity(files),
        images={trial.API: api},
    )
    (folder / "seal-0.json").write_text(json.dumps(state))
    monkeypatch.setattr(trial, "image_id", lambda tag: api["id"])
    candidate = {**files, "ocrserver/autotune/tiers.py": "new"}

    def shared(uuid="GPU"):
        return trial.shared_api(tmp_path, "R32", 0, uuid, candidate)

    assert shared() == api
    with pytest.raises(ValueError):
        shared("other")
    candidate["ocrserver/quality.py"] = "different"
    with pytest.raises(ValueError):
        shared()
    candidate.pop("ocrserver/quality.py")
    with pytest.raises(ValueError):
        shared()
    candidate.update(files)
    monkeypatch.setattr(trial, "image_id", lambda tag: None)
    with pytest.raises(ValueError):
        shared()
