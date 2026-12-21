"""Release checks reject partial documents and absent generation evidence."""

import json
import pytest
from ocrserver import cpu_evidence
from scripts.verify_cpu_live import summarize, complete_trial, verify_trace


def test_partial_is_counted_but_cannot_win():
    rows = [
        dict(complete=False, pages=25, seconds=1),
        dict(complete=True, pages=25, seconds=100),
    ]
    assert summarize(rows) == dict(attempts=2, completed=1, ppm=15.0)
    assert summarize(rows, wall_seconds=100)["ppm"] == 15
    assert summarize([rows[1], rows[1]], wall_seconds=100)["ppm"] == 30
    for value in (0, -1, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            summarize([dict(rows[0], seconds=value)])
    with pytest.raises(ValueError):
        summarize([])
    with pytest.raises(ValueError):
        summarize([dict(rows[0], dpi=200), dict(rows[1], dpi=250)])


def test_truncated_or_skipped_document_cannot_win():
    for gen, checks in ((False, True), (True, False)):
        row = dict(seconds=1, pages=25, complete=complete_trial(True, gen, checks))
        assert summarize([row]) == dict(attempts=1, completed=0, ppm=None)
    assert not complete_trial(False, True, True)
    assert complete_trial(True, True, True)


def test_trace_is_opt_in_and_bound_to_request(tmp_path):
    key = "a" * 32
    cpu_evidence.record_page({"first": "stop"}, {"first"}, [])
    assert not list(tmp_path.iterdir())
    with cpu_evidence.capture(tmp_path, key, "/parse"):
        cpu_evidence.record_page(
            {"first:0:1:0": "stop"},
            {"first:0:1:0"},
            [],
            {"first:0:1:0": 200},
            {"first:0:1:0": 0},
        )
        cpu_evidence.batch("admitted", [0])
        cpu_evidence.batch("sent", [0])
        cpu_evidence.batch("completed", [0])
    path = tmp_path / (key + ".jsonl")
    row = json.loads(path.read_text())
    assert verify_trace(row, key, "/parse", 1) == (True, True)
    assert verify_trace(row, "b" * 32, "/parse", 1) == (False, False)
    for reason in ("length", "unknown", "skipped"):
        row["pages"][0]["events"]["first:0:1:0"] = reason
        assert not verify_trace(row, key, "/parse", 1)[0]
    row["pages"][0]["events"]["first:0:1:0"] = "stop"
    row["pages"][0]["checks"] = [dict(kind="cut_repetition", decision="skipped")]
    assert not verify_trace(row, key, "/parse", 1)[1]
    with pytest.raises(FileExistsError):
        with cpu_evidence.capture(tmp_path, key, "/parse"):
            pass


@pytest.mark.parametrize(
    "defect",
    [
        "missing",
        "duplicate",
        "unexpected",
        "threshold",
        "gpu",
        "duration",
        "empty",
        "trace",
        "driver",
    ],
)
def test_acceptance_fails_closed(defect):
    from scripts.verify_cpu_live import release_errors, REQUIRED

    ids = sorted(REQUIRED)
    rows = [dict(id=k, complete=True, quality_ok=True, trace_ok=True) for k in ids]
    evidence = dict(
        gpu_revision="1" * 40,
        gpu_equivalent=True,
        host_without_nvidia=True,
        duration_seconds=3600,
        resources_ok=True,
        qualified=True,
    )
    assert not release_errors(ids, rows, evidence)
    if defect == "missing":
        rows.pop()
    elif defect == "duplicate":
        rows.append(rows[0])
    elif defect == "unexpected":
        rows[-1] = dict(rows[-1], id="extra")
    elif defect == "threshold":
        rows[0]["quality_ok"] = False
    elif defect == "trace":
        rows[0]["trace_ok"] = False
    elif defect == "gpu":
        del evidence["gpu_revision"]
    elif defect == "duration":
        evidence["duration_seconds"] = 3599
    elif defect == "driver":
        evidence["host_without_nvidia"] = False
    else:
        ids, rows = [], []
    assert release_errors(ids, rows, evidence)


def test_all_calibration_cases():
    from scripts.verify_cpu_live import cases

    matrix = list(cases())
    assert len({c["fixture"] for c in matrix}) == 8
    for name in ("operations_bulletin.pdf", "field_report.pdf"):
        assert {c["dpi"] for c in matrix if c["fixture"] == name} == {200, 250}


def test_duplicate_page_evidence_cannot_cover_two_pages():
    p = dict(
        expected=["first:0:1:0"], events={"first:0:1:0": "stop"}, checks=[], index=0
    )
    row = dict(
        id="trial",
        route="/parse",
        pages=[p, p],
        batches=[
            dict(stage=s, indices=[0, 1]) for s in ("admitted", "sent", "completed")
        ],
    )
    assert not verify_trace(row, "trial", "/parse", 2)[0]
    row["pages"][1] = dict(p, index=1)
    row["batches"].pop(0)
    assert not verify_trace(row, "trial", "/parse", 2)[0]


def test_document_context_and_element_contract():
    from scripts.verify_cpu_live import _structural
    import httpx

    for payload in (
        {"result": {"error": "bad"}},
        {"result": "cut", "warnings": [{"code": "generation_truncated"}]},
    ):
        assert not _structural("/ocr", httpx.Response(200, json=payload), 1)


@pytest.mark.parametrize(
    "code,accepted",
    [
        ("generation_unverified", False),
        ("generation_truncated", False),
        ("spotting_incomplete_coordinates", False),
        ("spotting_invalid_coordinates", False),
        ("layout_low_confidence", True),
    ],
)
def test_clean_trace_cannot_clear_partial_payload(tmp_path, closed_run, code, accepted):
    import httpx
    from scripts import verify_cpu_live as live

    _, rows, _, _ = closed_run
    case = next(c for c in live.cases() if c["fixture"] == "plain_text.png")
    case["id"] = next(r["id"] for r in rows if r["fixture"] == case["fixture"])
    payload = dict(
        pages=[dict(page=1, markdown="text", blocks=[])], warnings=[dict(code=code)]
    )
    with httpx.Client(
        base_url="http://test",
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json=payload)),
    ) as client:
        row = live.measure(client, case, tmp_path / "traces")
    assert row["structural_complete"] and row["trace_ok"]
    assert row["complete"] is accepted
    assert row["payload_complete"] is accepted


def test_evaluate_rejects_stale_success_flag_for_partial_payload(tmp_path, closed_run):
    from scripts import verify_cpu_live as live

    _, rows, protocol, evidence = closed_run
    rows[0]["payload_complete"] = False
    assert "Incomplete HTTP measurements" in live.campaign_errors(
        protocol, evidence, rows
    )
    del rows[0]["payload_complete"]
    assert live.campaign_errors(protocol, evidence, rows)


@pytest.mark.parametrize("defect", ["scope", "diagnostic", None])
def test_chunk_scope_and_diagnostics_must_agree(defect):
    import httpx
    from scripts import verify_cpu_live as live

    fixture = live.ROOT / "tests/fixtures/ocr-rag-chunks.example.json"
    payload = json.loads(fixture.read_bytes())
    chunk = payload["chunks"][0]
    chunk["document_context"]["scope"].update(
        kind="complete_document",
        origin="full_parse",
        total_pages=1,
        requested_max_pages=None,
    )
    if defect == "diagnostic":
        chunk["diagnostics"].append(
            dict(
                code="generation_unverified",
                severity="warning",
                targets=[],
                parameters=[],
            )
        )
    scope = "page_prefix" if defect == "scope" else "complete_document"
    response = httpx.Response(200, json=payload, headers={"X-OCR-Scope": scope})
    assert live._structural("/parse/chunks", response, 1) is (defect is None)


def test_claims_without_measurements_cannot_authorize_release():
    from scripts.verify_cpu_live import release_errors, REQUIRED

    flags = dict(
        qualified=True,
        gpu_equivalent=True,
        host_without_nvidia=True,
        resources_ok=True,
        duration_seconds=3600,
        gpu_revision="?",
    )
    rows = [dict(id=k, complete=True, trace_ok=True, quality_ok=True) for k in REQUIRED]
    assert release_errors(sorted(REQUIRED), rows, flags)


def test_exact_table_from_otsl_and_cell_errors():
    from scripts.verify_cpu_live import _table_quality

    text = (
        "<fcel>Name<fcel>Value<fcel>Unit<nl><fcel>Alpha<fcel>100<fcel>kg<nl>"
        "<fcel>Beta<fcel>250<fcel>m<nl><fcel>Gamma<fcel>3.14<fcel>rad<nl>"
    )
    assert _table_quality("/ocr", {"result": text})
    for bad in (
        text.replace("100", "110"),
        text.replace("<nl>", "", 1),
        text + "<fcel>",
    ):
        assert not _table_quality("/ocr", {"result": bad})


def test_release_requires_matching_measurements(tmp_path):
    import hashlib
    from scripts.verify_cpu_live import campaign_errors, REQUIRED

    ids = sorted(REQUIRED)
    data = dict(input_sha256="b" * 64, complete=True, trace_ok=True, quality_ok=True)
    records = [dict(data, id=name) for name in ids]
    metadata = dict(
        gpu_revision="1" * 40,
        gpu_equivalent=True,
        host_without_nvidia=True,
        duration_seconds=3600,
        resources_ok=True,
        qualified=True,
    )
    keys = [
        "ocr",
        "seal",
        "table",
        "chart",
        "formula",
        "spotting",
        "omnidocbench",
        "real5",
    ]
    baseline = dict.fromkeys(keys, 1.0)
    protocol = dict(
        expected=ids,
        expected_counts=dict.fromkeys(ids, 1),
        gpu=baseline,
        model_sha256="1" * 64,
        references_sha256="2" * 64,
        fixtures={"example": data["input_sha256"]},
        build="d" * 64,
        inputs=dict.fromkeys(ids, data["input_sha256"]),
    )
    digest = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    live = [
        dict(
            id="a" * 32,
            fixture="example",
            sha256="b" * 64,
            quality_ok=True,
            complete=True,
            protocol_sha256=digest,
            build=protocol["build"],
            trace_sha256="e" * 64,
            status=200,
            structural_complete=True,
            payload_complete=True,
            trace_ok=True,
            seconds=1,
        )
    ]
    evidence = dict(
        metadata,
        model_sha256=protocol["model_sha256"],
        references_sha256=protocol["references_sha256"],
        protocol_sha256=digest,
        observations=records,
        requests=[live[0]["id"]],
        cpu=baseline,
    )
    for i, record in enumerate(records):
        record.update(
            request_id=f"{i:032x}",
            requests_sha256=hashlib.sha256(live[0]["id"].encode()).hexdigest(),
            build=protocol["build"],
            protocol_sha256=digest,
            seconds=3601 if record["id"] == "soak" else 1,
            expected_count=1,
            observed_count=1,
            errors=0,
            trace_sha256=f"{i:064x}",
        )
    assert not campaign_errors(protocol, evidence, live)
    for counts in (
        None,
        {},
        dict.fromkeys(ids, True),
        dict.fromkeys([*ids, "extra"], 1),
    ):
        changed = dict(protocol, expected_counts=counts)
        assert "Invalid frozen case counts" in campaign_errors(changed, evidence, live)
    new_id = "9" * 32
    assert campaign_errors(
        protocol, dict(evidence, requests=[new_id]), [dict(live[0], id=new_id)]
    )
    assert campaign_errors(protocol, evidence, live * 2)
    assert campaign_errors(
        protocol, evidence, [dict(live[0], structural_complete=False)]
    )
    for field, value in (
        ("build", "c" * 64),
        ("input_sha256", "c" * 64),
        ("observed_count", 0),
        ("seconds", None),
        ("request_id", records[1]["request_id"]),
        ("trace_sha256", None),
    ):
        changed = [dict(records[0], **{field: value}), *records[1:]]
        assert campaign_errors(protocol, dict(evidence, observations=changed), live)
    for change in (
        dict(protocol_sha256=""),
        dict(requests=["stale"]),
        dict(cpu={}),
        dict(cpu=dict(baseline, ocr=1.006)),
        dict(cpu=dict(baseline, table=0.98)),
        dict(cpu=dict(baseline, formula=0)),
        dict(cpu=dict(baseline, real5=0.99)),
    ):
        assert campaign_errors(protocol, dict(evidence, **change), live)
    assert campaign_errors(protocol, evidence, [dict(live[0], quality_ok=None)])
    assert campaign_errors(protocol, evidence, [dict(live[0], sha256="e" * 64)])


@pytest.mark.parametrize("position,block", [(0, 0), (1, 0), (0, 1)])
def test_first_pass_identity_is_unique_across_groups(position, block):
    a, b = "first:0:1:0", f"first:0:2:{position}"
    page = dict(
        index=0,
        expected=[a, b],
        events={a: "stop", b: "stop"},
        checks=[],
        grids={a: 144, b: 144},
        blocks={a: 0, b: block},
    )
    trace = dict(
        id="trial",
        route="/parse",
        pages=[page],
        batches=[dict(stage=s, indices=[0]) for s in ("admitted", "sent", "completed")],
    )
    assert verify_trace(trace, "trial", "/parse", 1) != (True, True)


def test_planned_grid_never_proves_reread():
    from scripts.verify_cpu_live import verify_trace

    first, second = "first:0:1:4", "reread:0:4"
    check = dict(
        event=second,
        source=first,
        kind="cut_repetition",
        decision="kept",
        planned_tokens=1600,
        original_tokens=600,
        sent_tokens=1600,
    )
    page = dict(
        index=0,
        events={first: "stop", second: "stop"},
        expected=[first, second],
        checks=[check],
        grids={first: 600, second: 1600},
        blocks={first: 4, second: 4},
    )
    row = dict(
        id="one",
        route="/parse",
        pages=[page],
        batches=[dict(stage=s, indices=[0]) for s in ("sent", "admitted", "completed")],
    )

    def passes():
        return verify_trace(row, "one", "/parse", 1) == (True, True)

    assert passes()
    for field, value in (
        ("sent_tokens", None),
        ("kind", None),
        ("kind", "unexpected"),
        ("source", "first:0:2:4"),
        ("event", "reread:1:4"),
    ):
        page["checks"] = [dict(check, **{field: value})]
        assert not passes()
    page["checks"] = [check]
    for grids in (
        {},
        {first: 600},
        {first: 600, second: 600},
        {first: 600, second: 1600, "extra": 42},
    ):
        page["grids"] = grids
        assert not passes()


def test_form_check_requires_an_accepted_reread_in_processor_order():
    first, reread, form = "first:0:1:0", "reread:0:0", "form_check:0:0"
    grids = {first: 200, reread: 1600, form: 500}
    check = dict(
        event=reread,
        source=first,
        kind="cut_repetition",
        decision="kept",
        original_tokens=200,
        sent_tokens=1600,
    )
    followup = dict(
        check, event=form, kind="form_check", isolated=True, sent_tokens=500
    )

    def passes(parent=check, offsets=(0, 100, 200)):
        keys = [first, reread, form] if parent else [first, form]
        page = dict(
            index=0,
            expected=sorted(keys),
            events=dict.fromkeys(keys, "stop"),
            blocks=dict.fromkeys(keys, 0),
            grids={k: grids[k] for k in keys},
            offsets=dict(zip(keys, offsets, strict=True)),
            checks=[parent, followup] if parent else [followup],
        )
        row = dict(
            id="one",
            route="/parse",
            pages=[page],
            batches=[
                dict(stage=s, indices=[0]) for s in ("admitted", "sent", "completed")
            ],
        )
        return verify_trace(row, "one", "/parse", 1) == (True, True)

    assert passes()
    assert not passes(None, (0, 200))
    assert not passes(dict(check, decision="rejected"))
    assert not passes(dict(check, kind="low_density"))
    assert not passes(offsets=(0, 200, 100))
    assert not passes(offsets=(100, 0, 200))


def test_evaluate_only_preserves_measurements(tmp_path, monkeypatch):
    from scripts import verify_cpu_live as live
    import hashlib

    def unexpected(*a, **kw):
        pytest.fail("No network or new IDs during evaluation")

    monkeypatch.setattr(live.httpx, "Client", unexpected)
    monkeypatch.setattr(live, "uuid4", unexpected)
    folder = tmp_path / "traces"
    folder.mkdir()
    key = "a" * 32
    case = dict(
        id=key,
        fixture="simple_table.png",
        sha256="f" * 64,
        route="/ocr",
        pages=1,
        task="table",
        dpi=None,
    )
    (tmp_path / "attesi.json").write_text(json.dumps([case]))
    (tmp_path / "risultati.jsonl").write_text(
        json.dumps(
            dict(
                case,
                status=200,
                complete=True,
                quality_ok=True,
                structural_complete=False,
            )
        )
    )
    (folder / (key + ".jsonl")).write_text(
        json.dumps(dict(id=key, route="/ocr", pages=[]))
    )

    def digests():
        return {
            p: hashlib.sha256(p.read_bytes()).digest()
            for p in tmp_path.rglob("*")
            if p.is_file()
        }

    before = digests()
    assert live.main(["--output", str(tmp_path), "--evaluate-only"]) == 1
    assert before.items() <= digests().items()
    assert "Incomplete calibration" in (tmp_path / "decisione.md").read_text()


@pytest.fixture
def closed_run(tmp_path):
    import hashlib
    from scripts import verify_cpu_live as live

    def save(name, obj):
        raw = json.dumps(obj, sort_keys=True).encode()
        (tmp_path / name).write_bytes(raw)
        return hashlib.sha256(raw).hexdigest()

    (tmp_path / "traces").mkdir()
    (tmp_path / "prove").mkdir()
    matrix = list(live.cases())
    save("attesi.json", matrix)
    ids = sorted(live.REQUIRED)
    scores = dict.fromkeys(
        (
            "ocr",
            "seal",
            "table",
            "chart",
            "formula",
            "spotting",
            "omnidocbench",
            "real5",
        ),
        1.0,
    )
    build = "a" * 64
    protocol = dict(
        expected=ids,
        expected_counts={**dict.fromkeys(ids, 1), "load-25": 25, "office": 3},
        gpu=scores,
        model_sha256="1" * 64,
        references_sha256="2" * 64,
        fixtures={c["fixture"]: c["sha256"] for c in matrix},
        page_hashes={
            f"{c['fixture']}@{c['dpi']}": ["1" * 64] * c["pages"] for c in matrix
        },
        build=build,
        inputs=dict.fromkeys(ids, "b" * 64),
    )
    digest = save("protocollo.json", protocol)
    evidence = dict(
        model_sha256=protocol["model_sha256"],
        references_sha256=protocol["references_sha256"],
        protocol_sha256=digest,
        observations=[],
        requests=[c["id"] for c in matrix],
        cpu=scores,
        gpu_revision="1" * 40,
        gpu_equivalent=True,
        host_without_nvidia=True,
        duration_seconds=3600,
        resources_ok=True,
        qualified=True,
    )
    for i, name in enumerate(ids):
        rid = f"{i:032x}"
        item = dict(
            id=name,
            request_id=rid,
            requests_sha256=hashlib.sha256(
                "\n".join(evidence["requests"]).encode()
            ).hexdigest(),
            input_sha256="b" * 64,
            complete=True,
            quality_ok=True,
            trace_ok=True,
            build=build,
            protocol_sha256=digest,
            seconds=3600 if name == "soak" else 1,
            expected_count=protocol["expected_counts"][name],
            observed_count=protocol["expected_counts"][name],
            errors=0,
        )
        evidence["observations"].append(
            dict(item, trace_sha256=save(f"prove/{rid}.json", item))
        )
    save("misure.json", evidence)
    grid = bytearray()
    with (tmp_path / "risultati.jsonl").open("w") as results:
        for case in matrix:
            pages = []
            for i in range(case["pages"]):
                event = "element" if case["route"] == "/ocr" else f"first:{i}:1:0"
                pages.append(
                    dict(
                        index=i,
                        expected=[event],
                        events={event: "stop"},
                        checks=[],
                        grids={event: 144},
                        blocks={event: 0},
                        offsets={event: len(grid)},
                    )
                )
                grid.extend(b"image_tokens->nx = 12\nimage_tokens->ny = 12\n")
            trace = dict(
                id=case["id"],
                route=case["route"],
                task=case["task"],
                build=build,
                pages=pages,
                batches=[
                    dict(stage=s, indices=list(range(len(pages))))
                    for s in ("sent", "admitted", "completed")
                ],
            )
            row = dict(
                case,
                status=200,
                complete=True,
                structural_complete=True,
                payload_complete=True,
                generation_complete=True,
                required_checks_ok=True,
                trace_ok=True,
                quality_ok=True,
                seconds=1,
                build=build,
                protocol_sha256=digest,
                page_hashes=["1" * 64] * len(pages),
                trace_sha256=save(f"traces/{case['id']}.jsonl", trace),
            )
            print(json.dumps(row), file=results)
    path = tmp_path / "traces/grids.log"
    path.write_bytes(grid)
    argv = ["--output", str(tmp_path), "--evaluate-only"]
    assert live.main(argv) == 0
    rows = [
        json.loads(line)
        for line in (tmp_path / "risultati.jsonl").read_bytes().splitlines()
    ]
    return argv, rows, protocol, evidence


@pytest.mark.parametrize("defect", ["orphan", "duplicate"])
def test_reconciliation_rejects_unmatched_final_grid(tmp_path, closed_run, defect):
    import hashlib
    from scripts import verify_cpu_live as live

    _, rows, protocol, evidence = closed_run
    folder = tmp_path / "traces"
    if defect == "orphan":
        with (folder / "grids.log").open("ab") as log:
            log.write(b"image_tokens->nx = 12\nimage_tokens->ny = 12\n")
    else:
        # Keep digests and the set of raw grids valid. Only reuse the last offset.
        path = folder / (rows[-1]["id"] + ".jsonl")
        trace = json.loads(path.read_bytes())
        page = trace["pages"][-1]
        original = page["expected"][0]
        duplicate = f"first:{page['index']}:2:1"
        page["expected"].append(duplicate)
        page["events"][duplicate] = "stop"
        page["blocks"][duplicate] = 1
        page["grids"][duplicate] = page["grids"][original]
        page["offsets"][duplicate] = page["offsets"][original]
        assert verify_trace(
            trace, trace["id"], trace["route"], len(trace["pages"])
        ) == (True, True)
        raw = json.dumps(trace).encode()
        path.write_bytes(raw)
        rows[-1]["trace_sha256"] = hashlib.sha256(raw).hexdigest()
        (tmp_path / "risultati.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows)
        )
    errors = []
    live.evaluate(tmp_path, protocol, evidence, errors)
    assert errors == [
        "Unmatched processor grids" if defect == "orphan" else "Incomplete calibration"
    ]


def test_preserve_evaluation_history(tmp_path, closed_run, monkeypatch):
    from scripts import verify_cpu_live as live

    argv, *_ = closed_run
    monkeypatch.setattr(live, "uuid4", lambda: pytest.fail("unexpected UUID"))
    evidence = tmp_path / "misure.json"
    original = evidence.read_bytes()
    evidence.unlink()
    assert live.main(argv) == 1
    history = tmp_path / "valutazioni"
    failed = history / "0002"
    before = (failed / "valutazione.json").read_bytes()
    assert (failed / "decisione.md").read_text().startswith("# NO GO")
    evidence.write_bytes(original)
    assert live.main(argv) == 0
    assert (failed / "valutazione.json").read_bytes() == before
    passed = history / "0003"
    for folder, code in [(failed, 1), (passed, 0)]:
        info = json.loads((folder / "manifest.json").read_bytes())
        assert info["exit"] == code
        assert ("misure.json" in info["inputs"]) == (code == 0)
    assert (passed / "decisione.md").read_bytes() == (
        tmp_path / "decisione.md"
    ).read_bytes()


@pytest.mark.parametrize("side", ["cpu", "gpu"])
@pytest.mark.parametrize("value", [100, 10**400], ids=["percent", "overflow"])
def test_campaign_rejects_out_of_range_teds(closed_run, side, value):
    from scripts import verify_cpu_live as live

    _, rows, protocol, evidence = closed_run
    if side == "gpu":
        protocol["gpu"] = dict(protocol["gpu"], table=value)
    else:
        evidence["cpu"] = dict(evidence["cpu"], table=value)
    assert "Invalid TEDS" in live.campaign_errors(protocol, evidence, rows)


def test_null_completion_replaces_stale_go(tmp_path, closed_run):
    from scripts import verify_cpu_live as live

    argv, rows, _, _ = closed_run
    rows[0]["complete"] = None
    (tmp_path / "risultati.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows)
    )
    assert live.main(argv) == 1
    failed = tmp_path / "valutazioni/0002"
    assert json.loads((failed / "manifest.json").read_bytes())["exit"] == 1
    for folder in (failed, tmp_path):
        assert (folder / "decisione.md").read_text().startswith("# NO GO")
        report = json.loads((folder / "valutazione.json").read_bytes())
        assert report["complete"] == len(rows) - 1
        assert "Incomplete calibration" in report["errors"]


def test_evidence_cannot_replay_another_run(tmp_path, closed_run):
    from uuid import uuid4
    from scripts import verify_cpu_live as live

    argv, rows, protocol, evidence = closed_run
    rid = evidence["observations"][-1]["request_id"]
    path = tmp_path / "traces/grids.log"
    grid = path.read_bytes()
    assert live.campaign_errors(protocol, evidence, rows) == []
    for row in rows:
        row["id"] = uuid4().hex
    replay = dict(evidence, requests=[row["id"] for row in rows])
    errors = live.campaign_errors(protocol, replay, rows)
    assert len(errors) == len(evidence["observations"])
    assert all(e.startswith("Missing case measurements") for e in errors)
    extra = tmp_path / "prove" / ("f" * 32 + ".json")
    extra.write_bytes((tmp_path / f"prove/{rid}.json").read_bytes())
    assert live.main(argv) == 1
    extra.unlink()
    path.write_bytes(grid.replace(b"12", b"13", 1))
    assert live.main(argv) == 1
    path.write_bytes(grid)
    (tmp_path / f"prove/{rid}.json").unlink()
    assert live.main(argv) == 1


@pytest.mark.parametrize("case", ["load-25", "office"])
def test_replay_rejects_self_certified_count(tmp_path, closed_run, case):
    import hashlib
    from scripts import verify_cpu_live as live

    argv, _, protocol, evidence = closed_run
    assert protocol["expected_counts"][case] > 1
    item = next(o for o in evidence["observations"] if o["id"] == case)
    item.update(expected_count=1, observed_count=1)
    del item["trace_sha256"]
    raw = json.dumps(item).encode()
    (tmp_path / "prove" / (item["request_id"] + ".json")).write_bytes(raw)
    item["trace_sha256"] = hashlib.sha256(raw).hexdigest()
    (tmp_path / "misure.json").write_text(json.dumps(evidence))
    assert live.main(argv) == 1
    report = json.loads((tmp_path / "valutazione.json").read_bytes())
    assert report["errors"] == ["Missing case measurements for " + case]


@pytest.mark.parametrize("field", ["model_sha256", "references_sha256"])
def test_campaign_rejects_different_fingerprints(closed_run, field):
    from scripts import verify_cpu_live as live

    _, rows, protocol, evidence = closed_run
    evidence[field] = "3" * 64
    assert live.campaign_errors(protocol, evidence, rows)
    del evidence[field]
    assert live.campaign_errors(protocol, evidence, rows)


@pytest.mark.parametrize(
    "defect", ["missing-event", "planned-grid", "extra-offset", "extra-element-grid"]
)
def test_replay_rechecks_events_and_grids(tmp_path, closed_run, defect):
    import hashlib
    from scripts import verify_cpu_live as live

    _, rows, protocol, evidence = closed_run
    route = "/ocr" if defect == "extra-element-grid" else "/parse"
    row = next(r for r in rows if r["route"] == route)
    path = tmp_path / "traces" / (row["id"] + ".jsonl")
    trace = json.loads(path.read_bytes())
    page = trace["pages"][0]
    if defect == "missing-event":
        page["events"].clear()
    elif defect == "planned-grid":
        page["planned_tokens"] = page.pop("grids")
    elif defect == "extra-element-grid":
        page["grids"]["extra"] = 144
    else:
        page["offsets"]["reread:0:0"] = page["offsets"][page["expected"][0]]
    raw = json.dumps(trace).encode()
    path.write_bytes(raw)
    row["trace_sha256"] = hashlib.sha256(raw).hexdigest()
    (tmp_path / "risultati.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows)
    )
    errors = []
    live.evaluate(tmp_path, protocol, evidence, errors)
    assert "Incomplete calibration" in errors
