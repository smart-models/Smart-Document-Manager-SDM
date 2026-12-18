"""Offline checks for the CPU development review gate."""

import csv
import json
import os
from hashlib import sha256

import pytest

from scripts import review_cpu_references as review


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def dataset(tmp_path):
    corpus = tmp_path / "corpus"
    protocol = tmp_path / "protocol.json"
    output = tmp_path / "review"
    data = {"pairs": [], "pages": []}
    for i in range(44):
        name = f"crops/ocr/{i}.png" if i < 30 else f"pages/{i}.jpg"
        if i == 43:
            name = "pdf/42.pdf"
        path = corpus / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"identical fixture")
        truth = path.with_suffix(".truth.json")
        truth.write_text('{"text":"</script><img src=x>"}', encoding="utf-8")
        if i < 30:
            data["pairs"].append(
                dict(file=name, input=digest(path), truth=digest(truth), task="ocr")
            )
        else:
            data["pages"].append(
                dict(
                    file=name,
                    sha256=digest(path),
                    truth=truth.relative_to(corpus).as_posix(),
                    truth_sha256=digest(truth),
                )
            )
    dev = [p["file"] for p in data["pages"]]
    (corpus / "split.json").write_text(json.dumps({"dev": dev, "holdout": []}))
    protocol.write_text(json.dumps(data))
    return protocol, corpus, output


def run(cmd, dataset):
    protocol, corpus, output = dataset
    return review.main(
        [
            cmd,
            "--protocol",
            str(protocol),
            "--corpus",
            str(corpus),
            "--output",
            str(output),
        ]
    )


def save(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], quoting=csv.QUOTE_ALL)
        writer.writeheader()
        writer.writerows(rows)


def test_review_binds_exact_pair(dataset):
    protocol, corpus, output = dataset
    original = corpus / "crops/ocr/0.truth.json"
    before = digest(original)
    assert run("prepare", dataset) == 0
    assert "</script><img" not in (output / "index.html").read_text(encoding="utf-8")
    csv_path = output / "giudizi.csv"
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len({row["id"] for row in rows}) == 44
    assert all(row["status"] == "pending" for row in rows)
    assert run("validate", dataset) != 0
    assert len(json.loads((output / "esito.json").read_bytes())["pending"]) == 44
    for row in rows:
        row.update(
            status="approved", reviewer="Zoë", date="2026-12-17", note='a,"b"\nc'
        )
    for invalid in (
        rows[:-1],
        [rows[1], *rows[1:]],
        [dict(rows[0], status="uncertain"), *rows[1:]],
    ):
        save(csv_path, invalid)
        assert run("validate", dataset) != 0
    copy = output / "corrections/0.json"
    copy.write_bytes(b'{"text":"a"}')
    rows[0].update(
        status="corrected",
        correction="corrections/0.json",
        correction_sha256=digest(copy),
    )
    for fault in (
        dict(reviewer=" "),
        dict(date=""),
        dict(correction_sha256=""),
        dict(correction="corrections/../outside.json"),
        dict(correction="corrections/absent.json"),
    ):
        (output / "outside.json").write_bytes(copy.read_bytes())
        save(csv_path, [dict(rows[0], **fault), *rows[1:]])
        assert run("validate", dataset) != 0
    save(csv_path, rows)
    snapshot = csv_path.read_bytes()
    copy.write_bytes(b'{"text":"b"}')
    assert run("validate", dataset) != 0
    assert not (output / "manifest.json").exists()
    copy.write_bytes(b'{"text":"a"}')
    assert run("prepare", dataset) == 0
    assert csv_path.read_bytes() == snapshot
    assert run("validate", dataset) == 0
    manifest = review.validated_manifest(*dataset)
    assert manifest["records"][0]["truth_sha256"] == digest(original) == before
    assert manifest["records"][0]["correction_sha256"] == digest(copy)
    assert [r["file"] for r in manifest["records"][-2:]] == [
        "pages/42.jpg",
        "pdf/42.pdf",
    ]
    assert manifest["protocol_sha256"] == digest(protocol)
    assert manifest["judgments_sha256"] == digest(csv_path)
    for target in (
        copy,
        original,
        corpus / "crops/ocr/0.png",
        csv_path,
        protocol,
        output / "manifest.json",
    ):
        content = target.read_bytes()
        target.write_bytes(content + b"x")
        with pytest.raises(ValueError):
            review.validated_manifest(*dataset)
        target.write_bytes(content)
    rows[0]["status"] = "pending"
    save(csv_path, rows)
    assert run("validate", dataset) != 0
    assert not (output / "manifest.json").exists()


@pytest.mark.parametrize("fault", ["null_file", "list_original", "null_text"])
def test_invalid_review_replaces_previous_outcome(dataset, fault):
    protocol, corpus, output = dataset
    data = json.loads(protocol.read_bytes())
    if fault == "list_original":
        original = corpus / "crops/ocr/0.truth.json"
        original.write_bytes(b"[]")
        data["pairs"][0]["truth"] = digest(original)
        protocol.write_text(json.dumps(data))
    assert run("prepare", dataset) == 0
    path = output / "giudizi.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        row.update(status="approved", reviewer="Test", date="2026-12-17")
    copy = output / "corrections/0.json"
    copy.write_bytes(b'{"text":null}' if fault == "null_text" else b'{"text":"a"}')
    rows[0].update(
        status="corrected",
        correction="corrections/0.json",
        correction_sha256=digest(copy),
    )
    save(path, rows)
    if fault == "null_file":
        data["pairs"][0]["file"] = None
        protocol.write_text(json.dumps(data))
    manifest = output / "manifest.json"
    manifest.write_text(
        json.dumps(dict(protocol_sha256="", judgments_sha256="", records=[]))
    )
    result = output / "esito.json"
    result.write_text('{"valid":true}')
    with pytest.raises(ValueError):
        review.validated_manifest(*dataset)
    assert run("validate", dataset) != 0
    assert not manifest.exists()
    assert json.loads(result.read_bytes())["valid"] is False


@pytest.mark.parametrize(
    "fault", ["duplicate", "escape", "holdout", "holdout_truth", "changed", "digest"]
)
def test_prepare_refuses_invalid_set(dataset, fault):
    protocol, corpus, output = dataset
    data = json.loads(protocol.read_bytes())
    first = data["pairs"][0]
    if fault == "duplicate":
        data["pairs"][1] = first
    elif fault == "escape":
        first["file"] = "../outside.png"
    elif fault == "holdout":
        (corpus / "split.json").write_text(json.dumps({"dev": [], "holdout": []}))
    elif fault == "holdout_truth":
        split = corpus / "split.json"
        split.write_text(
            json.dumps(dict(json.loads(split.read_bytes()), holdout=["pages/99.jpg"]))
        )
        page = data["pages"][0]
        ref = corpus / "pages/99.truth.json"
        ref.write_bytes((corpus / page["truth"]).read_bytes())
        page["truth"] = "pages/99.truth.json"
    elif fault == "changed":
        (corpus / first["file"]).write_bytes(b"changed")
    else:
        data["pages"][0]["truth_sha256"] = "0" * 64
    protocol.write_text(json.dumps(data))
    assert run("prepare", dataset) != 0
    assert not (output / "index.html").exists()


@pytest.mark.parametrize("internal", [False, True])
def test_symlink_escape(dataset, internal):
    _, corpus, _ = dataset
    path = corpus / "crops/ocr"
    outer = (corpus if internal else corpus.parent) / "outside"
    path.rename(outer)
    if internal:
        split = corpus / "split.json"
        data = json.loads(split.read_bytes())
        data["holdout"] = ["outside/0.png"]
        split.write_text(json.dumps(data))
    if os.name == "nt":
        from _winapi import CreateJunction

        CreateJunction(str(outer), str(path))
    else:
        path.symlink_to(outer, target_is_directory=True)
    assert run("prepare", dataset) != 0


@pytest.mark.parametrize("prepared", [False, True])
def test_validate_leaves_unrelated_directory_intact(dataset, prepared):
    output = dataset[2]
    if prepared:
        assert run("prepare", dataset) == 0
    else:
        output.mkdir()
        (output / "index.html").write_bytes(b"untouched")
    existing = output / "manifest.json"
    existing.write_bytes(b"{}")
    assert run("validate", dataset) != 0
    assert existing.read_bytes() == b"{}"
    if not prepared:
        assert run("prepare", dataset) != 0
        assert (output / "index.html").read_bytes() == b"untouched"
