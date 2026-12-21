"""Verify that the live console fixture can coexist with frozen RAG results."""

import json
import sys

import httpx
import pytest

from scripts import prepare_rag_live_fixture as fixture


def test_build_and_clean_alongside_a_frozen_corpus(tmp_path, monkeypatch):
    frozen = tmp_path / "benchmarks/results/rag-tests-2026-10-03/corpus.json"
    frozen.parent.mkdir(parents=True)
    original = b'{"documents":[{"source_key":"frozen/json_rag.json"}]}'
    frozen.write_bytes(original)
    output = tmp_path / fixture.OUTPUT.relative_to(fixture.ROOT)
    monkeypatch.setattr(fixture, "OUTPUT", output)
    monkeypatch.setattr(fixture, "CORPUS", output / "corpus.json")
    pdf = tmp_path / "test.pdf"
    pdf.write_bytes(b"fixture input")
    monkeypatch.setattr(fixture, "document", lambda name: pdf)
    monkeypatch.setattr(
        fixture, "DOCUMENTS", {"sample": ("https://example.org", "", None)}
    )
    deleted = []

    def handle(request):
        if request.method == "DELETE":
            deleted.append((request.url.params["prefix"], json.loads(request.content)))
            return httpx.Response(200)
        if request.url.path == "/parse":
            return httpx.Response(
                200,
                headers={
                    "x-ocr-storage-status": "stored",
                    "x-ocr-archive-key": "sample/manifest.json",
                    "x-ocr-job-id": "sample-job",
                },
                json={"pages": [{}], "json_rag": {}, "usage": {"tokenizer": "fixture"}},
            )
        if request.url.path == "/storage/archive":
            return httpx.Response(
                200,
                json={
                    "files": [{"key": "sample/json_rag.json", "name": "json_rag.json"}]
                },
            )
        assert request.url.path == "/storage/file"
        return httpx.Response(200, json={})

    with httpx.Client(
        base_url="http://test", transport=httpx.MockTransport(handle)
    ) as api:
        fixture.build(api)
        assert (
            json.loads(fixture.CORPUS.read_text())["documents"][0]["job_id"]
            == "sample-job"
        )
        fixture.clean(api)
    assert deleted == [("sample/", {"confirm": "sample-job"})]
    assert not fixture.CORPUS.exists()
    assert frozen.read_bytes() == original


def test_wrong_endpoint_cannot_confirm_cleanup(tmp_path, monkeypatch):
    corpus = tmp_path / "corpus.json"
    monkeypatch.setattr(fixture, "CORPUS", corpus)
    fixture.write_corpus([{"document": "d", "prefix": "p/", "job_id": "j"}])
    with (
        httpx.Client(
            base_url="http://test",
            transport=httpx.MockTransport(
                lambda _: httpx.Response(404, text="Not found")
            ),
        ) as api,
        pytest.raises(httpx.HTTPStatusError),
    ):
        fixture.clean(api)
    assert corpus.exists()
    with httpx.Client(
        base_url="http://test",
        transport=httpx.MockTransport(
            lambda _: httpx.Response(
                404, json={"detail": {"code": "storage_not_found"}}
            )
        ),
    ) as api:
        fixture.clean(api)
    assert not corpus.exists()


def test_overlapping_fixture_commands_do_not_start_a_second_job(tmp_path, monkeypatch):
    monkeypatch.setattr(fixture, "OUTPUT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["fixture", "build"])
    calls = []

    def build(api):
        calls.append("build")
        if len(calls) == 1:
            with pytest.raises(SystemExit, match="already running"):
                fixture.main()

    monkeypatch.setattr(fixture, "build", build)
    assert fixture.main() == fixture.main() == 0
    assert calls == ["build", "build"]
