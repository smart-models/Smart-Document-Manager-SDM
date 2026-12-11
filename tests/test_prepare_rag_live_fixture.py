"""Verify that the live console fixture can coexist with frozen RAG results."""

import json

import httpx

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
