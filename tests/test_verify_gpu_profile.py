"""Contract tests for the HTTP-only GPU verifier."""

import httpx
import pytest

from scripts import verify_gpu_profile as profile


@pytest.mark.parametrize("status", [0, 429, 503, 200])
async def test_single_attempt_and_partial_success(status, tmp_path):
    seen = []

    def handler(request):
        seen.append(request.url.path)
        if not status:
            raise httpx.ReadTimeout("hidden")
        return httpx.Response(
            status,
            json={
                "pages": [
                    {"page": 1, "markdown": "ok"},
                    {"page": 2, "error": "failed"},
                    {"page": 3, "markdown": ""},
                ]
            },
        )

    source = tmp_path / "doc.pdf"
    source.write_bytes(b"pdf")
    async with httpx.AsyncClient(
        base_url="http://api", transport=httpx.MockTransport(handler)
    ) as client:
        row = await profile.measure(
            client, profile.Item(source, "parse", 3), "native", 0
        )
    assert seen == ["/parse"]
    assert row["valid"] == (2 if status == 200 else 0)
    assert row["error"] and "hidden" not in str(row)
    summary = profile.summarize([row], 30)
    assert summary["pages_per_minute"] == (4 if status == 200 else 0)
    assert summary["complete_documents"] == 0 and summary["failed"] == 1


async def test_crop_rejects_truncation(tmp_path):
    source = tmp_path / "image.png"
    source.write_bytes(b"png")

    def handler(request):
        assert request.url.path == "/ocr"
        return httpx.Response(
            200,
            json={"result": "private", "warnings": [{"code": "generation_truncated"}]},
        )

    async with httpx.AsyncClient(
        base_url="http://api", transport=httpx.MockTransport(handler)
    ) as client:
        row = await profile.measure(
            client, profile.Item(source, "table", 1), "crops", 0
        )
    assert row["error"] and "private" not in str(row)


def test_trial_port_and_identity_guard(monkeypatch, tmp_path):
    import argparse

    args = argparse.Namespace(
        campaign=tmp_path, device=2, variant="B", env_file=tmp_path / "test.env"
    )
    args.env_file.write_text("OCR_SERVER_PORT=8087\n")
    monkeypatch.delenv("OCR_SERVER_PORT", raising=False)
    monkeypatch.setattr(
        profile.gpu_trial,
        "main",
        lambda argv: {"port": 8087, "run_identity": "x", "identity_ok": True},
    )
    assert profile.trial_target(args)[0] == "http://127.0.0.1:8087"
    monkeypatch.setattr(
        profile.gpu_trial,
        "main",
        lambda argv: {"port": 8020, "run_identity": "x", "identity_ok": True},
    )
    with pytest.raises(ValueError):
        profile.trial_target(args)


@pytest.mark.parametrize(
    "count,location,error",
    [
        (20, None, "incomplete_document"),
        (38, "page", "generation_truncated"),
        (38, "body", "generation_truncated"),
        (38, None, None),
    ],
)
async def test_document_requires_all_pages(tmp_path, count, location, error):
    seen = []

    def handler(request):
        seen.append(request)
        pages = [{"page": i + 1, "markdown": "private"} for i in range(count)]
        body = {"pages": pages}
        if location:
            target = body if location == "body" else pages[-1]
            target["warnings"] = [{"code": "generation_truncated"}]
        return httpx.Response(200, json=body)

    pdf = tmp_path / "secret.pdf"
    pdf.write_bytes(b"pdf")
    async with httpx.AsyncClient(
        base_url="http://api", transport=httpx.MockTransport(handler)
    ) as client:
        row = await profile.measure(
            client, profile.Item(pdf, "parse", 38), "document", 0
        )
    assert (row["expected"], row["valid"]) == (38, count)
    assert row["error"] == error
    assert len(seen) == 1 and b"\r\n\r\n38\r\n" in seen[0].content
    assert "private" not in str(row) and "secret" not in str(row)


def test_page_count_closes_pdf_without_context_manager(monkeypatch):
    """The pinned pypdfium2 4.30.1 document cannot be used in a with statement."""
    import sys
    from types import SimpleNamespace

    closed = []

    class Document:
        def __init__(self, path):
            self.path = path

        def __len__(self):
            return 38

        def close(self):
            closed.append(self.path)

    monkeypatch.setitem(sys.modules, "pypdfium2", SimpleNamespace(PdfDocument=Document))
    assert profile.page_count("report.pdf") == 38
    assert closed == ["report.pdf"]


async def test_document_rejects_unexpected_page_count(tmp_path, monkeypatch):
    import argparse

    monkeypatch.setattr(profile, "page_count", lambda path: 20)
    args = argparse.Namespace(
        scenario="document",
        pdf=tmp_path / "report.pdf",
        expected_pages=38,
        output_dir=tmp_path / "out",
    )
    with pytest.raises(ValueError, match="page count"):
        await profile.run(args)
    assert not args.output_dir.exists()


def test_repeat_unique_prefix(tmp_path):
    crops = []
    for i in range(2):
        path = tmp_path / str(i)
        path.write_bytes(bytes([i]))
        crops.append(profile.Item(path, "chart", 1))
    assert profile.repeat_crop(crops, "6e34", 3) == [crops[0]] * 3
    for items in (crops[1:], crops[:1] * 2):
        with pytest.raises(ValueError):
            profile.repeat_crop(items, "6e34", 3)


async def test_repeat_overlaps_native_without_retaining_text(tmp_path, monkeypatch):
    import argparse
    import asyncio
    import json

    path = tmp_path / "secret.png"
    path.write_bytes(bytes([0]))
    args = argparse.Namespace(
        scenario="repeat",
        corpus=tmp_path,
        crop_id="6e34",
        repeat=6,
        output_dir=tmp_path / "out",
        clients=2,
    )
    docs = [profile.Item(path, "parse", 1)]
    crops = [profile.Item(path, "chart", 1)]
    monkeypatch.setattr(profile, "corpus", lambda *a: (docs, crops))
    monkeypatch.setattr(profile, "trial_target", lambda a: ("http://api", "", "stable"))
    finished = asyncio.Event()
    reads = 0

    async def handler(request):
        nonlocal reads
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "healthy"})
        if request.url.path == "/parse":
            assert b"\r\n\r\n20\r\n" in request.content
            await asyncio.wait_for(finished.wait(), 2)
            return httpx.Response(
                200, json={"pages": [{"page": 1, "markdown": "private"}]}
            )
        reads += 1
        if reads == 6:
            finished.set()
        warnings = [{"code": "generation_truncated"}] if reads == 2 else []
        return httpx.Response(200, json={"result": "private", "warnings": warnings})

    client = httpx.AsyncClient(
        base_url="http://api", transport=httpx.MockTransport(handler)
    )
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: client)
    assert await profile.run(args) == 1
    summary = json.loads((args.output_dir / "summary.json").read_text())
    assert summary["crop_reads"] == summary["overlapping_crops"] == 6
    assert summary["crop_truncations"] == 1
    for report in args.output_dir.iterdir():
        assert (
            "private" not in report.read_text() and "secret" not in report.read_text()
        )
