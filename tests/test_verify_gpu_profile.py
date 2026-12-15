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
