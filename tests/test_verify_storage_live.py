"""Exercise the live verifier's original-file check without an S3 endpoint."""

import hashlib
import json
from types import SimpleNamespace

import httpx
import pytest

from scripts.verify_storage_live import Verification


@pytest.mark.parametrize(
    "extra", [None, "input.png", "input.pdf", "input.bin", "input.md"]
)
# Random codes may start with an underscore or contain the field separator.
@pytest.mark.parametrize("job", ["test0001", "_est0001", "a__b__c1"])
def test_unnamed_markdown_is_not_an_uploaded_original(extra, job):
    source = b"synthetic upload"
    key = f"input.png__20261215T000000000000Z__{job}/manifest.json"
    files = {"input.md": b"recognized text"}
    if extra:
        files[extra] = source
    manifest = {
        "complete": True,
        "partial_ocr": False,
        "job_id": job,
        "created_at": "2026-12-15T00:00:00Z",
        "processing_time_ms": 10,
        "kind": "ocr",
        "images": [],
        "source": {"sha256": hashlib.sha256(source).hexdigest()},
        "artifacts": [
            {
                "key": name,
                "name": name,
                "sha256": hashlib.sha256(data).hexdigest(),
                "size": len(data),
            }
            for name, data in files.items()
        ],
    }
    files[key] = json.dumps(manifest).encode()
    client = SimpleNamespace(get=files.__getitem__, records=[])
    reply = httpx.Response(
        200,
        headers={
            "x-ocr-storage-status": "stored",
            "x-ocr-archive-key": key,
            "x-ocr-job-id": job,
        },
        json={"result": "recognized text"},
    )
    if extra:
        with pytest.raises(RuntimeError, match="Original unexpectedly stored"):
            Verification.check_archive(client, reply, source)
    else:
        record = Verification.check_archive(client, reply, source)
        assert record["markdown"] == "input.md"
