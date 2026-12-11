"""Build the live fixture of ``frontend/tests/rag-repair-live.spec.mjs``.

The suite repairs stored ``json_rag`` of three public documents. This script
makes that fixture from scratch, on any host with the full stack (storage
enabled): it downloads the pinned PDFs, checks their SHA-256, parses them
through ``/parse`` so the API archives them, and writes ``corpus.json`` with
the responses under ``benchmarks/results/rag-live`` (gitignored),
where the suite reads them.

    python scripts/prepare_rag_live_fixture.py build
    (cd frontend && OCR_UI_BASE_URL=http://127.0.0.1:8020 npm run test:live)
    python scripts/prepare_rag_live_fixture.py clean

``clean`` deletes from the store only the archives ``build`` recorded, each
confirmed by its job id. The bearer token is read from the environment or
``.env`` and never printed.
"""

from __future__ import annotations

import argparse
import errno
import hashlib
import json
import os
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import httpx
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "benchmarks/cache/rag-live"
OUTPUT = ROOT / "benchmarks/results/rag-live"
CORPUS = OUTPUT / "corpus.json"

# name the suite searches -> (public URL, SHA-256, first pages to keep or None)
DOCUMENTS = {
    "irs-1040-2025": (
        "https://www.irs.gov/pub/irs-prior/f1040--2025.pdf",
        "3d31c226df0d189ced80e039d01cf0f8820c1019681a0f0ca6264de277b7e982",
        None,
    ),
    "bert": (
        "https://arxiv.org/pdf/1810.04805v2",
        "5692a5514787a8c6727b4ff3b726a3385798bc68e12138d1d4af83947e2acf6e",
        None,
    ),
    "istat-rapporto-2025-cap1-pages001-020": (
        "https://www.istat.it/wp-content/uploads/2025/05/RA-2025-Capitolo-1.pdf",
        "9f82c6cd4dfb4822e7211b5dd93f2b54b4bd685f54a82769529f744eed7916a4",
        20,
    ),
}


def digest(data: bytes) -> str:
    """Return the SHA-256 hex digest of the supplied bytes."""
    return hashlib.sha256(data).hexdigest()


def client() -> httpx.Client:
    """An API client for the local stack, authenticated when a token is set."""
    env = {**dotenv_values(ROOT / ".env"), **os.environ}
    headers = {}
    if env.get("UPSTREAM_CLIENT_TOKEN"):
        headers["Authorization"] = "Bearer " + env["UPSTREAM_CLIENT_TOKEN"]
    base = "http://127.0.0.1:" + env.get("OCR_SERVER_PORT", "8020")
    return httpx.Client(base_url=base, headers=headers, timeout=1800)


def document(name: str) -> Path:
    """The pinned PDF, cut to its first pages when the fixture uses a part."""
    url, expected, pages = DOCUMENTS[name]
    CACHE.mkdir(parents=True, exist_ok=True)
    source = CACHE / f"{name}.source.pdf"
    if not source.exists() or digest(source.read_bytes()) != expected:
        response = httpx.get(url, follow_redirects=True, timeout=600)
        response.raise_for_status()
        if digest(response.content) != expected:
            raise SystemExit(f"{name}: the PDF at {url} is not the pinned one")
        source.write_bytes(response.content)
    if pages is None:
        return source
    import pypdfium2

    target = CACHE / f"{name}.pdf"
    part = pypdfium2.PdfDocument.new()
    part.import_pages(pypdfium2.PdfDocument(source), list(range(pages)))
    part.save(target)
    return target


def write_corpus(records: list[dict]) -> None:
    """Record every archive this script created, for the suite and ``clean``."""
    temporary = CORPUS.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(
            {
                "built_at": datetime.now(timezone.utc).isoformat(),
                "documents": records,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    temporary.replace(CORPUS)


def parse(api: httpx.Client, name: str, records: list[dict]) -> None:
    """Parse and archive one document and complete its corpus record."""
    path = document(name)
    response = api.post(
        "/parse",
        files={"file": (f"{name}.pdf", path.read_bytes(), "application/pdf")},
        data={"output": "both", "json_rag": "true"},
    )
    response.raise_for_status()
    if response.headers.get("x-ocr-storage-status") != "stored":
        raise SystemExit("The archive store must be enabled: nothing was stored")
    prefix = response.headers["x-ocr-archive-key"][: -len("manifest.json")]
    record = {
        "document": f"{name}.pdf",
        "prefix": prefix,
        "job_id": response.headers["x-ocr-job-id"],
    }
    # Before any check: a failure below must leave `clean` a record to delete.
    records.append(record)
    write_corpus(records)
    parsed = response.json()
    archive = api.get("/storage/archive", params={"prefix": prefix})
    archive.raise_for_status()
    key = next(
        file["key"]
        for file in archive.json()["files"]
        if file["name"] == "json_rag.json"
    )
    stored = api.get("/storage/file", params={"key": key})
    stored.raise_for_status()
    if stored.json() != parsed["json_rag"]:
        raise SystemExit(f"{name}: the stored json_rag differs from the response")
    target = OUTPUT / f"{name}.response.json"
    target.write_bytes(response.content)
    record.update(
        source_url=DOCUMENTS[name][0],
        first_page=1,
        last_page=len(parsed["pages"]),
        response_sha256=digest(response.content),
        source_key=key,
        source_sha256=digest(stored.content),
        tokenizer=parsed["usage"]["tokenizer"],
        response_file=target.name,
    )
    write_corpus(records)


def build(api: httpx.Client) -> None:
    """Parse the three documents and write the corpus the suite reads."""
    if CORPUS.exists():
        raise SystemExit(f"{CORPUS} exists: run `clean` before building again")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    for name in DOCUMENTS:
        parse(api, name, records)
        print(f"{name}: {records[-1]['last_page']} pages archived")


def clean(api: httpx.Client) -> None:
    """Delete the archives ``build`` recorded, and the corpus file."""
    if not CORPUS.exists():
        raise SystemExit(f"{CORPUS} is absent: nothing to clean")
    records = json.loads(CORPUS.read_text(encoding="utf-8"))["documents"]
    for record in records:
        response = api.request(
            "DELETE",
            "/storage/archive",
            params={"prefix": record["prefix"]},
            json={"confirm": record["job_id"]},
        )
        if response.status_code == 404:
            try:
                body = response.json()
            except ValueError:
                body = None
            if body == {"detail": {"code": "storage_not_found"}}:
                print(f"{record['document']}: archive already absent")
                continue
        response.raise_for_status()
        print(f"{record['document']}: archive removed ({response.status_code})")
    CORPUS.unlink()


@contextmanager
def fixture_lock():
    """Keep simultaneous build and clean commands out of the same manifest."""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    # Keep the file in place: the OS releases its lock when the handle closes,
    # including after a crash. Unlinking it would let two processes lock
    # different files under the same name.
    with (OUTPUT / ".fixture.lock").open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                raise
            raise SystemExit("A fixture command is already running") from exc
        yield


def main() -> int:
    """Run one command against the local stack."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("build", "clean"))
    args = parser.parse_args()
    with fixture_lock(), client() as api:
        (build if args.command == "build" else clean)(api)
    return 0


if __name__ == "__main__":
    sys.exit(main())
