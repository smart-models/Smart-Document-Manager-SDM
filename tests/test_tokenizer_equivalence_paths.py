"""Archives cross the PaddleOCR-VL 1.6 and 1.8 tokenizer identities over HTTP.

Both pinned revisions ship one tokenizer.json, so a server running either
version must keep chunking and refining what the other produced:

- ``/chunk`` with a parse archived under the other identity;
- ``/parse/chunks`` with a new file, carrying the server's own identity;
- ``/storage/rag/refine`` on a stored 1.6 ``json_rag``, saved and read back;
- the rollback case: a 1.8 parse chunked by a 1.6 build that has the
  equivalence table.

Each test pins the server identity explicitly through ``paddle_identity``, so
the tests keep their meaning whichever model the code makes active.
"""

import base64
import hashlib
import json
from pathlib import Path

import httpx
import pytest

from ocr_server import create_app
from ocrserver.chunking.engine import chunk_document
from ocrserver.chunking.tokenizer import PaddleTokenizer
from ocrserver.chunking.validation import validate_output
from ocrserver.config import Settings
from ocrserver.rag_split import render_fragment
from ocrserver.schemas import ChunkOptions
from ocrserver.storage_browser import StorageBrowser
from ocrserver.token_count import ContentTokenCounter
from test_api_json_rag import BlockPipeline
from test_chunk_engine import document
from test_chunk_tokenizer import UnicodeTokenizer
from test_mcp_schema import FakeRecognizer
from test_mcp_tools import PNG
from test_storage_browser import MemoryS3, configured

ROOT = Path(__file__).resolve().parents[1]
V16 = ("PaddlePaddle/PaddleOCR-VL-1.6", "c5630abae1d940eafe0697512a0325494b02ab42")
V18 = ("PaddlePaddle/PaddleOCR-VL-1.8", "104b2c073daf3dd0fa96d2f1eca46c5002f0e6f5")
LABEL_16 = "@".join(V16)
LABEL_18 = "@".join(V18)


class Identity:
    """A server tokenizer identity: chunk tokenizer plus content-token counter."""

    def __init__(self, tokenizer, counter):
        self.tokenizer = tokenizer
        self.counter = counter


@pytest.fixture
def paddle_identity(tmp_path, monkeypatch):
    """Build the local tokenizer of a server whose active model is ``repo``.

    The cache holds only that repository's snapshot; both pinned identities
    map to its hash, as they do in production where the files are identical.
    """

    def make(repo: str, revision: str) -> Identity:
        monkeypatch.setattr("ocrserver.token_count.MODEL_REPO", repo)
        monkeypatch.setattr("ocrserver.chunking.tokenizer.MODEL_REPO", repo)
        snapshot = (
            tmp_path / "hub" / f"models--{repo.replace('/', '--')}" / "snapshots"
        ) / revision
        snapshot.mkdir(parents=True)
        tokenizer_json = snapshot / "tokenizer.json"
        tokenizer_json.write_text("{}", encoding="utf-8")
        digest = hashlib.sha256(tokenizer_json.read_bytes()).hexdigest()
        monkeypatch.setattr(
            "ocrserver.chunking.tokenizer.KNOWN_TOKENIZER_SHA256",
            {V16: digest, V18: digest},
        )
        return Identity(
            PaddleTokenizer(
                str(tmp_path), revision, loader=lambda _: UnicodeTokenizer()
            ),
            ContentTokenCounter(
                str(tmp_path), revision, loader=lambda _: UnicodeTokenizer()
            ),
        )

    return make


class PaddleRuntime:
    """Execute chunk requests inline with a given Paddle tokenizer."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.calls = []

    async def run(self, request, *, scope=None):
        self.calls.append(request)
        return chunk_document(
            request["parsed_document"],
            ChunkOptions(**request["options"]),
            self.tokenizer,
            source_id=request.get("source_id"),
            lang=request.get("lang"),
            accept_truncated=request.get("accept_truncated", False),
            scope=scope,
        )

    async def close(self):
        pass


def _client(identity: Identity) -> httpx.AsyncClient:
    app = create_app(
        Settings(),
        BlockPipeline(),
        FakeRecognizer(),
        token_counter=identity.counter,
        chunk_runtime=PaddleRuntime(identity.tokenizer),
    )
    return httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://test")


def _archived_parse(label: str) -> dict:
    """A stored /parse document declaring the tokenizer it was counted with."""
    parsed = document(("text", "Testo archiviato del chunk"))
    parsed["usage"] = {"tokenizer": label, "content_tokens": 26, "blocks": 1}
    return parsed


async def test_archived_16_parse_chunks_over_http_on_an_18_server(paddle_identity):
    identity = paddle_identity(*V18)
    async with _client(identity) as client:
        response = await client.post(
            "/chunk",
            json={
                "parsed_document": _archived_parse(LABEL_16),
                "options": {"max_tokens": 256},
            },
        )
    assert response.status_code == 200, response.text
    body = response.json()
    validate_output(body)
    assert {chunk["tokenizer"]["repo"] for chunk in body["chunks"]} == {V18[0]}


async def test_new_file_parse_chunks_over_http_carries_the_18_identity(
    paddle_identity,
):
    identity = paddle_identity(*V18)
    async with _client(identity) as client:
        response = await client.post(
            "/parse/chunks",
            files={
                "file": ("page.png", base64.b64decode(PNG), "image/png"),
                "options": (None, json.dumps({"max_tokens": 256})),
            },
        )
    assert response.status_code == 200, response.text
    body = response.json()
    validate_output(body)
    assert {chunk["tokenizer"]["repo"] for chunk in body["chunks"]} == {V18[0]}
    assert identity.counter.label == LABEL_18


async def test_archived_18_parse_chunks_over_http_on_a_16_build_with_equivalence(
    paddle_identity,
):
    identity = paddle_identity(*V16)
    async with _client(identity) as client:
        response = await client.post(
            "/chunk",
            json={
                "parsed_document": _archived_parse(LABEL_18),
                "options": {"max_tokens": 256},
            },
        )
    assert response.status_code == 200, response.text
    assert {chunk["tokenizer"]["repo"] for chunk in response.json()["chunks"]} == {
        V16[0]
    }


async def test_stored_16_json_rag_refines_saves_and_rereads_on_an_18_server(
    paddle_identity,
):
    identity = paddle_identity(*V18)
    settings = configured(api_tokens="api-secret:test")
    s3 = MemoryS3()
    storage = StorageBrowser(settings, client=s3, writer_factory=lambda: s3)
    # The browser would build PaddleTokenizer from settings; give it the 1.8
    # identity of this server instead of a real tokenizers-library load.
    storage._rag_counter_instance = identity.tokenizer
    app = create_app(
        settings, BlockPipeline(), FakeRecognizer(), storage_browser=storage
    )
    prefix = s3.current_archive()
    source_bytes = (ROOT / "tests/fixtures/json-rag-v1.6.json").read_bytes()
    source = json.loads(source_bytes)
    key = prefix + "json_rag.json"
    s3.objects[key] = source_bytes
    manifest = json.loads(s3.objects[prefix + "manifest.json"])
    manifest["artifacts"].append(
        {"name": "json_rag.json", "key": key, "size": len(source_bytes)}
    )
    s3.objects[prefix + "manifest.json"] = json.dumps(manifest).encode()
    full = len(source["chunks"][0]["text"])
    payload = {
        "source_key": key,
        "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "execution_id": "79e33f8f-95ed-48f4-af27-1a9daab51bca",
        "created_at": "2026-12-09T12:30:00Z",
        "options": {"min_tokens": 5, "max_tokens": 1000},
        "groups": [[[0, 0, 9], [0, 9, full], 1]],
        "overrides": [[]],
    }
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app),
        base_url="http://test",
        headers={"Authorization": "Bearer api-secret"},
    ) as http:
        response = await http.post("/storage/rag/refine", json=payload)
    await storage.close()
    assert response.status_code == 200, response.text
    saved = json.loads(s3.objects[response.json()["file"]["key"]])
    assert saved["metadata"]["model_name"] == V16[0]
    assert saved["metadata"]["tokenizer"] == LABEL_16
    head = render_fragment(source["chunks"][0]["text"], [(0, 0, 9), (0, 9, full)])
    assert [chunk["text"] for chunk in saved["chunks"]] == [
        head + "\n\n" + source["chunks"][1]["text"]
    ]
