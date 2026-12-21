"""The normative RAG schema names both pinned PaddleOCR-VL tokenizer repositories.

PaddleOCR-VL 1.6 and 1.8 share one tokenizer.json, so chunks produced under
either identity are valid output. The three copies of the schema (API,
MCP package, test fixture) must stay byte-identical while they say so.
``ocr-rag-chunks.example.json`` is normative chunker output, used here only to
exercise the schema; archived ``json_rag`` files are covered elsewhere.
"""

import json
from pathlib import Path

import pytest

from ocrserver.chunking.errors import ChunkError
from ocrserver.chunking.validation import validate_output

ROOT = Path(__file__).resolve().parents[1]
SCHEMAS = [
    "ocrserver/chunking/rag.schema.json",
    "ocr-mcp-server/ocr_mcp/rag.schema.json",
    "tests/fixtures/ocr-rag-chunks.schema.json",
]
EXAMPLE = ROOT / "tests/fixtures/ocr-rag-chunks.example.json"


def _example_with(repo: str, revision: str) -> dict:
    """The normative example with every chunk relabelled to one identity."""
    payload = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    for chunk in payload["chunks"]:
        chunk["tokenizer"].update(repo=repo, revision=revision)
    return payload


def test_rag_schema_copies_are_byte_identical():
    assert len({(ROOT / path).read_bytes() for path in SCHEMAS}) == 1


@pytest.mark.parametrize(
    ("repo", "revision"),
    [
        ("PaddlePaddle/PaddleOCR-VL-1.6", "c5630abae1d940eafe0697512a0325494b02ab42"),
        ("PaddlePaddle/PaddleOCR-VL-1.8", "104b2c073daf3dd0fa96d2f1eca46c5002f0e6f5"),
    ],
)
def test_chunker_output_validates_with_either_pinned_repository(repo, revision):
    validate_output(_example_with(repo, revision))


def test_chunker_output_rejects_an_unknown_repository():
    payload = _example_with("PaddlePaddle/PaddleOCR-VL-2.0", "a" * 40)
    with pytest.raises(ChunkError) as raised:
        validate_output(payload)
    assert raised.value.code == "invalid_structure"


def _example_with_version(version: str) -> dict:
    """The normative example relabelled to one chunker version."""
    payload = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    for chunk in payload["chunks"]:
        chunk["chunker_version"] = version
        if chunk.get("document_context"):
            chunk["document_context"]["algorithm_profile"]["name"] = version
    return payload


def test_the_chunker_emits_version_1_2():
    # 1.2 divides a table of contents between rows under preserve_tables.
    from ocrserver.chunking.types import PROFILE, VERSION

    assert VERSION == "structural-dp-v1.2"
    assert PROFILE["name"] == VERSION
    payload = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    assert {chunk["chunker_version"] for chunk in payload["chunks"]} == {VERSION}


@pytest.mark.parametrize("version", ["structural-dp-v1.1", "structural-dp-v1.2"])
def test_archives_of_either_chunker_version_validate(version):
    from ocrserver.schemas import RagChunk

    payload = _example_with_version(version)
    validate_output(payload)
    for chunk in payload["chunks"]:
        assert RagChunk.model_validate(chunk).chunker_version == version


def test_an_unknown_chunker_version_is_rejected():
    with pytest.raises(ChunkError) as raised:
        validate_output(_example_with_version("structural-dp-v9.9"))
    assert raised.value.code == "invalid_structure"
