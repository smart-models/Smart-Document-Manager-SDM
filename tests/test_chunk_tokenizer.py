"""Mandatory Paddle counts are isolated from legacy best-effort OCR state."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from ocrserver.chunking.errors import ChunkError
from ocrserver.chunking.tokenizer import PaddleTokenizer

COMMIT = "104b2c073daf3dd0fa96d2f1eca46c5002f0e6f5"
REPO = "PaddlePaddle/PaddleOCR-VL-1.8"


def cache_file(root: Path) -> Path:
    path = root / "hub" / f"models--{REPO.replace('/', '--')}"
    snapshot = path / "snapshots" / COMMIT
    snapshot.mkdir(parents=True)
    (snapshot / "tokenizer.json").write_text("{}", encoding="utf-8")
    (path / "refs").mkdir()
    (path / "refs" / "main").write_text(COMMIT, encoding="utf-8")
    return snapshot / "tokenizer.json"


class UnicodeTokenizer:
    """Encode one token per Unicode code point with exact character offsets."""

    def encode(self, text, *, add_special_tokens):
        assert add_special_tokens is False
        return SimpleNamespace(
            ids=list(range(len(text))),
            offsets=[(index, index + 1) for index in range(len(text))],
        )


def test_local_paddle_identity_uses_resolved_commit_and_codepoint_offsets(
    tmp_path,
):
    cache_file(tmp_path)
    tokenizer = PaddleTokenizer(
        str(tmp_path), "main", loader=lambda _: UnicodeTokenizer()
    )
    assert tokenizer.count("é😀a") == 3
    assert tokenizer.offsets("é😀a") == [(0, 1), (1, 2), (2, 3)]
    assert tokenizer.identity == {
        "repo": REPO,
        "revision": COMMIT,
        "sha256": "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a",
        "library_version": "0.23.2",
    }
    tokenizer.assert_compatible(None)
    tokenizer.assert_compatible(f"{REPO}@main")
    tokenizer.assert_compatible(f"{REPO}@{COMMIT}")


def test_failed_local_load_can_recover_without_process_restart(tmp_path):
    tokenizer = PaddleTokenizer(
        str(tmp_path), COMMIT, loader=lambda _: UnicodeTokenizer()
    )
    with pytest.raises(ChunkError) as raised:
        tokenizer.count("first")
    assert (raised.value.code, raised.value.status_code) == (
        "tokenizer_unavailable",
        503,
    )
    cache_file(tmp_path)
    assert tokenizer.count("next") == 4


def test_encoding_failure_does_not_disable_subsequent_rag_requests(tmp_path):
    class TemporaryFailure(UnicodeTokenizer):
        def encode(self, text, *, add_special_tokens):
            if text == "bad input":
                raise ValueError("sensitive text must not appear in domain errors")
            return super().encode(text, add_special_tokens=add_special_tokens)

    cache_file(tmp_path)
    tokenizer = PaddleTokenizer(
        str(tmp_path), COMMIT, loader=lambda _: TemporaryFailure()
    )
    with pytest.raises(ChunkError) as raised:
        tokenizer.count("bad input")
    assert (raised.value.code, raised.value.status_code) == (
        "tokenization_failed",
        422,
    )
    assert "sensitive" not in str(raised.value.to_detail())
    assert tokenizer.count("next") == 4


@pytest.mark.parametrize(
    "label",
    [
        f"{REPO}@{'a' * 40}",
        "other/model@main",
        f"{REPO}@../../secret",
        f"{REPO}@/absolute/path",
        f"{REPO}@refs\\main",
        f"{REPO}@",
    ],
)
def test_incompatible_or_path_shaped_labels_are_rejected(tmp_path, label):
    cache_file(tmp_path)
    tokenizer = PaddleTokenizer(
        str(tmp_path), COMMIT, loader=lambda _: UnicodeTokenizer()
    )
    with pytest.raises(ChunkError) as raised:
        tokenizer.assert_compatible(label)
    assert raised.value.code == "tokenizer_mismatch"


# Another pinned repository whose tokenizer.json may be byte-identical to the
# local one (PaddleOCR-VL 1.8 and 1.6 share the same file).
OTHER_REPO = "PaddlePaddle/PaddleOCR-VL-1.6"
OTHER_COMMIT = "c5630abae1d940eafe0697512a0325494b02ab42"
# SHA-256 of the "{}" tokenizer.json written by cache_file.
LOCAL_SHA = "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a"
KNOWN_TABLE = "ocrserver.chunking.tokenizer.KNOWN_TOKENIZER_SHA256"


def _local_tokenizer(root):
    """A loaded local tokenizer for REPO@COMMIT backed by cache_file."""
    cache_file(root)
    return PaddleTokenizer(str(root), COMMIT, loader=lambda _: UnicodeTokenizer())


def test_known_pinned_label_of_another_repo_is_accepted_when_hashes_match(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(KNOWN_TABLE, {(OTHER_REPO, OTHER_COMMIT): LOCAL_SHA})
    _local_tokenizer(tmp_path).assert_compatible(f"{OTHER_REPO}@{OTHER_COMMIT}")


def test_known_pinned_label_of_another_repo_is_rejected_when_hashes_differ(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(KNOWN_TABLE, {(OTHER_REPO, OTHER_COMMIT): "0" * 64})
    with pytest.raises(ChunkError) as raised:
        _local_tokenizer(tmp_path).assert_compatible(f"{OTHER_REPO}@{OTHER_COMMIT}")
    assert raised.value.code == "tokenizer_mismatch"


def test_branch_label_of_another_repo_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(KNOWN_TABLE, {(OTHER_REPO, OTHER_COMMIT): LOCAL_SHA})
    with pytest.raises(ChunkError) as raised:
        _local_tokenizer(tmp_path).assert_compatible(f"{OTHER_REPO}@main")
    assert raised.value.code == "tokenizer_mismatch"


def test_unknown_pinned_label_of_another_repo_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(KNOWN_TABLE, {})
    with pytest.raises(ChunkError) as raised:
        _local_tokenizer(tmp_path).assert_compatible(f"{OTHER_REPO}@{OTHER_COMMIT}")
    assert raised.value.code == "tokenizer_mismatch"


def test_known_tokenizer_table_pins_one_hash_for_both_revisions():
    from ocrserver.token_count import KNOWN_TOKENIZER_SHA256

    assert set(KNOWN_TOKENIZER_SHA256) == {
        ("PaddlePaddle/PaddleOCR-VL-1.6", "c5630abae1d940eafe0697512a0325494b02ab42"),
        ("PaddlePaddle/PaddleOCR-VL-1.8", "104b2c073daf3dd0fa96d2f1eca46c5002f0e6f5"),
    }
    assert set(KNOWN_TOKENIZER_SHA256.values()) == {
        "c8a215a59183d0d0781adc33bacd3ce6162716f7fd568fb30234a74d69803a7d"
    }


def test_archive_only_host_with_only_the_previous_model_cached_still_chunks(
    tmp_path, monkeypatch
):
    # An upgraded host started archive-only never downloads 1.8; its cache holds
    # the 1.6 snapshot, whose tokenizer.json is the same file. Counts work and
    # the identity stays the configured 1.8 commit.
    old = tmp_path / "hub" / f"models--{OTHER_REPO.replace('/', '--')}"
    snapshot = old / "snapshots" / OTHER_COMMIT
    snapshot.mkdir(parents=True)
    (snapshot / "tokenizer.json").write_text("{}", encoding="utf-8")
    table = {(OTHER_REPO, OTHER_COMMIT): LOCAL_SHA, (REPO, COMMIT): LOCAL_SHA}
    monkeypatch.setattr(KNOWN_TABLE, table)
    monkeypatch.setattr("ocrserver.token_count.KNOWN_TOKENIZER_SHA256", table)

    tokenizer = PaddleTokenizer(
        str(tmp_path), COMMIT, loader=lambda _: UnicodeTokenizer()
    )

    assert tokenizer.count("abc") == 3
    assert tokenizer.identity["repo"] == REPO
    assert tokenizer.identity["revision"] == COMMIT
    assert tokenizer.identity["sha256"] == LOCAL_SHA
