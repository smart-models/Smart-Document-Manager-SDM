"""CPU qualification tests for assets."""

import hashlib
from pathlib import Path

import pytest

from cpu.assets import assets, fetch, verify, verify_file


def test_replaced_projector_is_rejected(tmp_path):
    path = tmp_path / "mmproj.gguf"
    path.write_bytes(b"changed")
    with pytest.raises(ValueError):
        verify_file(path, hashlib.sha256(b"original").hexdigest())


def test_target_isolation():
    assert {p.parts[0] for p in assets("server")} == {"gguf"}
    assert len(assets("server")) == 2
    assert {p.parts[0] for p in assets("trial")} == {"native", "layout", "hf"}
    assert not any(p.suffix == ".py" for p in assets("trial"))
    assert len(assets("trial")) == 17


def entry():
    return dict(
        size=3,
        sha256=hashlib.sha256(b"abc").hexdigest(),
        url="https://invalid.invalid/",
    )


def test_verification(tmp_path):
    files = {Path("model"): entry()}
    with pytest.raises(FileNotFoundError):
        verify(tmp_path, files)
    path = tmp_path / "model"
    path.write_bytes(b"abc")
    verify(tmp_path, files)
    path.write_bytes(b"ab")
    with pytest.raises(ValueError, match="size"):
        verify(tmp_path, files)
    with pytest.raises(ValueError):
        verify(tmp_path, {Path("../model"): entry()})
    with pytest.raises(ValueError):
        verify(tmp_path, {path: entry()})


def test_symlink_escape(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    (tmp_path / "outside").write_bytes(b"abc")
    try:
        (root / "model").symlink_to(tmp_path / "outside")
    except OSError:
        pytest.skip("Symlinks require Windows developer mode")
    with pytest.raises(ValueError):
        verify(root, {Path("model"): entry()})


def test_bad_download_never_replaces_existing_file(tmp_path, monkeypatch):
    from io import BytesIO

    path = tmp_path / "model"
    path.write_bytes(b"old")
    monkeypatch.setattr("cpu.assets.urlopen", lambda *a, **kw: BytesIO(b"bad"))
    with pytest.raises(ValueError):
        fetch(tmp_path, {Path("model"): entry()})
    assert list(tmp_path.iterdir()) == [path]
    assert path.read_bytes() == b"old"
    monkeypatch.setattr("cpu.assets.urlopen", lambda *a, **kw: BytesIO(b"abc"))
    fetch(tmp_path, {Path("model"): entry()})
    assert path.read_bytes() == b"abc"
