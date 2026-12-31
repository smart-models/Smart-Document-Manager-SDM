"""Offline checks for the production vLLM image and the isolated trial build."""

import json
import subprocess
from pathlib import Path

PINS = Path("requirements/vllm-security.txt")


def test_production_base_and_security():
    recipe = Path("Dockerfile.vllm").read_text(encoding="utf-8")
    expected = (
        "FROM vllm/vllm-openai:v0.33.0@sha256:"
        "d825baf9ce4b1b6bfc5ecc7b79880c7e6748c65a72d697ce3d47607aafa84c6e"
    )
    assert [s for s in recipe.splitlines() if s.startswith("FROM ")] == [expected]
    assert "requirements/vllm-security.txt" in recipe
    assert recipe.index("pip install") < recipe.index("pip check")
    assert "requirements/locks/" not in recipe


def test_shared_pins_match_the_nccl_release_torch_declares():
    assert "nvidia-nccl-cu13==2.30.7" in PINS.read_text(encoding="utf-8").splitlines()


def test_036_base_and_security():
    manifest = json.loads(Path("benchmarks/gpu/vllm-036.json").read_text())
    recipe = Path(manifest["recipe"]).read_text()
    assert (
        manifest["base"] == "vllm/vllm-openai:v0.36.0@sha256:"
        "690e6f539ad5745f0637f6eb0aff180733778e80c3a15fbed66952b131456aa2"
    )
    assert recipe.splitlines()[1] == "FROM " + manifest["base"]
    assert manifest["security_pins"] == PINS.as_posix()
    pins = PINS.read_text(encoding="utf-8").splitlines()
    assert f"nvidia-nccl-cu13=={manifest['nccl_version']}" in pins
    assert recipe.index("pip install") < recipe.index("pip check")


def test_036_manifest_records_the_current_security_pins():
    manifest = json.loads(Path("benchmarks/gpu/vllm-036.json").read_text())
    blob = subprocess.run(
        ["git", "hash-object", manifest["security_pins"]],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert blob == manifest["security_blob"]
