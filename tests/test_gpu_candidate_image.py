"""Offline checks for the isolated vLLM trial build."""

import json
from pathlib import Path


def test_candidate_base_and_security():
    df = Path("Dockerfile.vllm-033").read_text(encoding="utf-8")
    expected = (
        "FROM vllm/vllm-openai:v0.33.0@sha256:"
        "d825baf9ce4b1b6bfc5ecc7b79880c7e6748c65a72d697ce3d47607aafa84c6e"
    )
    assert [s for s in df.splitlines() if s.startswith("FROM ")] == [expected]
    assert "requirements/vllm-security.txt" in df
    assert "pip check" in df
    assert "requirements/locks/" not in df


def test_candidate_repairs_nccl_for_its_torch_without_changing_production():
    recipe = Path("Dockerfile.vllm-033").read_text(encoding="utf-8")
    manifest = json.loads(Path("benchmarks/gpu/vllm-033.json").read_text())
    shared = Path(manifest["security_pins"]).read_text(encoding="utf-8")
    assert "nvidia-nccl-cu13==2.29.7" in shared.splitlines()
    assert "nvidia-nccl-cu13==2.30.7" in recipe
    assert manifest["nccl_version"] == "2.30.7"
    assert recipe.index("nvidia-nccl-cu13==2.30.7") < recipe.index("pip install")
    assert recipe.index("pip install") < recipe.index("pip check")
    assert "2.30.7" not in Path("Dockerfile.vllm").read_text(encoding="utf-8")


def test_036_base_and_security():
    manifest = json.loads(Path("benchmarks/gpu/vllm-036.json").read_text())
    recipe = Path(manifest["recipe"]).read_text()
    assert (
        manifest["base"] == "vllm/vllm-openai:v0.36.0@sha256:"
        "690e6f539ad5745f0637f6eb0aff180733778e80c3a15fbed66952b131456aa2"
    )
    assert recipe.splitlines()[1] == "FROM " + manifest["base"]
    assert manifest["nccl_version"] == "2.30.7"
    assert (
        recipe.index("nvidia-nccl-cu13==2.30.7")
        < recipe.index("pip install")
        < recipe.index("pip check")
    )
