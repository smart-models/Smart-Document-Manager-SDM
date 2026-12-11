"""Provide deterministic token counting fixtures for offline tests."""

import os
from pathlib import Path

import pytest


class CharCounter:
    """One token per character: deterministic, without a tokenizer."""

    def count(self, text: str) -> int:
        return len(text)


@pytest.fixture
def char_counter():
    return CharCounter()


@pytest.fixture(scope="session")
def paddle_cache_dir():
    """Local Hugging Face cache for opt-in tests with the served tokenizer."""
    override = os.getenv("OCR_TEST_TOKENIZER_CACHE") or os.getenv("OCR_HF_CACHE_DIR")
    if override:
        return str(Path(override).resolve())
    for path in (
        Path(".scratch/ocr-rag-implementation/tokenizer-cache"),
        Path("/app/model_cache/hf"),
    ):
        if path.is_dir():
            return str(path.resolve())
    pytest.skip("Set OCR_TEST_TOKENIZER_CACHE to a local Paddle tokenizer cache")
