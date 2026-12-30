"""Optional test against a real Ollama server. Run with: uv run pytest -m ollama"""

from __future__ import annotations

import httpx
import pytest

from quanterpretation.backends.base import GenOptions
from quanterpretation.backends.ollama import DEFAULT_URL, OllamaBackend


def _ollama_models() -> list[str]:
    try:
        resp = httpx.get(f"{DEFAULT_URL}/api/tags", timeout=2)
        return [m["name"] for m in resp.json().get("models", [])]
    except (httpx.HTTPError, ValueError):
        return []


@pytest.mark.ollama
def test_real_generate_and_unload():
    models = _ollama_models()
    if not models:
        pytest.skip("Ollama isn't running or has no models")
    backend = OllamaBackend()
    model = models[0]
    options = GenOptions(max_tokens=2048)  # the first model may be one that thinks before answering
    result = backend.generate(model, "Reply with the word: hello", None, options)
    assert result.text.strip()
    assert result.output_tokens > 0
    assert result.tokens_per_s > 0
    backend.unload(model)
