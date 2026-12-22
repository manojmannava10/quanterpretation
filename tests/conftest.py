"""Shared fixtures: a fake Ollama server built on respx, and a suite-file writer."""

from __future__ import annotations

import json
import textwrap
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx

OLLAMA = "http://localhost:11434"

TAGS = {
    "models": [
        {
            "name": "tiny:q4",
            "model": "tiny:q4",
            "size": 1_000_000_000,
            "details": {
                "family": "llama",
                "parameter_size": "1B",
                "quantization_level": "Q4_K_M",
            },
        },
        {
            "name": "tiny:q8",
            "model": "tiny:q8",
            "size": 2_000_000_000,
            "details": {
                "family": "llama",
                "parameter_size": "1B",
                "quantization_level": "Q8_0",
            },
        },
    ]
}


def chat_response(content: str, *, eval_count: int = 10, eval_ns: int = 500_000_000) -> dict:
    """A non-streaming /api/chat body shaped like Ollama's (durations in nanoseconds)."""
    return {
        "model": "tiny:q4",
        "message": {"role": "assistant", "content": content},
        "done": True,
        "done_reason": "stop",
        "total_duration": 900_000_000,
        "load_duration": 250_000_000,
        "prompt_eval_count": 20,
        "prompt_eval_duration": 100_000_000,
        "eval_count": eval_count,
        "eval_duration": eval_ns,
    }


class FakeOllama:
    """Records calls in order and answers /api/chat via a user-supplied function."""

    def __init__(self, mock: respx.MockRouter) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.answer: Callable[[str, str], str] = lambda model, prompt: "ok"
        mock.get(f"{OLLAMA}/api/tags").respond(json=TAGS)
        mock.post(f"{OLLAMA}/api/chat").mock(side_effect=self._chat)
        mock.post(f"{OLLAMA}/api/generate").mock(side_effect=self._generate)

    def _chat(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.calls.append(("chat", body))
        prompt = body["messages"][-1]["content"]
        return httpx.Response(200, json=chat_response(self.answer(body["model"], prompt)))

    def _generate(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.calls.append(("generate", body))
        return httpx.Response(200, json={"model": body["model"], "done": True})


@pytest.fixture
def fake_ollama(respx_mock: respx.MockRouter) -> FakeOllama:
    return FakeOllama(respx_mock)


@pytest.fixture
def write_suite(tmp_path: Path) -> Callable[[str], Path]:
    def _write(yaml_text: str, name: str = "suite.yaml") -> Path:
        path = tmp_path / name
        path.write_text(textwrap.dedent(yaml_text))
        return path

    return _write


SIMPLE_SUITE = """\
suite: simple
defaults:
  repeats: 2
  num_ctx: 2048
tests:
  - id: capital
    category: knowledge
    prompt: "Capital of Australia? One word."
    check: {type: exact, expected: Canberra, normalize: true}
  - id: total
    category: extraction
    prompt: "Total? Number only. TOTAL: 194.40"
    repeats: 1
    check: {type: regex, pattern: '^\\s*194\\.40\\s*$'}
"""
