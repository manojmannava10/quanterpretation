"""Shared fixtures: a fake Ollama server built on respx, and a suite-file writer."""

from __future__ import annotations

import json
import re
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
            "digest": "aaa",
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
            "digest": "bbb",
            "details": {
                "family": "llama",
                "parameter_size": "1B",
                "quantization_level": "Q8_0",
            },
        },
    ]
}


def chat_response(content: str, *, eval_count: int = 10, eval_ns: int = 500_000_000) -> dict:
    """The final /api/chat chunk shaped like Ollama's (durations in nanoseconds)."""
    return {
        "model": "tiny:q4",
        "message": {"role": "assistant", "content": content},
        "done": True,
        "done_reason": "stop",
        "total_duration": 900_000_000,
        "load_duration": 250_000_000,
        "prompt_eval_count": 20,
        "prompt_eval_cached_count": 5,
        "prompt_eval_duration": 100_000_000,
        "eval_count": eval_count,
        "eval_duration": eval_ns,
    }


def chat_stream(content: str, **kwargs: int) -> httpx.Response:
    """A streamed answer: one chunk per word, then an empty final chunk with the counters."""
    chunks = [
        {"message": {"role": "assistant", "content": part}, "done": False}
        for part in re.findall(r"\s*\S+\s*?|\s+$", content)
    ]
    lines = [json.dumps(c) for c in [*chunks, chat_response("", **kwargs)]]
    return httpx.Response(200, text="\n".join(lines) + "\n")


class FakeOllama:
    """Records calls in order and answers /api/chat via a user-supplied function."""

    def __init__(self, mock: respx.MockRouter) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.answer: Callable[[str, str], str] = lambda model, prompt: "ok"
        self.loaded: str | None = None
        mock.get(f"{OLLAMA}/api/tags").respond(json=TAGS)
        mock.get(f"{OLLAMA}/api/version").respond(json={"version": "9.9.9"})
        mock.get(f"{OLLAMA}/api/ps").mock(side_effect=self._ps)
        mock.post(f"{OLLAMA}/api/chat").mock(side_effect=self._chat)
        mock.post(f"{OLLAMA}/api/generate").mock(side_effect=self._generate)
        mock.post(f"{OLLAMA}/api/show").respond(json={"capabilities": ["completion"]})

    def _chat(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.calls.append(("chat", body))
        prompt = body["messages"][-1]["content"]
        self.loaded = body["model"]
        return chat_stream(self.answer(body["model"], prompt))

    def _ps(self, request: httpx.Request) -> httpx.Response:
        models = [{"name": self.loaded, "size": 3_000_000_000}] if self.loaded else []
        return httpx.Response(200, json={"models": models})

    def prompts(self) -> list[str]:
        """What the server saw, in order: prompts, and "<unload>"."""
        return [
            b["messages"][-1]["content"] if kind == "chat" else "<unload>" for kind, b in self.calls
        ]

    def _generate(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.calls.append(("generate", body))
        self.loaded = None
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
