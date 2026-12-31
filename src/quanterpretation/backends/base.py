"""Backend protocol and the data types every backend returns."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Protocol


class BackendError(RuntimeError):
    """A backend problem the user can act on. The message says what failed and how to fix it."""


class BackendUnavailable(BackendError):
    """The server can't be reached at all, so there's no point continuing the run."""


@dataclass(frozen=True)
class ModelInfo:
    name: str
    size_bytes: int | None = None
    family: str | None = None
    parameter_size: str | None = None
    quantization_level: str | None = None
    digest: str | None = None  # changes when the model is re-pulled with new weights
    context_length: int | None = None  # fixed by the server; None if each request can set it


def find_model(models: list[ModelInfo], name: str) -> ModelInfo | None:
    """Ollama treats "llama3.2" and "llama3.2:latest" as the same model."""
    by_name = {m.name: m for m in models}
    return by_name.get(name) or by_name.get(f"{name}:latest")


# How a memory figure was found. FILE_SIZE is what 0.1.2 saved for every llama.cpp model.
MEASURED, FILE_SIZE, ESTIMATED = 0, 1, 2


@dataclass(frozen=True)
class GenOptions:
    temperature: float = 0.0
    seed: int = 42
    max_tokens: int = 512
    num_ctx: int = 4096
    timeout_s: float = 120.0
    think: bool | None = None  # None: the model's own default; False turns thinking off
    json_schema: dict[str, Any] | None = None  # force the answer into this shape


@dataclass
class GenerationResult:
    text: str
    prompt_tokens: int
    output_tokens: int
    ttft_s: float | None  # time to the first token, thinking or answer (streaming)
    total_s: float  # wall-clock end to end
    load_s: float | None  # model load time if reported
    tokens_per_s: float  # output_tokens / generation time
    memory_bytes: int | None  # model memory footprint if available
    cached_prompt_tokens: int | None = None  # prompt tokens the backend already remembered
    # Seconds from the first thinking token to the first answer token (or to the end, if it
    # never answered). None if the model didn't think.
    thinking_s: float | None = None
    memory_estimated: int = 0  # how memory_bytes was found: MEASURED, FILE_SIZE or ESTIMATED
    memory_gpu_bytes: int | None = None  # how much of memory_bytes is in GPU memory, if known
    raw: dict[str, Any] = field(default_factory=dict)  # backend's raw response for debugging


class StreamClock:
    """Times a streamed answer: the first token, and how long the model thought first.

    Thinking models stream their thinking before the answer. Timing only the answer would make
    the whole thinking pass look like a slow first token.
    """

    def __init__(self) -> None:
        self._start = time.perf_counter()
        self._thought_at: float | None = None
        self._answered_at: float | None = None
        self.total_s = 0.0

    def thinking(self) -> None:
        if self._thought_at is None and self._answered_at is None:
            self._thought_at = time.perf_counter()

    def answer(self) -> None:
        if self._answered_at is None:
            self._answered_at = time.perf_counter()

    def stop(self) -> None:
        self.total_s = time.perf_counter() - self._start

    @property
    def ttft_s(self) -> float | None:
        first = self._thought_at or self._answered_at
        return first - self._start if first is not None else None

    @property
    def thinking_s(self) -> float | None:
        if self._thought_at is None:
            return None
        end = self._answered_at or (self._start + self.total_s)
        return end - self._thought_at


class Backend(Protocol):
    name: str
    base_url: str

    def version(self) -> str | None: ...

    def list_models(self) -> list[ModelInfo]: ...

    def generate(
        self, model: str, prompt: str, system: str | None, options: GenOptions
    ) -> GenerationResult: ...

    def unload(self, model: str) -> None: ...  # returns once the memory is free
