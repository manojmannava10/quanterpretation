"""Backend protocol and the data types every backend returns."""

from __future__ import annotations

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


@dataclass(frozen=True)
class GenOptions:
    temperature: float = 0.0
    seed: int = 42
    max_tokens: int = 512
    num_ctx: int = 4096
    timeout_s: float = 120.0
    json_schema: dict[str, Any] | None = None  # force the answer into this shape


@dataclass
class GenerationResult:
    text: str
    prompt_tokens: int
    output_tokens: int
    ttft_s: float | None  # time to first token (streaming)
    total_s: float  # wall-clock end to end
    load_s: float | None  # model load time if reported
    tokens_per_s: float  # output_tokens / generation time
    memory_bytes: int | None  # model memory footprint if available
    cached_prompt_tokens: int | None = None  # prompt tokens the backend already remembered
    raw: dict[str, Any] = field(default_factory=dict)  # backend's raw response for debugging


class Backend(Protocol):
    name: str
    base_url: str

    def version(self) -> str | None: ...

    def list_models(self) -> list[ModelInfo]: ...

    def generate(
        self, model: str, prompt: str, system: str | None, options: GenOptions
    ) -> GenerationResult: ...

    def unload(self, model: str) -> None: ...  # returns once the memory is free
