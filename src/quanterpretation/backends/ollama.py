"""Ollama backend (https://github.com/ollama/ollama/blob/main/docs/api.md).

Ollama reports all durations in nanoseconds.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import httpx

from quanterpretation.backends.base import (
    BackendError,
    BackendUnavailable,
    GenerationResult,
    GenOptions,
    ModelInfo,
    StreamClock,
)

DEFAULT_URL = "http://localhost:11434"
_NS_PER_S = 1_000_000_000
_CONNECT_TIMEOUT_S = 5.0
_UNLOAD_TIMEOUT_S = 15.0
_UNLOAD_POLL_S = 0.05


class OllamaBackend:
    name = "ollama"

    def __init__(self, base_url: str = DEFAULT_URL, client: httpx.Client | None = None) -> None:
        self.base_url = base_url.rstrip("/")
        self._client = client or httpx.Client(
            base_url=self.base_url, timeout=httpx.Timeout(30.0, connect=_CONNECT_TIMEOUT_S)
        )
        self._thinkers: dict[str, bool] = {}  # model -> whether it can think

    # --- public API -------------------------------------------------------------------

    def version(self) -> str | None:
        return self._request("GET", "/api/version").get("version")

    def list_models(self) -> list[ModelInfo]:
        data = self._request("GET", "/api/tags")
        models = []
        for m in data.get("models", []):
            details = m.get("details") or {}
            models.append(
                ModelInfo(
                    name=m.get("name") or m.get("model", "?"),
                    size_bytes=m.get("size"),
                    family=details.get("family") or None,
                    parameter_size=details.get("parameter_size") or None,
                    quantization_level=details.get("quantization_level") or None,
                    digest=m.get("digest") or None,
                )
            )
        return sorted(models, key=lambda mi: mi.name)

    def generate(
        self, model: str, prompt: str, system: str | None, options: GenOptions
    ) -> GenerationResult:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        payload = {
            "model": model,
            "messages": messages,
            "stream": True,
            "options": {
                "temperature": options.temperature,
                "seed": options.seed,
                "num_ctx": options.num_ctx,
                "num_predict": options.max_tokens,
            },
        }
        if options.json_schema:
            payload["format"] = options.json_schema
        # Asking a model that can't think to think is an error, so only switch it off for them.
        if options.think is False or (options.think and self._can_think(model)):
            payload["think"] = options.think
        clock = StreamClock()
        parts: list[str] = []
        final: dict[str, Any] | None = None
        for chunk in self._stream_chat(payload, options.timeout_s, model):
            message = chunk.get("message") or {}
            if message.get("thinking"):
                clock.thinking()
            if content := message.get("content") or "":
                clock.answer()
                parts.append(content)
            if chunk.get("done"):
                final = chunk
        clock.stop()
        if final is None:
            raise BackendError(
                "Ollama stopped in the middle of an answer. Check the `ollama serve` log; "
                "the model may have run out of memory."
            )

        output_tokens = int(final.get("eval_count") or 0)
        eval_ns = final.get("eval_duration") or 0
        load_ns = final.get("load_duration")
        memory_bytes, memory_gpu_bytes = self._memory(model)  # asked after the clock has stopped
        return GenerationResult(
            text="".join(parts),
            prompt_tokens=int(final.get("prompt_eval_count") or 0),
            output_tokens=output_tokens,
            ttft_s=clock.ttft_s,
            total_s=clock.total_s,
            load_s=load_ns / _NS_PER_S if load_ns is not None else None,
            tokens_per_s=output_tokens / (eval_ns / _NS_PER_S) if eval_ns else 0.0,
            memory_bytes=memory_bytes,
            memory_gpu_bytes=memory_gpu_bytes,
            cached_prompt_tokens=final.get("prompt_eval_cached_count"),
            thinking_s=clock.thinking_s,
            raw=final,
        )

    def unload(self, model: str) -> None:
        """Evict the model and wait until it's really gone (this also clears its prompt cache)."""
        # An empty request with keep_alive=0 tells Ollama to evict the model from memory.
        self._request("POST", "/api/generate", json={"model": model, "keep_alive": 0}, model=model)
        deadline = time.monotonic() + _UNLOAD_TIMEOUT_S
        while self._loaded(model) is not None:
            if time.monotonic() > deadline:
                raise BackendError(
                    f"{model} is still in memory after {_UNLOAD_TIMEOUT_S:g}s. Is another program "
                    "using it? Close it, or restart Ollama."
                )
            time.sleep(_UNLOAD_POLL_S)

    # --- internals --------------------------------------------------------------------

    def model_file(self, model: str) -> Path:
        """Where Ollama keeps the model's GGUF file. Only readable on the machine it runs on."""
        info = self._request("POST", "/api/show", json={"model": model}, model=model)
        for line in (info.get("modelfile") or "").splitlines():
            if line.startswith("FROM ") and (path := Path(line[5:].strip())).is_absolute():
                return path
        raise BackendError(f"Ollama didn't say where {model}'s file is. Is it a cloud model?")

    def _can_think(self, model: str) -> bool:
        if model not in self._thinkers:
            info = self._request("POST", "/api/show", json={"model": model}, model=model)
            self._thinkers[model] = "thinking" in (info.get("capabilities") or [])
        return self._thinkers[model]

    def _loaded(self, model: str) -> dict[str, Any] | None:
        # /api/ps always names the tag: "llama3.2" is listed as "llama3.2:latest".
        wanted = _with_tag(model)
        for m in self._request("GET", "/api/ps").get("models") or []:
            if wanted in (_with_tag(n) for n in (m.get("name"), m.get("model")) if n):
                return m
        return None

    def _memory(self, model: str) -> tuple[int | None, int | None]:
        """Total footprint (weights + context), and how much of it is in GPU memory.

        On a discrete GPU, a model that doesn't fit spills the rest into system RAM and slows
        down; the GPU share shows that. On Apple chips the GPU share is all of it.
        """
        try:
            loaded = self._loaded(model) or {}
        except BackendError:
            return None, None  # a missing memory figure shouldn't throw away a good answer
        size, vram = loaded.get("size"), loaded.get("size_vram")
        return (
            size if isinstance(size, int) else None,
            vram if isinstance(vram, int) else None,
        )

    def _stream_chat(
        self, payload: dict[str, Any], timeout_s: float, model: str
    ) -> Iterator[dict[str, Any]]:
        """Yield /api/chat chunks (one JSON object per line).

        httpx's timeout only limits the gap between chunks, so the total is checked here too.
        """
        path = "/api/chat"
        deadline = time.monotonic() + timeout_s
        timeout = httpx.Timeout(timeout_s, connect=_CONNECT_TIMEOUT_S)
        with (
            self._translate_errors(path, timeout_s),
            self._client.stream("POST", path, json=payload, timeout=timeout) as resp,
        ):
            if resp.is_error:
                resp.read()
                raise self._status_error(resp, path, model)
            for line in resp.iter_lines():
                if time.monotonic() > deadline:
                    raise _timeout_error(path, timeout_s)
                if not line.strip():
                    continue
                try:
                    chunk = json.loads(line)
                except ValueError as e:
                    raise BackendError(
                        f"Ollama returned non-JSON for {path}: {line[:200]!r}"
                    ) from e
                if chunk.get("error"):
                    raise BackendError(f"Ollama failed while answering: {chunk['error']}")
                yield chunk

    def _request(
        self,
        method: str,
        path: str,
        *,
        json: dict[str, Any] | None = None,
        timeout: float | None = None,
        model: str | None = None,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {"json": json}
        if timeout is not None:
            kwargs["timeout"] = httpx.Timeout(timeout, connect=_CONNECT_TIMEOUT_S)
        with self._translate_errors(path, timeout):
            resp = self._client.request(method, path, **kwargs)
        if resp.is_error:
            raise self._status_error(resp, path, model)
        try:
            return resp.json()
        except ValueError as e:
            raise BackendError(f"Ollama returned non-JSON for {path}: {resp.text[:200]!r}") from e

    @contextmanager
    def _translate_errors(self, path: str, timeout: float | None) -> Iterator[None]:
        """Turn httpx errors into messages that say how to fix the problem."""
        try:
            yield
        except httpx.ConnectError as e:
            raise BackendUnavailable(
                f"Ollama not reachable at {self.base_url}. Is `ollama serve` running? "
                "(Install from https://ollama.com/download, or pass --url if it runs elsewhere.)"
            ) from e
        except httpx.TimeoutException as e:
            raise _timeout_error(path, timeout) from e
        except httpx.HTTPError as e:
            raise BackendError(f"HTTP error talking to Ollama at {self.base_url}: {e}") from e

    def _status_error(self, resp: httpx.Response, path: str, model: str | None) -> BackendError:
        error = _error_text(resp)
        if resp.status_code == 404 and model:
            return BackendError(
                f"Ollama says: {error}. Pull the model with `ollama pull {model}`, "
                "or check the name with `quanterpretation models`."
            )
        return BackendError(f"Ollama returned HTTP {resp.status_code} for {path}: {error}")


def _with_tag(name: str) -> str:
    """The name with Ollama's default tag added if it has none (`llama3.2` -> `llama3.2:latest`).

    Only the part after the last "/" can hold the tag; a ":" before it is a registry's port.
    """
    return name if ":" in name.rsplit("/", 1)[-1] else f"{name}:latest"


def _timeout_error(path: str, timeout: float | None) -> BackendError:
    limit = f" within {timeout:g}s" if timeout is not None else ""
    return BackendError(
        f"Ollama didn't finish {path}{limit}. Raise `timeout_s` in the suite, "
        "or try a smaller model / lower num_ctx."
    )


def _error_text(resp: httpx.Response) -> str:
    try:
        body = resp.json()
    except ValueError:
        return resp.text[:200] or resp.reason_phrase
    if isinstance(body, dict) and body.get("error"):
        return str(body["error"])
    return str(body)[:200]
