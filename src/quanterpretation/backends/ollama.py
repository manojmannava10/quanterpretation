"""Ollama backend (https://github.com/ollama/ollama/blob/main/docs/api.md).

Ollama reports all durations in nanoseconds.
"""

from __future__ import annotations

import time
from typing import Any

import httpx

from quanterpretation.backends.base import (
    BackendError,
    BackendUnavailable,
    GenerationResult,
    GenOptions,
    ModelInfo,
)

DEFAULT_URL = "http://localhost:11434"
_NS_PER_S = 1_000_000_000
_CONNECT_TIMEOUT_S = 5.0


class OllamaBackend:
    name = "ollama"

    def __init__(self, base_url: str = DEFAULT_URL, client: httpx.Client | None = None) -> None:
        self.base_url = base_url.rstrip("/")
        self._client = client or httpx.Client(
            base_url=self.base_url, timeout=httpx.Timeout(30.0, connect=_CONNECT_TIMEOUT_S)
        )

    # --- public API -------------------------------------------------------------------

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
            "stream": False,
            "options": {
                "temperature": options.temperature,
                "seed": options.seed,
                "num_ctx": options.num_ctx,
                "num_predict": options.max_tokens,
            },
        }
        start = time.perf_counter()
        data = self._request(
            "POST", "/api/chat", json=payload, timeout=options.timeout_s, model=model
        )
        total_s = time.perf_counter() - start

        output_tokens = int(data.get("eval_count") or 0)
        eval_ns = data.get("eval_duration") or 0
        load_ns = data.get("load_duration")
        return GenerationResult(
            text=(data.get("message") or {}).get("content", ""),
            prompt_tokens=int(data.get("prompt_eval_count") or 0),
            output_tokens=output_tokens,
            ttft_s=None,  # needs streaming; M2
            total_s=total_s,
            load_s=load_ns / _NS_PER_S if load_ns is not None else None,
            tokens_per_s=output_tokens / (eval_ns / _NS_PER_S) if eval_ns else 0.0,
            memory_bytes=None,  # from /api/ps; M2
            raw=data,
        )

    def unload(self, model: str) -> None:
        # An empty request with keep_alive=0 tells Ollama to evict the model from memory.
        self._request("POST", "/api/generate", json={"model": model, "keep_alive": 0}, model=model)

    # --- internals --------------------------------------------------------------------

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
        try:
            resp = self._client.request(method, path, **kwargs)
        except httpx.ConnectError as e:
            raise BackendUnavailable(
                f"Ollama not reachable at {self.base_url}. Is `ollama serve` running? "
                "(Install from https://ollama.com/download, or pass --url if it runs elsewhere.)"
            ) from e
        except httpx.TimeoutException as e:
            limit = f" within {timeout:g}s" if timeout is not None else ""
            raise BackendError(
                f"Ollama didn't answer {path}{limit}. Raise `timeout_s` in the suite, "
                "or try a smaller model / lower num_ctx."
            ) from e
        except httpx.HTTPError as e:
            raise BackendError(f"HTTP error talking to Ollama at {self.base_url}: {e}") from e

        if resp.is_error:
            error = _error_text(resp)
            if resp.status_code == 404 and model:
                raise BackendError(
                    f"Ollama says: {error}. Pull the model with `ollama pull {model}`, "
                    "or check the name with `quanterpretation models`."
                )
            raise BackendError(f"Ollama returned HTTP {resp.status_code} for {path}: {error}")
        try:
            return resp.json()
        except ValueError as e:
            raise BackendError(f"Ollama returned non-JSON for {path}: {resp.text[:200]!r}") from e


def _error_text(resp: httpx.Response) -> str:
    try:
        body = resp.json()
    except ValueError:
        return resp.text[:200] or resp.reason_phrase
    if isinstance(body, dict) and body.get("error"):
        return str(body["error"])
    return str(body)[:200]
