"""llama.cpp backend (https://github.com/ggml-org/llama.cpp/tree/master/tools/server).

A llama-server normally hosts one model, chosen when it starts. To test several models, start
one server for each and pass all their addresses, separated by commas.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, NamedTuple

import httpx

from quanterpretation import gguf
from quanterpretation.backends.base import (
    ESTIMATED,
    FILE_SIZE,
    BackendError,
    BackendUnavailable,
    GenerationResult,
    GenOptions,
    ModelInfo,
    StreamClock,
)

DEFAULT_URL = "http://localhost:8080"
_CONNECT_TIMEOUT_S = 5.0
_QUANT_IN_NAME = re.compile(r"(?:^|[-_.])((?:i?q\d\w*|b?f(?:16|32)))$", re.IGNORECASE)
_FTYPE_SIZES = {" - Small": "_S", " - Medium": "_M", " - Large": "_L"}


class LlamaCppBackend:
    name = "llamacpp"

    def __init__(self, base_url: str = DEFAULT_URL) -> None:
        urls = [u.strip().rstrip("/") for u in base_url.split(",") if u.strip()]
        self.base_url = ",".join(urls)
        self._clients = [
            httpx.Client(base_url=u, timeout=httpx.Timeout(30.0, connect=_CONNECT_TIMEOUT_S))
            for u in urls
        ]
        self._hosts: dict[str, _Host] = {}  # our name -> its server
        self._estimates: dict[str, int | None] = {}  # our name -> estimated memory in bytes

    # --- public API -------------------------------------------------------------------

    def version(self) -> str | None:
        builds = {self._get(c, "/props").get("build_info") for c in self._clients}
        return ", ".join(sorted(b for b in builds if b)) or None

    def list_models(self) -> list[ModelInfo]:
        hosts: dict[str, _Host] = {}
        models = []
        for client in self._clients:
            for entry in self._get(client, "/v1/models").get("data") or []:
                model = _model_info(entry)
                if model.name in hosts:
                    raise BackendError(
                        f"Two llama.cpp servers both call their model {model.name!r}, so their "
                        "results would be mixed up. Restart one with a different `--alias`."
                    )
                hosts[model.name] = _Host(client, entry["id"], model)
                models.append(model)
        self._hosts = hosts
        return sorted(models, key=lambda m: m.name)

    def generate(
        self, model: str, prompt: str, system: str | None, options: GenOptions
    ) -> GenerationResult:
        client, server_name, info = self._host(model)
        messages = [{"role": "system", "content": system}] if system else []
        messages.append({"role": "user", "content": prompt})
        payload: dict[str, Any] = {
            "model": server_name,
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
            "temperature": options.temperature,
            "seed": options.seed,
            "max_tokens": options.max_tokens,
            # Start every answer from scratch, or repeats would look faster than real use.
            "cache_prompt": False,
        }
        if options.json_schema:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "answer", "schema": options.json_schema},
            }
        if options.think is not None:
            # Most thinking templates read this. Some models ignore it, so the runner checks
            # whether the model thought anyway.
            payload["chat_template_kwargs"] = {"enable_thinking": options.think}
        clock = StreamClock()
        parts: list[str] = []
        final: dict[str, Any] = {}
        finished = False
        for chunk in self._stream(client, payload, options.timeout_s):
            for choice in chunk.get("choices") or []:
                finished = finished or bool(choice.get("finish_reason"))
                delta = choice.get("delta") or {}
                if delta.get("reasoning_content"):
                    clock.thinking()
                if content := delta.get("content") or "":
                    clock.answer()
                    parts.append(content)
            if chunk.get("timings"):
                final = chunk
        clock.stop()
        if not finished:
            raise BackendError(
                "llama.cpp stopped in the middle of an answer. Check the llama-server log; "
                "it may have run out of memory."
            )

        timings, usage = final.get("timings") or {}, final.get("usage") or {}
        return GenerationResult(
            text="".join(parts),
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            output_tokens=int(usage.get("completion_tokens") or timings.get("predicted_n") or 0),
            ttft_s=clock.ttft_s,
            total_s=clock.total_s,
            load_s=None,  # the model was loaded when the server started
            tokens_per_s=float(timings.get("predicted_per_second") or 0.0),
            # llama-server doesn't report its memory use, so it's estimated (after the clock).
            **self._memory(client, info),
            cached_prompt_tokens=timings.get("cache_n"),
            thinking_s=clock.thinking_s,
            raw=final,
        )

    def unload(self, model: str) -> None:
        """Nothing to do: a server keeps its model until it's stopped."""

    # --- internals --------------------------------------------------------------------

    def _memory(self, client: httpx.Client, info: ModelInfo) -> dict[str, Any]:
        """Estimated from the model file if the server is on this machine, else its size."""
        if info.name not in self._estimates:
            self._estimates[info.name] = _estimate(self._get(client, "/props"), info)
        found = self._estimates[info.name]
        if found is not None:
            return {"memory_bytes": found, "memory_estimated": ESTIMATED}
        return {"memory_bytes": info.size_bytes, "memory_estimated": FILE_SIZE}

    def _host(self, model: str) -> _Host:
        if model not in self._hosts:
            self.list_models()
        if model not in self._hosts:
            raise BackendError(
                f"No llama.cpp server at {self.base_url} has the model {model!r}. Start one with "
                "`llama-server -m FILE.gguf --port PORT` and add its address to --url."
            )
        return self._hosts[model]

    def _get(self, client: httpx.Client, path: str) -> dict[str, Any]:
        with _translate_errors(client, None):
            resp = client.get(path)
        if resp.is_error:
            raise _status_error(resp, client)
        try:
            return resp.json()
        except ValueError as e:
            raise BackendError(
                f"{_url(client)} didn't answer like a llama.cpp server. Check the address."
            ) from e

    def _stream(
        self, client: httpx.Client, payload: dict[str, Any], timeout_s: float
    ) -> Iterator[dict[str, Any]]:
        """Yield the JSON events of a streamed answer.

        httpx's timeout only limits the gap between events, so the total is checked here too.
        """
        deadline = time.monotonic() + timeout_s
        timeout = httpx.Timeout(timeout_s, connect=_CONNECT_TIMEOUT_S)
        with (
            _translate_errors(client, timeout_s),
            client.stream("POST", "/v1/chat/completions", json=payload, timeout=timeout) as resp,
        ):
            if resp.is_error:
                resp.read()
                raise _status_error(resp, client)
            for line in resp.iter_lines():
                if time.monotonic() > deadline:
                    raise _timeout_error(timeout_s)
                field, _, data = line.partition(":")
                data = data.strip()
                if field not in ("data", "error") or not data or data == "[DONE]":
                    continue
                try:
                    chunk = json.loads(data)
                except ValueError as e:
                    raise BackendError(f"llama.cpp sent invalid JSON: {data[:200]!r}") from e
                if field == "error" or chunk.get("error"):
                    raise BackendError(f"llama.cpp failed while answering: {_message(chunk)}")
                yield chunk


class _Host(NamedTuple):
    client: httpx.Client
    server_name: str  # what the server calls the model
    info: ModelInfo


def _estimate(props: dict[str, Any], info: ModelInfo) -> int | None:
    """Weights, KV cache and working space, if the model file can be read from here."""
    path, context = props.get("model_path"), info.context_length
    if not path or not context or not Path(path).is_file():
        return None  # the server runs on another machine
    try:
        shape = gguf.read_shape(Path(path))
    except gguf.GGUFError:
        return None
    return gguf.estimate(shape, context, int(props.get("total_slots") or 1)).total


def _model_info(entry: dict[str, Any]) -> ModelInfo:
    meta = entry.get("meta") or {}
    # Without --alias, the id is the path to the model file.
    name = re.split(r"[/\\]", entry["id"])[-1].removesuffix(".gguf")
    params, size = meta.get("n_params"), meta.get("size")
    in_name = _QUANT_IN_NAME.search(name)
    quant = in_name.group(1).upper() if in_name else meta.get("ftype")
    for text, suffix in _FTYPE_SIZES.items():
        quant = quant.replace(text, suffix) if quant else None
    return ModelInfo(
        name=name,
        size_bytes=size,
        parameter_size=f"{params / 1e9:.1f}B" if params else None,
        quantization_level=quant,
        # There's no checksum, so use what would change if the file did.
        digest=f"{entry['id']}|{params}|{size}|{meta.get('ftype')}",
        context_length=meta.get("n_ctx"),
    )


def _url(client: httpx.Client) -> str:
    return str(client.base_url).rstrip("/")


@contextmanager
def _translate_errors(client: httpx.Client, timeout_s: float | None) -> Iterator[None]:
    """Turn httpx errors into messages that say how to fix the problem."""
    try:
        yield
    except httpx.ConnectError as e:
        raise BackendUnavailable(
            f"llama.cpp server not reachable at {_url(client)}. Start it with "
            "`llama-server -m FILE.gguf --port PORT`, or pass its address with --url."
        ) from e
    except httpx.TimeoutException as e:
        raise _timeout_error(timeout_s) from e
    except httpx.HTTPError as e:
        raise BackendError(f"HTTP error talking to llama.cpp at {_url(client)}: {e}") from e


def _timeout_error(timeout_s: float | None) -> BackendError:
    limit = f" within {timeout_s:g}s" if timeout_s is not None else " in time"
    return BackendError(
        f"llama.cpp didn't finish{limit}. Raise `timeout_s` in the suite, or try a smaller model."
    )


def _status_error(resp: httpx.Response, client: httpx.Client) -> BackendError:
    try:
        message = _message(resp.json())
    except ValueError:
        message = resp.text[:200] or resp.reason_phrase
    if resp.status_code == 503:
        return BackendUnavailable(
            f"The llama.cpp server at {_url(client)} isn't ready: {message}. Wait for it to finish "
            "loading, then try again."
        )
    return BackendError(f"llama.cpp returned HTTP {resp.status_code}: {message}")


def _message(body: Any) -> str:
    error = body.get("error", body) if isinstance(body, dict) else body
    return str(error.get("message", error) if isinstance(error, dict) else error)[:300]
