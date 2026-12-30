"""The response shapes here were copied from a real llama-server (b13759)."""

from __future__ import annotations

import json
import time
from types import SimpleNamespace

import httpx
import pytest

from quanterpretation.backends.base import (
    ESTIMATED,
    FILE_SIZE,
    BackendError,
    BackendUnavailable,
    GenOptions,
)
from quanterpretation.backends.llamacpp import LlamaCppBackend
from quanterpretation.gguf import estimate, read_shape
from tests.test_gguf import llama, write_gguf

URL = "http://localhost:8080"
CHAT = f"{URL}/v1/chat/completions"


def model_list(model_id="/models/Llama-3.2-3B-Instruct-Q4_K_M.gguf", **meta) -> dict:
    values = {"n_ctx": 8192, "n_params": 3212749888, "size": 2011539712, "ftype": "Q4_K - Medium"}
    return {"object": "list", "data": [{"id": model_id, "meta": {**values, **meta}}]}


def event(content=None, finish=None, reasoning=None, **extra) -> dict:
    delta = {} if content is None else {"content": content}
    if reasoning is not None:
        delta["reasoning_content"] = reasoning
    return {"choices": [{"finish_reason": finish, "index": 0, "delta": delta}], **extra}


FINAL = {
    "choices": [],
    "usage": {"completion_tokens": 4, "prompt_tokens": 42},
    "timings": {"cache_n": 0, "prompt_n": 42, "predicted_n": 4, "predicted_per_second": 63.5},
}


def stream(*events: dict) -> httpx.Response:
    lines = [f"data: {json.dumps(e)}\n\n" for e in events]
    return httpx.Response(200, text="".join([*lines, "data: [DONE]\n\n"]))


@pytest.fixture
def server(respx_mock):
    respx_mock.get(f"{URL}/v1/models").respond(json=model_list())
    # A path on the server's machine, which isn't this one.
    respx_mock.get(f"{URL}/props").respond(
        json={"model_path": "/srv/models/m.gguf", "total_slots": 4, "build_info": "b1"}
    )
    return respx_mock


MODEL = "Llama-3.2-3B-Instruct-Q4_K_M"


def test_model_details(server):
    (m,) = LlamaCppBackend().list_models()
    assert (m.name, m.parameter_size, m.quantization_level) == (MODEL, "3.2B", "Q4_K_M")
    assert (m.size_bytes, m.context_length) == (2011539712, 8192)


@pytest.mark.parametrize(
    ("model_id", "ftype", "name", "quant"),
    [
        (r"C:\models\qwen3-8b-q8_0.gguf", "Q8_0", "qwen3-8b-q8_0", "Q8_0"),
        ("my-alias", "Q5_K - Small", "my-alias", "Q5_K_S"),
        ("tiny-bf16.gguf", "BF16", "tiny-bf16", "BF16"),
        ("mystery", None, "mystery", None),
    ],
)
def test_names_and_quants(respx_mock, model_id, ftype, name, quant):
    respx_mock.get(f"{URL}/v1/models").respond(json=model_list(model_id, ftype=ftype))
    (m,) = LlamaCppBackend().list_models()
    assert (m.name, m.quantization_level) == (name, quant)


def test_generate(server):
    route = server.post(CHAT).mock(
        return_value=stream(event(), event("Can"), event("berra"), event(finish="stop"), FINAL)
    )
    opts = GenOptions(seed=7, max_tokens=64, json_schema={"type": "object"})
    result = LlamaCppBackend().generate(MODEL, "Capital?", "Be terse.", opts)

    body = json.loads(route.calls.last.request.content)
    assert body["model"] == "/models/Llama-3.2-3B-Instruct-Q4_K_M.gguf"
    assert [m["role"] for m in body["messages"]] == ["system", "user"]
    assert (body["seed"], body["max_tokens"], body["temperature"]) == (7, 64, 0.0)
    assert body["cache_prompt"] is False  # or repeats would look too fast
    assert body["response_format"]["json_schema"]["schema"] == {"type": "object"}

    assert result.text == "Canberra"
    assert (result.prompt_tokens, result.output_tokens, result.tokens_per_s) == (42, 4, 63.5)
    assert 0 <= result.ttft_s <= result.total_s
    assert result.thinking_s is None and result.load_s is None
    assert "chat_template_kwargs" not in body  # the model's default
    # llama-server doesn't report memory use. The file isn't on this machine, so its size
    # stands in, marked as such.
    assert (result.memory_bytes, result.memory_estimated) == (2011539712, FILE_SIZE)


def test_memory_is_estimated_from_the_file_when_it_is_on_this_machine(respx_mock, tmp_path):
    path = write_gguf(tmp_path / "m.gguf", llama(), weights=5000)
    respx_mock.get(f"{URL}/v1/models").respond(json=model_list(str(path), n_ctx=4096))
    props = respx_mock.get(f"{URL}/props").respond(json={"model_path": str(path), "total_slots": 4})
    respx_mock.post(CHAT).mock(side_effect=lambda _: stream(event("ok", finish="stop"), FINAL))
    backend = LlamaCppBackend()
    for _ in range(2):
        result = backend.generate("m", "x", None, GenOptions())
    expected = estimate(read_shape(path), 4096).total
    assert (result.memory_bytes, result.memory_estimated) == (expected, ESTIMATED)
    assert expected - path.stat().st_size >= 512 * 2**20  # the KV cache is in it
    assert props.call_count == 1  # the file is read once


@pytest.mark.parametrize("think", [False, True])
def test_thinking_switch(server, think):
    route = server.post(CHAT).mock(return_value=stream(event("ok", finish="stop"), FINAL))
    LlamaCppBackend().generate(MODEL, "x", None, GenOptions(think=think))
    body = json.loads(route.calls.last.request.content)
    assert body["chat_template_kwargs"] == {"enable_thinking": think}


def test_thinking_is_timed_apart_from_the_answer(server, monkeypatch):
    clock = iter([0.0, 1.0, 5.0, 9.0])  # start, first thinking, first answer, end
    fake = SimpleNamespace(perf_counter=lambda: next(clock), monotonic=time.monotonic)
    monkeypatch.setattr("quanterpretation.backends.base.time", fake)
    server.post(CHAT).mock(
        return_value=stream(
            event(reasoning="hmm"), event(reasoning="so"), event("42", finish="stop"), FINAL
        )
    )
    result = LlamaCppBackend().generate(MODEL, "x", None, GenOptions())
    assert (result.text, result.ttft_s, result.thinking_s, result.total_s) == ("42", 1.0, 4.0, 9.0)


def test_several_servers_act_as_one_list(respx_mock):
    respx_mock.get("http://a:1/v1/models").respond(json=model_list("one"))
    respx_mock.get("http://b:2/v1/models").respond(json=model_list("two"))
    respx_mock.get("http://a:1/props").respond(json={"build_info": "b1"})
    respx_mock.get("http://b:2/props").respond(json={"build_info": "b1"})
    route = respx_mock.post("http://b:2/v1/chat/completions").mock(
        return_value=stream(event("hi", "stop"), FINAL)
    )
    backend = LlamaCppBackend("http://a:1/, http://b:2")
    assert backend.base_url == "http://a:1,http://b:2"
    assert backend.version() == "b1"
    assert [m.name for m in backend.list_models()] == ["one", "two"]
    assert backend.generate("two", "x", None, GenOptions()).text == "hi"
    assert route.called
    backend.unload("two")  # does nothing, and mustn't fail


def test_two_servers_with_the_same_model_name(respx_mock):
    respx_mock.get("http://a:1/v1/models").respond(json=model_list("one"))
    respx_mock.get("http://b:2/v1/models").respond(json=model_list("one"))
    with pytest.raises(BackendError, match="--alias"):
        LlamaCppBackend("http://a:1,http://b:2").list_models()


# --- errors -----------------------------------------------------------------------------


def test_not_running(respx_mock):
    respx_mock.get(f"{URL}/v1/models").mock(side_effect=httpx.ConnectError("refused"))
    with pytest.raises(BackendUnavailable, match=r"localhost:8080.*llama-server -m"):
        LlamaCppBackend().list_models()


def test_still_loading(respx_mock):
    body = {"error": {"code": 503, "message": "Loading model", "type": "unavailable_error"}}
    respx_mock.get(f"{URL}/v1/models").respond(503, json=body)
    with pytest.raises(BackendUnavailable, match=r"Loading model.*try again"):
        LlamaCppBackend().list_models()


def test_wrong_kind_of_server(respx_mock):
    respx_mock.get(f"{URL}/v1/models").respond(200, text="<html>")
    with pytest.raises(BackendError, match="Check the address"):
        LlamaCppBackend().list_models()


def test_unknown_model(server):
    with pytest.raises(BackendError, match="--url"):
        LlamaCppBackend().generate("nope", "x", None, GenOptions())


@pytest.mark.parametrize(
    ("response", "message"),
    [
        (httpx.Response(400, json={"error": {"message": "exceeds the context"}}), "exceeds the"),
        (stream(event("4"), {"error": {"message": "compute error"}}), "compute error"),
        (httpx.Response(200, text='error: {"message": "crashed"}\n\n'), "crashed"),
        (stream(event("4")), "stopped in the middle"),
    ],
)
def test_failures_while_answering(server, response, message):
    server.post(CHAT).mock(return_value=response)
    with pytest.raises(BackendError, match=message):
        LlamaCppBackend().generate(MODEL, "x", None, GenOptions())


def test_timeout_covers_the_whole_answer(server, monkeypatch):
    clock = iter([0.0, 1.0, 4.0])
    fake = SimpleNamespace(perf_counter=time.perf_counter, monotonic=lambda: next(clock))
    monkeypatch.setattr("quanterpretation.backends.llamacpp.time", fake)
    server.post(CHAT).mock(return_value=stream(*[event("a")] * 5))
    with pytest.raises(BackendError, match=r"within 3s.*timeout_s"):
        LlamaCppBackend().generate(MODEL, "x", None, GenOptions(timeout_s=3))
