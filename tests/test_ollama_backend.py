from __future__ import annotations

import json

import httpx
import pytest

from quanterpretation.backends.base import BackendError, BackendUnavailable, GenOptions
from quanterpretation.backends.ollama import OllamaBackend
from tests.conftest import OLLAMA, chat_response


def test_list_models_parses_details(fake_ollama):
    models = OllamaBackend().list_models()
    assert [m.name for m in models] == ["tiny:q4", "tiny:q8"]
    q4 = models[0]
    assert q4.quantization_level == "Q4_K_M"
    assert q4.parameter_size == "1B"
    assert q4.family == "llama"
    assert q4.size_bytes == 1_000_000_000


def test_list_models_empty(respx_mock):
    respx_mock.get(f"{OLLAMA}/api/tags").respond(json={"models": []})
    assert OllamaBackend().list_models() == []


def test_generate_sends_options_and_converts_nanoseconds(respx_mock):
    route = respx_mock.post(f"{OLLAMA}/api/chat").respond(
        json=chat_response("Canberra", eval_count=40, eval_ns=2_000_000_000)
    )
    opts = GenOptions(temperature=0.0, seed=7, max_tokens=64, num_ctx=2048)
    result = OllamaBackend().generate("tiny:q4", "Capital?", "Be terse.", opts)

    body = json.loads(route.calls.last.request.content)
    assert body["model"] == "tiny:q4"
    assert body["stream"] is False
    assert body["messages"] == [
        {"role": "system", "content": "Be terse."},
        {"role": "user", "content": "Capital?"},
    ]
    assert body["options"] == {"temperature": 0.0, "seed": 7, "num_ctx": 2048, "num_predict": 64}

    assert result.text == "Canberra"
    assert result.prompt_tokens == 20
    assert result.output_tokens == 40
    assert result.tokens_per_s == pytest.approx(20.0)  # 40 tokens / 2 s
    assert result.load_s == pytest.approx(0.25)
    assert result.total_s >= 0
    assert result.raw["done_reason"] == "stop"


def test_generate_without_system_prompt(respx_mock):
    route = respx_mock.post(f"{OLLAMA}/api/chat").respond(json=chat_response("hi"))
    OllamaBackend().generate("tiny:q4", "hello", None, GenOptions())
    body = json.loads(route.calls.last.request.content)
    assert body["messages"] == [{"role": "user", "content": "hello"}]


def test_generate_handles_missing_counters(respx_mock):
    respx_mock.post(f"{OLLAMA}/api/chat").respond(
        json={"message": {"role": "assistant", "content": ""}, "done": True}
    )
    result = OllamaBackend().generate("tiny:q4", "x", None, GenOptions())
    assert result.output_tokens == 0
    assert result.tokens_per_s == 0.0
    assert result.load_s is None


def test_unload_sends_keep_alive_zero(respx_mock):
    route = respx_mock.post(f"{OLLAMA}/api/generate").respond(json={"done": True})
    OllamaBackend().unload("tiny:q4")
    assert json.loads(route.calls.last.request.content) == {"model": "tiny:q4", "keep_alive": 0}


def test_custom_base_url(respx_mock):
    respx_mock.get("http://gpu-box:9999/api/tags").respond(json={"models": []})
    assert OllamaBackend("http://gpu-box:9999/").list_models() == []


# --- errors say what went wrong and how to fix it ---------------------------------------


def test_connection_refused_is_unavailable_with_hint(respx_mock):
    respx_mock.get(f"{OLLAMA}/api/tags").mock(side_effect=httpx.ConnectError("refused"))
    with pytest.raises(
        BackendUnavailable, match=r"not reachable at http://localhost:11434.*ollama serve"
    ):
        OllamaBackend().list_models()


def test_model_not_found_suggests_pull(respx_mock):
    respx_mock.post(f"{OLLAMA}/api/chat").respond(404, json={"error": "model 'nope' not found"})
    with pytest.raises(BackendError, match=r"model 'nope' not found.*ollama pull nope"):
        OllamaBackend().generate("nope", "x", None, GenOptions())


def test_timeout_mentions_timeout_s(respx_mock):
    respx_mock.post(f"{OLLAMA}/api/chat").mock(side_effect=httpx.ReadTimeout("slow"))
    with pytest.raises(BackendError, match=r"within 3s.*timeout_s") as exc:
        OllamaBackend().generate("tiny:q4", "x", None, GenOptions(timeout_s=3))
    assert not isinstance(exc.value, BackendUnavailable)


def test_server_error_includes_status_and_message(respx_mock):
    respx_mock.post(f"{OLLAMA}/api/chat").respond(500, json={"error": "out of memory"})
    with pytest.raises(BackendError, match=r"HTTP 500.*out of memory"):
        OllamaBackend().generate("tiny:q4", "x", None, GenOptions())
