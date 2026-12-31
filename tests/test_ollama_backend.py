from __future__ import annotations

import json
import time
from types import SimpleNamespace

import httpx
import pytest

from quanterpretation.backends.base import BackendError, BackendUnavailable, GenOptions
from quanterpretation.backends.ollama import OllamaBackend
from tests.conftest import OLLAMA, chat_response, chat_stream


@pytest.fixture(autouse=True)
def ps_route(respx_mock):
    """generate() and unload() both ask /api/ps what's loaded."""
    respx_mock.get(f"{OLLAMA}/api/ps").respond(json={"models": []})


@pytest.fixture
def respx_mock(respx_mock):
    respx_mock._assert_all_called = False  # ps_route isn't needed by every test
    return respx_mock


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
    route = respx_mock.post(f"{OLLAMA}/api/chat").mock(
        return_value=chat_stream("Canberra it is", eval_count=40, eval_ns=2_000_000_000)
    )
    opts = GenOptions(temperature=0.0, seed=7, max_tokens=64, num_ctx=2048)
    result = OllamaBackend().generate("tiny:q4", "Capital?", "Be terse.", opts)

    body = json.loads(route.calls.last.request.content)
    assert body["model"] == "tiny:q4"
    assert body["stream"] is True
    assert body["messages"] == [
        {"role": "system", "content": "Be terse."},
        {"role": "user", "content": "Capital?"},
    ]
    assert body["options"] == {"temperature": 0.0, "seed": 7, "num_ctx": 2048, "num_predict": 64}

    assert result.text == "Canberra it is"  # chunks joined back together
    assert result.prompt_tokens == 20
    assert result.output_tokens == 40
    assert result.tokens_per_s == pytest.approx(20.0)  # 40 tokens / 2 s
    assert result.load_s == pytest.approx(0.25)
    assert 0 <= result.ttft_s <= result.total_s
    assert result.cached_prompt_tokens == 5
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


# --- streaming, memory, unload ----------------------------------------------------------


def _fake_time(monkeypatch, **overrides) -> None:
    """Replace the clock in our module only; httpx uses the real one."""
    fake = SimpleNamespace(perf_counter=time.perf_counter, monotonic=time.monotonic)
    vars(fake).update(overrides)
    monkeypatch.setattr("quanterpretation.backends.ollama.time", fake)
    monkeypatch.setattr("quanterpretation.backends.base.time", fake)  # StreamClock


def _stream(*chunks: dict) -> httpx.Response:
    return httpx.Response(200, text="".join(json.dumps(c) + "\n" for c in chunks))


def test_thinking_is_timed_apart_from_the_answer(respx_mock, monkeypatch):
    # The first token is the start of the thinking, not of the answer, or a thinking model's
    # whole thinking pass would look like a slow first token.
    clock = iter([0.0, 1.0, 5.0, 9.0])  # start, first thinking, first answer, end
    _fake_time(monkeypatch, perf_counter=lambda: next(clock))
    respx_mock.post(f"{OLLAMA}/api/chat").mock(
        return_value=_stream(
            {"message": {"content": "", "thinking": "hmm"}, "done": False},
            {"message": {"content": "", "thinking": "so"}, "done": False},
            {"message": {"content": "42"}, "done": False},
            chat_response(""),
        )
    )
    result = OllamaBackend().generate("tiny:q4", "x", None, GenOptions())
    assert (result.text, result.ttft_s, result.thinking_s, result.total_s) == ("42", 1.0, 4.0, 9.0)


def test_a_model_that_never_stops_thinking_thought_until_the_end(respx_mock, monkeypatch):
    clock = iter([0.0, 1.0, 9.0])
    _fake_time(monkeypatch, perf_counter=lambda: next(clock))
    respx_mock.post(f"{OLLAMA}/api/chat").mock(
        return_value=_stream({"message": {"thinking": "hmm"}, "done": False}, chat_response(""))
    )
    result = OllamaBackend().generate("tiny:q4", "x", None, GenOptions())
    assert (result.text, result.ttft_s, result.thinking_s) == ("", 1.0, 8.0)


def test_a_model_that_doesnt_think_has_no_thinking_time(respx_mock):
    respx_mock.post(f"{OLLAMA}/api/chat").mock(return_value=_stream(chat_response("42")))
    assert OllamaBackend().generate("tiny:q4", "x", None, GenOptions()).thinking_s is None


@pytest.mark.parametrize(
    ("think", "capabilities", "sent"),
    [
        (None, None, None),  # the model's own default; Ollama isn't asked anything
        (False, None, False),  # fine for every model
        (True, ["completion", "thinking"], True),
        (True, ["completion"], None),  # asking would be an error
    ],
)
def test_thinking_switch(respx_mock, think, capabilities, sent):
    chat = respx_mock.post(f"{OLLAMA}/api/chat").mock(return_value=_stream(chat_response("42")))
    show = respx_mock.post(f"{OLLAMA}/api/show").respond(json={"capabilities": capabilities})
    backend = OllamaBackend()
    for _ in range(2):
        backend.generate("tiny:q4", "x", None, GenOptions(think=think))
    assert json.loads(chat.calls.last.request.content).get("think") == sent
    assert show.call_count == (1 if capabilities else 0)  # asked once per model


def test_error_in_the_middle_of_a_stream(respx_mock):
    respx_mock.post(f"{OLLAMA}/api/chat").mock(
        return_value=_stream({"message": {"content": "4"}}, {"error": "model runner crashed"})
    )
    with pytest.raises(BackendError, match="model runner crashed"):
        OllamaBackend().generate("tiny:q4", "x", None, GenOptions())


def test_stream_that_ends_early_is_an_error_not_a_short_answer(respx_mock):
    respx_mock.post(f"{OLLAMA}/api/chat").mock(
        return_value=_stream({"message": {"content": "4"}, "done": False})
    )
    with pytest.raises(BackendError, match="stopped in the middle"):
        OllamaBackend().generate("tiny:q4", "x", None, GenOptions())


def test_timeout_covers_the_whole_answer_not_just_gaps(respx_mock, monkeypatch):
    clock = iter([0.0, 1.0, 2.0, 4.0])  # deadline is 3s; chunks keep arriving
    _fake_time(monkeypatch, monotonic=lambda: next(clock))
    respx_mock.post(f"{OLLAMA}/api/chat").mock(
        return_value=_stream(*[{"message": {"content": "a"}}] * 5)
    )
    with pytest.raises(BackendError, match=r"within 3s.*timeout_s"):
        OllamaBackend().generate("tiny:q4", "x", None, GenOptions(timeout_s=3))


def test_memory_comes_from_ps(respx_mock):
    respx_mock.post(f"{OLLAMA}/api/chat").mock(return_value=chat_stream("hi"))
    respx_mock.get(f"{OLLAMA}/api/ps").respond(
        json={"models": [{"name": "other", "size": 1}, {"name": "tiny:q4", "size": 2_500}]}
    )
    result = OllamaBackend().generate("tiny:q4", "x", None, GenOptions())
    assert result.memory_bytes == 2_500


def test_memory_records_how_much_is_on_the_gpu(respx_mock):
    respx_mock.post(f"{OLLAMA}/api/chat").mock(return_value=chat_stream("hi"))
    respx_mock.get(f"{OLLAMA}/api/ps").respond(
        json={"models": [{"name": "tiny:q4", "size": 2_500, "size_vram": 1_000}]}
    )
    result = OllamaBackend().generate("tiny:q4", "x", None, GenOptions())
    assert (result.memory_bytes, result.memory_gpu_bytes) == (2_500, 1_000)


def test_untagged_name_matches_latest_in_ps(respx_mock):
    """/api/ps lists "llama3.2" as "llama3.2:latest"; it must still be found."""
    respx_mock.post(f"{OLLAMA}/api/chat").mock(return_value=chat_stream("hi"))
    respx_mock.get(f"{OLLAMA}/api/ps").respond(
        json={"models": [{"name": "llama3.2:latest", "model": "llama3.2:latest", "size": 9}]}
    )
    assert OllamaBackend().generate("llama3.2", "x", None, GenOptions()).memory_bytes == 9


def test_other_tags_and_registry_ports_are_not_confused(respx_mock):
    respx_mock.post(f"{OLLAMA}/api/chat").mock(return_value=chat_stream("hi"))
    respx_mock.get(f"{OLLAMA}/api/ps").respond(
        json={
            "models": [
                {"name": "llama3.2:1b", "size": 1},
                {"name": "host:5000/me/model:latest", "size": 2},
            ]
        }
    )
    backend = OllamaBackend()
    assert backend.generate("llama3.2", "x", None, GenOptions()).memory_bytes is None
    assert backend.generate("host:5000/me/model", "x", None, GenOptions()).memory_bytes == 2


def test_missing_memory_figure_does_not_lose_the_answer(respx_mock):
    respx_mock.post(f"{OLLAMA}/api/chat").mock(return_value=chat_stream("hi"))
    respx_mock.get(f"{OLLAMA}/api/ps").respond(500)
    result = OllamaBackend().generate("tiny:q4", "x", None, GenOptions())
    assert (result.text, result.memory_bytes) == ("hi", None)


def test_unload_waits_until_the_model_is_gone(respx_mock, monkeypatch):
    monkeypatch.setattr("quanterpretation.backends.ollama._UNLOAD_POLL_S", 0)
    respx_mock.post(f"{OLLAMA}/api/generate").respond(json={"done": True})
    still = httpx.Response(200, json={"models": [{"name": "tiny:q4"}]})
    gone = httpx.Response(200, json={"models": []})
    ps = respx_mock.get(f"{OLLAMA}/api/ps").mock(side_effect=[still, still, gone])
    OllamaBackend().unload("tiny:q4")
    assert ps.call_count == 3


def test_unload_waits_for_an_untagged_model(respx_mock, monkeypatch):
    monkeypatch.setattr("quanterpretation.backends.ollama._UNLOAD_POLL_S", 0)
    respx_mock.post(f"{OLLAMA}/api/generate").respond(json={"done": True})
    still = httpx.Response(200, json={"models": [{"name": "llama3.2:latest"}]})
    gone = httpx.Response(200, json={"models": []})
    ps = respx_mock.get(f"{OLLAMA}/api/ps").mock(side_effect=[still, gone])
    OllamaBackend().unload("llama3.2")
    assert ps.call_count == 2


def test_unload_gives_up_with_a_hint(respx_mock, monkeypatch):
    monkeypatch.setattr("quanterpretation.backends.ollama._UNLOAD_TIMEOUT_S", -1)
    respx_mock.post(f"{OLLAMA}/api/generate").respond(json={"done": True})
    respx_mock.get(f"{OLLAMA}/api/ps").respond(json={"models": [{"name": "tiny:q4"}]})
    with pytest.raises(BackendError, match="still in memory"):
        OllamaBackend().unload("tiny:q4")
