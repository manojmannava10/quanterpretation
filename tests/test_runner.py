from __future__ import annotations

import dataclasses
import json

import httpx
import pytest

from quanterpretation.backends.base import BackendUnavailable
from quanterpretation.backends.ollama import OllamaBackend
from quanterpretation.config import load_suite
from quanterpretation.metrics import summarise
from quanterpretation.runner import WARMUP_PROMPT, ProgressEvent, run_suite, total_steps
from quanterpretation.store import Store
from tests.conftest import OLLAMA, SIMPLE_SUITE, chat_stream


@pytest.fixture
def suite(write_suite):
    return load_suite(write_suite(SIMPLE_SUITE))


@pytest.fixture
def store(tmp_path):
    with Store(tmp_path / "results.db") as s:
        yield s


def _run(suite, store, models, **kwargs):
    events: list[ProgressEvent] = []
    run_id = run_suite(
        suite, OllamaBackend(), models, store, suite_hash="abc", listener=events.append, **kwargs
    )
    return run_id, events


def test_total_steps_respects_per_test_repeats(suite):
    # capital: 2 repeats, total: 1 repeat -> 3 per model
    assert total_steps(suite, n_models=2) == 6
    assert total_steps(suite, n_models=2, repeats=4) == 16


def test_each_round_starts_from_a_fresh_model(fake_ollama, suite, store):
    """Reloading between rounds clears Ollama's prompt cache, so repeats are timed fairly."""
    models = OllamaBackend().list_models()
    _run(suite, store, models)

    capital, total = suite.tests[0].prompt, suite.tests[1].prompt
    one_model = [
        *("<unload>", WARMUP_PROMPT, capital, total),  # round 1
        *("<unload>", WARMUP_PROMPT, capital),  # round 2 (total only has 1 repeat)
        "<unload>",
    ]
    assert fake_ollama.prompts() == one_model * 2
    assert [b["model"] for _, b in fake_ollama.calls] == ["tiny:q4"] * 8 + ["tiny:q8"] * 8


def test_tests_with_their_own_num_ctx_get_their_own_warmup(fake_ollama, write_suite, store):
    path = write_suite("""
        suite: s
        defaults: {repeats: 1, num_ctx: 2048}
        tests:
          - {id: a, prompt: A, check: {type: exact, expected: ok}}
          - {id: b, prompt: B, num_ctx: 8192, check: {type: exact, expected: ok}}
          - {id: c, prompt: C, check: {type: exact, expected: ok}}
    """)
    _run(load_suite(path), store, OllamaBackend().list_models()[:1])
    seen = [
        (b["messages"][-1]["content"], b["options"]["num_ctx"])
        for kind, b in fake_ollama.calls
        if kind == "chat"
    ]
    assert seen == [
        (WARMUP_PROMPT, 2048),
        ("A", 2048),
        ("C", 2048),
        (WARMUP_PROMPT, 8192),
        ("B", 8192),
    ]


def test_warmup_uses_suite_num_ctx_so_model_is_not_reloaded(fake_ollama, suite, store):
    _run(suite, store, OllamaBackend().list_models()[:1])
    chats = [body for kind, body in fake_ollama.calls if kind == "chat"]
    assert {c["options"]["num_ctx"] for c in chats} == {2048}


def test_results_are_scored_and_stored(fake_ollama, suite, store):
    def answer(model: str, prompt: str) -> str:
        if "Australia" in prompt:
            return "Canberra." if model == "tiny:q8" else "Sydney"
        return "194.40"

    fake_ollama.answer = answer
    models = OllamaBackend().list_models()
    run_id, events = _run(suite, store, models)

    rows = store.results(run_id)
    assert len(rows) == 6
    q4 = [r for r in rows if r.model == "tiny:q4"]
    assert [(r.test_id, r.repeat, r.passed) for r in q4] == [
        ("capital", 1, False),
        ("total", 1, True),
        ("capital", 2, False),
    ]
    assert q4[0].quant == "Q4_K_M"
    assert q4[0].param_size == "1B"
    assert q4[0].scorer == "exact"
    assert q4[0].output == "Sydney"
    assert "expected 'Canberra'" in q4[0].detail
    assert q4[0].tokens_per_s == pytest.approx(20.0)
    assert q4[0].load_s == pytest.approx(0.25)
    assert q4[0].memory_bytes == 3_000_000_000
    assert q4[0].cached_prompt_tokens == 5
    assert q4[0].ttft_s is not None

    run = store.get_run(run_id)
    assert run["suite_name"] == "simple"
    assert run["backend"] == "ollama"
    env = json.loads(run["env_json"])
    assert env["backend_version"] == "9.9.9"
    assert env["backend_url"] == OLLAMA

    summaries = {s.model: s for s in summarise(rows)}
    assert summaries["tiny:q4"].pass_rate == pytest.approx(1 / 3)
    assert summaries["tiny:q8"].pass_rate == 1.0
    assert [e.kind for e in events].count("result") == 6


def test_repeats_override(fake_ollama, suite, store):
    run_id, _ = _run(suite, store, OllamaBackend().list_models()[:1], repeats=1)
    assert len(store.results(run_id)) == 2


def test_generation_error_is_recorded_and_run_continues(fake_ollama, respx_mock, suite, store):
    models = OllamaBackend().list_models()[:1]
    calls = {"n": 0}

    def flaky(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 2:  # first real test call (call 1 is warm-up)
            return httpx.Response(500, json={"error": "out of memory"})
        return chat_stream("Canberra")

    respx_mock.post(f"{OLLAMA}/api/chat").mock(side_effect=flaky)
    run_id, _ = _run(suite, store, models)
    rows = store.results(run_id)
    assert len(rows) == 3
    assert rows[0].error is not None and "out of memory" in rows[0].error
    assert rows[0].passed is False
    assert rows[0].total_s is not None  # time lost to a failure still counts
    assert rows[1].error is None

    summary = summarise(rows)[0]
    assert summary.errors == 1


def test_warmup_failure_warns_but_continues(fake_ollama, respx_mock, suite, store):
    calls = {"n": 0}

    def fail_first(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(500, json={"error": "loading"})
        return chat_stream("x")

    respx_mock.post(f"{OLLAMA}/api/chat").mock(side_effect=fail_first)
    run_id, events = _run(suite, store, OllamaBackend().list_models()[:1])
    warnings = [e for e in events if e.kind == "warning"]
    assert len(warnings) == 1 and "warm-up failed" in warnings[0].message
    rows = store.results(run_id)
    assert len(rows) == 3
    assert rows[0].load_s is None


def test_server_going_away_aborts_but_keeps_partial_results(fake_ollama, respx_mock, suite, store):
    models = OllamaBackend().list_models()
    calls = {"n": 0}

    def dies(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] >= 3:  # warm-up, one test, then the server disappears
            raise httpx.ConnectError("refused")
        return chat_stream("Canberra")

    respx_mock.post(f"{OLLAMA}/api/chat").mock(side_effect=dies)
    with pytest.raises(BackendUnavailable):
        _run(suite, store, models)

    run_id = store.conn.execute("SELECT id FROM runs").fetchone()[0]
    assert len(store.results(run_id)) == 1  # the one result before the crash survived
    # the model we were on was still asked to unload
    assert any(kind == "generate" for kind, _ in fake_ollama.calls)


@pytest.mark.parametrize(
    ("answer", "note"),
    [
        ("half an ans", "[answer cut off at max_tokens=10]"),
        ("", "[no answer: the model was still thinking at max_tokens=10]"),
    ],
)
def test_cut_off_answers_say_so(fake_ollama, respx_mock, write_suite, store, answer, note):
    respx_mock.post(f"{OLLAMA}/api/chat").mock(side_effect=lambda _: chat_stream(answer))
    path = write_suite("""
        suite: s
        defaults: {repeats: 1, max_tokens: 10}
        tests:
          - {id: a, prompt: A, check: {type: exact, expected: something else}}
    """)
    suite, models = load_suite(path), OllamaBackend().list_models()[:1]
    for _ in ("generated", "reused"):
        run_id, _ = _run(suite, store, models)
        (result,) = store.results(run_id)
        assert result.detail.endswith(note)
        assert summarise([result])[0].cut_off == 1


# --- reusing earlier results ------------------------------------------------------------


def _chats(fake_ollama) -> int:
    return sum(kind == "chat" for kind, _ in fake_ollama.calls)


def test_second_run_reuses_everything_without_loading_the_model(fake_ollama, suite, store):
    models = OllamaBackend().list_models()[:1]
    first, _ = _run(suite, store, models)
    fake_ollama.calls.clear()
    second, events = _run(suite, store, models)

    assert fake_ollama.calls == []
    rows = store.results(second)
    assert len(rows) == 3 and all(r.reused for r in rows)
    assert all(e.reused for e in events)
    assert [r.total_s for r in rows] == [r.total_s for r in store.results(first)]


def test_no_cache_measures_again(fake_ollama, suite, store):
    models = OllamaBackend().list_models()[:1]
    _run(suite, store, models)
    fake_ollama.calls.clear()
    run_id, _ = _run(suite, store, models, use_cache=False)
    assert _chats(fake_ollama) == 5  # 3 tests + 2 warm-ups
    assert not any(r.reused for r in store.results(run_id))


def test_more_repeats_only_runs_the_missing_ones(fake_ollama, suite, store):
    models = OllamaBackend().list_models()[:1]
    _run(suite, store, models, repeats=1)
    run_id, _ = _run(suite, store, models, repeats=2)
    rows = store.results(run_id)
    assert sorted((r.repeat, r.reused) for r in rows) == [
        (1, True),
        (1, True),
        (2, False),
        (2, False),
    ]


@pytest.mark.parametrize(
    "change",
    [
        ("Capital of Australia?", "Capital city of Australia?"),
        ("num_ctx: 2048", "num_ctx: 4096"),
        ("repeats: 2", "repeats: 2\n  system: Be terse."),
    ],
)
def test_changing_the_prompt_or_settings_generates_again(fake_ollama, write_suite, store, change):
    models = OllamaBackend().list_models()[:1]
    _run(load_suite(write_suite(SIMPLE_SUITE)), store, models)
    run_id, _ = _run(load_suite(write_suite(SIMPLE_SUITE.replace(*change))), store, models)
    capital = [r for r in store.results(run_id) if r.test_id == "capital"]
    assert not any(r.reused for r in capital)


def test_model_with_new_weights_generates_again(fake_ollama, suite, store):
    model = OllamaBackend().list_models()[0]
    _run(suite, store, [model])
    run_id, _ = _run(suite, store, [dataclasses.replace(model, digest="new")])
    assert not any(r.reused for r in store.results(run_id))


def test_editing_a_check_rescores_the_saved_answer(fake_ollama, write_suite, store):
    fake_ollama.answer = lambda model, prompt: "Sydney"
    models = OllamaBackend().list_models()[:1]
    first, _ = _run(load_suite(write_suite(SIMPLE_SUITE)), store, models)
    fake_ollama.calls.clear()
    edited = SIMPLE_SUITE.replace("expected: Canberra", "expected: Sydney")
    second, _ = _run(load_suite(write_suite(edited)), store, models)

    def capital(run_id: str) -> list[bool]:
        return [r.passed for r in store.results(run_id) if r.test_id == "capital"]

    assert fake_ollama.calls == []
    assert (capital(first), capital(second)) == ([False, False], [True, True])


def test_failed_generations_are_not_reused(fake_ollama, respx_mock, suite, store):
    models = OllamaBackend().list_models()[:1]
    route = respx_mock.post(f"{OLLAMA}/api/chat")
    route.mock(return_value=httpx.Response(500, json={"error": "out of memory"}))
    _run(suite, store, models)
    route.mock(side_effect=fake_ollama._chat)
    run_id, _ = _run(suite, store, models)
    assert not any(r.reused or r.error for r in store.results(run_id))


# --- thinking models ---------------------------------------------------------------------


def test_thinking_time_and_the_switch_are_saved(fake_ollama, respx_mock, write_suite, store):
    thinking = {"message": {"thinking": "hmm"}, "done": False}

    def chat(request: httpx.Request) -> httpx.Response:
        fake_ollama.calls.append(("chat", json.loads(request.content)))
        answer = chat_stream("Canberra")
        return httpx.Response(200, text=json.dumps(thinking) + "\n" + answer.text)

    respx_mock.post(f"{OLLAMA}/api/chat").mock(side_effect=chat)
    path = write_suite("""
        suite: s
        defaults: {repeats: 1, think: false}
        tests:
          - {id: a, prompt: A, check: {type: exact, expected: Canberra}}
          - {id: b, prompt: B, think: null, check: {type: exact, expected: Canberra}}
    """)
    models = OllamaBackend().list_models()[:1]
    run_id, _ = _run(load_suite(path), store, models)

    asked = {
        b["messages"][-1]["content"]: b.get("think")
        for kind, b in fake_ollama.calls
        if kind == "chat"
    }
    assert (asked["A"], asked["B"]) == (False, False)  # null keeps the default
    (a, b) = store.results(run_id)
    assert a.passed and a.thinking_s is not None and a.thinking_s >= 0
    (summary,) = summarise([a, b])
    assert summary.thought == 2 and summary.median_thinking_s is not None


def test_turning_thinking_on_or_off_generates_again(fake_ollama, write_suite, store):
    models = OllamaBackend().list_models()[:1]
    _run(load_suite(write_suite(SIMPLE_SUITE)), store, models)
    for think in ("true", "false"):
        changed = SIMPLE_SUITE.replace("repeats: 2", f"repeats: 2\n  think: {think}")
        run_id, _ = _run(load_suite(write_suite(changed)), store, models)
        assert not any(r.reused for r in store.results(run_id))


def test_results_saved_before_the_think_setting_stay_reusable():
    """Leaving `think` out must give the same settings hash as version 0.1.1 did."""
    from types import SimpleNamespace

    from quanterpretation.backends.base import ModelInfo
    from quanterpretation.config import Settings, SuiteTest
    from quanterpretation.runner import _settings_hash

    backend = SimpleNamespace(name="ollama", base_url="http://localhost:11434")
    test = SuiteTest(id="a", prompt="Capital?", check={"type": "exact", "expected": "x"})
    env = {"backend_version": "1", "cpu": "c", "gpu": "g"}
    key = _settings_hash(backend, ModelInfo(name="tiny:q4", digest="aaa"), test, Settings(), env)
    assert key == "abe6edf9bca0eac207e72c2d119d75993f5f040f87a3cf9c858b2089a5be9377"
