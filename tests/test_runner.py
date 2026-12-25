from __future__ import annotations

import httpx
import pytest

from quanterpretation.backends.base import BackendUnavailable
from quanterpretation.backends.ollama import OllamaBackend
from quanterpretation.config import load_suite
from quanterpretation.metrics import summarise
from quanterpretation.runner import WARMUP_PROMPT, ProgressEvent, run_suite, total_steps
from quanterpretation.store import Store
from tests.conftest import OLLAMA, SIMPLE_SUITE


@pytest.fixture
def suite(write_suite):
    return load_suite(write_suite(SIMPLE_SUITE))


@pytest.fixture
def store(tmp_path):
    with Store(tmp_path / "results.db") as s:
        yield s


def _run(suite, store, models, **kwargs):
    events: list[ProgressEvent] = []
    outcome = run_suite(
        suite, OllamaBackend(), models, store, suite_hash="abc", listener=events.append, **kwargs
    )
    return outcome, events


def test_total_steps_respects_per_test_repeats(suite):
    # capital: 2 repeats, total: 1 repeat -> 3 per model
    assert total_steps(suite, n_models=2) == 6
    assert total_steps(suite, n_models=2, repeats=4) == 16


def test_warmup_then_tests_then_unload_per_model(fake_ollama, suite, store):
    models = OllamaBackend().list_models()
    _run(suite, store, models)

    sequence = [
        (kind, body["model"], body.get("messages", [{}])[-1].get("content", "<unload>"))
        for kind, body in fake_ollama.calls
    ]
    capital, total = suite.tests[0].prompt, suite.tests[1].prompt
    assert sequence == [
        ("chat", "tiny:q4", WARMUP_PROMPT),
        ("chat", "tiny:q4", capital),
        ("chat", "tiny:q4", capital),
        ("chat", "tiny:q4", total),
        ("generate", "tiny:q4", "<unload>"),
        ("chat", "tiny:q8", WARMUP_PROMPT),
        ("chat", "tiny:q8", capital),
        ("chat", "tiny:q8", capital),
        ("chat", "tiny:q8", total),
        ("generate", "tiny:q8", "<unload>"),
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
    outcome, events = _run(suite, store, models)

    rows = store.results(outcome.run_id)
    assert len(rows) == 6
    q4 = [r for r in rows if r.model == "tiny:q4"]
    assert [(r.test_id, r.repeat, r.passed) for r in q4] == [
        ("capital", 1, False),
        ("capital", 2, False),
        ("total", 1, True),
    ]
    assert q4[0].quant == "Q4_K_M"
    assert q4[0].param_size == "1B"
    assert q4[0].scorer == "exact"
    assert q4[0].output == "Sydney"
    assert "expected 'Canberra'" in q4[0].detail
    assert q4[0].tokens_per_s == pytest.approx(20.0)
    assert outcome.load_times == {"tiny:q4": pytest.approx(0.25), "tiny:q8": pytest.approx(0.25)}

    run = store.get_run(outcome.run_id)
    assert run["suite_name"] == "simple"
    assert run["backend"] == "ollama"

    summaries = {s.model: s for s in summarise(rows, outcome.load_times)}
    assert summaries["tiny:q4"].pass_rate == pytest.approx(1 / 3)
    assert summaries["tiny:q8"].pass_rate == 1.0
    assert [e.kind for e in events].count("result") == 6
    assert [e.kind for e in events].count("unload") == 2


def test_repeats_override(fake_ollama, suite, store):
    outcome, _ = _run(suite, store, OllamaBackend().list_models()[:1], repeats=1)
    assert len(store.results(outcome.run_id)) == 2


def test_generation_error_is_recorded_and_run_continues(fake_ollama, respx_mock, suite, store):
    models = OllamaBackend().list_models()[:1]
    calls = {"n": 0}

    def flaky(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 2:  # first real test call (call 1 is warm-up)
            return httpx.Response(500, json={"error": "out of memory"})
        return httpx.Response(200, json={"message": {"content": "Canberra"}, "eval_count": 1})

    respx_mock.post(f"{OLLAMA}/api/chat").mock(side_effect=flaky)
    outcome, _ = _run(suite, store, models)
    rows = store.results(outcome.run_id)
    assert len(rows) == 3
    assert rows[0].error is not None and "out of memory" in rows[0].error
    assert rows[0].passed is False
    assert rows[1].error is None

    summary = summarise(rows)[0]
    assert summary.errors == 1


def test_warmup_failure_warns_but_continues(fake_ollama, respx_mock, suite, store):
    calls = {"n": 0}

    def fail_first(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(500, json={"error": "loading"})
        return httpx.Response(200, json={"message": {"content": "x"}})

    respx_mock.post(f"{OLLAMA}/api/chat").mock(side_effect=fail_first)
    outcome, events = _run(suite, store, OllamaBackend().list_models()[:1])
    warnings = [e for e in events if e.kind == "warning"]
    assert len(warnings) == 1 and "warm-up failed" in warnings[0].message
    assert outcome.load_times["tiny:q4"] is None
    assert len(store.results(outcome.run_id)) == 3


def test_server_going_away_aborts_but_keeps_partial_results(fake_ollama, respx_mock, suite, store):
    models = OllamaBackend().list_models()
    calls = {"n": 0}

    def dies(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] >= 3:  # warm-up, one test, then the server disappears
            raise httpx.ConnectError("refused")
        return httpx.Response(200, json={"message": {"content": "Canberra"}})

    respx_mock.post(f"{OLLAMA}/api/chat").mock(side_effect=dies)
    with pytest.raises(BackendUnavailable):
        _run(suite, store, models)

    run_id = store.conn.execute("SELECT id FROM runs").fetchone()[0]
    assert len(store.results(run_id)) == 1  # the one result before the crash survived
    # the model we were on was still asked to unload
    assert any(kind == "generate" for kind, _ in fake_ollama.calls)
