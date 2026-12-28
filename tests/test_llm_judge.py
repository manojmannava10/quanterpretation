from __future__ import annotations

import json

import httpx
import pytest

from quanterpretation.backends.base import BackendUnavailable
from quanterpretation.backends.ollama import OllamaBackend
from quanterpretation.config import load_suite
from quanterpretation.runner import run_suite
from quanterpretation.scorers.llm_judge import NOT_JUDGED
from quanterpretation.store import Store
from tests.conftest import OLLAMA

SUITE = """
suite: s
defaults: {repeats: 2, num_ctx: 2048, max_tokens: 100}
tests:
  - id: sum
    prompt: Summarise this
    check: {type: llm_judge, judge_model: "tiny:q8", rubric: Short}
  - {id: exact, prompt: Say ok, check: {type: exact, expected: ok}}
"""


@pytest.fixture
def store(tmp_path):
    with Store(tmp_path / "r.db") as s:
        yield s


@pytest.fixture
def judged(fake_ollama, write_suite, store):
    """Run the suite on tiny:q4 with tiny:q8 as judge. Returns the rows and the judge's calls."""

    def _run(reply='{"reason": "short enough", "pass": true}', suite=SUITE, answer="ok", **kwargs):
        def respond(model, prompt):
            return reply if "ANSWER TO GRADE" in prompt else answer

        fake_ollama.answer = respond
        fake_ollama.calls.clear()
        run_id = run_suite(
            load_suite(write_suite(suite)),
            OllamaBackend(),
            OllamaBackend().list_models()[:1],
            store,
            suite_hash="h",
            **kwargs,
        )
        calls = [b for kind, b in fake_ollama.calls if kind == "chat" and b["model"] == "tiny:q8"]
        return [r for r in store.results(run_id) if r.test_id == "sum"], calls

    return _run


def test_judge_scores_answers_after_the_tested_model_is_unloaded(judged, fake_ollama):
    rows, calls = judged(answer="A summary")
    assert [(r.passed, r.score, r.scorer) for r in rows] == [(True, 1.0, "llm_judge")] * 2
    assert rows[0].detail == "judged by tiny:q8: short enough"

    models = [b["model"] for _, b in fake_ollama.calls]
    first = models.index("tiny:q8")
    assert set(models[first:]) == {"tiny:q8"}
    assert fake_ollama.prompts()[first - 1] == "<unload>"
    assert fake_ollama.prompts()[-1] == "<unload>"

    (call,) = calls  # both repeats gave the same answer, so one verdict covers them
    question = call["messages"][-1]["content"]
    assert all(text in question for text in ("Summarise this", "A summary", "Short"))
    assert call["format"]["required"] == ["reason", "pass"]
    assert call["options"]["num_ctx"] > 2048


def test_judge_can_fail_an_answer(judged):
    rows, _ = judged('{"reason": "too long", "pass": false}')
    assert [r.passed for r in rows] == [False, False]
    assert "too long" in rows[0].detail


@pytest.mark.parametrize("reply", ["I like it!", '{"pass": "yes"}', '{"reason": "x"}', "[true]"])
def test_unclear_verdicts_fail_and_are_tried_again(judged, reply):
    rows, _ = judged(reply)
    assert not rows[0].passed
    assert "couldn't be judged" in rows[0].detail and "clear verdict" in rows[0].detail
    rows, calls = judged()  # the answers are reused, but not the failed verdicts
    assert all(r.reused and r.passed for r in rows)
    assert calls


def test_verdicts_are_reused_until_the_rubric_changes(judged, fake_ollama):
    judged()
    rows, calls = judged()
    assert calls == []
    assert all(r.passed for r in rows)
    assert fake_ollama.calls == []  # not even an unload
    _, calls = judged(suite=SUITE.replace("Short", "Very short"))
    assert calls
    _, calls = judged(use_cache=False)
    assert calls


def test_empty_answers_fail_without_asking_the_judge(judged):
    rows, calls = judged(answer=" ")
    assert calls == []
    assert rows[0].detail == "the answer was empty"


def test_stopping_before_the_judge_keeps_the_answers(judged, fake_ollama, respx_mock, store):
    chat = fake_ollama._chat

    def judge_is_gone(request: httpx.Request) -> httpx.Response:
        if json.loads(request.content)["model"] == "tiny:q8":
            raise httpx.ConnectError("refused")
        return chat(request)

    route = respx_mock.post(f"{OLLAMA}/api/chat")
    route.mock(side_effect=judge_is_gone)
    with pytest.raises(BackendUnavailable):
        judged()
    rows = [r for r in store.results(store.latest_run_id()) if r.test_id == "sum"]
    assert [(r.output, r.passed, r.detail) for r in rows] == [("ok", False, NOT_JUDGED)] * 2

    route.mock(side_effect=chat)
    rows, _ = judged()
    assert all(r.reused and r.passed for r in rows)
