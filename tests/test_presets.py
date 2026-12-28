"""Every ready-made test must accept right answers and reject believable wrong ones.

The answers are in tests/preset_answers/, one file per suite.
"""

from __future__ import annotations

from importlib import import_module

import pytest

from quanterpretation.config import Suite, load_suite
from quanterpretation.presets import preset_names, read_preset
from quanterpretation.scorers import score_output

ANSWERS = {name: import_module(f"tests.preset_answers.{name}").ANSWERS for name in preset_names()}


@pytest.fixture(scope="module")
def suites(tmp_path_factory) -> dict[str, Suite]:
    folder = tmp_path_factory.mktemp("presets")
    for name in ANSWERS:
        (folder / f"{name}.yaml").write_bytes(read_preset(name))
    return {name: load_suite(folder / f"{name}.yaml") for name in ANSWERS}


def test_the_ready_made_suites():
    assert preset_names() == ["analyst", "developer", "office", "starter", "support"]


@pytest.mark.parametrize("name", ANSWERS)
def test_suite_is_complete(suites, name):
    suite = suites[name]
    assert suite.suite == name
    assert [t.id for t in suite.tests] == list(ANSWERS[name])  # every test has sample answers
    assert all(t.category for t in suite.tests)
    assert suite.judge_models() == []  # we can't know which models people have
    if any(t.check.type == "python_tests" for t in suite.tests):
        assert "NOT in a sandbox" in read_preset(name).decode()


@pytest.mark.parametrize(
    ("name", "test_id"), [(name, test_id) for name in ANSWERS for test_id in ANSWERS[name]]
)
def test_checks_are_fair(suites, name, test_id):
    check = next(t.check for t in suites[name].tests if t.id == test_id)
    right, wrong = ANSWERS[name][test_id]
    assert right and wrong
    for answer in right:
        result = score_output(answer, check)
        assert result.passed, f"rejected a right answer: {answer!r}\n{result.detail}"
    for answer in wrong:
        result = score_output(answer, check)
        assert not result.passed, f"accepted a wrong answer: {answer!r}"
        # A sample with a typo would "fail" too, and prove nothing.
        assert "SyntaxError" not in result.detail
