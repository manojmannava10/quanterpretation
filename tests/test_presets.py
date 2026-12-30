"""Every ready-made test must accept right answers and reject believable wrong ones.

The answers are in tests/preset_answers/, one file per suite.
"""

from __future__ import annotations

from collections import Counter
from importlib import import_module

import pytest

from quanterpretation.config import CheckConfig, Suite, load_suite
from quanterpretation.presets import preset_names, read_preset
from quanterpretation.scorers import score_output

ANSWERS = {name: import_module(f"tests.preset_answers.{name}").ANSWERS for name in preset_names()}
JOBS = [name for name in ANSWERS if name != "starter"]
SKILLS = {
    "extraction",
    "classification",
    "structured-output",
    "document-qa",
    "reasoning",
    "math",
    "coding",
    "writing",
    "instruction-following",
    "languages",
    "honesty",
    "trick-resistance",
}


def every_test(*names: str) -> list[tuple[str, str]]:
    return [(name, test_id) for name in names for test_id in ANSWERS[name]]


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
    if any(c.type == "python_tests" for t in suite.tests for c in t.all_checks()):
        assert "NOT in a sandbox" in read_preset(name).decode()


@pytest.mark.parametrize("name", JOBS)
def test_job_suites_cover_every_skill(suites, name):
    """The point of a job suite: one short run shows what a model is good and bad at."""
    skills = Counter(c.category for t in suites[name].tests for c in t.checks or [])
    assert set(skills) == SKILLS
    assert min(skills.values()) >= 2, skills
    assert suites[name].defaults.repeats == 1


@pytest.mark.parametrize(("name", "test_id"), every_test("starter"))
def test_checks_are_fair(suites, name, test_id):
    check = next(t.check for t in suites[name].tests if t.id == test_id)
    right, wrong = ANSWERS[name][test_id]
    assert_fair(check, right, wrong)


@pytest.mark.parametrize(("name", "test_id"), every_test(*JOBS))
def test_every_one_of_several_checks_is_fair(suites, name, test_id):
    checks = next(t.checks for t in suites[name].tests if t.id == test_id)
    right, wrong = ANSWERS[name][test_id]
    assert [c.name for c in checks] == list(wrong)  # every check has wrong answers
    for c in checks:
        assert_fair(c.check, right, wrong[c.name])


def assert_fair(check: CheckConfig, right: list[str], wrong: list[str]) -> None:
    assert right and wrong
    for answer in right:
        result = score_output(answer, check)
        assert result.passed, f"rejected a right answer: {answer!r}\n{result.detail}"
    for answer in wrong:
        assert answer not in right, f"the wrong answer is the right one: {answer!r}"
        result = score_output(answer, check)
        assert not result.passed, f"accepted a wrong answer: {answer!r}"
        # A sample with a typo would "fail" too, and prove nothing.
        assert "SyntaxError" not in result.detail
        assert "NameError" not in result.detail


def test_a_missing_bracket_does_not_cost_the_facts(suites):
    """3B models really do this. One mistake shouldn't cost every point."""
    test = next(t for t in suites["developer"].tests if t.id == "env-to-json")
    answer = ANSWERS["developer"]["env-to-json"][0][0].removesuffix("}")
    passed = {c.name for c in test.checks if score_output(answer, c.check).passed}
    assert passed == {"port-and-name", "hosts", "setting-not-set"}
