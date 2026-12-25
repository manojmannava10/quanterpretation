from __future__ import annotations

import pytest

from quanterpretation.config import ExactCheck, RegexCheck
from quanterpretation.scorers import SCORERS, score_output
from quanterpretation.scorers.exact import normalize_text


def exact(expected, normalize=False) -> ExactCheck:
    return ExactCheck(type="exact", expected=expected, normalize=normalize)


def regex(pattern, flags=None) -> RegexCheck:
    return RegexCheck(type="regex", pattern=pattern, flags=flags or [])


# --- exact ----------------------------------------------------------------------------


def test_exact_match_without_normalisation_is_strict():
    assert score_output("Canberra", exact("Canberra")).passed
    assert not score_output("Canberra\n", exact("Canberra")).passed
    assert not score_output("canberra", exact("Canberra")).passed


@pytest.mark.parametrize("output", ["Canberra", "  canberra.  ", "CANBERRA!", "Canberra.\n"])
def test_exact_with_normalisation(output):
    result = score_output(output, exact("Canberra", normalize=True))
    assert result.passed
    assert result.score == 1.0


def test_exact_normalisation_does_not_accept_extra_words():
    result = score_output("The capital is Canberra.", exact("Canberra", normalize=True))
    assert not result.passed
    assert result.score == 0.0


def test_exact_list_of_accepted_answers():
    check = exact(["7", "seven"], normalize=True)
    assert score_output("Seven.", check).passed
    assert score_output("7", check).passed
    assert not score_output("eight", check).passed


def test_exact_failure_detail_shows_expected_and_actual():
    detail = score_output("Sydney", exact(["Canberra", "ACT"])).detail
    assert "'Canberra' or 'ACT'" in detail
    assert "'Sydney'" in detail


def test_exact_failure_detail_truncates_long_output():
    detail = score_output("x" * 1000, exact("y")).detail
    assert len(detail) < 300
    assert detail.endswith("...'")


def test_normalize_text():
    assert normalize_text("  Hello World!?  ") == "hello world"
    assert normalize_text("3.14") == "3.14"  # only trailing punctuation goes


# --- regex ----------------------------------------------------------------------------


def test_regex_search_matches_anywhere():
    result = score_output("The total is $194.40 today", regex(r"\$?194\.40"))
    assert result.passed
    assert "194.40" in result.detail


def test_regex_anchored_pattern():
    check = regex(r"^\s*\$?194\.40\s*$")
    assert score_output(" 194.40\n", check).passed
    assert not score_output("Total: 194.40", check).passed


def test_regex_flags():
    assert score_output("ANSWER: yes", regex("answer", ["IGNORECASE"])).passed
    assert not score_output("ANSWER: yes", regex("answer")).passed
    assert score_output("a\nb", regex("^b$", ["m"])).passed


def test_regex_failure_detail():
    detail = score_output("nope", regex(r"\d+")).detail
    assert r"'\\d+'" in detail
    assert "'nope'" in detail


# --- crash safety ---------------------------------------------------------------------


def test_scorer_exceptions_become_failures(monkeypatch):
    class Exploding:
        def score(self, output, check):
            raise RuntimeError("boom")

    monkeypatch.setitem(SCORERS, "exact", Exploding())
    result = score_output("anything", exact("x"))
    assert not result.passed
    assert result.score == 0.0
    assert "RuntimeError: boom" in result.detail
