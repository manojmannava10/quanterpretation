"""Scorers turn a model's output into pass/fail. `score_output` never raises."""

from __future__ import annotations

from quanterpretation.config import CheckConfig, NamedCheck
from quanterpretation.scorers.base import Scorer, ScoreResult
from quanterpretation.scorers.exact import ExactScorer
from quanterpretation.scorers.json_schema import JsonSchemaScorer
from quanterpretation.scorers.python_tests import PythonTestsScorer
from quanterpretation.scorers.regex import RegexScorer
from quanterpretation.store import CheckResult

SCORERS: dict[str, Scorer] = {
    "exact": ExactScorer(),
    "regex": RegexScorer(),
    "json_schema": JsonSchemaScorer(),
    "python_tests": PythonTestsScorer(),
}


def score_output(output: str, check: CheckConfig) -> ScoreResult:
    """Score one output. Any scorer exception becomes a failed result, never a crashed run."""
    try:
        return SCORERS[check.type].score(output, check)
    except Exception as e:
        return ScoreResult(passed=False, score=0.0, detail=f"scorer error: {type(e).__name__}: {e}")


def score_checks(output: str, checks: list[NamedCheck], category: str) -> list[CheckResult]:
    results = []
    for c in checks:
        verdict = score_output(output, c.check)
        results.append(
            CheckResult(
                c.name, c.category or category, c.check.type, verdict.passed, verdict.detail
            )
        )
    return results


__all__ = ["SCORERS", "ScoreResult", "Scorer", "score_checks", "score_output"]
