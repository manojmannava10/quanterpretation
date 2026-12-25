"""Scorers turn a model's output into pass/fail. `score_output` never raises."""

from __future__ import annotations

from quanterpretation.config import CheckConfig
from quanterpretation.scorers.base import Scorer, ScoreResult
from quanterpretation.scorers.exact import ExactScorer
from quanterpretation.scorers.regex import RegexScorer

SCORERS: dict[str, Scorer] = {
    "exact": ExactScorer(),
    "regex": RegexScorer(),
}


def score_output(output: str, check: CheckConfig) -> ScoreResult:
    """Score one output. Any scorer exception becomes a failed result, never a crashed run."""
    try:
        return SCORERS[check.type].score(output, check)
    except Exception as e:
        return ScoreResult(passed=False, score=0.0, detail=f"scorer error: {type(e).__name__}: {e}")


__all__ = ["SCORERS", "ScoreResult", "Scorer", "score_output"]
