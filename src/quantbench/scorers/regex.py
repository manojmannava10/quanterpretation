"""`regex` scorer: passes if `re.search(pattern, output)` finds a match."""

from __future__ import annotations

from quantbench.config import RegexCheck
from quantbench.scorers.base import ScoreResult, preview


class RegexScorer:
    def score(self, output: str, check: RegexCheck) -> ScoreResult:
        match = check.compiled().search(output)
        if match:
            return ScoreResult(passed=True, score=1.0, detail=f"matched {preview(match.group(0))}")
        return ScoreResult(
            passed=False,
            score=0.0,
            detail=f"pattern {check.pattern!r} not found in {preview(output)}",
        )
