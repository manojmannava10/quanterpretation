"""`exact` scorer: the answer must equal one of the accepted answers."""

from __future__ import annotations

from quanterpretation.config import ExactCheck
from quanterpretation.scorers.base import ScoreResult, preview

_TRAILING_PUNCTUATION = ".,!?;:"


def normalize_text(text: str) -> str:
    """Strip whitespace, lowercase, drop trailing punctuation."""
    return text.strip().lower().rstrip(_TRAILING_PUNCTUATION).rstrip()


class ExactScorer:
    def score(self, output: str, check: ExactCheck) -> ScoreResult:
        prep = normalize_text if check.normalize else (lambda s: s)
        candidate = prep(output)
        for answer in check.accepted:
            if candidate == prep(answer):
                return ScoreResult(passed=True, score=1.0, detail=f"matched {answer!r}")
        expected = " or ".join(repr(a) for a in check.accepted)
        how = " (after normalising)" if check.normalize else ""
        return ScoreResult(
            passed=False, score=0.0, detail=f"expected {expected}{how}, got {preview(output)}"
        )
