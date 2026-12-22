"""Scorer protocol and result type."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True)
class ScoreResult:
    passed: bool
    score: float  # 0.0-1.0 (binary scorers use 0 or 1)
    detail: str  # why it failed, shown in the report


def preview(text: str, limit: int = 200) -> str:
    """Short repr of model output for `detail` messages."""
    return repr(text if len(text) <= limit else text[:limit] + "...")


class Scorer(Protocol):
    def score(self, output: str, check: Any) -> ScoreResult: ...
