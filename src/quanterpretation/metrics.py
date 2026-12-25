"""Aggregate raw results into per-model numbers.

M1: pass rate and median timings. M2 adds correct-answers-per-minute, consistency and the
Pareto frontier.
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import median

from quanterpretation.store import ResultRow


@dataclass(frozen=True)
class ModelSummary:
    model: str
    quant: str | None
    param_size: str | None
    total: int
    passed: int
    errors: int
    median_tokens_per_s: float | None
    median_latency_s: float | None  # end-to-end seconds per test
    load_s: float | None  # measured during warm-up

    @property
    def pass_rate(self) -> float:
        return self.passed / self.total if self.total else 0.0


def _median(values: list[float]) -> float | None:
    return median(values) if values else None


def summarise(
    rows: list[ResultRow], load_times: dict[str, float | None] | None = None
) -> list[ModelSummary]:
    """One summary per model, in the order models first appear in `rows`.

    Timing medians use only successful generations; errored rows count as failures.
    """
    load_times = load_times or {}
    by_model: dict[str, list[ResultRow]] = {}
    for row in rows:
        by_model.setdefault(row.model, []).append(row)

    summaries = []
    for model, group in by_model.items():
        ok = [r for r in group if r.error is None]
        summaries.append(
            ModelSummary(
                model=model,
                quant=group[0].quant,
                param_size=group[0].param_size,
                total=len(group),
                passed=sum(r.passed for r in group),
                errors=len(group) - len(ok),
                median_tokens_per_s=_median([r.tokens_per_s for r in ok if r.tokens_per_s]),
                median_latency_s=_median([r.total_s for r in ok if r.total_s is not None]),
                load_s=load_times.get(model),
            )
        )
    return summaries
