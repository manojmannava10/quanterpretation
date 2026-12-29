"""What changed between two runs, for example on two machines or after an Ollama update."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from quanterpretation.insights import solved_checks
from quanterpretation.metrics import ModelSummary, summarise
from quanterpretation.store import ResultRow


@dataclass(frozen=True)
class ModelChange:
    """One model in both runs, looking only at the tests they share."""

    before: ModelSummary
    after: ModelSummary
    now_fails: tuple[str, ...]  # checks passed on more than half of the repeats before, but not now
    now_passes: tuple[str, ...]


@dataclass(frozen=True)
class Comparison:
    changes: tuple[ModelChange, ...]
    shared_tests: tuple[str, ...]
    skipped_tests: tuple[str, ...]  # only in one of the runs
    skipped_models: tuple[str, ...]


def compare_runs(before: Sequence[ResultRow], after: Sequence[ResultRow]) -> Comparison:
    tests_a, tests_b = _unique(r.test_id for r in before), _unique(r.test_id for r in after)
    models_a, models_b = _unique(r.model for r in before), _unique(r.model for r in after)
    changes = []
    for model in models_a:
        rows_a = [r for r in before if r.model == model]
        rows_b = [r for r in after if r.model == model]
        # Per model, since a run that stopped early may have missed tests for some of them.
        shared = {r.test_id for r in rows_a} & {r.test_id for r in rows_b}
        if not shared:
            continue
        rows_a = [r for r in rows_a if r.test_id in shared]
        rows_b = [r for r in rows_b if r.test_id in shared]
        was, now = solved_checks(rows_a)[model], solved_checks(rows_b)[model]
        changes.append(
            ModelChange(
                before=summarise(rows_a)[0],
                after=summarise(rows_b)[0],
                now_fails=tuple(c for c in was if was[c] and now.get(c) is False),
                now_passes=tuple(c for c in was if now.get(c) and not was[c]),
            )
        )
    return Comparison(
        changes=tuple(changes),
        shared_tests=tuple(t for t in tests_a if t in tests_b),
        skipped_tests=_only_in_one(tests_a, tests_b),
        skipped_models=_only_in_one(models_a, models_b),
    )


def _unique(values: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(values))


def _only_in_one(a: list[str], b: list[str]) -> tuple[str, ...]:
    return tuple([x for x in a if x not in b] + [x for x in b if x not in a])
