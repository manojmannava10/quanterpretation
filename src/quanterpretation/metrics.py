"""Aggregate raw results into per-model numbers, and find the Pareto frontier."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from math import comb
from statistics import mean, median

from quanterpretation.store import ResultRow


@dataclass(frozen=True)
class ModelSummary:
    model: str
    quant: str | None
    param_size: str | None
    answers: int
    total: int  # checks, which is the same as answers unless a test has several
    passed: int
    by_hand: int  # of those passed, how many the user marked correct after the check failed them
    errors: int
    cut_off: int  # answers that failed after running into max_tokens
    reused: int
    median_tokens_per_s: float | None
    median_ttft_s: float | None  # first token, thinking or answer
    thought: int  # answers the model thought before giving
    median_thinking_s: float | None  # of the answers it thought before
    median_latency_s: float | None  # end-to-end seconds per test
    latency_range_s: tuple[float, float] | None  # fastest and slowest answer
    median_load_s: float | None  # measured during warm-ups
    memory_bytes: int | None
    memory_estimated: int  # how memory_bytes was found (backends.base: MEASURED, FILE_SIZE...)
    memory_gpu_bytes: int | None  # how much of memory_bytes was in GPU memory, if known
    correct_per_min: float | None
    consistency: float | None  # share of repeated checks whose verdict never changed
    flaky_tests: tuple[str, ...]
    category_pass_rates: dict[str, float]
    solved: dict[str, bool]  # check -> whether it passed on more than half of its repeats
    on_frontier: bool

    @property
    def pass_rate(self) -> float:
        return self.passed / self.total if self.total else 0.0

    @property
    def raw_pass_rate(self) -> float:
        """The pass rate from the checks alone, without the user's hand marks."""
        return (self.passed - self.by_hand) / self.total if self.total else 0.0

    @property
    def time_per_correct_s(self) -> float | None:
        """Seconds spent for each correct answer, counting the time wrong and failed ones took."""
        return 60 / self.correct_per_min if self.correct_per_min else None

    @property
    def gpu_percent(self) -> int | None:
        """Percent of the model in GPU memory, only if some of it spilled into system RAM."""
        size, gpu = self.memory_bytes, self.memory_gpu_bytes
        if not size or not gpu or gpu >= size:
            return None
        return gpu * 100 // size  # rounded down, so a small spill never shows as 100%

    @property
    def on_cpu(self) -> bool:
        """None of the model was in GPU memory, e.g. because the computer has no usable GPU."""
        return bool(self.memory_bytes) and self.memory_gpu_bytes == 0


@dataclass(frozen=True)
class Point:
    name: str
    latency_s: float  # lower is better
    pass_rate: float  # higher is better


def pareto_frontier(points: Sequence[Point]) -> set[str]:
    """Names of the points that no other point dominates.

    A point is dominated if another is at least as good on both axes and strictly better on
    one. Two identical points don't dominate each other, so both stay.
    """

    def dominates(a: Point, b: Point) -> bool:
        as_good = a.latency_s <= b.latency_s and a.pass_rate >= b.pass_rate
        better = a.latency_s < b.latency_s or a.pass_rate > b.pass_rate
        return as_good and better

    return {p.name for p in points if not any(dominates(q, p) for q in points)}


def too_close(a: ModelSummary, b: ModelSummary) -> bool:
    """Whether the gap between two models could easily be luck.

    An exact sign test: only checks that one model solves and the other doesn't say anything
    about which is better. If they were equally good, each of those would be a coin flip. It's
    too close if coins would split at least this unevenly 5% of the time or more, which is always
    the case with fewer than 6 such checks.
    """
    differ = [a.solved[c] for c in a.solved if c in b.solved and a.solved[c] != b.solved[c]]
    n, most = len(differ), max(sum(differ), len(differ) - sum(differ))
    return 2 * sum(comb(n, k) for k in range(most, n + 1)) / 2**n >= 0.05


def about_equal(a: ModelSummary, b: ModelSummary) -> bool:
    """Whether the gap in pass rate, as displayed, is too small to matter much."""
    return abs(round(a.pass_rate * 100) - round(b.pass_rate * 100)) <= 5


def correct_per_minute(rows: Sequence[ResultRow]) -> float | None:
    """pass_rate x (60 / mean seconds per test).

    Uses the mean, and includes failed generations, because time lost to a timeout is real.
    """
    times = [r.total_s for r in rows if r.total_s is not None]
    if not times or mean(times) <= 0:
        return None
    return _pass_rate(rows) * 60 / mean(times)


def summarise(rows: Sequence[ResultRow]) -> list[ModelSummary]:
    """One summary per model, in the order models first appear in `rows`."""
    by_model: dict[str, list[ResultRow]] = defaultdict(list)
    for row in rows:
        by_model[row.model].append(row)

    # A model that got nothing right may be fast, but it's never a sensible choice.
    frontier = pareto_frontier(
        [
            Point(model, latency, _pass_rate(group))
            for model, group in by_model.items()
            if (latency := _median_latency(group)) is not None and _pass_rate(group) > 0
        ]
    )
    return [_summarise_model(m, group, m in frontier) for m, group in by_model.items()]


def _summarise_model(model: str, rows: list[ResultRow], on_frontier: bool) -> ModelSummary:
    ok = [r for r in rows if r.error is None]
    biggest = max(
        (r for r in ok if r.memory_bytes), key=lambda r: r.memory_bytes or 0, default=None
    )
    times = [r.total_s for r in ok if r.total_s is not None]
    verdicts = check_verdicts(rows)
    consistency, flaky = _consistency(verdicts)
    checks = [c for r in rows for c in r.checks]
    categories: dict[str, list[bool]] = defaultdict(list)
    for c in checks:
        categories[c.category].append(c.passed)
    return ModelSummary(
        model=model,
        quant=rows[0].quant,
        param_size=rows[0].param_size,
        answers=len(rows),
        total=len(checks),
        passed=sum(c.passed for c in checks),
        by_hand=sum(c.by_hand for c in checks),
        errors=len(rows) - len(ok),
        cut_off=sum(r.cut_off for r in rows),
        reused=sum(r.reused for r in rows),
        median_tokens_per_s=_median([r.tokens_per_s for r in ok if r.tokens_per_s]),
        median_ttft_s=_median([r.ttft_s for r in ok]),
        thought=sum(r.thinking_s is not None for r in ok),
        median_thinking_s=_median([r.thinking_s for r in ok if r.thinking_s is not None]),
        median_latency_s=_median_latency(rows),
        latency_range_s=(min(times), max(times)) if times else None,
        median_load_s=_median([r.load_s for r in rows]),
        memory_bytes=max((r.memory_bytes for r in ok if r.memory_bytes), default=None),
        memory_estimated=max((r.memory_estimated for r in ok if r.memory_bytes), default=0),
        memory_gpu_bytes=biggest.memory_gpu_bytes if biggest else None,
        correct_per_min=correct_per_minute(rows),
        consistency=consistency,
        flaky_tests=flaky,
        category_pass_rates={c: mean(passed) for c, passed in categories.items()},
        solved={label: sum(v) * 2 > len(v) for label, v in verdicts.items()},
        on_frontier=on_frontier,
    )


def _consistency(verdicts: dict[str, list[bool]]) -> tuple[float | None, tuple[str, ...]]:
    """(share of checks with a stable verdict, the flaky ones). None if nothing was repeated."""
    repeated = {test_id: v for test_id, v in verdicts.items() if len(v) > 1}
    if not repeated:
        return None, ()
    flaky = tuple(test_id for test_id, v in repeated.items() if len(set(v)) > 1)
    return 1 - len(flaky) / len(repeated), flaky


def check_verdicts(rows: Sequence[ResultRow]) -> dict[str, list[bool]]:
    """Check label -> its verdict on each repeat. For the rows of one model."""
    verdicts: dict[str, list[bool]] = defaultdict(list)
    for r in rows:
        for c in r.checks:
            verdicts[r.label(c)].append(c.passed)
    return dict(verdicts)


def _pass_rate(rows: Sequence[ResultRow]) -> float:
    return mean(c.passed for r in rows for c in r.checks)


def _median_latency(rows: Sequence[ResultRow]) -> float | None:
    return _median([r.total_s for r in rows if r.error is None])


def _median(values: Sequence[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return median(present) if present else None
