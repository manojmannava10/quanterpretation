"""Plain answers drawn from a run: what a smaller quant costs, and what fits in memory."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from quanterpretation.metrics import ModelSummary, check_verdicts
from quanterpretation.store import ResultRow

# The quant level at the end of a model name, e.g. "-q4_K_M", ":IQ3_XS" or "-fp16".
_QUANT_SUFFIX = re.compile(r"[-:_.](?:ud-)?(?:i?q\d\w*|b?fp?(?:16|32))$", re.IGNORECASE)


# --- the best model that fits in memory -------------------------------------------------


def memory_gb(s: ModelSummary) -> float | None:
    """Rounded the way it's displayed, so a model shown as 2.5 GB fits a 2.5 GB limit."""
    return round(s.memory_bytes / 1e9, 1) if s.memory_bytes else None


def best_within(
    summaries: Sequence[ModelSummary], max_gb: float | None = None
) -> ModelSummary | None:
    """The most accurate model within the limit. Ties go to the faster one.

    Skips models that got nothing right, and with a limit also models whose memory use wasn't
    measured (llama.cpp doesn't report it).
    """
    fits = [
        s
        for s in summaries
        if s.passed
        and s.median_latency_s is not None
        and (max_gb is None or ((gb := memory_gb(s)) is not None and gb <= max_gb))
    ]
    return max(fits, key=lambda s: (s.pass_rate, -(s.median_latency_s or 0)), default=None)


def describe_best(summaries: Sequence[ModelSummary], max_gb: float | None = None) -> str:
    """One or two sentences answering "which model should I use?"."""
    best = best_within(summaries, max_gb)
    if best:
        gb = memory_gb(best)
        passed, time = f"{best.pass_rate:.0%}", f"{best.median_latency_s:.2f}"
        if gb is None:
            return (
                f"Use {best.model}. It passed {passed} of its checks and takes {time} s per "
                "answer. Its memory use wasn't measured."
            )
        return (
            f"Use {best.model}. It passed {passed} of its checks, takes {time} s per answer and "
            f"uses {gb:.1f} GB."
        )
    useful = [s for s in summaries if best_within([s])]
    if not useful:
        return "No model to recommend: none passed a check."
    needs = [gb for s in useful if (gb := memory_gb(s)) is not None]
    if not needs:
        return "Can't tell which models fit, because their memory use wasn't measured."
    return f"Nothing useful fits in {max_gb:g} GB. The smallest option needs {min(needs):.1f} GB."


def memory_steps(summaries: Sequence[ModelSummary]) -> list[tuple[float, str]]:
    """(limit in GB, answer) at every limit where the answer changes, smallest first."""
    steps: list[tuple[float, str]] = []
    for limit in sorted({gb for s in summaries if (gb := memory_gb(s)) is not None}):
        if best_within(summaries, limit) is None:
            continue
        answer = describe_best(summaries, limit)
        if not steps or steps[-1][1] != answer:
            steps.append((limit, answer))
    return steps


# --- the same model at different quant levels -------------------------------------------


@dataclass(frozen=True)
class Rung:
    """One quant level of a model, compared with the largest level in the run."""

    label: str
    summary: ModelSummary
    solved: int  # checks that passed on more than half of their repeats
    checks: int
    lost: tuple[str, ...]  # solved by the largest level but not by this one
    gained: tuple[str, ...]  # the other way round
    verdict: str | None  # None for the largest level itself


@dataclass(frozen=True)
class QuantLadder:
    name: str
    rungs: tuple[Rung, ...]  # smallest quant first; the last is what the others compare to


def quant_ladders(
    rows: Sequence[ResultRow], summaries: Sequence[ModelSummary]
) -> list[QuantLadder]:
    """One ladder per model that ran at two or more quant levels."""
    families: dict[tuple[str, str | None], list[ModelSummary]] = defaultdict(list)
    for s in summaries:
        # A model that never answered (say, out of memory) has nothing to compare.
        if _bits(s.quant) and s.median_latency_s is not None:
            families[_base_name(s.model), s.param_size].append(s)

    solved = solved_checks(rows)
    return [
        _ladder(name, group, solved)
        for (name, _), group in families.items()
        if len({s.quant for s in group}) > 1
    ]


def _base_name(model: str) -> str:
    return _QUANT_SUFFIX.sub("", model.removesuffix(":latest"))


def _bits(quant: str | None) -> int | None:
    """Q4_K_M -> 4, F16 -> 16."""
    digits = re.search(r"\d+", quant or "")
    return int(digits.group()) if digits else None


def solved_checks(rows: Sequence[ResultRow]) -> dict[str, dict[str, bool]]:
    """model -> check -> whether it passed on more than half of its repeats."""
    by_model: dict[str, list[ResultRow]] = defaultdict(list)
    for r in rows:
        by_model[r.model].append(r)
    return {
        model: {label: sum(v) * 2 > len(v) for label, v in check_verdicts(group).items()}
        for model, group in by_model.items()
    }


def _ladder(
    name: str, group: list[ModelSummary], solved: dict[str, dict[str, bool]]
) -> QuantLadder:
    group = sorted(group, key=lambda s: (_bits(s.quant) or 0, s.memory_bytes or 0))
    quants = [s.quant for s in group]
    # Two names can share a quant level (qwen3:8b is also q4_K_M), so fall back to full names.
    labels = [str(s.quant) if quants.count(s.quant) == 1 else s.model for s in group]
    top, top_checks = group[-1], solved[group[-1].model]
    rungs = []
    for label, s in zip(labels, group, strict=True):
        checks = solved[s.model]
        shared = [c for c in checks if c in top_checks]  # a stopped run may have missed some
        lost = tuple(c for c in shared if top_checks[c] and not checks[c])
        gained = tuple(c for c in shared if checks[c] and not top_checks[c])
        verdict = None if s is top else _verdict(label, s, labels[-1], top, lost, gained)
        rungs.append(Rung(label, s, sum(checks.values()), len(checks), lost, gained, verdict))
    return QuantLadder(name, tuple(rungs))


def _verdict(
    label: str,
    s: ModelSummary,
    top_label: str,
    top: ModelSummary,
    lost: tuple[str, ...],
    gained: tuple[str, ...],
) -> str:
    parts = []
    small, big = memory_gb(s), memory_gb(top)
    if small is not None and big is not None:
        saved = round(big - small, 1)
        if saved:
            parts.append(f"uses {abs(saved):.1f} GB {'less' if saved > 0 else 'more'} memory")
        else:
            parts.append("uses the same memory")
    parts.append(
        f"takes {s.median_latency_s:.2f} s per answer instead of {top.median_latency_s:.2f} s"
    )
    if lost:
        parts.append(f"fails {_checks(lost)} that {top_label} passes")
    if gained:
        parts.append(f"passes {_checks(gained)} that {top_label} fails")
    if not lost and not gained:
        parts.append("passes exactly the same checks")
    return f"Compared with {top_label}, {label} {', '.join(parts[:-1])} and {parts[-1]}."


def _checks(labels: tuple[str, ...]) -> str:
    return f"{len(labels)} check{'' if len(labels) == 1 else 's'}"
