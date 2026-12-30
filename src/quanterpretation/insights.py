"""Plain answers drawn from a run: what a smaller quant costs, and what fits in memory."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from quanterpretation.backends.base import ESTIMATED, FILE_SIZE
from quanterpretation.metrics import ModelSummary, about_equal, too_close

# The quant level at the end of a model name, e.g. "-q4_K_M", ":IQ3_XS" or "-fp16".
_QUANT_SUFFIX = re.compile(r"[-:_.](?:ud-)?(?:i?q\d\w*|b?fp?(?:16|32))$", re.IGNORECASE)


# --- the best model that fits in memory -------------------------------------------------


def memory_gb(s: ModelSummary) -> float | None:
    """Rounded the way it's displayed, so a model shown as 2.5 GB fits a 2.5 GB limit."""
    return round(s.memory_bytes / 1e9, 1) if s.memory_bytes else None


def _fits(summaries: Sequence[ModelSummary], max_gb: float | None) -> list[ModelSummary]:
    """Skips models that got nothing right, and with a limit also models whose memory use is
    unknown. llama.cpp doesn't report it, so there it's estimated from the model file.
    """
    return [
        s
        for s in summaries
        if s.passed
        and s.median_latency_s is not None
        and (max_gb is None or ((gb := memory_gb(s)) is not None and gb <= max_gb))
    ]


def best_within(
    summaries: Sequence[ModelSummary], max_gb: float | None = None
) -> ModelSummary | None:
    """The most accurate model within the limit. Ties go to the faster one."""
    return max(
        _fits(summaries, max_gb),
        key=lambda s: (s.pass_rate, -(s.median_latency_s or 0)),
        default=None,
    )


def _close_call(best: ModelSummary, summaries: Sequence[ModelSummary]) -> str:
    """Mention one faster or smaller model that may be just as good as the best one.

    Empty if there's none, because then the best one is the right pick anyway.
    """
    equal, maybe = [], []
    for s in summaries:
        faster = s.median_latency_s < best.median_latency_s
        gb, best_gb = memory_gb(s), memory_gb(best)
        saved = round(best_gb - gb, 1) if gb is not None and best_gb is not None else 0
        if s is best or not (faster or saved > 0) or not too_close(s, best):
            continue
        facts = [f"passed {s.pass_rate:.0%}", f"takes {s.median_latency_s:.2f} s"]
        if saved:
            facts.append(f"uses {abs(saved):.1f} GB {'less' if saved > 0 else 'more'}")
        text = f"{s.model} ({', '.join(facts)})"
        reason = "too"
        if not faster:
            reason = "if you're short on memory"
        elif saved < 0:
            reason = "if speed matters more than memory"
        (equal if about_equal(s, best) else maybe).append((s, text, reason))
    if equal:
        _, text, reason = min(equal, key=lambda o: o[0].median_latency_s)
        return f" Too close to call: {text} did about as well, so it's a good pick {reason}."
    if maybe:
        _, text, _ = max(maybe, key=lambda o: o[0].pass_rate)
        n = len(best.solved)
        checks = f"{n} check{'' if n == 1 else 's'}"
        return (
            f" It's probably better than {text}, but {checks} can't prove it. Add more to be sure."
        )
    return ""


def describe_best(summaries: Sequence[ModelSummary], max_gb: float | None = None) -> str:
    """A few sentences answering "which model should I use?"."""
    best = best_within(summaries, max_gb)
    if best:
        close = _close_call(best, _fits(summaries, max_gb))
        gb = memory_gb(best)
        passed, time = f"{best.pass_rate:.0%}", f"{best.median_latency_s:.2f}"
        if gb is None:
            return (
                f"Use {best.model}. It passed {passed} of its checks and takes {time} s per "
                f"answer. Its memory use wasn't measured.{close}"
            )
        uses = f"uses {gb:.1f} GB"
        if best.memory_estimated == FILE_SIZE:
            uses = f"uses about {gb:.1f} GB (its file size; the context needs more)"
        elif best.memory_estimated == ESTIMATED:
            uses = f"uses about {gb:.1f} GB (estimated from the model file)"
        return (
            f"Use {best.model}. It passed {passed} of its checks, takes {time} s per answer and "
            f"{uses}.{close}"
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


def quant_ladders(summaries: Sequence[ModelSummary]) -> list[QuantLadder]:
    """One ladder per model that ran at two or more quant levels."""
    families: dict[tuple[str, str | None], list[ModelSummary]] = defaultdict(list)
    for s in summaries:
        # A model that never answered (say, out of memory) has nothing to compare.
        if _bits(s.quant) and s.median_latency_s is not None:
            families[_base_name(s.model), s.param_size].append(s)

    return [
        _ladder(name, group)
        for (name, _), group in families.items()
        if len({s.quant for s in group}) > 1
    ]


def _base_name(model: str) -> str:
    return _QUANT_SUFFIX.sub("", model.removesuffix(":latest"))


def _bits(quant: str | None) -> int | None:
    """Q4_K_M -> 4, F16 -> 16."""
    digits = re.search(r"\d+", quant or "")
    return int(digits.group()) if digits else None


def _ladder(name: str, group: list[ModelSummary]) -> QuantLadder:
    group = sorted(group, key=lambda s: (_bits(s.quant) or 0, s.memory_bytes or 0))
    quants = [s.quant for s in group]
    # Two names can share a quant level (qwen3:8b is also q4_K_M), so fall back to full names.
    labels = [str(s.quant) if quants.count(s.quant) == 1 else s.model for s in group]
    top, top_checks = group[-1], group[-1].solved
    rungs = []
    for label, s in zip(labels, group, strict=True):
        checks = s.solved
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
    text = f"Compared with {top_label}, {label} {', '.join(parts[:-1])} and {parts[-1]}."
    if (lost or gained) and too_close(s, top):
        text += " That difference is small enough to be luck."
    return text


def _checks(labels: tuple[str, ...]) -> str:
    return f"{len(labels)} check{'' if len(labels) == 1 else 's'}"
