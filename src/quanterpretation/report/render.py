"""Turn one saved run into a single HTML file that works offline."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict
from datetime import datetime
from importlib.resources import files
from typing import Any

from jinja2 import Environment, PackageLoader, StrictUndefined
from markupsafe import Markup

from quanterpretation.insights import (
    best_within,
    describe_best,
    memory_gb,
    memory_steps,
    quant_ladders,
)
from quanterpretation.metrics import ModelSummary, check_verdicts, summarise, too_close
from quanterpretation.store import ResultRow

HEAT_STEPS = 6  # colour steps in the category heatmap, defined in the template's CSS


def render_report(
    run: dict[str, Any], rows: Sequence[ResultRow], max_memory_gb: float | None = None
) -> str:
    """HTML for a run from `Store.get_run` and its (non-empty) results.

    `max_memory_gb` fills in the memory limit; readers can change it on the page.
    """
    # Model names and answers are untrusted text, so everything is escaped by default.
    env = Environment(
        loader=PackageLoader("quanterpretation", "report"),
        autoescape=True,
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
    )
    env.filters["num"] = _num
    plotly = files("quanterpretation.report").joinpath("plotly-basic.min.js")
    return env.get_template("template.html.j2").render(
        **build_context(run, rows, max_memory_gb),
        plotly_js=Markup(plotly.read_text(encoding="utf-8")),
    )


def build_context(
    run: dict[str, Any], rows: Sequence[ResultRow], max_memory_gb: float | None = None
) -> dict[str, Any]:
    """Everything the template shows, as plain data."""
    settings = json.loads(run["settings_json"])
    summaries = summarise(rows)
    # Best first: most right answers, then fastest.
    summaries.sort(key=lambda s: (-s.pass_rate, s.median_latency_s or float("inf")))
    models = [s.model for s in summaries]
    tests = list(dict.fromkeys(r.test_id for r in rows))
    answers: dict[tuple[str, str], list[ResultRow]] = defaultdict(list)
    for r in rows:
        answers[r.test_id, r.model].append(r)
    for group in answers.values():
        group.sort(key=lambda r: r.repeat)

    return {
        "suite": run["suite_name"],
        "run_id": run["id"],
        "started": _local_time(run["started_at"]),
        "machine": _machine(json.loads(run["env_json"]), run["backend"]),
        "settings": _settings(settings),
        "system_prompt": settings.get("defaults", {}).get("system"),
        "n_tests": len(tests),
        "n_results": len(rows),
        "n_checks": sum(len(r.checks) for r in rows),
        "reused": sum(r.reused for r in rows),
        "missing_models": [m for m in settings.get("models", []) if m not in models],
        "summaries": summaries,
        "max_memory_gb": max_memory_gb,
        "best": describe_best(summaries, max_memory_gb),
        "too_close": _too_close_to_top(summaries),
        "unmeasured": [s.model for s in summaries if s.passed and memory_gb(s) is None],
        "ladders": quant_ladders(summaries),
        "not_charted": [s.model for s in summaries if s.median_latency_s is None],
        "heatmap": _heatmap(rows, models),
        "models": models,
        "judged": sum(r.scorer == "llm_judge" for r in rows),
        "grid": [
            {
                "test": test,
                "about": _about(next(r for r in rows if r.test_id == test)),
                "judged": any(r.scorer == "llm_judge" for r in rows if r.test_id == test),
                "cells": [_cell(answers.get((test, m), [])) for m in models],
            }
            for test in tests
        ],
        "failures": [f for m in models if (f := _failures(m, rows))],
        "repeated": any(s.consistency is not None for s in summaries),
        "flaky": [
            {"test": label, "model": s.model, "verdicts": verdicts}
            for s in summaries
            for label, verdicts in check_verdicts(
                sorted((r for r in rows if r.model == s.model), key=lambda r: r.repeat)
            ).items()
            if label in s.flaky_tests
        ],
        "data": {
            "models": models,
            "tests": tests,
            "best": {
                "any": describe_best(summaries),
                "steps": memory_steps(summaries),
                "no_steps": describe_best(summaries, 0),  # with any limit, if steps is empty
            },
            "points": [_point(s) for s in summaries if s.median_latency_s is not None],
            "answers": [
                [[_answer(r) for r in answers.get((test, m), [])] for m in models] for test in tests
            ],
        },
    }


def _too_close_to_top(summaries: list[ModelSummary]) -> set[str]:
    """Models whose gap to the most accurate one could be luck."""
    top = best_within(summaries)
    if top is None:
        return set()
    return {s.model for s in summaries if s is not top and s.passed and too_close(s, top)}


def _num(value: float | None, spec: str = ".2f", suffix: str = "") -> str:
    return "-" if value is None else f"{value:{spec}}{suffix}"


def _local_time(iso: str) -> str:
    started = datetime.fromisoformat(iso).astimezone()
    return f"{started.day} {started:%b %Y, %H:%M %Z}"


def _machine(env: dict[str, Any], backend: str) -> list[tuple[str, str]]:
    """Specs worth showing. Leaves out the backend URL, since reports get shared."""
    cpu, gpu, ram = env.get("cpu"), env.get("gpu"), env.get("ram_bytes")
    facts = [
        ("Chip" if cpu and cpu == gpu else "CPU", cpu),
        ("GPU", gpu if gpu != cpu else None),
        ("Memory", f"{ram / 1024**3:.0f} GB" if ram else None),
        ("System", " ".join(filter(None, [env.get("os"), env.get("os_version")]))),
        ("Backend", " ".join(filter(None, [backend, env.get("backend_version")]))),
    ]
    return [(label, value) for label, value in facts if value]


def _settings(settings: dict[str, Any]) -> list[tuple[str, str]]:
    defaults = settings.get("defaults", {})
    repeats = settings.get("repeats_override") or defaults.get("repeats")
    facts = [
        ("Repeats", repeats),
        ("Temperature", defaults.get("temperature")),
        ("Seed", defaults.get("seed")),
        ("Max tokens", defaults.get("max_tokens")),
        ("Context", defaults.get("num_ctx")),
    ]
    return [(label, f"{value:g}") for label, value in facts if value is not None]


def _about(row: ResultRow) -> str:
    return f"{len(row.checks)} checks" if row.checks_json else row.category or "general"


def _heatmap(rows: Sequence[ResultRow], models: list[str]) -> dict[str, Any]:
    verdicts: dict[tuple[str, str], list[bool]] = defaultdict(list)
    for r in rows:
        for c in r.checks:
            verdicts[r.model, c.category or "general"].append(c.passed)
    categories = list(dict.fromkeys(category for _, category in verdicts))

    def cell(model: str, category: str) -> dict[str, Any] | None:
        got = verdicts.get((model, category))
        if not got:
            return None
        rate = sum(got) / len(got)
        step = round(rate * (HEAT_STEPS - 1))
        return {"rate": rate, "passed": sum(got), "total": len(got), "step": step}

    return {
        "categories": categories,
        "rows": [{"model": m, "cells": [cell(m, c) for c in categories]} for m in models],
    }


def _cell(group: list[ResultRow]) -> dict[str, Any] | None:
    if not group:
        return None
    verdicts = [c.passed for r in group for c in r.checks]
    passed, total = sum(verdicts), len(verdicts)
    if all(r.error for r in group):
        status, icon, label = "error", "!", "error"
    elif passed == total:
        status, icon, label = "pass", "✓", "passed"
    elif passed == 0:
        status, icon, label = "fail", "✗", "failed"
    else:
        status, icon, label = "mixed", "~", "mixed"
    return {"status": status, "icon": icon, "label": label, "passed": passed, "total": total}


def _failures(model: str, rows: Sequence[ResultRow]) -> dict[str, Any] | None:
    """A model's failed answers. Repeats with the same answer and verdict are shown once."""
    groups: dict[tuple[Any, ...], dict[str, Any]] = {}
    count = 0
    for r in sorted((r for r in rows if r.model == model), key=lambda r: r.repeat):
        failed = [(c.name, c.detail) for c in r.checks if not c.passed]
        if r.error is not None or not failed:
            continue
        count += 1
        group = groups.setdefault(
            (r.test_id, r.output, *failed),
            {"test": r.test_id, "output": r.output, "failed": failed, "repeats": []},
        )
        group["repeats"].append(r.repeat)
    if not groups:
        return None
    order = {test: i for i, test in enumerate(dict.fromkeys(r.test_id for r in rows))}
    answers = sorted(groups.values(), key=lambda g: (order[g["test"]], g["repeats"]))
    return {"model": model, "count": count, "answers": answers}


def _point(s: ModelSummary) -> dict[str, Any]:
    return {
        "model": s.model,
        "quant": s.quant,
        "x": s.median_latency_s,
        "y": s.pass_rate,
        "memory_gb": s.memory_bytes / 1e9 if s.memory_bytes else None,
        "memory_estimated": s.memory_estimated,
        "tokens_per_s": s.median_tokens_per_s,
        "correct_per_min": s.correct_per_min,
        "frontier": s.on_frontier,
    }


def _answer(r: ResultRow) -> dict[str, Any]:
    return {
        "repeat": r.repeat,
        "passed": r.passed,
        "by_hand": any(c.by_hand for c in r.checks),
        "scorer": r.scorer,
        "detail": r.detail,
        "checks": [asdict(c) for c in r.checks] if r.checks_json else None,
        "output": r.output,
        "error": r.error,
        "total_s": r.total_s,
        "output_tokens": r.output_tokens,
        "reused": r.reused,
    }
