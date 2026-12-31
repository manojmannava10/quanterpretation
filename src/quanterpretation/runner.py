"""Run every test against every model, one model in memory at a time.

Repeats run in rounds: every test once, then every test again. The model is reloaded and
warmed up before each round, because Ollama remembers recent prompts and would otherwise
answer repeats 2, 3, ... from a head start that real use doesn't get. Within a round, tests
are grouped by num_ctx, since changing it makes Ollama reload the model mid-round.

Answers that need a judge model are saved first and judged at the end, when no tested model is
in memory.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from quanterpretation.backends.base import (
    Backend,
    BackendError,
    BackendUnavailable,
    GenerationResult,
    GenOptions,
    ModelInfo,
    find_model,
)
from quanterpretation.config import LlmJudgeCheck, Settings, Suite, SuiteTest
from quanterpretation.scorers import ScoreResult, score_checks, score_output
from quanterpretation.scorers.llm_judge import NOT_JUDGED, SCHEMA, judge, verdict_key
from quanterpretation.store import CheckResult, ResultRow, Store, checks_detail

WARMUP_PROMPT = "Reply with the single word: ready"
WARMUP_MAX_TOKENS = 8
JUDGE_MAX_TOKENS = 1024
MULTIPLE = "multiple"  # the scorer name of a test with several checks
JUDGE_EXTRA_CTX = 2048  # room for the rubric and verdict on top of the test's own context


@dataclass(frozen=True)
class ProgressEvent:
    kind: Literal["warmup", "result", "unload", "warning", "judging"]
    model: str
    test_id: str | None = None
    repeat: int | None = None
    passed: bool | None = None  # None for a result that still has to be judged
    message: str | None = None
    reused: bool = False
    checks: tuple[int, int] | None = None  # (passed, total) for a test with several checks


Listener = Callable[[ProgressEvent], None]


@dataclass(frozen=True)
class _Job:
    """One generation: a test, its settings, and which repeat this is."""

    test: SuiteTest
    settings: Settings
    repeat: int
    settings_hash: str


@dataclass(frozen=True)
class _Unjudged:
    result_id: int
    row: ResultRow
    job: _Job


def _repeats(settings: Settings, override: int | None) -> int:
    return override if override is not None else settings.repeats


def total_steps(suite: Suite, n_models: int, repeats: int | None = None) -> int:
    per_model = sum(_repeats(suite.settings_for(t), repeats) for t in suite.tests)
    return per_model * n_models


def run_suite(
    suite: Suite,
    backend: Backend,
    models: list[ModelInfo],
    store: Store,
    *,
    suite_hash: str,
    env: dict[str, Any] | None = None,
    repeats: int | None = None,
    use_cache: bool = True,
    listener: Listener | None = None,
) -> str:
    """Run the suite and return the run id. Results are in the store."""
    emit = listener or (lambda _event: None)
    env = {**(env or {}), "backend_version": backend.version(), "backend_url": backend.base_url}
    run_id = store.create_run(
        suite_name=suite.suite,
        suite_hash=suite_hash,
        backend=backend.name,
        env=env,
        settings={
            "defaults": suite.defaults.model_dump(),
            "repeats_override": repeats,
            "use_cache": use_cache,
            "models": [m.name for m in models],
        },
    )

    to_judge: list[_Unjudged] = []

    def record(row: ResultRow, job: _Job) -> None:
        result_id = store.add_result(row)
        waiting = row.detail == NOT_JUDGED
        if waiting:
            to_judge.append(_Unjudged(result_id, row, job))
        passed = None if waiting else row.passed
        several = (sum(c.passed for c in row.checks), len(row.checks)) if row.checks_json else None
        emit(
            ProgressEvent(
                "result", row.model, row.test_id, row.repeat, passed, row.error, row.reused, several
            )
        )

    for model in models:
        pending = []
        for job in _jobs(suite, backend, model, env, repeats):
            earlier = (
                store.find_reusable(model.name, job.test.id, job.repeat, job.settings_hash)
                if use_cache
                else None
            )
            if earlier is None:
                pending.append(job)
            else:
                record(_reuse(earlier, run_id, job), job)
        if pending:
            _run_model(backend, run_id, model, pending, suite.defaults, record, emit)
    if to_judge:
        _judge_all(backend, to_judge, store, use_cache, emit)
    return run_id


def _jobs(
    suite: Suite, backend: Backend, model: ModelInfo, env: dict[str, Any], repeats: int | None
) -> list[_Job]:
    """All generations for a model, in the order they should run."""
    jobs = []
    for test in suite.tests:
        settings = suite.settings_for(test)
        key = _settings_hash(backend, model, test, settings, env)
        for repeat in range(1, _repeats(settings, repeats) + 1):
            jobs.append(_Job(test, settings, repeat, key))
    # sorted() is stable, so tests keep the suite's order within each group.
    return sorted(jobs, key=lambda j: (j.repeat, j.settings.num_ctx))


def _settings_hash(
    backend: Backend, model: ModelInfo, test: SuiteTest, settings: Settings, env: dict[str, Any]
) -> str:
    """Identify a generation by everything that can change its output or its speed.

    The check isn't included: reused answers are scored again, so editing a check
    takes effect without generating anything.
    """
    options = dataclasses.asdict(settings.gen_options())
    del options["timeout_s"], options["json_schema"]  # neither changes a test's answer
    if options["think"] is None:
        del options["think"]  # added in 0.1.2: keeps the results saved before it reusable
    key = {
        "backend": backend.name,
        "backend_url": backend.base_url,
        "backend_version": env.get("backend_version"),
        "cpu": env.get("cpu"),
        "gpu": env.get("gpu"),
        "model": model.name,
        "digest": model.digest,
        "prompt": test.prompt,
        "system": settings.system,
        "options": options,
    }
    return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()


def _run_model(
    backend: Backend,
    run_id: str,
    model: ModelInfo,
    jobs: list[_Job],
    defaults: Settings,
    record: Callable[[ResultRow, _Job], None],
    emit: Listener,
) -> None:
    loaded_for: tuple[int, int] | None = None
    load_s: float | None = None
    try:
        for job in jobs:
            group = (job.repeat, job.settings.num_ctx)
            if group != loaded_for:
                _unload(backend, model, emit)
                load_s = _warm_up(backend, model, defaults, job.settings.num_ctx, emit)
                loaded_for = group
            record(_run_one(backend, run_id, model, job, load_s), job)
    finally:
        _unload(backend, model, emit)


def _warm_up(
    backend: Backend, model: ModelInfo, defaults: Settings, num_ctx: int, emit: Listener
) -> float | None:
    """Send one throwaway request so load time stays out of the results. Returns load time."""
    emit(ProgressEvent("warmup", model.name))
    options = dataclasses.replace(
        defaults.gen_options(), max_tokens=WARMUP_MAX_TOKENS, num_ctx=num_ctx
    )
    try:
        result = backend.generate(model.name, WARMUP_PROMPT, defaults.system, options)
    except BackendUnavailable:
        raise
    except BackendError as e:
        emit(ProgressEvent("warning", model.name, message=f"warm-up failed: {e}"))
        return None
    return result.load_s


def _run_one(
    backend: Backend, run_id: str, model: ModelInfo, job: _Job, load_s: float | None
) -> ResultRow:
    gen: GenerationResult | None = None
    error: str | None = None
    start = time.perf_counter()
    try:
        gen = backend.generate(
            model.name, job.test.prompt, job.settings.system, job.settings.gen_options()
        )
    except BackendUnavailable:
        raise
    except BackendError as e:
        error = str(e)
    elapsed = time.perf_counter() - start

    row = ResultRow(
        run_id=run_id,
        model=model.name,
        quant=model.quantization_level,
        param_size=model.parameter_size,
        test_id=job.test.id,
        category=job.test.category,
        repeat=job.repeat,
        passed=False,
        score=0.0,
        detail="generation failed",
        scorer="",
        output=None,
        prompt_tokens=None,
        output_tokens=None,
        ttft_s=None,
        total_s=elapsed,
        tokens_per_s=None,
        memory_bytes=None,
        error=error,
        load_s=load_s,
        settings_hash=job.settings_hash,
    )
    if gen is None:
        _mark_failed(row, job.test)
        return row
    row.output = gen.text
    row.prompt_tokens = gen.prompt_tokens
    row.output_tokens = gen.output_tokens
    row.ttft_s = gen.ttft_s
    row.total_s = gen.total_s
    row.tokens_per_s = gen.tokens_per_s
    row.memory_bytes = gen.memory_bytes
    row.memory_estimated = gen.memory_estimated
    row.memory_gpu_bytes = gen.memory_gpu_bytes
    row.thinking_s = gen.thinking_s
    row.cached_prompt_tokens = gen.cached_prompt_tokens
    _score(row, job)
    return row


def _reuse(earlier: ResultRow, run_id: str, job: _Job) -> ResultRow:
    """Copy an earlier result into this run, scored with the suite's current check."""
    row = dataclasses.replace(earlier, run_id=run_id, category=job.test.category, reused=True)
    _score(row, job)
    return row


def _mark_failed(row: ResultRow, test: SuiteTest) -> None:
    """No answer came back, so every check counts as failed."""
    row.scorer = test.check.type if test.check else MULTIPLE
    if test.checks:
        _set_checks(
            row,
            [
                CheckResult(c.name, c.category or test.category, c.check.type, False, row.detail)
                for c in test.checks
            ],
        )


def _set_checks(row: ResultRow, results: list[CheckResult]) -> None:
    saved = [dataclasses.asdict(c) for c in results]
    for check in saved:
        del check["by_hand"]  # kept in hand_marks; v0.1.4 and older can't read it here
    row.checks_json = json.dumps(saved)


def _score(row: ResultRow, job: _Job) -> None:
    check = job.test.check
    row.verdict_key = row.checks_json = None
    if job.test.checks:
        row.scorer = MULTIPLE
        results = score_checks(row.output or "", job.test.checks, job.test.category)
        _set_checks(row, results)
        passed = sum(c.passed for c in results)
        verdict = ScoreResult(passed == len(results), passed / len(results), checks_detail(results))
        _set_verdict(row, job, verdict)
        return
    row.scorer = check.type
    if not isinstance(check, LlmJudgeCheck):
        _set_verdict(row, job, score_output(row.output or "", check))
    elif not (row.output or "").strip():
        _set_verdict(row, job, ScoreResult(False, 0.0, "the answer was empty"))
    else:
        row.passed, row.score, row.detail = False, 0.0, NOT_JUDGED


def _set_verdict(row: ResultRow, job: _Job, verdict: ScoreResult) -> None:
    row.passed, row.score, row.detail = verdict.passed, verdict.score, verdict.detail
    limit = job.settings.max_tokens
    if (row.output or "").strip():
        note = f" [answer cut off at max_tokens={limit}]"
    else:  # thinking models think first, and backends keep that apart from the answer
        note = f" [no answer: the model was still thinking at max_tokens={limit}]"
    if not row.passed and (row.output_tokens or 0) >= limit and note not in row.detail:
        row.detail += note


def _judge_all(
    backend: Backend, waiting: list[_Unjudged], store: Store, use_cache: bool, emit: Listener
) -> None:
    """Judge saved answers, one judge model at a time."""
    by_judge: dict[str, list[_Unjudged]] = defaultdict(list)
    for item in waiting:
        by_judge[item.job.test.check.judge_model].append(item)
    # One size for every answer, because changing num_ctx reloads the model.
    num_ctx = max(item.job.settings.num_ctx for item in waiting) + JUDGE_EXTRA_CTX
    installed = backend.list_models()
    for name, items in by_judge.items():
        model = find_model(installed, name) or ModelInfo(name)
        _judge_with(backend, model, items, num_ctx, store, use_cache, emit)


def _judge_with(
    backend: Backend,
    model: ModelInfo,
    items: list[_Unjudged],
    num_ctx: int,
    store: Store,
    use_cache: bool,
    emit: Listener,
) -> None:
    known: dict[str, ScoreResult] = {}  # repeats often give the same answer word for word
    loaded = False
    try:
        for item in items:
            row, test = item.row, item.job.test
            answer, rubric = row.output or "", test.check.rubric
            key: str | None = verdict_key(model, test.prompt, answer, rubric)
            verdict = known.get(key)
            if verdict is None and use_cache and (saved := store.find_verdict(key)):
                verdict = ScoreResult(*saved)
            if verdict is None:
                loaded = True
                emit(ProgressEvent("judging", model.name, row.test_id, row.repeat))
                options = GenOptions(
                    max_tokens=JUDGE_MAX_TOKENS,
                    num_ctx=num_ctx,
                    timeout_s=item.job.settings.timeout_s,
                    json_schema=SCHEMA,
                )
                try:
                    verdict = judge(backend, model.name, test.prompt, answer, rubric, options)
                except BackendUnavailable:
                    raise
                except (BackendError, ValueError) as e:
                    verdict = ScoreResult(False, 0.0, f"couldn't be judged: {e}")
                    key = None  # so the next run tries again
            if key:
                known[key] = verdict
            _set_verdict(row, item.job, verdict)
            row.verdict_key = key
            store.set_verdict(item.result_id, row)
    finally:
        if loaded:
            _unload(backend, model, emit)


def _unload(backend: Backend, model: ModelInfo, emit: Listener) -> None:
    try:
        backend.unload(model.name)
    except BackendError as e:
        emit(ProgressEvent("warning", model.name, message=f"unload failed: {e}"))
        return
    emit(ProgressEvent("unload", model.name))
