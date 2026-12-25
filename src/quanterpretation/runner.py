"""Run every test against every model, one model in memory at a time.

For each model: warm up (so load time doesn't pollute timings), run tests x repeats,
write each result to the store immediately, then unload before the next model.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from quanterpretation.backends.base import Backend, BackendError, BackendUnavailable, ModelInfo
from quanterpretation.config import Settings, Suite, SuiteTest
from quanterpretation.scorers import score_output
from quanterpretation.store import ResultRow, Store

WARMUP_PROMPT = "Reply with the single word: ready"
WARMUP_MAX_TOKENS = 8


@dataclass(frozen=True)
class ProgressEvent:
    kind: Literal["warmup", "result", "unload", "warning"]
    model: str
    test_id: str | None = None
    repeat: int | None = None
    passed: bool | None = None
    message: str | None = None


Listener = Callable[[ProgressEvent], None]


@dataclass
class RunOutcome:
    run_id: str
    load_times: dict[str, float | None]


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
    repeats: int | None = None,
    listener: Listener | None = None,
) -> RunOutcome:
    emit = listener or (lambda _event: None)
    run_id = store.create_run(
        suite_name=suite.suite,
        suite_hash=suite_hash,
        backend=backend.name,
        env={},  # environment capture arrives in M2
        settings={
            "defaults": suite.defaults.model_dump(),
            "repeats_override": repeats,
            "models": [m.name for m in models],
        },
    )

    load_times: dict[str, float | None] = {}
    for model in models:
        load_times[model.name] = _warm_up(backend, model, suite.defaults, emit)
        try:
            for test in suite.tests:
                settings = suite.settings_for(test)
                for repeat in range(1, _repeats(settings, repeats) + 1):
                    row = _run_one(backend, run_id, model, test, settings, repeat)
                    store.add_result(row)
                    emit(
                        ProgressEvent("result", model.name, test.id, repeat, row.passed, row.error)
                    )
        finally:
            _unload(backend, model, emit)
    return RunOutcome(run_id=run_id, load_times=load_times)


def _warm_up(
    backend: Backend, model: ModelInfo, defaults: Settings, emit: Listener
) -> float | None:
    """Send one throwaway request so the model is loaded before timing starts.

    Uses the suite's num_ctx: Ollama reloads the model if num_ctx changes, which would
    put load time back into the first timed test.
    """
    emit(ProgressEvent("warmup", model.name))
    options = dataclasses.replace(defaults.gen_options(), max_tokens=WARMUP_MAX_TOKENS)
    try:
        result = backend.generate(model.name, WARMUP_PROMPT, defaults.system, options)
    except BackendUnavailable:
        raise
    except BackendError as e:
        emit(ProgressEvent("warning", model.name, message=f"warm-up failed: {e}"))
        return None
    return result.load_s if result.load_s is not None else result.total_s


def _run_one(
    backend: Backend,
    run_id: str,
    model: ModelInfo,
    test: SuiteTest,
    settings: Settings,
    repeat: int,
) -> ResultRow:
    base = {
        "run_id": run_id,
        "model": model.name,
        "quant": model.quantization_level,
        "param_size": model.parameter_size,
        "test_id": test.id,
        "category": test.category,
        "repeat": repeat,
        "scorer": test.check.type,
    }
    try:
        gen = backend.generate(model.name, test.prompt, settings.system, settings.gen_options())
    except BackendUnavailable:
        raise
    except BackendError as e:
        return ResultRow(
            **base,
            passed=False,
            score=0.0,
            detail="generation failed",
            output=None,
            prompt_tokens=None,
            output_tokens=None,
            ttft_s=None,
            total_s=None,
            tokens_per_s=None,
            memory_bytes=None,
            error=str(e),
        )
    verdict = score_output(gen.text, test.check)
    return ResultRow(
        **base,
        passed=verdict.passed,
        score=verdict.score,
        detail=verdict.detail,
        output=gen.text,
        prompt_tokens=gen.prompt_tokens,
        output_tokens=gen.output_tokens,
        ttft_s=gen.ttft_s,
        total_s=gen.total_s,
        tokens_per_s=gen.tokens_per_s,
        memory_bytes=gen.memory_bytes,
        error=None,
    )


def _unload(backend: Backend, model: ModelInfo, emit: Listener) -> None:
    try:
        backend.unload(model.name)
    except BackendError as e:
        emit(ProgressEvent("warning", model.name, message=f"unload failed: {e}"))
        return
    emit(ProgressEvent("unload", model.name))
