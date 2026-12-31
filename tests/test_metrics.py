from __future__ import annotations

import json
from dataclasses import asdict

import pytest

from quanterpretation.metrics import (
    Point,
    correct_per_minute,
    pareto_frontier,
    summarise,
    too_close,
)
from quanterpretation.store import CheckResult, ResultRow


def row(model="m", test_id="t", repeat=1, passed=True, total_s=1.0, **kwargs) -> ResultRow:
    values = {
        "run_id": "r",
        "quant": "Q4",
        "param_size": "1B",
        "category": "general",
        "score": float(passed),
        "detail": "",
        "scorer": "exact",
        "output": "",
        "prompt_tokens": 1,
        "output_tokens": 1,
        "ttft_s": 0.1,
        "tokens_per_s": 10.0,
        "memory_bytes": 100,
        "error": None,
    }
    if checks := kwargs.pop("checks", None):  # e.g. {"total": ("math", False)}
        results = [CheckResult(n, c, "regex", ok, "why") for n, (c, ok) in checks.items()]
        kwargs["checks_json"] = json.dumps([asdict(r) for r in results])
        passed = all(r.passed for r in results)
    return ResultRow(
        model=model,
        test_id=test_id,
        repeat=repeat,
        passed=passed,
        total_s=total_s,
        **{**values, **kwargs},
    )


# --- Pareto frontier --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("points", "expected"),
    [
        pytest.param([], "", id="empty"),
        pytest.param([("a", 1, 0.5)], "a", id="single"),
        pytest.param([("a", 1, 0.9), ("b", 2, 0.5)], "a", id="better-on-both"),
        pytest.param([("a", 1, 0.5), ("b", 2, 0.9)], "ab", id="real-trade-off"),
        pytest.param([("a", 1, 0.9), ("b", 2, 0.9)], "a", id="same-quality-faster-wins"),
        pytest.param([("a", 1, 0.9), ("b", 1, 0.5)], "a", id="same-speed-better-wins"),
        pytest.param([("a", 1, 0.9), ("b", 1, 0.9)], "ab", id="identical-both-stay"),
        pytest.param([("a", 1, 0.9), ("b", 1, 0.9), ("c", 2, 0.9)], "ab", id="tie-beats-third"),
        pytest.param(
            [("a", 1, 0.4), ("b", 2, 0.6), ("c", 3, 0.5), ("d", 4, 0.9)], "abd", id="one-inside"
        ),
        pytest.param(
            [("a", 1, 0.1), ("b", 10, 1.0), ("c", 5, 0.2)], "abc", id="below-the-line-still-counts"
        ),
    ],
)
def test_pareto_frontier(points, expected):
    pts = [Point(name, latency, rate) for name, latency, rate in points]
    assert pareto_frontier(pts) == set(expected)
    assert pareto_frontier(pts[::-1]) == set(expected)  # order doesn't matter


# --- correct answers per minute ---------------------------------------------------------


def test_correct_per_minute_matches_the_spec_formula():
    rows = [row(total_s=1.0), row(total_s=3.0, passed=False)]
    assert correct_per_minute(rows) == pytest.approx(0.5 * 60 / 2.0)


def test_time_lost_to_timeouts_counts():
    fast = [row(total_s=1.0)]
    with_timeout = [*fast, row(total_s=119.0, passed=False, error="timed out")]
    assert correct_per_minute(with_timeout) == pytest.approx(0.5 * 60 / 60)


def test_correct_per_minute_without_timings():
    assert correct_per_minute([row(total_s=None)]) is None


# --- summaries --------------------------------------------------------------------------


def test_medians_shrug_off_an_outlier_and_skip_errors():
    rows = [
        row(total_s=1.0, tokens_per_s=10, ttft_s=0.1),
        row(total_s=2.0, tokens_per_s=20, ttft_s=0.2),
        row(total_s=90.0, tokens_per_s=30, ttft_s=9.0),
        row(total_s=500.0, tokens_per_s=None, ttft_s=None, passed=False, error="timed out"),
    ]
    (s,) = summarise(rows)
    assert (s.median_latency_s, s.median_tokens_per_s, s.median_ttft_s) == (2.0, 20, 0.2)
    assert (s.total, s.passed, s.errors, s.pass_rate) == (4, 3, 1, 0.75)


def test_flaky_tests_and_consistency():
    rows = [
        row(test_id="steady", repeat=1),
        row(test_id="steady", repeat=2),
        row(test_id="always-wrong", repeat=1, passed=False),
        row(test_id="always-wrong", repeat=2, passed=False),
        row(test_id="flaky", repeat=1),
        row(test_id="flaky", repeat=2, passed=False),
    ]
    (s,) = summarise(rows)
    assert s.flaky_tests == ("flaky",)
    assert s.consistency == pytest.approx(2 / 3)


def test_consistency_is_unknown_without_repeats():
    (s,) = summarise([row()])
    assert (s.consistency, s.flaky_tests) == (None, ())


def test_pass_rate_per_category():
    rows = [row(category="a"), row(category="a", passed=False), row(category="b")]
    (s,) = summarise(rows)
    assert s.category_pass_rates == {"a": 0.5, "b": 1.0}


def test_frontier_flag_ignores_models_that_got_nothing_right_or_only_errored():
    rows = [
        row("good", total_s=2.0),
        row("fast-but-useless", total_s=0.1, passed=False),
        row("broken", total_s=0.1, passed=False, error="boom"),
        row("slower", total_s=3.0),
    ]
    assert [s.model for s in summarise(rows) if s.on_frontier] == ["good"]


# --- tests with several checks ----------------------------------------------------------


def test_every_check_counts_as_one_point():
    several = row(
        test_id="case",
        category="support",
        checks={"queue": ("sorting", True), "total": ("math", False), "tax": ("math", True)},
    )
    (s,) = summarise([several, row(test_id="other", category="math")])
    assert (s.answers, s.passed, s.total) == (2, 3, 4)
    assert s.pass_rate == 0.75
    assert s.category_pass_rates == {"sorting": 1.0, "math": pytest.approx(2 / 3)}
    assert s.correct_per_min == pytest.approx(0.75 * 60)


def test_flaky_names_the_check_that_changed():
    rows = [
        row(test_id="case", repeat=i, checks={"queue": ("x", True), "total": ("x", i == 1)})
        for i in (1, 2)
    ]
    (s,) = summarise(rows)
    assert s.flaky_tests == ("case: total",)
    assert s.consistency == 0.5


# --- too close to call ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        pytest.param("1111", "1111", True, id="same-answers"),
        pytest.param("11111", "00000", True, id="five-checks-prove-nothing"),
        pytest.param("111111", "000000", False, id="six-in-a-row"),
        pytest.param("1" * 7 + "0", "0" * 7 + "1", True, id="7-to-1"),
        pytest.param("1" * 8 + "0", "0" * 8 + "1", False, id="8-to-1"),
        pytest.param("1" * 40, "1" * 35 + "0" * 5, True, id="shared-passes-do-not-count"),
    ],
)
def test_too_close(a, b, expected):
    rows = [
        row(name, f"t{i}", passed=p == "1")
        for name in ("a", "b")
        for i, p in enumerate((a, b)[name == "b"])
    ]
    first, second = summarise(rows)
    assert too_close(first, second) is too_close(second, first) is expected


def test_repeats_do_not_count_as_extra_evidence():
    rows = [row(m, "t", i, passed=m == "a") for m in ("a", "b") for i in range(10)]
    assert too_close(*summarise(rows))


def test_time_per_correct_answer_counts_wrong_and_failed_ones():
    rows = [
        row(test_id="a", total_s=2.0),
        row(test_id="b", total_s=4.0, passed=False),
        row(test_id="c", total_s=6.0, passed=False, error="timeout"),
    ]
    assert summarise(rows)[0].time_per_correct_s == pytest.approx(12.0)
    assert summarise(rows[1:])[0].time_per_correct_s is None  # nothing right


def test_pass_rate_with_and_without_hand_marks():
    rows = [row(test_id="a"), row(test_id="b", by_hand=True), row(test_id="c", passed=False)]
    (s,) = summarise([*rows, row(test_id="d", passed=False)])
    assert (s.pass_rate, s.raw_pass_rate, s.by_hand) == (0.5, 0.25, 1)
