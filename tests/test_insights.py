from __future__ import annotations

import pytest

from quanterpretation.insights import best_within, describe_best, memory_steps, quant_ladders
from quanterpretation.metrics import summarise
from tests.test_metrics import row

GB = 1_000_000_000


def model(name, passes, total_s=1.0, gb=2.0, quant="Q4_K_M", **kwargs):
    """One row per test; `passes` is e.g. "110" for pass, pass, fail."""
    memory = int(gb * GB) if gb is not None else None
    return [
        row(name, f"t{i}", 1, p == "1", total_s, quant=quant, memory_bytes=memory, **kwargs)
        for i, p in enumerate(passes)
    ]


# --- best model within a limit ----------------------------------------------------------

SMALL = model("small", "100", 1, 2.0)
MEDIUM = model("medium", "110", 2, 5.0)
LARGE = model("large", "111", 9, 10.0)


@pytest.mark.parametrize(
    ("limit", "expected"),
    [(None, "large"), (10, "large"), (9.9, "medium"), (5, "medium"), (2, "small"), (1.9, None)],
)
def test_picks_the_most_accurate_model_that_fits(limit, expected):
    best = best_within(summarise(SMALL + MEDIUM + LARGE), limit)
    assert (best.model if best else None) == expected


@pytest.mark.parametrize(
    ("kind", "how"),
    [(1, "(its file size; the context needs more)"), (2, "(estimated from the model file)")],
)
def test_an_estimate_is_not_passed_off_as_a_measurement(kind, how):
    rows = model("solo", "1", gb=4.9, memory_estimated=kind)
    assert describe_best(summarise(rows)) == (
        f"Use solo. It passed 100% of its checks, takes 1.00 s per answer and uses about 4.9 GB "
        f"{how}."
    )


def test_a_tie_goes_to_the_faster_model():
    rows = model("slow", "110", 3) + model("quick", "110", 1) + model("mid", "110", 2)
    assert best_within(summarise(rows)).model == "quick"


def test_limit_uses_the_rounded_size_people_see():
    assert best_within(summarise(model("m", "1", gb=2.54)), 2.5).model == "m"


def test_never_picks_a_useless_model():
    rows = model("wrong", "000", gb=1)
    assert best_within(summarise(rows)) is None
    assert describe_best(summarise(rows)) == "No model to recommend: none passed a check."
    assert describe_best(summarise(rows), 8) == "No model to recommend: none passed a check."


def test_unmeasured_memory_only_matters_when_there_is_a_limit():
    summaries = summarise(model("wrong", "000", gb=1) + model("unmeasured", "111", gb=None))
    assert best_within(summaries).model == "unmeasured"
    assert describe_best(summaries).endswith("Its memory use wasn't measured.")
    assert best_within(summaries, 8) is None
    assert describe_best(summaries, 8).startswith("Can't tell which models fit")
    assert memory_steps(summaries) == []


def test_describe_best_when_nothing_fits_ignores_useless_models():
    summaries = summarise(MEDIUM + model("wrong", "000", gb=1))
    assert describe_best(summaries, 3) == (
        "Nothing useful fits in 3 GB. The smallest option needs 5.0 GB."
    )


def test_memory_steps_only_list_limits_where_the_answer_changes():
    worse_but_bigger = model("bad", "100", 3, 7.0)
    summaries = summarise(LARGE + worse_but_bigger + SMALL + MEDIUM)
    steps = memory_steps(summaries)
    assert [limit for limit, _ in steps] == [2.0, 5.0, 10.0]
    for limit, answer in steps:
        assert answer == describe_best(summaries, limit)


def test_names_a_faster_model_that_did_about_as_well():
    summaries = summarise(
        model("big", "1" * 39 + "0", 4, 8.0)
        + model("quick", "1" * 38 + "00", 1, 2.5)
        + model("poor", "1" * 10 + "0" * 30, 0.5, 2.0)
    )
    assert describe_best(summaries) == (
        "Use big. It passed 98% of its checks, takes 4.00 s per answer and uses 8.0 GB. Too close "
        "to call: quick (passed 95%, takes 1.00 s, uses 5.5 GB less) did about as well, so it's a "
        "good pick too."
    )


@pytest.mark.parametrize(
    ("total_s", "gb", "ending"),
    [
        (
            9,
            2.0,
            "6.0 GB less) did about as well, so it's a good pick if you're short on memory.",
        ),
        (
            1,
            9.0,
            "so it's a good pick if speed matters more than memory.",
        ),
        (1, None, "takes 1.00 s) did about as well, so it's a good pick too."),
    ],
)
def test_says_who_the_close_model_is_good_for(total_s, gb, ending):
    rows = model("best", "1" * 40, 4, 8.0) + model("other", "1" * 39 + "0", total_s, gb)
    assert describe_best(summarise(rows)).endswith(ending)


def test_a_big_gap_on_few_checks_is_called_uncertain():
    assert describe_best(summarise(LARGE + MEDIUM + SMALL)).endswith(
        " It's probably better than medium (passed 67%, takes 2.00 s, uses 5.0 GB less), but 3 "
        "checks can't prove it. Add more to be sure."
    )


def test_a_close_model_that_is_slower_and_bigger_is_not_mentioned():
    summaries = summarise(model("best", "111", 1, 2.0) + model("worse", "110", 2, 5.0))
    assert describe_best(summaries).endswith("uses 2.0 GB.")


# --- quant ladders ----------------------------------------------------------------------


def ladders(rows):
    return quant_ladders(summarise(rows))


def test_ladder_compares_each_quant_with_the_largest():
    rows = (
        model("m:8b-q8_0", "1110", 3, 8.0, "Q8_0")
        + model("m:8b-q4_K_M", "1001", 1, 5.0, "Q4_K_M")
        + model("m:8b-q5_K_M", "1110", 2, 6.0, "Q5_K_M")
    )
    (ladder,) = ladders(rows)
    assert ladder.name == "m:8b"
    q4, q5, q8 = ladder.rungs
    assert (q4.label, q4.solved, q4.checks) == ("Q4_K_M", 2, 4)
    assert (q4.lost, q4.gained) == (("t1", "t2"), ("t3",))
    assert q4.verdict == (
        "Compared with Q8_0, Q4_K_M uses 3.0 GB less memory, takes 1.00 s per answer instead of "
        "3.00 s, fails 2 checks that Q8_0 passes and passes 1 check that Q8_0 fails. "
        "That difference is small enough to be luck."
    )
    assert q5.verdict.endswith("and passes exactly the same checks.")
    assert q8.verdict is None


@pytest.mark.parametrize(
    ("small", "big", "big_quant"),
    [
        ("qwen3:8b", "qwen3:8b-q8_0", "Q8_0"),
        ("foo:latest", "foo:fp16", "F16"),
        ("hf.co/x/Y-GGUF:Q4_K_M", "hf.co/x/Y-GGUF:F16", "F16"),
        ("hf.co/x/Y-GGUF:UD-Q4_K_XL", "hf.co/x/Y-GGUF:BF16", "BF16"),
        ("a:7b-iq3_xs", "a:7b-q5_1", "Q5_1"),
    ],
)
def test_recognises_the_same_model_by_name(small, big, big_quant):
    (ladder,) = ladders(model(small, "1") + model(big, "1", quant=big_quant))
    assert [r.summary.model for r in ladder.rungs] == [small, big]


@pytest.mark.parametrize(
    "other",
    [
        pytest.param(model("b:8b-q8_0", "1", quant="Q8_0"), id="different-model"),
        pytest.param(model("a:4b-q8_0", "1", quant="Q8_0"), id="different-size"),
        pytest.param(model("a:8b", "1"), id="same-quant-twice"),
        pytest.param(model("a:8b-q8_0", "1", quant=None), id="unknown-quant"),
        pytest.param(
            model("a:8b-q8_0", "0", quant="Q8_0", error="out of memory"), id="never-answered"
        ),
    ],
)
def test_no_ladder_without_two_comparable_quants(other):
    assert ladders(model("a:8b-q4_K_M", "1") + other) == []


def test_solved_means_more_than_half_of_the_repeats():
    big = model("a-q8_0", "1", quant="Q8_0")
    small = [row("a-q4_0", "t0", i, i == 1, quant="Q4_0") for i in (1, 2)]
    (ladder,) = ladders(big + small)
    assert ladder.rungs[0].lost == ("t0",)


def test_tests_only_one_quant_ran_are_not_counted_as_lost():
    (ladder,) = ladders(model("a-q4_0", "1", quant="Q4_0") + model("a-q8_0", "111", quant="Q8_0"))
    assert ladder.rungs[0].lost == ()


def test_two_names_for_one_quant_use_full_names():
    rows = (
        model("a:8b", "1", gb=4)
        + model("a:8b-q4_K_M", "1", gb=5)
        + model("a:8b-q8_0", "1", quant="Q8_0")
    )
    (ladder,) = ladders(rows)
    assert [r.label for r in ladder.rungs] == ["a:8b", "a:8b-q4_K_M", "Q8_0"]


def test_ladder_names_the_check_a_smaller_quant_loses():
    def case(model, quant, ok):
        return row(model, "case", quant=quant, checks={"queue": ("x", True), "total": ("x", ok)})

    (ladder,) = ladders([case("m-q8_0", "Q8_0", True), case("m-q4_0", "Q4_0", False)])
    small, big = ladder.rungs
    assert small.lost == ("case: total",)
    assert (small.solved, big.solved, big.checks) == (1, 2, 2)
