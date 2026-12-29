from __future__ import annotations

from quanterpretation.compare import compare_runs
from tests.test_metrics import row


def test_only_shared_tests_and_models_count():
    before = [row("m", "a", passed=False), row("m", "gone"), row("old", "a")]
    after = [row("m", "a"), row("m", "new", passed=False), row("new", "a")]
    result = compare_runs(before, after)
    (change,) = result.changes
    assert (change.before.pass_rate, change.after.pass_rate) == (0.0, 1.0)
    assert (change.now_passes, change.now_fails) == (("a",), ())
    assert result.shared_tests == ("a",)
    assert result.skipped_tests == ("gone", "new")
    assert result.skipped_models == ("old", "new")


def test_a_test_counts_as_solved_on_more_than_half_of_its_repeats():
    before = [row(repeat=i) for i in (1, 2, 3)]
    one_miss = [row(repeat=i, passed=i > 1) for i in (1, 2, 3)]
    two_misses = [row(repeat=i, passed=i > 2) for i in (1, 2, 3)]
    assert compare_runs(before, one_miss).changes[0].now_fails == ()
    assert compare_runs(before, two_misses).changes[0].now_fails == ("t",)


def test_nothing_in_common():
    assert compare_runs([row("m", "a")], [row("m", "b")]).changes == ()
    assert compare_runs([row("m")], [row("n")]).changes == ()


def test_names_the_check_that_changed():
    def case(total):
        return [row("m", "case", checks={"queue": ("x", True), "total": ("x", total)})]

    (change,) = compare_runs(case(True), case(False)).changes
    assert change.now_fails == ("case: total",)
    assert (change.before.pass_rate, change.after.pass_rate) == (1.0, 0.5)
