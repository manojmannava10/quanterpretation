from __future__ import annotations

import sqlite3

from quanterpretation.store import SCHEMA, Store
from tests.test_metrics import row


def test_opens_a_database_from_before_the_new_columns(tmp_path):
    path = tmp_path / "old.db"
    old = sqlite3.connect(path)
    old.executescript(SCHEMA)
    old.execute(
        "INSERT INTO results (run_id, model, test_id, category, repeat, passed, score) "
        "VALUES ('r', 'm', 't', 'c', 1, 1, 1.0)"
    )
    old.commit()
    old.close()

    for _ in range(2):  # the second open must not try to add the columns again
        with Store(path) as store:
            (kept,) = store.results("r")
            assert (kept.model, kept.passed, kept.reused) == ("m", True, False)
            assert kept.settings_hash is None
            store_row = row()
            store_row.run_id = "new"
            store.add_result(store_row)


def test_find_reusable_needs_an_exact_match(tmp_path):
    with Store(tmp_path / "r.db") as store:
        store.add_result(row(settings_hash="h", output="saved"))
        store.add_result(row(settings_hash="bad", error="boom"))
        assert store.find_reusable("m", "t", 1, "h").output == "saved"
        assert store.find_reusable("m", "t", 2, "h") is None
        assert store.find_reusable("m", "other", 1, "h") is None
        assert store.find_reusable("other", "t", 1, "h") is None
        assert store.find_reusable("m", "t", 1, "other") is None
        assert store.find_reusable("m", "t", 1, "bad") is None  # errors are always retried


def test_latest_run_skips_runs_without_results(tmp_path):
    def new_run(store: Store) -> str:
        return store.create_run(suite_name="s", suite_hash="h", backend="b", env={}, settings={})

    with Store(tmp_path / "r.db") as store:
        assert store.latest_run_id() is None
        for _ in range(2):  # both start in the same second, so the later insert has to win
            newest = new_run(store)
            store.add_result(row(run_id=newest))
        new_run(store)  # crashed before saving anything
        assert store.latest_run_id() == newest


def test_hand_marks_overlay_the_saved_verdict_and_can_be_undone(tmp_path):
    with Store(tmp_path / "r.db") as store:
        wrong = row(run_id="a", passed=False, output="42.", detail="expected 42", settings_hash="h")
        store.add_result(wrong)
        store.set_mark(wrong, wrong.checks[0], correct=True)
        store.set_mark(wrong, wrong.checks[0], correct=True)  # twice is harmless
        (marked,) = store.results("a")
        assert (marked.passed, marked.score, marked.by_hand) == (True, 1.0, True)
        assert marked.detail == "marked correct by hand. The check said: expected 42"
        # The check's own verdict is what's stored and what later runs copy.
        assert store.find_reusable("m", "t", 1, "h") == wrong

        store.set_mark(marked, marked.checks[0], correct=False)
        assert store.results("a") == [wrong]


def test_a_hand_mark_only_counts_for_the_same_answer_and_settings(tmp_path):
    base = {"passed": False, "output": "42.", "settings_hash": "h"}
    with Store(tmp_path / "r.db") as store:
        first = row(run_id="a", **base)
        store.set_mark(first, first.checks[0], correct=True)
        for change in (
            {},  # reused in another run
            {"repeat": 2},
            {"output": "43"},
            {"settings_hash": "new prompt"},
            {"test_id": "other"},
            {"error": "timeout"},
        ):
            store.add_result(row(**{"run_id": "b", **base, **change}))
        assert [r.passed for r in store.results("b")] == [True, True, False, False, False, False]


def test_hand_marks_without_a_settings_hash_stay_in_their_run(tmp_path):
    with Store(tmp_path / "r.db") as store:
        old = row(run_id="a", passed=False, output="x")
        store.add_result(old)
        store.add_result(row(run_id="b", passed=False, output="x"))
        store.set_mark(old, old.checks[0], correct=True)
        assert store.results("a")[0].passed and not store.results("b")[0].passed


def test_marking_one_of_several_checks(tmp_path):
    note = " [answer cut off at max_tokens=5]"
    checks = {"total": ("math", False), "tone": ("writing", False), "name": ("math", True)}
    with Store(tmp_path / "r.db") as store:
        saved = row(run_id="a", checks=checks, detail="1 of 3 checks passed" + note)
        store.add_result(saved)
        store.set_mark(saved, saved.checks[0], correct=True)
        (partly,) = store.results("a")
        assert [c.by_hand for c in partly.checks] == [True, False, False]
        assert partly.detail == "2 of 3 checks passed. Failed: tone" + note
        assert (partly.passed, partly.score, partly.cut_off) == (False, 2 / 3, True)

        store.set_mark(saved, saved.checks[1], correct=True)
        (fully,) = store.results("a")
        assert (fully.passed, fully.score, fully.cut_off) == (True, 1.0, False)


def test_a_marked_answer_no_longer_counts_as_cut_off(tmp_path):
    with Store(tmp_path / "r.db") as store:
        cut = row(run_id="a", passed=False, detail="no match [answer cut off at max_tokens=5]")
        store.add_result(cut)
        assert store.results("a")[0].cut_off
        store.set_mark(cut, cut.checks[0], correct=True)
        assert not store.results("a")[0].cut_off
