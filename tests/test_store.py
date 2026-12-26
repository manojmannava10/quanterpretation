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
