"""SQLite storage. Every result is committed as soon as it arrives, so a crashed run keeps
its partial data."""

from __future__ import annotations

import json
import re
import sqlite3
import uuid
from dataclasses import asdict, dataclass, fields
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Any

DEFAULT_DB = Path("quanterpretation.db")


class StoreError(RuntimeError):
    """The database can't be opened. The message says how to fix it."""


SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    started_at TEXT NOT NULL,
    suite_name TEXT NOT NULL,
    suite_hash TEXT NOT NULL,
    backend TEXT NOT NULL,
    env_json TEXT NOT NULL,
    settings_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS results (
    id INTEGER PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(id),
    model TEXT NOT NULL,
    quant TEXT,
    param_size TEXT,
    test_id TEXT NOT NULL,
    category TEXT,
    repeat INTEGER NOT NULL,
    passed INTEGER NOT NULL,
    score REAL NOT NULL,
    detail TEXT,
    scorer TEXT,
    output TEXT,
    prompt_tokens INTEGER,
    output_tokens INTEGER,
    ttft_s REAL,
    total_s REAL,
    tokens_per_s REAL,
    memory_bytes INTEGER,
    error TEXT
);
CREATE INDEX IF NOT EXISTS idx_results_run ON results(run_id);
"""

# Added after the first release. Older databases get them on open, so no results are lost.
_ADDED_RESULT_COLUMNS = {
    "cached_prompt_tokens": "INTEGER",
    "load_s": "REAL",
    "settings_hash": "TEXT",
    "reused": "INTEGER NOT NULL DEFAULT 0",
    "verdict_key": "TEXT",
    "checks_json": "TEXT",
    "thinking_s": "REAL",
    "memory_estimated": "INTEGER NOT NULL DEFAULT 0",
    "memory_gpu_bytes": "INTEGER",
}
_ADDED_INDEXES = (
    "CREATE INDEX IF NOT EXISTS idx_results_reuse ON results(settings_hash, test_id)",
    "CREATE INDEX IF NOT EXISTS idx_results_verdict ON results(verdict_key)",
)


@dataclass(frozen=True)
class CheckResult:
    """The verdict on one check. Pass rates and skills count these."""

    name: str | None  # None if it's the test's only check
    category: str
    scorer: str
    passed: bool
    detail: str


@dataclass
class ResultRow:
    run_id: str
    model: str
    quant: str | None
    param_size: str | None
    test_id: str
    category: str
    repeat: int
    passed: bool
    score: float
    detail: str
    scorer: str
    output: str | None
    prompt_tokens: int | None
    output_tokens: int | None
    ttft_s: float | None
    total_s: float | None
    tokens_per_s: float | None
    memory_bytes: int | None
    error: str | None
    cached_prompt_tokens: int | None = None  # prompt tokens the backend already remembered
    load_s: float | None = None  # model load time measured in the warm-up before this result
    settings_hash: str | None = None  # everything that affects the output or its timing
    reused: bool = False  # copied from an earlier run instead of generated in this one
    verdict_key: str | None = None  # llm_judge only: what was judged, by which model
    checks_json: str | None = None  # tests with several checks: the verdict on each
    thinking_s: float | None = None  # how long it thought before answering; None if it didn't
    memory_estimated: int = 0  # 0: measured, 1: the model file's size, 2: estimated from the file
    memory_gpu_bytes: int | None = None  # how much of memory_bytes was in GPU memory, if known

    @property
    def checks(self) -> list[CheckResult]:
        if self.checks_json:
            return [CheckResult(**c) for c in json.loads(self.checks_json)]
        return [CheckResult(None, self.category, self.scorer, self.passed, self.detail)]

    @property
    def cut_off(self) -> bool:
        """Failed after hitting max_tokens. The runner notes that at the end of `detail`."""
        return bool(re.search(r" \[[^\]]* at max_tokens=\d+\]$", self.detail or ""))

    def label(self, check: CheckResult) -> str:
        """How reports name one check, e.g. "refund-case: total"."""
        return f"{self.test_id}: {check.name}" if check.name else self.test_id


_RESULT_COLUMNS = [f.name for f in fields(ResultRow)]


def _to_row(record: sqlite3.Row) -> ResultRow:
    values = dict(record)
    values["passed"] = bool(values["passed"])
    values["reused"] = bool(values["reused"])
    return ResultRow(**values)


class Store:
    def __init__(self, path: Path = DEFAULT_DB) -> None:
        self.path = path
        try:
            self.conn = sqlite3.connect(path)
            self.conn.executescript(SCHEMA)
            self._add_missing_columns()
        except sqlite3.Error as e:
            raise StoreError(
                f"Can't open results database {path}: {e}. Check the folder exists and is "
                "writable, or pass a different --db path."
            ) from e
        self.conn.row_factory = sqlite3.Row

    def _add_missing_columns(self) -> None:
        present = {row[1] for row in self.conn.execute("PRAGMA table_info(results)")}
        for name, sql_type in _ADDED_RESULT_COLUMNS.items():
            if name not in present:
                self.conn.execute(f"ALTER TABLE results ADD COLUMN {name} {sql_type}")
        for index in _ADDED_INDEXES:
            self.conn.execute(index)
        self.conn.commit()

    def create_run(
        self,
        *,
        suite_name: str,
        suite_hash: str,
        backend: str,
        env: dict[str, Any],
        settings: dict[str, Any],
    ) -> str:
        now = datetime.now(UTC)
        run_id = f"{now:%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
        self.conn.execute(
            "INSERT INTO runs (id, started_at, suite_name, suite_hash, backend, env_json, "
            "settings_json) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                run_id,
                now.isoformat(timespec="seconds"),
                suite_name,
                suite_hash,
                backend,
                json.dumps(env, sort_keys=True),
                json.dumps(settings, sort_keys=True),
            ),
        )
        self.conn.commit()
        return run_id

    def add_result(self, row: ResultRow) -> int:
        """Save a result and return its id."""
        cols = ", ".join(_RESULT_COLUMNS)
        params = ", ".join(f":{c}" for c in _RESULT_COLUMNS)
        values = asdict(row)
        values["passed"] = int(row.passed)
        values["reused"] = int(row.reused)
        cur = self.conn.execute(f"INSERT INTO results ({cols}) VALUES ({params})", values)
        self.conn.commit()
        return int(cur.lastrowid or 0)

    def set_verdict(self, result_id: int, row: ResultRow) -> None:
        """Fill in a saved answer's score, once the judge model has seen it."""
        self.conn.execute(
            "UPDATE results SET passed = ?, score = ?, detail = ?, verdict_key = ? WHERE id = ?",
            (int(row.passed), row.score, row.detail, row.verdict_key, result_id),
        )
        self.conn.commit()

    def find_verdict(self, verdict_key: str) -> tuple[bool, float, str] | None:
        """(passed, score, detail) from the last time exactly this was judged."""
        record = self.conn.execute(
            "SELECT passed, score, detail FROM results WHERE verdict_key = ? "
            "ORDER BY id DESC LIMIT 1",
            (verdict_key,),
        ).fetchone()
        return (bool(record[0]), record[1], record[2]) if record else None

    def results(self, run_id: str) -> list[ResultRow]:
        cur = self.conn.execute(
            f"SELECT {', '.join(_RESULT_COLUMNS)} FROM results WHERE run_id = ? ORDER BY id",
            (run_id,),
        )
        return [_to_row(r) for r in cur.fetchall()]

    def find_reusable(
        self, model: str, test_id: str, repeat: int, settings_hash: str
    ) -> ResultRow | None:
        """The newest successful result for exactly this generation, from any run."""
        record = self.conn.execute(
            f"SELECT {', '.join(_RESULT_COLUMNS)} FROM results WHERE settings_hash = ? "
            "AND test_id = ? AND model = ? AND repeat = ? AND error IS NULL "
            "ORDER BY id DESC LIMIT 1",
            (settings_hash, test_id, model, repeat),
        ).fetchone()
        return _to_row(record) if record else None

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        row = self.conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        return dict(row) if row else None

    def latest_run_id(self) -> str | None:
        """The newest run that has results. Skips runs that stopped before saving any."""
        newest = self.recent_runs(1)
        return newest[0]["id"] if newest else None

    def recent_runs(self, limit: int = 5) -> list[dict[str, Any]]:
        """The newest runs that have results, newest first."""
        cur = self.conn.execute(
            "SELECT * FROM runs WHERE EXISTS (SELECT 1 FROM results WHERE run_id = runs.id) "
            "ORDER BY started_at DESC, rowid DESC LIMIT ?",
            (limit,),
        )
        return [dict(row) for row in cur.fetchall()]

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> Store:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
