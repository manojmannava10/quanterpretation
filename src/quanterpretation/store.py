"""SQLite storage. Every result is committed as soon as it arrives, so a crashed run keeps
its partial data."""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import asdict, dataclass, fields
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Any

DEFAULT_DB = Path("quanterpretation.db")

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


_RESULT_COLUMNS = [f.name for f in fields(ResultRow)]


class Store:
    def __init__(self, path: Path = DEFAULT_DB) -> None:
        self.path = path
        try:
            self.conn = sqlite3.connect(path)
            self.conn.executescript(SCHEMA)
        except sqlite3.Error as e:
            raise RuntimeError(
                f"Can't open results database {path}: {e}. Check the folder exists and is "
                "writable, or pass a different --db path."
            ) from e
        self.conn.row_factory = sqlite3.Row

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

    def add_result(self, row: ResultRow) -> None:
        cols = ", ".join(_RESULT_COLUMNS)
        params = ", ".join(f":{c}" for c in _RESULT_COLUMNS)
        values = asdict(row)
        values["passed"] = int(row.passed)
        self.conn.execute(f"INSERT INTO results ({cols}) VALUES ({params})", values)
        self.conn.commit()

    def results(self, run_id: str) -> list[ResultRow]:
        cur = self.conn.execute(
            f"SELECT {', '.join(_RESULT_COLUMNS)} FROM results WHERE run_id = ? ORDER BY id",
            (run_id,),
        )
        rows = []
        for r in cur.fetchall():
            values = dict(r)
            values["passed"] = bool(values["passed"])
            rows.append(ResultRow(**values))
        return rows

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        row = self.conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        return dict(row) if row else None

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
