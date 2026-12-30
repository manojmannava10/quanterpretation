"""Edge cases that need Python, not the CLI: the python_tests scorer, environment, DB contents."""

import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from quanterpretation import environment
from quanterpretation.config import PythonTestsCheck
from quanterpretation.scorers import score_output

what = sys.argv[1]


def alive(pid: int) -> bool:
    if os.name == "nt":
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}"], capture_output=True, text=True)
        return str(pid) in out.stdout
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def scorer() -> None:
    pidfile = Path(tempfile.gettempdir()) / "qt-grandchild.pid"
    pidfile.unlink(missing_ok=True)
    cases = {
        "pass": ("def f():\n    return 1\n", "assert f() == 1", 10),
        "fail-unicode": ("def f():\n    return 'é'\n", "assert f() == 'ü', 'wänted ü'", 10),
        "infinite-loop": ("while True:\n    pass\n", "assert True", 3),
        "grandchild": (
            "import subprocess, sys, time\n"
            "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])\n"
            f"open({str(pidfile)!r}, 'w').write(str(p.pid))\n"
            "while True:\n    time.sleep(0.1)\n",
            "assert True",
            3,
        ),
        "grandchild-finishes": (
            "import subprocess, sys\n"
            "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
            "def f():\n    return 2\n",
            "assert f() == 2",
            10,
        ),
        "early-exit": ("import sys\nsys.exit(0)\n", "assert False", 10),
        "tempfile-and-home": (
            "import tempfile, pathlib\nfd, p = tempfile.mkstemp()\nh = pathlib.Path.home()\n",
            "assert p",
            10,
        ),
        "traceback-path": ("def f():\n    raise ValueError('boom')\n", "f()", 10),
        "stdout-unicode": ("print('日本 🙂' * 1000)\n", "assert True", 10),
    }
    for name, (code, tests, timeout) in cases.items():
        start = time.perf_counter()
        r = score_output(
            f"```python\n{code}```",
            PythonTestsCheck(type="python_tests", tests=tests, timeout_s=timeout),
        )
        took = time.perf_counter() - start
        extra = ""
        if name == "grandchild" and pidfile.exists():
            pid = int(pidfile.read_text())
            time.sleep(1)
            extra = f" grandchild_pid={pid} grandchild_alive_after={alive(pid)}"
        home_leak = Path.home().name.lower() in r.detail.lower()
        print(
            f"CASE {name}: passed={r.passed} took={took:.1f}s home_leak={home_leak}{extra}\n"
            f"  detail={r.detail[-600:]!r}"
        )


def env() -> None:
    print(json.dumps(environment.capture(), indent=2))


def db(path: str) -> None:
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    for run in conn.execute("SELECT id, suite_name, backend, env_json FROM runs ORDER BY rowid"):
        print(f"RUN {run['id']} suite={run['suite_name']} backend={run['backend']}")
        print(f"  env={run['env_json']}")
        for r in conn.execute(
            "SELECT model, COUNT(*) n, SUM(passed) passed, SUM(error IS NOT NULL) errors, "
            "SUM(memory_bytes IS NULL) no_mem, AVG(memory_bytes) mem, AVG(ttft_s) ttft, "
            "AVG(tokens_per_s) tps, AVG(total_s) total, SUM(reused) reused, "
            "MIN(ttft_s) min_ttft, MIN(memory_estimated) est_min, MAX(memory_estimated) est_max, "
            "SUM(tokens_per_s IS NULL OR tokens_per_s = 0) zero_tps "
            "FROM results WHERE run_id = ? GROUP BY model",
            (run["id"],),
        ):
            print("  ", dict(r))
        for r in conn.execute(
            "SELECT model, test_id, error, substr(detail, 1, 300) detail FROM results "
            "WHERE run_id = ? AND (error IS NOT NULL OR detail LIKE 'scorer error%')",
            (run["id"],),
        ):
            print("   PROBLEM", dict(r))


{"scorer": scorer, "env": env, "db": lambda: db(sys.argv[2])}[what]()
