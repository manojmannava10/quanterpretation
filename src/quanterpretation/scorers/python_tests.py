"""`python_tests` scorer: run the model's code, then the suite's asserts, in a subprocess.

NOT A SECURITY SANDBOX. This runs model-written code as the current user. The temp folder,
`python -I`, stripped environment and timeout guard against accidents, not against malice.
"""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

from quanterpretation.config import PythonTestsCheck
from quanterpretation.scorers.base import ScoreResult
from quanterpretation.scorers.extract import python_code

_MAX_DETAIL = 1500

# The code runs as a module, so `if __name__ == "__main__"` examples don't fire. The marker
# file is written last: exit code 0 alone could just mean the code called sys.exit() early.
_HARNESS = """\
import sys, types
from pathlib import Path
here = Path(__file__).parent
module = types.ModuleType("solution")
sys.modules["solution"] = module
for name in ("solution.py", "tests.py"):
    path = here / name
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), module.__dict__)
(here / "finished").touch()
"""


class PythonTestsScorer:
    def score(self, output: str, check: PythonTestsCheck) -> ScoreResult:
        code = python_code(output)
        if not code.strip():
            return ScoreResult(False, 0.0, "the answer contains no code")
        with tempfile.TemporaryDirectory(prefix="quanterpretation-") as tmp:
            folder = Path(tmp).resolve()
            (folder / "solution.py").write_text(code, encoding="utf-8")
            (folder / "tests.py").write_text(check.tests, encoding="utf-8")
            (folder / "harness.py").write_text(_HARNESS, encoding="utf-8")
            exit_code, stderr = _run(folder, check.timeout_s)
            finished = (folder / "finished").exists()
        if exit_code is None:
            return ScoreResult(False, 0.0, f"code didn't finish within {check.timeout_s:g}s")
        if exit_code == 0 and finished:
            return ScoreResult(True, 1.0, "all asserts passed")
        if exit_code == 0:
            return ScoreResult(False, 0.0, "the code exited before the tests finished")
        message = _hide_home(stderr.replace(f"{folder}{os.sep}", "")).strip()
        return ScoreResult(False, 0.0, message[-_MAX_DETAIL:] or f"exit code {exit_code}")


def _hide_home(text: str) -> str:
    """Tracebacks can name files in the home folder, and with them the user. Reports get shared."""
    home = str(Path.home())
    for path in (home, home.replace("\\", "\\\\")):  # Windows paths are escaped in some messages
        text = text.replace(path, "~")
    return text


def _run(folder: Path, timeout_s: float) -> tuple[int | None, str]:
    """Return (exit code, stderr). The exit code is None if it timed out."""
    # Don't hand API keys and other secrets in our environment to model-written code.
    env = {k: v for k in ("PATH", "SYSTEMROOT", "LANG") if (v := os.environ.get(k))}
    proc = subprocess.Popen(
        [sys.executable, "-I", "-B", str(folder / "harness.py")],
        cwd=folder,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
        start_new_session=True,  # its own process group, so a timeout kills children too
    )
    try:
        _, stderr = proc.communicate(timeout=timeout_s)
        return proc.returncode, stderr
    except subprocess.TimeoutExpired:
        return None, ""
    finally:
        _kill_group(proc)


def _kill_group(proc: subprocess.Popen[str]) -> None:
    """Kill anything still running, including processes the code started in the background."""
    if os.name == "posix":
        with contextlib.suppress(ProcessLookupError, PermissionError):  # already gone
            os.killpg(proc.pid, signal.SIGKILL)
    elif proc.poll() is None:
        proc.kill()
    proc.wait()
    if proc.stderr:
        proc.stderr.close()
