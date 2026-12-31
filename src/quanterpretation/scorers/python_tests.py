"""`python_tests` scorer: run the model's code, then the suite's asserts, in a subprocess.

NOT A SECURITY SANDBOX. This runs model-written code as the current user. The temp folder,
`python -I`, stripped environment and timeout guard against accidents, not against malice.
"""

from __future__ import annotations

import contextlib
import ctypes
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
        with tempfile.TemporaryDirectory(
            prefix="quanterpretation-", ignore_cleanup_errors=True
        ) as tmp:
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
    """Return (exit code, stderr). The exit code is None if it timed out.

    stderr goes to a file, not a pipe: a background process the code started would keep a pipe
    open, and reading it would wait for that process instead of the code.
    """
    # Don't hand API keys and other secrets in our environment to model-written code.
    # Windows needs USERPROFILE for the home folder and TEMP/TMP for its temp folder.
    keep = ("PATH", "SYSTEMROOT", "LANG", "USERPROFILE", "TEMP", "TMP")
    env = {k: v for k in keep if (v := os.environ.get(k))}
    stderr_path = folder.parent / f"{folder.name}-stderr"
    with stderr_path.open("wb") as stderr:
        proc = subprocess.Popen(
            # -X utf8: print() and open() use UTF-8, as on Linux and macOS. On Windows non-ASCII
            # output would fail otherwise. (-I ignores PYTHONUTF8, so it's an option.)
            [sys.executable, "-I", "-B", "-X", "utf8", str(folder / "harness.py")],
            cwd=folder,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=stderr,
            start_new_session=True,  # its own process group, so we can stop its children too
        )
        job = _windows_job(proc)
        try:
            exit_code: int | None = proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            exit_code = None
        finally:
            _kill_all(proc, job)
    try:
        text = stderr_path.read_bytes().decode("utf-8", "replace")  # -X utf8
    finally:
        with contextlib.suppress(OSError):  # a process we couldn't stop may still hold it
            stderr_path.unlink(missing_ok=True)
    return exit_code, text if exit_code is not None else ""


def _windows_job(proc: subprocess.Popen[bytes]) -> int | None:
    """Put the process in a Windows job, so every process it starts can be stopped with it.

    Windows has no process groups. None if this isn't Windows or the job can't be made.
    """
    if os.name != "nt":
        return None
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
    kernel32.CreateJobObjectW.restype = ctypes.c_void_p
    kernel32.AssignProcessToJobObject.argtypes = (ctypes.c_void_p, ctypes.c_void_p)
    job = kernel32.CreateJobObjectW(None, None)
    if not job:
        return None
    if not kernel32.AssignProcessToJobObject(job, int(proc._handle)):  # type: ignore[attr-defined]
        _close_handle(job)
        return None
    return int(job)


def _close_handle(handle: int) -> None:
    kernel32 = ctypes.WinDLL("kernel32")  # type: ignore[attr-defined]
    kernel32.CloseHandle.argtypes = (ctypes.c_void_p,)
    kernel32.CloseHandle(handle)


def _kill_all(proc: subprocess.Popen[bytes], job: int | None) -> None:
    """Stop the code and anything it started, including background processes."""
    if job is not None:
        kernel32 = ctypes.WinDLL("kernel32")  # type: ignore[attr-defined]
        kernel32.TerminateJobObject.argtypes = (ctypes.c_void_p, ctypes.c_uint)
        kernel32.TerminateJobObject(job, 1)
        _close_handle(job)
    elif os.name == "posix":
        with contextlib.suppress(ProcessLookupError, PermissionError):  # already gone
            os.killpg(proc.pid, signal.SIGKILL)
    if proc.poll() is None:
        proc.kill()
    proc.wait()
