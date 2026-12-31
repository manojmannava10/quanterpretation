from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

import pytest

from quanterpretation.config import ExactCheck, JsonSchemaCheck, PythonTestsCheck, RegexCheck
from quanterpretation.scorers import SCORERS, score_output
from quanterpretation.scorers.exact import normalize_text
from quanterpretation.scorers.extract import python_code


def exact(expected, normalize=False) -> ExactCheck:
    return ExactCheck(type="exact", expected=expected, normalize=normalize)


def regex(pattern, flags=None) -> RegexCheck:
    return RegexCheck(type="regex", pattern=pattern, flags=flags or [])


# --- exact ----------------------------------------------------------------------------


def test_exact_match_without_normalisation_is_strict():
    assert score_output("Canberra", exact("Canberra")).passed
    assert not score_output("Canberra\n", exact("Canberra")).passed
    assert not score_output("canberra", exact("Canberra")).passed


@pytest.mark.parametrize("output", ["Canberra", "  canberra.  ", "CANBERRA!", "Canberra.\n"])
def test_exact_with_normalisation(output):
    result = score_output(output, exact("Canberra", normalize=True))
    assert result.passed
    assert result.score == 1.0


def test_exact_normalisation_does_not_accept_extra_words():
    result = score_output("The capital is Canberra.", exact("Canberra", normalize=True))
    assert not result.passed
    assert result.score == 0.0


def test_exact_list_of_accepted_answers():
    check = exact(["7", "seven"], normalize=True)
    assert score_output("Seven.", check).passed
    assert score_output("7", check).passed
    assert not score_output("eight", check).passed


def test_exact_failure_detail_shows_expected_and_actual():
    detail = score_output("Sydney", exact(["Canberra", "ACT"])).detail
    assert "'Canberra' or 'ACT'" in detail
    assert "'Sydney'" in detail


def test_exact_failure_detail_truncates_long_output():
    detail = score_output("x" * 1000, exact("y")).detail
    assert len(detail) < 300
    assert detail.endswith("...'")


def test_normalize_text():
    assert normalize_text("  Hello World!?  ") == "hello world"
    assert normalize_text("3.14") == "3.14"  # only trailing punctuation goes


# --- regex ----------------------------------------------------------------------------


def test_regex_search_matches_anywhere():
    result = score_output("The total is $194.40 today", regex(r"\$?194\.40"))
    assert result.passed
    assert "194.40" in result.detail


def test_regex_anchored_pattern():
    check = regex(r"^\s*\$?194\.40\s*$")
    assert score_output(" 194.40\n", check).passed
    assert not score_output("Total: 194.40", check).passed


def test_regex_flags():
    assert score_output("ANSWER: yes", regex("answer", ["IGNORECASE"])).passed
    assert not score_output("ANSWER: yes", regex("answer")).passed
    assert score_output("a\nb", regex("^b$", ["m"])).passed


def test_regex_failure_detail():
    detail = score_output("nope", regex(r"\d+")).detail
    assert r"'\\d+'" in detail
    assert "'nope'" in detail


# --- crash safety ---------------------------------------------------------------------


def test_scorer_exceptions_become_failures(monkeypatch):
    class Exploding:
        def score(self, output, check):
            raise RuntimeError("boom")

    monkeypatch.setitem(SCORERS, "exact", Exploding())
    result = score_output("anything", exact("x"))
    assert not result.passed
    assert result.score == 0.0
    assert "RuntimeError: boom" in result.detail


# --- json_schema ----------------------------------------------------------------------

PERSON = {
    "type": "object",
    "required": ["name", "age"],
    "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
}
ANA = '{"name": "Ana", "age": 31}'


def schema(extract=True, spec=PERSON) -> JsonSchemaCheck:
    return JsonSchemaCheck(type="json_schema", extract=extract, schema=spec)


@pytest.mark.parametrize(
    "output",
    [
        ANA,
        f"```json\n{ANA}\n```",
        f"```\n{ANA}\n```",
        f"Sure! Here you go:\n\n```json\n{ANA}\n```\nAnything else?",
        f"Here is the JSON: {ANA} as you asked.",
        f"As {{requested}} [1]: {ANA}",
    ],
)
def test_json_is_found_wherever_the_model_put_it(output):
    result = score_output(output, schema())
    assert result.passed, result.detail


def test_json_without_extract_must_be_the_whole_answer():
    assert score_output(f"  {ANA}\n", schema(extract=False)).passed
    assert not score_output(f"```json\n{ANA}\n```", schema(extract=False)).passed


def test_json_schema_mismatch_says_where():
    detail = score_output('{"name": "Ana", "age": "31"}', schema()).detail
    assert "$.age" in detail
    assert "integer" in detail


@pytest.mark.parametrize("output", ["Ana is 31", '{"name": "Ana", "age": ', "", '{"age": NaN}'])
def test_invalid_json_fails_with_a_reason(output):
    result = score_output(output, schema())
    assert not result.passed
    assert "not valid JSON" in result.detail


def test_json_array_schema_picks_the_array():
    check = schema(spec={"type": "array", "items": {"type": "integer"}})
    assert score_output("For {x}, the answer is [1, 2]", check).passed


# --- python_tests ---------------------------------------------------------------------


def pytests(tests, timeout_s=10.0) -> PythonTestsCheck:
    return PythonTestsCheck(type="python_tests", tests=tests, timeout_s=timeout_s)


DOUBLE = "def double(n):\n    return n * 2\n"


@pytest.mark.parametrize(
    "output",
    [
        DOUBLE,
        f"```python\n{DOUBLE}```",
        f"Here's the function:\n```py\n{DOUBLE}```\nExample:\n```python\ndouble('x' * oops)\n```",
        f"```bash\npip install nothing\n```\n```python\n{DOUBLE}```",
        f"```python\n{DOUBLE}",  # closing fence missing
        f"```python\n{DOUBLE}\nif __name__ == '__main__':\n    raise SystemExit(input())\n```",
    ],
)
def test_python_code_is_found_and_run(output):
    result = score_output(output, pytests("assert double(4) == 8"))
    assert result.passed, result.detail


def test_failed_assert_shows_the_line_but_not_the_temp_folder():
    result = score_output(DOUBLE, pytests("assert double(1) == 2\nassert double(2) == 5"))
    assert not result.passed
    assert "assert double(2) == 5" in result.detail
    assert "AssertionError" in result.detail
    assert "/quanterpretation-" not in result.detail


def test_syntax_error_in_the_answer_fails_with_the_reason():
    result = score_output("def double(n) return n", pytests("assert True"))
    assert not result.passed
    assert "SyntaxError" in result.detail


@pytest.mark.parametrize("trick", ["import sys; sys.exit(0)", "import os; os._exit(0)"])
def test_exiting_early_is_not_a_pass(trick):
    result = score_output(f"{DOUBLE}\n{trick}", pytests("assert double(1) == 999"))
    assert not result.passed


def test_endless_loop_is_stopped():
    result = score_output("while True:\n    pass", pytests("assert True", timeout_s=0.5))
    assert not result.passed
    assert "didn't finish within 0.5s" in result.detail


SLEEPER = (
    "import subprocess, sys\n"
    "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
)


def test_background_process_holding_the_pipe_does_not_hang_the_run():
    start = time.monotonic()
    result = score_output(f"{SLEEPER}{DOUBLE}", pytests("assert double(2) == 4", timeout_s=5))
    assert result.passed, result.detail  # not "didn't finish": the code itself was done
    assert time.monotonic() - start < 4


def test_timeout_stops_processes_the_code_started(tmp_path):
    pid_file = tmp_path / "pid"
    code = (
        "import subprocess, sys, time\n"
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        f"open({str(pid_file)!r}, 'w').write(str(p.pid))\n"
        "while True:\n    time.sleep(0.1)\n"
    )
    start = time.monotonic()
    result = score_output(code, pytests("assert True", timeout_s=1))
    assert "didn't finish within 1s" in result.detail
    assert time.monotonic() - start < 10
    assert not _running(int(pid_file.read_text()))


def _running(pid: int) -> bool:
    if os.name == "nt":
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}"], capture_output=True, text=True)
        return str(pid) in out.stdout
    time.sleep(0.2)  # let the kill land
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # A killed child of a finished parent can linger as a zombie until it's reaped.
    status = Path(f"/proc/{pid}/status")
    return not (status.exists() and "zombie" in status.read_text())


def test_errors_do_not_give_away_the_home_folder():
    code = "import pathlib\nraise ValueError(pathlib.Path.home() / 'notes.txt')"
    detail = score_output(code, pytests("pass")).detail
    assert "notes.txt" in detail and "~" in detail
    assert str(Path.home()) not in detail


def test_model_code_cannot_see_our_environment_variables(monkeypatch):
    monkeypatch.setenv("MY_API_KEY", "secret")
    result = score_output("import os", pytests("assert 'MY_API_KEY' not in os.environ"))
    assert result.passed, result.detail


def test_empty_answer_has_no_code():
    assert "no code" in score_output("  \n", pytests("assert True")).detail


def test_functions_split_over_two_blocks_are_joined():
    first, second = "def a():\n    return 1", "def b():\n    return a() + 1"
    example = "print(a())"
    text = "\n".join(f"```python\n{code}\n```\nand" for code in (first, second, example))
    code = python_code(text)
    assert first in code and second in code and example not in code
    # A second attempt at the same function doesn't replace the first.
    again = "def a():\n    return 2"
    assert again not in python_code(f"```\n{first}\n```\nor\n```\n{again}\n```")
    assert "B = 2" in python_code("```\nA = 1\n```\n```\nB = 2\n```")


def test_code_can_print_unicode_and_find_its_home_and_temp_folders():
    code = (
        "import pathlib, tempfile\n"
        "print('日本 🙂 café')\n"
        "HOME = pathlib.Path.home()\n"
        "TMP = tempfile.mkdtemp()\n"
    )
    result = score_output(code, pytests("assert HOME.name and TMP"))
    assert result.passed, result.detail


def test_unicode_in_an_error_survives():
    result = score_output("def f():\n    return 'é'", pytests("assert f() == 'ü', 'wänted ü'"))
    assert "wänted ü" in result.detail
