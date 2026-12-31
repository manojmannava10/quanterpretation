from __future__ import annotations

import io
import json
import re

import httpx
import pytest
from rich.console import Console
from typer.testing import CliRunner

from quanterpretation import cli
from quanterpretation.cli import app
from quanterpretation.metrics import summarise
from quanterpretation.store import Store
from tests.conftest import OLLAMA, SIMPLE_SUITE, chat_stream
from tests.test_llamacpp_backend import FINAL, event, model_list, stream
from tests.test_metrics import row

runner = CliRunner()


@pytest.fixture(autouse=True)
def wide_console(monkeypatch):
    """CliRunner's 80-column terminal makes rich wrap table cells; widen it."""
    monkeypatch.setattr(cli.console, "width", 200)
    monkeypatch.setattr(cli.err_console, "width", 200)


def one_line(output: str) -> str:
    """Messages that name long paths (macOS temp folders) wrap even in a wide terminal."""
    return " ".join(output.split())


def test_models_lists_installed(fake_ollama):
    result = runner.invoke(app, ["models"])
    assert result.exit_code == 0, result.output
    assert "tiny:q4" in result.output
    assert "Q8_0" in result.output


def test_models_when_ollama_down(respx_mock):
    respx_mock.get(f"{OLLAMA}/api/tags").mock(side_effect=httpx.ConnectError("refused"))
    result = runner.invoke(app, ["models"])
    assert result.exit_code == 1
    assert "ollama serve" in result.output


def test_run_end_to_end(fake_ollama, write_suite, tmp_path):
    fake_ollama.answer = lambda model, prompt: "Canberra" if "Australia" in prompt else "194.40"
    db = tmp_path / "r.db"
    result = runner.invoke(app, ["run", str(write_suite(SIMPLE_SUITE)), "--all", "--db", str(db)])
    assert result.exit_code == 0, result.output
    assert "Summary" in result.output
    assert "100%" in result.output, result.output
    assert "★" in result.output

    with Store(db) as store:
        (run_id,) = store.conn.execute("SELECT id FROM runs").fetchone()
        assert len(store.results(run_id)) == 6


def test_no_think_turns_thinking_off_and_says_when_a_model_ignores_it(
    fake_ollama, respx_mock, write_suite, tmp_path
):
    def chat(request: httpx.Request) -> httpx.Response:
        fake_ollama.calls.append(("chat", json.loads(request.content)))
        thinking = json.dumps({"message": {"thinking": "hmm"}, "done": False})
        return httpx.Response(200, text=thinking + "\n" + chat_stream("Canberra").text)

    respx_mock.post(f"{OLLAMA}/api/chat").mock(side_effect=chat)
    path, db = str(write_suite(SIMPLE_SUITE)), str(tmp_path / "r.db")
    result = runner.invoke(app, ["run", path, "--models", "tiny:q4", "--db", db, "--no-think"])
    assert result.exit_code == 0, result.output
    assert {b.get("think") for kind, b in fake_ollama.calls if kind == "chat"} == {False}
    assert "Kept thinking: tiny:q4 thought before 3 answers" in result.output
    with Store(db) as store:
        (settings,) = store.conn.execute("SELECT settings_json FROM runs").fetchone()
    assert json.loads(settings)["defaults"]["think"] is False

    normal = runner.invoke(app, ["run", path, "--models", "tiny:q4", "--db", db])
    assert "Kept thinking" not in normal.output  # thinking wasn't turned off


def test_run_accepts_name_without_latest_tag(respx_mock, write_suite, tmp_path):
    respx_mock.get(f"{OLLAMA}/api/tags").respond(json={"models": [{"name": "foo:latest"}]})
    respx_mock.post(f"{OLLAMA}/api/chat").mock(side_effect=lambda _: chat_stream("Canberra"))
    respx_mock.get(f"{OLLAMA}/api/ps").respond(json={"models": []})
    respx_mock.get(f"{OLLAMA}/api/version").respond(json={"version": "1"})
    respx_mock.post(f"{OLLAMA}/api/generate").respond(json={})
    db = tmp_path / "r.db"
    result = runner.invoke(
        app, ["run", str(write_suite(SIMPLE_SUITE)), "--models", "foo", "--db", str(db)]
    )
    assert result.exit_code == 0, result.output


def test_run_requires_model_choice(write_suite):
    result = runner.invoke(app, ["run", str(write_suite(SIMPLE_SUITE))])
    assert result.exit_code == 1
    assert "--models" in result.output


def test_run_unknown_model(fake_ollama, write_suite, tmp_path):
    result = runner.invoke(
        app,
        ["run", str(write_suite(SIMPLE_SUITE)), "--models", "ghost", "--db", str(tmp_path / "x")],
    )
    assert result.exit_code == 1
    assert "not installed: ghost" in result.output
    assert "ollama pull" in result.output


def test_run_bad_suite(write_suite):
    path = write_suite("suite: s\ntests:\n  - {id: a, prompt: hi, check: {type: exact}}\n")
    result = runner.invoke(app, ["run", str(path), "--all"])
    assert result.exit_code == 1
    assert "test 'a'" in result.output
    assert "check.expected" in result.output


def test_run_recommends_a_model_when_there_is_a_choice(fake_ollama, write_suite, tmp_path):
    fake_ollama.answer = lambda model, prompt: "Canberra"
    path = str(write_suite(SIMPLE_SUITE))
    db = str(tmp_path / "r.db")
    assert "Best model: Use " in runner.invoke(app, ["run", path, "--all", "--db", db]).output
    one = runner.invoke(app, ["run", path, "--models", "tiny:q4", "--db", db]).output
    assert "Best model" not in one


def test_second_run_says_results_were_reused(fake_ollama, write_suite, tmp_path):
    args = ["run", str(write_suite(SIMPLE_SUITE)), "--all", "--db", str(tmp_path / "r.db")]
    assert "Reused" not in runner.invoke(app, args).output
    assert "Reused 6 of 6 results" in runner.invoke(app, args).output
    assert "Reused" not in runner.invoke(app, [*args, "--no-cache"]).output


def test_running_model_written_code_is_announced(fake_ollama, write_suite, tmp_path):
    fake_ollama.answer = lambda model, prompt: "```python\ndef f(): return 1\n```"
    path = write_suite("""
        suite: s
        defaults: {repeats: 1}
        tests:
          - {id: a, prompt: A, check: {type: python_tests, tests: "assert f() == 1"}}
    """)
    result = runner.invoke(app, ["run", str(path), "--all", "--db", str(tmp_path / "r.db")])
    assert "not a security sandbox" in result.output
    assert "100%" in result.output


@pytest.mark.parametrize("name", ["llama3.2:3b-instruct-q4_K_M", "hf.co/someone/" + "long-" * 12])
def test_numbers_are_never_cut_short_at_80_columns(name):
    rows = [
        row(name, total_s=12.34, tokens_per_s=123.4, ttft_s=1.23, memory_bytes=14_500_000_000),
        row(name, test_id="u", total_s=12.34, passed=False, error="boom"),
    ]
    console = Console(width=80, record=True, file=io.StringIO())
    console.print(cli._summary_table(summarise(rows)))
    text = console.export_text()
    assert "…" not in text
    for number in ("50%", "2.4", "123.4", "1.23", "12.34", "14.5"):
        assert number in text
    if len(name) < 30:
        assert name in text  # ordinary names stay on one line


def test_failed_generations_are_explained(fake_ollama, respx_mock, write_suite, tmp_path):
    respx_mock.post(f"{OLLAMA}/api/chat").respond(500, json={"error": "out of memory [gpu]"})
    path = write_suite(SIMPLE_SUITE)
    result = runner.invoke(
        app, ["run", str(path), "--models", "tiny:q4", "--db", str(tmp_path / "r.db")]
    )
    assert "3 of 3 generations failed on tiny:q4" in result.output
    assert "out of memory [gpu]" in result.output


# --- report ---------------------------------------------------------------------------


@pytest.fixture
def saved_run(tmp_path):
    db = tmp_path / "r.db"
    with Store(db) as store:
        run_id = store.create_run(
            suite_name="my suite", suite_hash="h", backend="ollama", env={}, settings={}
        )
        store.add_result(row(run_id=run_id))
    return db, run_id


@pytest.mark.parametrize("name_the_run", [True, False])
def test_report_writes_and_opens_the_page(saved_run, tmp_path, monkeypatch, name_the_run):
    db, run_id = saved_run
    opened = []
    monkeypatch.setattr(cli.webbrowser, "open", lambda url: opened.append(url) or True)
    out = tmp_path / "page.html"
    args = ["report", *([run_id] if name_the_run else []), "--db", str(db), "--out", str(out)]

    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert "my suite" in out.read_text(encoding="utf-8")
    assert opened == []

    assert runner.invoke(app, [*args, "--open"]).exit_code == 0
    assert opened == [out.resolve().as_uri()]


def test_report_without_a_database_does_not_create_one(tmp_path):
    db = tmp_path / "missing.db"
    result = runner.invoke(app, ["report", "--db", str(db)])
    assert result.exit_code == 1
    assert "quanterpretation run" in one_line(result.output)
    assert not db.exists()


def test_report_errors_say_what_to_do(saved_run, tmp_path):
    db, run_id = saved_run
    result = runner.invoke(app, ["report", "nope", "--db", str(db)])
    assert result.exit_code == 1
    assert run_id in result.output

    result = runner.invoke(app, ["report", "--db", str(db), "--out", str(tmp_path / "no/dir.html")])
    assert result.exit_code == 1
    assert "--out" in result.output

    empty = tmp_path / "empty.db"
    Store(empty).close()
    result = runner.invoke(app, ["report", "--db", str(empty)])
    assert result.exit_code == 1
    assert "no results yet" in result.output


def test_report_max_memory(saved_run, tmp_path):
    db, _ = saved_run
    args = ["report", "--db", str(db), "--out", str(tmp_path / "x.html"), "--max-memory"]
    result = runner.invoke(app, [*args, "8"])
    assert result.exit_code == 0, result.output
    assert "Within 8 GB: Use m." in result.output

    for bad in ("0", "-2", "nan", "inf"):
        result = runner.invoke(app, [*args, bad])
        assert result.exit_code == 1
        assert "--max-memory 8" in result.output


# --- init -----------------------------------------------------------------------------


def test_init_copies_a_suite_that_runs(fake_ollama, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ["init"])
    assert result.exit_code == 0, result.output
    assert "quanterpretation run starter.yaml --all" in result.output
    assert "15 tests" in result.output

    result = runner.invoke(app, ["run", "starter.yaml", "--models", "tiny:q4", "--repeats", "1"])
    assert result.exit_code == 0, result.output


def test_init_never_replaces_an_edited_suite(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "starter.yaml").write_text("my edits")
    result = runner.invoke(app, ["init"])
    assert result.exit_code == 1
    assert "already exists" in result.output
    assert (tmp_path / "starter.yaml").read_text() == "my edits"


def test_init_unknown_preset_lists_what_exists(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ["init", "../cooking"])
    assert result.exit_code == 1
    assert "starter" in result.output
    assert list(tmp_path.iterdir()) == []


def test_errors_are_printed_once(saved_run, tmp_path):
    db, _ = saved_run
    for args in (["report", "nope"], ["compare", "nope", "nope"]):
        assert runner.invoke(app, [*args, "--db", str(db)]).output.count("Error:") == 1


# --- compare --------------------------------------------------------------------------


def save_run(db, rows, suite_hash="h") -> str:
    with Store(db) as store:
        run_id = store.create_run(
            suite_name="s", suite_hash=suite_hash, backend="ollama", env={"cpu": "M2"}, settings={}
        )
        for r in rows:
            r.run_id = run_id
            store.add_result(r)
    return run_id


def test_compare_two_databases(tmp_path):
    here, there = tmp_path / "a.db", tmp_path / "b.db"
    a = save_run(here, [row("m", "x", total_s=2.0), row("m", "y")])
    b = save_run(there, [row("m", "x", total_s=2.0, passed=False), row("m", "y")], "changed")
    result = runner.invoke(app, ["compare", a, b, "--db", str(here), "--db-b", str(there)])
    assert result.exit_code == 0, result.output
    assert "100% → 50%" in result.output
    assert "Now fails on m: x" in result.output
    assert "suite file changed" in result.output
    assert "reused" not in result.output


def test_compare_says_when_speeds_are_not_new(tmp_path):
    db = tmp_path / "a.db"
    a, b = save_run(db, [row()]), save_run(db, [row(reused=True)])
    output = runner.invoke(app, ["compare", a, b, "--db", str(db)]).output
    assert "1 of 1 answers in B were reused" in output
    assert "Every test has the same result" in output


def test_compare_errors(tmp_path):
    db = tmp_path / "a.db"
    a, b = save_run(db, [row("m")]), save_run(db, [row("n")])
    result = runner.invoke(app, ["compare", a, b, "--db", str(db)])
    assert result.exit_code == 1
    assert "nothing to compare" in result.output

    result = runner.invoke(app, ["compare", a, "nope", "--db", str(db)])
    assert result.exit_code == 1
    assert f"{b}  s," in result.output  # lists runs you could have meant

    missing = tmp_path / "missing.db"
    assert runner.invoke(app, ["compare", a, b, "--db", str(missing)]).exit_code == 1
    assert not missing.exists()


# --- judges and llama.cpp -------------------------------------------------------------

JUDGE_SUITE = """
suite: s
defaults: {repeats: 1}
tests:
  - {id: a, prompt: A, check: {type: llm_judge, judge_model: "%s", rubric: Good}}
"""


def test_judge_must_be_installed_before_anything_runs(fake_ollama, write_suite, tmp_path):
    path = write_suite(JUDGE_SUITE % "ghost")
    result = runner.invoke(app, ["run", str(path), "--all", "--db", str(tmp_path / "r.db")])
    assert result.exit_code == 1
    assert "Judge model(s) not installed: ghost" in result.output
    assert fake_ollama.calls == []


def test_warns_when_a_model_judges_itself(fake_ollama, write_suite, tmp_path):
    fake_ollama.answer = lambda model, prompt: '{"reason": "fine", "pass": true}'
    path = str(write_suite(JUDGE_SUITE % "tiny:q8"))
    args = ["run", path, "--db", str(tmp_path / "r.db"), "--models"]
    assert "judge its own" not in runner.invoke(app, [*args, "tiny:q4"]).output
    result = runner.invoke(app, [*args, "tiny:q4,tiny:q8"])
    assert result.exit_code == 0, result.output
    assert "tiny:q8 will judge its own answers" in result.output


def test_run_on_llamacpp(respx_mock, write_suite, tmp_path):
    url = "http://localhost:8080"
    respx_mock.get(f"{url}/v1/models").respond(json=model_list())
    respx_mock.get(f"{url}/props").respond(json={"build_info": "b1"})
    respx_mock.post(f"{url}/v1/chat/completions").mock(
        side_effect=lambda _: stream(event("Canberra", "stop"), FINAL)
    )
    path = str(write_suite(SIMPLE_SUITE))
    args = ["run", path, "--all", "--backend", "llamacpp", "--db", str(tmp_path / "r.db")]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert "67%" in result.output


def test_llamacpp_context_too_small_is_caught_early(respx_mock, write_suite, tmp_path):
    respx_mock.get("http://localhost:8080/v1/models").respond(json=model_list(n_ctx=1024))
    result = runner.invoke(
        app, ["run", str(write_suite(SIMPLE_SUITE)), "--all", "--backend", "llamacpp"]
    )
    assert result.exit_code == 1
    assert "-c 2048" in result.output


# --- several checks on one answer -----------------------------------------------------

SEVERAL_SUITE = """
suite: s
defaults: {repeats: 1}
tests:
  - id: case
    prompt: A
    checks:
      - {name: queue, category: sorting, check: {type: regex, pattern: billing}}
      - {name: total, category: math, check: {type: regex, pattern: '%s'}}
"""


def test_several_checks_are_scored_and_rescored(fake_ollama, write_suite, tmp_path):
    fake_ollama.answer = lambda model, prompt: "billing, 41"
    db = tmp_path / "r.db"

    def run(expected):
        path = str(write_suite(SEVERAL_SUITE % expected))
        result = runner.invoke(app, ["run", path, "--models", "tiny:q4", "--db", str(db)])
        assert result.exit_code == 0, result.output
        with Store(db) as store:
            (saved,) = store.results(store.latest_run_id())
        return result.output, saved

    output, saved = run("42")
    assert "1 tests with 2 checks x 1 model(s) = 1 answers" in output
    assert "50%" in output
    assert re.search(r"sorting +100%", output) and re.search(r"math +0%", output)
    assert (saved.passed, saved.score, saved.scorer) == (False, 0.5, "multiple")
    assert saved.detail == "1 of 2 checks passed. Failed: total"

    # Fixing a check takes effect without asking the model again.
    _, saved = run("41")
    assert (saved.passed, saved.reused, saved.detail) == (True, True, "2 of 2 checks passed")


def test_no_answer_fails_every_check(fake_ollama, write_suite, tmp_path, respx_mock):
    chat = fake_ollama._chat

    def broken(request):
        body = json.loads(request.content)
        return httpx.Response(500) if body["messages"][-1]["content"] == "A" else chat(request)

    respx_mock.post(f"{OLLAMA}/api/chat").mock(side_effect=broken)
    db = tmp_path / "r.db"
    path = str(write_suite(SEVERAL_SUITE % "42"))
    result = runner.invoke(app, ["run", path, "--models", "tiny:q4", "--db", str(db)])
    assert "1 of 1 generations failed" in result.output
    with Store(db) as store:
        (saved,) = store.results(store.latest_run_id())
    assert [(c.name, c.passed) for c in saved.checks] == [("queue", False), ("total", False)]


def test_output_in_a_non_utf8_code_page_does_not_crash() -> None:
    # Windows on Python 3.14 and older writes piped output in cp1252, which has no ★.
    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding="cp1252")
    cli.use_utf8_output(stream)
    stream.write("★ A → B")
    stream.flush()
    assert raw.getvalue().decode("utf-8") == "★ A → B"


# --- estimate -------------------------------------------------------------------------------


def test_estimate_from_a_file(tmp_path):
    from tests.test_gguf import llama, write_gguf

    path = write_gguf(tmp_path / "m.gguf", llama(**{"llama.context_length": 8192}))
    result = runner.invoke(app, ["estimate", str(path)])
    assert result.exit_code == 0, result.output
    assert "llama, 32 layers" in result.output
    assert "4,096" in result.output and "8,192" in result.output
    assert "16,384" not in result.output  # longer than it was trained for
    assert "128 KB per token" in result.output
    one = runner.invoke(app, ["estimate", str(path), "--context", "16384"])
    assert "16,384" in one.output and "4,096" not in one.output


def test_estimate_an_ollama_model(respx_mock, tmp_path):
    from tests.test_gguf import llama, write_gguf

    path = write_gguf(tmp_path / "blob", llama())
    respx_mock.post(f"{OLLAMA}/api/show").respond(
        json={"modelfile": f"# comment\nFROM {path}\nTEMPLATE x"}
    )
    result = runner.invoke(app, ["estimate", "tiny:q4", "-c", "4096"])
    assert result.exit_code == 0, result.output
    assert "0.5 GB" in result.output  # the KV cache


def test_estimate_explains_what_went_wrong(respx_mock, tmp_path):
    assert "no file at" in runner.invoke(app, ["estimate", "gone.gguf"]).output
    respx_mock.post(f"{OLLAMA}/api/show").respond(404, json={"error": "model 'x' not found"})
    result = runner.invoke(app, ["estimate", "x"])
    assert result.exit_code == 1
    assert "looked up in Ollama" in result.output and "ollama pull x" in result.output
    text = tmp_path / "notes.txt"
    text.write_text("hello")
    assert "isn't a GGUF model file" in runner.invoke(app, ["estimate", str(text)]).output


def test_run_with_a_database_in_a_missing_folder_says_how_to_fix_it(
    fake_ollama, write_suite, tmp_path
):
    db = tmp_path / "no" / "such" / "folder" / "r.db"
    result = runner.invoke(app, ["run", str(write_suite(SIMPLE_SUITE)), "--all", "--db", str(db)])
    assert result.exit_code == 1
    assert "Check the folder exists" in one_line(result.output)
    assert "Traceback" not in result.output


def test_ctrl_c_says_the_finished_results_were_kept(fake_ollama, write_suite, tmp_path):
    answers = []

    def answer(model: str, prompt: str) -> str:
        if len(answers) == 2:  # the warm-up and one test
            raise KeyboardInterrupt
        answers.append(prompt)
        return "Canberra"

    fake_ollama.answer = answer
    db = tmp_path / "r.db"
    result = runner.invoke(app, ["run", str(write_suite(SIMPLE_SUITE)), "--all", "--db", str(db)])
    assert result.exit_code == 130
    assert "carry on where this stopped" in one_line(result.output)
    with Store(db) as store:
        assert len(store.results(store.latest_run_id() or "")) == 1


def review(db, *args, typed="") -> str:
    result = CliRunner().invoke(app, ["review", "--db", str(db), *args], input=typed)
    assert result.exit_code == 0, result.output
    return one_line(result.output)


def test_review_marks_right_answers_and_undoes_it(tmp_path):
    db = tmp_path / "r.db"
    rows = [
        row("m", "a", passed=False, output="42\x1b[2J.", detail="expected 42"),
        row("m", "a", repeat=2, passed=False, output="42\x1b[2J.", detail="expected 42"),
        row("m", "b", passed=False, output="wrong", detail="expected right"),
        row("m", "c"),
        row("m", "d", passed=False, error="timeout"),
        row("other", "a", passed=False, output="nope"),
    ]
    run_id = save_run(db, rows)

    out = review(db, "--model", "m", typed="maybe\ny\nn\n")
    assert "1 of 2" in out and "expected 42" in out and "nope" not in out  # repeats asked once
    assert "\x1b[2J" not in out  # answers can't control the terminal
    assert "Type y for yes" in out
    assert "Saved 1 mark." in out and "m: 20.0% → 60.0%" in out
    with Store(db) as store:
        assert [r.by_hand for r in store.results(run_id)] == [True, True] + [False] * 4

    assert "Saved 0 marks." in review(db, run_id, typed="q\n")
    assert "Took back 1 mark." in review(db, "--undo", typed="y\n")
    assert "no answers marked by hand" in review(db, "--undo")
    with Store(db) as store:
        assert not any(r.by_hand for r in store.results(run_id))


def test_review_errors_say_what_to_do(tmp_path):
    missing = tmp_path / "none.db"
    result = CliRunner().invoke(app, ["review", "--db", str(missing)])
    assert result.exit_code == 1 and "Run a suite first" in one_line(result.output)
    assert not missing.exists()

    db = tmp_path / "r.db"
    save_run(db, [row("m")])
    assert "no failed answers to review" in review(db)
    result = CliRunner().invoke(app, ["review", "--db", str(db), "--model", "x"])
    assert result.exit_code == 1 and "It has: m." in one_line(result.output)


def test_marks_carry_over_to_a_run_that_reuses_the_answer(fake_ollama, write_suite, tmp_path):
    db = tmp_path / "r.db"
    fake_ollama.answer = lambda model, prompt: "not what the check wants"
    command = ["run", str(write_suite(SIMPLE_SUITE)), "--models", "tiny:q4", "--db", str(db)]
    first = CliRunner().invoke(app, command)
    assert "quanterpretation review" in one_line(first.output)
    review(db, typed="y\n" * 10)
    second = one_line(CliRunner().invoke(app, command).output)
    assert "Marked by hand:" in second and "or 0.0% without them" in second


def test_saved_checks_stay_readable_by_older_versions(fake_ollama, write_suite, tmp_path):
    suite = """
        suite: s
        tests:
          - id: t
            prompt: hi
            checks:
              - {name: one, check: {type: regex, pattern: ok}}
              - {name: two, check: {type: regex, pattern: missing}}
        """
    db = tmp_path / "r.db"
    command = ["run", str(write_suite(suite)), "--models", "tiny:q4", "--db", str(db)]
    assert CliRunner().invoke(app, command).exit_code == 0
    assert "50.0% → 100.0%" in review(db, typed="y\n")
    with Store(db) as store:
        (saved,) = store.conn.execute("SELECT checks_json FROM results").fetchone()
    assert {frozenset(c) for c in json.loads(saved)} == {
        frozenset({"name", "category", "scorer", "passed", "detail"})
    }
