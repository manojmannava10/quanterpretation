from __future__ import annotations

import io

import httpx
import pytest
from rich.console import Console
from typer.testing import CliRunner

from quanterpretation import cli
from quanterpretation.cli import app
from quanterpretation.metrics import summarise
from quanterpretation.store import Store
from tests.conftest import OLLAMA, SIMPLE_SUITE, chat_stream
from tests.test_metrics import row

runner = CliRunner()


@pytest.fixture(autouse=True)
def wide_console(monkeypatch):
    """CliRunner's 80-column terminal makes rich wrap table cells; widen it."""
    monkeypatch.setattr(cli.console, "width", 200)
    monkeypatch.setattr(cli.err_console, "width", 200)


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
