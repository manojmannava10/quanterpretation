from __future__ import annotations

import httpx
import pytest
from typer.testing import CliRunner

from quanterpretation import cli
from quanterpretation.cli import app
from quanterpretation.store import Store
from tests.conftest import OLLAMA, SIMPLE_SUITE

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
    assert "100% (3/3)" in result.output, result.output

    with Store(db) as store:
        (run_id,) = store.conn.execute("SELECT id FROM runs").fetchone()
        assert len(store.results(run_id)) == 6


def test_run_accepts_name_without_latest_tag(respx_mock, write_suite, tmp_path):
    respx_mock.get(f"{OLLAMA}/api/tags").respond(json={"models": [{"name": "foo:latest"}]})
    respx_mock.post(f"{OLLAMA}/api/chat").respond(json={"message": {"content": "Canberra"}})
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
