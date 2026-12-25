"""Command-line interface. M1: `models` and `run`."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, NoReturn

import typer
from rich import box
from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table

from quanterpretation.backends.base import BackendError, ModelInfo
from quanterpretation.backends.ollama import DEFAULT_URL, OllamaBackend
from quanterpretation.config import SuiteError, load_suite, suite_hash
from quanterpretation.metrics import ModelSummary, summarise
from quanterpretation.runner import ProgressEvent, run_suite, total_steps
from quanterpretation.store import DEFAULT_DB, Store

app = typer.Typer(
    help="Benchmark local LLMs on your own prompts: quality, speed and memory.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()
err_console = Console(stderr=True)

UrlOption = Annotated[str, typer.Option("--url", help="Ollama base URL.")]


def _fail(message: str) -> NoReturn:
    err_console.print(f"[bold red]Error:[/] {message}")
    raise typer.Exit(code=1)


def _gb(n: int | None) -> str:
    return f"{n / 1e9:.1f} GB" if n else "-"


def _fmt(value: float | None, spec: str, suffix: str = "") -> str:
    return "-" if value is None else f"{value:{spec}}{suffix}"


@app.command()
def models(url: UrlOption = DEFAULT_URL) -> None:
    """List installed Ollama models with size and quantisation."""
    try:
        installed = OllamaBackend(url).list_models()
    except BackendError as e:
        _fail(str(e))
    if not installed:
        console.print("No models installed. Pull one, e.g. [bold]ollama pull llama3.2:3b[/]")
        return
    table = Table(title=f"Ollama models at {url}")
    table.add_column("Model", style="bold")
    table.add_column("Params", justify="right")
    table.add_column("Quant")
    table.add_column("Family")
    table.add_column("Size", justify="right")
    for m in installed:
        table.add_row(
            m.name,
            m.parameter_size or "-",
            m.quantization_level or "-",
            m.family or "-",
            _gb(m.size_bytes),
        )
    console.print(table)


def _resolve_models(installed: list[ModelInfo], requested: list[str]) -> list[ModelInfo]:
    by_name = {m.name: m for m in installed}
    chosen, missing = [], []
    for name in requested:
        # Ollama treats "llama3.2" and "llama3.2:latest" as the same model.
        info = by_name.get(name) or by_name.get(f"{name}:latest")
        if info:
            chosen.append(info)
        else:
            missing.append(name)
    if missing:
        names = ", ".join(sorted(by_name)) or "(none)"
        _fail(
            f"Model(s) not installed: {', '.join(missing)}.\n"
            f"Installed: {names}\nPull with `ollama pull <name>`, or run `quanterpretation models`."
        )
    return chosen


@app.command()
def run(
    suite_path: Annotated[Path, typer.Argument(help="Suite YAML file.", metavar="SUITE.yaml")],
    model_list: Annotated[
        str | None, typer.Option("--models", help="Comma-separated model names.")
    ] = None,
    all_models: Annotated[bool, typer.Option("--all", help="Run every installed model.")] = False,
    repeats: Annotated[
        int | None, typer.Option("--repeats", min=1, help="Override repeats for every test.")
    ] = None,
    url: UrlOption = DEFAULT_URL,
    db: Annotated[Path, typer.Option("--db", help="SQLite results file.")] = DEFAULT_DB,
) -> None:
    """Run a test suite against one or more models and store the results."""
    if bool(model_list) == all_models:
        _fail("Choose models with either --models m1,m2 or --all (not both, not neither).")
    try:
        suite = load_suite(suite_path)
    except SuiteError as e:
        _fail(str(e))

    backend = OllamaBackend(url)
    try:
        installed = backend.list_models()
    except BackendError as e:
        _fail(str(e))
    if all_models:
        targets = installed
    else:
        targets = _resolve_models(
            installed, [m.strip() for m in model_list.split(",") if m.strip()]
        )
    if not targets:
        _fail("No models to run. Pull one with `ollama pull <name>`.")

    steps = total_steps(suite, len(targets), repeats)
    console.print(
        f"Suite [bold]{suite.suite}[/]: {len(suite.tests)} tests x {len(targets)} model(s) "
        f"= {steps} generations"
    )

    with (
        Store(db) as store,
        Progress(
            SpinnerColumn(),
            TextColumn("{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            console=console,
        ) as progress,
    ):
        task = progress.add_task("starting", total=steps)

        def on_event(ev: ProgressEvent) -> None:
            if ev.kind == "warmup":
                progress.update(task, description=f"[cyan]{ev.model}[/] warming up")
            elif ev.kind == "result":
                mark = "[green]pass[/]" if ev.passed else "[red]fail[/]"
                progress.update(
                    task,
                    advance=1,
                    description=f"[cyan]{ev.model}[/] {ev.test_id} #{ev.repeat} {mark}",
                )
            elif ev.kind == "unload":
                progress.update(task, description=f"[cyan]{ev.model}[/] unloaded")
            elif ev.kind == "warning":
                progress.console.print(f"[yellow]Warning ({ev.model}):[/] {ev.message}")

        try:
            outcome = run_suite(
                suite,
                backend,
                targets,
                store,
                suite_hash=suite_hash(suite_path),
                repeats=repeats,
                listener=on_event,
            )
        except BackendError as e:
            _fail(f"{e}\nPartial results were saved to {db}.")
        summaries = summarise(store.results(outcome.run_id), outcome.load_times)

    console.print(_summary_table(summaries))
    console.print(f"Saved to [bold]{db}[/] as run [bold]{outcome.run_id}[/]")


def _summary_table(summaries: list[ModelSummary]) -> Table:
    show_errors = any(s.errors for s in summaries)
    table = Table(
        title="Summary",
        box=box.SIMPLE_HEAD,
        caption="tok/s and Time (end-to-end) are medians per test; Load = warm-up load time",
    )
    # The model name matters most, so never truncate it; other columns squeeze instead.
    table.add_column("Model", style="bold", no_wrap=True)
    table.add_column("Quant", no_wrap=True)
    table.add_column("Pass rate", justify="right", no_wrap=True)
    table.add_column("tok/s", justify="right")
    table.add_column("Time (s)", justify="right")
    table.add_column("Load (s)", justify="right")
    if show_errors:
        table.add_column("Errors", justify="right")
    for s in summaries:
        cells = [
            s.model,
            s.quant or "-",
            f"{s.pass_rate:.0%} ({s.passed}/{s.total})",
            _fmt(s.median_tokens_per_s, ".1f"),
            _fmt(s.median_latency_s, ".2f"),
            _fmt(s.load_s, ".2f"),
        ]
        if show_errors:
            cells.append(str(s.errors))
        table.add_row(*cells)
    return table
