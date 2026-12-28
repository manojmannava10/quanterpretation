"""Command-line interface: `init`, `models`, `run` and `report`."""

from __future__ import annotations

import webbrowser
from pathlib import Path
from typing import Annotated, NoReturn

import typer
from rich import box
from rich.console import Console
from rich.markup import escape
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table

from quanterpretation import environment
from quanterpretation.backends.base import BackendError, ModelInfo
from quanterpretation.backends.ollama import DEFAULT_URL, OllamaBackend
from quanterpretation.config import SuiteError, load_suite, suite_hash
from quanterpretation.insights import describe_best
from quanterpretation.metrics import ModelSummary, summarise
from quanterpretation.presets import DEFAULT_PRESET, preset_names, read_preset
from quanterpretation.report.render import render_report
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
    err_console.print(f"[bold red]Error:[/] {escape(message)}")
    raise typer.Exit(code=1)


def _gb(n: int | None) -> str:
    return f"{n / 1e9:.1f} GB" if n else "-"


def _fmt(value: float | None, spec: str) -> str:
    return "-" if value is None else f"{value:{spec}}"


@app.command()
def init(
    preset: Annotated[
        str, typer.Argument(help="Ready-made suite to copy.", metavar="[PRESET]")
    ] = DEFAULT_PRESET,
) -> None:
    """Copy a ready-made test suite into this folder, to run now and edit later."""
    if preset not in preset_names():
        _fail(f"No ready-made suite called {preset!r}. Available: {', '.join(preset_names())}.")
    path = Path(f"{preset}.yaml")
    try:
        # "x" refuses to replace a file, because people edit these.
        with path.open("xb") as f:
            f.write(read_preset(preset))
    except FileExistsError:
        _fail(
            f"{path} already exists here, and it wasn't changed. Rename or move it, "
            "then run this again to get a fresh copy."
        )
    except OSError as e:
        _fail(f"Can't write {path}: {e.strerror}. Run this in a folder you can write to.")
    console.print(
        f"Created [bold]{path}[/] with {len(load_suite(path).tests)} tests. Next:\n"
        f"  quanterpretation run {path} --all\n"
        "  quanterpretation report --open\n"
        "Then swap in prompts from your own work, since those give the most useful answer."
    )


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
    no_cache: Annotated[
        bool, typer.Option("--no-cache", help="Re-measure everything, ignoring earlier results.")
    ] = False,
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
    if any(t.check.type == "python_tests" for t in suite.tests):
        console.print(
            "[yellow]Note:[/] python_tests checks run model-written code on this machine. "
            "This is not a security sandbox."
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
            run_id = run_suite(
                suite,
                backend,
                targets,
                store,
                suite_hash=suite_hash(suite_path),
                env=environment.capture(),
                repeats=repeats,
                use_cache=not no_cache,
                listener=on_event,
            )
        except BackendError as e:
            _fail(
                f"{e}\nFinished results were saved to {db}. Once that's fixed, run the same "
                "command again to carry on where this stopped."
            )
        rows = store.results(run_id)
        summaries = summarise(rows)

    console.print(_summary_table(summaries))
    for s in summaries:
        if s.errors:
            first = next(r.error for r in rows if r.model == s.model and r.error)
            console.print(
                f"[red]{s.errors} of {s.total} generations failed[/] on {s.model} "
                f"(counted as wrong). First error: {escape(first)}"
            )
        if s.flaky_tests:
            console.print(
                f"[yellow]Flaky[/] on {s.model} (some repeats passed, some failed): "
                f"{', '.join(s.flaky_tests)}"
            )
    if reused := sum(s.reused for s in summaries):
        console.print(
            f"Reused {reused} of {steps} results from earlier runs. "
            "Use --no-cache to measure them again."
        )
    console.print(f"Saved to [bold]{db}[/] as run [bold]{run_id}[/]")


@app.command()
def report(
    run_id: Annotated[
        str | None, typer.Argument(help="Run to show. Default: the latest run.", metavar="[RUN_ID]")
    ] = None,
    out: Annotated[Path, typer.Option("--out", help="HTML file to write.")] = Path("report.html"),
    max_memory: Annotated[
        float | None,
        typer.Option("--max-memory", help="Memory limit in GB for the recommended model."),
    ] = None,
    open_browser: Annotated[
        bool, typer.Option("--open", help="Open the report in your browser.")
    ] = False,
    db: Annotated[Path, typer.Option("--db", help="SQLite results file.")] = DEFAULT_DB,
) -> None:
    """Turn a saved run into a single HTML file you can open or share."""
    if max_memory is not None and not 0 < max_memory < float("inf"):
        _fail("--max-memory must be a number of GB above 0, e.g. --max-memory 8.")
    # Opening a missing database would create an empty one.
    if not db.is_file():
        _fail(
            f"No results database at {db}. Run a suite first with `quanterpretation run`, "
            "or point to an existing one with --db."
        )
    try:
        with Store(db) as store:
            chosen = run_id or store.latest_run_id()
            if chosen is None:
                _fail(f"{db} has no results yet. Run a suite first with `quanterpretation run`.")
            run_info = store.get_run(chosen)
            if run_info is None:
                latest = store.latest_run_id()
                hint = f" The latest run is {latest}." if latest else ""
                _fail(f"Run {chosen} isn't in {db}.{hint} Leave out the run id to use the latest.")
            rows = store.results(chosen)
    except RuntimeError as e:
        _fail(str(e))
    if not rows:
        _fail(f"Run {chosen} stopped before saving any results. Run the suite again.")

    try:
        out.write_text(render_report(run_info, rows, max_memory), encoding="utf-8")
    except OSError as e:
        _fail(
            f"Can't write {out}: {e.strerror}. Check the folder exists and is writable, "
            "or pass a different --out path."
        )
    console.print(f"Saved report for run [bold]{chosen}[/] to [bold]{escape(str(out))}[/]")
    limit = f"Within {max_memory:g} GB" if max_memory is not None else "Best model"
    console.print(f"[bold]{limit}:[/] {escape(describe_best(summarise(rows), max_memory))}")
    if open_browser and not webbrowser.open(out.resolve().as_uri()):
        console.print("[yellow]Couldn't open a browser.[/] Open the file yourself.")


def _summary_table(summaries: list[ModelSummary]) -> Table:
    table = Table(
        title="Summary",
        box=box.SIMPLE_HEAD,
        pad_edge=False,
        padding=(0, 1, 0, 0),
        caption="★ = no other model does as well on both speed and pass rate. Speeds are medians.",
    )
    # Numbers are never cut short: on a narrow terminal only a long model name wraps.
    table.add_column("", no_wrap=True)
    table.add_column("Model", style="bold", overflow="fold")
    table.add_column("Quant", no_wrap=True)
    headings = ["Pass\nrate", "Correct\n/min", "tok/s", "TTFT\n(s)", "Time\n(s)", "Mem\n(GB)"]
    for heading in headings:
        table.add_column(heading, justify="right", no_wrap=True)
    for s in summaries:
        cells = [
            "[yellow]★[/]" if s.on_frontier else "",
            s.model,
            s.quant or "-",
            f"{s.pass_rate:.0%}",
            _fmt(s.correct_per_min, ".0f" if (s.correct_per_min or 0) >= 10 else ".1f"),
            _fmt(s.median_tokens_per_s, ".1f"),
            _fmt(s.median_ttft_s, ".2f"),
            _fmt(s.median_latency_s, ".2f"),
            _fmt(s.memory_bytes / 1e9 if s.memory_bytes else None, ".1f"),
        ]
        table.add_row(*cells)
    return table
