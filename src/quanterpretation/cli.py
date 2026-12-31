"""Command-line interface: `init`, `models`, `run`, `review`, `report` and `compare`."""

from __future__ import annotations

import json
import sys
import webbrowser
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, NoReturn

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
from rich.text import Text

from quanterpretation import environment, gguf
from quanterpretation.backends import llamacpp, ollama
from quanterpretation.backends.base import Backend, BackendError, ModelInfo, find_model
from quanterpretation.compare import Comparison, ModelChange, compare_runs
from quanterpretation.config import Suite, SuiteError, load_suite, suite_hash
from quanterpretation.insights import describe_best
from quanterpretation.metrics import ModelSummary, summarise
from quanterpretation.presets import DEFAULT_PRESET, preset_names, read_preset
from quanterpretation.report.render import render_report
from quanterpretation.runner import ProgressEvent, run_suite, total_steps
from quanterpretation.store import (
    DEFAULT_DB,
    CheckResult,
    ResultRow,
    Store,
    StoreError,
    mark_key,
)

app = typer.Typer(
    help="Benchmark local LLMs on your own prompts: quality, speed and memory.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()
err_console = Console(stderr=True)


def use_utf8_output(*streams: Any) -> None:
    """Print in UTF-8, so the ★ and → in tables can't crash a run.

    Windows on Python 3.14 and older writes piped or redirected output in the local code page
    (often cp1252), which has neither character.
    """
    for stream in streams:
        encoding = (getattr(stream, "encoding", None) or "").lower().replace("-", "")
        if encoding != "utf8" and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


@app.callback()
def _start() -> None:
    use_utf8_output(sys.stdout, sys.stderr)


class BackendName(StrEnum):
    ollama = "ollama"
    llamacpp = "llamacpp"


BackendOption = Annotated[
    BackendName, typer.Option("--backend", help="Program that runs the models.")
]
UrlOption = Annotated[
    str | None,
    typer.Option(
        "--url",
        help=f"Server address. Default: {ollama.DEFAULT_URL} for Ollama, {llamacpp.DEFAULT_URL} "
        "for llama.cpp. For several llama.cpp servers, separate the addresses with commas.",
    ),
]
NO_MODELS = {
    BackendName.ollama: "No models installed. Pull one, e.g. `ollama pull llama3.2:3b`.",
    BackendName.llamacpp: "The llama.cpp server has no model. Start it with "
    "`llama-server -m FILE.gguf`.",
}


def _backend(name: BackendName, url: str | None) -> Backend:
    if name is BackendName.llamacpp:
        return llamacpp.LlamaCppBackend(url or llamacpp.DEFAULT_URL)
    return ollama.OllamaBackend(url or ollama.DEFAULT_URL)


def _fail(message: str) -> NoReturn:
    err_console.print(f"[bold red]Error:[/] {escape(message)}")
    raise typer.Exit(code=1)


def _gb(n: int | None) -> str:
    return f"{n / 1e9:.1f} GB" if n else "-"  # 0 too: a model with no KV cache shows "-"


def _fmt(value: float | None, spec: str) -> str:
    return "-" if value is None else f"{value:{spec}}"


@app.command()
def init(
    preset: Annotated[
        str,
        typer.Argument(
            help=f"Ready-made suite to copy: {', '.join(preset_names())}.", metavar="[PRESET]"
        ),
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
def models(backend: BackendOption = BackendName.ollama, url: UrlOption = None) -> None:
    """List available models with size and quantisation."""
    server = _backend(backend, url)
    try:
        installed = server.list_models()
    except BackendError as e:
        _fail(str(e))
    if not installed:
        console.print(NO_MODELS[backend])
        return
    title = "Ollama" if backend is BackendName.ollama else "llama.cpp"
    table = Table(title=f"{title} models at {server.base_url}")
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


def _resolve_models(
    installed: list[ModelInfo], requested: list[str], backend: BackendName, what: str = "Model(s)"
) -> list[ModelInfo]:
    found = {name: find_model(installed, name) for name in requested}
    if missing := [name for name, info in found.items() if info is None]:
        names = ", ".join(m.name for m in installed) or "(none)"
        if backend is BackendName.ollama:
            fix = "Pull with `ollama pull <name>`, or run `quanterpretation models`."
        else:
            fix = (
                "Start one with `llama-server -m FILE.gguf --port PORT` and add its address to "
                "--url, separated by a comma."
            )
        _fail(f"{what} not installed: {', '.join(missing)}.\nInstalled: {names}\n{fix}")
    return [info for info in found.values() if info]


def _check_context(suite: Suite, targets: list[ModelInfo]) -> None:
    """llama.cpp fixes the context size at start-up, so a small one would fail mid-run."""
    needed = max(suite.settings_for(t).num_ctx for t in suite.tests)
    for m in targets:
        if m.context_length is not None and m.context_length < needed:
            _fail(
                f"{m.name} was started with a context of {m.context_length} tokens, but the suite "
                f"asks for {needed}. Restart its server with `-c {needed}`, or lower num_ctx."
            )


DEFAULT_CONTEXTS = (4096, 8192, 16384, 32768, 65536, 131072)


@app.command()
def estimate(
    model: Annotated[
        str,
        typer.Argument(help="A .gguf file, or the name of an Ollama model.", metavar="MODEL"),
    ],
    context: Annotated[
        int | None,
        typer.Option("--context", "-c", min=1, help="Context size. Default: a few common sizes."),
    ] = None,
    slots: Annotated[
        int, typer.Option("--slots", min=1, help="llama-server's -np (answers at once).")
    ] = 4,
    url: Annotated[str, typer.Option("--url", help="Ollama's address.")] = ollama.DEFAULT_URL,
) -> None:
    """Estimate how much memory a model needs in llama.cpp, from its GGUF file."""
    path = Path(model).expanduser()
    if not path.is_file():
        if path.suffix.lower() == ".gguf":
            _fail(f"There's no file at {path}. Check the path.")
        try:
            path = ollama.OllamaBackend(url).model_file(model)
        except BackendError as e:
            _fail(f"{model!r} isn't a file, so it was looked up in Ollama. {e}")
    try:
        shape = gguf.read_shape(path)
    except gguf.GGUFError as e:
        _fail(str(e))

    longest = shape.context_length or max(DEFAULT_CONTEXTS)
    sizes = [context] if context else [c for c in DEFAULT_CONTEXTS if c <= longest]
    table = Table(
        title=f"{escape(model)}: {shape.architecture}, {shape.layers} layers",
        box=box.SIMPLE_HEAD,
        caption=f"llama-server with -np {slots} and an f16 cache. Working space is a rough guide.",
    )
    for heading in ("Context", "Weights", "KV cache", "Working", "Total"):
        table.add_column(heading, justify="right")
    for size in sizes:
        e = gguf.estimate(shape, size, slots)
        table.add_row(
            f"{size:,}", _gb(e.weights), _gb(e.kv_cache), _gb(e.working), f"[bold]{_gb(e.total)}"
        )
    console.print(table)
    per_token = gguf.kv_bytes_per_token(shape) / 1024
    note = f"The KV cache needs {per_token:,.0f} KB per token of context"
    if shape.sliding_window:
        note += (
            f" in its full-attention layers. {sum(shape.sliding)} of its layers only remember "
            f"the last {shape.sliding_window:,} tokens, so they stop growing"
        )
    console.print(f"{note}. Trained for up to {longest:,} tokens.", highlight=False)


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
    backend: BackendOption = BackendName.ollama,
    url: UrlOption = None,
    db: Annotated[Path, typer.Option("--db", help="SQLite results file.")] = DEFAULT_DB,
    no_cache: Annotated[
        bool, typer.Option("--no-cache", help="Re-measure everything, ignoring earlier results.")
    ] = False,
    think: Annotated[
        bool | None,
        typer.Option(
            "--think/--no-think",
            help="Turn thinking on or off for models that can think, overriding the suite.",
        ),
    ] = None,
) -> None:
    """Run a test suite against one or more models and store the results."""
    if bool(model_list) == all_models:
        _fail("Choose models with either --models m1,m2 or --all (not both, not neither).")
    try:
        suite = load_suite(suite_path)
    except SuiteError as e:
        _fail(str(e))
    if think is not None:
        suite = suite.model_copy(
            update={
                "defaults": suite.defaults.model_copy(update={"think": think}),
                "tests": [t.model_copy(update={"think": None}) for t in suite.tests],
            }
        )

    server = _backend(backend, url)
    try:
        installed = server.list_models()
    except BackendError as e:
        _fail(str(e))
    if all_models:
        targets = installed
    else:
        targets = _resolve_models(
            installed, [m.strip() for m in model_list.split(",") if m.strip()], backend
        )
    if not targets:
        _fail(NO_MODELS[backend])
    judges = _resolve_models(installed, suite.judge_models(), backend, "Judge model(s)")
    _check_context(suite, targets)

    steps = total_steps(suite, len(targets), repeats)
    n_checks = sum(len(t.all_checks()) for t in suite.tests)
    several = f" with {n_checks} checks" if n_checks > len(suite.tests) else ""
    console.print(
        f"Suite [bold]{suite.suite}[/]: {len(suite.tests)} tests{several} "
        f"x {len(targets)} model(s) = {steps} answers"
    )
    if any(c.type == "python_tests" for t in suite.tests for c in t.all_checks()):
        console.print(
            "[yellow]Note:[/] python_tests checks run model-written code on this machine. "
            "This is not a security sandbox."
        )
    if own := [m.name for m in targets if m in judges]:
        console.print(
            f"[yellow]Note:[/] {', '.join(own)} will judge its own answers, and models tend to "
            "favour their own. A different judge_model is fairer."
        )

    try:
        store = Store(db)
    except StoreError as e:
        _fail(str(e))
    with (
        store,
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
                mark = {True: "[green]pass[/]", False: "[red]fail[/]", None: "to be judged"}[
                    ev.passed
                ]
                if ev.checks and ev.checks[0] not in (0, ev.checks[1]):
                    mark = f"[yellow]{ev.checks[0]} of {ev.checks[1]}[/]"
                progress.update(
                    task,
                    advance=1,
                    description=f"[cyan]{ev.model}[/] {ev.test_id} #{ev.repeat} {mark}",
                )
            elif ev.kind == "judging":
                progress.update(
                    task, description=f"[cyan]{ev.model}[/] judging {ev.test_id} #{ev.repeat}"
                )
            elif ev.kind == "unload":
                progress.update(task, description=f"[cyan]{ev.model}[/] unloaded")
            elif ev.kind == "warning":
                progress.console.print(f"[yellow]Warning ({ev.model}):[/] {ev.message}")

        try:
            run_id = run_suite(
                suite,
                server,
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
        except KeyboardInterrupt:
            progress.stop()
            err_console.print(
                f"[yellow]Stopped.[/] Finished results were saved to {escape(str(db))}. Run the "
                "same command again to carry on where this stopped."
            )
            raise typer.Exit(code=130) from None  # the usual exit code for Ctrl-C
        rows = store.results(run_id)
        summaries = summarise(rows)

    console.print(_summary_table(summaries))
    if len(suite.tests) < n_checks and len(summaries) <= MAX_SKILL_COLUMNS:
        console.print(_skills_table(summaries))
    if len(summaries) > 1:
        console.print(f"[bold]Best model:[/] {escape(describe_best(summaries))}\n", highlight=False)
    for s in summaries:
        if s.errors:
            first = next(r.error for r in rows if r.model == s.model and r.error)
            console.print(
                f"[red]{s.errors} of {s.answers} generations failed[/] on {s.model} "
                f"(counted as wrong). First error: {escape(first)}"
            )
        if s.cut_off:
            console.print(
                f"[yellow]Ran out of room:[/] {s.cut_off} of {s.answers} answers from {s.model} "
                "hit max_tokens and failed. Thinking models need a lot of it. Raise max_tokens in "
                "the suite, and num_ctx and timeout_s with it."
            )
        if ignored := _kept_thinking(suite, rows, s.model):
            console.print(
                f"[yellow]Kept thinking:[/] {s.model} thought before {ignored} answers although "
                "thinking was turned off. On llama.cpp, restart the server with "
                "`--reasoning-budget 0`."
            )
        if s.flaky_tests:
            console.print(
                f"[yellow]Flaky[/] on {s.model} (some repeats passed, some failed): "
                f"{', '.join(s.flaky_tests)}"
            )
        _print_hand_marks(s)
    if reused := sum(s.reused for s in summaries):
        console.print(
            f"Reused {reused} of {steps} results from earlier runs. "
            "Use --no-cache to measure them again."
        )
    console.print(f"Saved to [bold]{db}[/] as run [bold]{run_id}[/]")
    if _to_review(rows):
        where = "" if db == DEFAULT_DB else f' --db "{db}"'
        console.print(
            f"To read the failed answers and correct any wrong verdicts: "
            f"`quanterpretation review {run_id}{escape(where)}`"
        )


def _print_hand_marks(s: ModelSummary) -> None:
    if s.by_hand:
        console.print(
            f"[yellow]Marked by hand:[/] {s.by_hand} of the {s.passed} passed checks on "
            f"{escape(s.model)}. Pass rate {s.pass_rate:.1%}, or {s.raw_pass_rate:.1%} without "
            "them."
        )


def _to_review(rows: list[ResultRow], undo: bool = False) -> list[tuple[ResultRow, CheckResult]]:
    """Failed checks to look at (or hand-marked ones), model by model. Same answers count once."""
    found: dict[tuple[str, ...], tuple[ResultRow, CheckResult]] = {}
    for row in rows:
        if row.error is None:  # with no answer there's nothing to mark
            for check in row.checks:
                if check.by_hand if undo else not check.passed:
                    found.setdefault((row.model, *mark_key(row, check)), (row, check))
    models = list(dict.fromkeys(r.model for r in rows))
    return sorted(found.values(), key=lambda item: models.index(item[0].model))


def _printable(text: str) -> Text:
    """Model output as plain text, without control codes that could change the terminal."""
    return Text(
        "".join(c if c in "\n\t" or c.isprintable() else "\N{REPLACEMENT CHARACTER}" for c in text)
    )


def _ask(question: str) -> str:
    while True:
        reply = typer.prompt(f"{question} [y/n/q]", default="n", show_default=False)
        if (reply := reply.strip().lower()[:1]) in ("y", "n", "q"):
            return reply
        console.print("Type y for yes, n for no, or q to stop.")


@app.command()
def review(
    run_id: Annotated[
        str | None,
        typer.Argument(help="Run to review. Default: the latest run.", metavar="[RUN_ID]"),
    ] = None,
    model: Annotated[str | None, typer.Option("--model", help="Only this model's answers.")] = None,
    undo: Annotated[
        bool, typer.Option("--undo", help="Go through the answers you marked, to take marks back.")
    ] = False,
    db: Annotated[Path, typer.Option("--db", help="SQLite results file.")] = DEFAULT_DB,
) -> None:
    """Go through the failed answers and mark the ones that are actually correct."""
    try:
        chosen, _, rows = _load_run_or_latest(db, run_id)
        models = list(dict.fromkeys(r.model for r in rows))
        if model is not None and model not in models:
            _fail(f"Run {chosen} has no model called {model}. It has: {', '.join(models)}.")
        shown = [r for r in rows if model in (None, r.model)]
        items = _to_review(shown, undo)
        if not items:
            nothing = "answers marked by hand" if undo else "failed answers to review"
            console.print(f"Run {chosen} has no {nothing}.")
            return
        changed = 0
        with Store(db) as store:
            for i, (row, check) in enumerate(items, 1):
                label = Text(f"{i} of {len(items)}  {row.model}  {row.label(check)}", style="bold")
                console.print()
                console.print(label)
                console.print("[dim]Model's answer[/]")
                console.print(_printable(row.output or "(empty)"))
                console.print("[dim]Check[/]" if undo else "[dim]Why it failed[/]")
                console.print(_printable(check.detail))
                reply = _ask("Take the mark back?" if undo else "Is this answer actually correct?")
                if reply == "q":
                    break
                if reply == "y":
                    store.set_mark(row, check, correct=not undo)  # saved straight away
                    changed += 1
            after = summarise([r for r in store.results(chosen) if model in (None, r.model)])
    except StoreError as e:  # not RuntimeError: typer.Exit is one
        _fail(str(e))
    done = "Took back" if undo else "Saved"
    console.print(f"\n{done} {changed} mark{'' if changed == 1 else 's'}.")
    if not changed:
        return
    before = {s.model: s.pass_rate for s in summarise(shown)}
    for s in after:
        if s.pass_rate != before[s.model]:
            console.print(f"{escape(s.model)}: {before[s.model]:.1%} → {s.pass_rate:.1%}")
    console.print("Run `quanterpretation report` again to update the report.")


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
    try:
        chosen, run_info, rows = _load_run_or_latest(db, run_id)
    except StoreError as e:  # not RuntimeError: typer.Exit is one
        _fail(str(e))

    try:
        out.write_text(render_report(run_info, rows, max_memory), encoding="utf-8")
    except OSError as e:
        _fail(
            f"Can't write {out}: {e.strerror}. Check the folder exists and is writable, "
            "or pass a different --out path."
        )
    console.print(f"Saved report for run [bold]{chosen}[/] to [bold]{escape(str(out))}[/]")
    limit = f"Within {max_memory:g} GB" if max_memory is not None else "Best model"
    best = escape(describe_best(summarise(rows), max_memory))
    console.print(f"[bold]{limit}:[/] {best}", highlight=False)
    if open_browser and not webbrowser.open(out.resolve().as_uri()):
        console.print("[yellow]Couldn't open a browser.[/] Open the file yourself.")


MAX_SKILL_COLUMNS = 4  # more models than this don't fit across a terminal; the report has them


def _skills_table(summaries: list[ModelSummary]) -> Table:
    """What each model is good and bad at: one row per category."""
    table = Table(title="Skills", box=box.SIMPLE_HEAD, pad_edge=False, padding=(0, 1, 0, 0))
    table.add_column("Category", style="bold", no_wrap=True)
    for s in summaries:
        table.add_column(escape(s.model), justify="right", overflow="fold")
    for category in dict.fromkeys(c for s in summaries for c in s.category_pass_rates):
        rates = [s.category_pass_rates.get(category) for s in summaries]
        table.add_row(escape(category), *(_fmt(rate, ".0%") for rate in rates))
    return table


def _run_line(run: dict[str, Any]) -> str:
    started = datetime.fromisoformat(run["started_at"]).astimezone()
    return f"{run['id']}  {run['suite_name']}, {started.day} {started:%b %Y %H:%M}"


def _load_run_or_latest(
    db: Path, run_id: str | None
) -> tuple[str, dict[str, Any], list[ResultRow]]:
    # Opening a missing database would create an empty one.
    if not db.is_file():
        _fail(
            f"No results database at {db}. Run a suite first with `quanterpretation run`, "
            "or point to an existing one with --db."
        )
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
    if not rows:
        _fail(f"Run {chosen} stopped before saving any results. Run the suite again.")
    return chosen, run_info, rows


def _load_run(db: Path, run_id: str) -> tuple[dict[str, Any], list[ResultRow]]:
    if not db.is_file():
        _fail(f"No results database at {db}. Check the path.")
    with Store(db) as store:
        info, rows = store.get_run(run_id), store.results(run_id)
        if info is None or not rows:
            recent = "\n".join(f"  {_run_line(r)}" for r in store.recent_runs()) or "  (none)"
            problem = "isn't in" if info is None else "has no results in"
            _fail(f"Run {run_id} {problem} {db}. Recent runs there:\n{recent}")
    return info, rows


@app.command()
def compare(
    run_a: Annotated[str, typer.Argument(help="The earlier run.", metavar="RUN_A")],
    run_b: Annotated[str, typer.Argument(help="The later run.", metavar="RUN_B")],
    db: Annotated[Path, typer.Option("--db", help="SQLite results file.")] = DEFAULT_DB,
    db_b: Annotated[
        Path | None,
        typer.Option("--db-b", help="File that holds RUN_B, if it came from another machine."),
    ] = None,
) -> None:
    """Show what changed between two runs, for the models and tests they share."""
    try:
        info_a, rows_a = _load_run(db, run_a)
        info_b, rows_b = _load_run(db_b or db, run_b)
    except StoreError as e:  # not RuntimeError: typer.Exit is one
        _fail(str(e))
    result = compare_runs(rows_a, rows_b)
    for label, info in (("A", info_a), ("B", info_b)):
        env = json.loads(info["env_json"])
        backend = " ".join(filter(None, [info["backend"], env.get("backend_version")]))
        where = ", ".join(filter(None, [env.get("cpu"), backend]))
        console.print(f"[bold]{label}[/]  {escape(_run_line(info))}, {escape(where)}")
    if not result.changes:
        _fail(
            "These runs have no model and test in common, so there's nothing to compare. To "
            "compare different models, put them in one run and use `quanterpretation report`."
        )
    if info_a["suite_hash"] != info_b["suite_hash"]:
        console.print(
            "[yellow]Note:[/] the suite file changed between these runs. A test that kept its id "
            "but got a new prompt or check isn't the same test."
        )
    console.print(_comparison_table(result))
    for c in result.changes:
        for title, tests in (("Now fails", c.now_fails), ("Now passes", c.now_passes)):
            if tests:
                console.print(f"[bold]{title}[/] on {escape(c.after.model)}: {', '.join(tests)}")
    if not any(c.now_fails or c.now_passes for c in result.changes):
        console.print("Every test has the same result in both runs.")
    if result.skipped_tests:
        console.print(f"Only in one run, so not counted: {', '.join(result.skipped_tests)}")
    if result.skipped_models:
        console.print(f"Models only in one run: {', '.join(result.skipped_models)}")
    if any(c.before.by_hand or c.after.by_hand for c in result.changes):
        console.print(
            "[yellow]Note:[/] these pass rates include answers marked correct by hand, and a mark "
            "only counts for the exact answer it was given to."
        )
    if reused := sum(c.after.reused for c in result.changes):
        total = sum(c.after.answers for c in result.changes)
        console.print(
            f"[yellow]Note:[/] {reused} of {total} answers in B were reused from an earlier run, "
            "so their speeds aren't new. Run with --no-cache to measure again."
        )


def _comparison_table(result: Comparison) -> Table:
    def change(a: float | None, b: float | None, spec: str) -> str:
        return f"{_fmt(a, spec)} → {_fmt(b, spec)}"

    def cells(c: ModelChange) -> list[str]:
        a, b = c.before, c.after
        return [
            change(a.pass_rate, b.pass_rate, ".0%"),
            change(a.median_latency_s, b.median_latency_s, ".2f"),
            change(a.median_tokens_per_s, b.median_tokens_per_s, ".1f"),
            change(
                a.memory_bytes / 1e9 if a.memory_bytes else None,
                b.memory_bytes / 1e9 if b.memory_bytes else None,
                ".1f",
            ),
        ]

    n = len(result.shared_tests)
    table = Table(
        title="A → B",
        box=box.SIMPLE_HEAD,
        pad_edge=False,
        padding=(0, 1, 0, 0),
        caption=f"Based on the {n} test{'' if n == 1 else 's'} in both runs. Speeds are medians.",
    )
    table.add_column("Model", style="bold", overflow="fold")
    for heading in ("Pass rate", "Time (s)", "tok/s", "Mem (GB)"):
        table.add_column(heading, justify="right", no_wrap=True)
    for c in result.changes:
        table.add_row(escape(c.after.model), *cells(c))
    return table


def _kept_thinking(suite: Suite, rows: list[ResultRow], model: str) -> int:
    """Answers that came after thinking, from tests where thinking was turned off."""
    off = {t.id for t in suite.tests if suite.settings_for(t).think is False}
    return sum(
        1 for r in rows if r.model == model and r.test_id in off and r.thinking_s is not None
    )


def _summary_table(summaries: list[ModelSummary]) -> Table:
    table = Table(
        title="Summary",
        box=box.SIMPLE_HEAD,
        pad_edge=False,
        padding=(0, 1, 0, 0),
        caption="★ = no other model does as well on both speed and pass rate. Speeds are medians. "
        "TTFT counts thinking as the first tokens. Correct/min counts the time spent on wrong "
        "and failed answers too. ~ = estimated, not measured.",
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
            ("~" if s.memory_estimated else "")
            + _fmt(s.memory_bytes / 1e9 if s.memory_bytes else None, ".1f"),
        ]
        table.add_row(*cells)
    return table
