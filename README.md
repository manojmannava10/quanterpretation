# Quanterpretation

Which local LLM, at which quantisation, gives the best results on **your** tasks, on **your**
hardware? Quanterpretation runs your own YAML test prompts against Ollama models and records
answer quality, speed and memory.

> Status: milestones 1 to 3 are done (running suites, scoring, metrics and the HTML report).
> Milestone 4 is under way: the starter suite is done; more features and a PyPI release are next. See `CONTEXT.md` for the full spec and roadmap.

## Quick start

```sh
ollama pull llama3.2:3b-instruct-q4_K_M
ollama pull llama3.2:3b-instruct-q8_0

uv run quanterpretation models
uv run quanterpretation init                           # copies starter.yaml into this folder
uv run quanterpretation run starter.yaml --all         # tests every model you have
uv run quanterpretation report --open                  # see the latest run in your browser
```

Results go to `./quanterpretation.db` (SQLite; change it with `--db`). Running the same suite again
reuses finished results; pass `--no-cache` to measure again.

> **Warning:** `python_tests` checks run code written by the model on your machine. They use a temp
> folder, `python -I` and a timeout, but this is **not a security sandbox**. The code runs as you.

## The starter suite

`quanterpretation init` gives you 15 ready-made tests: extraction, JSON output, coding, reasoning and
following instructions. Some are easy and some are hard, so weak and strong models get different
scores. It never replaces a `starter.yaml` you've already edited.

It shows how models do on our questions, not on your work. For an answer you can rely on, swap in
prompts you really use. The comments at the top of the file explain the four kinds of check.

## The report

`quanterpretation report` writes `report.html`: a quality vs. speed chart, a sortable leaderboard,
pass rates by category, every answer with the reason it passed or failed, and any flaky tests. It's
one file that works offline. It also answers two questions directly:

- **Which model should I use in X GB?** Type a limit on the page, or pass `--max-memory 8` to get the
  answer in the terminal too. It picks the most accurate model that fits; ties go to the faster one.
- **What does a smaller quant cost me?** If you ran one model at two or more quant levels, you'll see
  the memory and time saved, and exactly which of your tests the smaller one loses or gains.

```sh
uv run quanterpretation report                         # latest run
uv run quanterpretation report RUN_ID --out other.html # an older run (`run` prints its id)
```

The file contains the models' full answers, your test names and your machine's specs, so check it
before sharing it.

## Reading the summary

| Column | Meaning |
|---|---|
| ★ | On the Pareto frontier: no other model does as well on both speed and pass rate |
| Correct/min | Right answers per minute: pass rate x (60 / average seconds per test) |
| TTFT | Time to first token: how long until the answer starts |
| Time | Median seconds for a whole answer |
| Mem | Memory the loaded model uses |

## Development

```sh
uv sync                    # install dependencies
uv run pytest              # unit tests, Ollama mocked with respx
uv run pytest -m ollama    # optional live test against a running Ollama
uv run ruff check . && uv run ruff format --check .
```
