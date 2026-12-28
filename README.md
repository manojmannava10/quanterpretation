# Quanterpretation

Which local LLM, at which quantisation, gives the best results on **your** tasks, on **your**
hardware? Quanterpretation runs your own YAML test prompts against Ollama or llama.cpp models
and records answer quality, speed and memory.

![Terminal: init creates a suite, run tests two models, report names the best one](docs/demo.gif)

*A real run on an M2 Pro with 16 GB. The two minutes of testing are sped up.*

## Why this exists

> The list of models and the information about what they're good at is just too splintered and
> spread out. [...] I can't realistically try them all.
>
> [Hacker News, September 2026](https://news.ycombinator.com/item?id=49751471)

> I wish there was a better metric like intelligence per second that couldn't be gamed by quantizing
> models or doing the math slightly wrong to go faster.
>
> [Hacker News, December 2026](https://news.ycombinator.com/item?id=50957359)

Public leaderboards test someone else's questions, usually on someone else's hardware. Speed tools
don't check whether the answers are right. A smaller quant is faster and needs less memory, but is
it still good enough for what you do? This tool measures both sides at once, on your own prompts, and
counts **correct answers per minute**, so a model can't win by being fast and wrong.

## Quick start

You need [Ollama](https://ollama.com) running (or [llama.cpp](#using-llamacpp)) and
[uv](https://docs.astral.sh/uv/). It's built and tested on macOS. On Linux only the unit tests
have been run, and Windows is untested.

```sh
uv tool install quanterpretation         # or: pipx install quanterpretation

ollama pull llama3.2:3b-instruct-q4_K_M
ollama pull llama3.2:3b-instruct-q8_0

quanterpretation init                    # copies starter.yaml into this folder
quanterpretation run starter.yaml --all  # tests every model you have
quanterpretation report --open           # see the latest run in your browser
```

Results go to `./quanterpretation.db` (SQLite; change it with `--db`). Running the same suite again
reuses finished results; pass `--no-cache` to measure again.

> **Warning:** `python_tests` checks run code written by the model on your machine. They use a temp
> folder, `python -I` and a timeout, but this is **not a security sandbox**. The code runs as you.

## Ready-made suites

| Command | Tests |
|---|---|
| `quanterpretation init` | **starter**: 15 general tests. Extraction, JSON output, coding, reasoning, following instructions |
| `quanterpretation init developer` | 13 tests: fixing bugs, writing functions, SQL, reading logs and errors |
| `quanterpretation init support` | 14 tests: sorting tickets, applying a refund policy, answering from a help page, replies |
| `quanterpretation init office` | 14 tests: meeting notes, invoices, calendars, expenses, short messages |
| `quanterpretation init analyst` | 14 tests: SQL, small data functions, reading tables, statistics |

Each one copies a YAML file into your folder for you to run and edit, and never replaces one you've
already edited. Some tests are easy and some are hard, so weak and strong models get different
scores. For scale, a 3B model passes about 35% to 50% of the job suites.

They show how models do on our questions, not on your work. For an answer you can rely on, swap in
prompts you really use. The comments at the top of `starter.yaml` explain the kinds of check.

## Letting a model judge

Some answers, like summaries, have no single right wording. For those, `llm_judge` asks another
model whether the answer meets your rubric:

```yaml
check:
  type: llm_judge
  judge_model: qwen3:14b
  rubric: Pass if the summary mentions the Friday deadline and the budget cut.
```

Use the strongest judge you can run, ideally one you aren't testing. Judges make mistakes: in our
small check, a 3B model got 2 or 3 of 13 verdicts wrong. Read the reasons in the report, which marks
judged tests, and use an exact check wherever one works. Judging happens at the end of a run, so it
doesn't affect the timings.

## The report

![Report: quality against speed, a leaderboard, and what the smaller quant loses](docs/report.png)

`quanterpretation report` writes `report.html`: a quality vs. speed chart, a sortable leaderboard,
pass rates by category, every answer with the reason it passed or failed, and any flaky tests. It's
one file that works offline. It also answers two questions directly:

- **Which model should I use in X GB?** Type a limit on the page, or pass `--max-memory 8` to get the
  answer in the terminal too. It picks the most accurate model that fits; ties go to the faster one.
- **What does a smaller quant cost me?** If you ran one model at two or more quant levels, you'll see
  the memory and time saved, and exactly which of your tests the smaller one loses or gains.

```sh
quanterpretation report                         # latest run
quanterpretation report RUN_ID --out other.html # an older run (`run` prints its id)
```

The file contains the models' full answers, your test names and your machine's specs, so check it
before sharing it.

## Comparing two runs

```sh
quanterpretation compare RUN_A RUN_B                    # e.g. before and after an update
quanterpretation compare RUN_A RUN_B --db-b laptop.db   # RUN_B came from another machine
```

Shows how pass rate, speed and memory changed for each model, and which tests now pass or fail. Only
models (matched by name) and tests that are in both runs count.

## Using llama.cpp

Start one `llama-server` per model, then pass their addresses:

```sh
llama-server -m model-q4_K_M.gguf --port 8080 -c 8192
llama-server -m model-q8_0.gguf   --port 8081 -c 8192

quanterpretation run starter.yaml --all --backend llamacpp \
  --url http://localhost:8080,http://localhost:8081
```

- All the servers' models stay in memory during the run. If they don't fit together, test them one at
  a time.
- llama.cpp doesn't report memory use, so that column is empty.
- To `compare` with an Ollama run, start the server with the same model name: `--alias NAME`.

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

`CONTEXT.md` is the full spec, and `COMPETITORS.md` compares other tools.

To release: set the version with `uv version X.Y.Z`, push, then publish a GitHub release tagged
`vX.Y.Z`. That tests, builds and uploads to PyPI (`.github/workflows/publish.yml`).

## License

[MIT](https://github.com/manojmannava10/quanterpretation/blob/main/LICENSE). Reports include
[Plotly.js](https://github.com/plotly/plotly.js), also MIT.
