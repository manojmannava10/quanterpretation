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

| Command | What the model has to do |
|---|---|
| `quanterpretation init` | **starter**: 15 short general tests, one thing each. A good example to copy from |
| `quanterpretation init developer` | Fix bugs, write code and SQL, read logs and docs, sort issues, write commit messages |
| `quanterpretation init support` | Read emails, sort tickets, apply a refund policy, answer from a help page, write replies |
| `quanterpretation init office` | Meeting notes, calendars, expenses, a staff handbook, short messages, small scripts |
| `quanterpretation init analyst` | SQL, small data functions, reading tables, statistics, report sentences |

**Each job suite covers the same 12 skills in 8 or 9 prompts:** extraction, classification, structured
output, questions about a document, reasoning, math, coding, writing, following instructions,
languages, honesty (saying so when something isn't there) and trick resistance (ignoring orders
hidden in a text). One answer is checked for several things, so you get about 40 results from a
short run: about 15 to 30 seconds for a 3B model on an M2 Pro, and 1 to 2
minutes for a 12B one.

`init` copies a YAML file into your folder for you to run and edit, and never replaces one you've
already edited. Some checks are easy and some are hard, so weak and strong models get different
scores. For scale, across the four suites Llama 3.2 3B passed 52% (q4) and
53% (q8) of the checks, Llama 3.1 8B 70%, Qwen 3 8B 76%, and Gemma 3 12B 82%.

Thinking models such as Qwen 3 are much slower: 4 to 9 minutes per suite here. If one is still
thinking when it reaches `max_tokens`, it gives no answer, and the summary tells you. Raise
`max_tokens` then, and `num_ctx` and `timeout_s` with it. To see what thinking buys you, run the
suite once as it is and once with `--no-think`, which turns thinking off. If a model thinks
anyway, the summary says so.

They show how models do on our questions, not on your work. With 2 to 7 checks per skill, a
skill's score is a hint, not proof. For an answer you can rely on, swap in prompts you really use.
The comments at the top of `starter.yaml` explain the kinds of check.

### Checking several things in one answer

Use `checks` instead of `check`. Every check counts as one point, for its own category:

```yaml
- id: refund-email
  prompt: |
    Reply with 2 lines, "Queue: <billing or delivery>" and "Refund: $<amount>". ...
  checks:
    - name: queue
      category: classification
      check: {type: regex, pattern: 'Queue: billing'}
    - name: refund
      category: math
      check: {type: regex, pattern: 'Refund: \$42\b'}
```

`llm_judge` can't be one of several checks; give it a test of its own.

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

![Report: quality against speed, a leaderboard, and pass rates for 12 skills](docs/report.png)

`quanterpretation report` writes `report.html`: a quality vs. speed chart, a sortable leaderboard,
pass rates by category, every answer with the reason it passed or failed, a list of the failed answers, and any flaky
tests. It's one file that works offline. It also answers three questions directly:

- **Which model should I use in X GB?** Type a limit on the page, or pass `--max-memory 8` to get the
  answer in the terminal too. It picks the most accurate model that fits; ties go to the faster one.
- **What does a smaller quant cost me?** If you ran one model at two or more quant levels, you'll see
  the memory and time saved, and exactly which of your checks the smaller one loses or gains.
- **Is that difference real, or just luck?** If a faster or smaller model did about as well, the
  report says so. If a gap could be luck, it tells you that you need more tests to be sure. `run`
  prints this too.

```sh
quanterpretation report                         # latest run
quanterpretation report RUN_ID --out other.html # an older run (`run` prints its id)
```

The file contains the models' full answers, your test names and your machine's specs, so check it
before sharing it.

## When a check gets it wrong

Checks can fail an answer that's right, for example because of its formatting. To go through a run's
failed answers and mark the right ones:

```sh
quanterpretation review                # latest run; or pass a RUN_ID, or --model NAME
quanterpretation review --undo         # take marks back
quanterpretation report                # make the report again with the new scores
```

For each failed answer you see what the model wrote and why the check failed it, then type `y` if it's
actually correct. Marks are saved as you go. They count in every score, and the report also shows the
pass rate without them. A mark belongs to that exact answer: later runs that reuse the answer keep it,
but if the prompt, settings or answer change, it no longer counts. If you change what a check expects,
take back marks that no longer apply. If the same check keeps getting it wrong, fix the check.

## Comparing two runs

```sh
quanterpretation compare RUN_A RUN_B                    # e.g. before and after an update
quanterpretation compare RUN_A RUN_B --db-b laptop.db   # RUN_B came from another machine
```

Shows how pass rate, speed and memory changed for each model, and which checks now pass or fail. Only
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
- llama.cpp doesn't report memory use, so it's estimated from the model file: the weights, the
  KV cache for the server's context (`-c`), and working space. It's marked `~` in the terminal and
  "estimate" in the report. If the server runs on another machine, the file can't be read, so
  only the file's size is shown ("file size"), and the context needs more on top.
- `--no-think` sends `enable_thinking: false` to the chat template. Some models ignore it; then
  start the server with `--reasoning-budget 0`.
- To `compare` with an Ollama run, start the server with the same model name: `--alias NAME`.

## How much memory will a model need?

```sh
quanterpretation estimate model-q4_K_M.gguf          # a GGUF file
quanterpretation estimate llama3.1:8b --context 8192 # or an Ollama model
```

This reads the model file and shows the memory llama.cpp needs at different context sizes:
the weights, the KV cache (the model's memory of the conversation, which grows with the
context), and working space. Nothing is loaded, so it's instant. The weights and KV cache come
straight from the file and match llama-server's own figures. Working space is a rough rule, so
the total can be off by a few percent. It assumes llama-server's defaults: 4 slots (`--slots`)
and an f16 cache.

## Reading the summary

| Column | Meaning |
|---|---|
| ★ | On the Pareto frontier: no other model does as well on both speed and pass rate |
| Correct/min | Right answers per minute: pass rate x (60 / average seconds per answer). Time spent on wrong and failed answers counts. The report also shows it as time per correct answer |
| TTFT | Time to first token. For a thinking model that's the start of its thinking; the report also says how long it thought |
| Time | Median seconds for a whole answer, thinking included |
| Mem | Memory the loaded model uses (`~`: estimated, on llama.cpp) |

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
