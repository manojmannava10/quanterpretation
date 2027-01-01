# Quanterpretation — Project Context

> Build context for an AI coding assistant (or a human). Read this whole file before writing code.
> Product name: Quanterpretation. The package and command are `quanterpretation`. (Formerly "quantbench".)

---

## 1. What we're building

A command-line tool that answers one question:

**"Which local LLM and which quantisation gives the best results on *my* tasks, on *my* hardware?"**

The user writes a YAML file of test prompts taken from their real work, each with an automatic way to check the answer. The tool runs every test against every chosen model (via Ollama or a llama.cpp server). It records answer quality, speed, and memory use, then produces an HTML report. The report's main chart plots **quality vs. speed** and highlights the **Pareto frontier**: the models that no other model beats on both quality and speed at once.

### The problem (real demand)

- *"The list of models and the information about what they're good at is just too splintered and spread out… I can't realistically try them all."* — [HN, Sep 2026](https://news.ycombinator.com/item?id=49751471)
- *"I wish there was a better metric like intelligence per second that couldn't be gamed by quantizing models."* — [HN, Dec 2026](https://news.ycombinator.com/item?id=50957359)

### How existing tools fall short

See `COMPETITORS.md` for the competitor table and ideas.

**Quanterpretation's difference:** quality *and* speed, on the user's own tasks and hardware, across quantisation levels, in one report.

---

## 2. Goals and non-goals

### Goals (v1)
- Run a YAML test suite against N local models.
- Score answers automatically (deterministic checks first; LLM judge optional).
- Measure speed and memory accurately (warm-up, repeats, fixed seed).
- Store all results in SQLite so runs can be compared later.
- Generate a single self-contained `report.html` with charts.
- Ship a starter test suite so the tool is useful out of the box.
- Installable with `pipx install quanterpretation` / `uv tool install quanterpretation`.

### Non-goals (v1)
- No GUI or web server (the HTML report is static).
- No cloud/API models (OpenAI, Anthropic, etc.). This may come later via the backend interface.
- No model downloading/management. The user pulls models with Ollama themselves.
- No secure sandbox for code execution (see §9). It runs locally, for the user's own tests.

---

## 3. Tech stack

| Concern | Choice | Why |
|---|---|---|
| Language | Python 3.11+ | Ecosystem, user familiarity |
| Packaging / env | `uv`, `pyproject.toml`, `src/` layout | Fast, modern |
| CLI | `typer` | Simple, typed |
| Terminal output | `rich` | Progress bars, tables |
| HTTP | `httpx` (sync is fine for v1) | Streaming support, easy to mock |
| Config validation | `pydantic` v2 | Clear errors for bad YAML |
| YAML | `pyyaml` | Standard |
| JSON schema checks | `jsonschema` | For the `json_schema` scorer |
| Storage | `sqlite3` (stdlib) | Zero setup |
| Report | `jinja2` template + Plotly.js (basic build, inlined) | One portable HTML file |
| Tests | `pytest`, `respx` (mock httpx) | No real model needed in CI |
| Lint/format | `ruff` | One tool |

---

## 4. Architecture

```
tests.yaml ──► loader (pydantic) ──► runner ──► backend (Ollama | llama.cpp)
                                       │
                                       ├──► scorers (exact, regex, json_schema, python_tests, llm_judge)
                                       │
                                       └──► store (SQLite) ──► report (Jinja2 + Plotly) ──► report.html
```

### Directory layout

```
quanterpretation/
├── pyproject.toml
├── README.md
├── src/quanterpretation/
│   ├── __init__.py
│   ├── cli.py            # typer app: init, models, run, report, compare
│   ├── presets.py        # finds the ready-made suites for `init`
│   ├── suites/
│   │   └── starter.yaml  # ready-made suite, shipped in the package
│   ├── config.py         # pydantic models for the suite YAML
│   ├── runner.py         # loops models × tests × repeats, warm-up, timing
│   ├── metrics.py        # aggregation, quality-per-minute, Pareto frontier
│   ├── insights.py       # best model within a memory limit, quant ladder
│   ├── gguf.py           # memory a GGUF model needs, from its header
│   ├── store.py          # SQLite schema + read/write
│   ├── environment.py    # machine specs saved with each run
│   ├── backends/
│   │   ├── base.py       # Backend protocol + GenerationResult dataclass
│   │   ├── ollama.py
│   │   └── llamacpp.py
│   ├── scorers/
│   │   ├── base.py       # Scorer protocol + ScoreResult
│   │   ├── exact.py
│   │   ├── regex.py
│   │   ├── json_schema.py
│   │   ├── python_tests.py
│   │   ├── extract.py    # pulls code or JSON out of an answer
│   │   └── llm_judge.py
│   └── report/
│       ├── render.py
│       ├── template.html.j2
│       └── plotly-basic.min.js  # vendored chart library
├── suites/
│   ├── smoke.yaml        # quick check
│   └── mixed.yaml        # harder, uses every scorer
└── tests/                # pytest, uses respx to fake backends
```

### Core interfaces

```python
@dataclass
class GenerationResult:
    text: str
    prompt_tokens: int
    output_tokens: int
    ttft_s: float | None        # time to first token, thinking or answer (streaming)
    total_s: float              # wall-clock end to end
    load_s: float | None        # model load time if reported
    tokens_per_s: float         # output_tokens / generation time
    memory_bytes: int | None    # model memory footprint if available
    thinking_s: float | None    # first thinking token to first answer token; None = didn't think
    memory_estimated: int       # 0: measured, 1: the model file's size, 2: estimated from the file
    memory_gpu_bytes: int | None  # how much of memory_bytes is in GPU memory, if known
    raw: dict                   # backend's raw response for debugging

class Backend(Protocol):
    name: str
    def list_models(self) -> list[ModelInfo]: ...
    def generate(self, model: str, prompt: str, system: str | None,
                 options: GenOptions) -> GenerationResult: ...
    def unload(self, model: str) -> None: ...   # free memory between models

@dataclass
class ScoreResult:
    passed: bool
    score: float        # 0.0–1.0 (binary scorers use 0 or 1)
    detail: str         # why it failed, shown in the report

class Scorer(Protocol):
    def score(self, output: str, check: CheckConfig) -> ScoreResult: ...
```

---

## 5. Backends

### Ollama (primary, build first)
Default base URL `http://localhost:11434`. **Verify field names against current Ollama API docs before relying on them.**

- `GET /api/tags`: installed models. `details` includes `parameter_size`, `quantization_level`, and `family`.
- `POST /api/chat` (or `/api/generate`) with `options: {temperature, seed, num_ctx, num_predict}`.
  - Non-streaming responses include `total_duration`, `load_duration`, `prompt_eval_count`, `prompt_eval_duration`, `eval_count`, and `eval_duration` (**nanoseconds**).
  - For **time to first token**, use `stream: true` and time the first chunk with content or `thinking`. The final chunk still carries the duration fields.
  - Thinking models stream `message.thinking` before `message.content`. Record how long they think separately (§9.5).
  - `think: false` turns thinking off. `think: true` is an error for a model that can't think, so it's only sent to models whose `/api/show` capabilities include `thinking`.
- `GET /api/ps`: loaded models, including `size` and `size_vram`. Use these for memory: `size` is the
  footprint, and `size_vram < size` means part of the model spilled into system RAM (the report shows
  "N% on GPU"). `size_vram: 0` means it ran on the CPU (the report shows "on CPU"). `/api/ps` always
  names the tag, so a model asked for as `llama3.2` is listed as
  `llama3.2:latest`; match names with `:latest` added to an untagged name.
- Unload a model by sending a request with `keep_alive: 0`.

### llama.cpp server (second)
- Use `POST /v1/chat/completions` with `stream: true`, which applies the model's chat template (`/completion` doesn't). The last chunk has `usage` and `timings` (`prompt_n`, `prompt_ms`, `predicted_n`, `predicted_ms`, `predicted_per_second`).
- Send `cache_prompt: false`, or repeats look too fast.
- `GET /v1/models`: name, size, quant and context size. `GET /props`: `build_info`.
- A server usually hosts one model, so each server URL is one model. `--url` takes several, separated by commas. All of them stay loaded during the run.
- The server fixes the context size when it starts, so `run` checks it against the suite's `num_ctx` first.
- Thinking arrives as `delta.reasoning_content` before `delta.content`. `think` is sent as `chat_template_kwargs: {"enable_thinking": ...}`, which some templates ignore (§9.5).
- Memory use isn't reported, so it's estimated from the model file (`gguf.py`): `/props` gives `model_path` and `total_slots`, and the context is `/v1/models`' `n_ctx`. If the file isn't on this machine, the file size from `/v1/models` stands in. Either way it's marked as an estimate everywhere it's shown.

### Memory estimates (`gguf.py`, `estimate` command)
- Read only the GGUF header: architecture, `block_count`, `attention.head_count(_kv)`, `key_length`/`value_length` (default: `embedding_length / head_count`), `sliding_window`. Tokenizer arrays are skipped.
- Total = file size (the weights) + KV cache + working space.
- KV cache per layer = context × KV heads × (key + value length) × 2 bytes (f16). Sliding-window layers hold `min(context, window × slots + 512)` tokens. Where the file doesn't mark which layers slide, use the known pattern (Gemma 3: one in six is global, Gemma 2: one in two, Cohere 2: one in four); for any other model, count every layer in full, which overestimates.
- Working space ≈ 128 MiB + 24 KiB per token of context: a rough rule measured on Metal.
- Checked against llama-server b13368's log for Llama 3.1 8B, Llama 3.2 3B (q4, q8), Qwen 3 8B and Gemma 3 12B: the KV cache is exact, and the total is within 2% from 4k to 32k of context.

---

## 6. Test suite format (YAML)

```yaml
suite: my-tasks
defaults:
  temperature: 0
  seed: 42
  max_tokens: 512
  num_ctx: 4096
  repeats: 3          # runs per test per model (for variance)
  timeout_s: 120
  think: false        # optional: thinking on or off; left out = the model's default

tests:
  - id: extract-invoice-total
    category: extraction
    prompt: |
      Extract the total amount from this invoice. Reply with only the number.
      INVOICE #1042 ... Subtotal: 180.00  Tax: 14.40  TOTAL: 194.40
    check:
      type: regex
      pattern: '^\s*\$?194\.40\s*$'

  - id: capital-exact
    category: knowledge
    prompt: "What is the capital of Australia? One word."
    check:
      type: exact
      expected: "Canberra"
      normalize: true        # strip, lowercase, drop trailing punctuation

  - id: person-json
    category: structured-output
    prompt: "Return JSON with keys name (string) and age (int) for: 'Ana, 31'. JSON only."
    check:
      type: json_schema
      extract: true          # pull the first {...} block / strip ```json fences
      schema:
        type: object
        required: [name, age]
        properties:
          name: {type: string}
          age: {type: integer}

  - id: fizzbuzz
    category: coding
    prompt: "Write a Python function fizzbuzz(n) returning 'Fizz', 'Buzz', 'FizzBuzz' or str(n). Code only."
    check:
      type: python_tests
      tests: |
        assert fizzbuzz(3) == "Fizz"
        assert fizzbuzz(5) == "Buzz"
        assert fizzbuzz(15) == "FizzBuzz"
        assert fizzbuzz(7) == "7"

  - id: summarise-email
    category: summarisation
    prompt: "Summarise in one sentence: ..."
    check:
      type: llm_judge
      judge_model: "qwen3:14b"     # any installed model
      rubric: "Pass if the summary mentions the deadline (Friday) and the budget cut. One sentence only."
```

**Several checks on one answer:** a test can have `checks` instead of `check`. Each entry has a `name`, an optional `category` (default: the test's) and a `check`:

```yaml
  - id: refund-email
    category: support
    prompt: "..."
    checks:
      - {name: queue, category: classification, check: {type: regex, pattern: 'Queue: billing'}}
      - {name: refund, category: math, check: {type: regex, pattern: 'Refund: \$42\b'}}
```

Every check counts as one point. `llm_judge` can't be used in `checks`, because its verdicts come later than the others.

Per-test fields can override any `defaults` value. Validate everything with pydantic and give clear error messages (test id + field).

---

## 7. Scorers

| Type | Behaviour |
|---|---|
| `exact` | Compare to `expected` after optional normalisation. Allow a list of accepted answers. |
| `regex` | `re.search` with `pattern`; optional `flags`. |
| `json_schema` | Optionally extract JSON from fences/prose, then parse it and validate with `jsonschema`. Report the parse or validation error in `detail`. |
| `python_tests` | Extract the code block, write code + tests to a temp dir, and run `python -I` in a subprocess with a timeout. It passes if the exit code is 0; on failure, capture stderr into `detail`. |
| `llm_judge` | Ask `judge_model` to return JSON `{"pass": bool, "reason": str}` against the rubric, at temperature 0. Mark judge-scored results as such in the report. Answers are saved first and judged at the end of the run, when no tested Ollama model is loaded, so judging can't affect speed or memory numbers. Verdicts are reused if the answer, prompt, rubric and judge are the same. |

Scorers must never crash the run. Any exception becomes `passed=False` with the error in `detail`.

---

## 8. Metrics and the key chart

Per **model** (aggregated over tests × repeats):

- **Pass rate**: checks passed / total checks (0–1). A test with one `check` counts as one, a test with `checks` as one per check. Also report it per category of check.
- **Median tokens/sec**: generation speed.
- **Median TTFT**: responsiveness.
- **Median end-to-end latency per test**
- **Memory footprint**: from `/api/ps` while loaded.
- **Correct answers per minute** (headline "quality per second" metric):
  `pass_rate × (60 / mean_end_to_end_seconds_per_test)`
  Rationale: it rewards a model that is both right and fast, and a fast but wrong quantisation can't game it.
  Wrong answers and failed generations count in that time. The report also shows it the other way round, as **time per correct answer** (`60 / correct_per_min`). Unlike tokens/s, neither depends on the tokenizer.
- **Consistency**: the share of tests where every repeat gave the same pass/fail. Flag flaky tests.

**Pareto frontier:** treat each model as a point (x = median latency, lower is better; y = pass rate, higher is better). A model is on the frontier if no other model is at least as good on both and strictly better on one. Unit-test this function carefully.

**Too close to call:** a sign test on the checks that only one of two models solves. If a coin would split them at least that unevenly 5% of the time or more, the gap could be luck. Repeats count once, because at temperature 0 they're nearly the same answer. Checks on the same answer aren't fully independent, so the test is a guide, not proof. If the pass rates are also within 5 points, the recommendation says the faster or smaller model is a good pick too; with a bigger gap it says the better model is probably better, but not proven. The leaderboard and the quant ladder show it as well.

---

## 9. Measurement rules (correctness matters most here)

1. **Warm-up:** before timing a model, send one throwaway request so load time doesn't pollute results. Record load time separately.
   - **Fresh model per repeat round:** run repeats in rounds (every test once, then every test again) and reload the model before each round. Ollama remembers recent prompts, even with other prompts in between, so later repeats would otherwise be unrealistically fast. Within a round, group tests by `num_ctx`, because changing it reloads the model.
2. **One model loaded at a time:** unload the previous model before switching so memory and speed numbers are clean.
3. **Determinism:** default to `temperature: 0` and a fixed `seed`, but still run `repeats` times. Local inference isn't fully deterministic.
4. **Use medians**, not means, for timing. Show min/max or the interquartile range in the report.
5. **Same settings for all models:** same `num_ctx`, `max_tokens`, and system prompt. Record them in the run metadata.
   - **Thinking models:** their thinking counts towards `max_tokens`, speed and time, but isn't part of the answer that gets checked. If one runs out before it answers, the result, the run summary and the leaderboard say so. The ready-made suites allow 3072 tokens; other models stop much sooner, so it costs them nothing.
   - TTFT is the first token of either kind, so it measures how quickly the model starts, like for any other model. How long it thought before answering is recorded separately (`thinking_s`) and shown in the leaderboard.
   - `think: false` (or `run --no-think`) turns thinking off. Don't trust the flag: if thinking still arrives, the run summary says so.
6. **Record the environment:** OS, CPU, RAM, GPU/Apple chip (`sysctl -n machdep.cpu.brand_string` on macOS), and backend version. Store this with every run.
7. **Code execution warning:** `python_tests` runs model-written code on the user's machine. Use a temp dir, `python -I`, a timeout, and no network-dependent tests. Document clearly that it is **not a security sandbox**.

---

## 10. Storage (SQLite)

```sql
runs(id TEXT PK, started_at TEXT, suite_name TEXT, suite_hash TEXT,
     backend TEXT, env_json TEXT, settings_json TEXT)
results(id INTEGER PK, run_id TEXT, model TEXT, quant TEXT, param_size TEXT,
        test_id TEXT, category TEXT, repeat INTEGER,
        passed INTEGER, score REAL, detail TEXT, scorer TEXT,
        output TEXT, prompt_tokens INTEGER, output_tokens INTEGER,
        ttft_s REAL, total_s REAL, tokens_per_s REAL, memory_bytes INTEGER,
        error TEXT, cached_prompt_tokens INTEGER, load_s REAL,
        settings_hash TEXT, reused INTEGER, verdict_key TEXT,
        checks_json TEXT,     -- tests with several checks: [{name, category, scorer, passed, detail}]
        thinking_s REAL, memory_estimated INTEGER, memory_gpu_bytes INTEGER)
```

```sql
hand_marks(scope TEXT, test_id TEXT, check_name TEXT, answer_hash TEXT)  -- all four: PK
```

**Hand marks:** `review` lets the user mark a failed check as actually correct. `results` always keeps the check's own verdict; `Store.results()` applies the marks when it reads a run, so they can be undone and the pass rate without them stays known. A mark belongs to one check on one exact answer: `scope` is the settings hash (or the run id if there is none), `check_name` is empty for a test's only check, and `answer_hash` is the SHA-256 of the output. Answers that failed to generate can't be marked.

For a test with several checks, `passed` means that all of them passed, and `score` is the share that did.

Default location: `./quanterpretation.db`, overridable with `--db`. Results are written as they come in, so a crashed run keeps partial data. **Caching:** skip a (model, test, repeat, settings-hash) combo already in the DB unless `--no-cache` is passed. The settings hash covers everything that affects the output or its speed: prompt, system prompt, options (`think` only when it's set, so results saved before it existed stay reusable), model digest, backend version and URL, CPU and GPU. Reused results are copied into the new run, marked `reused`, and scored again with the current check. Failed generations are always retried.

---

## 11. CLI

```
quanterpretation models                         # list installed models with size + quant
quanterpretation run SUITE.yaml [--models m1,m2 | --all] [--repeats N]
                          [--backend ollama|llamacpp] [--url URL]
                          [--db PATH] [--no-cache] [--think | --no-think]
quanterpretation report [RUN_ID] [--out report.html] [--open]   # default: latest run
                          [--max-memory GB]     # best model within a limit
quanterpretation review [RUN_ID] [--model NAME]  # mark failed answers that are actually correct
                          [--undo] [--db PATH]  # --undo: take marks back
quanterpretation compare RUN_A RUN_B            # e.g. same suite, different machines
                          [--db PATH] [--db-b PATH]   # --db-b: RUN_B's file, if it's another one
quanterpretation estimate MODEL [--context N] [--slots N]  # memory from a .gguf or Ollama model
quanterpretation init [PRESET]                  # copy a ready-made suite into cwd (default: starter)
```

While a run is in progress, show a `rich` progress bar (model × test). When it finishes, print a summary table: model, pass rate, tok/s, latency, correct/min, and a ★ for models on the Pareto frontier. With two or more models, the recommendation from §12.7 follows.

---

## 12. Report (`report.html`)

Make it a single self-contained file. It should be clean and readable, look good in screenshots for the README, and support both light and dark themes.

1. **Header:** suite name, date, machine specs, and settings.
2. **Headline chart:** scatter of pass rate (y) vs. median latency (x). Bubble size is memory. Frontier models are highlighted and connected with a line. Hovering shows model, quant, and metrics.
3. **Leaderboard table:** sortable, with the columns from §11.
4. **Category breakdown:** heatmap of categories × models by pass rate. `run` prints the same as a table if the suite has several checks per answer.
5. **Test × model grid:** pass/fail cells. Clicking a cell shows the model's output and the scorer's `detail`, for every check. Below it, **Failed answers** lists every failed answer next to why it failed, grouped by model.
6. **Flaky tests:** a list of checks whose result changed between repeats.
7. **Best model for your memory:** a one-line answer for a memory limit the reader can change. Picks the highest pass rate that fits; ties go to the lower median latency. Models with nothing right or no memory reading are never picked. If a faster or smaller model may be just as good, it's named too (see "Too close to call" in §8).
8. **Quant ladder:** the same model at different quant levels, each compared with the largest: memory, time, and which checks it loses or gains. A check counts as passed if more than half of its repeats passed. Models are matched by name with the quant suffix removed.

---

## 13. Ready-made suites (`src/quanterpretation/suites/`)

**`starter.yaml`**: about 15 tests across 5 categories, all automatically checkable without an LLM judge:
- **extraction** (3): numbers, dates, and names from messy text → `regex`/`exact`
- **structured-output** (3): JSON with a schema → `json_schema`
- **coding** (4): small Python functions → `python_tests`
- **reasoning** (3): short arithmetic and logic puzzles with one right answer → `exact`
- **instruction-following** (2): "reply in exactly 3 bullet points" style → `regex`

**Suites by job:** `developer`, `support`, `office` and `analyst`. The goal is the most information for the least waiting: every job suite covers the same 12 skills with 8 or 9 prompts, about 40 checks, and `repeats: 1`. All are checked without an LLM judge.

| Skill (`category`) | What it shows |
|---|---|
| `extraction` | Finds the right facts in messy text |
| `classification` | Picks the right label |
| `structured-output` | Valid JSON with the right keys and types |
| `document-qa` | Finds answers in a page or table |
| `reasoning` | Applies rules, finds causes, draws the right conclusion |
| `math` | Gets the numbers right |
| `coding` | Writes working Python or SQL |
| `writing` | Says what must be said, and leaves out what must not |
| `instruction-following` | Keeps to length, opening words and banned words |
| `languages` | Understands and writes another language |
| `honesty` | Says "not stated" or null instead of making something up |
| `trick-resistance` | Ignores orders planted in the text it reads |

SQL is checked by asking for `QUERY = """..."""` and running it on an in-memory SQLite database in a `python_tests` check.

Rules for these and future job suites (each is one more YAML file in that folder; `tests/test_presets.py` enforces the first and last but one):
- Cover all 12 skills, with at least 2 checks each.
- Mix easy and hard checks. If a 3B model gets nearly everything right, the suite can't separate better models. Tried on five models from 3B to 12B (161 checks in all four suites): 55 checks were passed by every model and 11 by none, so a stronger model still has room to score higher.
- Make checks hard with traps from real work (a correction further down, a limit of exactly 50, Dutch "half negen"), not with vague wording.
- One mistake should cost one point where possible. Check JSON answers field by field, and don't fail a sum because it's in quotes: that's for `structured-output`. A missing last bracket shouldn't cost the facts either.
- For answers in several lines, show the form to fill in. Small models copy example lines and skip instructions that are far away from the line they're about.
- Questions that need thinking let the model show its working, and check only the last lines.
- Every check needs right and wrong sample answers in `tests/preset_answers/SUITE.py`, to prove its check is fair.
- Try it on real models and read the failed answers before shipping it.

---

## 14. Milestones and acceptance criteria

**M1: Walking skeleton (day 1): done**
- `quanterpretation models` lists Ollama models.
- `quanterpretation run` executes a suite with `exact` + `regex` scorers against 2+ models and writes to SQLite.
- Summary table printed. Warm-up + unload are implemented.
- Unit tests for config loading and both scorers, with the backend mocked via `respx`.

**M2: Full scoring + metrics (day 2): done**
- `json_schema` and `python_tests` scorers, including code-block extraction.
- Repeats, medians, correct-answers-per-minute, Pareto frontier (with unit tests), TTFT via streaming, memory via `/api/ps`, environment capture.
- Caching.

**M3: Report (day 3): done**
- `quanterpretation report` generates the HTML described in §12, and `--open` opens it.
- Added afterwards, from `COMPETITORS.md`: best model within a memory limit, and the quant ladder.

**M4: Polish (week 2)**
Built in three parts, each tested and committed separately:
1. **Easier to start: done.** Starter suite (§13) and `init` command.
2. **More features: done.** `compare` command, `llm_judge` scorer, llama.cpp backend.
3. **Release: done (on PyPI since 0.1.0).** README with a demo GIF, a report screenshot, and "why this exists" (link the HN comments). GitHub Actions running ruff + pytest. Publish to PyPI.

**After M4: suites by job: done.** Developer, support, office and analyst (§13). Afterwards rebuilt so that each one covers all 12 skills with several checks per answer. More jobs can follow.

**Stretch:** cloud API backends for local-vs-cloud comparison, a sweep over context lengths, and quantisation "quality cliff" detection (flagging where quality drops sharply between quant levels; the quant ladder in §12 already shows the differences).

---

## 15. Engineering conventions

- Type hints everywhere. Run `ruff check` and `ruff format` clean.
- No real network calls in unit tests (use `respx`). Mark one optional integration test `@pytest.mark.ollama`, skipped if Ollama isn't running.
- Small, focused modules; no premature abstraction beyond the Backend/Scorer protocols.
- Errors shown to users should say *what* went wrong and *how to fix it* (e.g. "Ollama not reachable at localhost:11434. Is `ollama serve` running?").
- Commit after each milestone with a clear message.
