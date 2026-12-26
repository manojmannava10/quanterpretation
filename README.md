# Quanterpretation

Which local LLM, at which quantisation, gives the best results on **your** tasks, on **your**
hardware? Quanterpretation runs your own YAML test prompts against Ollama models and records
answer quality, speed and memory.

> Status: milestone 2 (all automatic scorers and metrics). See `CONTEXT.md` for the full spec and roadmap.

## Quick start

```sh
ollama pull llama3.2:3b-instruct-q4_K_M
ollama pull llama3.2:3b-instruct-q8_0

uv run quanterpretation models
uv run quanterpretation run suites/smoke.yaml --all    # quick check
uv run quanterpretation run suites/mixed.yaml --all    # harder, uses every scorer
```

Results go to `./quanterpretation.db` (SQLite; change it with `--db`). Running the same suite again
reuses finished results; pass `--no-cache` to measure again.

> **Warning:** `python_tests` checks run code written by the model on your machine. They use a temp
> folder, `python -I` and a timeout, but this is **not a security sandbox**. The code runs as you.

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
