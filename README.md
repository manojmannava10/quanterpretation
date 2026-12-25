# Quanterpretation

Which local LLM, at which quantisation, gives the best results on **your** tasks, on **your**
hardware? Quanterpretation runs your own YAML test prompts against Ollama models and records
answer quality, speed and memory.

> Status: milestone 1 (walking skeleton). See `CONTEXT.md` for the full spec and roadmap.

## Quick start

```sh
ollama pull llama3.2:3b-instruct-q4_K_M
ollama pull llama3.2:3b-instruct-q8_0

uv run quanterpretation models
uv run quanterpretation run suites/smoke.yaml --all
```

Results go to `./quanterpretation.db` (SQLite; change it with `--db`).

## Development

```sh
uv run pytest              # unit tests, Ollama mocked with respx
uv run pytest -m ollama    # optional live test against a running Ollama
uv run ruff check . && uv run ruff format --check .
```
