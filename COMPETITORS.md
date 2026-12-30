# Competitors and ideas

Research from December 2026. Facts about other tools come from the sources listed at the end and
may go out of date.

## Competitors

| Tool | What it does | Where it falls short next to us |
|---|---|---|
| **llama-bench** (comes with llama.cpp) | The standard speed test. Reports tokens per second with spread across repeats. | Speed only. No answer quality. |
| **LocalScore** (a Mozilla project) | Turns speed into one score and has a public community database of results. | Speed only, and it only works with one GPU. |
| **ollama-benchmark** | Speed test with a simple web app, using the models you've pulled in Ollama. | Speed only. |
| **llama-benchy** | Compares serving tools (Ollama, vLLM and others) on speed. | Compares the serving tools, not the models. |
| **whichllm** | Detects your hardware and ranks models and quant levels in seconds. | Its quality score is a guess built from public leaderboards. It never runs your tasks. |
| **promptfoo** | Tests answer quality on your own prompts and has a nice web viewer. | Not built to compare speed, memory or quant levels. |
| **DeepEval** | Tests answer quality on your own prompts. | Not built to compare speed, memory or quant levels. |
| **LocalBench** | Speed plus a public intelligence index. | Quality is a public ranking, not your tasks. |

**What everyone does:** a tool measures either speed on your machine or quality, and the quality is
usually a public ranking. promptfoo and DeepEval use your own prompts, but they ignore hardware.

**Where we stand:** we're the only tool found that measures quality on your tasks *and* speed and
memory on your machine *and* compares quant levels. whichllm is the closest new rival.

**Where they beat us today:**
- **Getting started:** whichllm needs no setup. We now have a starter suite, but you still
  need to pull models and wait for a run.
- **Sharing results:** LocalScore has a community database. We keep results local only.
- **Viewing results:** promptfoo has a web viewer. We make one HTML file per run, and compare two
  runs in the terminal (`compare`).

## Ideas to be better

1. **A "quant ladder" view. (Built: in the report.)** Show one model at q4, q5 and q8 side by side: "q4 saves 3 GB and
   costs you 2 of 40 tests." No other tool shows quant loss on your own tasks.
2. **"Best model that fits in X GB." (Built: in the report and `report --max-memory`.)** Add a memory limit and give a one-line answer: "Use model X
   at q5." Like whichllm's instant answer, but from real runs.
3. **"Leaderboards vs. your tasks."** Put the public ranking next to our result and point out
   where they disagree.
4. **Ready-made starter suites by job. (Built: `init developer`, `support`, `office` and
   `analyst`, next to the general starter suite. Each covers the same 12 skills in 8 or 9 prompts.)** People get value before writing any YAML.
5. **Import promptfoo tests.** People who already have promptfoo tests could switch with no
   rewriting.
6. **Show when a difference is just noise. (Built: in the report's recommendation, leaderboard and
   quant ladder.)** Mark results that are too close to call.
7. **Later: an opt-in shared results database,** like LocalScore's but with quality included.
   Bigger step with privacy questions; leave until after v1.

**Recommended next:** more of 4, one suite per job. 1 and 2 were recommended first and
are done.

## Gaps in this research

- The local-bench.ai package page wouldn't load, so that tool wasn't checked.
- The whichllm details come from a third-party blog post, not its own repo.
- The DeepEval and LocalBench rows come from the earlier table in `CONTEXT.md` and weren't
  re-checked. LocalBench may be the same tool as local-bench.ai.

## Sources

- [RunAIHome: 5 benchmark tools compared (2026)](https://runaihome.com/blog/how-to-find-best-local-llm-your-hardware-benchmark-tools-2026/)
- [LocalScore on GitHub](https://github.com/cjpais/LocalScore)
- [Mozilla: announcing LocalScore](https://builders.mozilla.org/announcing-localscore/)
- [promptfoo: compare open-source models](https://www.promptfoo.dev/docs/guides/compare-open-source-models/)
- [llama-bench overview](https://www.promptquorum.com/prompt-bites/best-local-llm-benchmarking-tool)
- [llm-benchmark on PyPI](https://pypi.org/project/llm-benchmark/)
- [local-bench-ai on PyPI](https://pypi.org/project/local-bench-ai/0.4.2/)
