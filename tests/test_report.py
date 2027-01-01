from __future__ import annotations

import json
import re

import pytest

from quanterpretation.report.render import build_context, render_report
from tests.test_metrics import row

RUN = {
    "id": "run-1",
    "started_at": "2026-12-26T16:31:49+00:00",
    "suite_name": "mixed",
    "backend": "ollama",
    "env_json": json.dumps(
        {
            "cpu": "Apple M2 Pro",
            "gpu": "Apple M2 Pro",
            "ram_bytes": 16 * 1024**3,
            "backend_version": "9.9",
            "backend_url": "http://private-host:11434",
        }
    ),
    "settings_json": json.dumps(
        {"defaults": {"repeats": 3, "temperature": 0.0, "seed": 42}, "models": ["fast", "good"]}
    ),
}

ROWS = [
    row("fast", "a", 1, True, 1.0, category="coding", output="answer one", detail="matched"),
    row("fast", "a", 2, False, 2.0, category="coding"),
    row("fast", "b", 1, False, 1.0, category="reasoning"),
    row("fast", "b", 2, False, 1.0, category="reasoning"),
    row("good", "a", 1, True, 4.0, category="coding"),
    row("good", "a", 2, True, 4.0, category="coding"),
    row("good", "b", 1, True, 4.0, category="reasoning"),
    row("good", "b", 2, True, 4.0, category="reasoning"),
]


def page(rows=ROWS, **run) -> str:
    """The report without the bundled Plotly code."""
    html = render_report({**RUN, **run}, rows)
    return re.sub(r"<script>\s*/\*\*\s*\* plotly\.js.*?</script>", "", html, flags=re.DOTALL)


def test_context_ranks_models_and_fills_every_section():
    ctx = build_context(RUN, ROWS)
    assert ctx["models"] == ["good", "fast"]  # most accurate first
    assert ctx["summaries"][1].latency_range_s == (1.0, 2.0)
    assert [p["frontier"] for p in ctx["data"]["points"]] == [True, True]

    assert ctx["heatmap"]["categories"] == ["coding", "reasoning"]
    good, fast = ctx["heatmap"]["rows"]
    assert [c["step"] for c in good["cells"]] == [5, 5]
    assert [(c["passed"], c["total"]) for c in fast["cells"]] == [(1, 2), (0, 2)]

    assert [c["status"] for c in ctx["grid"][0]["cells"]] == ["pass", "mixed"]
    assert [c["status"] for c in ctx["grid"][1]["cells"]] == ["pass", "fail"]
    assert ctx["data"]["answers"][0][1][0]["output"] == "answer one"
    assert ctx["flaky"] == [{"test": "a", "model": "fast", "verdicts": [True, False]}]


def test_repeats_are_shown_in_order():
    ctx = build_context(RUN, [row(repeat=2, passed=False), row(repeat=1)])
    assert ctx["flaky"][0]["verdicts"] == [True, False]


def test_header_shows_the_machine_but_not_the_backend_url():
    html = page()
    assert "Apple M2 Pro" in html
    assert "16 GB" in html
    assert "ollama 9.9" in html
    assert "private-host" not in html


def test_report_is_self_contained():
    html = render_report(RUN, ROWS)
    assert "plotly.js (basic" in html
    assert not re.search(r"<(script|link|img)[^>]+(src|href)=", page())


def test_untrusted_text_cannot_become_html():
    evil = "</script><img src=x onerror=alert(1)>"
    html = page(
        [row(evil, evil, category=evil, output=evil, detail=evil)],
        suite_name=evil,
        settings_json=json.dumps({"defaults": {"system": evil}, "models": [evil, evil + "2"]}),
    )
    assert "<img" not in html
    assert html.count("</script>") == 1  # only the page's own script (Plotly's is stripped)


def test_failed_generations_and_missing_models_are_explained():
    failed = row("broken", passed=False, total_s=5.0, error="out of memory", output=None)
    failed.memory_bytes = failed.tokens_per_s = failed.ttft_s = None
    settings = json.dumps({"defaults": {}, "models": ["m", "broken", "never-ran"]})
    ctx = build_context({**RUN, "settings_json": settings}, [row("m"), failed])
    assert ctx["not_charted"] == ["broken"]
    assert ctx["missing_models"] == ["never-ran"]
    assert ctx["grid"][0]["cells"][1]["status"] == "error"

    html = page([row("m"), failed], settings_json=settings)
    assert "No results were saved for never-ran" in html
    assert "1 of 1 answers failed to generate" in html


def test_test_that_one_model_never_reached_has_an_empty_cell():
    ctx = build_context(RUN, [row("a", "t1"), row("a", "t2"), row("b", "t1")])
    assert ctx["grid"][1]["cells"][1] is None
    assert ctx["data"]["answers"][1][1] == []
    page([row("a", "t1"), row("a", "t2"), row("b", "t1")])


def test_runs_saved_before_the_machine_was_recorded_still_render():
    assert "mixed" in page(env_json="{}", settings_json="{}")


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ([row(repeat=1)], "ran only once"),
        ([row(repeat=1), row(repeat=2)], "Every repeat of a test gave the same result"),
        ([row(repeat=1), row(repeat=2, passed=False)], "✓ pass, ✗ fail"),
    ],
)
def test_flaky_section(rows, message):
    assert message in page(rows)


def test_best_model_section_uses_the_memory_limit():
    rows = [
        row("small", memory_bytes=2_000_000_000, passed=True),
        row("small", "t2", memory_bytes=2_000_000_000, passed=False),
        row("large", memory_bytes=9_000_000_000),
        row("large", "t2", memory_bytes=9_000_000_000),
        row("unknown", memory_bytes=None),
    ]
    assert build_context(RUN, rows)["best"].startswith("Use large.")
    ctx = build_context(RUN, rows, 4.5)
    assert ctx["best"].startswith("Use small.")
    assert ctx["data"]["best"]["any"].startswith("Use large.")
    assert ctx["unmeasured"] == ["unknown"]
    assert 'value="4.5"' in render_report(RUN, rows, 4.5)


def test_leaderboard_shows_thinking_time_and_file_sizes():
    plain = page()
    assert "<small>thinks" not in plain and "<small>file size" not in plain
    rows = [
        row("thinker", ttft_s=0.4, thinking_s=18.0, total_s=20.0),
        row("thinker", "t2", ttft_s=0.5, thinking_s=12.0, total_s=14.0),
        row("gguf", memory_bytes=4_900_000_000, memory_estimated=1),
        row("read", memory_bytes=5_700_000_000, memory_estimated=2),
    ]
    html = page(rows)
    assert "0.45 s<small>thinks 15.0 s</small>" in html
    assert "4.9 GB<small>file size</small>" in html
    assert "5.7 GB<small>estimate</small>" in html
    assert "start of its thinking" in html
    assert "the file's size" in html and "worked out from the model file" in html


def test_leaderboard_shows_when_a_model_spilled_off_the_gpu():
    rows = [
        row("spilled", memory_bytes=8_000_000_000, memory_gpu_bytes=5_999_000_000),
        row("fits", memory_bytes=4_000_000_000, memory_gpu_bytes=4_000_000_000),
        row("unknown", memory_bytes=4_000_000_000),
    ]
    html = page(rows)
    assert html.count("% on GPU</small>") == 1
    assert "8.0 GB<small>74% on GPU</small>" in html
    assert "ran from system RAM" in html
    assert "on GPU" not in page()
    assert "on CPU" not in html and "“On CPU”" not in html


def test_leaderboard_says_when_a_model_ran_on_the_cpu():
    html = page([row("m", memory_bytes=4_000_000_000, memory_gpu_bytes=0)])
    assert "4.0 GB<small>on CPU</small>" in html
    assert "“On CPU” means" in html
    assert "on GPU" not in html  # nothing spilled, so don't say that it didn't fit


def test_leaderboard_marks_gaps_that_could_be_luck():
    few = [row(m, "t", passed=m == "top") for m in ("top", "other")]
    other_right = [row("other", "easy"), row("top", "easy")]
    assert "<small>gap could be luck</small>" in render_report(RUN, few + other_right)
    many = [row(m, f"t{i}", passed=m == "top") for m in ("top", "other") for i in range(6)]
    assert "<small>gap could be luck</small>" not in render_report(RUN, many + other_right)


def test_quant_section_with_and_without_a_ladder():
    rows = [
        row("m-q4_0", "sums", passed=False, quant="Q4_0"),
        row("m-q8_0", "sums", quant="Q8_0"),
    ]
    assert "fails 1 check that Q8_0 passes" in page(rows)
    assert "Nothing to compare in this run" in page([row()])


def test_judged_results_are_marked():
    html = page([row(scorer="llm_judge"), row(test_id="other")])
    assert "Another model judged 1 of the 2 answers" in html
    assert html.count("judged by a model") == 1
    assert "judged" not in page([row()])


def test_several_checks_on_one_answer():
    checks = {"queue": ("sorting", True), "total": ("math", False)}
    rows = [row(test_id="case", checks=checks), row(test_id="plain", category="math")]
    ctx = build_context(RUN, rows)
    assert ctx["heatmap"]["categories"] == ["sorting", "math"]
    assert [(c["passed"], c["total"]) for c in ctx["heatmap"]["rows"][0]["cells"]] == [
        (1, 1),
        (1, 2),
    ]
    case, plain = ctx["grid"]
    assert (case["about"], case["cells"][0]["status"]) == ("2 checks", "mixed")
    assert (case["cells"][0]["passed"], case["cells"][0]["total"]) == (1, 2)
    assert plain["about"] == "math"
    answer = ctx["data"]["answers"][0][0][0]
    assert [(c["name"], c["passed"]) for c in answer["checks"]] == [
        ("queue", True),
        ("total", False),
    ]
    assert "2 answers · 3 checks" in page(rows)
    assert "checks</p>" not in page([row()])


def test_failed_answers_are_listed_next_to_the_reason():
    rows = [
        row("m", "sum", 1, False, output="<b>42.</b>", detail="expected 42"),
        row("m", "sum", 2, False, output="<b>42.</b>", detail="expected 42"),
        row("m", "many", 1, output="Dear", checks={"tone": ("w", False), "name": ("w", True)}),
        row("m", "gone", 1, False, error="timeout"),
        row("m", "fine", 1),
        row("perfect", "sum", 1),
    ]
    (failures,) = build_context(RUN, rows)["failures"]
    assert (failures["model"], failures["count"]) == ("m", 3)
    assert [(a["test"], a["repeats"]) for a in failures["answers"]] == [
        ("sum", [1, 2]),
        ("many", [1]),
    ]
    html = page(rows)
    assert "<pre>&lt;b&gt;42.&lt;/b&gt;</pre>" in html
    assert "<pre>expected 42</pre>" in html and "<pre>tone: why</pre>" in html
    assert "quanterpretation review run-1" in html
    assert "Failed answers" not in page([row("perfect")])


def test_leaderboard_shows_hand_marks_and_time_per_correct_answer():
    rows = [
        row("m", "a", total_s=2.0),
        row("m", "b", total_s=2.0, by_hand=True),
        row("m", "c", total_s=2.0, passed=False),
    ]
    html = page(rows)
    assert "<small>1 by hand</small><small>33.3% without</small>" in html
    assert "20.0<small>3.00 s per correct</small>" in html
    assert build_context(RUN, rows)["data"]["answers"][1][0][0]["by_hand"]
    assert " by hand</small>" not in page()
