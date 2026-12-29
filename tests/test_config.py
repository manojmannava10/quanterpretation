from __future__ import annotations

import re

import pytest

from quanterpretation.config import ExactCheck, RegexCheck, SuiteError, load_suite
from tests.conftest import SIMPLE_SUITE


def test_loads_valid_suite(write_suite):
    suite = load_suite(write_suite(SIMPLE_SUITE))
    assert suite.suite == "simple"
    assert [t.id for t in suite.tests] == ["capital", "total"]
    assert isinstance(suite.tests[0].check, ExactCheck)
    assert isinstance(suite.tests[1].check, RegexCheck)


def test_defaults_apply_when_block_missing(write_suite):
    path = write_suite("""
        suite: s
        tests:
          - id: a
            prompt: hi
            check: {type: exact, expected: hi}
    """)
    settings = load_suite(path).settings_for(load_suite(path).tests[0])
    assert settings.temperature == 0
    assert settings.seed == 42
    assert settings.max_tokens == 512
    assert settings.num_ctx == 4096
    assert settings.repeats == 3


def test_per_test_overrides_merge_with_defaults(write_suite):
    suite = load_suite(write_suite(SIMPLE_SUITE))
    capital, total = suite.tests
    assert suite.settings_for(capital).repeats == 2
    assert suite.settings_for(total).repeats == 1  # overridden
    assert suite.settings_for(total).num_ctx == 2048  # inherited


def test_category_defaults_to_general(write_suite):
    path = write_suite("""
        suite: s
        tests:
          - id: a
            prompt: hi
            check: {type: exact, expected: hi}
    """)
    assert load_suite(path).tests[0].category == "general"


def test_exact_accepts_list_of_answers(write_suite):
    path = write_suite("""
        suite: s
        tests:
          - id: a
            prompt: hi
            check: {type: exact, expected: ["yes", y]}
    """)
    assert load_suite(path).tests[0].check.accepted == ["yes", "y"]


def test_exact_whole_numbers_become_strings(write_suite):
    path = write_suite("""
        suite: s
        tests:
          - id: a
            prompt: hi
            check: {type: exact, expected: [42, "forty-two"]}
    """)
    assert load_suite(path).tests[0].check.accepted == ["42", "forty-two"]


@pytest.mark.parametrize(("value", "hint"), [("yes", "boolean"), ("194.40", "194.4")])
def test_exact_unquoted_yaml_gotchas_ask_for_quotes(write_suite, value, hint):
    path = write_suite(f"""
        suite: s
        tests:
          - id: a
            prompt: hi
            check: {{type: exact, expected: {value}}}
    """)
    with pytest.raises(SuiteError) as exc:
        load_suite(path)
    assert hint in str(exc.value)
    assert "Put quotes around it" in str(exc.value)


def test_regex_flags_accept_names_letters_or_single_string(write_suite):
    path = write_suite("""
        suite: s
        tests:
          - id: a
            prompt: hi
            check: {type: regex, pattern: x, flags: [IGNORECASE, m]}
          - id: b
            prompt: hi
            check: {type: regex, pattern: x, flags: dotall}
    """)
    a, b = load_suite(path).tests
    assert a.check.compiled().flags & re.IGNORECASE
    assert a.check.compiled().flags & re.MULTILINE
    assert b.check.compiled().flags & re.DOTALL


# --- error messages name the test id and the field -------------------------------------


def _error(write_suite, yaml_text: str) -> str:
    with pytest.raises(SuiteError) as exc:
        load_suite(write_suite(yaml_text))
    return str(exc.value)


def test_missing_check_field_names_test_and_field(write_suite):
    msg = _error(
        write_suite,
        """
        suite: s
        tests:
          - id: capital
            prompt: hi
            check: {type: exact}
        """,
    )
    assert "test 'capital' (tests[0])" in msg
    assert "check.expected" in msg
    assert "Field required" in msg


def test_invalid_regex_is_reported_at_load_time(write_suite):
    msg = _error(
        write_suite,
        """
        suite: s
        tests:
          - id: broken
            prompt: hi
            check: {type: regex, pattern: "(unclosed"}
        """,
    )
    assert "test 'broken'" in msg
    assert "not a valid regex" in msg


def test_unknown_regex_flag(write_suite):
    msg = _error(
        write_suite,
        """
        suite: s
        tests:
          - id: a
            prompt: hi
            check: {type: regex, pattern: x, flags: [BOGUS]}
        """,
    )
    assert "check.flags" in msg
    assert "BOGUS" in msg


def test_llm_judge_check(write_suite):
    path = write_suite("""
        suite: s
        tests:
          - {id: a, prompt: hi, check: {type: llm_judge, judge_model: big, rubric: Be kind}}
          - {id: b, prompt: hi, check: {type: llm_judge, judge_model: big, rubric: Be brief}}
          - {id: c, prompt: hi, check: {type: exact, expected: x}}
    """)
    assert load_suite(path).judge_models() == ["big"]


def test_llm_judge_needs_a_judge_model(write_suite):
    msg = _error(
        write_suite,
        """
        suite: s
        tests:
          - id: person-json
            prompt: hi
            check: {type: llm_judge, rubric: x}
        """,
    )
    assert "test 'person-json'" in msg
    assert "check.judge_model" in msg


def test_unknown_check_type(write_suite):
    msg = _error(
        write_suite,
        """
        suite: s
        tests:
          - id: a
            prompt: hi
            check: {type: vibes}
        """,
    )
    assert "test 'a'" in msg
    assert "'exact', 'regex', 'json_schema', 'python_tests'" in msg


def test_duplicate_ids_rejected(write_suite):
    msg = _error(
        write_suite,
        """
        suite: s
        tests:
          - {id: a, prompt: hi, check: {type: exact, expected: x}}
          - {id: a, prompt: yo, check: {type: exact, expected: x}}
        """,
    )
    assert "duplicate test id(s): a" in msg


def test_unknown_field_is_rejected(write_suite):
    msg = _error(
        write_suite,
        """
        suite: s
        tests:
          - id: a
            promt: typo
            check: {type: exact, expected: x}
        """,
    )
    assert "test 'a'" in msg
    assert "promt" in msg
    assert "prompt: Field required" in msg


def test_bad_default_value(write_suite):
    msg = _error(
        write_suite,
        """
        suite: s
        defaults: {repeats: 0}
        tests:
          - {id: a, prompt: hi, check: {type: exact, expected: x}}
        """,
    )
    assert "suite -> defaults.repeats" in msg


def test_empty_tests_list(write_suite):
    msg = _error(write_suite, "suite: s\ntests: []\n")
    assert "tests" in msg


def test_missing_file(tmp_path):
    with pytest.raises(SuiteError, match="not found"):
        load_suite(tmp_path / "nope.yaml")


def test_invalid_yaml(write_suite):
    with pytest.raises(SuiteError, match="not valid YAML"):
        load_suite(write_suite("suite: [unclosed\n"))


def test_non_mapping_yaml(write_suite):
    with pytest.raises(SuiteError, match="must be a YAML mapping"):
        load_suite(write_suite("- just\n- a list\n"))


# --- json_schema and python_tests checks ------------------------------------------------


def test_json_schema_and_python_tests_load(write_suite):
    path = write_suite("""
        suite: s
        tests:
          - id: person
            prompt: hi
            check: {type: json_schema, extract: true, schema: {type: object, required: [name]}}
          - id: fizz
            prompt: hi
            check: {type: python_tests, tests: "assert f(1) == 2"}
    """)
    person, fizz = load_suite(path).tests
    assert person.check.extract is True
    assert person.check.json_schema == {"type": "object", "required": ["name"]}
    assert fizz.check.timeout_s == 10


def test_invalid_json_schema_is_reported_at_load_time(write_suite):
    msg = _error(
        write_suite,
        """
        suite: s
        tests:
          - id: person
            prompt: hi
            check: {type: json_schema, schema: {type: objekt}}
        """,
    )
    assert "test 'person' (tests[0]) -> check.schema" in msg
    assert "not a valid JSON Schema" in msg


def test_broken_test_code_is_reported_at_load_time(write_suite):
    msg = _error(
        write_suite,
        """
        suite: s
        tests:
          - id: fizz
            prompt: hi
            check: {type: python_tests, tests: "assert f(1) =="}
        """,
    )
    assert "test 'fizz' (tests[0]) -> check.tests" in msg
    assert "isn't valid Python" in msg


# --- several checks on one answer -------------------------------------------------------

SEVERAL = """
suite: s
tests:
  - id: case
    category: support
    prompt: hi
    checks:
      - {name: queue, category: sorting, check: {type: exact, expected: billing}}
      - {name: %s, check: {type: %s}}
"""


def test_several_checks(write_suite):
    (test,) = load_suite(write_suite(SEVERAL % ("total", "regex, pattern: '42'"))).tests
    assert [(c.name, c.category, c.check.type) for c in test.checks] == [
        ("queue", "sorting", "exact"),
        ("total", None, "regex"),
    ]
    assert [c.type for c in test.all_checks()] == ["exact", "regex"]


@pytest.mark.parametrize(
    ("name", "check", "message"),
    [
        ("queue", "exact, expected: x", "duplicate check name(s): queue"),
        ("total", "regex", "checks.1.check.pattern"),
        ("total", "llm_judge, judge_model: m, rubric: x", "its own test"),
    ],
)
def test_mistakes_in_several_checks(write_suite, name, check, message):
    msg = _error(write_suite, SEVERAL % (name, check))
    assert "test 'case'" in msg
    assert message in msg


@pytest.mark.parametrize(
    "checks",
    [
        "",
        "check: {type: exact, expected: a}, checks: [{name: b, check: {type: exact, expected: b}}]",
    ],
)
def test_needs_check_or_checks_but_not_both(write_suite, checks):
    msg = _error(write_suite, f"suite: s\ntests:\n  - {{id: a, prompt: hi, {checks}}}\n")
    assert "either `check` (one) or `checks` (a list)" in msg
