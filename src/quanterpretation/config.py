"""Pydantic models for the suite YAML, plus a loader that turns validation errors into
messages that name the test id and field."""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from pathlib import Path
from typing import Annotated, Any, Literal

import jsonschema
import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from quanterpretation.backends.base import GenOptions

PositiveInt = Annotated[int, Field(gt=0)]
PositiveFloat = Annotated[float, Field(gt=0)]
Temperature = Annotated[float, Field(ge=0)]

_REGEX_FLAGS = {
    "i": re.IGNORECASE,
    "ignorecase": re.IGNORECASE,
    "m": re.MULTILINE,
    "multiline": re.MULTILINE,
    "s": re.DOTALL,
    "dotall": re.DOTALL,
    "x": re.VERBOSE,
    "verbose": re.VERBOSE,
}


class SuiteError(ValueError):
    """The suite file can't be used. The message explains what to fix."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --- checks ---------------------------------------------------------------------------


def _scalar_to_str(value: Any) -> Any:
    if isinstance(value, bool):
        raise ValueError(
            f"YAML read this answer as the boolean {value}. Put quotes around it, "
            'e.g. expected: "yes"'
        )
    if isinstance(value, float):
        raise ValueError(
            f"YAML read this answer as the number {value!r}, which may drop digits "
            '(194.40 becomes 194.4). Put quotes around it, e.g. expected: "194.40"'
        )
    if isinstance(value, int):
        return str(value)
    return value


class ExactCheck(_Strict):
    type: Literal["exact"]
    expected: str | list[str]
    normalize: bool = False  # strip, lowercase, drop trailing punctuation

    @field_validator("expected", mode="before")
    @classmethod
    def _yaml_scalars_to_str(cls, v: Any) -> Any:
        """YAML turns unquoted `yes` into True and `194.40` into 194.4. Accept whole numbers,
        but make the user quote booleans and decimals so we never compare the wrong text."""
        if isinstance(v, list):
            return [_scalar_to_str(item) for item in v]
        return _scalar_to_str(v)

    @field_validator("expected")
    @classmethod
    def _non_empty(cls, v: str | list[str]) -> str | list[str]:
        if isinstance(v, list) and not v:
            raise ValueError("needs at least one accepted answer")
        return v

    @property
    def accepted(self) -> list[str]:
        return [self.expected] if isinstance(self.expected, str) else list(self.expected)


class RegexCheck(_Strict):
    type: Literal["regex"]
    pattern: str
    flags: list[str] = Field(default_factory=list)  # e.g. [IGNORECASE] or [i, m]

    @field_validator("flags", mode="before")
    @classmethod
    def _flags_as_list(cls, v: Any) -> Any:
        return [v] if isinstance(v, str) else v

    @field_validator("flags")
    @classmethod
    def _known_flags(cls, v: list[str]) -> list[str]:
        unknown = [f for f in v if f.lower() not in _REGEX_FLAGS]
        if unknown:
            raise ValueError(
                f"unknown regex flag(s) {unknown}; use IGNORECASE, MULTILINE, DOTALL or VERBOSE"
            )
        return v

    @model_validator(mode="after")
    def _compiles(self) -> RegexCheck:
        try:
            self.compiled()
        except re.error as e:
            raise ValueError(f"pattern {self.pattern!r} is not a valid regex: {e}") from e
        return self

    def compiled(self) -> re.Pattern[str]:
        flags = 0
        for f in self.flags:
            flags |= _REGEX_FLAGS[f.lower()]
        return re.compile(self.pattern, flags)


class JsonSchemaCheck(_Strict):
    type: Literal["json_schema"]
    extract: bool = False  # pull the JSON out of ``` fences or surrounding prose first
    # `schema` is a pydantic method name, so the attribute needs another name.
    json_schema: dict[str, Any] = Field(alias="schema")

    @field_validator("json_schema")
    @classmethod
    def _valid_schema(cls, v: dict[str, Any]) -> dict[str, Any]:
        try:
            jsonschema.validators.validator_for(v).check_schema(v)
        except jsonschema.SchemaError as e:
            where = f" (at {e.json_path})" if e.path else ""
            raise ValueError(f"not a valid JSON Schema{where}: {e.message}") from e
        return v


class PythonTestsCheck(_Strict):
    type: Literal["python_tests"]
    tests: Annotated[str, Field(min_length=1)]  # asserts, run after the model's code
    timeout_s: PositiveFloat = 10.0

    @field_validator("tests")
    @classmethod
    def _compiles(cls, v: str) -> str:
        try:
            compile(v, "tests", "exec")
        except (SyntaxError, ValueError) as e:
            raise ValueError(f"the test code isn't valid Python: {e}") from e
        return v


class LlmJudgeCheck(_Strict):
    type: Literal["llm_judge"]
    judge_model: Annotated[str, Field(min_length=1)]
    rubric: Annotated[str, Field(min_length=1)]  # when the answer should pass


CheckConfig = Annotated[
    ExactCheck | RegexCheck | JsonSchemaCheck | PythonTestsCheck | LlmJudgeCheck,
    Field(discriminator="type"),
]
CHECK_TYPES = ("exact", "regex", "json_schema", "python_tests", "llm_judge")


# --- settings, tests, suite -----------------------------------------------------------

SETTING_FIELDS = (
    "temperature",
    "seed",
    "max_tokens",
    "num_ctx",
    "repeats",
    "timeout_s",
    "system",
    "think",
)


class Settings(_Strict):
    """The `defaults:` block. Every test can override any of these fields."""

    temperature: Temperature = 0.0
    seed: int = 42
    max_tokens: PositiveInt = 512
    num_ctx: PositiveInt = 4096
    repeats: PositiveInt = 3
    timeout_s: PositiveFloat = 120.0
    system: str | None = None
    think: bool | None = None  # thinking models only; leave out to use the model's default

    def gen_options(self) -> GenOptions:
        return GenOptions(
            temperature=self.temperature,
            seed=self.seed,
            max_tokens=self.max_tokens,
            num_ctx=self.num_ctx,
            timeout_s=self.timeout_s,
            think=self.think,
        )


class NamedCheck(_Strict):
    """One of several things to check in the same answer."""

    name: Annotated[str, Field(min_length=1)]
    category: str | None = None  # the skill this shows; the test's category if left out
    check: CheckConfig

    @field_validator("check")
    @classmethod
    def _no_judge(cls, v: Any) -> Any:
        if isinstance(v, LlmJudgeCheck):
            raise ValueError("llm_judge can't be one of several checks. Give it its own test")
        return v


class SuiteTest(_Strict):
    id: Annotated[str, Field(min_length=1)]
    category: str = "general"
    prompt: Annotated[str, Field(min_length=1)]
    # One of these two. With `checks`, every check counts as one point.
    check: CheckConfig | None = None
    checks: Annotated[list[NamedCheck], Field(min_length=1)] | None = None

    # Per-test overrides of `defaults`.
    temperature: Temperature | None = None
    seed: int | None = None
    max_tokens: PositiveInt | None = None
    num_ctx: PositiveInt | None = None
    repeats: PositiveInt | None = None
    timeout_s: PositiveFloat | None = None
    system: str | None = None
    think: bool | None = None

    @model_validator(mode="after")
    def _one_kind_of_check(self) -> SuiteTest:
        if (self.check is None) == (self.checks is None):
            raise ValueError("needs either `check` (one) or `checks` (a list), and not both")
        names = [c.name for c in self.checks or []]
        if dupes := sorted({n for n in names if names.count(n) > 1}):
            raise ValueError(f"duplicate check name(s): {', '.join(dupes)}")
        return self

    def all_checks(self) -> list[CheckConfig]:
        return [self.check] if self.check else [c.check for c in self.checks or []]


class Suite(_Strict):
    suite: Annotated[str, Field(min_length=1)]
    defaults: Settings = Field(default_factory=Settings)
    tests: Annotated[list[SuiteTest], Field(min_length=1)]

    @model_validator(mode="after")
    def _unique_ids(self) -> Suite:
        counts = Counter(t.id for t in self.tests)
        dupes = sorted(test_id for test_id, n in counts.items() if n > 1)
        if dupes:
            raise ValueError(f"duplicate test id(s): {', '.join(dupes)}. Each id must be unique")
        return self

    def judge_models(self) -> list[str]:
        checks = [c for t in self.tests for c in t.all_checks()]
        return list(dict.fromkeys(c.judge_model for c in checks if isinstance(c, LlmJudgeCheck)))

    def settings_for(self, test: SuiteTest) -> Settings:
        overrides = test.model_dump(include=set(SETTING_FIELDS), exclude_none=True)
        return self.defaults.model_copy(update=overrides)


# --- loading --------------------------------------------------------------------------


def suite_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_suite(path: Path) -> Suite:
    if not path.is_file():
        raise SuiteError(f"Suite file not found: {path}. Check the path, or create one.")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        raise SuiteError(f"{path} is not valid YAML:\n{e}") from e
    if not isinstance(data, dict):
        raise SuiteError(f"{path} must be a YAML mapping with `suite:` and `tests:` keys.")
    try:
        return Suite.model_validate(data)
    except ValidationError as e:
        raise SuiteError(_format_errors(path, data, e)) from e


def _format_errors(path: Path, data: dict[str, Any], exc: ValidationError) -> str:
    lines = [f"{path} has {exc.error_count()} problem(s):"]
    raw_tests = data.get("tests") if isinstance(data.get("tests"), list) else []
    for err in exc.errors():
        loc = list(err["loc"])
        where = "suite"
        if len(loc) >= 2 and loc[0] == "tests" and isinstance(loc[1], int):
            idx = loc[1]
            raw = raw_tests[idx] if idx < len(raw_tests) else None
            test_id = raw.get("id") if isinstance(raw, dict) else None
            where = f"test '{test_id}' (tests[{idx}])" if test_id else f"tests[{idx}]"
            loc = loc[2:]
            # Pydantic puts the discriminator tag in the path (check.regex.pattern); drop it.
            loc = [
                part
                for before, part in zip([None, *loc], loc, strict=False)
                if not (before == "check" and part in CHECK_TYPES)
            ]
        field = ".".join(str(p) for p in loc) or "(whole entry)"
        msg = err["msg"].removeprefix("Value error, ")
        lines.append(f"  - {where} -> {field}: {msg}")
    return "\n".join(lines)
