"""`json_schema` scorer: the answer must be JSON that matches a schema."""

from __future__ import annotations

import json
from typing import Any

import jsonschema

from quanterpretation.config import JsonSchemaCheck
from quanterpretation.scorers.base import ScoreResult, preview
from quanterpretation.scorers.extract import code_blocks


def _reject_constant(name: str) -> None:
    raise ValueError(f"{name} is not valid JSON")


# Python's parser accepts NaN and Infinity by default, but they aren't JSON.
_DECODER = json.JSONDecoder(parse_constant=_reject_constant)


def extract_json(text: str, schema: dict[str, Any]) -> Any:
    """Parse the whole text, else a fenced block, else the first JSON object/array in prose."""
    for candidate in (text, *(body for _lang, body in code_blocks(text))):
        try:
            return _DECODER.decode(candidate.strip())
        except ValueError:
            continue
    # Knowing the wanted type stops us from picking up "[1]" in prose before the real object.
    openers = {"object": "{", "array": "["}.get(str(schema.get("type")), "{[")
    for i, char in enumerate(text):
        if char in openers:
            try:
                return _DECODER.raw_decode(text, i)[0]
            except ValueError:
                continue
    raise ValueError("no JSON found")


class JsonSchemaScorer:
    def score(self, output: str, check: JsonSchemaCheck) -> ScoreResult:
        schema = check.json_schema
        try:
            data = (
                extract_json(output, schema) if check.extract else _DECODER.decode(output.strip())
            )
        except ValueError as e:
            return ScoreResult(False, 0.0, f"not valid JSON ({e}): {preview(output)}")
        validator = jsonschema.validators.validator_for(schema)(schema)
        error = jsonschema.exceptions.best_match(validator.iter_errors(data))
        if error is None:
            return ScoreResult(True, 1.0, "valid JSON that matches the schema")
        return ScoreResult(
            False, 0.0, f"schema mismatch at {error.json_path}: {preview(error.message)}"
        )
