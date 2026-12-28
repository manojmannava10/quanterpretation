"""`json_schema` scorer: the answer must be JSON that matches a schema."""

from __future__ import annotations

import jsonschema

from quanterpretation.config import JsonSchemaCheck
from quanterpretation.scorers.base import ScoreResult, preview
from quanterpretation.scorers.extract import extract_json, parse_json


class JsonSchemaScorer:
    def score(self, output: str, check: JsonSchemaCheck) -> ScoreResult:
        schema = check.json_schema
        try:
            data = extract_json(output, schema) if check.extract else parse_json(output)
        except ValueError as e:
            return ScoreResult(False, 0.0, f"not valid JSON ({e}): {preview(output)}")
        validator = jsonschema.validators.validator_for(schema)(schema)
        error = jsonschema.exceptions.best_match(validator.iter_errors(data))
        if error is None:
            return ScoreResult(True, 1.0, "valid JSON that matches the schema")
        return ScoreResult(
            False, 0.0, f"schema mismatch at {error.json_path}: {preview(error.message)}"
        )
