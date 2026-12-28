"""Pull code or JSON out of a model's markdown answer."""

from __future__ import annotations

import json
import re
from typing import Any

# A missing closing fence (common when an answer is cut off) runs to the end of the text.
_FENCE = re.compile(r"^[ \t]*```[ \t]*([\w+-]*)[^\n]*\n(.*?)(?:^[ \t]*```|\Z)", re.M | re.S)
_DEFINITION = re.compile(r"^\s*(?:async\s+def|def|class)\s", re.M)


def code_blocks(text: str) -> list[tuple[str, str]]:
    """All fenced blocks as (language, body)."""
    return [(m.group(1).lower(), m.group(2)) for m in _FENCE.finditer(text)]


def python_code(text: str) -> str:
    """The Python solution in an answer.

    Models often add a second block with example usage, so prefer the first block that
    defines something. With no fences, treat the whole answer as code.
    """
    blocks = [body for lang, body in code_blocks(text) if lang in ("", "python", "python3", "py")]
    if not blocks:
        return text
    return next((b for b in blocks if _DEFINITION.search(b)), blocks[0])


def _reject_constant(name: str) -> None:
    raise ValueError(f"{name} is not valid JSON")


# Python's parser accepts NaN and Infinity by default, but they aren't JSON.
_DECODER = json.JSONDecoder(parse_constant=_reject_constant)


def parse_json(text: str) -> Any:
    """Parse text that should be nothing but JSON. Raises ValueError if it isn't."""
    return _DECODER.decode(text.strip())


def extract_json(text: str, schema: dict[str, Any]) -> Any:
    """Parse the whole text, else a fenced block, else the first JSON object/array in prose."""
    for candidate in (text, *(body for _lang, body in code_blocks(text))):
        try:
            return parse_json(candidate)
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
