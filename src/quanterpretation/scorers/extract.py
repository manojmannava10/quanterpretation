"""Pull fenced code blocks out of a model's markdown answer."""

from __future__ import annotations

import re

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
