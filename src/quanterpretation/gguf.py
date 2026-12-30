"""Estimate how much memory a GGUF model needs in llama.cpp, from the file alone.

A model in memory is three things:
- the weights: about the size of the file;
- the KV cache: the model's memory of the conversation so far. It's the same size for every
  token of context, so it grows with `-c` / `num_ctx`;
- working space for the calculations, which also grows a little with the context.

The first two are worked out exactly from the file's header (checked against llama-server's
own log). The third is a rough rule, so the total is an estimate.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

_MAGIC = b"GGUF"
_KV_BYTES = 2  # llama-server keeps the cache in f16 unless told otherwise (--cache-type-k/v)
_UBATCH = 512  # tokens llama-server processes at once (-ub)
# Working space: measured with llama-server b13368 on Metal. Within about 3% of the total for
# Llama 3.1/3.2, Qwen 3 and Gemma 3 between 4k and 32k of context.
_WORK_BASE = 128 * 2**20
_WORK_PER_TOKEN = 24 * 2**10
# Models whose sliding-window layers aren't marked in the file: (one layer in N is global).
_GLOBAL_EVERY = {"gemma3": 6, "gemma2": 2, "cohere2": 4}

# GGUF value types: struct format and size, or None for the variable-length ones.
_SCALARS = {
    0: "<B",
    1: "<b",
    2: "<H",
    3: "<h",
    4: "<I",
    5: "<i",
    6: "<f",
    7: "<?",
    10: "<Q",
    11: "<q",
    12: "<d",
}
_STRING, _ARRAY = 8, 9


class GGUFError(ValueError):
    """The file isn't a GGUF model this module can read. The message says why."""


@dataclass(frozen=True)
class ModelShape:
    """What the memory needed depends on."""

    architecture: str
    file_size: int
    kv_heads: tuple[int, ...]  # per layer; 0 for layers without attention (hybrid models)
    key_length: int
    value_length: int
    sliding_window: int | None  # tokens a sliding-window layer remembers
    sliding: tuple[bool, ...]  # per layer: does it only remember the last `sliding_window`?
    context_length: int | None  # the longest context it was trained for

    @property
    def layers(self) -> int:
        return len(self.kv_heads)


@dataclass(frozen=True)
class MemoryEstimate:
    weights: int
    kv_cache: int
    working: int
    context: int

    @property
    def total(self) -> int:
        return self.weights + self.kv_cache + self.working


def read_shape(path: Path) -> ModelShape:
    try:
        with path.open("rb") as f:
            meta = _read_metadata(f)
        size = path.stat().st_size
    except OSError as e:
        raise GGUFError(f"Can't read {path}: {e.strerror or e}") from e
    except (struct.error, UnicodeDecodeError) as e:
        raise GGUFError(f"{path} looks damaged: its header ends too early.") from e
    return _shape(meta, size, path)


def estimate(shape: ModelShape, context: int, slots: int = 4) -> MemoryEstimate:
    """Memory for llama-server started with `-c context` and `-np slots` (4 by default)."""
    # Sliding-window layers keep only what each slot can still see, plus one batch.
    window = min(context, (shape.sliding_window or context) * slots + _UBATCH)
    per_token = _KV_BYTES * (shape.key_length + shape.value_length)
    kv = sum(
        heads * per_token * (window if sliding else context)
        for heads, sliding in zip(shape.kv_heads, shape.sliding, strict=True)
    )
    working = _WORK_BASE + _WORK_PER_TOKEN * context
    return MemoryEstimate(shape.file_size, kv, working, context)


def kv_bytes_per_token(shape: ModelShape) -> int:
    """For full-attention layers; sliding-window layers stop growing at their window."""
    full = sum(h for h, sliding in zip(shape.kv_heads, shape.sliding, strict=True) if not sliding)
    return _KV_BYTES * (shape.key_length + shape.value_length) * full


# --- reading the header ------------------------------------------------------------------


def _read_metadata(f: BinaryIO) -> dict[str, Any]:
    if f.read(4) != _MAGIC:
        raise GGUFError(f"{getattr(f, 'name', 'This file')} isn't a GGUF model file.")
    version, _tensors, count = struct.unpack("<IQQ", f.read(20))
    if version < 2:
        raise GGUFError(f"GGUF version {version} is too old. Convert the model again.")
    meta: dict[str, Any] = {}
    for _ in range(count):
        key = _string(f)
        (kind,) = struct.unpack("<I", f.read(4))
        meta[key] = _value(f, kind, keep=not key.startswith("tokenizer."))
    return meta


def _string(f: BinaryIO) -> str:
    (n,) = struct.unpack("<Q", f.read(8))
    return f.read(n).decode("utf-8")


def _value(f: BinaryIO, kind: int, keep: bool = True) -> Any:
    if kind in _SCALARS:
        fmt = _SCALARS[kind]
        return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
    if kind == _STRING:
        if keep:
            return _string(f)
        (n,) = struct.unpack("<Q", f.read(8))
        f.seek(n, 1)
        return None
    if kind == _ARRAY:
        item, n = struct.unpack("<IQ", f.read(12))
        if not keep and item in _SCALARS:  # the tokenizer's long lists: skip in one go
            f.seek(n * struct.calcsize(_SCALARS[item]), 1)
            return None
        values = [_value(f, item, keep) for _ in range(n)]
        return values if keep else None
    raise GGUFError(f"Unknown GGUF value type {kind}. Is llama.cpp newer than this tool?")


def _shape(meta: dict[str, Any], size: int, path: Path) -> ModelShape:
    arch = meta.get("general.architecture")
    if not isinstance(arch, str):
        raise GGUFError(f"{path} doesn't say which architecture it is.")

    def get(name: str) -> Any:
        return meta.get(f"{arch}.{name}")

    layers, heads, embd = get("block_count"), get("attention.head_count"), get("embedding_length")
    if not isinstance(layers, int) or layers <= 0 or heads is None or embd is None:
        raise GGUFError(f"{path} ({arch}) doesn't describe its layers, so its memory is unknown.")
    kv = get("attention.head_count_kv")
    kv = heads if kv is None else kv
    kv_heads = tuple(kv) if isinstance(kv, list) else (kv,) * layers
    max_heads = max(heads) if isinstance(heads, list) else heads
    key = get("attention.key_length") or embd // max_heads
    value = get("attention.value_length") or key

    window = get("attention.sliding_window")
    pattern = get("attention.sliding_window_pattern")
    if isinstance(pattern, list) and len(pattern) == layers:
        sliding = tuple(bool(p) for p in pattern)
    elif window and arch in _GLOBAL_EVERY:
        every = _GLOBAL_EVERY[arch]
        sliding = tuple((i + 1) % every != 0 for i in range(layers))
    else:  # unknown pattern: count every layer in full, which errs on the safe side
        sliding = (False,) * layers
    return ModelShape(
        architecture=arch,
        file_size=size,
        kv_heads=kv_heads,
        key_length=int(key),
        value_length=int(value),
        sliding_window=int(window) if window and any(sliding) else None,
        sliding=sliding,
        context_length=get("context_length"),
    )
