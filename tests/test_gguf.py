"""Memory estimates from GGUF headers. The expected KV cache sizes are llama-server's own
(b13368), from its log for the real models these headers copy."""

from __future__ import annotations

import struct
from pathlib import Path

import pytest

from quanterpretation.gguf import GGUFError, estimate, kv_bytes_per_token, read_shape

MiB = 2**20


def _string(s: str) -> bytes:
    data = s.encode()
    return struct.pack("<Q", len(data)) + data


def _value(v: object) -> bytes:
    if isinstance(v, bool):
        return struct.pack("<I?", 7, v)
    if isinstance(v, int):
        return struct.pack("<II", 4, v)
    if isinstance(v, float):
        return struct.pack("<If", 6, v)
    if isinstance(v, str):
        return struct.pack("<I", 8) + _string(v)
    assert isinstance(v, list)
    if all(isinstance(x, str) for x in v):
        return struct.pack("<IIQ", 9, 8, len(v)) + b"".join(_string(x) for x in v)
    return struct.pack("<IIQ", 9, 4, len(v)) + b"".join(struct.pack("<I", x) for x in v)


def write_gguf(path: Path, meta: dict[str, object], weights: int = 1000) -> Path:
    """A GGUF header with this metadata, padded with `weights` bytes of pretend tensors."""
    body = b"".join(_string(k) + _value(v) for k, v in meta.items())
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, len(meta)) + body + bytes(weights))
    return path


def llama(arch: str = "llama", **extra: object) -> dict[str, object]:
    """Llama 3.1 8B's shape, with a tokenizer to skip over."""
    return {
        "general.architecture": arch,
        "general.name": "Test",
        f"{arch}.block_count": 32,
        f"{arch}.context_length": 131072,
        f"{arch}.embedding_length": 4096,
        f"{arch}.attention.head_count": 32,
        f"{arch}.attention.head_count_kv": 8,
        "tokenizer.ggml.tokens": ["a", "bb", "ccc"],
        "tokenizer.ggml.token_type": [1, 1, 1],
        **extra,
    }


def test_reads_the_shape_and_skips_the_tokenizer(tmp_path):
    path = write_gguf(tmp_path / "m.gguf", llama())
    shape = read_shape(path)
    assert (shape.architecture, shape.layers, shape.kv_heads[0]) == ("llama", 32, 8)
    assert (shape.key_length, shape.value_length) == (128, 128)  # 4096 / 32 heads
    assert (shape.context_length, shape.file_size) == (131072, path.stat().st_size)
    assert shape.sliding_window is None and not any(shape.sliding)


@pytest.mark.parametrize(("context", "kv_mib"), [(4096, 512), (16384, 2048), (32768, 4096)])
def test_kv_cache_matches_llama_server(tmp_path, context, kv_mib):
    shape = read_shape(write_gguf(tmp_path / "m.gguf", llama(), weights=5000))
    e = estimate(shape, context)
    assert e.kv_cache == kv_mib * MiB
    assert e.weights == shape.file_size
    assert e.total == e.weights + e.kv_cache + e.working
    assert kv_bytes_per_token(shape) == 128 * 1024


def test_sliding_window_layers_stop_growing(tmp_path):
    # Gemma 3 12B: 48 layers, one in six remembers everything, the rest the last 1024 tokens.
    meta = llama(
        "gemma3",
        **{
            "gemma3.block_count": 48,
            "gemma3.embedding_length": 3840,
            "gemma3.attention.head_count": 16,
            "gemma3.attention.key_length": 256,
            "gemma3.attention.value_length": 256,
            "gemma3.attention.sliding_window": 1024,
        },
    )
    shape = read_shape(write_gguf(tmp_path / "g.gguf", meta))
    assert (sum(shape.sliding), shape.sliding_window) == (40, 1024)
    assert estimate(shape, 4096).kv_cache == (256 + 1280) * MiB
    # 4 slots x 1024 + one batch of 512 = 4608 tokens for the sliding layers.
    assert estimate(shape, 16384).kv_cache == (1024 + 1440) * MiB
    assert kv_bytes_per_token(shape) == 64 * 1024


def test_layers_marked_in_the_file_and_layers_without_attention(tmp_path):
    meta = llama(
        **{
            "llama.block_count": 4,
            "llama.attention.head_count_kv": [8, 0, 8, 0],  # a hybrid model
            "llama.attention.sliding_window": 512,
            "llama.attention.sliding_window_pattern": [True, False, False, False],
        }
    )
    shape = read_shape(write_gguf(tmp_path / "h.gguf", meta))
    per_layer = 8 * 2 * (128 + 128)  # heads x f16 x (key + value)
    assert estimate(shape, 8192, slots=1).kv_cache == per_layer * (1024 + 8192)


def test_unknown_sliding_pattern_counts_every_layer_in_full(tmp_path):
    meta = llama("mystery", **{"mystery.attention.sliding_window": 4096})
    shape = read_shape(write_gguf(tmp_path / "x.gguf", meta))
    assert shape.sliding_window is None  # erring on the safe side: more memory, not less
    assert estimate(shape, 4096).kv_cache == 512 * MiB


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (b"not a model at all", "isn't a GGUF model file"),
        (b"GGUF" + struct.pack("<IQQ", 3, 0, 5), "damaged"),
    ],
)
def test_files_that_cant_be_read(tmp_path, content, message):
    path = tmp_path / "bad.gguf"
    path.write_bytes(content)
    with pytest.raises(GGUFError, match=message):
        read_shape(path)


def test_missing_layer_details(tmp_path):
    path = write_gguf(tmp_path / "m.gguf", {"general.architecture": "llama"})
    with pytest.raises(GGUFError, match="doesn't describe its layers"):
        read_shape(path)


def test_missing_file(tmp_path):
    with pytest.raises(GGUFError, match="Can't read"):
        read_shape(tmp_path / "gone.gguf")
