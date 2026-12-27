"""KV-cache size estimation helpers.

KV bytes per token are computed from model architecture parameters when they are
known (config ``backend.model_info`` or runtime metadata such as Ollama's
``/api/show``). Formula: ``2 (K and V) * layers * kv_heads * head_dim *
bytes_per_element``. When the parameters are unknown the estimate is ``None``
with a reason - it is never guessed.
"""

from __future__ import annotations

from typing import Any


def bytes_per_element(kv_dtype: str | int | None) -> float | None:
    """Map a KV cache dtype name to bytes per element."""
    if kv_dtype is None:
        return 2.0  # fp16 default
    if isinstance(kv_dtype, (int, float)) and not isinstance(kv_dtype, bool):
        return float(kv_dtype)
    name = str(kv_dtype).lower().strip()
    mapping = {
        "f32": 4.0,
        "fp32": 4.0,
        "float32": 4.0,
        "f16": 2.0,
        "fp16": 2.0,
        "float16": 2.0,
        "bf16": 2.0,
        "bfloat16": 2.0,
        "q8_0": 1.0625,
        "int8": 1.0,
        "q8": 1.0,
        "i8": 1.0,
        "q4_0": 0.5625,
        "q4": 0.5,
        "int4": 0.5,
        "q5_0": 0.6875,
        "q5": 0.625,
    }
    if name in mapping:
        return mapping[name]
    return None


def estimate_kv(
    model_info: dict[str, Any] | None,
    *,
    kv_dtype: str | int | None = None,
) -> tuple[float | None, str | None]:
    """Return ``(kv_bytes_per_token, source_or_reason)``."""
    if not model_info:
        return None, "KV parameters unknown (set backend.model_info in config or use a runtime that reports them)"
    layers = model_info.get("layers", model_info.get("block_count", model_info.get("n_layers")))
    kv_heads = model_info.get("kv_heads", model_info.get("head_count_kv"))
    head_dim = model_info.get("head_dim", model_info.get("key_length", model_info.get("value_length")))
    if layers is None or kv_heads is None or head_dim is None:
        return None, "KV parameters incomplete (need layers, kv_heads, head_dim)"
    bpe = bytes_per_element(model_info.get("kv_bytes", model_info.get("bytes_per_element", kv_dtype)))
    if bpe is None:
        return None, f"Unknown KV element size for dtype {kv_dtype!r}"
    if isinstance(kv_heads, (list, tuple)):
        total_heads = sum(int(h) for h in kv_heads)
        source = "per-layer KV heads"
    else:
        total_heads = int(layers) * int(kv_heads)
        source = f"layers={layers}, kv_heads={kv_heads}, head_dim={head_dim}, bytes={bpe}"
    per_token = float(total_heads) * float(head_dim) * 2.0 * bpe
    return per_token, source
