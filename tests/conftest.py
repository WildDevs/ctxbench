"""Shared test helpers: regex tokenizer and temporary benchmark configs."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from ctxbench.config import BenchConfig, bench_config_from_dict

_TOKEN_RE = re.compile(r"\w+|[^\w\s]")


class RegexTokenizer:
    """Deterministic toy tokenizer: words and single punctuation characters."""

    def count(self, text: str) -> int:
        return len(_TOKEN_RE.findall(text))


def mock_config(
    tmp_path: Path,
    *,
    contexts: list[str] | None = None,
    repetitions: int = 2,
    warmup: int = 1,
    decode_tokens: list[int] | None = None,
    niah_enabled: bool = True,
    niah_positions: list[float] | None = None,
    niah_repetitions: int = 1,
    options: dict[str, Any] | None = None,
    order: str = "ascending",
    seed: int = 3,
    extra_run: dict[str, Any] | None = None,
) -> BenchConfig:
    raw: dict[str, Any] = {
        "run": {
            "name": "test-run",
            "output_dir": str(tmp_path),
            "contexts": contexts or ["512", "1K"],
            "repetitions": repetitions,
            "warmup": warmup,
            "decode_tokens": decode_tokens or [16],
            "order": order,
            "seed": seed,
            "preflight": False,
            "sample_interval_s": 0.05,
            "timeout_s": 30,
        },
        "niah": {
            "enabled": niah_enabled,
            "positions": niah_positions if niah_positions is not None else [0.0, 0.5, 1.0],
            "max_tokens": 32,
            "repetitions": niah_repetitions,
        },
        "backend": {
            "name": "mock",
            "model": "mock-model",
            "options": {
                "prefill_tokens_per_s": 500000.0,
                "decode_tokens_per_s": 50000.0,
                **(options or {}),
            },
        },
        "system": {"gpu_index": None},
    }
    if extra_run:
        raw["run"].update(extra_run)
    return bench_config_from_dict(raw)
