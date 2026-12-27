"""Deterministic in-process mock backend for tests and pipeline dry runs.

It implements a tiny whitespace tokenizer, simulates prefill/decode latency,
can inject OOM/context-overflow failures at chosen prompt sizes, and answers
NIAH prompts by echoing the passphrase found in the prompt. Never use it for
real performance numbers.
"""

from __future__ import annotations

import logging
import re
import time
from typing import Any

from ..config.schema import BackendConfig, RunConfig
from ..errors import RequestFailed
from .base import Backend, GenerationResult, HealthInfo, TokenUsage

_PASSPHRASE_RE = re.compile(r"secret passphrase is ([A-Za-z0-9-]+)\.")


class MockBackend(Backend):
    name = "mock"
    default_base_url = "mock://local"
    supports_managed = False

    def __init__(
        self,
        cfg: BackendConfig,
        run_cfg: RunConfig,
        log: logging.Logger | None = None,
        log_dir: Any = None,
    ) -> None:
        super().__init__(cfg, run_cfg, log, log_dir)
        options = cfg.options or {}
        self.template_delta = int(options.get("template_delta", 3))
        self.prefill_tokens_per_s = float(options.get("prefill_tokens_per_s", 20000.0))
        self.decode_tokens_per_s = float(options.get("decode_tokens_per_s", 2000.0))
        self.oom_above_tokens = options.get("oom_above_tokens")
        self.context_limit_tokens = options.get("context_limit_tokens")
        self.delay_s = float(options.get("delay_s", 0.0))
        self.early_stop_on_calls = {int(c) for c in options.get("early_stop_on_calls", [])}
        # Simulate a prompt cache: a repeated identical request reports its content tokens as cached.
        self.simulate_cache = bool(options.get("simulate_cache", False))
        self._call_count = 0
        self._last_content: str | None = None
        self.model = self.model or "mock-model"

    def health(self) -> HealthInfo:
        return HealthInfo(
            reachable=True,
            model_loaded=True,
            models=[self.model],
            context_limit=self.context_limit_tokens,
            context_limit_source="mock backend option context_limit_tokens",
            version="mock-1",
        )

    def context_limit(self) -> int | None:
        return int(self.context_limit_tokens) if self.context_limit_tokens else None

    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def prepare(self, context_tokens: int, decode_tokens: int) -> None:
        return None

    def generate(
        self,
        content: str,
        *,
        max_tokens: int,
        temperature: float,
        seed: int,
        ignore_eos: bool,
    ) -> GenerationResult:
        prompt_tokens = self.count_tokens(content) + self.template_delta
        cached = 0
        if self.simulate_cache:
            if content == self._last_content:
                cached = max(0, prompt_tokens - self.template_delta)
            self._last_content = content
        return self._respond(
            prompt_tokens, content, max_tokens=max_tokens, ignore_eos=ignore_eos, cached_tokens=cached
        )

    def generate_messages(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int,
        temperature: float,
        seed: int,
        ignore_eos: bool,
    ) -> GenerationResult:
        prompt_tokens = sum(self.count_tokens(str(m.get("content") or "")) for m in messages) + self.template_delta
        joined = "\n".join(str(m.get("content") or "") for m in messages)
        return self._respond(prompt_tokens, joined, max_tokens=max_tokens, ignore_eos=ignore_eos)

    def _respond(
        self,
        prompt_tokens: int,
        content_for_match: str,
        *,
        max_tokens: int,
        ignore_eos: bool,
        cached_tokens: int = 0,
    ) -> GenerationResult:
        self._call_count += 1
        if self.oom_above_tokens is not None and prompt_tokens > int(self.oom_above_tokens):
            raise RequestFailed(
                f"out of memory: failed to allocate KV cache for {prompt_tokens} tokens", "oom"
            )
        if self.context_limit_tokens is not None and prompt_tokens + max_tokens > int(
            self.context_limit_tokens
        ):
            raise RequestFailed(
                f"context length exceeded: {prompt_tokens + max_tokens} tokens > {self.context_limit_tokens}",
                "context_overflow",
            )
        completion = int(max_tokens) if ignore_eos else min(int(max_tokens), 16)
        finish_reason = "length" if ignore_eos else "stop"
        if self._call_count in self.early_stop_on_calls:
            completion = max(1, int(max_tokens) // 4)
            finish_reason = "stop"
        prefill_s = max(0, prompt_tokens - int(cached_tokens)) / self.prefill_tokens_per_s
        decode_s = completion / self.decode_tokens_per_s
        t0 = time.perf_counter()
        if prefill_s > 0:
            time.sleep(prefill_s)
        first = time.perf_counter()
        if decode_s > 0:
            time.sleep(decode_s)
        last = time.perf_counter()
        if self.delay_s:
            time.sleep(self.delay_s)
        match = _PASSPHRASE_RE.search(content_for_match)
        if match:
            text = f"The secret passphrase is {match.group(1)}."
        else:
            text = f"[mock completion of {completion} tokens]"
        return GenerationResult(
            text=text,
            finish_reason=finish_reason,
            usage=TokenUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion,
                cached_tokens=int(cached_tokens),
                reasoning_tokens=0,
                source="usage",
            ),
            client_ttft_s=(first - t0) or None,
            client_total_s=last - t0,
            client_decode_interval_s=(last - first) if completion >= 2 else None,
            server=None,
            chunk_count=max(1, completion // 8),
            first_token_is_content=True,
            streamed=True,
        )

    def profile(self) -> dict[str, Any]:
        return {
            "backend": self.name,
            "base_url": "mock://local",
            "model": self.model,
            "version": "mock-1",
            "context_limit": self.context_limit(),
            "context_limit_source": "mock backend option context_limit_tokens",
            "model_loaded": True,
            "quantization": "mock",
            "kv_bytes_per_token": None,
            "kv_estimate_source": "mock backend",
            "tokenizer": "whitespace",
            "notes": ["Mock backend: synthetic timings, not real performance data"],
        }
