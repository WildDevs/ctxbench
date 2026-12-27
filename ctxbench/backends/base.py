"""Backend abstraction: result types, health info and the Backend interface."""

from __future__ import annotations

import logging
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, ClassVar

from ..config.schema import BackendConfig, RunConfig


@dataclass
class TokenUsage:
    """Token counts for one request (from the backend API, never estimated silently)."""

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cached_tokens: int | None = None
    reasoning_tokens: int | None = None
    source: str = "none"  # "usage" | "timings" | "tokenizer" | "none"

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cached_tokens": self.cached_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "source": self.source,
        }


@dataclass
class ServerTimings:
    """Server-side timings as reported by llama.cpp-style ``timings`` objects."""

    prompt_ms: float | None = None
    predicted_ms: float | None = None
    prompt_n: int | None = None
    predicted_n: int | None = None
    cache_n: int | None = None
    draft_n: int | None = None
    draft_n_accepted: int | None = None
    prompt_per_second: float | None = None
    predicted_per_second: float | None = None
    raw: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_ms": self.prompt_ms,
            "predicted_ms": self.predicted_ms,
            "prompt_n": self.prompt_n,
            "predicted_n": self.predicted_n,
            "cache_n": self.cache_n,
            "draft_n": self.draft_n,
            "draft_n_accepted": self.draft_n_accepted,
            "prompt_per_second": self.prompt_per_second,
            "predicted_per_second": self.predicted_per_second,
        }

    @classmethod
    def from_llama_timings(cls, data: dict[str, Any]) -> "ServerTimings | None":
        """Parse a llama.cpp-style timings object, tolerating missing fields."""
        if not isinstance(data, dict) or not data:
            return None

        def num(key: str) -> float | None:
            value = data.get(key)
            if isinstance(value, bool) or value is None:
                return None
            try:
                return float(value)
            except (TypeError, ValueError):
                return None

        def integer(key: str) -> int | None:
            value = num(key)
            return int(value) if value is not None else None

        timings = cls(
            prompt_ms=num("prompt_ms"),
            predicted_ms=num("predicted_ms"),
            prompt_n=integer("prompt_n"),
            predicted_n=integer("predicted_n"),
            cache_n=integer("cache_n"),
            draft_n=integer("draft_n"),
            draft_n_accepted=integer("draft_n_accepted"),
            prompt_per_second=num("prompt_per_second"),
            predicted_per_second=num("predicted_per_second"),
            raw={k: v for k, v in data.items() if isinstance(v, (int, float, str, bool))},
        )
        if timings.prompt_ms is None and timings.predicted_ms is None:
            return None
        return timings


@dataclass
class GenerationResult:
    """Outcome of a single streaming generation request."""

    text: str | None
    finish_reason: str | None
    usage: TokenUsage
    client_ttft_s: float | None
    client_total_s: float
    client_decode_interval_s: float | None
    server: ServerTimings | None = None
    chunk_count: int = 0
    first_token_is_content: bool = True
    streamed: bool = True
    prompt_tokens_expected: int | None = None
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class HealthInfo:
    """Health/probe result of a backend endpoint."""

    reachable: bool
    model_loaded: bool | None = None
    models: list[str] = field(default_factory=list)
    context_limit: int | None = None
    context_limit_source: str | None = None
    version: str | None = None
    detail: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def resolve_api_key(cfg: BackendConfig) -> str | None:
    """Resolve an API key from the config or the environment (never from result files)."""
    if cfg.api_key:
        return cfg.api_key
    if cfg.api_key_env:
        value = os.environ.get(cfg.api_key_env)
        if value:
            return value.strip()
    return None


class Backend(ABC):
    """Interface implemented by every backend adapter."""

    name: ClassVar[str] = "base"
    default_base_url: ClassVar[str | None] = None
    supports_managed: ClassVar[bool] = True
    default_command: ClassVar[list[str] | None] = None

    def __init__(
        self,
        cfg: BackendConfig,
        run_cfg: RunConfig,
        log: logging.Logger | None = None,
        log_dir: Any = None,
    ) -> None:
        from pathlib import Path

        self.cfg = cfg
        self.run_cfg = run_cfg
        self.log = log or logging.getLogger(f"ctxbench.backends.{self.name}")
        self.base_url = (cfg.base_url or self.default_base_url or "").rstrip("/")
        self.model = cfg.model
        self.api_key = resolve_api_key(cfg)
        self.timeout_s = float(run_cfg.timeout_s)
        self.connect_timeout_s = 10.0
        self._managed = None  # set by subclasses that spawn a server
        self.log_dir = Path(log_dir) if log_dir else Path(run_cfg.output_dir) / "server-logs"
        self.notes: list[str] = []
        # Set by the runner for warm-cache mode: adapters that support a request-level
        # prompt-cache switch (llama.cpp cache_prompt) enable it while this is true.
        self.cache_prompt: bool | None = None
        # One HTTP session per backend; subclasses add auth/accept headers.
        import requests

        from .. import __version__

        self.session = requests.Session()
        self.session.headers.update({"User-Agent": f"ctxbench/{__version__}"})

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        """Connect to the backend (and start a managed server if configured)."""
        self.connect()

    def connect(self) -> None:
        info = self.health()
        if not info.reachable:
            from ..errors import BackendUnavailable

            raise BackendUnavailable(
                f"Backend '{self.name}' is not reachable at {self.base_url}"
                + (f" ({info.detail})" if info.detail else "")
            )
        if info.models and self.model and self.model not in info.models:
            from ..errors import BackendUnavailable

            raise BackendUnavailable(
                f"Model '{self.model}' is not available on backend '{self.name}'"
                f" at {self.base_url}. Available: {', '.join(info.models[:8])}"
            )
        if self.model is None and info.models:
            self.model = info.models[0]
            self.log.info("No model configured; using '%s'", self.model)

    def stop(self) -> None:
        if self._managed is not None:
            try:
                self._managed.stop()
            except Exception as exc:  # noqa: BLE001 - best effort shutdown
                self.log.warning("Failed to stop managed server: %s", exc)
            self._managed = None
        try:
            self.session.close()
        except Exception:  # noqa: BLE001 - closing is best effort
            pass

    def recover(self) -> None:
        """Bring the backend back after a failure; raise BackendUnavailable if impossible."""
        info = self.health()
        if not info.reachable:
            from ..errors import BackendUnavailable

            raise BackendUnavailable(
                f"Backend '{self.name}' is not reachable after failure"
                + (f" ({info.detail})" if info.detail else "")
            )

    # ------------------------------------------------------------------ capability
    @abstractmethod
    def health(self) -> HealthInfo:
        """Probe the backend without starting long-running work."""

    def context_limit(self) -> int | None:
        return self.health().context_limit

    def count_tokens(self, text: str) -> int | None:
        """Count tokens of *content* using the backend tokenizer; None if unsupported."""
        return None

    def prepare(self, context_tokens: int, decode_tokens: int) -> None:
        """Prepare for a measurement point (set context budget, restart if needed)."""
        return None

    @abstractmethod
    def generate(
        self,
        content: str,
        *,
        max_tokens: int,
        temperature: float,
        seed: int,
        ignore_eos: bool,
    ) -> GenerationResult:
        """Run one streaming chat/completion request and return measured timings."""

    def generate_messages(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int,
        temperature: float,
        seed: int,
        ignore_eos: bool,
    ) -> GenerationResult:
        """Run one streaming chat request with an explicit message list (multi-turn mode)."""
        from ..errors import RequestFailed

        raise RequestFailed(
            f"backend '{self.name}' does not support multi-turn chat requests", "invalid_request"
        )

    # ------------------------------------------------------------------ introspection
    def profile(self) -> dict[str, Any]:
        """Backend/model facts for the report (version, limits, KV estimate, notes)."""
        info = self.health()
        return {
            "backend": self.name,
            "base_url": self.base_url,
            "model": self.model,
            "version": info.version,
            "context_limit": info.context_limit,
            "context_limit_source": info.context_limit_source,
            "model_loaded": info.model_loaded,
            "notes": list(self.notes),
        }

    def own_pids(self) -> set[int]:
        """PIDs that belong to this backend (excluded from 'other GPU processes')."""
        if self._managed is not None and self._managed.pid:
            return {self._managed.pid}
        return set()

    def server_pids(self) -> list[int]:
        """PIDs to sample RSS for."""
        return sorted(self.own_pids())

    def _ensure_model(self, models: list[str]) -> str | None:
        if self.model is None and models:
            self.model = models[0]
        return self.model
