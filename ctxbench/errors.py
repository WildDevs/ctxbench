"""Error types and error classification for backend requests.

Every failed measurement is stored with an ``error_class`` so that reports can
aggregate failures (OOM, context overflow, timeout, server crash, ...) instead of
aborting a sweep.
"""

from __future__ import annotations

import re
from typing import Any

# Canonical error classes used in result files and reports.
ERROR_CLASSES: tuple[str, ...] = (
    "timeout",
    "oom",
    "context_overflow",
    "server_crash",
    "server_unavailable",
    "connection_error",
    "http_error",
    "invalid_request",
    "skipped",
    "interrupted",
    "unknown",
)

# Capacity errors: repeating the same point will not succeed and larger points
# are unlikely to succeed either.
CAPACITY_ERRORS = frozenset({"oom", "context_overflow", "timeout"})

_OOM_PATTERNS = re.compile(
    r"out of memory|oom[-_ ]?kill|cuda error|hip error|failed to allocate|cannot allocate"
    r"|can't allocate|insufficient memory|not enough memory|memory allocation fail"
    r"|unable to allocate|alloc(ation)? failed|ggml_backend.*alloc|bad_alloc"
    r"|outofmemory|vram.*(exceed|insufficient)|insufficient (vram|gpu memory)",
    re.IGNORECASE,
)

_CONTEXT_PATTERNS = re.compile(
    r"context (length|window|size|limit)|exceeds? (the )?(maximum|max|available|context|model)"
    r"|too many tokens|maximum context|prompt is too long|token limit|n_ctx"
    r"|context_length_exceeded|input length .* exceed|longer than the maximum"
    r"|does not fit|tokens? exceed|requested .* tokens .* (exceed|greater)"
    r"|prompt.*(too long|too large)|max_model_len",
    re.IGNORECASE,
)

_TIMEOUT_PATTERNS = re.compile(r"timed? ?out|timeout|deadline exceeded", re.IGNORECASE)

_CRASH_PATTERNS = re.compile(
    r"connection (reset|aborted|closed)|broken pipe|remote end closed|unexpected eof"
    r"|chunked encoding|server (closed|crashed|died)|process (exited|terminated)"
    r"|segmentation fault|core dumped|llama-server process has terminated",
    re.IGNORECASE,
)


def classify_message(text: str | None) -> str | None:
    """Classify an error message. Returns an error class or ``None``."""
    if not text:
        return None
    if _OOM_PATTERNS.search(text):
        return "oom"
    if _CONTEXT_PATTERNS.search(text):
        return "context_overflow"
    if _TIMEOUT_PATTERNS.search(text):
        return "timeout"
    if _CRASH_PATTERNS.search(text):
        return "server_crash"
    return None


def classify_http_status(status: int, body: str | None = None) -> str:
    """Classify an HTTP error by status code and response body."""
    msg_class = classify_message(body)
    if msg_class in ("oom", "context_overflow", "timeout"):
        return msg_class
    if status in (400, 404, 409, 413, 422):
        return "context_overflow" if status == 413 else "invalid_request"
    if status == 429:
        return "http_error"
    if status in (502, 503, 504):
        return "server_unavailable"
    if 500 <= status < 600:
        return msg_class or "http_error"
    return msg_class or "http_error"


class BenchError(Exception):
    """Base class for all benchmark errors."""


class ConfigError(BenchError):
    """Invalid configuration or CLI usage."""


class BackendUnavailable(BenchError):
    """The backend cannot be reached or the requested model is not available."""


class RequestFailed(BenchError):
    """A single backend request failed in a classified way."""

    def __init__(
        self,
        message: str,
        error_class: str = "unknown",
        *,
        status: int | None = None,
        detail: str | None = None,
        retriable: bool = False,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.error_class = error_class if error_class in ERROR_CLASSES else "unknown"
        self.status = status
        self.detail = detail
        self.retriable = retriable

    def to_dict(self) -> dict[str, Any]:
        return {
            "error_class": self.error_class,
            "error_message": self.message,
            "error_status": self.status,
            "error_detail": (self.detail or "")[:1000] or None,
        }

    def __str__(self) -> str:  # pragma: no cover - trivial
        return f"[{self.error_class}] {self.message}"
