"""Derive comparable timing metrics from a backend generation result."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover
    from ..backends.base import GenerationResult


def _f(value: float | None, digits: int = 4) -> float | None:
    if value is None:
        return None
    return round(float(value), digits)


def derive_metrics(
    result: "GenerationResult",
    *,
    target_prompt_tokens: int,
    target_decode_tokens: int,
) -> dict[str, Any]:
    """Compute TTFT, prefill/decode throughput, TTC and prompt-length checks.

    Definitions (recorded in every result file):

    * ``ttft_s``: client-observed time from request start to the first generated
      token received over the streaming connection (queueing/HTTP overhead
      included, one-token decode excluded only when the server reports exact
      prefill timing).
    * ``prefill_s`` / ``prefill_tps``: server-reported prompt-evaluation time
      and tokens when the backend reports them (preferred), otherwise TTFT and
      ``prompt_tokens - cached_tokens``. ``prefill_source`` names the source.
    * ``decode_s`` / ``decode_tps``: server-reported generation time and
      completion tokens when available, otherwise the interval between first and
      last streamed token with ``completion_tokens - 1`` tokens. ``decode_source``
      names the source.
    * ``ttc_s``: client-observed request start to the final chunk (time to
      completion).
    """
    usage = result.usage
    server = result.server
    prompt_tokens = usage.prompt_tokens
    completion_tokens = usage.completion_tokens
    cached = usage.cached_tokens

    ttft_s = result.client_ttft_s
    ttc_s = result.client_total_s

    metrics: dict[str, Any] = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cached_tokens": cached,
        "reasoning_tokens": usage.reasoning_tokens,
        "usage_source": usage.source,
        "finish_reason": result.finish_reason,
        "ttft_s": _f(ttft_s),
        "ttc_s": _f(ttc_s),
        "prefill_s": None,
        "prefill_tokens": None,
        "prefill_tps": None,
        "prefill_source": None,
        "decode_s": None,
        "decode_tokens_measured": None,
        "decode_tps": None,
        "decode_source": None,
        "client_decode_tps": None,
    }

    # --- prefill ---------------------------------------------------------
    prefill_s: float | None = None
    prefill_tokens: int | None = None
    prefill_source: str | None = None
    if server is not None and server.prompt_ms is not None and server.prompt_ms > 0:
        prefill_s = server.prompt_ms / 1000.0
        if server.prompt_n is not None:
            prefill_tokens = int(server.prompt_n)
        elif prompt_tokens is not None:
            prefill_tokens = prompt_tokens - (cached or 0)
        prefill_source = "server"
    elif ttft_s is not None and ttft_s > 0 and prompt_tokens is not None:
        prefill_s = ttft_s
        prefill_tokens = prompt_tokens - (cached or 0)
        prefill_source = "client"
    if prefill_s and prefill_tokens is not None and prefill_tokens > 0:
        metrics["prefill_s"] = _f(prefill_s)
        metrics["prefill_tokens"] = prefill_tokens
        metrics["prefill_tps"] = _f(prefill_tokens / prefill_s, 3)
        metrics["prefill_source"] = prefill_source

    # --- decode ----------------------------------------------------------
    decode_tps: float | None = None
    decode_s: float | None = None
    decode_n: int | None = None
    decode_source: str | None = None
    if server is not None and server.predicted_ms is not None and server.predicted_ms > 0:
        decode_s = server.predicted_ms / 1000.0
        decode_n = completion_tokens if completion_tokens is not None else server.predicted_n
        if decode_n is not None and decode_n > 0:
            decode_tps = decode_n / decode_s
            decode_source = "server"
    if decode_tps is None and completion_tokens is not None and completion_tokens >= 2:
        interval = result.client_decode_interval_s
        if interval is not None and interval > 0:
            decode_s = interval
            decode_n = completion_tokens - 1
            decode_tps = decode_n / interval
            decode_source = "client"
    if decode_tps is not None:
        metrics["decode_s"] = _f(decode_s)
        metrics["decode_tokens_measured"] = decode_n
        metrics["decode_tps"] = _f(decode_tps, 3)
        metrics["decode_source"] = decode_source

    # Client-side decode estimate is always recorded when available, for transparency.
    if completion_tokens is not None and completion_tokens >= 2:
        interval = result.client_decode_interval_s
        if interval is not None and interval > 0:
            metrics["client_decode_tps"] = _f((completion_tokens - 1) / interval, 3)

    # --- prompt length checks --------------------------------------------
    entry = result.prompt_tokens_expected
    error = None
    if prompt_tokens is not None:
        error = prompt_tokens - target_prompt_tokens
    metrics["prompt_len_error"] = error
    metrics["prompt_len_ok"] = (abs(error) <= 1) if error is not None else None
    metrics["truncated"] = bool(error is not None and error < -1)
    # Speculative decoding / drafting counters when the backend reports them (llama.cpp timings).
    draft_n = server.draft_n if server is not None else None
    draft_accepted = server.draft_n_accepted if server is not None else None
    metrics["draft_n"] = draft_n
    metrics["draft_n_accepted"] = draft_accepted
    metrics["draft_accept_rate"] = (
        _f(draft_accepted / draft_n, 4)
        if (draft_n and draft_accepted is not None and draft_n > 0)
        else None
    )
    metrics["draft_tokens_per_step"] = (
        _f(completion_tokens / draft_n, 3) if (draft_n and completion_tokens) else None
    )
    metrics["prompt_tokens_expected"] = entry
    metrics["decode_target_tokens"] = target_decode_tokens
    metrics["server_timings"] = server.to_dict() if server is not None else None
    metrics["stream"] = {
        "chunks": result.chunk_count,
        "first_token_is_content": result.first_token_is_content,
        "streamed": result.streamed,
    }
    return metrics
