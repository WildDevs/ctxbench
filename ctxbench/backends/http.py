"""Shared HTTP helpers: error classification, SSE parsing, JSON calls."""

from __future__ import annotations

import json
import time
from typing import Any, Iterator

import requests

from ..errors import RequestFailed, classify_http_status, classify_message


def classify_exception(exc: Exception) -> RequestFailed:
    """Convert a requests/OS exception into a classified :class:`RequestFailed`."""
    message = str(exc) or exc.__class__.__name__
    from_message = classify_message(message)
    if from_message:
        return RequestFailed(message, from_message)
    if isinstance(exc, requests.exceptions.Timeout):
        return RequestFailed(f"Request timed out: {message}", "timeout")
    if isinstance(exc, requests.exceptions.ChunkedEncodingError):
        return RequestFailed(f"Stream interrupted: {message}", "server_crash")
    if isinstance(exc, requests.exceptions.ConnectionError):
        lowered = message.lower()
        if "refused" in lowered or "failed to establish" in lowered or "name or service" in lowered:
            return RequestFailed(
                f"Backend connection failed: {message}", "server_unavailable"
            )
        return RequestFailed(f"Connection error during request: {message}", "server_crash")
    if isinstance(exc, requests.exceptions.RequestException):
        return RequestFailed(f"HTTP request error: {message}", "connection_error")
    return RequestFailed(f"{exc.__class__.__name__}: {message}", "unknown")


def response_error(resp: requests.Response, *, max_body: int = 1200) -> RequestFailed:
    """Build a classified error from an HTTP error response."""
    try:
        body = resp.text[:max_body]
    except Exception:  # noqa: BLE001 - body may already be consumed
        body = ""
    error_class = classify_http_status(resp.status_code, body)
    snippet = " ".join(body.split())[:300]
    return RequestFailed(
        f"HTTP {resp.status_code} from {resp.url}: {snippet or resp.reason}",
        error_class,
        status=resp.status_code,
        detail=body,
        retriable=resp.status_code in (429, 502, 503, 504),
    )


def get_json(session: requests.Session, url: str, timeout: float = 10.0, **kwargs: Any) -> Any:
    """GET a JSON document; raises RequestFailed on transport/HTTP errors."""
    try:
        resp = session.get(url, timeout=timeout, **kwargs)
    except Exception as exc:  # noqa: BLE001 - converted to classified error
        raise classify_exception(exc) from exc
    if resp.status_code >= 400:
        raise response_error(resp)
    try:
        return resp.json()
    except ValueError as exc:
        raise RequestFailed(f"Non-JSON response from {url}: {resp.text[:200]}", "invalid_request") from exc


def post_json(
    session: requests.Session,
    url: str,
    payload: dict[str, Any],
    timeout: float,
    **kwargs: Any,
) -> Any:
    """POST JSON and return the parsed JSON body; raises RequestFailed on errors."""
    try:
        resp = session.post(url, json=payload, timeout=(min(10.0, timeout), timeout), **kwargs)
    except Exception as exc:  # noqa: BLE001
        raise classify_exception(exc) from exc
    if resp.status_code >= 400:
        raise response_error(resp)
    try:
        return resp.json()
    except ValueError as exc:
        raise RequestFailed(f"Non-JSON response from {url}: {resp.text[:200]}", "invalid_request") from exc


def iter_sse_json(resp: requests.Response) -> Iterator[tuple[float, dict[str, Any]]]:
    """Yield ``(arrival_time, parsed_json)`` for each ``data:`` SSE event."""
    for raw in resp.iter_lines(decode_unicode=False):
        if not raw:
            continue
        if not raw.startswith(b"data:"):
            continue
        payload = raw[5:].strip()
        if not payload or payload == b"[DONE]":
            if payload == b"[DONE]":
                break
            continue
        try:
            obj = json.loads(payload)
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if isinstance(obj, dict):
            yield time.perf_counter(), obj


def iter_ndjson(resp: requests.Response) -> Iterator[tuple[float, dict[str, Any]]]:
    """Yield ``(arrival_time, parsed_json)`` for each NDJSON line (Ollama style)."""
    for raw in resp.iter_lines(decode_unicode=False):
        if not raw:
            continue
        try:
            obj = json.loads(raw.decode("utf-8", errors="replace"))
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            yield time.perf_counter(), obj
