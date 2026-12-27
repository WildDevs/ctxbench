"""Error classification tests."""

from __future__ import annotations

import pytest

from ctxbench.errors import RequestFailed, classify_http_status, classify_message


@pytest.mark.parametrize(
    "text,expected",
    [
        ("CUDA out of memory. Tried to allocate 2.00 GiB", "oom"),
        ("failed to allocate KV cache", "oom"),
        ("Insufficient VRAM for context", "oom"),
        ("the request exceeds the available context size", "context_overflow"),
        ("This model's maximum context length is 8192 tokens", "context_overflow"),
        ("prompt is too long: 12000 tokens > 8192 maximum", "context_overflow"),
        ("context_length_exceeded", "context_overflow"),
        ("Request timed out after 300s", "timeout"),
        ("server closed the connection unexpectedly", "server_crash"),
        ("llama-server process has terminated: segfault", "server_crash"),
    ],
)
def test_classify_message(text, expected):
    assert classify_message(text) == expected


def test_classify_message_none_for_unrelated_text():
    assert classify_message("invalid temperature: must be >= 0") is None
    assert classify_message("") is None
    assert classify_message(None) is None


@pytest.mark.parametrize(
    "status,body,expected",
    [
        (400, "bad request: unknown field", "invalid_request"),
        (400, "context length exceeded", "context_overflow"),
        (413, "payload too large", "context_overflow"),
        (500, "CUDA out of memory", "oom"),
        (500, "internal error", "http_error"),
        (503, "loading model", "server_unavailable"),
        (429, "too many requests", "http_error"),
        (422, "invalid", "invalid_request"),
    ],
)
def test_classify_http_status(status, body, expected):
    assert classify_http_status(status, body) == expected


def test_request_failed_normalizes_unknown_class():
    error = RequestFailed("boom", "not-a-class")
    assert error.error_class == "unknown"
    payload = error.to_dict()
    assert payload["error_class"] == "unknown"
    assert payload["error_message"] == "boom"


def test_request_failed_keeps_detail_and_status():
    error = RequestFailed("oom", "oom", status=500, detail="x" * 5000)
    payload = error.to_dict()
    assert payload["error_status"] == 500
    assert len(payload["error_detail"]) == 1000
