"""HTTP-level tests for the OpenAI-compatible backend against a local stub server."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from ctxbench.backends import create_backend
from ctxbench.config import bench_config_from_dict
from ctxbench.metrics.timings import derive_metrics


class StubState:
    def __init__(
        self,
        *,
        delay: float = 0.03,
        prompt_tokens: int = 40,
        completion_tokens: int = 4,
        timings: dict[str, Any] | None = None,
        nonstream: bool = False,
        no_usage: bool = False,
    ) -> None:
        self.delay = delay
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.timings = timings
        self.nonstream = nonstream
        self.no_usage = no_usage
        self.requests: list[dict[str, Any]] = []
        self.lock = threading.Lock()


def _make_handler(state: StubState):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def log_message(self, fmt, *args):  # noqa: A003 - silence test server
            return

        def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802
            if self.path == "/v1/models":
                self._send_json(
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": "stub-model",
                                "object": "model",
                                "context_length": 8192,
                            }
                        ],
                    }
                )
            elif self.path == "/version":
                self._send_json({"version": "9.9.9-stub"})
            elif self.path == "/health":
                self._send_json({"status": "ok"})
            else:
                self._send_json({"error": "not found"}, status=404)

        def do_POST(self):  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length else b"{}"
            body = json.loads(raw or b"{}")
            if self.path in ("/tokenize", "/v1/tokenize"):
                text = body.get("content") or body.get("prompt") or ""
                tokens = text.split()
                self._send_json({"count": len(tokens), "tokens": tokens})
                return
            if self.path != "/v1/chat/completions":
                self._send_json({"error": "not found"}, status=404)
                return
            with state.lock:
                state.requests.append(body)
            if body.get("stream") and not state.nonstream:
                self._stream(body)
            else:
                self._nonstream()

        def _stream(self, body: dict[str, Any]) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            chunks: list[dict[str, Any]] = [
                {"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]}
            ]
            for i in range(state.completion_tokens):
                chunks.append(
                    {
                        "choices": [
                            {"index": 0, "delta": {"content": f"tok{i} "}, "finish_reason": None}
                        ]
                    }
                )
            if state.timings is not None:
                chunks.append({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "timings": state.timings})
            else:
                chunks.append({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
            for idx, chunk in enumerate(chunks):
                if idx > 1:
                    time.sleep(state.delay)
                self.wfile.write(("data: " + json.dumps(chunk) + "\n\n").encode())
                self.wfile.flush()
            if not state.no_usage:
                usage_chunk = {
                    "choices": [],
                    "usage": {
                        "prompt_tokens": state.prompt_tokens,
                        "completion_tokens": state.completion_tokens,
                        "prompt_tokens_details": {"cached_tokens": 3},
                        "completion_tokens_details": {"reasoning_tokens": 0},
                    },
                }
                self.wfile.write(("data: " + json.dumps(usage_chunk) + "\n\n").encode())
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

        def _nonstream(self) -> None:
            self._send_json(
                {
                    "id": "chatcmpl-stub",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "tok0 tok1 "},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": state.prompt_tokens,
                        "completion_tokens": state.completion_tokens,
                    },
                }
            )

    return Handler


@pytest.fixture()
def stub_factory():
    servers: list[ThreadingHTTPServer] = []

    def _start(**kwargs):
        state = StubState(**kwargs)
        server = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(state))
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        servers.append(server)
        return state, port

    yield _start
    for server in servers:
        server.shutdown()
        server.server_close()


def _backend(port: int, **options: Any):
    cfg = bench_config_from_dict(
        {
            "run": {"contexts": ["1K"], "repetitions": 1, "preflight": False},
            "backend": {
                "name": "openai",
                "base_url": f"http://127.0.0.1:{port}/v1",
                "model": "stub-model",
                "options": options,
            },
        }
    )
    backend = create_backend(cfg.backend, cfg.run)
    backend.start()
    return backend


def test_openai_streaming_usage_and_timings(stub_factory):
    timings = {
        "prompt_n": 30,
        "prompt_ms": 500.0,
        "prompt_per_second": 60.0,
        "predicted_n": 4,
        "predicted_ms": 100.0,
        "predicted_per_second": 40.0,
        "cache_n": 10,
    }
    state, port = stub_factory(delay=0.02, prompt_tokens=40, completion_tokens=4, timings=timings)
    backend = _backend(port)
    try:
        info = backend.health()
        assert info.reachable is True
        assert info.models == ["stub-model"]
        assert info.context_limit == 8192
        assert backend.context_limit() == 8192
        assert backend.count_tokens("a b c d") == 4

        result = backend.generate("hello world", max_tokens=8, temperature=0.0, seed=7, ignore_eos=True)
        assert result.usage.prompt_tokens == 40
        assert result.usage.completion_tokens == 4
        assert result.usage.cached_tokens == 3
        assert result.usage.source == "usage"
        assert result.text == "tok0 tok1 tok2 tok3 "
        assert result.finish_reason == "stop"
        assert result.chunk_count == 4
        assert result.client_ttft_s is not None and result.client_ttft_s > 0
        assert result.client_total_s >= result.client_ttft_s
        assert result.client_decode_interval_s is not None and result.client_decode_interval_s > 0
        assert result.server is not None
        assert result.server.prompt_ms == 500.0
        assert result.server.cache_n == 10

        metrics = derive_metrics(result, target_prompt_tokens=1024, target_decode_tokens=128)
        assert metrics["prefill_source"] == "server"
        assert metrics["prefill_tokens"] == 30
        assert metrics["prefill_tps"] == pytest.approx(60.0, rel=1e-3)
        assert metrics["decode_source"] == "server"
        assert metrics["decode_tps"] == pytest.approx(40.0, rel=1e-3)
        assert metrics["prompt_len_error"] == 40 - 1024
        assert metrics["truncated"] is True
        assert metrics["prompt_len_ok"] is False

        body = state.requests[-1]
        assert body["stream"] is True
        assert body["stream_options"] == {"include_usage": True}
        assert body["seed"] == 7
        assert body["ignore_eos"] is True
        assert body["max_tokens"] == 8
        assert body["messages"][0]["content"] == "hello world"
    finally:
        backend.stop()


def test_openai_client_timing_fallback_without_timings(stub_factory):
    state, port = stub_factory(delay=0.01, prompt_tokens=40, completion_tokens=4)
    backend = _backend(port)
    try:
        result = backend.generate("hello world", max_tokens=8, temperature=0.0, seed=1, ignore_eos=False)
        assert result.server is None
        metrics = derive_metrics(result, target_prompt_tokens=40, target_decode_tokens=8)
        assert metrics["prefill_source"] == "client"
        assert metrics["prefill_tokens"] == 37  # prompt_tokens - cached_tokens
        assert metrics["decode_source"] == "client"
        assert metrics["decode_tokens_measured"] == 3  # completion_tokens - 1
        assert metrics["decode_tps"] > 0
        assert metrics["client_decode_tps"] > 0
        assert metrics["prompt_len_error"] == 0
        assert metrics["prompt_len_ok"] is True
        assert backend.cfg.options.get("send_seed", True) is True
    finally:
        backend.stop()


def test_openai_nonstream_fallback_marks_ttft_unavailable(stub_factory):
    state, port = stub_factory(nonstream=True)
    backend = _backend(port)
    try:
        result = backend.generate("hello", max_tokens=8, temperature=0.0, seed=1, ignore_eos=False)
        assert result.streamed is False
        assert result.client_ttft_s is None
        assert result.usage.prompt_tokens == 40
        assert result.usage.completion_tokens == 4
        assert "ttft" in result.meta.get("ttft_note", "").lower()
        metrics = derive_metrics(result, target_prompt_tokens=40, target_decode_tokens=8)
        assert metrics["ttft_s"] is None
        assert metrics["prefill_tps"] is None
        assert metrics["decode_tps"] is None
    finally:
        backend.stop()


def test_openai_usage_fallback_to_timings_then_tokenizer(stub_factory):
    timings = {"prompt_ms": 200.0, "prompt_n": 20, "cache_n": 5, "predicted_ms": 50.0, "predicted_n": 4}
    state, port = stub_factory(delay=0.005, completion_tokens=4, timings=timings, no_usage=True)
    backend = _backend(port)
    try:
        result = backend.generate("hello", max_tokens=8, temperature=0.0, seed=1, ignore_eos=False)
        assert result.usage.source == "timings"
        assert result.usage.completion_tokens == 4
        assert result.usage.prompt_tokens == 25
        assert result.usage.cached_tokens == 5
        metrics = derive_metrics(result, target_prompt_tokens=40, target_decode_tokens=8)
        assert metrics["prefill_tps"] == pytest.approx(100.0, rel=1e-3)
    finally:
        backend.stop()


def test_openai_models_unreachable_reports_detail():
    cfg = bench_config_from_dict(
        {
            "backend": {
                "name": "openai",
                "base_url": "http://127.0.0.1:9/v1",
                "model": "x",
                "options": {},
            }
        }
    )
    cfg.run.timeout_s = 2.0
    backend = create_backend(cfg.backend, cfg.run)
    info = backend.health()
    assert info.reachable is False
    assert info.detail
