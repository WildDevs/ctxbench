"""Strata backend tests against a local stub that mimics the host + engine API."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from ctxbench.backends import create_backend
from ctxbench.config import bench_config_from_dict


class StrataStub:
    def __init__(self) -> None:
        self.serving_key = "sk-host-test-key"
        self.engine_key = "sk-engine-test-key"
        self.requests: list[tuple[str, dict[str, Any]]] = []
        self.host_context_length = 1048576
        self.model = "qwen4-test"
        self.lock = threading.Lock()


def _make_handler(state: StrataStub, role: str):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _json(self, payload: dict[str, Any], status: int = 200) -> None:
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _authorized(self, expected: str | None) -> bool:
            if expected is None:
                return True
            return self.headers.get("Authorization") == f"Bearer {expected}"

        def do_GET(self):  # noqa: N802
            if role == "engine" and self.path == "/health":
                self._json(
                    {
                        "status": "ok",
                        "model": state.model,
                        "family": "qwen4",
                        "loaded": True,
                        "max_context": state.host_context_length,
                        "service": "strata",
                    }
                )
                return
            if role == "host" and self.path == "/v1/models":
                if not self._authorized(state.serving_key):
                    self._json({"error": "Invalid API key"}, status=401)
                    return
                self._json(
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": state.model,
                                "object": "model",
                                "status": {"value": "loaded"},
                                "context_length": state.host_context_length,
                                "meta": {"n_ctx": state.host_context_length},
                            }
                        ],
                    }
                )
                return
            self._json({"error": "not found"}, status=404)

        def do_POST(self):  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length) or b"{}")
            if role == "engine" and self.path in ("/v1/tokenize", "/tokenize"):
                if not self._authorized(state.engine_key):
                    self._json({"error": "unauthorized"}, status=401)
                    return
                tokens = str(body.get("content", "")).split()
                self._json({"count": len(tokens), "tokens": tokens, "max_model_len": state.host_context_length})
                return
            if role == "host" and self.path == "/v1/chat/completions":
                if not self._authorized(state.serving_key):
                    self._json({"error": "Invalid API key"}, status=401)
                    return
                with state.lock:
                    state.requests.append((self.path, body))
                self._stream()
                return
            self._json({"error": "not found"}, status=404)

        def _stream(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            chunks = [
                {"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]},
                {"choices": [{"index": 0, "delta": {"content": "PONG"}, "finish_reason": None}]},
                {
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}],
                    "timings": {
                        "prompt_n": 20,
                        "prompt_ms": 100.0,
                        "predicted_n": 2,
                        "predicted_ms": 20.0,
                        "cache_n": 10,
                        "draft_n": 1,
                        "draft_n_accepted": 1,
                    },
                },
                {
                    "choices": [],
                    "usage": {
                        "prompt_tokens": 30,
                        "completion_tokens": 2,
                        "prompt_tokens_details": {"cached_tokens": 10},
                        "completion_tokens_details": {"reasoning_tokens": 0},
                    },
                },
            ]
            for chunk in chunks:
                self.wfile.write(("data: " + json.dumps(chunk) + "\n\n").encode())
                self.wfile.flush()
                time.sleep(0.005)
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    return Handler


def _start_server(state: StrataStub, role: str) -> tuple[int, ThreadingHTTPServer]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(state, role))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server.server_address[1], server


@pytest.fixture()
def strata(tmp_path: Path):
    state = StrataStub()
    host_port, host_server = _start_server(state, "host")
    engine_port, engine_server = _start_server(state, "engine")
    state_dir = tmp_path / "strata-data"
    (state_dir / "native-instances").mkdir(parents=True)
    (state_dir / "state.json").write_text(json.dumps({"serving": {"apiKey": state.serving_key}}))
    (state_dir / "native-instances" / "abc.json").write_text(
        json.dumps({"port": engine_port, "model_name": state.model, "api_key": state.engine_key})
    )
    cfg = bench_config_from_dict(
        {
            "run": {"contexts": ["1K"], "repetitions": 1, "preflight": False, "timeout_s": 10},
            "backend": {
                "name": "strata",
                "model": state.model,
                "base_url": f"http://127.0.0.1:{host_port}/v1",
                "engine_url": f"http://127.0.0.1:{engine_port}",
                "extra_body": {"reasoning_effort": "none"},
                "options": {
                    "state_path": str(state_dir / "state.json"),
                    "native_instances_dir": str(state_dir / "native-instances"),
                    "engine_process_lookup": False,
                },
            },
        }
    )
    yield state, cfg, state_dir, engine_port
    host_server.shutdown()
    host_server.server_close()
    engine_server.shutdown()
    engine_server.server_close()


def test_strata_backend_resolves_keys_health_and_tokenizer(strata):
    state, cfg, _, engine_port = strata
    backend = create_backend(cfg.backend, cfg.run)
    backend.start()
    try:
        info = backend.health()
        assert info.reachable is True
        assert info.models == [state.model]
        assert info.model_loaded is True
        assert info.context_limit == 1048576
        assert "context_length" in (info.context_limit_source or "")
        assert backend.count_tokens("one two three") == 3
        profile = backend.profile()
        assert profile["kv_cache_type"] is None  # no engine process on this machine
        assert profile["context_limit"] == 1048576
        assert profile["tokenizer"].endswith("/v1/tokenize")
        assert profile["engine_url"] == f"http://127.0.0.1:{engine_port}"
    finally:
        backend.stop()


def test_strata_generate_parses_usage_timings_and_extra_body(strata):
    state, cfg, _, _ = strata
    backend = create_backend(cfg.backend, cfg.run)
    backend.start()
    try:
        result = backend.generate(
            "hello world", max_tokens=8, temperature=0.0, seed=42, ignore_eos=True
        )
        assert result.text == "PONG"
        assert result.finish_reason == "length"
        assert result.usage.prompt_tokens == 30
        assert result.usage.completion_tokens == 2
        assert result.usage.cached_tokens == 10
        assert result.server is not None
        assert result.server.prompt_ms == 100.0
        assert result.server.cache_n == 10
        assert result.server.draft_n_accepted == 1
        body = state.requests[-1][1]
        assert body["model"] == state.model
        assert body["messages"] == [{"role": "user", "content": "hello world"}]
        assert body["ignore_eos"] is True
        assert body["seed"] == 42
        assert body["stream"] is True
        assert body["stream_options"] == {"include_usage": True}
        assert body["reasoning_effort"] == "none"
    finally:
        backend.stop()


def test_strata_wrong_serving_key_reports_401(strata):
    state, cfg, state_dir, _ = strata
    (state_dir / "state.json").write_text(json.dumps({"serving": {"apiKey": "sk-stale-key"}}))
    backend = create_backend(cfg.backend, cfg.run)
    info = backend.health()
    assert info.reachable is False
    assert "401" in (info.detail or "")


def test_strata_manage_true_is_rejected(strata):
    _, cfg, _, _ = strata
    cfg.backend.manage = True
    cfg.backend.command = ["echo", "nope"]
    with pytest.raises(Exception) as excinfo:
        create_backend(cfg.backend, cfg.run)
    assert "desktop app" in str(excinfo.value)
