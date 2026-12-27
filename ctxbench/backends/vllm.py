"""vLLM backend (OpenAI-compatible server with /health, /version and /tokenize)."""

from __future__ import annotations

import logging
from typing import Any, ClassVar

import requests

from ..config.schema import BackendConfig, RunConfig
from ..errors import BackendUnavailable, RequestFailed
from .base import HealthInfo
from .http import get_json
from .kv import estimate_kv
from .llamacpp import next_bucket
from .managed import ManagedProcess, substitute_command
from .openai_compat import OpenAICompatBackend


class VllmBackend(OpenAICompatBackend):
    """vLLM adapter: external server or managed ``vllm serve``."""

    name = "vllm"
    default_base_url = "http://127.0.0.1:8000/v1"
    default_command: ClassVar[list[str] | None] = [
        "vllm",
        "serve",
        "{model}",
        "--host",
        "{host}",
        "--port",
        "{port}",
        "--max-model-len",
        "{context}",
        "--no-enable-prefix-caching",
    ]
    supports_managed = True

    def __init__(
        self,
        cfg: BackendConfig,
        run_cfg: RunConfig,
        log: logging.Logger | None = None,
        log_dir: Any = None,
    ) -> None:
        super().__init__(cfg, run_cfg, log, log_dir)
        self._vllm_version: str | None = None
        self._max_model_len: int | None = None
        self._server_ctx: int | None = None

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        if self.cfg.manage:
            initial = int((self.cfg.options or {}).get("initial_context", 4096))
            self._launch(initial)
        self.connect()

    def _launch(self, context: int) -> None:
        template = self.cfg.command or self.default_command
        assert template is not None
        command = substitute_command(
            template,
            model=self.cfg.model,
            context=context,
            base_url=self.base_url,
            engine_url=self.cfg.engine_url,
            extra_args=self.cfg.server_args,
        )
        process = ManagedProcess(
            command,
            ready=self._health_ok,
            ready_timeout_s=self.cfg.ready_timeout_s,
            log_path=self.log_dir / f"server-{self.name}.log",
        )
        process.start()
        self._managed = process
        self._server_ctx = context
        self._max_model_len = context
        self.log.info("Managed vLLM server ready with max-model-len %d", context)

    def _health_ok(self) -> bool:
        try:
            resp = self.session.get(f"{self.root_url}/health", timeout=5.0)
            return resp.status_code == 200
        except requests.RequestException:
            return False

    def health(self) -> HealthInfo:
        try:
            resp = self.session.get(f"{self.root_url}/health", timeout=5.0)
        except requests.RequestException as exc:
            return HealthInfo(reachable=False, detail=f"{type(exc).__name__}: {exc}")
        if resp.status_code != 200:
            return HealthInfo(
                reachable=False,
                detail=f"vLLM /health returned {resp.status_code}: {resp.text[:200]}",
            )
        info = super().health()
        if info.context_limit:
            self._max_model_len = info.context_limit
        elif self._max_model_len:
            info.context_limit = self._max_model_len
            info.context_limit_source = f"{self.base_url}/models max_model_len"
        if self._vllm_version:
            info.version = self._vllm_version
        return info

    def connect(self) -> None:
        super().connect()
        try:
            data = get_json(self.session, f"{self.root_url}/version", timeout=5.0)
            if isinstance(data, dict) and data.get("version"):
                self._vllm_version = str(data["version"])
        except RequestFailed:
            pass
        info = super().health()
        if info.context_limit:
            self._max_model_len = info.context_limit

    def context_limit(self) -> int | None:
        if self._max_model_len:
            return self._max_model_len
        return self.health().context_limit

    def recover(self) -> None:
        info = self.health()
        if info.reachable:
            return
        if self.cfg.manage and self._server_ctx is not None:
            self.log.warning("Managed vLLM server is unhealthy; restarting")
            if self._managed is not None:
                self._managed.stop()
            self._launch(self._server_ctx)
            return
        raise BackendUnavailable(f"vLLM server at {self.base_url} is not reachable: {info.detail}")

    # ------------------------------------------------------------------ context
    def prepare(self, context_tokens: int, decode_tokens: int) -> None:
        required = context_tokens + decode_tokens + 64
        if self.cfg.manage:
            if self._server_ctx is None or self._server_ctx < required:
                bucket = next_bucket(required)
                self.log.info(
                    "Restarting managed vLLM server: max-model-len %s -> %d",
                    self._server_ctx,
                    bucket,
                )
                if self._managed is not None:
                    self._managed.stop()
                self._launch(bucket)
                self.connect()
            return
        limit = self.context_limit()
        if limit is not None and required > limit:
            raise RequestFailed(
                f"Requested prompt of {context_tokens} tokens + {decode_tokens} decode tokens"
                f" exceeds max_model_len={limit}",
                "context_overflow",
            )

    # ------------------------------------------------------------------ profile
    def profile(self) -> dict[str, Any]:
        info = self.health()
        model_info = self.cfg.model_info
        kv_bytes, kv_source = estimate_kv(model_info, kv_dtype=(model_info or {}).get("kv_dtype"))
        notes = list(self.notes)
        if self.cfg.manage:
            notes.append(
                "Server lifecycle managed by the benchmark; --no-enable-prefix-caching is part of the default command"
            )
        else:
            notes.append(
                "External vLLM server; prefix caching depends on its launch flags (salt-busting protects measurements)"
            )
        return {
            "backend": self.name,
            "base_url": self.base_url,
            "model": self.model,
            "version": self._vllm_version or info.version,
            "context_limit": info.context_limit,
            "context_limit_source": info.context_limit_source,
            "model_loaded": info.model_loaded,
            "quantization": self.cfg.quantization,
            "native_context": self.cfg.native_context,
            "rope_scaling": self.cfg.rope_scaling,
            "kv_bytes_per_token": round(kv_bytes, 2) if kv_bytes else None,
            "kv_estimate_source": kv_source,
            "tokenizer": self._tokenize_style or ("unsupported" if self._tokenize_failed else "not probed"),
            "server_managed": bool(self.cfg.manage),
            "notes": notes,
        }
