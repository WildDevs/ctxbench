"""llama.cpp backend driven through ``llama-server`` (external or managed)."""

from __future__ import annotations

import logging
from typing import Any, ClassVar

import requests

from ..config.schema import BackendConfig, RunConfig
from ..errors import BackendUnavailable, ConfigError, RequestFailed
from .base import HealthInfo
from .http import get_json
from .kv import estimate_kv
from .managed import ManagedProcess, substitute_command
from .openai_compat import OpenAICompatBackend

CONTEXT_BUCKETS: tuple[int, ...] = (
    2048,
    4096,
    8192,
    16384,
    32768,
    65536,
    131072,
    262144,
    524288,
    1048576,
    2097152,
)


def next_bucket(required: int) -> int:
    """Smallest context bucket that can hold ``required`` tokens."""
    for bucket in CONTEXT_BUCKETS:
        if bucket >= required:
            return bucket
    return required


class LlamaCppBackend(OpenAICompatBackend):
    """llama-server adapter.

    External mode: point ``backend.base_url`` at a running server. Managed mode
    (``backend.manage: true``): the benchmark starts ``llama-server`` with
    ``backend.command`` and restarts it when the sweep needs a larger context.
    """

    name = "llamacpp"
    default_base_url = "http://127.0.0.1:8080/v1"
    default_command: ClassVar[list[str] | None] = [
        "llama-server",
        "-m",
        "{model}",
        "-c",
        "{context}",
        "--host",
        "{host}",
        "--port",
        "{port}",
        "--parallel",
        "1",
    ]
    send_cache_prompt_default = True
    supports_managed = True

    def __init__(
        self,
        cfg: BackendConfig,
        run_cfg: RunConfig,
        log: logging.Logger | None = None,
        log_dir: Any = None,
    ) -> None:
        super().__init__(cfg, run_cfg, log, log_dir)
        self._props: dict[str, Any] | None = None
        self._server_ctx: int | None = None
        self._build_info: str | None = None

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        if self.cfg.manage:
            if self.cfg.command is None and self.default_command is None:
                raise ConfigError(f"Backend '{self.name}' requires backend.command when manage=true")
            initial = int((self.cfg.options or {}).get("initial_context", 4096))
            self._launch(initial)
        else:
            self.connect()

    def _command(self, context: int) -> list[str]:
        template = self.cfg.command or self.default_command
        assert template is not None
        return substitute_command(
            template,
            model=self.model or self.cfg.model,
            context=context,
            base_url=self.base_url,
            engine_url=self.cfg.engine_url,
            extra_args=self.cfg.server_args,
        )

    def _launch(self, context: int) -> None:
        command = self._command(context)
        if "{model}" in " ".join(self.cfg.command or self.default_command or []) and not self.model:
            # The model placeholder is needed for startup only; the real model name may
            # come from /v1/models later. Fail early with a clear message.
            if self.cfg.model is None:
                raise ConfigError(
                    f"Backend '{self.name}' manage=true needs backend.model (used for {{model}})"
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
        self._props = None
        self.log.info("Managed %s server ready with context %d", self.name, context)

    def _health_ok(self) -> bool:
        try:
            resp = self.session.get(f"{self.root_url}/health", timeout=5.0)
        except requests.RequestException:
            return False
        if resp.status_code != 200:
            return False
        info = self.health()
        return bool(info.reachable and info.model_loaded is not False)

    def connect(self) -> None:
        super().connect()
        self._load_props()

    def _load_props(self) -> dict[str, Any]:
        if self._props is not None:
            return self._props
        try:
            props = get_json(self.session, f"{self.root_url}/props", timeout=8.0)
        except RequestFailed:
            props = {}
        if isinstance(props, dict):
            self._props = props
            self._build_info = props.get("build_info") or props.get("build_commit")
            settings = props.get("default_generation_settings") or {}
            n_ctx = settings.get("n_ctx") if isinstance(settings, dict) else None
            if isinstance(n_ctx, int) and n_ctx > 0:
                self._server_ctx = n_ctx
        else:
            self._props = {}
        return self._props

    def health(self) -> HealthInfo:
        try:
            resp = self.session.get(f"{self.root_url}/health", timeout=5.0)
        except requests.RequestException as exc:
            return HealthInfo(reachable=False, detail=f"{type(exc).__name__}: {exc}")
        if resp.status_code != 200:
            detail = ""
            try:
                payload = resp.json()
                detail = str(payload.get("error", payload))[:200]
            except ValueError:
                detail = resp.text[:200]
            return HealthInfo(reachable=False, detail=f"health {resp.status_code}: {detail}")
        info = super().health()
        if info.context_limit is None:
            props = self._load_props()
            settings = props.get("default_generation_settings") or {}
            if isinstance(settings, dict) and isinstance(settings.get("n_ctx"), int):
                info.context_limit = int(settings["n_ctx"])
                info.context_limit_source = f"{self.root_url}/props default_generation_settings.n_ctx"
        info.version = self._build_info or info.version
        return info

    def context_limit(self) -> int | None:
        self._load_props()
        if self._server_ctx:
            return self._server_ctx
        return self.health().context_limit

    def recover(self) -> None:
        info = self.health()
        if info.reachable:
            return
        if self.cfg.manage and self._server_ctx is not None:
            self.log.warning("Managed %s server is unhealthy; restarting", self.name)
            if self._managed is not None:
                self._managed.stop()
            self._launch(self._server_ctx)
            return
        self._props = None
        raise BackendUnavailable(f"llama.cpp server at {self.base_url} is not reachable: {info.detail}")

    # ------------------------------------------------------------------ context
    def prepare(self, context_tokens: int, decode_tokens: int) -> None:
        required = context_tokens + decode_tokens + 64
        self._load_props()
        if self.cfg.manage:
            if self._server_ctx is None or self._server_ctx < required:
                bucket = next_bucket(required)
                self.log.info(
                    "Restarting managed %s server: context %s -> %d",
                    self.name,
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
                f" exceeds the server context n_ctx={limit}",
                "context_overflow",
            )

    # ------------------------------------------------------------------ chat body
    def _chat_body(self, content: str | None, *, max_tokens: int, temperature: float, seed: int,
                   ignore_eos: bool, stream: bool = True,
                   messages: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        body = super()._chat_body(
            content,
            max_tokens=max_tokens,
            temperature=temperature,
            seed=seed,
            ignore_eos=ignore_eos,
            stream=stream,
            messages=messages,
        )
        options = self.cfg.options or {}
        if options.get("send_cache_prompt", self.send_cache_prompt_default):
            # Cold sweeps send cache_prompt=false; warm-cache mode (runner sets
            # backend.cache_prompt=true) asks llama.cpp to reuse the prompt cache.
            body.setdefault("cache_prompt", bool(self.cache_prompt))
        return body

    # ------------------------------------------------------------------ profile
    def profile(self) -> dict[str, Any]:
        info = self.health()
        props = self._load_props()
        model_info = self.cfg.model_info
        kv_bytes, kv_source = estimate_kv(model_info, kv_dtype=(model_info or {}).get("kv_dtype"))
        notes = list(self.notes)
        if self.cfg.manage:
            notes.append("Server lifecycle managed by the benchmark (started/stopped per context bucket)")
        else:
            notes.append("External server (not started/stopped by the benchmark)")
        return {
            "backend": self.name,
            "base_url": self.base_url,
            "model": self.model,
            "version": self._build_info,
            "context_limit": info.context_limit,
            "context_limit_source": info.context_limit_source,
            "model_loaded": info.model_loaded,
            "quantization": self.cfg.quantization,
            "native_context": self.cfg.native_context,
            "rope_scaling": self.cfg.rope_scaling,
            "kv_bytes_per_token": round(kv_bytes, 2) if kv_bytes else None,
            "kv_estimate_source": kv_source,
            "server_context": self._server_ctx,
            "total_slots": props.get("total_slots") if isinstance(props, dict) else None,
            "model_path": self.cfg.model,
            "tokenizer": self._tokenize_style or ("unsupported" if self._tokenize_failed else "not probed"),
            "server_managed": bool(self.cfg.manage),
            "notes": notes,
        }
