"""Basalt backend (OpenAI + Anthropic compatible local inference engine).

Basalt's API (see basaltllm.com / github.com/jesdga95/basalt) exposes
``/v1/chat/completions``, ``/v1/models``, ``/tokenize``, ``/health``, ``/props``,
``/slots`` and ``/metrics``. It is optimized for NVIDIA Blackwell GPUs, so it
cannot run on the AMD machine this benchmark was developed on. The backend is
implemented as an OpenAI-compatible adapter with llama.cpp-style auxiliaries
(``/health``, ``/props``, ``/tokenize``); it was verified against an HTTP stub,
not a live Basalt server.

Default endpoint: ``http://127.0.0.1:8080/v1`` (Basalt's default port).
To run a managed server set ``backend.command`` to your launch command, e.g.
``["/home/you/basalt/bin/basalt", "serve", "--config", "basalt_config.json"]``
and ``backend.manage: true``; the model and context length come from Basalt's
own config, not from the benchmark's command template.
"""

from __future__ import annotations

import logging
from typing import Any, ClassVar

import requests

from ..config.schema import BackendConfig, RunConfig
from ..errors import BackendUnavailable, ConfigError
from .base import HealthInfo
from .http import get_json
from .managed import ManagedProcess
from .openai_compat import OpenAICompatBackend


class BasaltBackend(OpenAICompatBackend):
    """OpenAI-compatible adapter for Basalt (Blackwell-oriented local engine)."""

    name = "basalt"
    default_base_url = "http://127.0.0.1:8080/v1"
    default_command: ClassVar[list[str] | None] = None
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
        self._build_info: str | None = None
        self._context_limit: int | None = None
        self._model_alias: str | None = None

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        if self.cfg.manage:
            if not self.cfg.command:
                raise ConfigError(
                    "basalt manage=true requires backend.command (e.g."
                    " ['/path/to/basalt/bin/basalt', 'serve', '--config', 'basalt_config.json'])"
                )
            process = ManagedProcess(
                list(self.cfg.command) + list(self.cfg.server_args or []),
                ready=self._health_ok,
                ready_timeout_s=self.cfg.ready_timeout_s,
                log_path=self.log_dir / "server-basalt.log",
            )
            process.start()
            self._managed = process
        self.connect()

    def _health_ok(self) -> bool:
        try:
            resp = self.session.get(f"{self.root_url}/health", timeout=5.0)
            return resp.status_code == 200
        except requests.RequestException:
            return False

    def _load_props(self) -> dict[str, Any]:
        if self._props is not None:
            return self._props
        try:
            props = get_json(self.session, f"{self.root_url}/props", timeout=8.0)
        except Exception:  # noqa: BLE001 - /props is optional
            props = {}
        self._props = props if isinstance(props, dict) else {}
        if isinstance(self._props, dict):
            self._build_info = self._props.get("build_info") or self._build_info
            settings = self._props.get("default_generation_settings") or {}
            if isinstance(settings, dict) and isinstance(settings.get("n_ctx"), int):
                self._context_limit = int(settings["n_ctx"])
            if self._props.get("model_alias"):
                self._model_alias = str(self._props["model_alias"])
        return self._props

    def health(self) -> HealthInfo:
        try:
            resp = self.session.get(f"{self.root_url}/health", timeout=5.0)
        except requests.RequestException as exc:
            return HealthInfo(reachable=False, detail=f"{type(exc).__name__}: {exc}")
        if resp.status_code != 200:
            return HealthInfo(
                reachable=False, detail=f"basalt /health returned {resp.status_code}: {resp.text[:200]}"
            )
        info = super().health()
        if info.context_limit is None:
            props = self._load_props()
            if self._context_limit:
                info.context_limit = self._context_limit
                info.context_limit_source = f"{self.root_url}/props default_generation_settings.n_ctx"
            elif isinstance(props, dict) and props.get("default_generation_settings"):
                info.context_limit_source = f"{self.root_url}/props"
        if self._build_info:
            info.version = self._build_info
        return info

    def connect(self) -> None:
        super().connect()
        self._load_props()

    def context_limit(self) -> int | None:
        if self._context_limit:
            return self._context_limit
        return self.health().context_limit

    def recover(self) -> None:
        info = self.health()
        if info.reachable:
            return
        if self.cfg.manage and self._managed is not None:
            self.log.warning("Managed Basalt server is unhealthy; restarting")
            self._managed.stop()
            self.start()
            return
        raise BackendUnavailable(
            f"Basalt server at {self.base_url} is not reachable: {info.detail}"
        )

    # ------------------------------------------------------------------ body
    def _chat_body(self, content: str, *, max_tokens: int, temperature: float, seed: int,
                   ignore_eos: bool, stream: bool = True) -> dict[str, Any]:
        body = super()._chat_body(
            content,
            max_tokens=max_tokens,
            temperature=temperature,
            seed=seed,
            ignore_eos=ignore_eos,
            stream=stream,
        )
        body.pop("cache_prompt", None)
        return body

    # ------------------------------------------------------------------ profile
    def profile(self) -> dict[str, Any]:
        info = self.health()
        notes = list(self.notes)
        notes.append(
            "Basalt targets NVIDIA Blackwell GPUs; this host may not be able to run it"
        )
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
            "kv_bytes_per_token": None,
            "kv_estimate_source": "not reportable by the Basalt API (set backend.model_info to estimate)",
            "tokenizer": self._tokenize_style or ("unsupported" if self._tokenize_failed else "not probed"),
            "server_managed": bool(self.cfg.manage),
            "notes": notes,
        }
