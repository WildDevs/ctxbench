"""Strata backend: the Strata desktop app's OpenAI-compatible host + engine API.

Endpoints (see the Strata desktop app):

* ``http://127.0.0.1:47831/v1`` - OpenAI-compatible host (chat completions with
  streaming, usage and llama.cpp-style ``timings``). API key: ``serving.apiKey``
  in ``~/.strata/data/state.json``.
* ``http://127.0.0.1:18500`` - model engine directly: ``/health`` (loaded state,
  ``max_context``), ``/v1/tokenize`` and ``/props``. API key: ``api_key`` in the
  matching ``~/.strata/data/native-instances/<id>.json``.

Strata is a desktop application: the benchmark treats it as an external server
(``backend.manage`` is not supported).
"""

from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import Any

import psutil

from ..config.schema import BackendConfig, RunConfig
from ..errors import ConfigError, RequestFailed
from .base import HealthInfo
from .kv import estimate_kv
from .openai_compat import OpenAICompatBackend

DEFAULT_HOST_URL = "http://127.0.0.1:47831/v1"
DEFAULT_ENGINE_URL = "http://127.0.0.1:18500"


def _expand(path: str) -> Path:
    return Path(os.path.expanduser(path))


class StrataBackend(OpenAICompatBackend):
    """Adapter for the Strata desktop app (host API + engine API)."""

    name = "strata"
    default_base_url = DEFAULT_HOST_URL
    supports_managed = False

    def __init__(
        self,
        cfg: BackendConfig,
        run_cfg: RunConfig,
        log: logging.Logger | None = None,
        log_dir: Any = None,
    ) -> None:
        super().__init__(cfg, run_cfg, log, log_dir)
        if cfg.manage:
            raise ConfigError(
                "Strata is started and managed by its desktop app; set backend.manage to false"
            )
        options = cfg.options or {}
        self.engine_url = (cfg.engine_url or DEFAULT_ENGINE_URL).rstrip("/")
        if self.engine_url.endswith("/v1"):
            self.engine_url = self.engine_url[:-3]
        self.state_path = _expand(options.get("state_path", "~/.strata/data/state.json"))
        self.instances_dir = _expand(
            options.get("native_instances_dir", "~/.strata/data/native-instances")
        )
        self.lookup_engine_process = bool(options.get("engine_process_lookup", True))
        # Host key: config/env first, then the desktop app's serving key.
        if not self.api_key:
            key = self._read_serving_key()
            if key:
                self.api_key = key
                self.session.headers.update({"Authorization": f"Bearer {key}"})
        self.engine_key = self._read_engine_key()
        self._engine_health: dict[str, Any] = {}
        self._engine_proc: dict[str, Any] | None = None
        self._engine_checked = False

    # ------------------------------------------------------------------ keys
    def _read_serving_key(self) -> str | None:
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        serving = data.get("serving") if isinstance(data, dict) else None
        if isinstance(serving, dict):
            key = serving.get("apiKey") or serving.get("api_key")
            if isinstance(key, str) and key:
                return key
        return None

    def _read_engine_key(self) -> str | None:
        if not self.instances_dir.is_dir():
            return None
        wanted_port = _port_of(self.engine_url)
        fallback: str | None = None
        try:
            files = sorted(self.instances_dir.glob("*.json"))
        except OSError:
            return None
        for path in files:
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(data, dict):
                continue
            key = data.get("api_key") or data.get("apiKey")
            if not isinstance(key, str) or not key:
                continue
            if wanted_port is not None and data.get("port") == wanted_port:
                return key
            if fallback is None:
                fallback = key
        return fallback

    def _engine_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.engine_key:
            headers["Authorization"] = f"Bearer {self.engine_key}"
        return headers

    # ------------------------------------------------------------------ health
    def _fetch_engine_health(self) -> dict[str, Any]:
        try:
            resp = self.session.get(f"{self.engine_url}/health", timeout=4.0)
            if resp.status_code == 200:
                data = resp.json()
                if isinstance(data, dict):
                    self._engine_health = data
        except Exception:  # noqa: BLE001 - engine health is optional
            pass
        return self._engine_health

    def health(self) -> HealthInfo:
        engine = self._fetch_engine_health()
        try:
            data = self.session.get(f"{self.base_url}/models", timeout=6.0)
            if data.status_code == 401:
                return HealthInfo(
                    reachable=False,
                    detail="401 Unauthorized: wrong or stale serving API key (state.json serving.apiKey)",
                )
            if data.status_code >= 400:
                return HealthInfo(
                    reachable=False, detail=f"HTTP {data.status_code} from {self.base_url}/models"
                )
            payload = data.json()
        except ValueError:
            return HealthInfo(reachable=False, detail=f"Non-JSON response from {self.base_url}/models")
        except Exception as exc:  # noqa: BLE001
            return HealthInfo(reachable=False, detail=f"{type(exc).__name__}: {exc}")
        models: list[str] = []
        loaded: bool | None = None
        context_limit: int | None = None
        source: str | None = None
        for item in payload.get("data", []) if isinstance(payload, dict) else []:
            if not isinstance(item, dict):
                continue
            if item.get("id"):
                models.append(str(item["id"]))
            status = item.get("status")
            if isinstance(status, dict) and status.get("value"):
                loaded = status["value"] == "loaded"
            meta = item.get("meta") if isinstance(item.get("meta"), dict) else {}
            for candidate in (item.get("context_length"), meta.get("n_ctx")):
                if isinstance(candidate, (int, float)) and candidate > 0:
                    context_limit = int(candidate)
                    source = f"{self.base_url}/models context_length"
                    break
        engine_max = engine.get("max_context")
        if isinstance(engine_max, (int, float)) and engine_max > 0:
            if context_limit is None:
                context_limit = int(engine_max)
                source = f"{self.engine_url}/health max_context"
            elif int(engine_max) != context_limit:
                source = (
                    f"{self.base_url}/models context_length={context_limit};"
                    f" engine /health max_context={int(engine_max)}"
                )
        if loaded is None and isinstance(engine.get("loaded"), bool):
            loaded = bool(engine["loaded"])
        return HealthInfo(
            reachable=True,
            model_loaded=loaded if loaded is not None else (bool(models) if models else None),
            models=models,
            context_limit=context_limit,
            context_limit_source=source,
            version=self._engine_version(),
            detail=None if models else "Strata is running but reports no loaded model",
        )

    def connect(self) -> None:
        super().connect()
        info = self.health()
        if not info.models:
            raise RequestFailed(
                "Strata host is reachable but no model is loaded yet (still loading?)",
                "server_unavailable",
            )

    # ------------------------------------------------------------------ tokens
    def count_tokens(self, text: str) -> int | None:
        """Exact token counting through the engine tokenizer (``/v1/tokenize``)."""
        try:
            resp = self.session.post(
                f"{self.engine_url}/v1/tokenize",
                json={"content": text},
                headers=self._engine_headers(),
                timeout=(5.0, 120.0),
            )
        except Exception:  # noqa: BLE001 - tokenizer is optional at runtime
            return None
        if resp.status_code >= 400:
            return None
        try:
            data = resp.json()
        except ValueError:
            return None
        if isinstance(data, dict):
            if isinstance(data.get("count"), int):
                return int(data["count"])
            tokens = data.get("tokens")
            if isinstance(tokens, list):
                return len(tokens)
        return None

    # ------------------------------------------------------------------ engine info
    def _find_engine_process(self) -> dict[str, Any] | None:
        if self._engine_proc is not None:
            return self._engine_proc
        if self._engine_checked or not self.lookup_engine_process:
            return None
        self._engine_checked = True
        try:
            for proc in psutil.process_iter(["pid", "name", "cmdline", "exe"]):
                name = (proc.info.get("name") or "").lower()
                cmdline = proc.info.get("cmdline") or []
                exe = proc.info.get("exe") or ""
                if "--serve" not in cmdline:
                    continue
                haystack = f"{name} {exe} {cmdline[0] if cmdline else ''}".lower()
                if "strata" in haystack:
                    self._engine_proc = {
                        "pid": proc.info.get("pid"),
                        "exe": exe or (cmdline[0] if cmdline else None),
                        "cmdline": cmdline,
                    }
                    break
        except (psutil.Error, OSError):
            return None
        return self._engine_proc

    def _engine_version(self) -> str | None:
        proc = self._find_engine_process()
        if proc:
            exe = proc.get("exe") or ""
            match = re.search(r"/engine/([^/]+)/", exe)
            if match:
                return match.group(1)
        return None

    def own_pids(self) -> set[int]:
        proc = self._find_engine_process()
        if proc and proc.get("pid"):
            return {int(proc["pid"])}
        return set()

    def server_pids(self) -> list[int]:
        return sorted(self.own_pids())

    # ------------------------------------------------------------------ profile
    def profile(self) -> dict[str, Any]:
        info = self.health()
        proc = self._find_engine_process()
        args: list[str] = list(proc.get("cmdline") or []) if proc else []

        def arg_value(flag: str) -> str | None:
            if flag in args:
                idx = args.index(flag)
                if idx + 1 < len(args):
                    return args[idx + 1]
            for token in args:
                if token.startswith(flag + "="):
                    return token.split("=", 1)[1]
            return None

        kv_type = arg_value("--kv") or arg_value("--cache-type-k")
        kv_resident = arg_value("--kv-resident")
        prefill = arg_value("--prefill")
        spec = arg_value("--spec")
        max_context_arg = arg_value("--max-context")
        model_info = self.cfg.model_info
        kv_bytes, kv_source = estimate_kv(
            model_info, kv_dtype=kv_type or (model_info or {}).get("kv_dtype")
        )
        quantization = self.cfg.quantization
        if not quantization and self.model:
            match = re.search(r"(UD-[A-Z0-9_]+|[QFI][0-9]_[A-Z0-9_]+)", self.model)
            if match:
                quantization = match.group(1) + " (from model name)"
        notes = list(self.notes)
        if kv_type:
            notes.append(f"KV cache type: {kv_type} (from engine args)")
        if self._engine_health:
            loaded = self._engine_health.get("loaded")
            notes.append(f"Engine /health reports loaded={loaded}, max_context={self._engine_health.get('max_context')}")
        else:
            notes.append("Engine /health not reachable; metadata comes from the host /v1/models only")
        return {
            "backend": self.name,
            "base_url": self.base_url,
            "engine_url": self.engine_url,
            "model": self.model,
            "version": self._engine_version(),
            "context_limit": info.context_limit,
            "context_limit_source": info.context_limit_source,
            # The Strata host rejects prompt + max_tokens + 8 > context (CTX_SLACK in its server);
            # the window clamp keeps this margin free on top of the response length.
            "context_slack_tokens": int((self.cfg.options or {}).get("context_slack_tokens", 8)),
            "model_loaded": info.model_loaded,
            "quantization": quantization,
            "native_context": self.cfg.native_context,
            "rope_scaling": self.cfg.rope_scaling,
            "kv_bytes_per_token": round(kv_bytes, 2) if kv_bytes else None,
            "kv_estimate_source": kv_source,
            "kv_cache_type": kv_type,
            "kv_resident_tokens": kv_resident,
            "prefill_batch": prefill,
            "speculative_depth": spec,
            "max_context_arg": max_context_arg,
            "server_args": args[1:],
            "tokenizer": f"strata engine {self.engine_url}/v1/tokenize",
            "notes": notes,
        }


def _port_of(url: str) -> int | None:
    from urllib.parse import urlparse

    try:
        return urlparse(url).port
    except ValueError:
        return None
