"""Ollama backend using the native ``/api/chat`` streaming API."""

from __future__ import annotations

import logging
import time
from typing import Any

import psutil
import requests

from ..config.schema import BackendConfig, RunConfig
from ..errors import BackendUnavailable, RequestFailed
from .base import Backend, GenerationResult, HealthInfo, ServerTimings, TokenUsage
from .http import get_json, iter_ndjson, post_json
from .kv import estimate_kv

# Ollama reports durations in nanoseconds.
_NS = 1e9

# Context buckets used when ``backend.options.num_ctx`` is not fixed.
_OLLAMA_BUCKETS: tuple[int, ...] = (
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


def _bucket_for(required: int) -> int:
    for bucket in _OLLAMA_BUCKETS:
        if bucket >= required:
            return bucket
    return required


class OllamaBackend(Backend):
    """Ollama adapter.

    Notes and limitations (recorded in the report):

    * Ollama 0.34 exposes no tokenizer endpoint, so prompt lengths are fitted by
      observation (see ``PromptFactory`` heuristic mode) and the per-run
      ``prompt_len_error`` is reported.
    * Ollama has no ``ignore_eos``; a generation may stop at EOS before
      ``num_predict`` is reached. ``eval_count`` is the measured token count.
    * The context size is set per request via ``options.num_ctx``; Ollama
      reloads the model when it changes (absorbed by the discarded warm-up).
    """

    name = "ollama"
    default_base_url = "http://127.0.0.1:11434"
    supports_managed = True

    def __init__(
        self,
        cfg: BackendConfig,
        run_cfg: RunConfig,
        log: logging.Logger | None = None,
        log_dir: Any = None,
    ) -> None:
        super().__init__(cfg, run_cfg, log, log_dir)
        self._version: str | None = None
        self._details: dict[str, Any] = {}
        self._model_info: dict[str, Any] = {}
        self._context_limit: int | None = None
        self._num_ctx: int | None = None
        self._tokenize_style: str | None = None
        self._tokenize_probed = False
        self._manage_process = None

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        if self.cfg.manage:
            from .managed import ManagedProcess

            command = self.cfg.command or ["ollama", "serve"]
            process = ManagedProcess(
                list(command) + list(self.cfg.server_args or []),
                ready=self._health_ok,
                ready_timeout_s=self.cfg.ready_timeout_s,
                log_path=self.log_dir / "server-ollama.log",
            )
            process.start()
            self._manage_process = process
            self._managed = process
        self.connect()

    def _health_ok(self) -> bool:
        try:
            resp = self.session.get(f"{self.base_url}/api/version", timeout=5.0)
            return resp.status_code == 200
        except requests.RequestException:
            return False

    def connect(self) -> None:
        info = self.health()
        if not info.reachable:
            raise BackendUnavailable(
                f"Ollama is not reachable at {self.base_url}: {info.detail or 'no response'}"
            )
        if self.model is None:
            if not info.models:
                raise BackendUnavailable(
                    "Ollama is reachable but has no models. Pull a model or set backend.model."
                )
            self.model = info.models[0]
            self.log.info("No model configured; using Ollama model '%s'", self.model)
        elif self.model not in info.models:
            raise BackendUnavailable(
                f"Ollama model '{self.model}' is not installed. Available: {', '.join(info.models[:8])}"
            )
        self._load_model_metadata()

    def _load_model_metadata(self) -> None:
        if not self.model:
            return
        try:
            data = post_json(self.session, f"{self.base_url}/api/show", {"model": self.model}, timeout=15.0)
        except RequestFailed as exc:
            self.log.debug("Ollama /api/show failed: %s", exc.message)
            return
        if not isinstance(data, dict):
            return
        self._model_info = data.get("model_info") or {}
        self._details = data.get("details") or {}
        arch = self._model_info.get("general.architecture") or self._details.get("family")
        limit = None
        if arch:
            limit = self._model_info.get(f"{arch}.context_length")
        if isinstance(limit, (int, float)) and limit > 0:
            self._context_limit = int(limit)
        del arch

    def health(self) -> HealthInfo:
        try:
            version_data = get_json(self.session, f"{self.base_url}/api/version", timeout=5.0)
            self._version = str(version_data.get("version")) if isinstance(version_data, dict) else None
        except RequestFailed as exc:
            return HealthInfo(reachable=False, detail=exc.message)
        models: list[str] = []
        try:
            tags = get_json(self.session, f"{self.base_url}/api/tags", timeout=8.0)
            for item in tags.get("models", []) if isinstance(tags, dict) else []:
                if isinstance(item, dict) and item.get("name"):
                    models.append(str(item["name"]))
        except RequestFailed:
            pass
        return HealthInfo(
            reachable=True,
            model_loaded=bool(models) if models else None,
            models=models,
            context_limit=self._context_limit,
            context_limit_source=(
                "ollama /api/show model_info context_length" if self._context_limit else None
            ),
            version=self._version,
        )

    def context_limit(self) -> int | None:
        return self._context_limit

    def recover(self) -> None:
        info = self.health()
        if info.reachable:
            return
        if self.cfg.manage and self._managed is not None:
            self.log.warning("Managed Ollama server is unhealthy; restarting")
            self._managed.stop()
            self.start()
            return
        raise BackendUnavailable(f"Ollama is not reachable at {self.base_url}: {info.detail}")

    # ------------------------------------------------------------------ tokens
    def count_tokens(self, text: str) -> int | None:
        """Probe for a tokenizer route (absent in Ollama 0.34); None if unavailable."""
        if not self._tokenize_probed:
            self._tokenize_probed = True
            for path, payload in (
                ("/api/tokenize", {"model": self.model, "content": text}),
                ("/v1/tokenize", {"model": self.model, "content": text}),
            ):
                try:
                    resp = self.session.post(f"{self.base_url}{path}", json=payload, timeout=10.0)
                    if resp.status_code == 200:
                        data = resp.json()
                        if isinstance(data, dict) and isinstance(data.get("tokens"), list):
                            self._tokenize_style = path
                            break
                except (requests.RequestException, ValueError):
                    continue
        if self._tokenize_style is None:
            return None
        try:
            data = post_json(
                self.session,
                f"{self.base_url}{self._tokenize_style}",
                {"model": self.model, "content": text},
                timeout=60.0,
            )
        except RequestFailed:
            return None
        if isinstance(data, dict):
            tokens = data.get("tokens")
            if isinstance(tokens, list):
                return len(tokens)
        return None

    # ------------------------------------------------------------------ context
    def prepare(self, context_tokens: int, decode_tokens: int) -> None:
        options = self.cfg.options or {}
        fixed = options.get("num_ctx")
        if fixed:
            self._num_ctx = int(fixed)
        else:
            self._num_ctx = _bucket_for(context_tokens + decode_tokens + 64)
        if self._context_limit and self._num_ctx > self._context_limit:
            # Ollama clamps to the model context; the truncation check will flag it.
            self.log.debug(
                "Requested num_ctx=%d exceeds model context %d", self._num_ctx, self._context_limit
            )

    # ------------------------------------------------------------------ generation
    def generate(
        self,
        content: str,
        *,
        max_tokens: int,
        temperature: float,
        seed: int,
        ignore_eos: bool,
    ) -> GenerationResult:
        options: dict[str, Any] = {
            "num_predict": int(max_tokens),
            "temperature": float(temperature),
            "seed": int(seed),
        }
        if self._num_ctx:
            options["num_ctx"] = int(self._num_ctx)
        extra = dict(self.cfg.extra_body or {})
        extra_options = extra.pop("options", None)
        if isinstance(extra_options, dict):
            options.update(extra_options)
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": content}],
            "stream": True,
            "options": options,
        }
        body.update(extra)
        url = f"{self.base_url}/api/chat"
        t0 = time.perf_counter()
        try:
            resp = self.session.post(url, json=body, stream=True, timeout=(self.connect_timeout_s, self.timeout_s))
        except Exception as exc:  # noqa: BLE001
            from .http import classify_exception

            raise classify_exception(exc) from exc
        with resp:
            if resp.status_code >= 400:
                from .http import response_error

                raise response_error(resp)
            first_tok: float | None = None
            last_tok: float | None = None
            chunk_count = 0
            content_parts: list[str] = []
            thinking_parts: list[str] = []
            final: dict[str, Any] = {}
            try:
                for now, obj in iter_ndjson(resp):
                    message = obj.get("message") or {}
                    piece = message.get("content") or ""
                    thinking = message.get("thinking") or ""
                    if piece or thinking:
                        if first_tok is None:
                            first_tok = now
                        last_tok = now
                        chunk_count += 1
                        if piece:
                            content_parts.append(piece)
                        if thinking:
                            thinking_parts.append(thinking)
                    if obj.get("done"):
                        final = obj
                        break
            except Exception as exc:  # noqa: BLE001
                from .http import classify_exception

                raise classify_exception(exc) from exc

        total_s = time.perf_counter() - t0
        prompt_tokens = final.get("prompt_eval_count")
        completion_tokens = final.get("eval_count")
        prompt_ns = final.get("prompt_eval_duration")
        eval_ns = final.get("eval_duration")
        usage = TokenUsage(
            prompt_tokens=int(prompt_tokens) if isinstance(prompt_tokens, int) else None,
            completion_tokens=int(completion_tokens) if isinstance(completion_tokens, int) else None,
            cached_tokens=None,
            reasoning_tokens=None,
            source="usage" if prompt_tokens is not None or completion_tokens is not None else "none",
        )
        timings: ServerTimings | None = None
        if isinstance(prompt_ns, (int, float)) or isinstance(eval_ns, (int, float)):
            timings = ServerTimings(
                prompt_ms=(prompt_ns / 1e6) if isinstance(prompt_ns, (int, float)) else None,
                predicted_ms=(eval_ns / 1e6) if isinstance(eval_ns, (int, float)) else None,
                prompt_n=usage.prompt_tokens,
                predicted_n=usage.completion_tokens,
                prompt_per_second=(
                    usage.prompt_tokens / (prompt_ns / _NS)
                    if isinstance(prompt_ns, (int, float)) and prompt_ns > 0 and usage.prompt_tokens
                    else None
                ),
                predicted_per_second=(
                    usage.completion_tokens / (eval_ns / _NS)
                    if isinstance(eval_ns, (int, float)) and eval_ns > 0 and usage.completion_tokens
                    else None
                ),
                raw={
                    k: final.get(k)
                    for k in ("total_duration", "load_duration", "prompt_eval_duration", "eval_duration")
                    if final.get(k) is not None
                },
            )
        decode_interval = (last_tok - first_tok) if (first_tok is not None and last_tok is not None) else None
        done_reason = final.get("done_reason")
        if done_reason == "stop":
            done_reason = "stop"
        elif done_reason == "length":
            done_reason = "length"
        result = GenerationResult(
            text="".join(content_parts),
            finish_reason=str(done_reason) if done_reason else None,
            usage=usage,
            client_ttft_s=(first_tok - t0) if first_tok is not None else None,
            client_total_s=total_s,
            client_decode_interval_s=decode_interval,
            server=timings,
            chunk_count=chunk_count,
            first_token_is_content=not bool(thinking_parts) or bool(content_parts),
            streamed=True,
        )
        return result

    # ------------------------------------------------------------------ introspection
    def own_pids(self) -> set[int]:
        if self._managed is not None and self._managed.pid:
            return {self._managed.pid}
        pids: set[int] = set()
        try:
            for proc in psutil.process_iter(["name"]):
                name = (proc.info.get("name") or "").lower()
                if name == "ollama" or name == "ollama.exe":
                    pids.add(proc.pid)
        except (psutil.Error, OSError):
            pass
        return pids

    def profile(self) -> dict[str, Any]:
        info = self.health()
        model_info = dict(self._model_info or {})
        arch = model_info.get("general.architecture") or self._details.get("family")
        kv_bytes: float | None = None
        kv_source: str | None = None
        if arch:
            layers = model_info.get(f"{arch}.block_count")
            kv_heads = model_info.get(f"{arch}.attention.head_count_kv")
            key_length = model_info.get(f"{arch}.attention.key_length")
            value_length = model_info.get(f"{arch}.attention.value_length")
            head_dim = key_length or value_length
            if layers and kv_heads and head_dim:
                kv_bytes, kv_source = estimate_kv(
                    {"layers": layers, "kv_heads": kv_heads, "head_dim": head_dim},
                    kv_dtype="f16",
                )
        notes = list(self.notes)
        notes.append(
            "Ollama has no ignore_eos; generations may end at EOS before num_predict (recorded in finish_reason)"
        )
        if self._tokenize_style is None:
            notes.append(
                "No tokenizer endpoint on this Ollama build; prompt lengths are fitted by observation"
            )
        return {
            "backend": self.name,
            "base_url": self.base_url,
            "model": self.model,
            "version": self._version,
            "context_limit": self._context_limit,
            "context_limit_source": (
                "ollama /api/show model_info context_length" if self._context_limit else None
            ),
            "model_loaded": info.model_loaded,
            "quantization": self.cfg.quantization
            or self._details.get("quantization_level"),
            "native_context": self.cfg.native_context,
            "rope_scaling": self.cfg.rope_scaling,
            "kv_bytes_per_token": round(kv_bytes, 2) if kv_bytes else None,
            "kv_estimate_source": kv_source,
            "tokenizer": self._tokenize_style or "unsupported",
            "num_ctx": self._num_ctx,
            "model_details": {
                k: self._details.get(k)
                for k in ("family", "parameter_size", "quantization_level", "parameter_count")
                if self._details.get(k) is not None
            },
            "notes": notes,
        }
