"""Generic OpenAI-compatible backend (chat completions with streaming SSE)."""

from __future__ import annotations

import logging
import time
from typing import Any

import requests

from ..config.schema import BackendConfig, RunConfig
from ..errors import ConfigError, RequestFailed
from .base import (
    Backend,
    GenerationResult,
    HealthInfo,
    ServerTimings,
    TokenUsage,
)
from .http import classify_exception, get_json, iter_sse_json
from .kv import estimate_kv


def usage_from_openai(usage: dict[str, Any] | None, *, source: str = "usage") -> TokenUsage:
    """Parse an OpenAI-style usage object (tolerates missing nested details)."""
    if not isinstance(usage, dict) or not usage:
        return TokenUsage(source="none")
    prompt = usage.get("prompt_tokens")
    completion = usage.get("completion_tokens")
    details = usage.get("prompt_tokens_details")
    cached = None
    if isinstance(details, dict):
        cached = details.get("cached_tokens")
    completion_details = usage.get("completion_tokens_details")
    reasoning = None
    if isinstance(completion_details, dict):
        reasoning = completion_details.get("reasoning_tokens")

    def as_int(value: Any) -> int | None:
        if isinstance(value, bool) or value is None:
            return None
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    return TokenUsage(
        prompt_tokens=as_int(prompt),
        completion_tokens=as_int(completion),
        cached_tokens=as_int(cached),
        reasoning_tokens=as_int(reasoning),
        source=source,
    )


class OpenAICompatBackend(Backend):
    """OpenAI ``/v1/chat/completions`` adapter with SSE streaming.

    Works with any OpenAI-compatible server. Optional extras, probed once and
    skipped when unsupported: ``/tokenize`` (for exact prompt-length fitting) and
    ``timings`` objects in responses (llama.cpp family).
    """

    name = "openai"
    default_base_url = None
    supports_managed = False

    def __init__(
        self,
        cfg: BackendConfig,
        run_cfg: RunConfig,
        log: logging.Logger | None = None,
        log_dir: Any = None,
    ) -> None:
        super().__init__(cfg, run_cfg, log, log_dir)
        if not self.base_url:
            raise ConfigError(
                f"Backend '{self.name}' requires backend.base_url in the config or --base-url"
            )
        self.root_url = self.base_url[:-3] if self.base_url.endswith("/v1") else self.base_url
        self._tokenize_style: str | None = None
        self._tokenize_failed = False
        self._version: str | None = None
        self.session.headers.update({"Accept": "text/event-stream, application/json"})
        if self.api_key:
            self.session.headers.update({"Authorization": f"Bearer {self.api_key}"})

    # ------------------------------------------------------------------ health
    def health(self) -> HealthInfo:
        try:
            data = get_json(self.session, f"{self.base_url}/models", timeout=8.0)
        except RequestFailed as exc:
            return HealthInfo(reachable=False, detail=exc.message)
        models: list[str] = []
        context_limit: int | None = None
        context_source: str | None = None
        for item in data.get("data", []) if isinstance(data, dict) else []:
            if not isinstance(item, dict):
                continue
            model_id = item.get("id")
            if model_id:
                models.append(str(model_id))
            if context_limit is None:
                meta = item.get("meta") if isinstance(item.get("meta"), dict) else {}
                for candidate, source in (
                    (item.get("context_length"), "models.context_length"),
                    (item.get("max_model_len"), "models.max_model_len"),
                    (item.get("context_window"), "models.context_window"),
                    (meta.get("n_ctx"), "models.meta.n_ctx"),
                ):
                    if isinstance(candidate, (int, float)) and candidate > 0:
                        context_limit = int(candidate)
                        context_source = f"{self.base_url}/models:{source}"
                        break
        return HealthInfo(
            reachable=True,
            model_loaded=bool(models) if models else None,
            models=models,
            context_limit=context_limit,
            context_limit_source=context_source,
            version=self._version,
        )

    def connect(self) -> None:
        super().connect()
        self._probe_version()

    def _probe_version(self) -> None:
        """Try common version endpoints (harmless if absent)."""
        for path in ("/version",):
            try:
                data = get_json(self.session, f"{self.root_url}{path}", timeout=3.0)
                if isinstance(data, dict) and data.get("version"):
                    self._version = str(data["version"])
                    return
                if isinstance(data, str):
                    self._version = data
                    return
            except RequestFailed:
                continue

    # ------------------------------------------------------------------ tokens
    def count_tokens(self, text: str) -> int | None:
        """Count tokens via the server's ``/tokenize`` if it exposes one."""
        if self._tokenize_failed:
            return None
        if self._tokenize_style is None:
            for style in ("content", "prompt"):
                result = self._try_tokenize(style, text)
                if result is not None:
                    self._tokenize_style = style
                    return result
            self._tokenize_failed = True
            return None
        return self._try_tokenize(self._tokenize_style, text)

    def _try_tokenize(self, style: str, text: str) -> int | None:
        if style == "content":
            payload: dict[str, Any] = {"content": text, "add_special": False}
        else:
            payload = {"model": self.model, "prompt": text}
        url = f"{self.root_url}/tokenize"
        try:
            session = self.session
            resp = session.post(url, json=payload, timeout=(5.0, 60.0))
            if resp.status_code >= 400:
                return None
            data = resp.json()
        except Exception:  # noqa: BLE001 - tokenizer is optional
            return None
        if isinstance(data, dict):
            if isinstance(data.get("count"), int):
                return int(data["count"])
            tokens = data.get("tokens")
            if isinstance(tokens, list):
                return len(tokens)
        return None

    # ------------------------------------------------------------------ chat
    def _chat_body(
        self,
        content: str | None,
        *,
        max_tokens: int,
        temperature: float,
        seed: int,
        ignore_eos: bool,
        stream: bool = True,
        messages: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        if messages is None:
            messages = [{"role": "user", "content": content or ""}]
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "stream": stream,
        }
        if stream:
            body["stream_options"] = {"include_usage": True}
        options = self.cfg.options or {}
        if options.get("send_seed", True):
            body["seed"] = int(seed)
        if options.get("send_ignore_eos", True):
            body["ignore_eos"] = bool(ignore_eos)
        body.update(self.cfg.extra_body or {})
        return body

    def generate(
        self,
        content: str,
        *,
        max_tokens: int,
        temperature: float,
        seed: int,
        ignore_eos: bool,
    ) -> GenerationResult:
        body = self._chat_body(
            content, max_tokens=max_tokens, temperature=temperature, seed=seed, ignore_eos=ignore_eos
        )
        return self._post_chat(body, max_tokens)

    def generate_messages(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int,
        temperature: float,
        seed: int,
        ignore_eos: bool,
    ) -> GenerationResult:
        body = self._chat_body(
            None,
            max_tokens=max_tokens,
            temperature=temperature,
            seed=seed,
            ignore_eos=ignore_eos,
            messages=messages,
        )
        return self._post_chat(body, max_tokens)

    def _post_chat(self, body: dict[str, Any], max_tokens: int) -> GenerationResult:
        url = f"{self.base_url}/chat/completions"
        t0 = time.perf_counter()
        try:
            resp = self.session.post(
                url, json=body, stream=True, timeout=(self.connect_timeout_s, self.timeout_s)
            )
        except Exception as exc:  # noqa: BLE001 - classified
            raise classify_exception(exc) from exc
        with resp:
            if resp.status_code >= 400:
                from .http import response_error

                raise response_error(resp)
            ctype = (resp.headers.get("Content-Type") or "").lower()
            if "text/event-stream" not in ctype:
                return self._parse_nonstream(resp, t0, max_tokens)
            return self._parse_stream(resp, t0, max_tokens)

    def _finalize_usage(
        self, usage: TokenUsage, timings: ServerTimings | None, text_all: str
    ) -> TokenUsage:
        """Fill missing token counts from timings or the tokenizer (never estimates)."""
        if usage.source != "none" and usage.prompt_tokens is not None:
            return usage
        if timings is not None:
            if usage.completion_tokens is None and timings.predicted_n is not None:
                usage.completion_tokens = int(timings.predicted_n)
            if usage.prompt_tokens is None and timings.prompt_n is not None:
                usage.prompt_tokens = int(timings.prompt_n) + int(timings.cache_n or 0)
            if usage.cached_tokens is None and timings.cache_n is not None:
                usage.cached_tokens = int(timings.cache_n)
            if usage.source == "none":
                usage.source = "timings"
        if usage.completion_tokens is None and text_all and self.count_tokens is not None:
            counted = self.count_tokens(text_all)
            if counted is not None:
                usage.completion_tokens = int(counted)
                if usage.source == "none":
                    usage.source = "tokenizer"
        return usage

    def _parse_stream(
        self, resp: requests.Response, t0: float, max_tokens: int
    ) -> GenerationResult:
        first_tok: float | None = None
        last_tok: float | None = None
        content_parts: list[str] = []
        all_parts: list[str] = []
        chunk_count = 0
        finish_reason: str | None = None
        usage_obj: dict[str, Any] | None = None
        timings_obj: dict[str, Any] | None = None
        first_is_content = True

        try:
            for now, obj in iter_sse_json(resp):
                if isinstance(obj.get("usage"), dict) and obj["usage"]:
                    usage_obj = obj["usage"]
                if isinstance(obj.get("timings"), dict) and obj["timings"]:
                    timings_obj = obj["timings"]
                for choice in obj.get("choices") or []:
                    if not isinstance(choice, dict):
                        continue
                    delta = choice.get("delta") or choice.get("message") or {}
                    if not isinstance(delta, dict):
                        delta = {}
                    content_piece = delta.get("content") or ""
                    reasoning_piece = (
                        delta.get("reasoning_content") or delta.get("reasoning") or ""
                    )
                    if choice.get("finish_reason"):
                        finish_reason = str(choice["finish_reason"])
                    if content_piece or reasoning_piece:
                        if first_tok is None:
                            first_tok = now
                            first_is_content = bool(content_piece)
                        last_tok = now
                        chunk_count += 1
                        if content_piece:
                            content_parts.append(content_piece)
                            all_parts.append(content_piece)
                        if reasoning_piece:
                            all_parts.append(reasoning_piece)
        except Exception as exc:  # noqa: BLE001 - stream broke mid-response
            if chunk_count == 0:
                raise classify_exception(exc) from exc
            raise classify_exception(exc) from exc

        total_s = time.perf_counter() - t0
        text_all = "".join(all_parts)
        usage = usage_from_openai(usage_obj)
        timings = ServerTimings.from_llama_timings(timings_obj or {})
        usage = self._finalize_usage(usage, timings, text_all)
        decode_interval = (last_tok - first_tok) if (first_tok is not None and last_tok is not None) else None
        return GenerationResult(
            text="".join(content_parts),
            finish_reason=finish_reason,
            usage=usage,
            client_ttft_s=(first_tok - t0) if first_tok is not None else None,
            client_total_s=total_s,
            client_decode_interval_s=decode_interval,
            server=timings,
            chunk_count=chunk_count,
            first_token_is_content=first_is_content,
            streamed=True,
        )

    def _parse_nonstream(
        self, resp: requests.Response, t0: float, max_tokens: int
    ) -> GenerationResult:
        """Handle servers that ignore ``stream: true`` and answer with plain JSON."""
        try:
            obj = resp.json()
        except ValueError as exc:
            raise RequestFailed(f"Invalid JSON response: {resp.text[:200]}", "invalid_request") from exc
        total_s = time.perf_counter() - t0
        text = None
        reasoning = None
        finish_reason = None
        choices = obj.get("choices") or []
        if choices and isinstance(choices[0], dict):
            message = choices[0].get("message") or {}
            if isinstance(message, dict):
                text = message.get("content")
                reasoning = message.get("reasoning_content")
            finish_reason = choices[0].get("finish_reason")
        usage = usage_from_openai(obj.get("usage"))
        text_all = "".join(p for p in (text, reasoning) if p)
        if usage.source == "none" and text_all and self.count_tokens is not None:
            counted = self.count_tokens(text_all)
            if counted is not None:
                usage.completion_tokens = int(counted)
                usage.source = "tokenizer"
        timings = ServerTimings.from_llama_timings(obj.get("timings") or {})
        result = GenerationResult(
            text=text,
            finish_reason=finish_reason,
            usage=usage,
            client_ttft_s=None,
            client_total_s=total_s,
            client_decode_interval_s=None,
            server=timings,
            chunk_count=1 if text else 0,
            first_token_is_content=True,
            streamed=False,
        )
        result.meta["ttft_note"] = "Server ignored stream=true; TTFT not observable (non-streaming response)"
        return result

    # ------------------------------------------------------------------ profile
    def profile(self) -> dict[str, Any]:
        info = self.health()
        model_info = self.cfg.model_info
        kv_bytes, kv_source = estimate_kv(model_info, kv_dtype=(model_info or {}).get("kv_dtype"))
        return {
            "backend": self.name,
            "base_url": self.base_url,
            "model": self.model,
            "version": self._version or info.version,
            "context_limit": info.context_limit,
            "context_limit_source": info.context_limit_source,
            "model_loaded": info.model_loaded,
            "quantization": self.cfg.quantization,
            "native_context": self.cfg.native_context,
            "rope_scaling": self.cfg.rope_scaling,
            "kv_bytes_per_token": round(kv_bytes, 2) if kv_bytes else None,
            "kv_estimate_source": kv_source,
            "tokenizer": self._tokenize_style or ("unsupported" if self._tokenize_failed else "not probed"),
            "notes": list(self.notes),
        }
