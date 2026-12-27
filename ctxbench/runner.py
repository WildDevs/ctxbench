"""Measurement runner: sweeps context lengths x response lengths, plus NIAH trials.

The runner is the only place that orchestrates backend calls. It is resumable:
every finished run is appended to the JSONL checkpoint before the next one
starts, and already-completed keys are skipped when the same configuration is
launched again.
"""

from __future__ import annotations

import logging
import os
import secrets
import threading
import time
from pathlib import Path
from typing import Any

from .backends import create_backend
from .backends.base import Backend, GenerationResult
from .config.schema import BenchConfig, format_context_len
from .errors import BackendUnavailable, RequestFailed
from .metrics import (
    GpuMonitor,
    SystemSampler,
    collect_system_profile,
    derive_metrics,
    preflight_check,
    summarize_samples,
)
from .reporting.report import write_report
from .reporting.store import ResultStore
from .workloads import PromptFactory, default_passphrase, make_salt, score_response, extract_answer
from .errors import CAPACITY_ERRORS

log = logging.getLogger("ctxbench.runner")

ORDER_RATIONALE = {
    "ascending": "small-to-large exposes capacity limits early and leaves the small, fast points least affected by sustained load",
    "descending": "large-to-small stresses the machine first; useful to see whether large-context results are degraded by prior heat",
    "randomized": "shuffling decorrelates thermal drift and background load from context length (order fixed by run.seed)",
}


# Two tokens kept free on top of the response length and the backend slack when clamping:
# prompt building and server accounting may differ by +-1 token.
ROUNDING_MARGIN = 2


def _iso_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


class Runner:
    """Executes a benchmark configuration end to end."""

    def __init__(
        self,
        cfg: BenchConfig,
        *,
        stop_event: threading.Event | None = None,
        argv: list[str] | None = None,
        fresh: bool = False,
        strict: bool = False,
        logger: logging.Logger | None = None,
    ) -> None:
        self.cfg = cfg
        self.stop_event = stop_event or threading.Event()
        self.argv = argv or []
        self.fresh = fresh
        self.strict = strict
        self.log = logger or log
        self.backend: Backend | None = None
        self.gpu: GpuMonitor | None = None
        self.factory: PromptFactory | None = None
        self.template_delta: int | None = None
        self.passphrase: str = cfg.niah.passphrase or default_passphrase(cfg.run.seed)
        self.run_nonce: str | None = None
        self.context_limit: int | None = None
        self.backend_profile: dict[str, Any] = {}

    # ------------------------------------------------------------------ helpers
    def _should_stop(self) -> bool:
        return self.stop_event.is_set()

    def _archive_existing(self, run_dir: Path) -> None:
        if not run_dir.exists():
            return
        entries = list(run_dir.iterdir())
        if not entries:
            return
        stamp = time.strftime("%Y%m%d-%H%M%S")
        target = run_dir.parent / f"{run_dir.name}.bak-{stamp}"
        run_dir.rename(target)
        self.log.info("Archived existing run directory to %s", target)

    def plan(self) -> dict[str, Any]:
        """Describe what a run would do (used by --dry-run)."""
        contexts = self.cfg.ordered_contexts()
        decode_targets = list(self.cfg.run.decode_tokens)
        mode = self.cfg.mode
        sweep_mode = mode in ("full", "niah_only")
        speed_points = len(contexts) * len(decode_targets) if sweep_mode else 0
        speed_runs = speed_points * (self.cfg.run.warmup + self.cfg.run.repetitions)
        niah_enabled = mode == "niah_only" or (mode == "full" and self.cfg.niah.enabled)
        niah_trials = len(contexts) * len(self.cfg.niah.positions) * self.cfg.niah.repetitions if niah_enabled else 0
        warm_requests = len(contexts) * (1 + int(self.cfg.warm.repetitions)) if mode == "warm_cache" else 0
        multiturn_requests = int(self.cfg.multiturn.turns) if mode == "multiturn" else 0
        return {
            "run_dir": str(self.cfg.run_dir()),
            "name": self.cfg.resolved_name(),
            "config_fingerprint": self.cfg.fingerprint(),
            "mode": mode,
            "backend": self.cfg.backend.name,
            "model": self.cfg.backend.model,
            "contexts": contexts,
            "contexts_human": [format_context_len(c) for c in contexts],
            "decode_tokens": decode_targets,
            "repetitions": self.cfg.run.repetitions,
            "warmup": self.cfg.run.warmup,
            "order": self.cfg.run.order,
            "clamp_to_window": self.cfg.run.clamp_to_window,
            "speed_points": 0 if mode == "niah_only" else speed_points,
            "speed_requests": 0 if mode == "niah_only" else speed_runs,
            "niah_enabled": niah_enabled,
            "niah_trials": niah_trials,
            "warm_requests": warm_requests,
            "multiturn_requests": multiturn_requests,
            "total_requests": speed_runs + niah_trials + warm_requests + multiturn_requests,
        }

    # ------------------------------------------------------------------ calibration
    def _probe_tokenizer(self, backend: Backend) -> bool:
        try:
            count = backend.count_tokens("Hello world.")
        except Exception as exc:  # noqa: BLE001 - tokenizer is optional
            self.log.debug("Tokenizer probe failed: %s", exc)
            count = None
        return count is not None

    def _calibrate_template(self, backend: Backend, tokenizer_ok: bool) -> dict[str, Any]:
        """Measure the fixed chat-template token overhead with two probe requests."""
        result: dict[str, Any] = {
            "tokenizer_available": tokenizer_ok,
            "template_delta_tokens": None,
            "template_delta_consistent": None,
            "probes": [],
        }
        if not tokenizer_ok:
            return result
        texts = ["Hello", "Hello world. " * 24]
        deltas: list[int] = []
        for text in texts:
            content_tokens = backend.count_tokens(text)
            try:
                probe = backend.generate(
                    text,
                    max_tokens=1,
                    temperature=0.0,
                    seed=self.cfg.run.seed,
                    ignore_eos=False,
                )
            except RequestFailed as exc:
                self.log.warning("Template calibration probe failed: %s", exc)
                return result
            reported = probe.usage.prompt_tokens
            if content_tokens is None or reported is None:
                return result
            delta = int(reported) - int(content_tokens)
            deltas.append(delta)
            result["probes"].append(
                {"content_tokens": content_tokens, "reported_prompt_tokens": reported, "delta": delta}
            )
        result["template_delta_tokens"] = deltas[0]
        result["template_delta_consistent"] = abs(deltas[0] - deltas[1]) <= 1
        if not result["template_delta_consistent"]:
            self.log.warning(
                "Chat-template token delta is inconsistent across probe sizes (%s); prompt lengths may drift",
                deltas,
            )
        return result

    # ------------------------------------------------------------------ setup
    def _setup_meta(
        self,
        store: ResultStore,
        system_profile: dict[str, Any],
        backend_profile: dict[str, Any],
        calibration: dict[str, Any],
    ) -> None:
        cfg = self.cfg
        methodology = {
            "repetitions": cfg.run.repetitions,
            "warmup": cfg.run.warmup,
            "order": cfg.run.order,
            "order_rationale": ORDER_RATIONALE.get(cfg.run.order, ""),
            "clamp_to_window": cfg.run.clamp_to_window,
            "prompt_reserve": (
                "when clamp_to_window is true the prompt target is min(context, context_limit - response_tokens):"
                " a speed point reserves its decode_tokens, a NIAH trial reserves niah.max_tokens, so the"
                " response always fits into the context window"
            ),
            "warm": {"repetitions": cfg.warm.repetitions},
            "multiturn": {
                "turns": cfg.multiturn.turns,
                "start_tokens": cfg.multiturn.start_tokens,
                "turn_tokens": cfg.multiturn.turn_tokens,
                "max_tokens": cfg.multiturn.max_tokens,
            },
            "seed": cfg.run.seed,
            "temperature": cfg.run.temperature,
            "ignore_eos": cfg.run.ignore_eos,
            "cache_busting": cfg.run.cache_busting,
            "task_prompt": cfg.run.task_prompt,
            "prompt_ending": "task" if cfg.run.task_prompt else "filler",
            "run_nonce": self.run_nonce,
            "salt_derivation": "blake2b(seed:run_nonce:context:decode:phase:rep) - a fresh run draws a new nonce so the runtime cache starts cold; resume keeps it",
            "sample_interval_s": cfg.run.sample_interval_s,
            "sample_target_hz": round(1.0 / cfg.run.sample_interval_s, 2),
            "prompt_build_method": "tokenizer" if calibration.get("template_delta_tokens") is not None else "heuristic",
            "tokenizer": "exact" if calibration.get("tokenizer_available") else "heuristic (calibrated by observation)",
            "template_delta_tokens": calibration.get("template_delta_tokens"),
            "template_delta_consistent": calibration.get("template_delta_consistent"),
            "template_probes": calibration.get("probes", []),
            "context_definition": "total prompt tokens reported by the backend (1K = 1024, 1M = 1048576)",
            "ttft_definition": "client-observed time from request send to first generated token",
            "prefill_definition": "server-reported prompt evaluation time when available, else TTFT; cached tokens excluded",
            "decode_definition": "server-reported generation time when available, else first-to-last streamed token interval with completion_tokens-1 tokens",
            "ttc_definition": "client-observed time from request send to final streamed chunk",
            "statistics": "median, p95 (linear interpolation), sample std (n-1), min, max over successful measured repetitions",
            "success_rate_definition": "successful measured repetitions divided by configured repetitions",
            "niah": {
                "enabled": cfg.mode == "niah_only" or cfg.niah.enabled,
                "positions": cfg.niah.positions,
                "max_tokens": cfg.niah.max_tokens,
                "repetitions": cfg.niah.repetitions,
                "passphrase": self.passphrase,
                "scoring": "case-insensitive substring match of the passphrase in the final answer",
            },
        }
        notes: list[str] = []
        if cfg.run.cache_busting == "salt":
            notes.append(
                "Prompt-cache busting: every request carries a unique leading salt; cached_tokens/cache_n is reported per run."
            )
        if not calibration.get("tokenizer_available"):
            notes.append(
                "Backend exposes no tokenizer: prompt lengths are fitted by observation; per-run prompt_len_error is reported."
            )
        system_profile.setdefault("sampling", {})
        system_profile["sampling"]["interval_s"] = cfg.run.sample_interval_s
        system_profile["sampling"]["target_hz"] = round(1.0 / cfg.run.sample_interval_s, 2)
        store.set_meta(
            {
                "system_profile": system_profile,
                "backend_profile": backend_profile,
                "methodology": methodology,
                "calibration": calibration,
                "argv": self.argv,
                "hostname": os.uname().nodename if hasattr(os, "uname") else None,
                "notes": notes,
            }
        )

    # ------------------------------------------------------------------ one speed run
    def _run_once(
        self,
        store: ResultStore,
        phase: str,
        context_tokens: int,
        decode_tokens: int,
        rep: int,
        preflight: dict[str, Any] | None,
        *,
        kind: str = "run",
        key_override: str | None = None,
        salt_override: str | None = None,
        retry_limit: int | None = None,
    ) -> dict[str, Any]:
        cfg = self.cfg
        backend = self.backend
        assert backend is not None and self.factory is not None
        point_id = f"{context_tokens}:{decode_tokens}"
        key = key_override or f"{point_id}:{phase}:{rep}"
        prompt_target = self._prompt_target(context_tokens, decode_tokens)
        record: dict[str, Any] = {
            "kind": kind,
            "key": key,
            "phase": phase,
            "rep": rep,
            "point_id": point_id,
            "context_tokens": context_tokens,
            "decode_tokens": decode_tokens,
            "started_at": _iso_now(),
            "salt": None,
            "retries": 0,
            "build": None,
            "prompt_tokens_target": prompt_target,
            "clamped": prompt_target != context_tokens,
            "reserved_tokens": decode_tokens if prompt_target != context_tokens else 0,
            "context_slack_tokens": self._context_slack() if prompt_target != context_tokens else 0,
            "context_limit": self.context_limit,
            "preflight": preflight,
            "notes": [],
        }
        sampler = SystemSampler(
            self.gpu,
            interval_s=cfg.run.sample_interval_s,
            pids=backend.server_pids(),
        )
        attempts = 1 + max(0, int(retry_limit if retry_limit is not None else cfg.run.early_stop_retries))
        all_samples: list[dict[str, Any]] = []
        error: RequestFailed | None = None
        result: GenerationResult | None = None
        built = None
        salt_used: str | None = None
        notes: list[str] = record["notes"]

        for attempt in range(attempts):
            if salt_override is not None:
                salt = salt_override
            elif cfg.run.cache_busting == "salt":
                if attempt == 0:
                    salt = make_salt(
                        cfg.run.seed, self.run_nonce, context_tokens, decode_tokens, phase, rep
                    )
                else:
                    salt = make_salt(
                        cfg.run.seed,
                        self.run_nonce,
                        context_tokens,
                        decode_tokens,
                        phase,
                        rep,
                        "retry",
                        attempt,
                    )
            else:
                salt = None
            attempt_built = self.factory.build_speed_prompt(prompt_target, salt, task=cfg.run.task_prompt)
            if attempt_built.method == "tokenizer" and attempt_built.prompt_tokens_expected != prompt_target:
                self.log.warning(
                    "Prompt builder expected %s tokens but target is %d (content=%s, blocks=%d)",
                    attempt_built.prompt_tokens_expected,
                    prompt_target,
                    attempt_built.content_tokens,
                    attempt_built.blocks,
                )
            built, salt_used = attempt_built, salt
            sampler.start()
            attempt_error: RequestFailed | None = None
            attempt_result: GenerationResult | None = None
            try:
                attempt_result = backend.generate(
                    attempt_built.content,
                    max_tokens=decode_tokens,
                    temperature=cfg.run.temperature,
                    seed=cfg.run.seed,
                    ignore_eos=cfg.run.ignore_eos,
                )
            except RequestFailed as exc:
                attempt_error = exc
            except BackendUnavailable as exc:
                attempt_error = RequestFailed(str(exc), "server_unavailable")
            finally:
                all_samples.extend(sampler.stop())

            if attempt_error is not None:
                if result is None:
                    error = attempt_error
                else:
                    notes.append(
                        f"retry {attempt} failed with [{attempt_error.error_class}]; kept the"
                        " shorter generation from the previous attempt"
                    )
                break
            assert attempt_result is not None
            if attempt_result.usage.prompt_tokens is not None:
                # Heuristic prompt-length calibration feedback (no-op in tokenizer mode).
                self.factory.observe(attempt_built, int(attempt_result.usage.prompt_tokens))
            result, error = attempt_result, None
            completion = attempt_result.usage.completion_tokens
            short = (
                completion is not None
                and completion < decode_tokens
                and attempt_result.finish_reason != "length"
            )
            if not short:
                break
            if cfg.run.ignore_eos and attempt + 1 < attempts:
                record["retries"] = attempt + 1
                self.log.warning(
                    "[%s] %s %d: generation stopped after %s of %d tokens (finish_reason=%s);"
                    " retry %d/%d with a fresh salt",
                    point_id,
                    phase,
                    rep + 1,
                    completion,
                    decode_tokens,
                    attempt_result.finish_reason,
                    attempt + 1,
                    attempts - 1,
                )
                continue
            if cfg.run.ignore_eos:
                notes.append(
                    f"generation stopped early at {completion} of {decode_tokens} tokens"
                    f" (finish_reason={attempt_result.finish_reason})"
                )
            break

        record.update(summarize_samples(all_samples))
        if built is not None:
            record["build"] = {
                "method": built.method,
                "blocks": built.blocks,
                "task": bool(cfg.run.task_prompt),
                "target_tokens": prompt_target,
                "content_tokens": built.content_tokens,
                "pad_tokens": built.pad_tokens,
            }
        record["salt"] = salt_used

        if error is not None:
            record.update(
                {
                    "ok": False,
                    **error.to_dict(),
                    "prompt_len_error": None,
                    "prompt_len_ok": None,
                    "truncated": None,
                }
            )
            for field in (
                "ttft_s",
                "ttc_s",
                "prefill_s",
                "prefill_tps",
                "decode_s",
                "decode_tps",
                "prompt_tokens",
                "completion_tokens",
                "cached_tokens",
                "finish_reason",
            ):
                record.setdefault(field, None)
            return record

        assert result is not None and built is not None
        result.prompt_tokens_expected = prompt_target
        metrics = derive_metrics(
            result, target_prompt_tokens=prompt_target, target_decode_tokens=decode_tokens
        )
        record.update(metrics)
        record["ok"] = True
        record["error_class"] = None
        record["error_message"] = None
        record["error_status"] = None
        record["error_detail"] = None
        if result.meta.get("ttft_note"):
            notes.append(str(result.meta["ttft_note"]))
        if metrics.get("prompt_len_ok") is False:
            notes.append(
                f"prompt_len_error={metrics.get('prompt_len_error')} (reported {metrics.get('prompt_tokens')} vs target {prompt_target})"
            )
        if metrics.get("truncated"):
            notes.append(
                f"truncation detected: reported prompt tokens {metrics.get('prompt_tokens')} < target {prompt_target}"
            )
        return record

    # ------------------------------------------------------------------ NIAH
    def _run_niah_trial(
        self,
        store: ResultStore,
        context_tokens: int,
        position: float,
        position_index: int,
        rep: int,
        preflight: dict[str, Any] | None,
    ) -> dict[str, Any]:
        cfg = self.cfg
        backend = self.backend
        assert backend is not None and self.factory is not None
        key = f"niah:{context_tokens}:{position:.3f}:{rep}"
        salt = (
            make_salt(cfg.run.seed, self.run_nonce, "niah", context_tokens, f"{position:.3f}", rep)
            if cfg.run.cache_busting == "salt"
            else None
        )
        prompt_target = self._prompt_target(context_tokens, cfg.niah.max_tokens)
        built = self.factory.build_niah_prompt(prompt_target, position, self.passphrase, salt)
        record: dict[str, Any] = {
            "kind": "niah",
            "key": key,
            "context_tokens": context_tokens,
            "position": position,
            "position_index": position_index,
            "rep": rep,
            "passphrase": self.passphrase,
            "expected": self.passphrase,
            "needle_depth_actual": built.meta.get("needle_depth_actual"),
            "prompt_tokens_target": prompt_target,
            "clamped": prompt_target != context_tokens,
            "reserved_tokens": cfg.niah.max_tokens if prompt_target != context_tokens else 0,
            "context_slack_tokens": self._context_slack() if prompt_target != context_tokens else 0,
            "context_limit": self.context_limit,
            "started_at": _iso_now(),
            "salt": salt,
            "preflight": preflight,
            "notes": [],
        }
        sampler = SystemSampler(
            self.gpu, interval_s=cfg.run.sample_interval_s, pids=backend.server_pids()
        )
        sampler.start()
        error: RequestFailed | None = None
        result: GenerationResult | None = None
        try:
            result = backend.generate(
                built.content,
                max_tokens=cfg.niah.max_tokens,
                temperature=0.0,
                seed=cfg.run.seed,
                ignore_eos=False,
            )
        except RequestFailed as exc:
            error = exc
        except BackendUnavailable as exc:
            error = RequestFailed(str(exc), "server_unavailable")
        finally:
            samples = sampler.stop()
        sampler_summary = summarize_samples(samples)

        if error is not None:
            record.update(
                {
                    "ok": False,
                    **error.to_dict(),
                    "passed": None,
                    "normalized_passed": None,
                    "response": None,
                    "prompt_tokens": None,
                    "prompt_len_error": None,
                    "completion_tokens": None,
                    "ttft_s": None,
                    "ttc_s": None,
                }
            )
            record.update(
                {k: v for k, v in sampler_summary.items() if k in ("vram_peak", "host_used_peak", "samples")}
            )
            return record

        assert result is not None
        score = score_response(result.text, self.passphrase)
        prompt_tokens = result.usage.prompt_tokens
        record.update(
            {
                "ok": True,
                "error_class": None,
                "error_message": None,
                "passed": score["passed"],
                "normalized_passed": score["normalized_passed"],
                "response": extract_answer(result.text, self.passphrase),
                "prompt_tokens": prompt_tokens,
                "prompt_tokens_expected": built.prompt_tokens_expected,
                "prompt_len_error": (prompt_tokens - prompt_target) if prompt_tokens is not None else None,
                "completion_tokens": result.usage.completion_tokens,
                "ttft_s": round(result.client_ttft_s, 4) if result.client_ttft_s is not None else None,
                "ttc_s": round(result.client_total_s, 4),
                "finish_reason": result.finish_reason,
            }
        )
        record.update(
            {k: v for k, v in sampler_summary.items() if k in ("vram_peak", "host_used_peak", "samples")}
        )
        if result.usage.prompt_tokens is not None:
            self.factory.observe(built, int(result.usage.prompt_tokens))
        return record

    # ------------------------------------------------------------------ recovery
    def _recover(self) -> bool:
        backend = self.backend
        assert backend is not None
        try:
            backend.recover()
            return True
        except BackendUnavailable as exc:
            self.log.error("Backend recovery failed: %s", exc)
            return False

    # ------------------------------------------------------------------ main loop
    def run(self) -> int:
        cfg = self.cfg
        run_dir = cfg.run_dir()
        if self.fresh:
            self._archive_existing(run_dir)
        store = ResultStore(run_dir, cfg, self.log)
        nonce = store.meta.get("run_nonce")
        if not nonce:
            nonce = secrets.token_hex(4)
            store.set_meta({"run_nonce": nonce}, write=True)
        self.run_nonce = str(nonce)
        if store.resumed_entries:
            self.log.info(
                "Resuming %s: %d checkpointed records found (run nonce %s)",
                run_dir,
                store.resumed_entries,
                self.run_nonce,
            )
        else:
            self.log.info("Run directory: %s (run nonce %s)", run_dir, self.run_nonce)

        backend = create_backend(cfg.backend, cfg.run, self.log.getChild("backend"), log_dir=run_dir / "server-logs")
        self.backend = backend
        exit_code = 0
        interrupted = False
        backend_dead = False
        capacity_failure_at: int | None = None
        sweep_started: float | None = None
        sweep_started_iso: str | None = None
        sweep_ended: float | None = None
        try:
            backend.start()
            self.gpu = GpuMonitor.detect(cfg.system.gpu_index)
            if self.gpu is not None:
                self.log.info(
                    "GPU monitor: %s (%s, %.0f MB VRAM)",
                    self.gpu.name,
                    self.gpu.kind,
                    self.gpu.spec.get("vram_total_mb") or 0,
                )
            else:
                self.log.info("No GPU monitor detected: VRAM/power metrics will be null")

            system_profile = collect_system_profile()
            tokenizer_ok = self._probe_tokenizer(backend)
            calibration = self._calibrate_template(backend, tokenizer_ok)
            self.template_delta = calibration.get("template_delta_tokens")
            self.factory = PromptFactory(
                seed=cfg.run.seed,
                count_tokens=backend.count_tokens if tokenizer_ok else None,
                template_delta=self.template_delta if tokenizer_ok else None,
            )
            backend_profile = backend.profile()
            self.backend_profile = backend_profile
            self.context_limit = backend_profile.get("context_limit")
            self._setup_meta(store, system_profile, backend_profile, calibration)
            self.log.info(
                "Backend ready: %s | model %s | context limit %s | tokenizer %s | template delta %s",
                backend.name,
                backend.model,
                format_context_len(backend_profile.get("context_limit")),
                "exact" if tokenizer_ok else "observation-calibrated",
                self.template_delta,
            )

            contexts_order = cfg.ordered_contexts()
            max_decode = max(cfg.run.decode_tokens)
            run_speed = cfg.mode == "full"
            run_niah = cfg.mode == "niah_only" or (cfg.mode == "full" and cfg.niah.enabled)
            if cfg.mode == "niah_only":
                self.log.info("NIAH-only mode: %d context(s), %d trial(s) per context", len(contexts_order), len(cfg.niah.positions) * cfg.niah.repetitions)
            if cfg.mode == "warm_cache":
                self.log.info("Warm-cache mode: %d context(s), 1 cold + %d warm request(s) each", len(contexts_order), cfg.warm.repetitions)
            if cfg.mode == "multiturn":
                self.log.info("Multi-turn mode: %d turns, start %d tokens, +%d tokens per turn, decode %d tokens", cfg.multiturn.turns, cfg.multiturn.start_tokens, cfg.multiturn.turn_tokens, cfg.multiturn.max_tokens)
            if cfg.run.clamp_to_window and self.context_limit:
                self.log.info(
                    "Window clamp on: context limit %d; each prompt reserves room for its response",
                    int(self.context_limit),
                )

            sweep_started = time.perf_counter()
            sweep_started_iso = _iso_now()
            if cfg.mode == "warm_cache":
                outcome = self._sweep_warm(store, contexts_order, max_decode)
                if outcome == "interrupted":
                    interrupted = True
                elif outcome == "backend_dead":
                    backend_dead = True
            elif cfg.mode == "multiturn":
                outcome = self._run_multiturn(store)
                if outcome == "interrupted":
                    interrupted = True
                elif outcome == "backend_dead":
                    backend_dead = True

            for ctx in (contexts_order if cfg.mode in ("full", "niah_only") else []):
                if self._should_stop():
                    interrupted = True
                    break
                if backend_dead:
                    break
                if (
                    cfg.run.skip_larger_after_capacity_failure
                    and capacity_failure_at is not None
                    and ctx > capacity_failure_at
                ):
                    self._record_skipped(store, ctx, capacity_failure_at)
                    continue

                ctx_started = time.perf_counter()
                ctx_speed_s = 0.0
                ctx_niah_s = 0.0
                ctx_records_before = len(store.entries)
                try:
                    preflight = None
                    if cfg.run.preflight:
                        try:
                            preflight = preflight_check(
                                gpu=self.gpu,
                                own_pids=backend.own_pids(),
                                target_context_tokens=ctx,
                                decode_tokens=max_decode,
                                kv_bytes_per_token=(backend_profile or {}).get("kv_bytes_per_token"),
                            )
                        except Exception as exc:  # noqa: BLE001 - preflight is advisory
                            self.log.debug("Preflight check failed: %s", exc)
                            preflight = {"warnings": [f"preflight check failed: {exc}"]}
                        for warning in (preflight or {}).get("warnings") or []:
                            self.log.warning("[%s] preflight: %s", format_context_len(ctx), warning)

                    prepare_error: RequestFailed | None = None
                    try:
                        backend.prepare(ctx, max_decode)
                    except RequestFailed as exc:
                        prepare_error = exc
                    except BackendUnavailable as exc:
                        prepare_error = RequestFailed(str(exc), "server_unavailable")
                    if prepare_error is not None:
                        self.log.error(
                            "[%s] prepare failed: [%s] %s",
                            format_context_len(ctx),
                            prepare_error.error_class,
                            prepare_error.message,
                        )
                        if not run_speed and prepare_error.error_class in CAPACITY_ERRORS:
                            capacity_failure_at = ctx if capacity_failure_at is None else min(capacity_failure_at, ctx)
                    if prepare_error is not None and prepare_error.error_class != "context_overflow":
                        if not self._recover():
                            backend_dead = True

                    if run_speed:
                        speed_started = time.perf_counter()
                        try:
                            for decode in cfg.run.decode_tokens:
                                outcome = self._run_point(store, ctx, decode, preflight, prepare_error)
                                if outcome.get("interrupted"):
                                    interrupted = True
                                    break
                                if outcome.get("capacity_failure") and outcome.get("error_class") in CAPACITY_ERRORS:
                                    capacity_failure_at = (
                                        ctx if capacity_failure_at is None else min(capacity_failure_at, ctx)
                                    )
                                if outcome.get("backend_dead"):
                                    backend_dead = True
                                    break
                        finally:
                            ctx_speed_s = time.perf_counter() - speed_started
                        if interrupted or backend_dead:
                            break
                        # If the backend died while measuring, skip NIAH for this context too.
                    if run_niah and not backend_dead:
                        niah_started = time.perf_counter()
                        try:
                            self._run_niah_context(store, ctx, preflight, prepare_error)
                        finally:
                            ctx_niah_s = time.perf_counter() - niah_started
                        if self._should_stop():
                            interrupted = True
                            break
                finally:
                    if len(store.entries) > ctx_records_before:
                        self._record_context_timing(
                            store,
                            ctx,
                            total_s=time.perf_counter() - ctx_started,
                            speed_s=ctx_speed_s,
                            niah_s=ctx_niah_s,
                        )

            # end of sweep
        except KeyboardInterrupt:
            interrupted = True
            self.log.warning("Interrupted by keyboard: finalizing partial results")
        except BackendUnavailable as exc:
            self.log.error("Backend unavailable: %s", exc)
            exit_code = 1
        finally:
            if sweep_started is not None:
                sweep_ended = time.perf_counter()
            backend.stop()

        if sweep_started is not None:
            duration = max(0.0, (sweep_ended if sweep_ended is not None else time.perf_counter()) - sweep_started)
            if self._record_sweep_timing(store, duration, sweep_started_iso):
                timing = store.meta.get("timing") or {}
                self.log.info(
                    "Benchmark time: %.1f s (%.1f min); cumulative %.1f s over %d session(s)",
                    duration,
                    duration / 60.0,
                    float(timing.get("cumulative_duration_s") or duration),
                    int(timing.get("sessions") or 1),
                )

        results = store.finalize(interrupted=interrupted)
        report_path = write_report(results, run_dir)
        report_ok = self._print_summary(results, run_dir, report_path)
        if interrupted:
            return 130
        if exit_code:
            return exit_code
        if self.strict and not report_ok:
            return 1
        return 0

    # ------------------------------------------------------------------ window clamp, warm cache, multi-turn
    def _context_slack(self) -> int:
        """Extra tokens the backend keeps free on top of the response (e.g. Strata CTX_SLACK=8)."""
        return int((self.backend_profile or {}).get("context_slack_tokens") or 0)

    def _prompt_target(self, requested: int, reserve_tokens: int) -> int:
        """Prompt token target after reserving room for the response (clamp_to_window).

        The target keeps the response length plus the backend's context slack free, plus a two
        token rounding margin (prompt building and server accounting may differ by +-1 token).
        """
        limit = self.context_limit
        slack = self._context_slack()
        if self.cfg.run.clamp_to_window and limit and requested + reserve_tokens + slack > int(limit):
            return max(1, int(limit) - int(reserve_tokens) - slack - ROUNDING_MARGIN)
        return int(requested)

    def _aux_salt(self, *parts: object) -> str | None:
        """Salt for requests outside the speed sweep (same nonce, no per-run reset)."""
        if self.cfg.run.cache_busting != "salt":
            return None
        return make_salt(self.cfg.run.seed, self.run_nonce, *parts)

    def _run_preflight(self, ctx: int, max_decode: int) -> dict[str, Any] | None:
        """Advisory preflight check for modes that do not use the main sweep loop."""
        cfg = self.cfg
        if not cfg.run.preflight:
            return None
        backend = self.backend
        assert backend is not None
        try:
            preflight = preflight_check(
                gpu=self.gpu,
                own_pids=backend.own_pids(),
                target_context_tokens=ctx,
                decode_tokens=max_decode,
                kv_bytes_per_token=(self.backend_profile or {}).get("kv_bytes_per_token"),
            )
        except Exception as exc:  # noqa: BLE001 - preflight is advisory
            self.log.debug("Preflight check failed: %s", exc)
            return {"warnings": [f"preflight check failed: {exc}"]}
        for warning in (preflight or {}).get("warnings") or []:
            self.log.warning("[%s] preflight: %s", format_context_len(ctx), warning)
        return preflight

    def _sweep_warm(self, store: ResultStore, contexts: list[int], max_decode: int) -> str:
        """Warm-cache mode: one cold request per context, then identical warm requests.

        The prompt is byte-identical between the cold and the warm requests (same salt), so any
        prompt-cache reuse the backend reports (cached_tokens / cache_n) is a genuine prefix hit
        on the same content. Returns "ok", "interrupted" or "backend_dead".
        """
        cfg = self.cfg
        backend = self.backend
        assert backend is not None
        decode = cfg.run.primary_decode
        # Ask adapters with a request-level switch (llama.cpp cache_prompt) to keep the prefix cache.
        backend.cache_prompt = True
        for ctx in contexts:
            if self._should_stop():
                return "interrupted"
            label = f"{format_context_len(ctx)} warm"
            preflight = self._run_preflight(ctx, max_decode)
            prepare_error: RequestFailed | None = None
            try:
                backend.prepare(ctx, max_decode)
            except RequestFailed as exc:
                prepare_error = exc
            except BackendUnavailable as exc:
                prepare_error = RequestFailed(str(exc), "server_unavailable")
            if prepare_error is not None:
                self.log.error(
                    "[%s] prepare failed: [%s] %s", label, prepare_error.error_class, prepare_error.message
                )
            salt = self._aux_salt("warm", ctx, decode)
            stop_context = False
            for phase in ("cold", "warm"):
                reps = 1 if phase == "cold" else int(cfg.warm.repetitions)
                for rep in range(reps):
                    key = f"warm:{ctx}:{decode}:{phase}:{rep}"
                    if store.has(key):
                        continue
                    if self._should_stop():
                        return "interrupted"
                    if prepare_error is not None:
                        store.add(
                            {
                                "kind": "warm",
                                "key": key,
                                "phase": phase,
                                "rep": rep,
                                "point_id": f"{ctx}:{decode}",
                                "context_tokens": ctx,
                                "decode_tokens": decode,
                                "started_at": _iso_now(),
                                "ok": False,
                                **prepare_error.to_dict(),
                                "notes": [],
                                "preflight": preflight,
                            }
                        )
                        stop_context = True
                        continue
                    record = self._run_once(
                        store,
                        phase,
                        ctx,
                        decode,
                        rep,
                        preflight,
                        kind="warm",
                        key_override=key,
                        salt_override=salt,
                        retry_limit=0,
                    )
                    store.add(record)
                    self._log_run(label, phase, rep, record)
                    if not record["ok"]:
                        self.log.warning(
                            "[%s] %s request failed: [%s] %s",
                            label,
                            phase,
                            record.get("error_class"),
                            record.get("error_message"),
                        )
                        if not self._recover():
                            return "backend_dead"
                        stop_context = True
                        break
                if stop_context:
                    break
        return "ok"

    def _run_multiturn(self, store: ResultStore) -> str:
        """Multi-turn mode: one growing conversation, every turn measured on its own.

        The conversation is rebuilt from the checkpoint on resume: the base block and the per-turn
        user blocks are derived from the run nonce, and the assistant replies are stored in the
        turn records. Returns "ok", "interrupted" or "backend_dead".
        """
        cfg = self.cfg
        mt = cfg.multiturn
        backend = self.backend
        assert backend is not None and self.factory is not None
        decode = int(mt.max_tokens or cfg.run.primary_decode)
        total_turns = int(mt.turns)
        system_text = "You are a helpful assistant. Answer briefly."
        base = self.factory.build_speed_prompt(int(mt.start_tokens), self._aux_salt("mt_base"))
        base_content = base.content
        turn_contents: dict[int, str] = {}

        def turn_content(k: int) -> str:
            if k not in turn_contents:
                turn_contents[k] = self.factory.build_speed_prompt(
                    int(mt.turn_tokens), self._aux_salt("mt_turn", k)
                ).content
            return turn_contents[k]

        existing = {
            int(e.get("turn", -1)): e
            for e in store.entries
            if e.get("kind") == "turn" and e.get("turn") is not None
        }
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_text},
            {"role": "user", "content": base_content},
        ]
        start_turn = total_turns
        for i in range(total_turns):
            prior = existing.get(i)
            if prior is None:
                start_turn = i
                break
            if not prior.get("ok"):
                self.log.warning(
                    "[multi-turn] turn %d failed earlier (%s); stopping", i, prior.get("error_class")
                )
                return "ok"
            messages.append({"role": "assistant", "content": str(prior.get("assistant_text") or "")})
            if i + 1 < total_turns:
                messages.append({"role": "user", "content": turn_content(i + 1)})

        for i in range(start_turn, total_turns):
            if self._should_stop():
                return "interrupted"
            key = f"turn:{i}"
            record: dict[str, Any] = {
                "kind": "turn",
                "key": key,
                "turn": i,
                "started_at": _iso_now(),
                "decode_tokens": decode,
                "messages": len(messages),
                "notes": [],
            }
            sampler = SystemSampler(self.gpu, interval_s=cfg.run.sample_interval_s, pids=backend.server_pids())
            sampler.start()
            error: RequestFailed | None = None
            result: GenerationResult | None = None
            try:
                result = backend.generate_messages(
                    messages,
                    max_tokens=decode,
                    temperature=cfg.run.temperature,
                    seed=cfg.run.seed,
                    ignore_eos=cfg.run.ignore_eos,
                )
            except RequestFailed as exc:
                error = exc
            except BackendUnavailable as exc:
                error = RequestFailed(str(exc), "server_unavailable")
            finally:
                samples = sampler.stop()
            summary = summarize_samples(samples)
            if error is not None:
                record.update(
                    {
                        "ok": False,
                        **error.to_dict(),
                        "prompt_tokens": None,
                        "completion_tokens": None,
                        "cached_tokens": None,
                        "ttft_s": None,
                        "ttc_s": None,
                        "assistant_text": None,
                    }
                )
                record.update({k: v for k, v in summary.items() if k in ("vram_peak", "host_used_peak", "samples")})
                store.add(record)
                self.log.warning(
                    "[multi-turn] turn %d failed: [%s] %s", i, error.error_class, error.message
                )
                if not self._recover():
                    return "backend_dead"
                return "ok"
            assert result is not None
            metrics = derive_metrics(
                result,
                target_prompt_tokens=int(result.usage.prompt_tokens or 0),
                target_decode_tokens=decode,
            )
            # Multi-turn prompts have no exact target length: clear the single-turn length checks.
            for field in ("prompt_len_error", "prompt_len_ok", "truncated", "prompt_tokens_expected"):
                metrics[field] = None
            record.update(metrics)
            record.update({k: v for k, v in summary.items() if k in ("vram_peak", "host_used_peak", "samples")})
            record.update(
                {
                    "ok": True,
                    "error_class": None,
                    "error_message": None,
                    "error_status": None,
                    "error_detail": None,
                    "assistant_text": result.text or "",
                    "assistant_chars": len(result.text or ""),
                }
            )
            store.add(record)
            self.log.info(
                "[multi-turn] turn %d/%d | context %s | TTFT %ss | cached %s | prefill %s t/s | decode %s t/s | TTC %ss",
                i + 1,
                total_turns,
                record.get("prompt_tokens"),
                record.get("ttft_s"),
                record.get("cached_tokens"),
                record.get("prefill_tps"),
                record.get("decode_tps"),
                record.get("ttc_s"),
            )
            messages.append({"role": "assistant", "content": result.text or ""})
            if i + 1 < total_turns:
                messages.append({"role": "user", "content": turn_content(i + 1)})
        return "ok"

    def _record_context_timing(
        self, store: ResultStore, ctx: int, *, total_s: float, speed_s: float, niah_s: float
    ) -> None:
        """Bookkeeping record: wall time spent on one context block in this session."""
        record = {
            "kind": "context_timing",
            "key": f"ctx_timing:{ctx}:{store.next_sequence()}",
            "context_tokens": ctx,
            "total_s": round(max(0.0, float(total_s)), 3),
            "speed_s": round(max(0.0, float(speed_s)), 3),
            "niah_s": round(max(0.0, float(niah_s)), 3),
            "started_at": _iso_now(),
            "session_nonce": self.run_nonce,
        }
        store.add(record)

    def _record_sweep_timing(self, store: ResultStore, duration_s: float, started_iso: str | None) -> bool:
        """Store the wall-clock time of the sweep loop (accumulates across resume sessions)."""
        new_records = len(store.entries) > store.resumed_entries
        if not new_records:
            return False  # no-op resume: keep the timing of the session that actually measured
        prev = store.meta.get("timing") or {}
        prior = float(prev.get("cumulative_duration_s") or 0.0)
        sessions = int(prev.get("sessions") or 0)
        if not prev and store.resumed_entries:
            # Resumed run from before timing fields existed: credit the earlier work from
            # its record timestamps so the cumulative total stays meaningful.
            prior_records = store.entries[: store.resumed_entries]
            derived = ResultStore._derive_context_timing_from_records(
                [r for r in prior_records if r.get("started_at")]
            )
            if derived is not None:
                prior = float(derived["total_s"])
                sessions = 1
        cumulative = prior + float(duration_s)
        store.set_meta(
            {
                "timing": {
                    "started_at": started_iso or _iso_now(),
                    "finished_at": _iso_now(),
                    "session_duration_s": round(float(duration_s), 3),
                    "cumulative_duration_s": round(cumulative, 3),
                    "sessions": sessions + 1,
                    "scope": (
                        "sweep loop: per-context preflight, warm-ups, measured repetitions and NIAH"
                        " trials; excludes backend startup, tokenizer/template calibration and"
                        " report generation"
                    ),
                }
            }
        )
        return True

    def _record_skipped(self, store: ResultStore, ctx: int, failed_at: int) -> None:
        cfg = self.cfg
        message = (
            f"skipped: a smaller context ({format_context_len(failed_at)}) failed with a capacity error"
            " and skip_larger_after_capacity_failure is enabled"
        )
        for decode in cfg.run.decode_tokens:
            key = f"{ctx}:{decode}:measure:0"
            if store.has(key):
                continue
            store.add(
                {
                    "kind": "run",
                    "key": key,
                    "phase": "measure",
                    "rep": 0,
                    "point_id": f"{ctx}:{decode}",
                    "context_tokens": ctx,
                    "decode_tokens": decode,
                    "started_at": _iso_now(),
                    "ok": False,
                    "error_class": "skipped",
                    "error_message": message,
                    "error_status": None,
                    "error_detail": None,
                    "notes": [message],
                }
            )
        if cfg.mode == "niah_only" or cfg.niah.enabled:
            for pos_index, pos in enumerate(cfg.niah.positions):
                for rep in range(cfg.niah.repetitions):
                    key = f"niah:{ctx}:{pos:.3f}:{rep}"
                    if store.has(key):
                        continue
                    store.add(
                        {
                            "kind": "niah",
                            "key": key,
                            "context_tokens": ctx,
                            "position": pos,
                            "position_index": pos_index,
                            "rep": rep,
                            "passphrase": self.passphrase,
                            "expected": self.passphrase,
                            "needle_depth_actual": None,
                            "prompt_tokens_target": ctx,
                            "started_at": _iso_now(),
                            "ok": False,
                            "error_class": "skipped",
                            "error_message": message,
                            "passed": None,
                            "normalized_passed": None,
                            "response": None,
                        }
                    )

    # ------------------------------------------------------------------ per-point
    def _run_point(
        self,
        store: ResultStore,
        ctx: int,
        decode: int,
        preflight: dict[str, Any] | None,
        prepare_error: RequestFailed | None,
    ) -> dict[str, Any]:
        cfg = self.cfg
        point_id = f"{ctx}:{decode}"
        label = f"{format_context_len(ctx)}/{decode}"
        if prepare_error is not None:
            key = f"{point_id}:measure:0"
            if not store.has(key):
                store.add(
                    {
                        "kind": "run",
                        "key": key,
                        "phase": "measure",
                        "rep": 0,
                        "point_id": point_id,
                        "context_tokens": ctx,
                        "decode_tokens": decode,
                        "started_at": _iso_now(),
                        "ok": False,
                        **prepare_error.to_dict(),
                        "notes": [],
                        "preflight": preflight,
                    }
                )
            return {
                "ok": False,
                "capacity_failure": prepare_error.error_class in CAPACITY_ERRORS,
                "error_class": prepare_error.error_class,
            }

        # Warm-up (discarded).
        for i in range(cfg.run.warmup):
            key = f"{point_id}:warmup:{i}"
            if store.has(key):
                continue
            if self._should_stop():
                return {"ok": True, "interrupted": True}
            record = self._run_once(store, "warmup", ctx, decode, i, preflight)
            store.add(record)
            if not record["ok"]:
                self.log.warning(
                    "[%s] warm-up failed: [%s] %s", label, record.get("error_class"), record.get("error_message")
                )
                if not self._recover():
                    return {"ok": False, "backend_dead": True, "capacity_failure": True, "error_class": record.get("error_class")}
                return {
                    "ok": False,
                    "capacity_failure": record.get("error_class") in CAPACITY_ERRORS,
                    "error_class": record.get("error_class"),
                }
            self._log_run(label, "warmup", i, record)

        # Measured repetitions.
        for i in range(cfg.run.repetitions):
            key = f"{point_id}:measure:{i}"
            if store.has(key):
                continue
            if self._should_stop():
                return {"ok": True, "interrupted": True}
            record = self._run_once(store, "measure", ctx, decode, i, preflight)
            store.add(record)
            if not record["ok"]:
                self.log.warning(
                    "[%s] measurement failed: [%s] %s",
                    label,
                    record.get("error_class"),
                    record.get("error_message"),
                )
                dead = False
                if not self._recover():
                    dead = True
                return {
                    "ok": False,
                    "backend_dead": dead,
                    "capacity_failure": record.get("error_class") in CAPACITY_ERRORS,
                    "error_class": record.get("error_class"),
                }
            self._log_run(label, "measure", i, record)
        return {"ok": True}

    def _log_run(self, label: str, phase: str, rep: int, record: dict[str, Any]) -> None:
        targets = self.cfg.run.repetitions if phase == "measure" else self.cfg.run.warmup
        self.log.info(
            "[%s] %s %d/%d | prompt %s (err %s) | TTFT %ss | prefill %s t/s | decode %s t/s | TTC %ss | VRAM %s MB",
            label,
            phase,
            rep + 1,
            targets,
            record.get("prompt_tokens"),
            record.get("prompt_len_error"),
            record.get("ttft_s"),
            record.get("prefill_tps"),
            record.get("decode_tps"),
            record.get("ttc_s"),
            record.get("vram_peak"),
        )

    # ------------------------------------------------------------------ per-context NIAH
    def _run_niah_context(
        self,
        store: ResultStore,
        ctx: int,
        preflight: dict[str, Any] | None,
        prepare_error: RequestFailed | None,
    ) -> None:
        cfg = self.cfg
        label = format_context_len(ctx)
        if prepare_error is not None:
            return  # point already recorded as failed; NIAH at this context is not attempted
        for pos_index, position in enumerate(cfg.niah.positions):
            for rep in range(cfg.niah.repetitions):
                key = f"niah:{ctx}:{position:.3f}:{rep}"
                if store.has(key):
                    continue
                if self._should_stop():
                    return
                record = self._run_niah_trial(store, ctx, position, pos_index, rep, preflight)
                store.add(record)
                if not record["ok"]:
                    self.log.warning(
                        "[%s] NIAH pos %.0f%% failed: [%s] %s",
                        label,
                        position * 100,
                        record.get("error_class"),
                        record.get("error_message"),
                    )
                    self._recover()
                    if record.get("error_class") in CAPACITY_ERRORS:
                        return
                    continue
                self.log.info(
                    "[%s] NIAH depth %3.0f%% (actual %.1f%%) rep %d/%d | %s | answer=%r",
                    label,
                    position * 100,
                    (record.get("needle_depth_actual") or 0) * 100,
                    rep + 1,
                    cfg.niah.repetitions,
                    "PASS" if record.get("passed") else "FAIL",
                    (record.get("response") or "")[:60],
                )

    # ------------------------------------------------------------------ summary
    def _print_summary(self, results: dict[str, Any], run_dir: Path, report_path: Path) -> bool:
        points = results.get("points", [])
        ok_points = [p for p in points if p.get("ok")]
        niah = results.get("niah") or {}
        overall = niah.get("overall") or {}
        mode = self.cfg.mode
        if points:
            self.log.info(
                "Speed sweep: %d/%d points ok; results in %s", len(ok_points), len(points), run_dir
            )
        elif mode == "warm_cache":
            rows = (results.get("warm") or {}).get("rows") or []
            self.log.info("Warm-cache mode: %d context(s) measured; results in %s", len(rows), run_dir)
        elif mode == "multiturn":
            turns = (results.get("multiturn") or {}).get("turns") or []
            ok_turns = [t for t in turns if t.get("ok")]
            self.log.info(
                "Multi-turn mode: %d/%d turns ok; results in %s", len(ok_turns), len(turns), run_dir
            )
        else:
            self.log.info("No speed points in this run (NIAH-only mode); results in %s", run_dir)
        if overall.get("scored"):
            self.log.info(
                "NIAH: %d/%d trials passed (%.1f%%)",
                overall.get("passed", 0),
                overall.get("scored", 0),
                100.0 * (overall.get("accuracy") or 0.0),
            )
        self.log.info("Report: %s", report_path)
        if not points:
            return bool(overall.get("scored"))
        return len(ok_points) == len(points)
