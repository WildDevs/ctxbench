"""Result persistence: append-only JSONL checkpoint, resume, JSON/CSV export.

Every run or NIAH trial is appended to ``raw_runs.jsonl`` and fsync'ed before the
next measurement starts. ``results.json`` and the CSV files are rebuilt from the
checkpoint on finalization, so an interrupted run loses at most the in-flight
request and can be resumed by re-running the same configuration.
"""

from __future__ import annotations

import csv
import json
import logging
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from .. import __version__
from ..config.schema import BenchConfig, format_context_len
from ..errors import ConfigError
from ..metrics.stats import summarize

SCHEMA_VERSION = 1

# Run-record fields aggregated into per-point statistics.
STAT_FIELDS: tuple[str, ...] = (
    "ttft_s",
    "prefill_s",
    "prefill_tps",
    "decode_s",
    "decode_tps",
    "client_decode_tps",
    "ttc_s",
    "prompt_tokens",
    "completion_tokens",
    "cached_tokens",
    "prompt_len_error",
    "vram_peak",
    "vram_baseline",
    "vram_mean",
    "host_used_peak",
    "host_used_baseline",
    "proc_rss_peak",
    "proc_rss_baseline",
    "gpu_power_mean",
    "gpu_power_peak",
    "gpu_temp_peak",
    "gpu_busy_mean",
    "cpu_power_mean",
    "cpu_temp_peak",
    "sample_hz",
    "draft_n",
    "draft_n_accepted",
    "draft_accept_rate",
    "draft_tokens_per_step",
)

RUN_CSV_COLUMNS: tuple[str, ...] = (
    "key",
    "phase",
    "rep",
    "point_id",
    "context_tokens",
    "decode_tokens",
    "started_at",
    "ok",
    "error_class",
    "error_message",
    "prompt_tokens",
    "prompt_tokens_target",
    "prompt_len_error",
    "prompt_len_ok",
    "truncated",
    "completion_tokens",
    "cached_tokens",
    "reasoning_tokens",
    "usage_source",
    "finish_reason",
    "ttft_s",
    "prefill_s",
    "prefill_tokens",
    "prefill_tps",
    "prefill_source",
    "decode_s",
    "decode_tokens_measured",
    "decode_tps",
    "decode_source",
    "client_decode_tps",
    "ttc_s",
    "vram_peak",
    "vram_baseline",
    "vram_mean",
    "host_used_peak",
    "host_used_baseline",
    "proc_rss_peak",
    "gpu_power_mean",
    "gpu_power_peak",
    "gpu_temp_peak",
    "cpu_power_mean",
    "cpu_temp_peak",
    "samples",
    "sample_hz",
    "draft_n",
    "draft_n_accepted",
    "draft_accept_rate",
    "draft_tokens_per_step",
    "build_method",
    "salt",
    "notes",
)

SUMMARY_CSV_COLUMNS: tuple[str, ...] = (
    "point_id",
    "context",
    "context_tokens",
    "decode_tokens",
    "planned_reps",
    "successful_reps",
    "success_rate",
    "status",
    "error_classes",
    "ttft_s_median",
    "ttft_s_p95",
    "prefill_tps_median",
    "decode_tps_median",
    "decode_tps_vs_baseline",
    "ttc_s_median",
    "vram_peak_median",
    "host_used_peak_median",
    "prompt_tokens_median",
    "draft_accept_rate_median",
    "prompt_len_max_abs_error",
)

NIAH_CSV_COLUMNS: tuple[str, ...] = (
    "key",
    "context_tokens",
    "position",
    "rep",
    "ok",
    "passed",
    "normalized_passed",
    "needle_depth_actual",
    "prompt_tokens",
    "prompt_len_error",
    "completion_tokens",
    "ttft_s",
    "ttc_s",
    "response",
    "expected",
    "error_class",
    "error_message",
)


def _atomic_write_json(path: Path, payload: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    os.replace(tmp, path)


class ResultStore:
    """Owns the run directory: checkpoint, metadata and final exports."""

    def __init__(self, run_dir: Path, cfg: BenchConfig, log: logging.Logger | None = None) -> None:
        self.run_dir = Path(run_dir)
        self.cfg = cfg
        self.log = log or logging.getLogger("ctxbench.store")
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.run_dir / "raw_runs.jsonl"
        self.meta_path = self.run_dir / "run_meta.json"
        self.entries: list[dict[str, Any]] = []
        self._keys: set[str] = set()
        self.meta: dict[str, Any] = {}
        self.resumed_entries = 0
        self._load()

    # ------------------------------------------------------------------ loading
    def _load(self) -> None:
        meta: dict[str, Any] = {}
        if self.meta_path.exists():
            try:
                meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise ConfigError(f"Cannot read {self.meta_path}: {exc}") from exc
            stored_fp = meta.get("config_fingerprint")
            if stored_fp and stored_fp != self.cfg.fingerprint():
                raise ConfigError(
                    f"Run directory {self.run_dir} belongs to a different configuration"
                    f" (fingerprint {stored_fp}, current {self.cfg.fingerprint()})."
                    " Use --fresh to archive it, or --name to pick another run."
                )
        if self.jsonl_path.exists():
            loaded = 0
            bad = 0
            with self.jsonl_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        entry = json.loads(line)
                    except json.JSONDecodeError:
                        bad += 1
                        continue
                    if isinstance(entry, dict) and entry.get("key"):
                        self.entries.append(entry)
                        self._keys.add(str(entry["key"]))
                        loaded += 1
            self.resumed_entries = loaded
            if bad:
                self.log.warning("Ignored %d malformed line(s) in %s", bad, self.jsonl_path)
        self.meta = meta

    def existing_fingerprint(self) -> str | None:
        return self.meta.get("config_fingerprint")

    # ------------------------------------------------------------------ writing
    def set_meta(self, meta: dict[str, Any], *, write: bool = True) -> None:
        self.meta.update(meta)
        self.meta["schema_version"] = SCHEMA_VERSION
        self.meta["tool_version"] = __version__
        self.meta["config_fingerprint"] = self.cfg.fingerprint()
        self.meta["name"] = self.cfg.resolved_name()
        self.meta.setdefault("created_at", time.strftime("%Y-%m-%dT%H:%M:%S%z"))
        self.meta["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        if write:
            _atomic_write_json(self.meta_path, self.meta)

    def has(self, key: str) -> bool:
        return key in self._keys

    def keys(self) -> set[str]:
        return set(self._keys)

    def next_sequence(self) -> int:
        return len(self.entries) + 1

    def add(self, record: dict[str, Any]) -> None:
        """Append a record to memory and to the durable JSONL checkpoint."""
        key = str(record["key"])
        if key in self._keys:
            self.log.debug("Skipping duplicate record key %s", key)
            return
        record.setdefault("sequence", self.next_sequence())
        self.entries.append(record)
        self._keys.add(key)
        with self.jsonl_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    # ------------------------------------------------------------------ export
    def build_results(self, *, interrupted: bool = False) -> dict[str, Any]:
        """Aggregate checkpoint entries into the results document."""
        runs = [e for e in self.entries if e.get("kind") == "run"]
        niah_trials = [e for e in self.entries if e.get("kind") == "niah"]
        warm_records = [e for e in self.entries if e.get("kind") == "warm"]
        turn_records = [e for e in self.entries if e.get("kind") == "turn"]
        planned_reps = int(self.cfg.run.repetitions)
        context_timing = self._build_context_timing(runs, niah_trials)
        timing_map = {row["context_tokens"]: row for row in context_timing}

        # Maintain configured point ordering (contexts sorted ascending; decode order as configured).
        point_keys: list[tuple[int, int]] = []
        for ctx in sorted(self.cfg.run.contexts):
            for decode in self.cfg.run.decode_tokens:
                point_keys.append((ctx, decode))

        points: list[dict[str, Any]] = []
        for ctx, decode in point_keys:
            pid = f"{ctx}:{decode}"
            point_runs = [r for r in runs if r.get("point_id") == pid]
            if not point_runs:
                continue
            measured = [r for r in point_runs if r.get("phase") == "measure"]
            warmups = [r for r in point_runs if r.get("phase") == "warmup"]
            ok_runs = [r for r in measured if r.get("ok")]
            error_classes: dict[str, int] = {}
            error_source = measured if measured else warmups
            for r in error_source:
                if not r.get("ok"):
                    cls = str(r.get("error_class") or "unknown")
                    error_classes[cls] = error_classes.get(cls, 0) + 1
            stats = {field: summarize([r.get(field) for r in ok_runs]) for field in STAT_FIELDS}
            preflight = None
            for r in point_runs:
                if r.get("preflight"):
                    preflight = r["preflight"]
                    break
            warnings: list[str] = []
            for r in point_runs:
                for warning in r.get("notes") or []:
                    if warning not in warnings:
                        warnings.append(warning)
            attempted = len(measured)
            successful = len(ok_runs)
            if successful >= planned_reps:
                status = "ok"
            elif successful > 0:
                status = "partial"
            elif attempted > 0 or error_classes:
                status = "failed"
            else:
                status = "pending"
            prompt_len_errors = [abs(r["prompt_len_error"]) for r in ok_runs if r.get("prompt_len_error") is not None]
            target_vals = [
                r.get("prompt_tokens_target")
                for r in ok_runs + measured + warmups
                if r.get("prompt_tokens_target") is not None
            ]
            prompt_target = target_vals[0] if target_vals else None
            slack_vals = [
                r.get("context_slack_tokens")
                for r in ok_runs + measured + warmups
                if r.get("context_slack_tokens") is not None
            ]
            context_slack = slack_vals[0] if slack_vals else 0
            points.append(
                {
                    "point_id": pid,
                    "context": format_context_len(ctx),
                    "context_tokens": ctx,
                    "decode_tokens": decode,
                    "planned_reps": planned_reps,
                    "attempted_reps": attempted,
                    "warmup_attempts": len(warmups),
                    "successful_reps": successful,
                    "success_rate": round(successful / planned_reps, 4) if planned_reps else None,
                    "status": status,
                    "ok": successful > 0,
                    "error_classes": error_classes,
                    "stats": stats,
                    "runs": measured,
                    "warmup_runs": warmups,
                    "preflight": preflight,
                    "warnings": warnings,
                    "prompt_len_max_abs_error": max(prompt_len_errors) if prompt_len_errors else None,
                    "prompt_len_within_1": sum(1 for e in prompt_len_errors if e <= 1),
                    "runs_with_prompt_len": len(prompt_len_errors),
                    "truncated_any": any(bool(r.get("truncated")) for r in ok_runs),
                    "decode_ratio_vs_baseline": None,
                    "prompt_target_tokens": prompt_target,
                    "clamped": bool(prompt_target is not None and prompt_target != ctx),
                    "reserved_tokens": decode if (prompt_target is not None and prompt_target != ctx) else 0,
                    "context_slack_tokens": int(context_slack or 0),
                    "clamped_by_tokens": (ctx - int(prompt_target)) if (prompt_target is not None and prompt_target != ctx) else 0,
                    "context_total_s": (timing_map.get(ctx) or {}).get("total_s"),
                }
            )

        # Decode throughput compared to the small-context baseline (for each decode length).
        aggregates: dict[str, Any] = {}
        baseline_ctx: int | None = None
        ok_points = [p for p in points if p["ok"]]
        if ok_points:
            # Prefer 1K (1024) if measured, else the smallest measured context.
            contexts_ok = sorted({p["context_tokens"] for p in ok_points})
            baseline_ctx = 1024 if 1024 in contexts_ok else contexts_ok[0]
            ratios: dict[str, float | None] = {}
            for p in points:
                if not p["ok"]:
                    continue
                base_point = next(
                    (
                        bp
                        for bp in ok_points
                        if bp["context_tokens"] == baseline_ctx and bp["decode_tokens"] == p["decode_tokens"]
                    ),
                    None,
                )
                if base_point is None or base_point is p:
                    if base_point is p:
                        p["decode_ratio_vs_baseline"] = 1.0
                        ratios[str(p["context_tokens"])] = 1.0
                    continue
                base_stats = base_point["stats"].get("decode_tps") or {}
                cur_stats = p["stats"].get("decode_tps") or {}
                if base_stats.get("median") and cur_stats.get("median"):
                    ratio = round(float(cur_stats["median"]) / float(base_stats["median"]), 4)
                    p["decode_ratio_vs_baseline"] = ratio
                    if p["decode_tokens"] == self.cfg.run.primary_decode:
                        ratios[str(p["context_tokens"])] = ratio
            aggregates["decode_ratio_vs_baseline"] = ratios
        aggregates["baseline_context"] = baseline_ctx
        aggregates["max_ok_context"] = max((p["context_tokens"] for p in ok_points), default=None)
        aggregates["max_tested_context"] = max((p["context_tokens"] for p in points), default=None)
        first_failure = None
        for p in points:
            if p["status"] == "failed":
                first_failure = {
                    "point_id": p["point_id"],
                    "context_tokens": p["context_tokens"],
                    "decode_tokens": p["decode_tokens"],
                    "error_classes": p["error_classes"],
                }
                break
        aggregates["first_failure"] = first_failure
        aggregates["clamped_points"] = [
            {
                "point_id": p["point_id"],
                "context_tokens": p["context_tokens"],
                "prompt_target_tokens": p.get("prompt_target_tokens"),
                "decode_tokens": p["decode_tokens"],
                "reserved_tokens": p.get("reserved_tokens"),
                "context_slack_tokens": p.get("context_slack_tokens"),
                "clamped_by_tokens": p.get("clamped_by_tokens"),
            }
            for p in points
            if p.get("clamped")
        ]

        meta = dict(self.meta)
        timing = meta.get("timing")
        if not isinstance(timing, dict) or timing.get("cumulative_duration_s") is None:
            # Runs recorded before the timing fields existed: derive the total from the
            # run records (first request start to last request end), else from the
            # run metadata timestamps.
            derived_total = self._derive_context_timing_from_records(
                [r for r in runs if r.get("started_at")]
                + [t for t in niah_trials if t.get("started_at")]
                + [w for w in warm_records if w.get("started_at")]
                + [t for t in turn_records if t.get("started_at")]
            )
            if derived_total is not None:
                delta = float(derived_total["total_s"])
                timing = {
                    "session_duration_s": delta,
                    "cumulative_duration_s": delta,
                    "sessions": 1,
                    "derived": True,
                    "scope": (
                        "derived from the run records' start timestamps and TTC values (first request"
                        " start to last request end); the run predates the timing fields"
                    ),
                }
            else:
                started_ts = self._iso_to_epoch(meta.get("created_at"))
                finished_ts = self._iso_to_epoch(meta.get("updated_at"))
                if started_ts is not None and finished_ts is not None and finished_ts >= started_ts:
                    delta = round(finished_ts - started_ts, 3)
                    timing = {
                        "started_at": meta.get("created_at"),
                        "finished_at": meta.get("updated_at"),
                        "session_duration_s": delta,
                        "cumulative_duration_s": delta,
                        "sessions": 1,
                        "derived": True,
                        "scope": "derived from run_meta created_at/updated_at (run predates the timing fields)",
                    }
                else:
                    timing = None
        if timing:
            meta["timing"] = timing
        aggregates["total_duration_s"] = (timing or {}).get("cumulative_duration_s")
        total_time = (timing or {}).get("cumulative_duration_s")
        if total_time:
            for row in context_timing:
                row["share_of_total"] = (
                    round(float(row.get("total_s") or 0.0) / float(total_time), 4)
                    if row.get("total_s") is not None
                    else None
                )

        niah_doc: dict[str, Any] = {
            "enabled": bool(self.cfg.niah.enabled or self.cfg.mode == "niah_only"),
            "positions": list(self.cfg.niah.positions),
            "max_tokens": self.cfg.niah.max_tokens,
            "repetitions": self.cfg.niah.repetitions,
            "passphrase": (
                ((self.meta.get("methodology") or {}).get("niah") or {}).get("passphrase")
                or self.cfg.niah.passphrase
            ),
            "trials": niah_trials,
            "by_position": self._niah_by(niah_trials, ("context_tokens", "position")),
            "by_context": self._niah_by(niah_trials, ("context_tokens",)),
            "overall": self._niah_overall(niah_trials),
        }
        aggregates["niah_accuracy_by_context"] = {
            str(row["context_tokens"]): row["accuracy"] for row in niah_doc["by_context"]
        }
        aggregates["niah_accuracy_at_end"] = {
            str(row["context_tokens"]): row["accuracy"]
            for row in niah_doc["by_position"]
            if abs(float(row["position"]) - 1.0) < 1e-6
        }

        warm_doc = self._build_warm(warm_records)
        multiturn_doc = self._build_multiturn(turn_records)
        outcome_scores = [p["status"] == "ok" for p in points]
        outcome_scores += [bool(r.get("ok")) for r in warm_records]
        outcome_scores += [bool(r.get("ok")) for r in turn_records]

        return {
            "schema_version": SCHEMA_VERSION,
            "meta": meta,
            "config": self.cfg.to_public_dict(),
            "system": self.meta.get("system_profile") or {},
            "backend": self.meta.get("backend_profile") or {},
            "methodology": self.meta.get("methodology") or {},
            "points": points,
            "context_timing": context_timing,
            "niah": niah_doc,
            "warm": warm_doc,
            "multiturn": multiturn_doc,
            "aggregates": aggregates,
            "notes": list(self.meta.get("notes") or []),
            "interrupted": bool(interrupted),
            "complete": (not interrupted) and all(outcome_scores),
        }

    # ------------------------------------------------------------------ warm cache / multi-turn
    def _build_warm(self, records: list[dict[str, Any]]) -> dict[str, Any]:
        """Aggregate warm-cache records: cold request vs. identical warm requests per context."""
        rows: list[dict[str, Any]] = []
        pairs: dict[tuple[int, int], list[dict[str, Any]]] = {}
        for r in records:
            key = (int(r.get("context_tokens") or 0), int(r.get("decode_tokens") or 0))
            pairs.setdefault(key, []).append(r)
        fields = (
            "ttft_s",
            "prefill_s",
            "prefill_tps",
            "decode_s",
            "decode_tps",
            "ttc_s",
            "prompt_tokens",
            "completion_tokens",
            "cached_tokens",
            "vram_peak",
            "gpu_power_mean",
        )
        for (ctx, decode), recs in sorted(pairs.items()):
            cold = next((r for r in recs if r.get("phase") == "cold"), None) or {}
            warms = [r for r in recs if r.get("phase") == "warm" and r.get("ok")]
            stats = {field: summarize([r.get(field) for r in warms]) for field in fields}

            def med(name: str) -> Any:
                entry = stats.get(name) or {}
                return entry.get("median")

            prompt = med("prompt_tokens")
            cached = med("cached_tokens")
            evaluated = (prompt - cached) if (prompt is not None and cached is not None) else None
            ttft_cold = cold.get("ttft_s") if cold.get("ok") else None
            ttft_warm = med("ttft_s")
            speedup = (
                round(float(ttft_cold) / float(ttft_warm), 2) if (ttft_cold and ttft_warm) else None
            )
            target = cold.get("prompt_tokens_target") or (recs[0].get("prompt_tokens_target") if recs else None)
            rows.append(
                {
                    "context_tokens": ctx,
                    "context": format_context_len(ctx),
                    "decode_tokens": decode,
                    "prompt_target_tokens": target,
                    "clamped": bool(target is not None and int(target) != ctx),
                    "cold": {
                        field: cold.get(field)
                        for field in ("ok", "ttft_s", "prefill_tps", "decode_tps", "ttc_s", "prompt_tokens",
                                      "cached_tokens", "error_class", "error_message")
                    },
                    "warm": {
                        "n": len(warms),
                        "ttft_s": ttft_warm,
                        "prefill_tps": med("prefill_tps"),
                        "decode_tps": med("decode_tps"),
                        "ttc_s": med("ttc_s"),
                        "prompt_tokens": prompt,
                        "cached_tokens": cached,
                        "evaluated_tokens": evaluated,
                        "vram_peak": med("vram_peak"),
                        "error_class": next((r.get("error_class") for r in recs if r.get("phase") == "warm" and not r.get("ok")), None),
                    },
                    "ttft_speedup": speedup,
                }
            )
        return {
            "enabled": self.cfg.mode == "warm_cache" or bool(records),
            "repetitions": int(self.cfg.warm.repetitions),
            "rows": rows,
            "records": records,
        }

    def _build_multiturn(self, records: list[dict[str, Any]]) -> dict[str, Any]:
        """Aggregate multi-turn records: per-turn context size, cache reuse and timings."""
        turns: list[dict[str, Any]] = []
        prev_prompt: int | None = None
        for r in sorted(records, key=lambda rec: int(rec.get("turn") or 0)):
            prompt = r.get("prompt_tokens")
            cached = r.get("cached_tokens")
            entry = {
                "turn": r.get("turn"),
                "ok": bool(r.get("ok")),
                "messages": r.get("messages"),
                "prompt_tokens": prompt,
                "prompt_delta": (prompt - prev_prompt) if (prompt is not None and prev_prompt is not None) else None,
                "cached_tokens": cached,
                "evaluated_tokens": (prompt - cached) if (prompt is not None and cached is not None) else None,
                "ttft_s": r.get("ttft_s"),
                "prefill_tps": r.get("prefill_tps"),
                "decode_tps": r.get("decode_tps"),
                "ttc_s": r.get("ttc_s"),
                "completion_tokens": r.get("completion_tokens"),
                "finish_reason": r.get("finish_reason"),
                "vram_peak": r.get("vram_peak"),
                "error_class": r.get("error_class"),
                "error_message": r.get("error_message"),
                "assistant_text": r.get("assistant_text"),
            }
            turns.append(entry)
            if prompt is not None:
                prev_prompt = int(prompt)
        return {
            "enabled": self.cfg.mode == "multiturn" or bool(records),
            "config": {
                "turns": self.cfg.multiturn.turns,
                "start_tokens": self.cfg.multiturn.start_tokens,
                "turn_tokens": self.cfg.multiturn.turn_tokens,
                "max_tokens": self.cfg.multiturn.max_tokens,
            },
            "turns": turns,
        }

    # ------------------------------------------------------------------ timing
    @staticmethod
    def _iso_to_epoch(value: Any) -> float | None:
        if not value:
            return None
        text = str(value).strip()
        try:
            return datetime.fromisoformat(text).timestamp()
        except ValueError:
            pass
        # Python 3.10 does not accept a +HHMM offset without a colon.
        if len(text) >= 5 and text[-5] in "+-" and text[-4:].isdigit():
            try:
                return datetime.fromisoformat(text[:-2] + ":" + text[-2:]).timestamp()
            except ValueError:
                return None
        return None

    @classmethod
    def _derive_context_timing_from_records(cls, records: list[dict[str, Any]]) -> dict[str, Any] | None:
        """Estimate a context block's duration from record start times and TTC values."""
        starts: list[float] = []
        ends: list[float] = []
        for record in records:
            start = cls._iso_to_epoch(record.get("started_at"))
            if start is None:
                continue
            ttc = record.get("ttc_s")
            end = start + float(ttc) if isinstance(ttc, (int, float)) and not isinstance(ttc, bool) else start
            starts.append(start)
            ends.append(end)
        if not starts:
            return None
        return {
            "total_s": round(max(ends) - min(starts), 3),
            "speed_s": None,
            "niah_s": None,
            "derived": True,
        }

    def _build_context_timing(
        self, runs: list[dict[str, Any]], niah_trials: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Per-context wall time: measured timing records, else derived from record timestamps."""
        timing_entries = [e for e in self.entries if e.get("kind") == "context_timing"]
        contexts = sorted(
            {int(e["context_tokens"]) for e in timing_entries if e.get("context_tokens") is not None}
            | {int(r["context_tokens"]) for r in runs if r.get("context_tokens") is not None}
            | {int(t["context_tokens"]) for t in niah_trials if t.get("context_tokens") is not None}
        )
        rows: list[dict[str, Any]] = []
        for ctx in contexts:
            entries = [e for e in timing_entries if int(e.get("context_tokens", -1)) == ctx]
            row: dict[str, Any] = {"context_tokens": ctx, "context": format_context_len(ctx)}
            if entries:
                row.update(
                    {
                        "total_s": round(sum(float(e.get("total_s") or 0.0) for e in entries), 3),
                        "speed_s": round(sum(float(e.get("speed_s") or 0.0) for e in entries), 3),
                        "niah_s": round(sum(float(e.get("niah_s") or 0.0) for e in entries), 3),
                        "derived": False,
                    }
                )
            else:
                derived = self._derive_context_timing_from_records(
                    [r for r in runs if int(r.get("context_tokens", -1)) == ctx]
                    + [t for t in niah_trials if int(t.get("context_tokens", -1)) == ctx]
                )
                if derived is None:
                    continue
                row.update(derived)
            row["requests"] = sum(1 for r in runs if int(r.get("context_tokens", -1)) == ctx)
            row["niah_trials"] = sum(1 for t in niah_trials if int(t.get("context_tokens", -1)) == ctx)
            rows.append(row)
        return rows

    @staticmethod
    def _niah_sort_key(value: Any) -> tuple[int, float, str]:
        try:
            return (0, float(value), "")
        except (TypeError, ValueError):
            return (1, 0.0, str(value))

    @staticmethod
    def _niah_by(trials: list[dict[str, Any]], keys: tuple[str, ...]) -> list[dict[str, Any]]:
        groups: dict[tuple, list[dict[str, Any]]] = {}
        for trial in trials:
            group_key = tuple(trial.get(k) for k in keys)
            groups.setdefault(group_key, []).append(trial)
        rows: list[dict[str, Any]] = []
        for group_key in sorted(
            groups, key=lambda k: tuple(ResultStore._niah_sort_key(x) for x in k)
        ):
            group = groups[group_key]
            ok_trials = [t for t in group if t.get("ok") and t.get("passed") is not None]
            passed = sum(1 for t in ok_trials if t.get("passed"))
            row = {k: group_key[i] for i, k in enumerate(keys)}
            row.update(
                {
                    "trials": len(group),
                    "scored": len(ok_trials),
                    "passed": passed,
                    "accuracy": round(passed / len(ok_trials), 4) if ok_trials else None,
                    "mean_depth_actual": (
                        round(
                            sum(float(t.get("needle_depth_actual") or 0.0) for t in ok_trials)
                            / len(ok_trials),
                            4,
                        )
                        if ok_trials
                        else None
                    ),
                }
            )
            rows.append(row)
        return rows

    @staticmethod
    def _niah_overall(trials: list[dict[str, Any]]) -> dict[str, Any]:
        ok_trials = [t for t in trials if t.get("ok") and t.get("passed") is not None]
        passed = sum(1 for t in ok_trials if t.get("passed"))
        return {
            "trials": len(trials),
            "scored": len(ok_trials),
            "passed": passed,
            "accuracy": round(passed / len(ok_trials), 4) if ok_trials else None,
        }

    # ------------------------------------------------------------------ file export
    def finalize(self, *, interrupted: bool = False) -> dict[str, Any]:
        """Build and write results.json, runs.csv, summary.csv and niah.csv."""
        self.set_meta({}, write=True)
        results = self.build_results(interrupted=interrupted)
        _atomic_write_json(self.run_dir / "results.json", results)
        self._write_runs_csv(results)
        self._write_summary_csv(results)
        self._write_niah_csv(results)
        self._write_niah_json(results)
        return results

    def _write_csv(self, path: Path, columns: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                flat = {}
                for key in columns:
                    value = row.get(key)
                    if isinstance(value, (dict, list)):
                        value = json.dumps(value, ensure_ascii=False, default=str)
                    flat[key] = value
                writer.writerow(flat)

    def _write_runs_csv(self, results: dict[str, Any]) -> None:
        rows: list[dict[str, Any]] = []
        for point in results["points"]:
            for run in point["warmup_runs"] + point["runs"]:
                row = dict(run)
                row["build_method"] = (run.get("build") or {}).get("method")
                row["notes"] = "; ".join(run.get("notes") or [])
                rows.append(row)
        # Checkpoint order: by sequence if available.
        rows.sort(key=lambda r: r.get("sequence", 0))
        self._write_csv(self.run_dir / "runs.csv", RUN_CSV_COLUMNS, rows)

    def _write_summary_csv(self, results: dict[str, Any]) -> None:
        rows: list[dict[str, Any]] = []
        for point in results["points"]:
            stats = point["stats"]

            def med(field: str) -> Any:
                entry = stats.get(field) or {}
                return entry.get("median")

            rows.append(
                {
                    "point_id": point["point_id"],
                    "context": point["context"],
                    "context_tokens": point["context_tokens"],
                    "decode_tokens": point["decode_tokens"],
                    "planned_reps": point["planned_reps"],
                    "successful_reps": point["successful_reps"],
                    "success_rate": point["success_rate"],
                    "status": point["status"],
                    "error_classes": json.dumps(point["error_classes"]) if point["error_classes"] else "",
                    "ttft_s_median": med("ttft_s"),
                    "ttft_s_p95": (stats.get("ttft_s") or {}).get("p95"),
                    "prefill_tps_median": med("prefill_tps"),
                    "decode_tps_median": med("decode_tps"),
                    "decode_tps_vs_baseline": point.get("decode_ratio_vs_baseline"),
                    "ttc_s_median": med("ttc_s"),
                    "vram_peak_median": med("vram_peak"),
                    "host_used_peak_median": med("host_used_peak"),
                    "prompt_tokens_median": med("prompt_tokens"),
                    "draft_accept_rate_median": med("draft_accept_rate"),
                    "prompt_len_max_abs_error": point.get("prompt_len_max_abs_error"),
                }
            )
        self._write_csv(self.run_dir / "summary.csv", SUMMARY_CSV_COLUMNS, rows)

    def _write_niah_csv(self, results: dict[str, Any]) -> None:
        rows = []
        for trial in results["niah"]["trials"]:
            row = dict(trial)
            row["expected"] = trial.get("passphrase")
            rows.append(row)
        self._write_csv(self.run_dir / "niah.csv", NIAH_CSV_COLUMNS, rows)

    def _write_niah_json(self, results: dict[str, Any]) -> None:
        _atomic_write_json(
            self.run_dir / "niah.json",
            {
                "enabled": results["niah"]["enabled"],
                "positions": results["niah"]["positions"],
                "passphrase": results["niah"]["passphrase"],
                "trials": results["niah"]["trials"],
                "by_position": results["niah"]["by_position"],
                "by_context": results["niah"]["by_context"],
                "overall": results["niah"]["overall"],
            },
        )
