"""Markdown report generation from a results document.

Three flavours are written for every run:

* ``results-short.md``  - compact table plus key findings and the total benchmark time
* ``results.md``        - the standard report (also kept as ``report.md``)
* ``results-full.md``   - everything: per-point statistics, every run, every NIAH trial, config
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from ..config.schema import format_context_len
from .store import STAT_FIELDS

log = logging.getLogger("ctxbench.report")


# --------------------------------------------------------------------------- formatting
def _num(value: Any, digits: int = 2) -> str:
    if value is None:
        return "-"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if number == 0:
        return "0"
    if abs(number) >= 1000:
        return f"{number:,.{max(0, digits - 2)}f}" if digits >= 2 else f"{number:,.0f}"
    return f"{number:.{digits}f}"


def _int(value: Any) -> str:
    if value is None:
        return "-"
    try:
        return f"{int(round(float(value))):,}"
    except (TypeError, ValueError):
        return str(value)


def _pct(value: Any) -> str:
    if value is None:
        return "-"
    return f"{float(value) * 100:.0f}%"


def _fmt_duration(seconds: Any) -> str:
    """Format a wall-clock duration: 12.3 s, 3 min 05 s, 1 h 07 min."""
    if seconds is None:
        return "-"
    try:
        value = float(seconds)
    except (TypeError, ValueError):
        return str(seconds)
    if value < 0:
        return "-"
    if value < 60:
        return f"{value:.1f} s"
    minutes, sec = divmod(int(round(value)), 60)
    if minutes < 60:
        return f"{minutes} min {sec:02d} s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours} h {minutes:02d} min"


def _timing(results: dict[str, Any]) -> dict[str, Any]:
    timing = (results.get("meta") or {}).get("timing")
    if isinstance(timing, dict):
        return timing
    aggregates = results.get("aggregates") or {}
    if aggregates.get("total_duration_s") is not None:
        return {"cumulative_duration_s": aggregates["total_duration_s"]}
    return {}


def _total_duration_s(results: dict[str, Any]) -> float | None:
    value = _timing(results).get("cumulative_duration_s")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def _stat(point: dict[str, Any], field: str, key: str = "median") -> Any:
    entry = (point.get("stats") or {}).get(field)
    if not entry:
        return None
    return entry.get(key)


def _primary_decode(results: dict[str, Any]) -> int:
    decode_tokens = (results.get("config") or {}).get("run", {}).get("decode_tokens") or [128]
    return int(decode_tokens[0])


def _primary_points(results: dict[str, Any]) -> list[dict[str, Any]]:
    primary = _primary_decode(results)
    return sorted(
        [p for p in results.get("points", []) if p.get("decode_tokens") == primary],
        key=lambda p: p["context_tokens"],
    )


# --------------------------------------------------------------------------- sections
def _key_findings(results: dict[str, Any]) -> list[str]:
    points = _primary_points(results)
    ok_points = [p for p in points if p.get("ok")]
    findings: list[str] = []
    backend = results.get("backend") or {}
    mode = (results.get("config") or {}).get("mode")
    if mode == "warm_cache":
        rows = (results.get("warm") or {}).get("rows") or []
        findings.append(
            f"Warm-cache mode: {len(rows)} context(s) measured (one cold request, then identical warm"
            " request(s) with the same prompt)."
        )
        for row in rows:
            cold, warm = row.get("cold") or {}, row.get("warm") or {}
            findings.append(
                f"{row.get('context')}: cold TTFT {_num(cold.get('ttft_s'))} s, warm TTFT"
                f" {_num(warm.get('ttft_s'))} s ({row.get('ttft_speedup') or '-'}x), cached tokens"
                f" {_int(warm.get('cached_tokens'))} of {_int(warm.get('prompt_tokens'))}."
            )
        return findings
    if mode == "multiturn":
        turns = (results.get("multiturn") or {}).get("turns") or []
        ok_turns = [t for t in turns if t.get("ok")]
        findings.append(f"Multi-turn mode: {len(ok_turns)}/{len(turns)} turns ok.")
        if turns:
            first, last = turns[0], turns[-1]
            findings.append(
                f"Context grew from {_int(first.get('prompt_tokens'))} to"
                f" {_int(last.get('prompt_tokens'))} tokens over {len(turns)} turns."
            )
            first_ttft = next((t.get("ttft_s") for t in turns if t.get("ttft_s") is not None), None)
            last_ttft = next((t.get("ttft_s") for t in reversed(turns) if t.get("ttft_s") is not None), None)
            if first_ttft is not None:
                findings.append(
                    f"TTFT {_num(first_ttft)} s at the first turn, {_num(last_ttft)} s at the last turn."
                )
        return findings
    if points:
        findings.append(
            f"Measured {len(ok_points)}/{len(points)} configured prompt lengths successfully on"
            f" `{backend.get('backend', '?')}` / `{backend.get('model', '?')}`"
            + (f" (reported context limit {format_context_len(backend.get('context_limit'))} tokens)." if backend.get("context_limit") else ".")
        )
    if ok_points:
        largest = max(ok_points, key=lambda p: p["context_tokens"])
        findings.append(
            "Largest successful prompt: **{}** tokens - TTFT {} s, prefill {} tok/s, decode {} tok/s, TTC {} s.".format(
                format_context_len(largest["context_tokens"]),
                _num(_stat(largest, "ttft_s")),
                _num(_stat(largest, "prefill_tps"), 0),
                _num(_stat(largest, "decode_tps"), 1),
                _num(_stat(largest, "ttc_s")),
            )
        )
        baseline = results.get("aggregates", {}).get("baseline_context")
        base_point = next((p for p in ok_points if p["context_tokens"] == baseline), None)
        if base_point and base_point is not largest:
            ratio = largest.get("decode_ratio_vs_baseline")
            base_decode = _stat(base_point, "decode_tps")
            largest_decode = _stat(largest, "decode_tps")
            if ratio is not None:
                findings.append(
                    f"Decode throughput retention: {_num(largest_decode, 1)} tok/s at"
                    f" {format_context_len(largest['context_tokens'])} vs {_num(base_decode, 1)} tok/s at"
                    f" {format_context_len(baseline)} baseline ({ratio * 100:.0f}% of baseline)."
                )
    niah = results.get("niah") or {}
    overall = niah.get("overall") or {}
    if overall.get("scored"):
        text = f"NIAH: {_pct(overall.get('accuracy'))} overall ({overall.get('passed')}/{overall.get('scored')} trials)."
        at_end = results.get("aggregates", {}).get("niah_accuracy_at_end") or {}
        if at_end:
            parts = [f"{format_context_len(int(c))}: {_pct(v)}" for c, v in sorted(at_end.items(), key=lambda kv: int(kv[0]))]
            text += " Accuracy with the needle at 100% depth - " + ", ".join(parts) + "."
        findings.append(text)
    draft_points = [
        (p["context_tokens"], _stat(p, "draft_accept_rate"))
        for p in ok_points
        if _stat(p, "draft_accept_rate") is not None
    ]
    if draft_points:
        first, last = draft_points[0], draft_points[-1]
        findings.append(
            f"Speculative drafting acceptance: {float(first[1]) * 100:.1f}% at"
            f" {format_context_len(first[0])} to {float(last[1]) * 100:.1f}% at"
            f" {format_context_len(last[0])} (median per point)."
        )
    truncated = [p for p in points if p.get("truncated_any")]
    if truncated:
        findings.append(
            "WARNING: silent truncation detected (reported prompt tokens below target) at: "
            + ", ".join(format_context_len(p["context_tokens"]) for p in truncated)
            + "."
        )
    else:
        findings.append("No silent prompt truncation detected (reported prompt tokens matched the targets).")
    clamped = [p for p in points if p.get("clamped")]
    if clamped:
        parts = []
        for point in clamped:
            target = int(point["prompt_target_tokens"])
            reserved = point.get("reserved_tokens") or (int(point["context_tokens"]) - target)
            parts.append(
                f"{format_context_len(point['context_tokens'])} -> {target:,} prompt tokens"
                f" ({int(reserved):,} reserved for the response)"
            )
        findings.append("Context-window clamp active: " + "; ".join(parts) + ".")
    first_failure = results.get("aggregates", {}).get("first_failure")
    if first_failure:
        findings.append(
            f"First failing point: {format_context_len(first_failure['context_tokens'])} tokens"
            f" ({', '.join(f'{k} x{v}' for k, v in first_failure['error_classes'].items())})."
        )
    if not findings:
        findings.append("No measurement data was produced.")
    return findings


def _system_section(results: dict[str, Any]) -> list[str]:
    system = results.get("system") or {}
    lines: list[str] = ["## System profile", ""]
    rows: list[list[str]] = []
    os_info = system.get("os") or {}
    rows.append(["OS", f"{os_info.get('distro', '?')} (kernel {os_info.get('release', '?')}, {os_info.get('machine', '?')})"])
    rows.append(["Hostname", str(system.get("hostname", "-"))])
    cpu = system.get("cpu") or {}
    rows.append(
        [
            "CPU",
            f"{cpu.get('model') or '-'} - {cpu.get('physical_cores')} cores / {cpu.get('logical_cores')} threads"
            + (f", max {cpu.get('freq_max_mhz'):.0f} MHz" if cpu.get("freq_max_mhz") else "")
            + (f", governor `{cpu.get('governor')}`" if cpu.get("governor") else ""),
        ]
    )
    rows.append(["Host RAM", f"{_num(system.get('memory_total_mb'), 0)} MB"])
    for gpu in system.get("gpus") or []:
        rows.append(
            [
                f"GPU ({gpu.get('vendor', '?')})",
                f"{gpu.get('name', '?')} - {gpu.get('vram_total_mb', '?')} MB VRAM"
                + (f", {gpu.get('api')}" if gpu.get("api") else "")
                + (f", driver {gpu.get('driver_version')}" if gpu.get("driver_version") else ""),
            ]
        )
    runtime = system.get("gpu_runtime") or {}
    if runtime.get("rocm_version"):
        rows.append(["ROCm", str(runtime["rocm_version"])])
    power = system.get("power") or {}
    power_text = (
        f"GPU: {power.get('gpu_power_source') or 'unavailable'};"
        f" CPU package (RAPL): {'available' if power.get('rapl_available') else 'unavailable - ' + str(power.get('rapl_reason') or 'n/a')}"
    )
    rows.append(["Power sources", power_text])
    rows.append(["Python", str(system.get("python", "-"))])
    packages = system.get("packages") or {}
    if packages:
        rows.append(["Packages", ", ".join(f"{k} {v}" for k, v in packages.items())])
    rows.append(["Benchmark version", str(system.get("tool_version", "-"))])
    lines.append(_table(["Component", "Details"], rows))
    lines.append("")
    return lines


def _backend_section(results: dict[str, Any]) -> list[str]:
    backend = results.get("backend") or {}
    methodology = results.get("methodology") or {}
    lines: list[str] = ["## Backend, model and context limits", ""]
    rows: list[list[str]] = [
        ["Backend", str(backend.get("backend", "-"))],
        ["Endpoint", str(backend.get("base_url", "-"))],
        ["Model", f"`{backend.get('model', '-')}`"],
        ["Backend version", str(backend.get("version") or "-")],
        ["Quantization", str(backend.get("quantization") or "not reported")],
        ["Reported context limit", _context_limit_text(backend)],
        ["Native context (configured)", format_context_len(backend.get("native_context")) if backend.get("native_context") else "not configured - set backend.native_context to document"],
        ["RoPE scaling (configured)", str(backend.get("rope_scaling") or "not reported by runtime")],
        ["KV cache type", str(backend.get("kv_cache_type") or "not reported")],
    ]
    if backend.get("kv_bytes_per_token"):
        rows.append(
            [
                "KV cache estimate",
                f"{backend['kv_bytes_per_token']} bytes/token ({backend.get('kv_estimate_source') or 'source unknown'})",
            ]
        )
    else:
        rows.append(["KV cache estimate", f"not available - {backend.get('kv_estimate_source') or 'no parameters'}"])
    tokenizer = methodology.get("tokenizer") or backend.get("tokenizer")
    rows.append(
        [
            "Prompt tokenization",
            "exact via backend tokenizer" if tokenizer in ("exact", "strata", "engine") or methodology.get("prompt_build_method") == "tokenizer" else f"{tokenizer or 'unknown'} (prompt length calibrated by observation)",
        ]
    )
    rows.append(
        [
            "Chat template delta",
            f"{methodology.get('template_delta_tokens')} tokens"
            if methodology.get("template_delta_tokens") is not None
            else "not calibrated (no tokenizer)",
        ]
    )
    lines.append(_table(["Property", "Value"], rows))
    notes = backend.get("notes") or []
    if notes:
        lines.append("")
        lines.append("Backend notes:")
        lines.append("")
        for note in notes:
            lines.append(f"- {note}")
    if backend.get("server_args"):
        lines.append("")
        lines.append("Server arguments (observed):")
        lines.append("")
        lines.append("```")
        lines.append(" ".join(str(a) for a in backend["server_args"]))
        lines.append("```")
    lines.append("")
    return lines


def _context_limit_text(backend: dict[str, Any]) -> str:
    limit = backend.get("context_limit")
    if not limit:
        return "not reported"
    text = f"{format_context_len(limit)} tokens (source: {backend.get('context_limit_source') or 'unknown'})"
    return text


def _methodology_section(results: dict[str, Any]) -> list[str]:
    methodology = results.get("methodology") or {}
    lines: list[str] = ["## Methodology", ""]
    lines.append(
        f"- **Prompt lengths**: total prompt tokens as reported by the backend; 1K = 1024, 1M = 1048576."
        f" Payload: synthetic documentation blocks plus per-run padding; every repetition carries a unique"
        f" leading salt token sequence for prompt-cache busting ({methodology.get('cache_busting', 'salt')})."
        + (
            f" Salt = hash(seed, run nonce, context, decode, phase, rep) with run nonce"
            f" `{methodology.get('run_nonce')}`: a fresh run draws a new nonce so the runtime cache is cold,"
            f" a resumed run keeps it reproducible."
            if methodology.get("run_nonce")
            else ""
        )
    )
    lines.append(
        f"- **Repetitions**: {methodology.get('repetitions', '?')} measured runs per point after"
        f" {methodology.get('warmup', '?')} discarded warm-up run(s)."
    )
    lines.append(
        f"- **Order**: {methodology.get('order', 'ascending')} - {methodology.get('order_rationale', '')}"
    )
    lines.append(
        f"- **Sampling**: temperature={methodology.get('temperature', 0)}, seed={methodology.get('seed', 42)},"
        f" hard max_tokens cap, ignore_eos={methodology.get('ignore_eos', True)} (backends without ignore_eos may stop at EOS)."
    )
    lines.append(
        "- **Statistics**: median, p95 (linear interpolation), sample standard deviation (n-1), min, max over all"
        " successful measured repetitions of a point."
    )
    lines.append(
        "- **TTFT**: time from request send to the first generated token received on the stream (client-observed;"
        " includes HTTP/queueing overhead)."
    )
    lines.append(
        "- **Prefill throughput**: backend-reported prompt evaluation timing when available"
        " (`timings.prompt_ms`/`prompt_n`), else TTFT-based; tokens cached by the backend are excluded from the"
        " numerator. The source is recorded per run (`prefill_source`)."
    )
    lines.append(
        "- **Decode throughput**: backend-reported generation timing when available"
        " (`timings.predicted_ms`/completion tokens), else the interval between first and last streamed token"
        " with completion_tokens-1 tokens. The source is recorded per run (`decode_source`)."
    )
    lines.append(
        "- **Time to completion (TTC)**: client-observed request start to final streamed chunk."
    )
    lines.append(
        f"- **System sampling**: every {methodology.get('sample_interval_s', '?')} s"
        f" (~{methodology.get('sample_target_hz', '?')} Hz); peak values are the maximum over samples taken during"
        f" the request, baseline is the first sample before the request."
    )
    lines.append(
        "- **Failures**: errors are classified (OOM, context overflow, timeout, server crash, ...) and recorded;"
        " a failed point never aborts the sweep."
    )
    if methodology.get("prompt_ending") == "task":
        lines.append(
            "- **Prompt ending**: the speed prompts end with a fixed task instruction inside the token"
            f" budget, identical for every context: \"{methodology.get('task_prompt')}\"."
        )
    elif methodology.get("prompt_ending") is not None:
        lines.append(
            "- **Prompt ending**: filler text only (no task instruction); set `run.task_prompt` to"
            " append one, so the model answers a defined task instead of continuing filler text."
        )
    if methodology.get("clamp_to_window") is None:
        lines.append(
            "- **Window clamp**: not recorded (the run predates this option; prompts were sent at the"
            " requested length)."
        )
    else:
        lines.append(
            "- **Window clamp**: "
            + ("on" if methodology.get("clamp_to_window") else "off")
            + " - "
            + str(methodology.get("prompt_reserve") or "disabled: the requested context length is used as prompt target")
        )
    warm_meta = methodology.get("warm") or {}
    if warm_meta:
        lines.append(
            f"- **Warm-cache mode**: per context one cold request followed by {warm_meta.get('repetitions')}"
            " identical warm request(s) with the same prompt and salt; cached_tokens/cache_n are reported"
            " by the backend."
        )
    mt_meta = methodology.get("multiturn") or {}
    if mt_meta:
        lines.append(
            f"- **Multi-turn mode**: {mt_meta.get('turns')} turns, start context ~{mt_meta.get('start_tokens')}"
            f" tokens, +{mt_meta.get('turn_tokens')} tokens per turn, {mt_meta.get('max_tokens')} decode tokens"
            " per turn; the conversation is rebuilt from the checkpoint on resume."
        )
    lines.append("")
    return lines


def _prompt_cell(point: dict[str, Any]) -> str:
    """Reported prompt tokens over the prompt target (clamped target when the window clamp is on)."""
    target = point.get("prompt_target_tokens")
    shown = int(target) if target is not None else int(point["context_tokens"])
    text = f"{_int(_stat(point, 'prompt_tokens'))} / {shown:,}"
    if point.get("clamped"):
        text += " *"
    return text


def _clamp_note(points: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for point in points:
        target = point.get("prompt_target_tokens")
        if target is None:
            continue
        clamped_by = int(point["context_tokens"]) - int(target)
        reserved = point.get("reserved_tokens") or clamped_by
        slack = int(point.get("context_slack_tokens") or 0)
        parts.append(
            f"{format_context_len(point['context_tokens'])}: prompt {int(target):,} tokens"
            f" ({clamped_by:,} below the requested length), {int(reserved):,} reserved for the response"
            + (f" plus {slack} runtime slack" if slack else "")
        )
    return (
        "\\* Clamped to the context window (run.clamp_to_window): "
        + "; ".join(parts)
        + ". The reported prompt tokens are compared with the clamped target, not with the requested"
        " context length."
    )


def _results_table(points: list[dict[str, Any]]) -> list[str]:
    headers = [
        "Context",
        "Prompt tokens",
        "TTFT median (p95) s",
        "Prefill tok/s",
        "Decode tok/s",
        "Decode vs baseline",
        "TTC s",
        "Peak VRAM MB",
        "Peak host RAM MB",
        "Success",
        "Block time",
    ]
    rows: list[list[str]] = []
    for point in points:
        ratio = point.get("decode_ratio_vs_baseline")
        rows.append(
            [
                format_context_len(point["context_tokens"]),
                _prompt_cell(point),
                f"{_num(_stat(point, 'ttft_s'))} ({_num(_stat(point, 'ttft_s', 'p95'))})" if point.get("ok") else "-",
                _num(_stat(point, "prefill_tps"), 0),
                _num(_stat(point, "decode_tps"), 1),
                f"{ratio * 100:.0f}%" if ratio is not None else "-",
                _num(_stat(point, "ttc_s")),
                _num(_stat(point, "vram_peak"), 0),
                _num(_stat(point, "host_used_peak"), 0),
                f"{_pct(point.get('success_rate'))} ({point.get('successful_reps')}/{point.get('planned_reps')})",
                _fmt_duration(point.get("context_total_s")),
            ]
        )
    lines = [f"## Speed results (decode length {points[0]['decode_tokens'] if points else '-'} tokens)", "", _table(headers, rows), ""]
    clamped = [p for p in points if p.get("clamped")]
    if clamped:
        lines.append(_clamp_note(clamped))
        lines.append("")
    return lines


def _timing_section(results: dict[str, Any]) -> list[str]:
    lines = ["## Timing", ""]
    timing = _timing(results)
    total = _total_duration_s(results)
    if total is None:
        lines.append("Timing was not recorded for this run.")
        lines.append("")
        return lines
    sessions = timing.get("sessions")
    text = f"Total benchmark time: **{_fmt_duration(total)}** ({total:.1f} s)"
    if isinstance(sessions, int) and sessions > 1:
        text += (
            f" across {sessions} sessions (this session:"
            f" {_fmt_duration(timing.get('session_duration_s'))})"
        )
    lines.append(text)
    if timing.get("started_at") and timing.get("finished_at"):
        lines.append("")
        lines.append(f"Wall clock: {timing['started_at']} to {timing['finished_at']}.")
    if timing.get("derived"):
        lines.append("")
        lines.append(
            "Note: this total is derived rather than measured by the sweep timer (see Scope); the run"
            " predates the timing fields."
        )
    if timing.get("scope"):
        lines.append("")
        lines.append(f"Scope: {timing['scope']}.")
    lines.append("")
    rows_t = results.get("context_timing") or []
    if rows_t:
        headers = [
            "Context",
            "Block time",
            "Speed phase",
            "NIAH phase",
            "Share of total",
            "Requests",
            "NIAH trials",
            "Source",
        ]
        rows: list[list[str]] = []
        for row in rows_t:
            share = row.get("share_of_total")
            rows.append(
                [
                    format_context_len(row.get("context_tokens")),
                    _fmt_duration(row.get("total_s")),
                    _fmt_duration(row.get("speed_s")) if row.get("speed_s") is not None else "-",
                    _fmt_duration(row.get("niah_s")) if row.get("niah_s") is not None else "-",
                    f"{float(share) * 100:.1f}%" if share is not None else "-",
                    str(row.get("requests", "-")),
                    str(row.get("niah_trials", "-")),
                    "derived" if row.get("derived") else "measured",
                ]
            )
        lines.append(_table(headers, rows))
        lines.append("")
    return lines


def _decode_length_section(results: dict[str, Any]) -> list[str]:
    decode_tokens = (results.get("config") or {}).get("run", {}).get("decode_tokens") or []
    if len(decode_tokens) <= 1:
        return []
    lines = ["## Time to completion by response length", ""]
    headers = ["Context"] + [f"Decode {d}: TTC s / decode tok/s / success" for d in decode_tokens]
    rows: list[list[str]] = []
    contexts = sorted({p["context_tokens"] for p in results["points"]})
    for ctx in contexts:
        row = [format_context_len(ctx)]
        for decode in decode_tokens:
            point = next(
                (p for p in results["points"] if p["context_tokens"] == ctx and p["decode_tokens"] == decode),
                None,
            )
            if point and point.get("ok"):
                row.append(
                    f"{_num(_stat(point, 'ttc_s'))} / {_num(_stat(point, 'decode_tps'), 1)} / {_pct(point.get('success_rate'))}"
                )
            else:
                row.append("-")
        rows.append(row)
    lines.append(_table(headers, rows))
    lines.append("")
    return lines


def _retention_section(results: dict[str, Any]) -> list[str]:
    backend = results.get("backend") or {}
    limit = backend.get("context_limit")
    lines = ["## Context retention and truncation checks", ""]
    headers = ["Context", "Reported prompt tokens", "Max |error|", "Within +/-1", "Truncated", "Status", "Backend limit"]
    rows: list[list[str]] = []
    for point in _primary_points(results):
        max_err = point.get("prompt_len_max_abs_error")
        within = point.get("prompt_len_within_1")
        total = point.get("runs_with_prompt_len")
        limit_text = "-"
        if limit:
            effective = int(point.get("prompt_target_tokens") or point["context_tokens"])
            limit_text = "exceeds" if effective > limit else "within"
        rows.append(
            [
                format_context_len(point["context_tokens"]),
                _int(_stat(point, "prompt_tokens")),
                _int(max_err) if max_err is not None else "-",
                f"{within}/{total}" if total else "-",
                "yes" if point.get("truncated_any") else "no",
                point.get("status", "-"),
                limit_text,
            ]
        )
    lines.append(_table(headers, rows))
    lines.append("")
    lines.append(
        "A reported prompt token count below the target means the runtime silently truncated the prompt."
        " Retention is additionally evidenced by the NIAH results below: retrieval accuracy at 100% depth"
        " (needle at the very end of the prompt) shows whether the far end of the window is still attended."
        " RoPE/YaRN extrapolation is not exposed by these runtimes; set `backend.native_context` and"
        " `backend.rope_scaling` in the config to document what the server was launched with."
    )
    lines.append("")
    return lines


def _failure_section(results: dict[str, Any]) -> list[str]:
    lines = ["## Failures and error classification", ""]
    rows: list[list[str]] = []
    for point in results["points"]:
        if point["status"] in ("ok",):
            continue
        rows.append(
            [
                format_context_len(point["context_tokens"]),
                str(point["decode_tokens"]),
                point["status"],
                ", ".join(f"{k} x{v}" for k, v in point.get("error_classes", {}).items()) or "-",
                str(point.get("successful_reps", 0)) + "/" + str(point.get("planned_reps", 0)),
            ]
        )
    if not rows:
        lines.append("No failed measurement points.")
    else:
        lines.append(_table(["Context", "Decode", "Status", "Error classes", "Success"], rows))
    lines.append("")
    return lines


def _niah_section(results: dict[str, Any]) -> list[str]:
    niah = results.get("niah") or {}
    lines = ["## Needle-in-a-haystack (NIAH)", ""]
    if not niah.get("enabled"):
        lines.append("NIAH was disabled for this run (set `niah.enabled: true` or use `--niah-only`).")
        lines.append("")
        return lines
    trials = niah.get("trials") or []
    if not trials:
        lines.append("NIAH was enabled but no trials were recorded.")
        lines.append("")
        return lines
    overall = niah.get("overall") or {}
    lines.append(
        f"Passphrase per run: `{niah.get('passphrase')}`. A trial passes when the passphrase appears"
        f" (case-insensitive) in the model's answer. {niah.get('repetitions')} trial(s) per"
        f" (context x position); positions are depth fractions of the haystack (0% = start, 100% = end,"
        f" immediately before the question)."
    )
    lines.append("")
    lines.append(f"Overall accuracy: **{_pct(overall.get('accuracy'))}** ({overall.get('passed')}/{overall.get('scored')} scored trials).")
    lines.append("")
    by_context = niah.get("by_context") or []
    if by_context:
        rows = [
            [
                format_context_len(row["context_tokens"]),
                f"{_pct(row.get('accuracy'))}",
                f"{row.get('passed', 0)}/{row.get('scored', 0)}",
            ]
            for row in by_context
        ]
        lines.append(_table(["Context", "NIAH accuracy", "Passed/scored"], rows))
        lines.append("")
    by_position = niah.get("by_position") or []
    if by_position:
        contexts = sorted({int(r["context_tokens"]) for r in by_position})
        positions = sorted({float(r["position"]) for r in by_position})
        header = ["Depth"] + [format_context_len(c) for c in contexts]
        rows = []
        for pos in positions:
            row = [f"{pos * 100:.0f}%"]
            for ctx in contexts:
                match = next(
                    (r for r in by_position if int(r["context_tokens"]) == ctx and float(r["position"]) == pos),
                    None,
                )
                row.append(_pct(match.get("accuracy")) if match else "-")
            rows.append(row)
        lines.append(_table(header, rows))
        lines.append("")
    return lines


def _kv_section(results: dict[str, Any]) -> list[str]:
    backend = results.get("backend") or {}
    kv = backend.get("kv_bytes_per_token")
    lines = ["## KV cache estimate", ""]
    if not kv:
        lines.append(
            f"KV bytes per token: not available - {backend.get('kv_estimate_source') or 'runtime did not report model parameters'}."
        )
        lines.append("")
        return lines
    lines.append(f"Estimated KV cache size at {kv} bytes/token ({backend.get('kv_estimate_source')}), assuming no sliding-window or MLA compression:")
    lines.append("")
    rows = []
    for ctx in sorted({p["context_tokens"] for p in _primary_points(results)}):
        total_mb = ctx * float(kv) / 1e6
        rows.append([format_context_len(ctx), f"{total_mb:,.1f} MB"])
    lines.append(_table(["Context", "Estimated KV cache"], rows))
    lines.append("")
    return lines


def _warm_section(results: dict[str, Any]) -> list[str]:
    warm = results.get("warm") or {}
    if not warm.get("enabled"):
        return []
    rows = warm.get("rows") or []
    lines = ["## Warm cache (prompt-cache reuse)", ""]
    if not rows:
        lines.append("Warm-cache mode recorded no requests.")
        lines.append("")
        return lines
    lines.append(
        "One cold request per context (unique salt), then identical warm request(s) with the same"
        " prompt. Cached tokens are what the backend reports as served from its prompt cache."
    )
    lines.append("")
    table_rows: list[list[str]] = []
    for row in rows:
        cold, warm_row = row.get("cold") or {}, row.get("warm") or {}
        name = format_context_len(row["context_tokens"])
        target = row.get("prompt_target_tokens")
        if row.get("clamped") and target is not None:
            name += f" ({int(target):,} prompt)"
        table_rows.append(
            [
                name,
                _num(cold.get("ttft_s")),
                _num(warm_row.get("ttft_s")),
                f"{row['ttft_speedup']:.2f}x" if row.get("ttft_speedup") else "-",
                _int(warm_row.get("cached_tokens")),
                _int(warm_row.get("evaluated_tokens")),
                _num(warm_row.get("prefill_tps"), 0),
                _num(warm_row.get("decode_tps"), 1),
                _num(warm_row.get("ttc_s")),
                str(cold.get("error_class") or warm_row.get("error_class") or "-"),
            ]
        )
    lines.append(
        _table(
            [
                "Context",
                "Cold TTFT s",
                "Warm TTFT s",
                "TTFT speedup",
                "Cached tokens",
                "Evaluated tokens",
                "Warm prefill tok/s",
                "Warm decode tok/s",
                "Warm TTC s",
                "Error",
            ],
            table_rows,
        )
    )
    lines.append("")
    return lines


def _multiturn_section(results: dict[str, Any]) -> list[str]:
    mt = results.get("multiturn") or {}
    if not mt.get("enabled"):
        return []
    turns = mt.get("turns") or []
    cfg = mt.get("config") or {}
    lines = ["## Multi-turn conversation", ""]
    if cfg:
        lines.append(
            f"{len(turns)} of {cfg.get('turns', '?')} planned turns measured; start context"
            f" ~{cfg.get('start_tokens')} tokens, +{cfg.get('turn_tokens')} tokens per turn,"
            f" {cfg.get('max_tokens')} decode tokens per turn. Prompt tokens are reported by the"
            " backend (multi-turn lengths are nominal, not exact targets)."
        )
        lines.append("")
    if not turns:
        lines.append("Multi-turn mode recorded no turns.")
        lines.append("")
        return lines
    table_rows: list[list[str]] = []
    for turn in turns:
        table_rows.append(
            [
                str(int(turn.get("turn") or 0) + 1),
                _int(turn.get("prompt_tokens")),
                _int(turn.get("prompt_delta")),
                _num(turn.get("ttft_s")),
                _int(turn.get("cached_tokens")),
                _int(turn.get("evaluated_tokens")),
                _num(turn.get("prefill_tps"), 0),
                _num(turn.get("decode_tps"), 1),
                _num(turn.get("ttc_s")),
                "ok" if turn.get("ok") else f"FAIL ({turn.get('error_class')})",
            ]
        )
    lines.append(
        _table(
            [
                "Turn",
                "Context tokens",
                "+ tokens",
                "TTFT s",
                "Cached",
                "Evaluated",
                "Prefill tok/s",
                "Decode tok/s",
                "TTC s",
                "Status",
            ],
            table_rows,
        )
    )
    lines.append("")
    return lines


def _draft_section(results: dict[str, Any]) -> list[str]:
    """Speculative-decoding acceptance as reported by the backend, when it reports it."""
    rows: list[list[str]] = []
    for point in _primary_points(results):
        rate = _stat(point, "draft_accept_rate")
        if rate is None:
            continue
        rows.append(
            [
                format_context_len(point["context_tokens"]),
                f"{float(rate) * 100:.1f}%",
                _num(_stat(point, "draft_tokens_per_step"), 2),
                _num(_stat(point, "draft_n"), 0),
                _num(_stat(point, "draft_n_accepted"), 0),
            ]
        )
    if not rows:
        return []
    lines = ["## Drafting (speculative decoding)", ""]
    lines.append(
        "Draft acceptance as reported by the backend (`draft_n`, `draft_n_accepted` in its timings)."
        " Accept rate = accepted draft tokens / drafted tokens; tokens per draft step = completion"
        " tokens / draft steps. Medians over the measured repetitions. Only runtimes that report"
        " these counters (llama.cpp-style `timings`) produce values here."
    )
    lines.append("")
    lines.append(
        _table(
            ["Context", "Draft accept rate", "Tokens per draft step", "Drafted tokens", "Accepted tokens"],
            rows,
        )
    )
    lines.append("")
    return lines


def _charts_section(results: dict[str, Any], chart_rel: dict[str, str]) -> list[str]:
    lines = ["## Charts", ""]
    entries = [
        ("ttft", "TTFT vs. context length (log x)"),
        ("decode_tps", "Decode tokens/s vs. context occupancy"),
        ("prefill_tps", "Prefill tokens/s vs. context length"),
        ("vram", "VRAM usage (peak and baseline) vs. context length"),
        ("host_ram", "Host RAM usage vs. context length"),
        ("niah_heatmap", "NIAH accuracy heatmap (position x context length)"),
    ]
    for key, caption in entries:
        rel = chart_rel.get(key)
        if not rel:
            continue
        lines.append(f"### {caption}")
        lines.append("")
        lines.append(f"![{caption}]({rel})")
        lines.append("")
    return lines


def _notes_section(results: dict[str, Any]) -> list[str]:
    lines = ["## Caveats and notes", ""]
    notes: list[str] = []
    for note in results.get("notes") or []:
        notes.append(str(note))
    for point in results["points"]:
        for warning in point.get("warnings") or []:
            if warning not in notes:
                notes.append(str(warning))
    if not notes:
        notes.append("No warnings were recorded.")
    for note in notes:
        lines.append(f"- {note}")
    lines.append("")
    return lines


def _full_stats_section(results: dict[str, Any]) -> list[str]:
    lines = ["## Per-point statistics", ""]
    lines.append(
        "Statistics over the successful measured repetitions of each point"
        " (median, p95 with linear interpolation, sample standard deviation n-1, min, max)."
    )
    lines.append("")
    for point in results.get("points", []):
        lines.append(
            f"### {point['point_id']} - {point.get('context')} prompt / {point.get('decode_tokens')}"
            f" decode tokens - status {point.get('status')}, success"
            f" {point.get('successful_reps')}/{point.get('planned_reps')}"
        )
        lines.append("")
        stats = point.get("stats") or {}
        rows: list[list[str]] = []
        for field in STAT_FIELDS:
            entry = stats.get(field)
            if not entry:
                rows.append([field, "0", "-", "-", "-", "-", "-"])
                continue
            rows.append(
                [
                    field,
                    str(entry.get("n", "-")),
                    _num(entry.get("median"), 4),
                    _num(entry.get("p95"), 4),
                    _num(entry.get("std"), 4),
                    _num(entry.get("min"), 4),
                    _num(entry.get("max"), 4),
                ]
            )
        lines.append(_table(["Metric", "n", "median", "p95", "std", "min", "max"], rows))
        lines.append("")
    return lines


def _all_runs_section(results: dict[str, Any]) -> list[str]:
    lines = ["## All runs (warm-up and measured)", ""]
    rows: list[list[str]] = []
    for point in results.get("points", []):
        for run in list(point.get("warmup_runs") or []) + list(point.get("runs") or []):
            rows.append(
                [
                    str(run.get("sequence", "-")),
                    format_context_len(run.get("context_tokens")),
                    str(run.get("phase", "-")),
                    str(run.get("rep", "-")),
                    "ok" if run.get("ok") else f"FAIL ({run.get('error_class')})",
                    _int(run.get("prompt_tokens")),
                    _int(run.get("prompt_len_error")),
                    _int(run.get("completion_tokens")),
                    str(run.get("finish_reason") or "-"),
                    str(run.get("retries", 0)),
                    _num(run.get("ttft_s"), 3),
                    _num(run.get("prefill_tps"), 1),
                    _num(run.get("decode_tps"), 1),
                    _num(run.get("ttc_s"), 3),
                    _num(run.get("vram_peak"), 0),
                    _num(run.get("gpu_power_mean"), 1),
                    str(run.get("samples", "-")),
                    ("; ".join(str(n) for n in (run.get("notes") or [])) or "-")[:90],
                ]
            )
    if not rows:
        lines.append("No runs were recorded.")
        lines.append("")
        return lines
    rows.sort(key=lambda r: int(r[0]) if str(r[0]).isdigit() else 0)
    lines.append(
        _table(
            [
                "Seq",
                "Context",
                "Phase",
                "Rep",
                "Result",
                "Prompt tok",
                "Err",
                "Completion",
                "Finish",
                "Retries",
                "TTFT s",
                "Prefill t/s",
                "Decode t/s",
                "TTC s",
                "VRAM MB",
                "GPU W",
                "Samples",
                "Notes",
            ],
            rows,
        )
    )
    lines.append("")
    return lines


def _niah_trials_section(results: dict[str, Any]) -> list[str]:
    trials = (results.get("niah") or {}).get("trials") or []
    lines = ["## NIAH trials", ""]
    if not trials:
        lines.append("No NIAH trials were recorded.")
        lines.append("")
        return lines
    rows: list[list[str]] = []
    for trial in trials:
        position = trial.get("position")
        depth = trial.get("needle_depth_actual")
        passed = trial.get("passed")
        rows.append(
            [
                format_context_len(trial.get("context_tokens")),
                _pct(position) if position is not None else "-",
                _pct(depth) if depth is not None else "-",
                "-" if passed is None else ("pass" if passed else "FAIL"),
                _int(trial.get("prompt_tokens")),
                _int(trial.get("completion_tokens")),
                _num(trial.get("ttft_s"), 2),
                _num(trial.get("ttc_s"), 2),
                str(trial.get("error_class") or "-"),
                str(trial.get("response") or "-")[:60],
            ]
        )
    lines.append(
        _table(
            [
                "Context",
                "Depth",
                "Actual depth",
                "Result",
                "Prompt tok",
                "Completion",
                "TTFT s",
                "TTC s",
                "Error",
                "Answer",
            ],
            rows,
        )
    )
    lines.append("")
    return lines


def _calibration_section(results: dict[str, Any]) -> list[str]:
    method = results.get("methodology") or {}
    lines = ["## Calibration and probes", ""]
    lines.append(
        f"- Prompt build method: {method.get('prompt_build_method')}; tokenizer:"
        f" {method.get('tokenizer')}; chat-template delta: {method.get('template_delta_tokens')} tokens"
        f" (consistent across probe sizes: {method.get('template_delta_consistent')})"
    )
    probes = method.get("template_probes") or []
    if probes:
        for probe in probes:
            lines.append(
                f"- Template probe: content tokens {probe.get('content_tokens')}, reported prompt tokens"
                f" {probe.get('reported_prompt_tokens')}, delta {probe.get('delta')}"
            )
    else:
        lines.append("- No template probes were recorded (no tokenizer on the backend).")
    lines.append("")
    return lines


def _config_section(results: dict[str, Any]) -> list[str]:
    return [
        "## Configuration",
        "",
        "```json",
        json.dumps(results.get("config") or {}, indent=2, ensure_ascii=False, default=str),
        "```",
        "",
    ]


def _files_section() -> list[str]:
    return [
        "## Files",
        "",
        "- `results-short.md` - compact results table, key findings and total benchmark time",
        "- `results.md` - the standard report (identical copy: `report.md`)",
        "- `results-full.md` - this file: per-point statistics, every run, every NIAH trial, configuration",
        "- `results.json` - full results document (metadata, timing, points, stats, NIAH, drafting, warm cache, multi-turn, aggregates)",
        "- `runs.csv` - one row per run (warm-up and measured, including failures)",
        "- `summary.csv` - one row per measurement point (medians, success rate)",
        "- `niah.csv` / `niah.json` - NIAH trials and aggregates",
        "- `raw_runs.jsonl` - append-only checkpoint used for resumption",
        "- `charts/*.png` - chart images referenced above",
        "",
    ]


def render_short(results: dict[str, Any]) -> str:
    """Compact results file: header line, one table, findings, total time."""
    meta = results.get("meta") or {}
    backend = results.get("backend") or {}
    points = _primary_points(results)
    niah = results.get("niah") or {}
    overall = niah.get("overall") or {}
    total = _total_duration_s(results)
    lines: list[str] = []
    lines.append(f"# Results (short) - {meta.get('name', 'run')}")
    lines.append("")
    lines.append(
        f"Backend `{backend.get('backend', '-')}`, model `{backend.get('model', '-')}`, context limit"
        f" {format_context_len(backend.get('context_limit'))}, {meta.get('updated_at', '-')}."
    )
    lines.append("")
    if results.get("interrupted"):
        status = "interrupted, partial results"
    elif results.get("complete"):
        status = "complete"
    else:
        status = "completed with failed points"
    time_text = f"{_fmt_duration(total)} ({total:.1f} s)" if total is not None else "not recorded"
    lines.append(f"Total benchmark time: **{time_text}**. Run status: {status}.")
    lines.append("")
    if overall.get("scored"):
        lines.append(
            f"NIAH: {_pct(overall.get('accuracy'))} ({overall.get('passed')}/{overall.get('scored')} trials)."
        )
        lines.append("")
    lines += _warm_section(results)
    lines += _multiturn_section(results)
    headers = ["Context", "TTFT s", "Prefill tok/s", "Decode tok/s", "Decode vs base", "TTC s", "Block time", "NIAH"]
    niah_by_ctx = {
        int(row["context_tokens"]): row for row in (niah.get("by_context") or []) if row.get("context_tokens") is not None
    }
    rows: list[list[str]] = []
    for point in points:
        ctx = int(point["context_tokens"])
        niah_row = niah_by_ctx.get(ctx)
        niah_text = (
            _pct(niah_row.get("accuracy"))
            if niah_row and niah_row.get("accuracy") is not None
            else "-"
        )
        if point.get("ok"):
            ratio = point.get("decode_ratio_vs_baseline")
            rows.append(
                [
                    format_context_len(ctx),
                    _num(_stat(point, "ttft_s")),
                    _num(_stat(point, "prefill_tps"), 0),
                    _num(_stat(point, "decode_tps"), 1),
                    f"{ratio * 100:.0f}%" if ratio is not None else "-",
                    _num(_stat(point, "ttc_s")),
                    _fmt_duration(point.get("context_total_s")),
                    niah_text,
                ]
            )
        else:
            errors = ", ".join(f"{k} x{v}" for k, v in (point.get("error_classes") or {}).items()) or "failed"
            rows.append(
                [
                    format_context_len(ctx),
                    "-",
                    "-",
                    "-",
                    "-",
                    "-",
                    _fmt_duration(point.get("context_total_s")),
                    f"failed: {errors}",
                ]
            )
    lines.append(_table(headers, rows))
    lines.append("")
    lines.append("## Key findings")
    lines.append("")
    for finding in _key_findings(results)[:6]:
        lines.append(f"- {finding}")
    lines.append("")
    lines.append(
        "More detail: `results.md` (standard report with charts, methodology and system profile),"
        " `results-full.md` (per-point statistics, all runs, all NIAH trials, configuration)."
    )
    lines.append("")
    return "\n".join(lines)


def render_markdown(results: dict[str, Any], chart_rel: dict[str, str] | None = None) -> str:
    """Render the standard Markdown report."""
    chart_rel = chart_rel or {}
    meta = results.get("meta") or {}
    backend = results.get("backend") or {}
    total = _total_duration_s(results)
    lines: list[str] = []
    lines.append(f"# Context-window benchmark report - {meta.get('name', 'run')}")
    lines.append("")
    lines.append(
        f"Generated {meta.get('updated_at', '-')} | backend `{backend.get('backend', '-')}` |"
        f" model `{backend.get('model', '-')}` | {len(results.get('points', []))} measured points"
        + (f" | total benchmark time {_fmt_duration(total)}" if total is not None else "")
        + (" | **interrupted (partial results)**" if results.get("interrupted") else "")
    )
    lines.append("")
    lines.append("## Key findings")
    lines.append("")
    for finding in _key_findings(results):
        lines.append(f"- {finding}")
    lines.append("")
    lines += _system_section(results)
    lines += _backend_section(results)
    lines += _methodology_section(results)
    lines += _timing_section(results)
    primary_points = _primary_points(results)
    if primary_points:
        lines += _results_table(primary_points)
    lines += _warm_section(results)
    lines += _multiturn_section(results)
    lines += _draft_section(results)
    lines += _decode_length_section(results)
    lines += _retention_section(results)
    lines += _failure_section(results)
    lines += _niah_section(results)
    lines += _kv_section(results)
    lines += _charts_section(results, chart_rel)
    lines += _notes_section(results)
    lines += _files_section()
    return "\n".join(lines)


def render_full(results: dict[str, Any], chart_rel: dict[str, str] | None = None) -> str:
    """Render the full report: everything in the standard report plus per-run detail."""
    chart_rel = chart_rel or {}
    meta = results.get("meta") or {}
    backend = results.get("backend") or {}
    total = _total_duration_s(results)
    lines: list[str] = []
    lines.append(f"# Context-window benchmark - full results - {meta.get('name', 'run')}")
    lines.append("")
    lines.append(
        f"Generated {meta.get('updated_at', '-')} | backend `{backend.get('backend', '-')}` |"
        f" model `{backend.get('model', '-')}` | {len(results.get('points', []))} measured points"
        + (f" | total benchmark time {_fmt_duration(total)}" if total is not None else "")
        + (" | **interrupted (partial results)**" if results.get("interrupted") else "")
    )
    lines.append("")
    lines.append("## Key findings")
    lines.append("")
    for finding in _key_findings(results):
        lines.append(f"- {finding}")
    lines.append("")
    lines += _timing_section(results)
    lines += _system_section(results)
    lines += _backend_section(results)
    lines += _methodology_section(results)
    primary_points = _primary_points(results)
    if primary_points:
        lines += _results_table(primary_points)
    lines += _warm_section(results)
    lines += _multiturn_section(results)
    lines += _draft_section(results)
    lines += _decode_length_section(results)
    lines += _full_stats_section(results)
    lines += _retention_section(results)
    lines += _failure_section(results)
    lines += _all_runs_section(results)
    lines += _niah_section(results)
    lines += _niah_trials_section(results)
    lines += _kv_section(results)
    lines += _calibration_section(results)
    lines += _charts_section(results, chart_rel)
    lines += _config_section(results)
    lines += _notes_section(results)
    lines += _files_section()
    return "\n".join(lines)


def write_report(results: dict[str, Any], run_dir: Path, charts_dir: Path | None = None) -> Path:
    """Generate charts and the three Markdown files (short, standard, full) for a run."""
    from .charts import generate_charts

    run_dir = Path(run_dir)
    charts_dir = Path(charts_dir) if charts_dir else run_dir / "charts"
    chart_paths = generate_charts(results, charts_dir)
    chart_rel = {}
    for key, path in chart_paths.items():
        try:
            chart_rel[key] = str(Path(path).relative_to(run_dir))
        except ValueError:
            chart_rel[key] = str(path)
    standard = render_markdown(results, chart_rel)
    (run_dir / "results-short.md").write_text(render_short(results), encoding="utf-8")
    (run_dir / "results.md").write_text(standard, encoding="utf-8")
    (run_dir / "results-full.md").write_text(render_full(results, chart_rel), encoding="utf-8")
    (run_dir / "report.md").write_text(standard, encoding="utf-8")  # legacy alias
    return run_dir / "results.md"
