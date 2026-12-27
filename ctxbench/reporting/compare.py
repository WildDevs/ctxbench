"""Side-by-side comparison of two or more result documents."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ..config.schema import format_context_len  # noqa: E402

log = logging.getLogger("ctxbench.compare")

COLORS = ["#2563eb", "#dc2626", "#059669", "#d97706", "#7c3aed", "#0891b2", "#db2777", "#65a30d"]


def load_results(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if path.is_dir():
        path = path / "results.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "points" not in data:
        raise ValueError(f"{path} is not a results document")
    return data


def _primary_decode(results: dict[str, Any]) -> int:
    decode = (results.get("config") or {}).get("run", {}).get("decode_tokens") or [128]
    return int(decode[0])


def _point_series(results: dict[str, Any], field: str) -> dict[int, float]:
    primary = _primary_decode(results)
    series: dict[int, float] = {}
    for point in results.get("points", []):
        if point.get("decode_tokens") != primary or not point.get("ok"):
            continue
        stats = (point.get("stats") or {}).get(field) or {}
        if stats.get("median") is not None:
            series[int(point["context_tokens"])] = float(stats["median"])
    return series


def _label(results: dict[str, Any], fallback: str) -> str:
    backend = results.get("backend") or {}
    name = (results.get("meta") or {}).get("name")
    parts = [str(backend.get("model") or "")]
    if backend.get("backend"):
        parts.append(f"[{backend.get('backend')}]")
    label = " ".join(p for p in parts if p).strip()
    return label or name or fallback


def _overlay_chart(
    path: Path,
    title: str,
    ylabel: str,
    series_list: list[tuple[str, dict[int, float]]],
    *,
    log_x: bool = True,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.6))
    any_data = False
    for idx, (label, series) in enumerate(series_list):
        if not series:
            continue
        any_data = True
        xs = sorted(series)
        ys = [series[x] for x in xs]
        ax.plot(
            xs,
            ys,
            marker="o",
            markersize=5,
            linewidth=1.6,
            color=COLORS[idx % len(COLORS)],
            label=label,
        )
    if not any_data:
        ax.axis("off")
        ax.set_title(title)
        ax.text(0.5, 0.5, "No comparable data", ha="center", va="center", color="#555555")
        fig.tight_layout()
        fig.savefig(path, dpi=130)
        plt.close(fig)
        return
    if log_x:
        ax.set_xscale("log", base=2)
    all_ctx = sorted({ctx for _, s in series_list for ctx in s})
    ax.set_xticks(all_ctx)
    ax.set_xticklabels([format_context_len(c) for c in all_ctx])
    ax.set_xlabel("Prompt length (tokens)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3, linestyle="--", linewidth=0.6)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _table_for(metric_label: str, results_list: list[dict[str, Any]], labels: list[str], field: str, digits: int = 2) -> list[str]:
    contexts = sorted({p["context_tokens"] for r in results_list for p in r.get("points", [])})
    header = ["Context"] + labels
    rows: list[list[str]] = []
    series = [_point_series(r, field) for r in results_list]
    has_data = False
    for ctx in contexts:
        row = [format_context_len(ctx)]
        for s in series:
            value = s.get(ctx)
            if value is not None:
                has_data = True
                row.append(f"{value:,.{digits}f}")
            else:
                row.append("-")
        rows.append(row)
    if not has_data:
        return [f"### {metric_label}", "", "No comparable data.", ""]
    lines = [f"### {metric_label}", ""]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "|".join(["---"] * len(header)) + "|")
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")
    return lines


def _niah_table(results_list: list[dict[str, Any]], labels: list[str]) -> list[str]:
    contexts = sorted(
        {
            int(row["context_tokens"])
            for r in results_list
            for row in ((r.get("niah") or {}).get("by_context") or [])
        }
    )
    if not contexts:
        return []
    lines = ["### NIAH accuracy by context", "", "| Context | " + " | ".join(labels) + " |", "|" + "|".join(["---"] * (len(labels) + 1)) + "|"]
    for ctx in contexts:
        cells = []
        for r in results_list:
            row = next(
                (
                    x
                    for x in ((r.get("niah") or {}).get("by_context") or [])
                    if int(x["context_tokens"]) == ctx
                ),
                None,
            )
            acc = row.get("accuracy") if row else None
            cells.append(f"{acc * 100:.0f}%" if acc is not None else "-")
        lines.append(f"| {format_context_len(ctx)} | " + " | ".join(cells) + " |")
    lines.append("")
    return lines


def build_comparison(
    result_paths: list[str | Path],
    *,
    labels: list[str] | None = None,
    out_dir: str | Path = "results/compare",
) -> dict[str, Any]:
    """Compare result documents and write ``compare.md``, charts and ``compare.json``."""
    if len(result_paths) < 2:
        raise ValueError("Comparison needs at least two result documents")
    results_list = [load_results(p) for p in result_paths]
    if labels:
        if len(labels) != len(result_paths):
            raise ValueError("Number of --labels must match the number of result documents")
        cmp_labels = list(labels)
    else:
        cmp_labels = [_label(r, Path(p).parent.name) for r, p in zip(results_list, result_paths)]

    out_dir = Path(out_dir)
    charts_dir = out_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    out_label = [f"{label} ({p})" for label, p in zip(cmp_labels, result_paths)]
    series = {
        "ttft_s": ("TTFT (s)", [_point_series(r, "ttft_s") for r in results_list]),
        "decode_tps": ("decode tok/s", [_point_series(r, "decode_tps") for r in results_list]),
        "prefill_tps": ("prefill tok/s", [_point_series(r, "prefill_tps") for r in results_list]),
        "vram_peak": ("peak VRAM (MB)", [_point_series(r, "vram_peak") for r in results_list]),
        "ttc_s": ("TTC (s)", [_point_series(r, "ttc_s") for r in results_list]),
    }
    chart_files: dict[str, str] = {}
    for key, (ylabel, per_run) in series.items():
        path = charts_dir / f"compare_{key}.png"
        _overlay_chart(
            path,
            f"{ylabel} vs. context length",
            ylabel,
            list(zip(cmp_labels, per_run)),
        )
        chart_files[key] = f"charts/{path.name}"

    # NIAH accuracy vs context chart
    niah_series = []
    for r, label in zip(results_list, cmp_labels):
        by_context = (r.get("niah") or {}).get("by_context") or []
        niah_series.append((label, {int(row["context_tokens"]): float(row["accuracy"]) for row in by_context if row.get("accuracy") is not None}))
    niah_chart = charts_dir / "compare_niah.png"
    _overlay_chart(niah_chart, "NIAH accuracy vs. context length", "accuracy", niah_series)
    if any(s for _, s in niah_series):
        chart_files["niah"] = f"charts/{niah_chart.name}"

    lines: list[str] = ["# Benchmark comparison", ""]
    lines.append("Compared runs:")
    lines.append("")
    for label, path, r in zip(cmp_labels, result_paths, results_list):
        backend = r.get("backend") or {}
        lines.append(
            f"- **{label}** - `{path}`: backend `{backend.get('backend', '-')}`, model `{backend.get('model', '-')}`,"
            f" context limit {format_context_len(backend.get('context_limit'))}"
        )
    lines.append("")
    lines += _table_for("TTFT median (s)", results_list, cmp_labels, "ttft_s")
    lines += _table_for("Decode throughput median (tokens/s)", results_list, cmp_labels, "decode_tps", digits=1)
    lines += _table_for("Prefill throughput median (tokens/s)", results_list, cmp_labels, "prefill_tps", digits=0)
    lines += _table_for("Peak VRAM median (MB)", results_list, cmp_labels, "vram_peak", digits=0)
    lines += _table_for("Time to completion median (s)", results_list, cmp_labels, "ttc_s")
    lines += _niah_table(results_list, cmp_labels)
    lines.append("## Charts")
    lines.append("")
    for key, caption in (
        ("ttft_s", "TTFT vs. context"),
        ("decode_tps", "Decode tokens/s vs. context"),
        ("prefill_tps", "Prefill tokens/s vs. context"),
        ("vram_peak", "Peak VRAM vs. context"),
        ("ttc_s", "Time to completion vs. context"),
        ("niah", "NIAH accuracy vs. context"),
    ):
        rel = chart_files.get(key)
        if rel:
            lines.append(f"### {caption}")
            lines.append("")
            lines.append(f"![{caption}]({rel})")
            lines.append("")
    lines.append("## Notes")
    lines.append("")
    for label, r in zip(cmp_labels, results_list):
        for note in r.get("notes") or []:
            lines.append(f"- {label}: {note}")
    lines.append("")

    (out_dir / "compare.md").write_text("\n".join(lines), encoding="utf-8")
    payload = {
        "schema_version": 1,
        "runs": [
            {
                "label": label,
                "path": str(path),
                "backend": (r.get("backend") or {}),
                "meta": r.get("meta") or {},
                "series": {key: _point_series(r, key) for key in ("ttft_s", "decode_tps", "prefill_tps", "vram_peak", "ttc_s")},
                "niah_by_context": (r.get("niah") or {}).get("by_context") or [],
            }
            for label, path, r in zip(cmp_labels, result_paths, results_list)
        ],
    }
    (out_dir / "compare.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return {
        "out_dir": str(out_dir),
        "markdown": str(out_dir / "compare.md"),
        "charts": chart_files,
        "labels": out_label,
    }
