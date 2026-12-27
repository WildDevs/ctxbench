"""Matplotlib chart generation for reports (PNG files, referenced from Markdown)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # headless rendering
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ..config.schema import format_context_len  # noqa: E402

log = logging.getLogger("ctxbench.charts")

PALETTE = ["#2563eb", "#dc2626", "#059669", "#d97706", "#7c3aed", "#0891b2", "#db2777", "#65a30d"]
GRID = {"alpha": 0.3, "linestyle": "--", "linewidth": 0.6}


def _primary_decode(results: dict[str, Any]) -> int:
    decode_tokens = (results.get("config") or {}).get("run", {}).get("decode_tokens") or [128]
    return int(decode_tokens[0])


def _primary_points(results: dict[str, Any]) -> list[dict[str, Any]]:
    primary = _primary_decode(results)
    points = [p for p in results.get("points", []) if p.get("decode_tokens") == primary]
    return sorted(points, key=lambda p: p["context_tokens"])


def _series(points: list[dict[str, Any]], field: str) -> tuple[list[int], list[float], list[float]]:
    """Return (contexts, medians, half-range) for okay points with data."""
    xs: list[int] = []
    ys: list[float] = []
    errs_lo: list[float] = []
    errs_hi: list[float] = []
    for point in points:
        stats = (point.get("stats") or {}).get(field)
        if not point.get("ok") or not stats or stats.get("median") is None:
            continue
        xs.append(int(point["context_tokens"]))
        ys.append(float(stats["median"]))
        errs_lo.append(max(0.0, float(stats["median"]) - float(stats.get("min", stats["median"]))))
        errs_hi.append(max(0.0, float(stats.get("max", stats["median"])) - float(stats["median"])))
    return xs, ys, [errs_lo, errs_hi]  # type: ignore[list-item]


def _placeholder(path: Path, title: str, message: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 2.6))
    ax.axis("off")
    ax.set_title(title, fontsize=11)
    ax.text(0.5, 0.5, message, ha="center", va="center", fontsize=10, color="#555555", wrap=True)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _line_chart(
    path: Path,
    title: str,
    ylabel: str,
    points: list[dict[str, Any]],
    field: str,
    *,
    baseline_field: str | None = None,
    baseline_label: str | None = None,
    empty_message: str = "No successful measurements",
) -> None:
    xs, ys, err = _series(points, field)
    if not xs:
        _placeholder(path, title, empty_message)
        return
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.errorbar(
        xs,
        ys,
        yerr=err,
        marker="o",
        markersize=5,
        linewidth=1.6,
        capsize=3,
        color=PALETTE[0],
        ecolor=PALETTE[0],
        elinewidth=0.9,
        label="median (min-max range)",
    )
    if baseline_field:
        bxs, bys, _ = _series(points, baseline_field)
        if bxs:
            ax.plot(
                bxs,
                bys,
                linestyle="--",
                marker="s",
                markersize=3.5,
                linewidth=1.2,
                color="#64748b",
                label=baseline_label or baseline_field,
            )
    ax.set_xscale("log", base=2)
    all_ctx = sorted({p["context_tokens"] for p in points}) or xs
    ticks = [c for c in all_ctx if c in xs or True]
    ax.set_xticks(ticks)
    ax.set_xticklabels([format_context_len(c) for c in ticks], rotation=0)
    ax.set_xlabel("Prompt length (tokens, log scale)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, which="major", **GRID)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def chart_ttft(results: dict[str, Any], path: Path) -> None:
    _line_chart(
        path,
        "Time to first token vs. context length",
        "TTFT (s, median; error bars = min-max)",
        _primary_points(results),
        "ttft_s",
        empty_message="No successful measurements: TTFT chart unavailable",
    )


def chart_decode_tps(results: dict[str, Any], path: Path) -> None:
    _line_chart(
        path,
        "Decode throughput vs. context occupancy",
        "Decode throughput (tokens/s, median)",
        _primary_points(results),
        "decode_tps",
        empty_message="No successful measurements: decode throughput chart unavailable",
    )


def chart_prefill_tps(results: dict[str, Any], path: Path) -> None:
    _line_chart(
        path,
        "Prefill throughput vs. context length",
        "Prefill throughput (tokens/s, median)",
        _primary_points(results),
        "prefill_tps",
        empty_message="No successful measurements: prefill throughput chart unavailable",
    )


def chart_vram(results: dict[str, Any], path: Path) -> None:
    _line_chart(
        path,
        "GPU memory usage vs. context length",
        "VRAM (MB, median; error bars = min-max)",
        _primary_points(results),
        "vram_peak",
        baseline_field="vram_baseline",
        baseline_label="baseline before request (median)",
        empty_message="No GPU memory samples: VRAM chart unavailable (no GPU monitor)",
    )


def chart_host_ram(results: dict[str, Any], path: Path) -> None:
    _line_chart(
        path,
        "Host memory usage vs. context length",
        "Host RAM used (MB, median)",
        _primary_points(results),
        "host_used_peak",
        baseline_field="host_used_baseline",
        baseline_label="baseline before request (median)",
        empty_message="No host memory samples",
    )


def chart_niah_heatmap(results: dict[str, Any], path: Path) -> None:
    niah = results.get("niah") or {}
    by_position = niah.get("by_position") or []
    title = "NIAH accuracy: needle position x context length"
    if not by_position:
        _placeholder(
            path,
            title,
            "NIAH was not run (enable niah.enabled or use --niah-only)",
        )
        return
    contexts = sorted({int(row["context_tokens"]) for row in by_position})
    positions = sorted({float(row["position"]) for row in by_position})
    grid = np.full((len(positions), len(contexts)), np.nan, dtype=float)
    notes: dict[tuple[int, int], str] = {}
    for row in by_position:
        y = positions.index(float(row["position"]))
        x = contexts.index(int(row["context_tokens"]))
        accuracy = row.get("accuracy")
        if accuracy is not None:
            grid[y, x] = float(accuracy)
            notes[(y, x)] = f"{float(accuracy) * 100:.0f}% (n={row.get('scored', 0)})"
        else:
            notes[(y, x)] = f"n/a (n={row.get('scored', 0)})"

    fig, ax = plt.subplots(figsize=(max(6.0, 1.1 * len(contexts) + 2.4), max(3.2, 0.8 * len(positions) + 1.6)))
    if np.all(np.isnan(grid)):
        _placeholder(path, title, "NIAH trials failed or were not scored")
        return
    im = ax.imshow(grid, cmap="RdYlGn", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(contexts)))
    ax.set_xticklabels([format_context_len(c) for c in contexts])
    ax.set_yticks(range(len(positions)))
    ax.set_yticklabels([f"{p * 100:.0f}%" for p in positions])
    ax.set_xlabel("Prompt length (tokens)")
    ax.set_ylabel("Needle position (depth in haystack)")
    ax.set_title(title)
    for (y, x), text in notes.items():
        value = grid[y, x]
        color = "black" if (np.isnan(value) or 0.25 < value < 0.85) else "white"
        ax.text(x, y, text, ha="center", va="center", fontsize=8, color=color)
    fig.colorbar(im, ax=ax, label="accuracy")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def generate_charts(results: dict[str, Any], charts_dir: Path) -> dict[str, Path]:
    """Render all report charts into ``charts_dir`` and return their paths."""
    charts_dir = Path(charts_dir)
    charts_dir.mkdir(parents=True, exist_ok=True)
    chart_paths = {
        "ttft": charts_dir / "ttft.png",
        "decode_tps": charts_dir / "decode_tps.png",
        "prefill_tps": charts_dir / "prefill_tps.png",
        "vram": charts_dir / "vram.png",
        "host_ram": charts_dir / "host_ram.png",
        "niah_heatmap": charts_dir / "niah_heatmap.png",
    }
    try:
        chart_ttft(results, chart_paths["ttft"])
        chart_decode_tps(results, chart_paths["decode_tps"])
        chart_prefill_tps(results, chart_paths["prefill_tps"])
        chart_vram(results, chart_paths["vram"])
        chart_host_ram(results, chart_paths["host_ram"])
        chart_niah_heatmap(results, chart_paths["niah_heatmap"])
    except Exception as exc:  # noqa: BLE001 - a broken chart must not kill the report
        log.warning("Chart generation error: %s", exc)
    return chart_paths
