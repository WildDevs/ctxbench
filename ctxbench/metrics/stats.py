"""Statistical aggregation helpers for repeated measurements."""

from __future__ import annotations

import math
import statistics
from typing import Any, Iterable, Sequence

import numpy as np

SUMMARY_FIELDS: tuple[str, ...] = ("n", "median", "mean", "p95", "std", "min", "max")


def _clean(values: Iterable[Any]) -> list[float]:
    result: list[float] = []
    for value in values:
        if value is None:
            continue
        if isinstance(value, bool):
            continue
        number = float(value)
        if math.isnan(number) or math.isinf(number):
            continue
        result.append(number)
    return result


def summarize(values: Sequence[float | None] | Iterable[float | None]) -> dict[str, float | int] | None:
    """Summarize repeated measurements.

    Returns ``None`` when no numeric value is present. Otherwise returns
    ``n``, ``median``, ``mean``, ``p95`` (linear interpolation, numpy
    ``method="linear"``), ``std`` (sample standard deviation, ``ddof=1``; 0 for
    a single sample), ``min`` and ``max``. All numbers are rounded to 6
    decimals for stable JSON output.
    """
    vals = _clean(values)
    n = len(vals)
    if n == 0:
        return None
    if n == 1:
        only = round(vals[0], 6)
        return {
            "n": 1,
            "median": only,
            "mean": only,
            "p95": only,
            "std": 0.0,
            "min": only,
            "max": only,
        }
    array = np.asarray(vals, dtype=float)
    return {
        "n": n,
        "median": round(float(statistics.median(vals)), 6),
        "mean": round(float(statistics.fmean(vals)), 6),
        "p95": round(float(np.percentile(array, 95, method="linear")), 6),
        "std": round(float(statistics.stdev(vals)), 6),
        "min": round(float(min(vals)), 6),
        "max": round(float(max(vals)), 6),
    }


def summarize_fields(
    records: Sequence[dict[str, Any]], fields: Sequence[str], *, predicate=None
) -> dict[str, dict[str, float | int] | None]:
    """Summarize each field across records (optionally filtered by predicate)."""
    selected = [r for r in records if predicate is None or predicate(r)]
    return {name: summarize([r.get(name) for r in selected]) for name in fields}


def trimmed_median(values: Sequence[float]) -> float | None:
    """Median helper kept for callers that only need the point estimate."""
    vals = _clean(values)
    if not vals:
        return None
    return round(float(statistics.median(vals)), 6)


def percentile_cached(values: Sequence[float], q: float) -> float:
    """Percentile using linear interpolation, matching :func:`summarize`."""
    return float(np.percentile(np.asarray(values, dtype=float), q, method="linear"))
