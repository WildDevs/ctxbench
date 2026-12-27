"""Unit tests for statistical aggregation."""

from __future__ import annotations

import math

import numpy as np
import pytest

from ctxbench.metrics.stats import summarize, summarize_fields


def test_summarize_basic_values():
    summary = summarize([1.0, 2.0, 3.0, 4.0, 5.0])
    assert summary is not None
    assert summary["n"] == 5
    assert summary["median"] == 3.0
    assert summary["mean"] == 3.0
    assert summary["min"] == 1.0
    assert summary["max"] == 5.0
    assert summary["std"] == pytest.approx(math.sqrt(2.5), rel=1e-5)
    assert summary["p95"] == pytest.approx(float(np.percentile([1, 2, 3, 4, 5], 95, method="linear")), rel=1e-6)
    assert set(summary) == {"n", "median", "mean", "p95", "std", "min", "max"}


def test_summarize_ignores_none_and_nan():
    summary = summarize([2.0, None, float("nan"), 4.0, None, float("inf")])
    assert summary is not None
    assert summary["n"] == 2
    assert summary["median"] == 3.0
    assert summary["p95"] == pytest.approx(float(np.percentile([2.0, 4.0], 95, method="linear")))


def test_summarize_single_value():
    summary = summarize([7.5])
    assert summary == {"n": 1, "median": 7.5, "mean": 7.5, "p95": 7.5, "std": 0.0, "min": 7.5, "max": 7.5}


def test_summarize_empty():
    assert summarize([]) is None
    assert summarize([None, None]) is None


def test_summarize_is_sorted_independent():
    a = summarize([3.0, 1.0, 2.0])
    b = summarize([1.0, 2.0, 3.0])
    assert a == b


def test_summarize_p95_interpolation():
    values = [float(v) for v in range(1, 21)]  # 1..20
    summary = summarize(values)
    expected = float(np.percentile(values, 95, method="linear"))
    assert summary is not None
    assert summary["p95"] == pytest.approx(expected, rel=1e-6)


def test_summarize_fields_filters_records():
    records = [
        {"ok": True, "ttft": 1.0},
        {"ok": True, "ttft": 3.0},
        {"ok": False, "ttft": None},
        {"ok": False, "ttft": 999.0},
    ]
    result = summarize_fields(records, ["ttft"], predicate=lambda r: r["ok"])
    assert result["ttft"]["n"] == 2
    assert result["ttft"]["median"] == 2.0
