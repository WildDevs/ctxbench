"""Result store: aggregation, checkpoint/resume, CSV export."""

from __future__ import annotations

import csv
import json

import pytest

from ctxbench.errors import ConfigError
from ctxbench.reporting.store import ResultStore
from conftest import mock_config


def _run(
    key: str,
    point_id: str,
    ctx: int,
    *,
    phase: str = "measure",
    rep: int = 0,
    ok: bool = True,
    ttft: float | None = 1.0,
    decode: float | None = 100.0,
    error_class: str | None = None,
    **extra,
) -> dict:
    record = {
        "kind": "run",
        "key": key,
        "phase": phase,
        "rep": rep,
        "point_id": point_id,
        "context_tokens": ctx,
        "decode_tokens": 128,
        "ok": ok,
        "error_class": error_class,
        "error_message": f"{error_class} happened" if error_class else None,
        "ttft_s": ttft if ok else None,
        "prefill_tps": 500.0 if ok else None,
        "decode_tps": decode if ok else None,
        "ttc_s": 2.0 if ok else None,
        "vram_peak": 1000.0 if ok else None,
        "host_used_peak": 5000.0 if ok else None,
        "prompt_tokens": ctx if ok else None,
        "prompt_len_error": 0 if ok else None,
        "completion_tokens": 128 if ok else None,
        "notes": [],
    }
    record.update(extra)
    return record


def test_aggregation_excludes_warmups_and_failed_runs(tmp_path):
    cfg = mock_config(tmp_path, contexts=["1K"], repetitions=2, decode_tokens=[128])
    store = ResultStore(tmp_path / "run", cfg)
    store.add(_run("1K:128:warmup:0", "1024:128", 1024, phase="warmup", ttft=999.0))
    store.add(_run("1K:128:measure:0", "1024:128", 1024, ttft=1.0))
    store.add(_run("1K:128:measure:1", "1024:128", 1024, ttft=3.0))
    results = store.build_results()
    point = results["points"][0]
    assert point["successful_reps"] == 2
    assert point["planned_reps"] == 2
    assert point["success_rate"] == 1.0
    assert point["status"] == "ok"
    assert point["stats"]["ttft_s"]["n"] == 2
    assert point["stats"]["ttft_s"]["median"] == 2.0
    # warm-up is retained in the record but never enters the statistics
    assert len(point["warmup_runs"]) == 1
    assert point["stats"]["ttft_s"]["max"] == 3.0


def test_success_rate_counts_planned_reps(tmp_path):
    cfg = mock_config(tmp_path, contexts=["1K"], repetitions=3)
    store = ResultStore(tmp_path / "run", cfg)
    store.add(_run("1K:16:measure:0", "1024:16", 1024, rep=0))
    store.add(_run("1K:16:measure:1", "1024:16", 1024, rep=1, ok=False, error_class="oom", ttft=None, decode=None))
    results = store.build_results()
    point = results["points"][0]
    assert point["successful_reps"] == 1
    assert point["planned_reps"] == 3
    assert point["success_rate"] == pytest.approx(1 / 3, abs=1e-3)
    assert point["status"] == "partial"
    assert point["error_classes"] == {"oom": 1}
    assert point["stats"]["ttft_s"]["n"] == 1


def test_failed_warmup_supplies_error_class(tmp_path):
    cfg = mock_config(tmp_path, contexts=["1K"], repetitions=1)
    store = ResultStore(tmp_path / "run", cfg)
    store.add(_run("1K:16:warmup:0", "1024:16", 1024, phase="warmup", ok=False, error_class="context_overflow", ttft=None, decode=None))
    results = store.build_results()
    point = results["points"][0]
    assert point["status"] == "failed"
    assert point["error_classes"] == {"context_overflow": 1}
    assert results["aggregates"]["first_failure"]["context_tokens"] == 1024


def test_decode_ratio_vs_baseline(tmp_path):
    cfg = mock_config(tmp_path, contexts=["1K", "2K"], repetitions=1, decode_tokens=[128])
    store = ResultStore(tmp_path / "run", cfg)
    store.add(_run("1K:128:measure:0", "1024:128", 1024, decode=100.0, decode_tps=100.0))
    store.add(_run("2K:128:measure:0", "2048:128", 2048, decode=60.0, decode_tps=60.0))
    results = store.build_results()
    by_ctx = {p["context_tokens"]: p for p in results["points"]}
    assert by_ctx[1024]["decode_ratio_vs_baseline"] == 1.0
    assert by_ctx[2048]["decode_ratio_vs_baseline"] == pytest.approx(0.6, abs=1e-3)
    assert results["aggregates"]["decode_ratio_vs_baseline"]["2048"] == pytest.approx(0.6, abs=1e-3)
    assert results["aggregates"]["baseline_context"] == 1024


def test_checkpoint_resume_and_duplicate_keys(tmp_path):
    cfg = mock_config(tmp_path, contexts=["1K"], repetitions=2)
    run_dir = tmp_path / "run"
    store = ResultStore(run_dir, cfg)
    record = _run("1K:16:measure:0", "1024:16", 1024)
    store.add(record)
    store.add(record)  # duplicate keys are ignored
    assert len(store.entries) == 1
    lines = (run_dir / "raw_runs.jsonl").read_text().strip().splitlines()
    assert len(lines) == 1

    resumed = ResultStore(run_dir, cfg)
    assert resumed.resumed_entries == 1
    assert resumed.has("1K:16:measure:0")
    assert not resumed.has("1K:16:measure:1")
    resumed.add(_run("1K:16:measure:1", "1024:16", 1024, rep=1))
    results = resumed.build_results()
    assert results["points"][0]["successful_reps"] == 2


def test_resume_rejects_other_configuration(tmp_path):
    cfg = mock_config(tmp_path, contexts=["1K"], repetitions=2)
    run_dir = tmp_path / "run"
    store = ResultStore(run_dir, cfg)
    store.set_meta({"system_profile": {}})
    other = mock_config(tmp_path, contexts=["1K"], repetitions=3)
    with pytest.raises(ConfigError, match="different configuration"):
        ResultStore(run_dir, other)


def test_truncated_checkpoint_line_is_ignored(tmp_path):
    cfg = mock_config(tmp_path, contexts=["1K"], repetitions=1)
    run_dir = tmp_path / "run"
    store = ResultStore(run_dir, cfg)
    store.add(_run("1K:16:measure:0", "1024:16", 1024))
    with (run_dir / "raw_runs.jsonl").open("a") as handle:
        handle.write('{"kind": "run", "key": "partial')  # simulated crash mid-write
    resumed = ResultStore(run_dir, cfg)
    assert resumed.resumed_entries == 1


def test_finalize_writes_json_and_csv(tmp_path):
    cfg = mock_config(tmp_path, contexts=["1K"], repetitions=2, decode_tokens=[16])
    store = ResultStore(tmp_path / "run", cfg)
    store.set_meta({"system_profile": {"hostname": "x"}, "backend_profile": {"backend": "mock"}})
    store.add(_run("1K:16:warmup:0", "1024:16", 1024, phase="warmup"))
    store.add(_run("1K:16:measure:0", "1024:16", 1024, rep=0))
    store.add(_run("1K:16:measure:1", "1024:16", 1024, rep=1))
    store.add(
        {
            "kind": "niah",
            "key": "niah:1024:0.500:0",
            "context_tokens": 1024,
            "position": 0.5,
            "rep": 0,
            "ok": True,
            "passed": True,
            "normalized_passed": True,
            "needle_depth_actual": 0.5,
            "prompt_tokens": 1024,
            "prompt_len_error": 0,
            "completion_tokens": 8,
            "ttft_s": 0.5,
            "ttc_s": 0.6,
            "response": "p",
            "passphrase": "p",
            "error_class": None,
        }
    )
    results = store.finalize()
    run_dir = tmp_path / "run"
    for name in ("results.json", "runs.csv", "summary.csv", "niah.csv", "niah.json", "run_meta.json"):
        assert (run_dir / name).is_file(), name

    loaded = json.loads((run_dir / "results.json").read_text())
    assert loaded["points"][0]["successful_reps"] == 2
    assert loaded["niah"]["overall"]["accuracy"] == 1.0
    assert results["interrupted"] is False

    with (run_dir / "runs.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 3  # warmup + 2 measured
    assert {r["phase"] for r in rows} == {"warmup", "measure"}
    assert rows[0]["point_id"] == "1024:16"

    with (run_dir / "summary.csv").open(newline="") as handle:
        summary_rows = list(csv.DictReader(handle))
    assert len(summary_rows) == 1
    assert summary_rows[0]["decode_tps_median"] == "100.0"

    with (run_dir / "niah.csv").open(newline="") as handle:
        niah_rows = list(csv.DictReader(handle))
    assert len(niah_rows) == 1
    assert niah_rows[0]["expected"] == "p"


def test_results_include_planned_but_missing_point_not_at_all(tmp_path):
    """Points without any record are not emitted (an interrupted run has fewer points)."""
    cfg = mock_config(tmp_path, contexts=["1K", "2K"], repetitions=1)
    store = ResultStore(tmp_path / "run", cfg)
    store.add(_run("1K:16:measure:0", "1024:16", 1024))
    results = store.build_results()
    assert [p["context_tokens"] for p in results["points"]] == [1024]
    assert results["complete"] is False or results["interrupted"] is False


def test_context_timing_derived_from_record_timestamps(tmp_path):
    cfg = mock_config(tmp_path, contexts=["1K"], repetitions=1)
    store = ResultStore(tmp_path / "run", cfg)
    store.add(_run("1K:16:warmup:0", "1024:16", 1024, phase="warmup", started_at="2026-01-01T10:00:00+0000", ttc_s=2.0))
    store.add(_run("1K:16:measure:0", "1024:16", 1024, started_at="2026-01-01T10:00:05+0000", ttc_s=3.5))
    results = store.build_results()
    row = results["context_timing"][0]
    assert row["derived"] is True
    assert row["total_s"] == 8.5  # 10:00:00 to 10:00:08.5
    assert row["speed_s"] is None and row["niah_s"] is None
    assert results["points"][0]["context_total_s"] == 8.5

    # Records win over metadata timestamps for the derived total.
    store.meta["created_at"] = "2026-01-01T10:00:00+0000"
    store.meta["updated_at"] = "2026-01-01T10:10:00+0000"
    results = store.build_results()
    assert results["meta"]["timing"]["derived"] is True
    assert results["meta"]["timing"]["cumulative_duration_s"] == 8.5
    assert results["aggregates"]["total_duration_s"] == 8.5

    # With no run records at all, created_at/updated_at is the last fallback.
    empty = ResultStore(tmp_path / "run-empty", cfg)
    empty.meta["created_at"] = "2026-01-01T10:00:00+0000"
    empty.meta["updated_at"] = "2026-01-01T10:10:00+0000"
    empty_results = empty.build_results()
    assert empty_results["meta"]["timing"]["derived"] is True
    assert empty_results["meta"]["timing"]["cumulative_duration_s"] == 600.0


def test_context_timing_sums_measured_sessions(tmp_path):
    cfg = mock_config(tmp_path, contexts=["1K"], repetitions=2)
    store = ResultStore(tmp_path / "run", cfg)
    store.add(_run("1K:16:measure:0", "1024:16", 1024, rep=0))
    store.add({"kind": "context_timing", "key": "ctx_timing:1024:1", "context_tokens": 1024,
               "total_s": 10.0, "speed_s": 6.0, "niah_s": 4.0})
    store.add({"kind": "context_timing", "key": "ctx_timing:1024:2", "context_tokens": 1024,
               "total_s": 5.0, "speed_s": 3.0, "niah_s": 2.0})
    store.set_meta({"timing": {"cumulative_duration_s": 20.0, "session_duration_s": 5.0, "sessions": 2}})
    results = store.build_results()
    row = results["context_timing"][0]
    assert row["derived"] is False
    assert (row["total_s"], row["speed_s"], row["niah_s"]) == (15.0, 9.0, 6.0)
    assert row["share_of_total"] == 0.75
    assert results["points"][0]["context_total_s"] == 15.0
    assert results["aggregates"]["total_duration_s"] == 20.0
    assert results["meta"]["timing"]["sessions"] == 2
