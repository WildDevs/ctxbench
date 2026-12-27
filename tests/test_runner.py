"""End-to-end runner tests with the mock backend (fast, no GPU needed)."""

from __future__ import annotations

import csv
import json
import threading
import time
from pathlib import Path

import pytest

from ctxbench.reporting.compare import build_comparison
from ctxbench.runner import Runner
from conftest import mock_config


def _lines(run_dir: Path) -> list[dict]:
    path = run_dir / "raw_runs.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_quick_mock_run_produces_all_artifacts(tmp_path):
    cfg = mock_config(tmp_path, contexts=["512", "1K"], repetitions=2, warmup=1, niah_enabled=True)
    rc = Runner(cfg).run()
    assert rc == 0
    run_dir = cfg.run_dir()
    for name in ("results.json", "runs.csv", "summary.csv", "niah.csv", "niah.json", "report.md", "run_meta.json",
                 "results-short.md", "results.md", "results-full.md"):
        assert (run_dir / name).is_file(), name

    results = json.loads((run_dir / "results.json").read_text())
    assert results["interrupted"] is False
    assert len(results["points"]) == 2
    timing = results["meta"]["timing"]
    assert timing["session_duration_s"] > 0
    assert timing["cumulative_duration_s"] >= timing["session_duration_s"]
    assert timing["sessions"] == 1
    assert results["aggregates"]["total_duration_s"] == timing["cumulative_duration_s"]
    ctx_timing = {row["context_tokens"]: row for row in results["context_timing"]}
    assert set(ctx_timing) == {512, 1024}
    for row in ctx_timing.values():
        assert row["derived"] is False
        assert row["total_s"] >= row["speed_s"] >= 0
        assert row["niah_s"] >= 0
        assert row["requests"] == 3  # 1 warm-up + 2 measured
        assert row["niah_trials"] == 3
        assert 0 < row["share_of_total"] <= 1
    assert results["points"][0]["context_total_s"] == ctx_timing[512]["total_s"]
    standard = (run_dir / "results.md").read_text()
    assert "## Timing" in standard
    assert "Total benchmark time" in standard
    assert "Block time" in standard
    assert standard == (run_dir / "report.md").read_text()
    short = (run_dir / "results-short.md").read_text()
    assert "Total benchmark time" in short
    assert "| 1K |" in short and "| 512 |" in short
    assert "| Block time |" in short
    full = (run_dir / "results-full.md").read_text()
    for heading in ("## Per-point statistics", "## All runs (warm-up and measured)", "## NIAH trials",
                    "## Configuration", "## Timing", "## Calibration and probes"):
        assert heading in full, heading
    assert full.count("## All runs (warm-up and measured)") == 1
    point = results["points"][0]
    assert point["status"] == "ok"
    assert point["successful_reps"] == 2
    assert point["stats"]["ttft_s"]["n"] == 2
    assert point["prompt_len_max_abs_error"] == 0  # mock tokenizer is exact
    assert point["runs"][0]["decode_tps"] is not None
    assert point["runs"][0]["prefill_source"] == "client"
    assert point["runs"][0]["decode_source"] == "client"
    assert point["runs"][0]["vram_peak"] is not None  # GPU monitor samples the host
    assert results["niah"]["overall"]["accuracy"] == 1.0
    assert len(results["niah"]["trials"]) == 2 * 3  # 2 contexts x 3 positions

    # exactly three chart PNGs referenced by the report plus the extras
    report = (run_dir / "report.md").read_text()
    for name in ("ttft.png", "decode_tps.png", "prefill_tps.png", "vram.png", "niah_heatmap.png"):
        assert f"charts/{name}" in report
        path = run_dir / "charts" / name
        assert path.is_file()
        assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    with (run_dir / "runs.csv").open(newline="") as handle:
        run_rows = list(csv.DictReader(handle))
    entries = _lines(run_dir)
    run_entries = [e for e in entries if e["kind"] == "run"]
    assert len(run_rows) == len(run_entries) == 2 * (1 + 2)
    assert sum(1 for e in entries if e["kind"] == "niah") == 6

    with (run_dir / "summary.csv").open(newline="") as handle:
        summary_rows = list(csv.DictReader(handle))
    assert len(summary_rows) == 2

    methodology = results["methodology"]
    assert methodology["repetitions"] == 2
    assert methodology["warmup"] == 1
    assert methodology["template_delta_tokens"] == 3  # mock backend template delta
    assert methodology["prompt_build_method"] == "tokenizer"
    assert results["backend"]["backend"] == "mock"
    assert results["config"]["backend"]["model"] == "mock-model"


def test_prompt_lengths_match_backend_usage_fields(tmp_path):
    """Acceptance criterion: recorded prompt tokens equal backend-reported usage (+-1)."""
    cfg = mock_config(tmp_path, contexts=["512", "1K"], repetitions=1, warmup=1, niah_enabled=False)
    assert Runner(cfg).run() == 0
    results = json.loads((cfg.run_dir() / "results.json").read_text())
    for point in results["points"]:
        for run in point["runs"]:
            # The mock backend reports prompt_tokens = content tokens + 3-token template delta.
            # A correctly fitted prompt therefore reports exactly the target length.
            assert run["prompt_tokens"] == point["context_tokens"]
            assert abs(run["prompt_len_error"]) <= 1
            assert run["prompt_len_error"] == 0
            assert run["completion_tokens"] == point["decode_tokens"]
            assert run["prompt_tokens_expected"] == point["context_tokens"]


def test_oom_at_large_context_is_recorded_and_sweep_continues(tmp_path):
    cfg = mock_config(
        tmp_path,
        contexts=["512", "1K", "2K"],
        repetitions=1,
        warmup=1,
        niah_enabled=False,
        options={"oom_above_tokens": 1100},
    )
    rc = Runner(cfg).run()
    assert rc == 0  # non-strict: the sweep completed even though one point failed
    results = json.loads((cfg.run_dir() / "results.json").read_text())
    by_ctx = {p["context_tokens"]: p for p in results["points"]}
    assert by_ctx[512]["status"] == "ok"
    assert by_ctx[1024]["status"] == "ok"
    failed = by_ctx[2048]
    assert failed["status"] == "failed"
    assert failed["success_rate"] == 0.0
    assert failed["error_classes"] == {"oom": 1}
    assert results["aggregates"]["first_failure"]["context_tokens"] == 2048
    assert results["aggregates"]["max_ok_context"] == 1024


def test_strict_mode_exits_nonzero_on_failed_point(tmp_path):
    cfg = mock_config(
        tmp_path,
        contexts=["512", "1K"],
        repetitions=1,
        warmup=1,
        niah_enabled=False,
        options={"oom_above_tokens": 800},
    )
    assert Runner(cfg, strict=True).run() == 1


def test_skip_larger_after_capacity_failure(tmp_path):
    cfg = mock_config(
        tmp_path,
        contexts=["512", "1K", "2K", "4K"],
        repetitions=1,
        warmup=1,
        niah_enabled=False,
        options={"oom_above_tokens": 1100},
        extra_run={"skip_larger_after_capacity_failure": True},
    )
    assert Runner(cfg).run() == 0
    results = json.loads((cfg.run_dir() / "results.json").read_text())
    by_ctx = {p["context_tokens"]: p for p in results["points"]}
    assert by_ctx[2048]["status"] == "failed"
    assert by_ctx[2048]["error_classes"] == {"oom": 1}
    assert by_ctx[4096]["status"] == "failed"
    assert by_ctx[4096]["error_classes"] == {"skipped": 1}


def test_context_overflow_is_classified(tmp_path):
    cfg = mock_config(
        tmp_path,
        contexts=["512", "1K"],
        repetitions=1,
        warmup=1,
        niah_enabled=False,
        options={"context_limit_tokens": 1000},
        extra_run={"clamp_to_window": False},
    )
    assert Runner(cfg).run() == 0
    results = json.loads((cfg.run_dir() / "results.json").read_text())
    by_ctx = {p["context_tokens"]: p for p in results["points"]}
    assert by_ctx[512]["status"] == "ok"
    assert by_ctx[1024]["error_classes"] == {"context_overflow": 1}


def test_clamp_to_window_reserves_room_for_the_response(tmp_path):
    cfg = mock_config(
        tmp_path,
        contexts=["1K"],
        repetitions=1,
        warmup=1,
        decode_tokens=[16],
        niah_enabled=True,
        niah_positions=[0.5],
        options={"context_limit_tokens": 1000},
    )
    assert cfg.run.clamp_to_window is True
    assert Runner(cfg).run() == 0
    results = json.loads((cfg.run_dir() / "results.json").read_text())
    point = results["points"][0]
    assert point["status"] == "ok"
    assert point["prompt_target_tokens"] == 982  # 1000 - 16 reserved for the response - 2 rounding margin
    assert point["clamped"] is True
    assert point["stats"]["prompt_tokens"]["median"] == 982
    assert point["prompt_len_max_abs_error"] == 0
    clamped = results["aggregates"]["clamped_points"][0]
    assert clamped["reserved_tokens"] == 16      # decode tokens held back for the response
    assert clamped["clamped_by_tokens"] == 42    # 1024 requested, 982 sent
    niah_trial = results["niah"]["trials"][0]
    assert niah_trial["ok"] is True
    assert niah_trial["prompt_tokens_target"] == 966  # 1000 - 32 niah.max_tokens (mock config) - 2
    assert niah_trial["prompt_len_error"] == 0
    report = (cfg.run_dir() / "results.md").read_text()
    assert "Clamped to the context window" in report
    assert "Context-window clamp active" in report
    short = (cfg.run_dir() / "results-short.md").read_text()
    assert "Context-window clamp active" in short
    assert "982 prompt tokens" in short


def test_warm_cache_mode_records_cold_and_warm_requests(tmp_path):
    cfg = mock_config(
        tmp_path,
        contexts=["512", "1K"],
        repetitions=1,
        warmup=1,
        decode_tokens=[16],
        niah_enabled=False,
        options={"simulate_cache": True, "prefill_tokens_per_s": 2000.0},
    )
    cfg.mode = "warm_cache"
    cfg.warm.repetitions = 1
    assert Runner(cfg).run() == 0
    run_dir = cfg.run_dir()
    results = json.loads((run_dir / "results.json").read_text())
    assert results["warm"]["enabled"] is True
    assert len(results["warm"]["rows"]) == 2
    for row in results["warm"]["rows"]:
        assert row["cold"]["ok"] is True and row["cold"]["cached_tokens"] == 0
        assert row["warm"]["cached_tokens"] > 0
        assert row["warm"]["evaluated_tokens"] == row["warm"]["prompt_tokens"] - row["warm"]["cached_tokens"]
        assert row["ttft_speedup"] is not None
    kinds = {e["kind"] for e in (json.loads(line) for line in (run_dir / "raw_runs.jsonl").read_text().splitlines())}
    assert kinds == {"warm"}
    assert results["complete"] is True
    assert "Warm cache" in (run_dir / "results.md").read_text()
    assert "Warm cache" in (run_dir / "results-short.md").read_text()
    assert "Warm cache" in (run_dir / "results-full.md").read_text()


def test_multiturn_mode_grows_the_conversation(tmp_path):
    cfg = mock_config(
        tmp_path,
        contexts=["512"],
        repetitions=1,
        warmup=1,
        decode_tokens=[16],
        niah_enabled=False,
    )
    cfg.mode = "multiturn"
    cfg.multiturn.turns = 3
    cfg.multiturn.start_tokens = 200
    cfg.multiturn.turn_tokens = 50
    cfg.multiturn.max_tokens = 16
    assert Runner(cfg).run() == 0
    run_dir = cfg.run_dir()
    results = json.loads((run_dir / "results.json").read_text())
    turns = results["multiturn"]["turns"]
    assert [t["turn"] for t in turns] == [0, 1, 2]
    assert all(t["ok"] for t in turns)
    prompts = [t["prompt_tokens"] for t in turns]
    assert prompts == sorted(prompts) and prompts[0] < prompts[-1]
    assert turns[1]["prompt_delta"] > 0
    assert results["complete"] is True
    report = (run_dir / "results.md").read_text()
    assert "Multi-turn conversation" in report
    assert "multi-turn" in report.lower()
    short = (run_dir / "results-short.md").read_text()
    assert "Multi-turn mode" in short


def test_interrupt_then_resume_completes_without_duplicates(tmp_path):
    cfg = mock_config(
        tmp_path,
        contexts=["512", "1K", "2K"],
        repetitions=2,
        warmup=1,
        niah_enabled=True,
        niah_positions=[0.5],
        options={"delay_s": 0.05},
    )
    run_dir = cfg.run_dir()
    stop_event = threading.Event()

    def trigger_stop() -> None:
        deadline = time.time() + 20
        while time.time() < deadline:
            entries = _lines(run_dir)
            if len(entries) >= 3:
                stop_event.set()
                return
            time.sleep(0.01)

    worker = threading.Thread(target=trigger_stop, daemon=True)
    worker.start()
    rc = Runner(cfg, stop_event=stop_event).run()
    worker.join(timeout=5)
    assert rc == 130
    partial = json.loads((run_dir / "results.json").read_text())
    assert partial["interrupted"] is True
    done_after_interrupt = len(_lines(run_dir))
    assert 3 <= done_after_interrupt < 3 * (1 + 2) + 3  # stopped before everything

    # Resume the same configuration: remaining points are completed.
    assert Runner(cfg).run() == 0
    final = json.loads((run_dir / "results.json").read_text())
    assert final["interrupted"] is False
    assert [p["status"] for p in final["points"]] == ["ok", "ok", "ok"]
    entries = _lines(run_dir)
    measured_entries = [e for e in entries if e["kind"] in ("run", "niah")]
    assert len(measured_entries) == 3 * (1 + 2) + 3  # no duplicates after resume
    keys = [e["key"] for e in measured_entries]
    assert len(keys) == len(set(keys))
    assert any(e["kind"] == "context_timing" for e in entries)
    assert final["meta"]["timing"]["sessions"] == 2
    assert final["meta"]["timing"]["cumulative_duration_s"] > 0


def test_second_run_with_complete_checkpoint_is_a_noop(tmp_path):
    cfg = mock_config(tmp_path, contexts=["512"], repetitions=1, warmup=1, niah_positions=[0.5])
    assert Runner(cfg).run() == 0
    before = (cfg.run_dir() / "raw_runs.jsonl").read_text().splitlines()
    assert Runner(cfg).run() == 0
    after = (cfg.run_dir() / "raw_runs.jsonl").read_text().splitlines()
    assert before == after  # nothing new was executed


def test_fresh_archives_existing_directory(tmp_path):
    cfg = mock_config(tmp_path, contexts=["512"], repetitions=1, warmup=1, niah_enabled=False)
    assert Runner(cfg).run() == 0
    assert Runner(cfg, fresh=True).run() == 0
    backups = list(cfg.run_dir().parent.glob(cfg.run_dir().name + ".bak-*"))
    assert len(backups) == 1
    assert (cfg.run_dir() / "results.json").is_file()


def test_failed_only_run_still_writes_report(tmp_path):
    cfg = mock_config(
        tmp_path,
        contexts=["512"],
        repetitions=1,
        warmup=1,
        niah_enabled=False,
        options={"oom_above_tokens": 10},
    )
    assert Runner(cfg).run() == 0
    run_dir = cfg.run_dir()
    report = (run_dir / "report.md").read_text()
    assert "First failing point" in report
    assert "NIAH" in report  # section exists even when disabled
    for name in ("ttft.png", "decode_tps.png", "prefill_tps.png", "vram.png", "niah_heatmap.png"):
        assert (run_dir / "charts" / name).is_file()


def test_early_stop_is_retried_with_a_fresh_salt(tmp_path):
    # Calls: 2 calibration probes, then warm-up (call 3) stops early, retry (call 4) is fine.
    cfg = mock_config(
        tmp_path,
        contexts=["512"],
        repetitions=1,
        warmup=1,
        niah_enabled=False,
        decode_tokens=[16],
        options={"early_stop_on_calls": [3]},
    )
    assert Runner(cfg).run() == 0
    results = json.loads((cfg.run_dir() / "results.json").read_text())
    point = results["points"][0]
    warmup = point["warmup_runs"][0]
    assert warmup["retries"] == 1
    assert warmup["completion_tokens"] == 16
    assert warmup["finish_reason"] == "length"
    measure = point["runs"][0]
    assert measure["completion_tokens"] == 16
    assert measure["retries"] == 0
    assert measure["salt"] != warmup["salt"]
    # retries do not create extra checkpoint records
    assert len([line for line in _lines(cfg.run_dir()) if line["kind"] == "run"]) == 2


def test_early_stop_without_retries_is_recorded_with_note(tmp_path):
    cfg = mock_config(
        tmp_path,
        contexts=["512"],
        repetitions=1,
        warmup=1,
        niah_enabled=False,
        decode_tokens=[16],
        options={"early_stop_on_calls": [3]},
        extra_run={"early_stop_retries": 0},
    )
    assert Runner(cfg).run() == 0
    results = json.loads((cfg.run_dir() / "results.json").read_text())
    warmup = results["points"][0]["warmup_runs"][0]
    assert warmup["retries"] == 0
    assert warmup["completion_tokens"] == 4
    assert warmup["finish_reason"] == "stop"
    assert any("stopped early" in note for note in warmup["notes"])


def test_run_nonce_is_new_per_fresh_run_and_kept_on_resume(tmp_path):
    cfg = mock_config(tmp_path, contexts=["512"], repetitions=1, warmup=1, niah_positions=[0.5])
    assert Runner(cfg).run() == 0
    first = json.loads((cfg.run_dir() / "results.json").read_text())
    nonce_one = first["meta"]["run_nonce"]
    assert nonce_one and len(nonce_one) == 8
    assert first["methodology"]["run_nonce"] == nonce_one
    salts_one = {run["salt"] for p in first["points"] for run in p["runs"]}

    # Resuming (no-op here) keeps the nonce and therefore the prompt salts.
    assert Runner(cfg).run() == 0
    again = json.loads((cfg.run_dir() / "results.json").read_text())
    assert again["meta"]["run_nonce"] == nonce_one

    # A fresh run archives the directory and draws a new nonce -> different salts.
    assert Runner(cfg, fresh=True).run() == 0
    fresh = json.loads((cfg.run_dir() / "results.json").read_text())
    assert fresh["meta"]["run_nonce"] != nonce_one
    salts_two = {run["salt"] for p in fresh["points"] for run in p["runs"]}
    assert salts_one.isdisjoint(salts_two)


def test_compare_mode_reads_results_and_writes_markdown(tmp_path):
    cfg_a = mock_config(tmp_path / "a", contexts=["512", "1K"], repetitions=1, warmup=1, niah_positions=[0.5])
    cfg_b = mock_config(tmp_path / "b", contexts=["512", "1K"], repetitions=1, warmup=1, niah_positions=[0.5], seed=9)
    assert Runner(cfg_a).run() == 0
    assert Runner(cfg_b).run() == 0
    outcome = build_comparison(
        [cfg_a.run_dir() / "results.json", cfg_b.run_dir() / "results.json"],
        labels=["run A", "run B"],
        out_dir=tmp_path / "compare",
    )
    md_path = Path(outcome["markdown"])
    assert md_path.is_file()
    text = md_path.read_text()
    assert "run A" in text and "run B" in text
    assert "TTFT" in text and "NIAH accuracy" in text
    assert (tmp_path / "compare" / "charts" / "compare_ttft_s.png").is_file()
    assert (tmp_path / "compare" / "compare.json").is_file()
    with pytest.raises(ValueError):
        build_comparison([cfg_a.run_dir() / "results.json"], out_dir=tmp_path / "bad")
    with pytest.raises(ValueError):
        build_comparison(
            [cfg_a.run_dir() / "results.json", cfg_b.run_dir() / "results.json"],
            labels=["only one"],
            out_dir=tmp_path / "bad2",
        )


def test_report_only_cli_rebuilds_markdown_files(tmp_path):
    from ctxbench.cli import main

    cfg = mock_config(tmp_path, contexts=["512"], repetitions=1, warmup=1, niah_enabled=False)
    assert Runner(cfg).run() == 0
    run_dir = cfg.run_dir()
    for name in ("results-short.md", "results.md", "results-full.md", "report.md"):
        (run_dir / name).unlink()
    assert main(["--report-only", str(run_dir)]) == 0
    for name in ("results-short.md", "results.md", "results-full.md", "report.md"):
        assert (run_dir / name).is_file(), name
    assert "Total benchmark time" in (run_dir / "results-short.md").read_text()
    # Also accepts a results.json path directly.
    assert main(["--report-only", str(run_dir / "results.json")]) == 0
    assert main(["--report-only", str(tmp_path / "does-not-exist")]) == 2


def test_prompt_target_subtracts_backend_context_slack(tmp_path):
    from ctxbench.runner import Runner

    cfg = mock_config(tmp_path, contexts=["1K"], repetitions=1, decode_tokens=[16], niah_enabled=False)
    cfg.backend.options["context_limit_tokens"] = 1000
    runner = Runner(cfg)
    runner.context_limit = 1000
    runner.backend_profile = {"context_slack_tokens": 8}
    assert runner._prompt_target(1024, 16) == 974     # 1000 - 16 reserved - 8 slack - 2 rounding margin
    assert runner._prompt_target(512, 16) == 512      # fits without clamping
    runner.cfg.run.clamp_to_window = False
    assert runner._prompt_target(1024, 16) == 1024
