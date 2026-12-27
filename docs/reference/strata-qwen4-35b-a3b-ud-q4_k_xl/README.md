# Reference run: Strata 0.1.94, qwen4-35b-a3b-ud-q4_k_xl (1M context), RX 7900 XT

Recorded with `ctxbench --config config.example.yaml --timeout-s 3600` on 2026-12-27:
11 prompt lengths, 5 repetitions, 66 speed requests, 55 NIAH trials, total benchmark time 4076 s
(1 h 08 min).

| File | Content |
|---|---|
| `results-short.md` | compact summary table with total time |
| `results.md` | standard report (system profile, methodology, timing, tables, charts) |
| `results-full.md` | per-point statistics, every run, every NIAH trial, configuration |
| `results.json` | machine-readable result document |
| `charts/` | the five chart types (TTFT, decode, prefill, VRAM, NIAH heatmap) plus host RAM |

Omitted here: `runs.csv`, `summary.csv`, `niah.csv`, `niah.json`, `raw_runs.jsonl`, `run_meta.json`
and `report.md`; they are written by every run.

Findings in one line: TTFT 0.47 s at 1K to 208.5 s at 512K, decode 124.9 tok/s at 1K and 91.1 tok/s
at 512K (73% of baseline), NIAH 50/50. This sweep predates the window clamp: at 1M the prompt filled
the whole window, Strata rejected it (`context_overflow`) and the sweep continued. The clamped 1M
test is in `../strata-qwen4-35b-a3b-ud-q4_k_xl-1m-test/`.
