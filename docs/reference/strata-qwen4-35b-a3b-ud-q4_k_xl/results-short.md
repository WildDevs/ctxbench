# Results (short) - strata-qwen4-35b-a3b-ud-q4_k_xl-cefbf491

Backend `strata`, model `qwen4-35b-a3b-ud-q4_k_xl`, context limit 1M, 2026-12-27T22:49:08+0100.

Total benchmark time: **1 h 07 min (4076.0 s)**. Run status: completed with failed points.

NIAH: 100% (50/50 trials).

| Context | TTFT s | Prefill tok/s | Decode tok/s | Decode vs base | TTC s | Block time | NIAH |
|---|---|---|---|---|---|---|---|
| 1K | 0.47 | 2,240 | 124.9 | 100% | 1.49 | 13.6 s | 100% |
| 2K | 0.69 | 3,045 | 131.8 | 106% | 1.65 | 14.8 s | 100% |
| 4K | 1.04 | 3,991 | 121.5 | 97% | 2.08 | 19.1 s | 100% |
| 8K | 1.92 | 4,301 | 134.4 | 108% | 2.87 | 29.0 s | 100% |
| 16K | 3.73 | 4,417 | 128.8 | 103% | 4.74 | 54.8 s | 100% |
| 32K | 7.39 | 4,456 | 109.0 | 87% | 8.55 | 2 min 25 s | 100% |
| 64K | 14.92 | 4,406 | 102.2 | 82% | 16.09 | 4 min 16 s | 100% |
| 128K | 31.54 | 4,165 | 101.7 | 81% | 32.80 | 6 min 40 s | 100% |
| 256K | 79.20 | 3,315 | 103.1 | 83% | 80.56 | 14 min 26 s | 100% |
| 512K | 208.52 | 2,517 | 91.1 | 73% | 209.88 | 37 min 47 s | 100% |
| 1M | - | - | - | - | - | 7.0 s | failed: context_overflow x1 |

## Key findings

- Measured 10/11 configured prompt lengths successfully on `strata` / `qwen4-35b-a3b-ud-q4_k_xl` (reported context limit 1M tokens).
- Largest successful prompt: **512K** tokens - TTFT 208.52 s, prefill 2,517 tok/s, decode 91.1 tok/s, TTC 209.88 s.
- Decode throughput retention: 91.1 tok/s at 512K vs 124.9 tok/s at 1K baseline (73% of baseline).
- NIAH: 100% overall (50/50 trials). Accuracy with the needle at 100% depth - 1K: 100%, 2K: 100%, 4K: 100%, 8K: 100%, 16K: 100%, 32K: 100%, 64K: 100%, 128K: 100%, 256K: 100%, 512K: 100%.
- No silent prompt truncation detected (reported prompt tokens matched the targets).
- First failing point: 1M tokens (context_overflow x1).

More detail: `results.md` (standard report with charts, methodology and system profile), `results-full.md` (per-point statistics, all runs, all NIAH trials, configuration).
