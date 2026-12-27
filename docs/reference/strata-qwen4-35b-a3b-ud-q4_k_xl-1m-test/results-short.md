# Results (short) - strata-qwen4-35b-a3b-ud-q4_k_xl-9a74d4f0

Backend `strata`, model `qwen4-35b-a3b-ud-q4_k_xl`, context limit 1M, 2026-12-28T00:34:58+0100.

Total benchmark time: **24 min 16 s (1456.1 s)**. Run status: complete.

NIAH: 100% (1/1 trials).

| Context | TTFT s | Prefill tok/s | Decode tok/s | Decode vs base | TTC s | Block time | NIAH |
|---|---|---|---|---|---|---|---|
| 1M | 484.28 | 2,167 | 81.9 | 100% | 485.81 | 24 min 16 s | 100% |

## Key findings

- Measured 1/1 configured prompt lengths successfully on `strata` / `qwen4-35b-a3b-ud-q4_k_xl` (reported context limit 1M tokens).
- Largest successful prompt: **1M** tokens - TTFT 484.28 s, prefill 2,167 tok/s, decode 81.9 tok/s, TTC 485.81 s.
- NIAH: 100% overall (1/1 trials).
- No silent prompt truncation detected (reported prompt tokens matched the targets).
- Context-window clamp active: 1M -> 1,048,438 prompt tokens (128 reserved for the response).

More detail: `results.md` (standard report with charts, methodology and system profile), `results-full.md` (per-point statistics, all runs, all NIAH trials, configuration).
