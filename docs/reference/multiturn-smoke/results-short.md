# Results (short) - multiturn-smoke

Backend `strata`, model `qwen4-35b-a3b-ud-q4_k_xl`, context limit 1M, 2026-12-28T00:38:46+0100.

Total benchmark time: **17.1 s (17.1 s)**. Run status: complete.

## Multi-turn conversation

6 of 6 planned turns measured; start context ~2048 tokens, +512 tokens per turn, 128 decode tokens per turn. Prompt tokens are reported by the backend (multi-turn lengths are nominal, not exact targets).

| Turn | Context tokens | + tokens | TTFT s | Cached | Evaluated | Prefill tok/s | Decode tok/s | TTC s | Status |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 2,062 | - | 1.04 | 0 | 2,062 | 2,026 | 18.8 | 7.82 | ok |
| 2 | 2,691 | 629 | 0.40 | 2,189 | 502 | 1,305 | 36.6 | 3.89 | ok |
| 3 | 3,320 | 629 | 0.41 | 2,818 | 502 | 1,294 | 137.3 | 1.33 | ok |
| 4 | 3,949 | 629 | 0.41 | 3,447 | 502 | 1,291 | 137.1 | 1.33 | ok |
| 5 | 4,578 | 629 | 0.41 | 4,076 | 502 | 1,278 | 161.3 | 1.19 | ok |
| 6 | 5,207 | 629 | 0.41 | 4,705 | 502 | 1,290 | 181.7 | 1.10 | ok |

| Context | TTFT s | Prefill tok/s | Decode tok/s | Decode vs base | TTC s | Block time | NIAH |
|---|---|---|---|---|---|---|---|

## Key findings

- Multi-turn mode: 6/6 turns ok.
- Context grew from 2,062 to 5,207 tokens over 6 turns.
- TTFT 1.04 s at the first turn, 0.41 s at the last turn.

More detail: `results.md` (standard report with charts, methodology and system profile), `results-full.md` (per-point statistics, all runs, all NIAH trials, configuration).
