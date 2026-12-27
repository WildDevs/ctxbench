# Results (short) - warm-cache-smoke

Backend `strata`, model `qwen4-35b-a3b-ud-q4_k_xl`, context limit 1M, 2026-12-28T00:38:26+0100.

Total benchmark time: **4.8 s (4.8 s)**. Run status: complete.

## Warm cache (prompt-cache reuse)

One cold request per context (unique salt), then identical warm request(s) with the same prompt. Cached tokens are what the backend reports as served from its prompt cache.

| Context | Cold TTFT s | Warm TTFT s | TTFT speedup | Cached tokens | Evaluated tokens | Warm prefill tok/s | Warm decode tok/s | Warm TTC s | Error |
|---|---|---|---|---|---|---|---|---|---|
| 8K | 2.00 | 0.05 | 40.77x | 8,187 | 5 | 158 | 118.0 | 1.12 | - |

| Context | TTFT s | Prefill tok/s | Decode tok/s | Decode vs base | TTC s | Block time | NIAH |
|---|---|---|---|---|---|---|---|

## Key findings

- Warm-cache mode: 1 context(s) measured (one cold request, then identical warm request(s) with the same prompt).
- 8K: cold TTFT 2.00 s, warm TTFT 0.05 s (40.77x), cached tokens 8,187 of 8,192.

More detail: `results.md` (standard report with charts, methodology and system profile), `results-full.md` (per-point statistics, all runs, all NIAH trials, configuration).
