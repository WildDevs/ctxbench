# Reference test: 1M point with the window clamp

Recorded with `ctxbench --config <1M test config> --timeout-s 3600` on 2026-12-28: config from
`config.example.yaml` with `run.contexts: ["1M"]`, `run.repetitions: 1`, `niah.positions: [0.5]`
(one warm-up, one measured request, one NIAH trial; 3 requests, 24 min total).

| Field | Value |
|---|---|
| Model / backend | Strata 0.2.40, qwen4-35b-a3b-ud-q4_k_xl, 1M context, KV int8, RX 7900 XT |
| Prompt target | 1,048,438 tokens (1M - 128 decode - 8 runtime slack - 2 rounding margin) |
| Reported prompt tokens | 1,048,438 (error 0) |
| TTFT | 484.28 s |
| Prefill | 2,167 tok/s |
| Decode | 81.9 tok/s |
| TTC | 485.81 s |
| Peak VRAM | 21,194 MB |
| NIAH at 50% depth | PASS (1/1) |
| NIAH prompt | 1,048,502 tokens (1M - 64 - 8 - 2), reported 1,048,502 |

This closes the earlier `context_overflow` at 1M: the failure was the full window leaving no room
for the answer (Strata rejects prompt + max_tokens + 8 > context), not a memory limit. With the
default clamp the 1M point is a real measurement.
