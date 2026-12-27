# Smoke test: warm-cache mode on Strata

`ctxbench --config config.example.yaml --warm-cache --only-context 8K --name warm-cache-smoke`

| | TTFT s | Prefill tok/s | Decode tok/s | TTC s | Cached tokens |
|---|---|---|---|---|---|
| cold request (unique salt) | 2.002 | 4,163 | 99.0 | 3.28 | 0 |
| warm request (same prompt) | 0.049 | 158 (5 evaluated tokens) | 118.0 | 1.12 | 8,187 of 8,192 |

TTFT speedup 40.8x; the backend reports 8,187 of 8,192 tokens as served from its prompt cache.
