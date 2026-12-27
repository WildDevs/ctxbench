# Smoke test: multi-turn mode on Strata

`ctxbench --config config.example.yaml --multi-turn --name multiturn-smoke` (6 turns, start 2048
tokens, +512 tokens per turn, 128 decode tokens per turn, 17 s total).

| Turn | Context tokens | Cached tokens | TTFT s | Decode tok/s |
|---|---|---|---|---|
| 1 | 2,062 | 0 | 1.035 | 18.8 |
| 2 | 2,691 | 2,189 | 0.403 | 36.6 |
| 3 | 3,320 | 2,818 | 0.405 | 137.3 |
| 4 | 3,949 | 3,447 | 0.406 | 137.1 |
| 5 | 4,578 | 4,076 | 0.409 | 161.3 |
| 6 | 5,207 | 4,705 | 0.406 | 181.7 |

The growing conversation reuses its prefix: from turn 2 on, Strata reports all previous tokens as
cached and only the new turn is evaluated, so TTFT stays flat at ~0.40 s while the context grows.
