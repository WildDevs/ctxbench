# Context-window benchmark report - strata-qwen4-35b-a3b-ud-q4_k_xl-cefbf491

Generated 2026-12-27T22:49:08+0100 | backend `strata` | model `qwen4-35b-a3b-ud-q4_k_xl` | 11 measured points | total benchmark time 1 h 07 min

## Key findings

- Measured 10/11 configured prompt lengths successfully on `strata` / `qwen4-35b-a3b-ud-q4_k_xl` (reported context limit 1M tokens).
- Largest successful prompt: **512K** tokens - TTFT 208.52 s, prefill 2,517 tok/s, decode 91.1 tok/s, TTC 209.88 s.
- Decode throughput retention: 91.1 tok/s at 512K vs 124.9 tok/s at 1K baseline (73% of baseline).
- NIAH: 100% overall (50/50 trials). Accuracy with the needle at 100% depth - 1K: 100%, 2K: 100%, 4K: 100%, 8K: 100%, 16K: 100%, 32K: 100%, 64K: 100%, 128K: 100%, 256K: 100%, 512K: 100%.
- No silent prompt truncation detected (reported prompt tokens matched the targets).
- First failing point: 1M tokens (context_overflow x1).

## System profile

| Component | Details |
|---|---|
| OS | CachyOS (kernel 7.4.0-2-cachyos, x86_64) |
| Hostname | skynet |
| CPU | AMD Ryzen 9 7900X3D 12-Core Processor - 12 cores / 24 threads, max 5663 MHz, governor `powersave` |
| Host RAM | 66,573 MB |
| GPU (AMD) | Advanced Micro Devices, Inc. [AMD/ATI] Raphael [Radeon 610M] - 536.9 MB VRAM, ROCm/HIP |
| GPU (AMD) | Advanced Micro Devices, Inc. [AMD/ATI] Navi 31 [Radeon RX 7900 XT/7900 XTX/7900 GRE/7900M] - 21458.1 MB VRAM, ROCm/HIP |
| ROCm | 10.2.0 |
| Power sources | GPU: amdgpu hwmon power1_average; CPU package (RAPL): unavailable - RAPL energy counter not readable (Permission denied) |
| Python | 3.14.10 |
| Packages | numpy 2.5.5, matplotlib 3.11.2, requests 2.34.2, psutil 7.2.2, yaml 6.0.5 |
| Benchmark version | 1.0.0 |

## Backend, model and context limits

| Property | Value |
|---|---|
| Backend | strata |
| Endpoint | http://127.0.0.1:47831/v1 |
| Model | `qwen4-35b-a3b-ud-q4_k_xl` |
| Backend version | 0.1.94-linux-x86_64-hip-rx7900 |
| Quantization | UD-Q4_K_XL trunk, KV cache int8 |
| Reported context limit | 1M tokens (source: http://127.0.0.1:47831/v1/models context_length) |
| Native context (configured) | not configured - set backend.native_context to document |
| RoPE scaling (configured) | not reported by runtime |
| KV cache type | int8 |
| KV cache estimate | not available - KV parameters unknown (set backend.model_info in config or use a runtime that reports them) |
| Prompt tokenization | exact via backend tokenizer |
| Chat template delta | 23 tokens |

Backend notes:

- KV cache type: int8 (from engine args)
- Engine /health reports loaded=True, max_context=1048576

Server arguments (observed):

```
--serve --pack /mnt/FireCuda_530/AI Models/packs/qwen4-35b-a3b-ud-q4_k_xl --native /mnt/FireCuda_530/AI Models/models/qwen4-35b-a3b/trunk40.gguf --native-dense-gguf /mnt/FireCuda_530/AI Models/models/qwen4-35b-a3b/trunk40.gguf --ple-gguf /mnt/FireCuda_530/AI Models/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf --expert-profile /mnt/FireCuda_530/AI Models/models/qwen4-35b-a3b/expert-profile-40x256.bin --expert-cache auto --prefill 4096 --kv int8 --max-context 1048576 --kv-resident 32768 --vram-reserve-mib 1024 --mtp /mnt/FireCuda_530/AI Models/models/qwen4-35b-a3b/mtp-rt --spec 3 --spec-min-p 0.5
```

## Methodology

- **Prompt lengths**: total prompt tokens as reported by the backend; 1K = 1024, 1M = 1048576. Payload: synthetic documentation blocks plus per-run padding; every repetition carries a unique leading salt token sequence for prompt-cache busting (salt). Salt = hash(seed, run nonce, context, decode, phase, rep) with run nonce `8cbaa67e`: a fresh run draws a new nonce so the runtime cache is cold, a resumed run keeps it reproducible.
- **Repetitions**: 5 measured runs per point after 1 discarded warm-up run(s).
- **Order**: ascending - small-to-large exposes capacity limits early and leaves the small, fast points least affected by sustained load
- **Sampling**: temperature=0.0, seed=42, hard max_tokens cap, ignore_eos=True (backends without ignore_eos may stop at EOS).
- **Statistics**: median, p95 (linear interpolation), sample standard deviation (n-1), min, max over all successful measured repetitions of a point.
- **TTFT**: time from request send to the first generated token received on the stream (client-observed; includes HTTP/queueing overhead).
- **Prefill throughput**: backend-reported prompt evaluation timing when available (`timings.prompt_ms`/`prompt_n`), else TTFT-based; tokens cached by the backend are excluded from the numerator. The source is recorded per run (`prefill_source`).
- **Decode throughput**: backend-reported generation timing when available (`timings.predicted_ms`/completion tokens), else the interval between first and last streamed token with completion_tokens-1 tokens. The source is recorded per run (`decode_source`).
- **Time to completion (TTC)**: client-observed request start to final streamed chunk.
- **System sampling**: every 0.05 s (~20.0 Hz); peak values are the maximum over samples taken during the request, baseline is the first sample before the request.
- **Failures**: errors are classified (OOM, context overflow, timeout, server crash, ...) and recorded; a failed point never aborts the sweep.
- **Window clamp**: off - disabled: the requested context length is used as prompt target

## Timing

Total benchmark time: **1 h 07 min** (4076.0 s)

Note: this total is derived rather than measured by the sweep timer (see Scope); the run predates the timing fields.

Scope: derived from the run records' start timestamps and TTC values (first request start to last request end); the run predates the timing fields.

| Context | Block time | Speed phase | NIAH phase | Share of total | Requests | NIAH trials | Source |
|---|---|---|---|---|---|---|---|
| 1K | 13.6 s | - | - | 0.3% | 6 | 5 | derived |
| 2K | 14.8 s | - | - | 0.4% | 6 | 5 | derived |
| 4K | 19.1 s | - | - | 0.5% | 6 | 5 | derived |
| 8K | 29.0 s | - | - | 0.7% | 6 | 5 | derived |
| 16K | 54.8 s | - | - | 1.3% | 6 | 5 | derived |
| 32K | 2 min 25 s | - | - | 3.6% | 6 | 5 | derived |
| 64K | 4 min 16 s | - | - | 6.3% | 6 | 5 | derived |
| 128K | 6 min 40 s | - | - | 9.8% | 6 | 5 | derived |
| 256K | 14 min 26 s | - | - | 21.2% | 6 | 5 | derived |
| 512K | 37 min 47 s | - | - | 55.6% | 6 | 5 | derived |
| 1M | 7.0 s | - | - | 0.2% | 1 | 1 | derived |

## Speed results (decode length 128 tokens)

| Context | Prompt tokens | TTFT median (p95) s | Prefill tok/s | Decode tok/s | Decode vs baseline | TTC s | Peak VRAM MB | Peak host RAM MB | Success | Block time |
|---|---|---|---|---|---|---|---|---|---|---|
| 1K | 1,024 / 1024 | 0.47 (0.48) | 2,240 | 124.9 | 100% | 1.49 | 20,909 | 44,943 | 100% (5/5) | 13.6 s |
| 2K | 2,048 / 2048 | 0.69 (0.73) | 3,045 | 131.8 | 106% | 1.65 | 20,930 | 44,958 | 100% (5/5) | 14.8 s |
| 4K | 4,096 / 4096 | 1.04 (1.08) | 3,991 | 121.5 | 97% | 2.08 | 20,975 | 45,135 | 100% (5/5) | 19.1 s |
| 8K | 8,192 / 8192 | 1.92 (1.93) | 4,301 | 134.4 | 108% | 2.87 | 20,969 | 44,961 | 100% (5/5) | 29.0 s |
| 16K | 16,384 / 16384 | 3.73 (6.98) | 4,417 | 128.8 | 103% | 4.74 | 20,962 | 45,060 | 100% (5/5) | 54.8 s |
| 32K | 32,768 / 32768 | 7.39 (14.19) | 4,456 | 109.0 | 87% | 8.55 | 20,938 | 45,435 | 100% (5/5) | 2 min 25 s |
| 64K | 65,536 / 65536 | 14.92 (15.00) | 4,406 | 102.2 | 82% | 16.09 | 20,937 | 48,237 | 100% (5/5) | 4 min 16 s |
| 128K | 131,072 / 131072 | 31.54 (32.02) | 4,165 | 101.7 | 81% | 32.80 | 20,941 | 50,840 | 100% (5/5) | 6 min 40 s |
| 256K | 262,144 / 262144 | 79.20 (85.61) | 3,315 | 103.1 | 83% | 80.56 | 20,994 | 53,842 | 100% (5/5) | 14 min 26 s |
| 512K | 524,288 / 524288 | 208.52 (220.29) | 2,517 | 91.1 | 73% | 209.88 | 21,190 | 58,708 | 100% (5/5) | 37 min 47 s |
| 1M | - / 1048576 | - | - | - | - | - | - | - | 0% (0/5) | 7.0 s |

## Context retention and truncation checks

| Context | Reported prompt tokens | Max |error| | Within +/-1 | Truncated | Status | Backend limit |
|---|---|---|---|---|---|---|
| 1K | 1,024 | 0 | 5/5 | no | ok | within |
| 2K | 2,048 | 0 | 5/5 | no | ok | within |
| 4K | 4,096 | 0 | 5/5 | no | ok | within |
| 8K | 8,192 | 0 | 5/5 | no | ok | within |
| 16K | 16,384 | 0 | 5/5 | no | ok | within |
| 32K | 32,768 | 0 | 5/5 | no | ok | within |
| 64K | 65,536 | 0 | 5/5 | no | ok | within |
| 128K | 131,072 | 0 | 5/5 | no | ok | within |
| 256K | 262,144 | 0 | 5/5 | no | ok | within |
| 512K | 524,288 | 0 | 5/5 | no | ok | within |
| 1M | - | - | - | no | failed | within |

A reported prompt token count below the target means the runtime silently truncated the prompt. Retention is additionally evidenced by the NIAH results below: retrieval accuracy at 100% depth (needle at the very end of the prompt) shows whether the far end of the window is still attended. RoPE/YaRN extrapolation is not exposed by these runtimes; set `backend.native_context` and `backend.rope_scaling` in the config to document what the server was launched with.

## Failures and error classification

| Context | Decode | Status | Error classes | Success |
|---|---|---|---|---|
| 1M | 128 | failed | context_overflow x1 | 0/5 |

## Needle-in-a-haystack (NIAH)

Passphrase per run: `emerald-cipher-9269`. A trial passes when the passphrase appears (case-insensitive) in the model's answer. 1 trial(s) per (context x position); positions are depth fractions of the haystack (0% = start, 100% = end, immediately before the question).

Overall accuracy: **100%** (50/50 scored trials).

| Context | NIAH accuracy | Passed/scored |
|---|---|---|
| 1K | 100% | 5/5 |
| 2K | 100% | 5/5 |
| 4K | 100% | 5/5 |
| 8K | 100% | 5/5 |
| 16K | 100% | 5/5 |
| 32K | 100% | 5/5 |
| 64K | 100% | 5/5 |
| 128K | 100% | 5/5 |
| 256K | 100% | 5/5 |
| 512K | 100% | 5/5 |
| 1M | - | 0/0 |

| Depth | 1K | 2K | 4K | 8K | 16K | 32K | 64K | 128K | 256K | 512K | 1M |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | - |
| 25% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | - |
| 50% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | - |
| 75% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | - |
| 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | - |

## KV cache estimate

KV bytes per token: not available - KV parameters unknown (set backend.model_info in config or use a runtime that reports them).

## Charts

### TTFT vs. context length (log x)

![TTFT vs. context length (log x)](charts/ttft.png)

### Decode tokens/s vs. context occupancy

![Decode tokens/s vs. context occupancy](charts/decode_tps.png)

### Prefill tokens/s vs. context length

![Prefill tokens/s vs. context length](charts/prefill_tps.png)

### VRAM usage (peak and baseline) vs. context length

![VRAM usage (peak and baseline) vs. context length](charts/vram.png)

### Host RAM usage vs. context length

![Host RAM usage vs. context length](charts/host_ram.png)

### NIAH accuracy heatmap (position x context length)

![NIAH accuracy heatmap (position x context length)](charts/niah_heatmap.png)

## Caveats and notes

- Prompt-cache busting: every request carries a unique leading salt; cached_tokens/cache_n is reported per run.
- generation stopped early at 125 of 128 tokens (finish_reason=stop)
- generation stopped early at 118 of 128 tokens (finish_reason=stop)
- generation stopped early at 113 of 128 tokens (finish_reason=stop)

## Files

- `results-short.md` - compact results table, key findings and total benchmark time
- `results.md` - the standard report (identical copy: `report.md`)
- `results-full.md` - this file: per-point statistics, every run, every NIAH trial, configuration
- `results.json` - full results document (metadata, timing, points, stats, NIAH, warm cache, multi-turn, aggregates)
- `runs.csv` - one row per run (warm-up and measured, including failures)
- `summary.csv` - one row per measurement point (medians, success rate)
- `niah.csv` / `niah.json` - NIAH trials and aggregates
- `raw_runs.jsonl` - append-only checkpoint used for resumption
- `charts/*.png` - chart images referenced above
