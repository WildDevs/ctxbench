# Context-window benchmark report - multiturn-smoke

Generated 2026-12-28T00:38:46+0100 | backend `strata` | model `qwen4-35b-a3b-ud-q4_k_xl` | 0 measured points | total benchmark time 17.1 s

## Key findings

- Multi-turn mode: 6/6 turns ok.
- Context grew from 2,062 to 5,207 tokens over 6 turns.
- TTFT 1.04 s at the first turn, 0.41 s at the last turn.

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
| Python | 3.12.16 |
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

- **Prompt lengths**: total prompt tokens as reported by the backend; 1K = 1024, 1M = 1048576. Payload: synthetic documentation blocks plus per-run padding; every repetition carries a unique leading salt token sequence for prompt-cache busting (salt). Salt = hash(seed, run nonce, context, decode, phase, rep) with run nonce `27dbf7a1`: a fresh run draws a new nonce so the runtime cache is cold, a resumed run keeps it reproducible.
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
- **Window clamp**: on - when clamp_to_window is true the prompt target is min(context, context_limit - response_tokens): a speed point reserves its decode_tokens, a NIAH trial reserves niah.max_tokens, so the response always fits into the context window
- **Warm-cache mode**: per context one cold request followed by 1 identical warm request(s) with the same prompt and salt; cached_tokens/cache_n are reported by the backend.
- **Multi-turn mode**: 6 turns, start context ~2048 tokens, +512 tokens per turn, 128 decode tokens per turn; the conversation is rebuilt from the checkpoint on resume.

## Timing

Total benchmark time: **17.1 s** (17.1 s)

Wall clock: 2026-12-28T00:38:29+0100 to 2026-12-28T00:38:46+0100.

Scope: sweep loop: per-context preflight, warm-ups, measured repetitions and NIAH trials; excludes backend startup, tokenizer/template calibration and report generation.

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

## Context retention and truncation checks

| Context | Reported prompt tokens | Max |error| | Within +/-1 | Truncated | Status | Backend limit |
|---|---|---|---|---|---|---|

A reported prompt token count below the target means the runtime silently truncated the prompt. Retention is additionally evidenced by the NIAH results below: retrieval accuracy at 100% depth (needle at the very end of the prompt) shows whether the far end of the window is still attended. RoPE/YaRN extrapolation is not exposed by these runtimes; set `backend.native_context` and `backend.rope_scaling` in the config to document what the server was launched with.

## Failures and error classification

No failed measurement points.

## Needle-in-a-haystack (NIAH)

NIAH was enabled but no trials were recorded.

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
