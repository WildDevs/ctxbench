# Context-window benchmark - full results - strata-qwen4-35b-a3b-ud-q4_k_xl-9a74d4f0

Generated 2026-12-28T00:34:58+0100 | backend `strata` | model `qwen4-35b-a3b-ud-q4_k_xl` | 1 measured points | total benchmark time 24 min 16 s

## Key findings

- Measured 1/1 configured prompt lengths successfully on `strata` / `qwen4-35b-a3b-ud-q4_k_xl` (reported context limit 1M tokens).
- Largest successful prompt: **1M** tokens - TTFT 484.28 s, prefill 2,167 tok/s, decode 81.9 tok/s, TTC 485.81 s.
- NIAH: 100% overall (1/1 trials).
- No silent prompt truncation detected (reported prompt tokens matched the targets).
- Context-window clamp active: 1M -> 1,048,438 prompt tokens (128 reserved for the response).

## Timing

Total benchmark time: **24 min 16 s** (1456.1 s)

Wall clock: 2026-12-28T00:10:42+0100 to 2026-12-28T00:34:58+0100.

Scope: sweep loop: per-context preflight, warm-ups, measured repetitions and NIAH trials; excludes backend startup, tokenizer/template calibration and report generation.

| Context | Block time | Speed phase | NIAH phase | Share of total | Requests | NIAH trials | Source |
|---|---|---|---|---|---|---|---|
| 1M | 24 min 16 s | 16 min 42 s | 7 min 34 s | 100.0% | 2 | 1 | measured |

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

- **Prompt lengths**: total prompt tokens as reported by the backend; 1K = 1024, 1M = 1048576. Payload: synthetic documentation blocks plus per-run padding; every repetition carries a unique leading salt token sequence for prompt-cache busting (salt). Salt = hash(seed, run nonce, context, decode, phase, rep) with run nonce `04bf80f4`: a fresh run draws a new nonce so the runtime cache is cold, a resumed run keeps it reproducible.
- **Repetitions**: 1 measured runs per point after 1 discarded warm-up run(s).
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

## Speed results (decode length 128 tokens)

| Context | Prompt tokens | TTFT median (p95) s | Prefill tok/s | Decode tok/s | Decode vs baseline | TTC s | Peak VRAM MB | Peak host RAM MB | Success | Block time |
|---|---|---|---|---|---|---|---|---|---|---|
| 1M | 1,048,438 / 1048438 * | 484.28 (484.28) | 2,167 | 81.9 | 100% | 485.81 | 21,194 | 65,324 | 100% (1/1) | 24 min 16 s |

\* Clamped to the context window (run.clamp_to_window): 1M: prompt 1,048,438 tokens (138 below the requested length), 128 reserved for the response plus 8 runtime slack. The reported prompt tokens are compared with the clamped target, not with the requested context length.

## Per-point statistics

Statistics over the successful measured repetitions of each point (median, p95 with linear interpolation, sample standard deviation n-1, min, max).

### 1048576:128 - 1M prompt / 128 decode tokens - status ok, success 1/1

| Metric | n | median | p95 | std | min | max |
|---|---|---|---|---|---|---|
| ttft_s | 1 | 484.2811 | 484.2811 | 0 | 484.2811 | 484.2811 |
| prefill_s | 1 | 483.7234 | 483.7234 | 0 | 483.7234 | 483.7234 |
| prefill_tps | 1 | 2,167.43 | 2,167.43 | 0 | 2,167.43 | 2,167.43 |
| decode_s | 1 | 1.5632 | 1.5632 | 0 | 1.5632 | 1.5632 |
| decode_tps | 1 | 81.8830 | 81.8830 | 0 | 81.8830 | 81.8830 |
| client_decode_tps | 1 | 82.9410 | 82.9410 | 0 | 82.9410 | 82.9410 |
| ttc_s | 1 | 485.8137 | 485.8137 | 0 | 485.8137 | 485.8137 |
| prompt_tokens | 1 | 1,048,438.00 | 1,048,438.00 | 0 | 1,048,438.00 | 1,048,438.00 |
| completion_tokens | 1 | 128.0000 | 128.0000 | 0 | 128.0000 | 128.0000 |
| cached_tokens | 1 | 0 | 0 | 0 | 0 | 0 |
| prompt_len_error | 1 | 0 | 0 | 0 | 0 | 0 |
| vram_peak | 1 | 21,193.90 | 21,193.90 | 0 | 21,193.90 | 21,193.90 |
| vram_baseline | 1 | 20,953.10 | 20,953.10 | 0 | 20,953.10 | 20,953.10 |
| vram_mean | 1 | 20,989.96 | 20,989.96 | 0 | 20,989.96 | 20,989.96 |
| host_used_peak | 1 | 65,324.40 | 65,324.40 | 0 | 65,324.40 | 65,324.40 |
| host_used_baseline | 1 | 55,880.60 | 55,880.60 | 0 | 55,880.60 | 55,880.60 |
| proc_rss_peak | 1 | 35,908.80 | 35,908.80 | 0 | 35,908.80 | 35,908.80 |
| proc_rss_baseline | 1 | 35,904.50 | 35,904.50 | 0 | 35,904.50 | 35,904.50 |
| gpu_power_mean | 1 | 265.5220 | 265.5220 | 0 | 265.5220 | 265.5220 |
| gpu_power_peak | 1 | 409.0000 | 409.0000 | 0 | 409.0000 | 409.0000 |
| gpu_temp_peak | 1 | 71.0000 | 71.0000 | 0 | 71.0000 | 71.0000 |
| gpu_busy_mean | 1 | 91.9840 | 91.9840 | 0 | 91.9840 | 91.9840 |
| cpu_power_mean | 0 | - | - | - | - | - |
| cpu_temp_peak | 1 | 73.2500 | 73.2500 | 0 | 73.2500 | 73.2500 |
| sample_hz | 1 | 11.5000 | 11.5000 | 0 | 11.5000 | 11.5000 |

## Context retention and truncation checks

| Context | Reported prompt tokens | Max |error| | Within +/-1 | Truncated | Status | Backend limit |
|---|---|---|---|---|---|---|
| 1M | 1,048,438 | 0 | 1/1 | no | ok | within |

A reported prompt token count below the target means the runtime silently truncated the prompt. Retention is additionally evidenced by the NIAH results below: retrieval accuracy at 100% depth (needle at the very end of the prompt) shows whether the far end of the window is still attended. RoPE/YaRN extrapolation is not exposed by these runtimes; set `backend.native_context` and `backend.rope_scaling` in the config to document what the server was launched with.

## Failures and error classification

No failed measurement points.

## All runs (warm-up and measured)

| Seq | Context | Phase | Rep | Result | Prompt tok | Err | Completion | Finish | Retries | TTFT s | Prefill t/s | Decode t/s | TTC s | VRAM MB | GPU W | Samples | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1M | warmup | 0 | ok | 1,048,438 | 0 | 128 | length | 0 | 508.168 | 2,066 | 74.1 | 509.875 | 21,207 | 259.8 | 6400 | - |
| 2 | 1M | measure | 0 | ok | 1,048,438 | 0 | 128 | length | 0 | 484.281 | 2,167 | 81.9 | 485.814 | 21,194 | 265.5 | 5588 | - |

## Needle-in-a-haystack (NIAH)

Passphrase per run: `emerald-cipher-9269`. A trial passes when the passphrase appears (case-insensitive) in the model's answer. 1 trial(s) per (context x position); positions are depth fractions of the haystack (0% = start, 100% = end, immediately before the question).

Overall accuracy: **100%** (1/1 scored trials).

| Context | NIAH accuracy | Passed/scored |
|---|---|---|
| 1M | 100% | 1/1 |

| Depth | 1M |
|---|---|
| 50% | 100% |

## NIAH trials

| Context | Depth | Actual depth | Result | Prompt tok | Completion | TTFT s | TTC s | Error | Answer |
|---|---|---|---|---|---|---|---|---|---|
| 1M | 50% | 50% | pass | 1,048,502 | 10 | 448.81 | 448.93 | - | emerald-cipher-9269 |

## KV cache estimate

KV bytes per token: not available - KV parameters unknown (set backend.model_info in config or use a runtime that reports them).

## Calibration and probes

- Prompt build method: tokenizer; tokenizer: exact; chat-template delta: 23 tokens (consistent across probe sizes: True)
- Template probe: content tokens 1, reported prompt tokens 24, delta 23
- Template probe: content tokens 73, reported prompt tokens 96, delta 23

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

## Configuration

```json
{
  "mode": "full",
  "run": {
    "name": null,
    "output_dir": "results",
    "contexts": [
      1048576
    ],
    "repetitions": 1,
    "warmup": 1,
    "decode_tokens": [
      128
    ],
    "order": "ascending",
    "seed": 42,
    "temperature": 0.0,
    "timeout_s": 3600.0,
    "cache_busting": "salt",
    "ignore_eos": true,
    "preflight": true,
    "sample_interval_s": 0.05,
    "skip_larger_after_capacity_failure": false,
    "early_stop_retries": 2,
    "clamp_to_window": true
  },
  "warm": {
    "repetitions": 1
  },
  "multiturn": {
    "turns": 6,
    "start_tokens": 2048,
    "turn_tokens": 512,
    "max_tokens": 128
  },
  "niah": {
    "enabled": true,
    "positions": [
      0.5
    ],
    "max_tokens": 64,
    "repetitions": 1,
    "passphrase": null
  },
  "backend": {
    "name": "strata",
    "model": "qwen4-35b-a3b-ud-q4_k_xl",
    "base_url": null,
    "engine_url": null,
    "api_key_env": null,
    "api_key_configured": false,
    "quantization": "UD-Q4_K_XL trunk, KV cache int8",
    "native_context": null,
    "rope_scaling": null,
    "extra_body": {
      "reasoning_effort": "none"
    },
    "manage": false,
    "command": null,
    "server_args": [],
    "ready_timeout_s": 900.0,
    "model_info": null,
    "options": {}
  },
  "system": {
    "gpu_index": null
  }
}
```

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
