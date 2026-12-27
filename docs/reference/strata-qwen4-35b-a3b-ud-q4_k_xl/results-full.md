# Context-window benchmark - full results - strata-qwen4-35b-a3b-ud-q4_k_xl-cefbf491

Generated 2026-12-27T22:49:08+0100 | backend `strata` | model `qwen4-35b-a3b-ud-q4_k_xl` | 11 measured points | total benchmark time 1 h 07 min

## Key findings

- Measured 10/11 configured prompt lengths successfully on `strata` / `qwen4-35b-a3b-ud-q4_k_xl` (reported context limit 1M tokens).
- Largest successful prompt: **512K** tokens - TTFT 208.52 s, prefill 2,517 tok/s, decode 91.1 tok/s, TTC 209.88 s.
- Decode throughput retention: 91.1 tok/s at 512K vs 124.9 tok/s at 1K baseline (73% of baseline).
- NIAH: 100% overall (50/50 trials). Accuracy with the needle at 100% depth - 1K: 100%, 2K: 100%, 4K: 100%, 8K: 100%, 16K: 100%, 32K: 100%, 64K: 100%, 128K: 100%, 256K: 100%, 512K: 100%.
- No silent prompt truncation detected (reported prompt tokens matched the targets).
- First failing point: 1M tokens (context_overflow x1).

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

## Per-point statistics

Statistics over the successful measured repetitions of each point (median, p95 with linear interpolation, sample standard deviation n-1, min, max).

### 1024:128 - 1K prompt / 128 decode tokens - status ok, success 5/5

| Metric | n | median | p95 | std | min | max |
|---|---|---|---|---|---|---|
| ttft_s | 5 | 0.4720 | 0.4769 | 0.0043 | 0.4658 | 0.4777 |
| prefill_s | 5 | 0.4572 | 0.4615 | 0.0043 | 0.4504 | 0.4624 |
| prefill_tps | 5 | 2,239.72 | 2,266.87 | 21.1422 | 2,214.53 | 2,273.53 |
| decode_s | 5 | 1.0248 | 1.0639 | 0.0462 | 0.9494 | 1.0650 |
| decode_tps | 5 | 124.9020 | 132.9236 | 5.8580 | 120.1880 | 134.8220 |
| client_decode_tps | 5 | 125.3990 | 133.4994 | 5.9403 | 120.5600 | 135.4030 |
| ttc_s | 5 | 1.4912 | 1.5262 | 0.0468 | 1.4105 | 1.5276 |
| prompt_tokens | 5 | 1,024.00 | 1,024.00 | 0 | 1,024.00 | 1,024.00 |
| completion_tokens | 5 | 128.0000 | 128.0000 | 0 | 128.0000 | 128.0000 |
| cached_tokens | 5 | 0 | 0 | 0 | 0 | 0 |
| prompt_len_error | 5 | 0 | 0 | 0 | 0 | 0 |
| vram_peak | 5 | 20,908.80 | 20,916.70 | 4.1777 | 20,908.80 | 20,916.90 |
| vram_baseline | 5 | 20,908.80 | 20,916.70 | 4.4008 | 20,907.70 | 20,916.90 |
| vram_mean | 5 | 20,908.26 | 20,915.08 | 3.8549 | 20,906.47 | 20,916.12 |
| host_used_peak | 5 | 44,942.60 | 45,059.78 | 67.0479 | 44,928.70 | 45,087.30 |
| host_used_baseline | 5 | 44,933.00 | 45,058.36 | 70.7064 | 44,917.60 | 45,087.30 |
| proc_rss_peak | 5 | 38,758.20 | 38,870.60 | 68.5006 | 38,729.50 | 38,870.60 |
| proc_rss_baseline | 5 | 38,747.40 | 38,847.22 | 58.4656 | 38,729.50 | 38,870.60 |
| gpu_power_mean | 5 | 245.4500 | 257.8422 | 7.1659 | 241.1540 | 259.9550 |
| gpu_power_peak | 5 | 314.0000 | 330.6000 | 10.9864 | 306.0000 | 332.0000 |
| gpu_temp_peak | 5 | 58.0000 | 59.0000 | 1.3038 | 56.0000 | 59.0000 |
| gpu_busy_mean | 5 | 93.4550 | 93.8422 | 1.4647 | 90.8500 | 93.8700 |
| cpu_power_mean | 0 | - | - | - | - | - |
| cpu_temp_peak | 5 | 62.7500 | 63.7000 | 1.0062 | 61.2500 | 63.7500 |
| sample_hz | 5 | 15.0200 | 16.2220 | 1.4211 | 12.7700 | 16.4000 |

### 2048:128 - 2K prompt / 128 decode tokens - status ok, success 5/5

| Metric | n | median | p95 | std | min | max |
|---|---|---|---|---|---|---|
| ttft_s | 5 | 0.6900 | 0.7313 | 0.0247 | 0.6795 | 0.7408 |
| prefill_s | 5 | 0.6725 | 0.7160 | 0.0255 | 0.6635 | 0.7257 |
| prefill_tps | 5 | 3,045.35 | 3,083.70 | 107.7720 | 2,822.10 | 3,086.66 |
| decode_s | 5 | 0.9709 | 1.0989 | 0.0864 | 0.9102 | 1.1220 |
| decode_tps | 5 | 131.8360 | 140.4622 | 10.8520 | 114.0820 | 140.6280 |
| client_decode_tps | 5 | 132.7220 | 141.4234 | 11.1037 | 114.3740 | 141.6610 |
| ttc_s | 5 | 1.6478 | 1.7703 | 0.0772 | 1.5813 | 1.7907 |
| prompt_tokens | 5 | 2,048.00 | 2,048.00 | 0 | 2,048.00 | 2,048.00 |
| completion_tokens | 5 | 128.0000 | 128.0000 | 0 | 128.0000 | 128.0000 |
| cached_tokens | 5 | 0 | 0 | 0 | 0 | 0 |
| prompt_len_error | 5 | 0 | 0 | 0 | 0 | 0 |
| vram_peak | 5 | 20,930.20 | 20,952.48 | 13.7308 | 20,924.90 | 20,957.80 |
| vram_baseline | 5 | 20,924.90 | 20,929.14 | 2.7592 | 20,922.80 | 20,930.20 |
| vram_mean | 5 | 20,926.25 | 20,950.55 | 13.4669 | 20,924.90 | 20,956.07 |
| host_used_peak | 5 | 44,957.80 | 44,990.62 | 33.1233 | 44,911.20 | 44,992.80 |
| host_used_baseline | 5 | 44,940.00 | 44,972.44 | 32.6720 | 44,888.60 | 44,976.10 |
| proc_rss_peak | 5 | 38,869.60 | 38,927.60 | 60.7533 | 38,793.60 | 38,942.10 |
| proc_rss_baseline | 5 | 38,800.40 | 38,857.36 | 33.8550 | 38,784.00 | 38,869.60 |
| gpu_power_mean | 5 | 256.3670 | 261.7434 | 10.0407 | 240.3810 | 261.8210 |
| gpu_power_peak | 5 | 340.0000 | 360.4000 | 23.6263 | 304.0000 | 361.0000 |
| gpu_temp_peak | 5 | 61.0000 | 61.0000 | 0.5477 | 60.0000 | 61.0000 |
| gpu_busy_mean | 5 | 93.3210 | 95.4200 | 1.9633 | 91.1900 | 95.6000 |
| cpu_power_mean | 0 | - | - | - | - | - |
| cpu_temp_peak | 5 | 65.1250 | 67.2000 | 1.1792 | 64.5000 | 67.5000 |
| sample_hz | 5 | 16.3400 | 17.3800 | 1.9723 | 12.5800 | 17.3900 |

### 4096:128 - 4K prompt / 128 decode tokens - status ok, success 5/5

| Metric | n | median | p95 | std | min | max |
|---|---|---|---|---|---|---|
| ttft_s | 5 | 1.0426 | 1.0825 | 0.0221 | 1.0353 | 1.0905 |
| prefill_s | 5 | 1.0263 | 1.0659 | 0.0222 | 1.0188 | 1.0741 |
| prefill_tps | 5 | 3,991.04 | 4,015.47 | 82.7019 | 3,813.43 | 4,020.42 |
| decode_s | 5 | 1.0534 | 1.1142 | 0.0834 | 0.9134 | 1.1292 |
| decode_tps | 5 | 121.5110 | 138.4570 | 10.4072 | 113.3550 | 140.1360 |
| client_decode_tps | 5 | 121.9490 | 139.2488 | 10.6073 | 113.6700 | 140.9820 |
| ttc_s | 5 | 2.0774 | 2.1519 | 0.0716 | 1.9923 | 2.1685 |
| prompt_tokens | 5 | 4,096.00 | 4,096.00 | 0 | 4,096.00 | 4,096.00 |
| completion_tokens | 5 | 128.0000 | 128.0000 | 0 | 128.0000 | 128.0000 |
| cached_tokens | 5 | 0 | 0 | 0 | 0 | 0 |
| prompt_len_error | 5 | 0 | 0 | 0 | 0 | 0 |
| vram_peak | 5 | 20,974.70 | 20,990.26 | 9.9188 | 20,970.40 | 20,990.70 |
| vram_baseline | 5 | 20,970.40 | 20,983.64 | 9.0270 | 20,961.90 | 20,986.40 |
| vram_mean | 5 | 20,968.71 | 20,982.96 | 8.0214 | 20,967.00 | 20,983.18 |
| host_used_peak | 5 | 45,135.00 | 45,152.58 | 46.6620 | 45,040.50 | 45,152.70 |
| host_used_baseline | 5 | 45,135.00 | 45,150.14 | 51.9943 | 45,023.90 | 45,152.10 |
| proc_rss_peak | 5 | 39,027.00 | 39,039.90 | 44.2326 | 38,935.60 | 39,039.90 |
| proc_rss_baseline | 5 | 39,027.00 | 39,038.20 | 50.3693 | 38,918.30 | 39,039.90 |
| gpu_power_mean | 5 | 263.9120 | 267.0132 | 2.7676 | 260.3230 | 267.5380 |
| gpu_power_peak | 5 | 335.0000 | 348.6000 | 11.3004 | 323.0000 | 352.0000 |
| gpu_temp_peak | 5 | 63.0000 | 63.0000 | 0.5477 | 62.0000 | 63.0000 |
| gpu_busy_mean | 5 | 95.4570 | 96.5094 | 1.4825 | 92.7100 | 96.7690 |
| cpu_power_mean | 0 | - | - | - | - | - |
| cpu_temp_peak | 5 | 64.6250 | 65.6750 | 1.2235 | 63.0000 | 65.8750 |
| sample_hz | 5 | 16.3100 | 18.0700 | 1.3416 | 15.0300 | 18.2900 |

### 8192:128 - 8K prompt / 128 decode tokens - status ok, success 5/5

| Metric | n | median | p95 | std | min | max |
|---|---|---|---|---|---|---|
| ttft_s | 5 | 1.9239 | 1.9276 | 0.0059 | 1.9137 | 1.9281 |
| prefill_s | 5 | 1.9048 | 1.9084 | 0.0057 | 1.8947 | 1.9089 |
| prefill_tps | 5 | 4,300.71 | 4,321.41 | 12.9846 | 4,291.48 | 4,323.64 |
| decode_s | 5 | 0.9525 | 1.0496 | 0.0711 | 0.8932 | 1.0575 |
| decode_tps | 5 | 134.3830 | 142.9188 | 9.6680 | 121.0400 | 143.3050 |
| client_decode_tps | 5 | 135.0150 | 143.8106 | 9.8544 | 121.4690 | 144.2290 |
| ttc_s | 5 | 2.8669 | 2.9601 | 0.0701 | 2.7994 | 2.9701 |
| prompt_tokens | 5 | 8,192.00 | 8,192.00 | 0 | 8,192.00 | 8,192.00 |
| completion_tokens | 5 | 128.0000 | 128.0000 | 0 | 128.0000 | 128.0000 |
| cached_tokens | 5 | 0 | 0 | 0 | 0 | 0 |
| prompt_len_error | 5 | 0 | 0 | 0 | 0 | 0 |
| vram_peak | 5 | 20,969.20 | 20,975.44 | 13.6227 | 20,942.10 | 20,976.70 |
| vram_baseline | 5 | 20,968.30 | 20,969.60 | 13.1669 | 20,938.90 | 20,969.70 |
| vram_mean | 5 | 20,958.81 | 20,970.13 | 14.3386 | 20,941.43 | 20,970.21 |
| host_used_peak | 5 | 44,961.00 | 45,111.58 | 87.9220 | 44,919.70 | 45,129.30 |
| host_used_baseline | 5 | 44,961.00 | 45,084.06 | 76.9832 | 44,913.00 | 45,094.90 |
| proc_rss_peak | 5 | 39,018.10 | 39,104.20 | 112.5818 | 38,872.10 | 39,108.10 |
| proc_rss_baseline | 5 | 38,878.70 | 39,074.50 | 101.5544 | 38,870.30 | 39,088.60 |
| gpu_power_mean | 5 | 271.1600 | 277.1030 | 4.9383 | 265.1670 | 278.0700 |
| gpu_power_peak | 5 | 349.0000 | 366.0000 | 9.3968 | 345.0000 | 368.0000 |
| gpu_temp_peak | 5 | 64.0000 | 64.0000 | 0.5477 | 63.0000 | 64.0000 |
| gpu_busy_mean | 5 | 96.2160 | 96.7096 | 1.1616 | 93.9580 | 96.7670 |
| cpu_power_mean | 0 | - | - | - | - | - |
| cpu_temp_peak | 5 | 63.3750 | 63.6250 | 0.3708 | 62.7500 | 63.6250 |
| sample_hz | 5 | 16.6700 | 16.8840 | 0.9018 | 15.0000 | 16.8900 |

### 16384:128 - 16K prompt / 128 decode tokens - status ok, success 5/5

| Metric | n | median | p95 | std | min | max |
|---|---|---|---|---|---|---|
| ttft_s | 5 | 3.7311 | 6.9811 | 1.8148 | 3.7106 | 7.7862 |
| prefill_s | 5 | 3.7091 | 6.9586 | 1.8151 | 3.6866 | 7.7639 |
| prefill_tps | 5 | 4,417.24 | 4,443.65 | 1,033.98 | 2,110.28 | 4,444.20 |
| decode_s | 5 | 0.9939 | 1.0708 | 0.0735 | 0.8815 | 1.0830 |
| decode_tps | 5 | 128.7860 | 142.3628 | 9.9423 | 118.1900 | 145.2070 |
| client_decode_tps | 5 | 129.3600 | 143.1850 | 10.1073 | 118.6170 | 146.0810 |
| ttc_s | 5 | 4.7415 | 7.9679 | 1.8089 | 4.5816 | 8.7519 |
| prompt_tokens | 5 | 16,384.00 | 16,384.00 | 0 | 16,384.00 | 16,384.00 |
| completion_tokens | 5 | 128.0000 | 128.0000 | 0 | 128.0000 | 128.0000 |
| cached_tokens | 5 | 0 | 0 | 0 | 0 | 0 |
| prompt_len_error | 5 | 0 | 0 | 0 | 0 | 0 |
| vram_peak | 5 | 20,962.00 | 20,968.00 | 13.9104 | 20,941.00 | 20,968.00 |
| vram_baseline | 5 | 20,941.00 | 20,966.38 | 14.0946 | 20,936.80 | 20,968.00 |
| vram_mean | 5 | 20,944.52 | 20,962.30 | 11.1256 | 20,936.93 | 20,965.46 |
| host_used_peak | 5 | 45,060.40 | 45,104.24 | 39.2348 | 45,015.20 | 45,106.40 |
| host_used_baseline | 5 | 45,060.40 | 45,095.34 | 36.0593 | 45,015.20 | 45,095.60 |
| proc_rss_peak | 5 | 39,055.90 | 39,067.20 | 11.8189 | 39,038.60 | 39,067.20 |
| proc_rss_baseline | 5 | 39,055.90 | 39,065.66 | 10.5011 | 39,038.60 | 39,067.20 |
| gpu_power_mean | 5 | 277.4750 | 279.7942 | 39.4889 | 188.9230 | 280.1360 |
| gpu_power_peak | 5 | 379.0000 | 381.0000 | 8.2341 | 364.0000 | 381.0000 |
| gpu_temp_peak | 5 | 65.0000 | 65.0000 | 0.5477 | 64.0000 | 65.0000 |
| gpu_busy_mean | 5 | 96.0000 | 96.7938 | 7.5931 | 79.3450 | 96.8780 |
| cpu_power_mean | 0 | - | - | - | - | - |
| cpu_temp_peak | 5 | 64.5000 | 78.2000 | 7.0347 | 63.8750 | 80.2500 |
| sample_hz | 5 | 17.1000 | 17.3660 | 0.6210 | 16.0900 | 17.3700 |

### 32768:128 - 32K prompt / 128 decode tokens - status ok, success 5/5

| Metric | n | median | p95 | std | min | max |
|---|---|---|---|---|---|---|
| ttft_s | 5 | 7.3868 | 14.1887 | 3.5141 | 7.3417 | 14.5246 |
| prefill_s | 5 | 7.3534 | 14.1589 | 3.5149 | 7.3126 | 14.4950 |
| prefill_tps | 5 | 4,456.17 | 4,479.70 | 1,134.09 | 2,260.64 | 4,481.03 |
| decode_s | 5 | 1.1476 | 1.2090 | 0.0787 | 1.0099 | 1.2178 |
| decode_tps | 5 | 109.0290 | 124.4550 | 8.4980 | 105.1080 | 126.7450 |
| client_decode_tps | 5 | 109.3190 | 124.9770 | 8.6157 | 105.3630 | 127.2990 |
| ttc_s | 5 | 8.5478 | 15.2947 | 3.5096 | 8.3852 | 15.6231 |
| prompt_tokens | 5 | 32,768.00 | 32,768.00 | 0 | 32,768.00 | 32,768.00 |
| completion_tokens | 5 | 128.0000 | 128.0000 | 1.3416 | 125.0000 | 128.0000 |
| cached_tokens | 5 | 0 | 0 | 0 | 0 | 0 |
| prompt_len_error | 5 | 0 | 0 | 0 | 0 | 0 |
| vram_peak | 5 | 20,938.20 | 20,946.26 | 4.6414 | 20,936.10 | 20,948.00 |
| vram_baseline | 5 | 20,936.10 | 20,937.78 | 2.2983 | 20,931.90 | 20,938.20 |
| vram_mean | 5 | 20,936.86 | 20,937.43 | 1.0681 | 20,934.85 | 20,937.57 |
| host_used_peak | 5 | 45,435.10 | 45,449.62 | 55.3885 | 45,316.40 | 45,451.20 |
| host_used_baseline | 5 | 45,421.70 | 45,447.68 | 214.5710 | 44,941.30 | 45,451.20 |
| proc_rss_peak | 5 | 39,516.00 | 39,544.80 | 19.3103 | 39,505.80 | 39,544.80 |
| proc_rss_baseline | 5 | 39,501.90 | 39,539.04 | 160.0544 | 39,153.20 | 39,544.80 |
| gpu_power_mean | 5 | 277.6730 | 281.5192 | 47.3239 | 174.8840 | 282.2890 |
| gpu_power_peak | 5 | 403.0000 | 436.6000 | 38.8162 | 342.0000 | 440.0000 |
| gpu_temp_peak | 5 | 65.0000 | 65.8000 | 1.0954 | 63.0000 | 66.0000 |
| gpu_busy_mean | 5 | 97.1110 | 97.2106 | 15.3137 | 62.9480 | 97.2180 |
| cpu_power_mean | 0 | - | - | - | - | - |
| cpu_temp_peak | 5 | 66.3750 | 84.1750 | 9.6394 | 65.7500 | 84.5000 |
| sample_hz | 5 | 17.0300 | 17.4700 | 0.4587 | 16.3000 | 17.5700 |

### 65536:128 - 64K prompt / 128 decode tokens - status ok, success 5/5

| Metric | n | median | p95 | std | min | max |
|---|---|---|---|---|---|---|
| ttft_s | 5 | 14.9183 | 14.9987 | 0.0678 | 14.8255 | 15.0159 |
| prefill_s | 5 | 14.8757 | 14.9536 | 0.0697 | 14.7757 | 14.9718 |
| prefill_tps | 5 | 4,405.57 | 4,430.23 | 20.6390 | 4,377.30 | 4,435.39 |
| decode_s | 5 | 1.1790 | 1.2872 | 0.0732 | 1.1053 | 1.3068 |
| decode_tps | 5 | 102.2350 | 108.9438 | 5.5296 | 97.6340 | 109.0380 |
| client_decode_tps | 5 | 102.4930 | 109.2604 | 5.2818 | 98.1490 | 109.3550 |
| ttc_s | 5 | 16.0918 | 16.1940 | 0.0762 | 16.0004 | 16.2124 |
| prompt_tokens | 5 | 65,536.00 | 65,536.00 | 0 | 65,536.00 | 65,536.00 |
| completion_tokens | 5 | 128.0000 | 128.0000 | 7.0711 | 113.0000 | 128.0000 |
| cached_tokens | 5 | 0 | 0 | 0 | 0 | 0 |
| prompt_len_error | 5 | 0 | 0 | 0 | 0 | 0 |
| vram_peak | 5 | 20,937.30 | 20,938.98 | 3.0871 | 20,932.70 | 20,939.20 |
| vram_baseline | 5 | 20,932.20 | 20,937.02 | 6.2971 | 20,921.00 | 20,938.10 |
| vram_mean | 5 | 20,930.06 | 20,933.80 | 5.2474 | 20,920.79 | 20,934.03 |
| host_used_peak | 5 | 48,236.90 | 48,325.30 | 593.8281 | 46,946.50 | 48,332.50 |
| host_used_baseline | 5 | 48,215.00 | 48,325.30 | 1,234.68 | 45,464.00 | 48,332.50 |
| proc_rss_peak | 5 | 42,432.90 | 42,437.70 | 615.9154 | 41,052.30 | 42,438.90 |
| proc_rss_baseline | 5 | 42,418.10 | 42,431.52 | 1,192.32 | 39,710.50 | 42,432.90 |
| gpu_power_mean | 5 | 284.6210 | 287.1736 | 5.6520 | 273.0010 | 287.7950 |
| gpu_power_peak | 5 | 396.0000 | 421.6000 | 15.3948 | 386.0000 | 426.0000 |
| gpu_temp_peak | 5 | 67.0000 | 67.0000 | 0.4472 | 66.0000 | 67.0000 |
| gpu_busy_mean | 5 | 97.6290 | 97.9854 | 1.6547 | 94.0390 | 98.0350 |
| cpu_power_mean | 0 | - | - | - | - | - |
| cpu_temp_peak | 5 | 68.6250 | 76.4250 | 4.2524 | 67.3750 | 77.5000 |
| sample_hz | 5 | 16.4600 | 17.2120 | 0.6082 | 15.6800 | 17.3800 |

### 131072:128 - 128K prompt / 128 decode tokens - status ok, success 5/5

| Metric | n | median | p95 | std | min | max |
|---|---|---|---|---|---|---|
| ttft_s | 5 | 31.5413 | 32.0221 | 0.3114 | 31.3571 | 32.1386 |
| prefill_s | 5 | 31.4690 | 31.9506 | 0.3124 | 31.2830 | 32.0673 |
| prefill_tps | 5 | 4,165.11 | 4,188.26 | 40.7450 | 4,087.40 | 4,189.88 |
| decode_s | 5 | 1.2586 | 1.4202 | 0.1300 | 1.0969 | 1.4573 |
| decode_tps | 5 | 101.7000 | 114.3942 | 10.3430 | 87.8340 | 116.6920 |
| client_decode_tps | 5 | 101.9520 | 114.8312 | 10.4766 | 87.9270 | 117.1640 |
| ttc_s | 5 | 32.8005 | 33.4275 | 0.4364 | 32.4418 | 33.5838 |
| prompt_tokens | 5 | 131,072.00 | 131,072.00 | 0 | 131,072.00 | 131,072.00 |
| completion_tokens | 5 | 128.0000 | 128.0000 | 0 | 128.0000 | 128.0000 |
| cached_tokens | 5 | 0 | 0 | 0 | 0 | 0 |
| prompt_len_error | 5 | 0 | 0 | 0 | 0 | 0 |
| vram_peak | 5 | 20,941.00 | 20,958.50 | 13.0887 | 20,929.10 | 20,960.20 |
| vram_baseline | 5 | 20,926.70 | 20,936.92 | 9.0536 | 20,913.70 | 20,938.90 |
| vram_mean | 5 | 20,928.37 | 20,943.61 | 12.0490 | 20,917.49 | 20,945.32 |
| host_used_peak | 5 | 50,839.80 | 51,778.08 | 1,122.38 | 49,029.60 | 51,904.50 |
| host_used_baseline | 5 | 50,153.20 | 51,216.04 | 1,277.44 | 48,209.30 | 51,270.90 |
| proc_rss_peak | 5 | 45,189.20 | 45,883.80 | 893.5305 | 43,657.00 | 46,028.50 |
| proc_rss_baseline | 5 | 44,711.20 | 45,294.12 | 1,091.17 | 42,758.60 | 45,305.00 |
| gpu_power_mean | 5 | 282.3000 | 285.7078 | 2.8954 | 279.5020 | 285.9170 |
| gpu_power_peak | 5 | 402.0000 | 415.8000 | 9.4446 | 392.0000 | 418.0000 |
| gpu_temp_peak | 5 | 67.0000 | 67.8000 | 0.4472 | 67.0000 | 68.0000 |
| gpu_busy_mean | 5 | 97.3740 | 97.6696 | 0.7699 | 95.9220 | 97.7000 |
| cpu_power_mean | 0 | - | - | - | - | - |
| cpu_temp_peak | 5 | 70.3750 | 71.2250 | 0.7726 | 69.2500 | 71.3750 |
| sample_hz | 5 | 16.7500 | 16.9640 | 0.3144 | 16.1900 | 17.0000 |

### 262144:128 - 256K prompt / 128 decode tokens - status ok, success 5/5

| Metric | n | median | p95 | std | min | max |
|---|---|---|---|---|---|---|
| ttft_s | 5 | 79.2046 | 85.6073 | 5.2980 | 72.7449 | 85.7959 |
| prefill_s | 5 | 79.0737 | 85.4594 | 5.2938 | 72.6106 | 85.6452 |
| prefill_tps | 5 | 3,315.19 | 3,556.97 | 221.7860 | 3,060.81 | 3,610.27 |
| decode_s | 5 | 1.2411 | 1.3903 | 0.0910 | 1.1874 | 1.3950 |
| decode_tps | 5 | 103.1340 | 106.8894 | 6.9598 | 91.7560 | 107.7990 |
| client_decode_tps | 5 | 103.5080 | 107.2588 | 7.0525 | 91.9410 | 108.1700 |
| ttc_s | 5 | 80.5633 | 86.8348 | 5.2986 | 73.9197 | 87.0237 |
| prompt_tokens | 5 | 262,144.00 | 262,144.00 | 0 | 262,144.00 | 262,144.00 |
| completion_tokens | 5 | 128.0000 | 128.0000 | 0 | 128.0000 | 128.0000 |
| cached_tokens | 5 | 0 | 0 | 0 | 0 | 0 |
| prompt_len_error | 5 | 0 | 0 | 0 | 0 | 0 |
| vram_peak | 5 | 20,994.40 | 21,117.16 | 86.7181 | 20,932.90 | 21,145.30 |
| vram_baseline | 5 | 20,930.00 | 20,932.26 | 4.9993 | 20,921.20 | 20,932.30 |
| vram_mean | 5 | 20,938.51 | 20,954.79 | 15.1610 | 20,920.65 | 20,956.88 |
| host_used_peak | 5 | 53,842.20 | 53,939.24 | 757.5594 | 52,185.60 | 53,945.30 |
| host_used_baseline | 5 | 53,701.50 | 53,939.06 | 1,366.57 | 50,817.40 | 53,945.20 |
| proc_rss_peak | 5 | 47,183.30 | 47,385.54 | 608.6666 | 45,915.60 | 47,412.00 |
| proc_rss_baseline | 5 | 47,157.90 | 47,366.26 | 1,017.74 | 45,019.90 | 47,412.00 |
| gpu_power_mean | 5 | 255.2770 | 273.3634 | 12.7787 | 242.4390 | 276.9130 |
| gpu_power_peak | 5 | 417.0000 | 455.8000 | 24.1930 | 398.0000 | 459.0000 |
| gpu_temp_peak | 5 | 67.0000 | 68.0000 | 0.5477 | 67.0000 | 68.0000 |
| gpu_busy_mean | 5 | 86.7050 | 93.0844 | 4.3948 | 82.6300 | 94.4150 |
| cpu_power_mean | 0 | - | - | - | - | - |
| cpu_temp_peak | 5 | 71.5000 | 76.2750 | 2.6407 | 71.1250 | 77.3750 |
| sample_hz | 5 | 17.0900 | 17.4820 | 0.6284 | 15.9200 | 17.5100 |

### 524288:128 - 512K prompt / 128 decode tokens - status ok, success 5/5

| Metric | n | median | p95 | std | min | max |
|---|---|---|---|---|---|---|
| ttft_s | 5 | 208.5183 | 220.2904 | 9.4674 | 198.3795 | 220.8658 |
| prefill_s | 5 | 208.2672 | 220.0445 | 9.4667 | 198.1324 | 220.6209 |
| prefill_tps | 5 | 2,517.38 | 2,632.25 | 113.1122 | 2,376.42 | 2,646.15 |
| decode_s | 5 | 1.4056 | 1.4697 | 0.0426 | 1.3750 | 1.4771 |
| decode_tps | 5 | 91.0640 | 92.9940 | 2.6875 | 86.6560 | 93.0910 |
| client_decode_tps | 5 | 91.3770 | 93.3188 | 2.7359 | 86.8390 | 93.4190 |
| ttc_s | 5 | 209.8785 | 221.6625 | 9.4344 | 199.8422 | 222.2333 |
| prompt_tokens | 5 | 524,288.00 | 524,288.00 | 0 | 524,288.00 | 524,288.00 |
| completion_tokens | 5 | 128.0000 | 128.0000 | 0 | 128.0000 | 128.0000 |
| cached_tokens | 5 | 0 | 0 | 0 | 0 | 0 |
| prompt_len_error | 5 | 0 | 0 | 0 | 0 | 0 |
| vram_peak | 5 | 21,189.50 | 21,221.22 | 39.5762 | 21,120.40 | 21,224.90 |
| vram_baseline | 5 | 21,165.80 | 21,173.28 | 43.7527 | 21,071.70 | 21,174.60 |
| vram_mean | 5 | 21,128.16 | 21,186.71 | 43.4353 | 21,075.91 | 21,194.67 |
| host_used_peak | 5 | 58,707.80 | 59,464.08 | 1,088.85 | 56,691.50 | 59,630.20 |
| host_used_baseline | 5 | 58,164.20 | 58,695.58 | 2,161.85 | 53,592.10 | 58,695.70 |
| proc_rss_peak | 5 | 49,237.70 | 49,702.24 | 402.9533 | 48,775.50 | 49,724.50 |
| proc_rss_baseline | 5 | 48,987.90 | 49,518.28 | 1,073.11 | 46,833.50 | 49,607.00 |
| gpu_power_mean | 5 | 239.3270 | 251.7632 | 8.2053 | 233.5400 | 253.2250 |
| gpu_power_peak | 5 | 442.0000 | 465.2000 | 17.9444 | 422.0000 | 469.0000 |
| gpu_temp_peak | 5 | 68.0000 | 68.0000 | 0.4472 | 67.0000 | 68.0000 |
| gpu_busy_mean | 5 | 81.5340 | 86.1704 | 3.2645 | 79.0360 | 86.8810 |
| cpu_power_mean | 0 | - | - | - | - | - |
| cpu_temp_peak | 5 | 72.6250 | 73.5000 | 1.2612 | 70.8750 | 73.6250 |
| sample_hz | 5 | 17.2700 | 17.7440 | 0.4426 | 16.6300 | 17.7900 |

### 1048576:128 - 1M prompt / 128 decode tokens - status failed, success 0/5

| Metric | n | median | p95 | std | min | max |
|---|---|---|---|---|---|---|
| ttft_s | 0 | - | - | - | - | - |
| prefill_s | 0 | - | - | - | - | - |
| prefill_tps | 0 | - | - | - | - | - |
| decode_s | 0 | - | - | - | - | - |
| decode_tps | 0 | - | - | - | - | - |
| client_decode_tps | 0 | - | - | - | - | - |
| ttc_s | 0 | - | - | - | - | - |
| prompt_tokens | 0 | - | - | - | - | - |
| completion_tokens | 0 | - | - | - | - | - |
| cached_tokens | 0 | - | - | - | - | - |
| prompt_len_error | 0 | - | - | - | - | - |
| vram_peak | 0 | - | - | - | - | - |
| vram_baseline | 0 | - | - | - | - | - |
| vram_mean | 0 | - | - | - | - | - |
| host_used_peak | 0 | - | - | - | - | - |
| host_used_baseline | 0 | - | - | - | - | - |
| proc_rss_peak | 0 | - | - | - | - | - |
| proc_rss_baseline | 0 | - | - | - | - | - |
| gpu_power_mean | 0 | - | - | - | - | - |
| gpu_power_peak | 0 | - | - | - | - | - |
| gpu_temp_peak | 0 | - | - | - | - | - |
| gpu_busy_mean | 0 | - | - | - | - | - |
| cpu_power_mean | 0 | - | - | - | - | - |
| cpu_temp_peak | 0 | - | - | - | - | - |
| sample_hz | 0 | - | - | - | - | - |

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

## All runs (warm-up and measured)

| Seq | Context | Phase | Rep | Result | Prompt tok | Err | Completion | Finish | Retries | TTFT s | Prefill t/s | Decode t/s | TTC s | VRAM MB | GPU W | Samples | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1K | warmup | 0 | ok | 1,024 | 0 | 128 | length | 0 | 0.490 | 2,155 | 128.7 | 1.474 | 20,917 | 236.5 | 25 | - |
| 2 | 1K | measure | 0 | ok | 1,024 | 0 | 128 | length | 0 | 0.473 | 2,236 | 120.2 | 1.528 | 20,917 | 249.4 | 23 | - |
| 3 | 1K | measure | 1 | ok | 1,024 | 0 | 128 | length | 0 | 0.478 | 2,215 | 124.9 | 1.491 | 20,916 | 260.0 | 22 | - |
| 4 | 1K | measure | 2 | ok | 1,024 | 0 | 128 | length | 1 | 0.472 | 2,240 | 134.8 | 1.411 | 20,909 | 245.3 | 45 | - |
| 5 | 1K | measure | 3 | ok | 1,024 | 0 | 128 | length | 0 | 0.472 | 2,240 | 120.8 | 1.521 | 20,909 | 241.2 | 26 | - |
| 6 | 1K | measure | 4 | ok | 1,024 | 0 | 128 | length | 0 | 0.466 | 2,274 | 125.3 | 1.476 | 20,909 | 245.4 | 20 | - |
| 12 | 2K | warmup | 0 | ok | 2,048 | 0 | 128 | length | 0 | 0.672 | 3,119 | 116.2 | 1.762 | 20,925 | 240.6 | 24 | - |
| 13 | 2K | measure | 0 | ok | 2,048 | 0 | 128 | length | 0 | 0.679 | 3,087 | 114.1 | 1.791 | 20,925 | 261.4 | 30 | - |
| 14 | 2K | measure | 1 | ok | 2,048 | 0 | 128 | length | 0 | 0.690 | 3,045 | 131.8 | 1.648 | 20,925 | 256.4 | 30 | - |
| 15 | 2K | measure | 2 | ok | 2,048 | 0 | 128 | length | 0 | 0.684 | 3,072 | 140.6 | 1.581 | 20,931 | 240.4 | 21 | - |
| 16 | 2K | measure | 3 | ok | 2,048 | 0 | 128 | length | 0 | 0.693 | 3,024 | 127.2 | 1.688 | 20,930 | 261.8 | 28 | - |
| 17 | 2K | measure | 4 | ok | 2,048 | 0 | 128 | length | 0 | 0.741 | 2,822 | 139.8 | 1.646 | 20,958 | 243.8 | 30 | - |
| 23 | 4K | warmup | 0 | ok | 4,096 | 0 | 128 | length | 0 | 1.057 | 3,939 | 134.3 | 1.998 | 20,962 | 251.9 | 37 | - |
| 24 | 4K | measure | 0 | ok | 4,096 | 0 | 128 | length | 0 | 1.050 | 3,965 | 113.4 | 2.168 | 20,975 | 264.9 | 35 | - |
| 25 | 4K | measure | 1 | ok | 4,096 | 0 | 128 | length | 0 | 1.042 | 3,996 | 131.7 | 2.002 | 20,991 | 263.9 | 34 | - |
| 26 | 4K | measure | 2 | ok | 4,096 | 0 | 128 | length | 0 | 1.043 | 3,991 | 121.4 | 2.086 | 20,988 | 267.5 | 39 | - |
| 27 | 4K | measure | 3 | ok | 4,096 | 0 | 128 | length | 0 | 1.035 | 4,020 | 121.5 | 2.077 | 20,970 | 262.0 | 35 | - |
| 28 | 4K | measure | 4 | ok | 4,096 | 0 | 128 | length | 0 | 1.091 | 3,813 | 140.1 | 1.992 | 20,970 | 260.3 | 31 | - |
| 34 | 8K | warmup | 0 | ok | 8,192 | 0 | 128 | length | 0 | 1.917 | 4,321 | 131.1 | 2.882 | 20,970 | 269.0 | 52 | - |
| 35 | 8K | measure | 0 | ok | 8,192 | 0 | 128 | length | 0 | 1.918 | 4,312 | 143.3 | 2.799 | 20,977 | 278.1 | 43 | - |
| 36 | 8K | measure | 1 | ok | 8,192 | 0 | 128 | length | 0 | 1.924 | 4,301 | 121.0 | 2.970 | 20,970 | 273.2 | 51 | - |
| 37 | 8K | measure | 2 | ok | 8,192 | 0 | 128 | length | 0 | 1.914 | 4,324 | 125.7 | 2.920 | 20,969 | 268.1 | 46 | - |
| 38 | 8K | measure | 3 | ok | 8,192 | 0 | 128 | length | 0 | 1.926 | 4,297 | 134.4 | 2.867 | 20,958 | 271.2 | 50 | - |
| 39 | 8K | measure | 4 | ok | 8,192 | 0 | 128 | length | 0 | 1.928 | 4,291 | 141.4 | 2.822 | 20,942 | 265.2 | 48 | - |
| 45 | 16K | warmup | 0 | ok | 16,384 | 0 | 128 | length | 0 | 3.718 | 4,434 | 133.6 | 4.664 | 20,940 | 275.6 | 83 | - |
| 46 | 16K | measure | 0 | ok | 16,384 | 0 | 128 | length | 0 | 3.712 | 4,441 | 145.2 | 4.582 | 20,941 | 280.1 | 81 | - |
| 47 | 16K | measure | 1 | ok | 16,384 | 0 | 128 | length | 0 | 3.731 | 4,417 | 125.2 | 4.742 | 20,941 | 278.4 | 82 | - |
| 48 | 16K | measure | 2 | ok | 16,384 | 0 | 128 | length | 0 | 3.761 | 4,384 | 118.2 | 4.832 | 20,968 | 277.5 | 80 | - |
| 49 | 16K | measure | 3 | ok | 16,384 | 0 | 128 | length | 0 | 7.786 | 2,110 | 131.0 | 8.752 | 20,968 | 188.9 | 142 | - |
| 50 | 16K | measure | 4 | ok | 16,384 | 0 | 128 | length | 0 | 3.711 | 4,444 | 128.8 | 4.693 | 20,962 | 271.7 | 82 | - |
| 56 | 32K | warmup | 0 | ok | 32,768 | 0 | 128 | length | 0 | 9.139 | 3,597 | 116.0 | 10.231 | 20,940 | 250.3 | 167 | - |
| 57 | 32K | measure | 0 | ok | 32,768 | 0 | 125 | stop | 2 | 12.845 | 2,557 | 108.9 | 13.981 | 20,948 | 222.9 | 583 | generation stopped early at 125 of 128 tokens (finish_reason=stop) |
| 58 | 32K | measure | 1 | ok | 32,768 | 0 | 128 | length | 0 | 14.525 | 2,261 | 115.3 | 15.623 | 20,939 | 174.9 | 267 | - |
| 59 | 32K | measure | 2 | ok | 32,768 | 0 | 128 | length | 2 | 7.342 | 4,481 | 105.1 | 8.548 | 20,936 | 278.4 | 434 | - |
| 60 | 32K | measure | 3 | ok | 32,768 | 0 | 128 | length | 0 | 7.387 | 4,456 | 126.7 | 8.385 | 20,938 | 282.3 | 149 | - |
| 61 | 32K | measure | 4 | ok | 32,768 | 0 | 128 | length | 0 | 7.356 | 4,474 | 109.0 | 8.518 | 20,938 | 277.7 | 147 | - |
| 67 | 64K | warmup | 0 | ok | 65,536 | 0 | 128 | length | 0 | 14.900 | 4,412 | 118.5 | 15.969 | 20,931 | 286.4 | 280 | - |
| 68 | 64K | measure | 0 | ok | 65,536 | 0 | 118 | stop | 2 | 15.016 | 4,377 | 97.6 | 16.212 | 20,939 | 273.0 | 845 | generation stopped early at 118 of 128 tokens (finish_reason=stop) |
| 69 | 64K | measure | 1 | ok | 65,536 | 0 | 113 | stop | 2 | 14.907 | 4,410 | 102.2 | 16.000 | 20,938 | 283.1 | 792 | generation stopped early at 113 of 128 tokens (finish_reason=stop) |
| 70 | 64K | measure | 2 | ok | 65,536 | 0 | 128 | length | 1 | 14.918 | 4,406 | 108.6 | 16.085 | 20,937 | 284.7 | 520 | - |
| 71 | 64K | measure | 3 | ok | 65,536 | 0 | 128 | length | 0 | 14.825 | 4,435 | 97.9 | 16.120 | 20,933 | 284.6 | 282 | - |
| 72 | 64K | measure | 4 | ok | 65,536 | 0 | 128 | length | 0 | 14.930 | 4,404 | 109.0 | 16.092 | 20,933 | 287.8 | 254 | - |
| 78 | 128K | warmup | 0 | ok | 131,072 | 0 | 128 | length | 0 | 31.227 | 4,207 | 107.2 | 32.408 | 20,951 | 284.6 | 553 | - |
| 79 | 128K | measure | 0 | ok | 131,072 | 0 | 128 | length | 0 | 31.556 | 4,163 | 101.7 | 32.802 | 20,952 | 284.9 | 551 | - |
| 80 | 128K | measure | 1 | ok | 131,072 | 0 | 128 | length | 0 | 31.541 | 4,165 | 100.6 | 32.800 | 20,960 | 282.3 | 553 | - |
| 81 | 128K | measure | 2 | ok | 131,072 | 0 | 128 | length | 0 | 32.139 | 4,087 | 87.8 | 33.584 | 20,941 | 279.8 | 545 | - |
| 82 | 128K | measure | 3 | ok | 131,072 | 0 | 128 | length | 1 | 31.357 | 4,190 | 116.7 | 32.442 | 20,929 | 279.5 | 1108 | - |
| 83 | 128K | measure | 4 | ok | 131,072 | 0 | 128 | length | 0 | 31.417 | 4,182 | 105.2 | 32.622 | 20,932 | 285.9 | 556 | - |
| 89 | 256K | warmup | 0 | ok | 262,144 | 0 | 128 | length | 0 | 77.388 | 3,394 | 95.8 | 78.711 | 20,950 | 263.9 | 1344 | - |
| 90 | 256K | measure | 0 | ok | 262,144 | 0 | 128 | length | 0 | 84.853 | 3,094 | 103.3 | 86.079 | 20,933 | 250.9 | 1372 | - |
| 91 | 256K | measure | 1 | ok | 262,144 | 0 | 128 | length | 0 | 85.796 | 3,061 | 103.1 | 87.024 | 20,994 | 242.4 | 1513 | - |
| 92 | 256K | measure | 2 | ok | 262,144 | 0 | 128 | length | 0 | 72.745 | 3,610 | 107.8 | 73.920 | 20,933 | 276.9 | 1264 | - |
| 93 | 256K | measure | 3 | ok | 262,144 | 0 | 128 | length | 0 | 78.543 | 3,344 | 91.8 | 79.925 | 21,005 | 259.2 | 1367 | - |
| 94 | 256K | measure | 4 | ok | 262,144 | 0 | 128 | length | 0 | 79.205 | 3,315 | 93.3 | 80.563 | 21,145 | 255.3 | 1411 | - |
| 100 | 512K | warmup | 0 | ok | 524,288 | 0 | 128 | length | 0 | 165.859 | 3,166 | 90.6 | 167.255 | 21,143 | 287.0 | 2911 | - |
| 101 | 512K | measure | 0 | ok | 524,288 | 0 | 128 | length | 0 | 220.866 | 2,376 | 92.6 | 222.233 | 21,120 | 234.8 | 3697 | - |
| 102 | 512K | measure | 1 | ok | 524,288 | 0 | 128 | length | 0 | 203.718 | 2,577 | 88.9 | 205.142 | 21,206 | 245.9 | 3515 | - |
| 103 | 512K | measure | 2 | ok | 524,288 | 0 | 128 | length | 0 | 217.989 | 2,408 | 91.1 | 219.379 | 21,225 | 233.5 | 3854 | - |
| 104 | 512K | measure | 3 | ok | 524,288 | 0 | 128 | length | 0 | 198.380 | 2,646 | 86.7 | 199.842 | 21,190 | 253.2 | 3454 | - |
| 105 | 512K | measure | 4 | ok | 524,288 | 0 | 128 | length | 0 | 208.518 | 2,517 | 93.1 | 209.879 | 21,181 | 239.3 | 3735 | - |
| 111 | 1M | warmup | 0 | FAIL (context_overflow) | - | - | - | - | 0 | - | - | - | - | 21,049 | 36.8 | 6 | - |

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

## NIAH trials

| Context | Depth | Actual depth | Result | Prompt tok | Completion | TTFT s | TTC s | Error | Answer |
|---|---|---|---|---|---|---|---|---|---|
| 1K | 0% | 4% | pass | 1,024 | 10 | 0.47 | 0.54 | - | emerald-cipher-9269 |
| 1K | 25% | 28% | pass | 1,024 | 10 | 0.47 | 0.53 | - | emerald-cipher-9269 |
| 1K | 50% | 54% | pass | 1,024 | 10 | 0.53 | 0.58 | - | emerald-cipher-9269 |
| 1K | 75% | 80% | pass | 1,024 | 10 | 0.56 | 0.61 | - | emerald-cipher-9269 |
| 1K | 100% | 99% | pass | 1,024 | 10 | 0.53 | 0.58 | - | emerald-cipher-9269 |
| 2K | 0% | 2% | pass | 2,049 | 10 | 0.75 | 0.81 | - | emerald-cipher-9269 |
| 2K | 25% | 27% | pass | 2,048 | 10 | 0.74 | 0.79 | - | emerald-cipher-9269 |
| 2K | 50% | 52% | pass | 2,048 | 10 | 0.75 | 0.81 | - | emerald-cipher-9269 |
| 2K | 75% | 78% | pass | 2,048 | 10 | 0.73 | 0.79 | - | emerald-cipher-9269 |
| 2K | 100% | 99% | pass | 2,048 | 10 | 0.74 | 0.80 | - | emerald-cipher-9269 |
| 4K | 0% | 1% | pass | 4,096 | 10 | 1.07 | 1.13 | - | emerald-cipher-9269 |
| 4K | 25% | 26% | pass | 4,096 | 10 | 1.05 | 1.11 | - | emerald-cipher-9269 |
| 4K | 50% | 51% | pass | 4,096 | 10 | 1.07 | 1.13 | - | emerald-cipher-9269 |
| 4K | 75% | 77% | pass | 4,096 | 10 | 1.04 | 1.09 | - | emerald-cipher-9269 |
| 4K | 100% | 100% | pass | 4,096 | 10 | 1.04 | 1.09 | - | emerald-cipher-9269 |
| 8K | 0% | 0% | pass | 8,192 | 10 | 1.98 | 2.04 | - | emerald-cipher-9269 |
| 8K | 25% | 26% | pass | 8,192 | 10 | 1.93 | 1.99 | - | emerald-cipher-9269 |
| 8K | 50% | 51% | pass | 8,192 | 10 | 1.93 | 1.99 | - | emerald-cipher-9269 |
| 8K | 75% | 76% | pass | 8,192 | 10 | 1.93 | 1.98 | - | emerald-cipher-9269 |
| 8K | 100% | 100% | pass | 8,192 | 10 | 1.92 | 1.98 | - | emerald-cipher-9269 |
| 16K | 0% | 0% | pass | 16,384 | 10 | 3.70 | 3.76 | - | emerald-cipher-9269 |
| 16K | 25% | 25% | pass | 16,384 | 10 | 6.21 | 6.27 | - | emerald-cipher-9269 |
| 16K | 50% | 50% | pass | 16,384 | 10 | 3.72 | 3.78 | - | emerald-cipher-9269 |
| 16K | 75% | 75% | pass | 16,384 | 10 | 3.69 | 3.74 | - | emerald-cipher-9269 |
| 16K | 100% | 100% | pass | 16,384 | 10 | 3.70 | 3.75 | - | emerald-cipher-9269 |
| 32K | 0% | 0% | pass | 32,768 | 10 | 7.35 | 7.41 | - | emerald-cipher-9269 |
| 32K | 25% | 25% | pass | 32,768 | 10 | 7.39 | 7.44 | - | emerald-cipher-9269 |
| 32K | 50% | 50% | pass | 32,768 | 10 | 8.11 | 8.16 | - | emerald-cipher-9269 |
| 32K | 75% | 75% | pass | 32,768 | 10 | 8.75 | 8.80 | - | emerald-cipher-9269 |
| 32K | 100% | 100% | pass | 32,768 | 10 | 7.35 | 7.40 | - | emerald-cipher-9269 |
| 64K | 0% | 0% | pass | 65,536 | 10 | 14.97 | 15.03 | - | emerald-cipher-9269 |
| 64K | 25% | 25% | pass | 65,536 | 10 | 14.93 | 14.99 | - | emerald-cipher-9269 |
| 64K | 50% | 50% | pass | 65,536 | 10 | 14.87 | 14.92 | - | emerald-cipher-9269 |
| 64K | 75% | 75% | pass | 65,536 | 10 | 14.90 | 14.96 | - | emerald-cipher-9269 |
| 64K | 100% | 100% | pass | 65,536 | 10 | 14.95 | 15.00 | - | emerald-cipher-9269 |
| 128K | 0% | 0% | pass | 131,072 | 10 | 36.26 | 36.32 | - | emerald-cipher-9269 |
| 128K | 25% | 25% | pass | 131,072 | 10 | 31.69 | 31.75 | - | emerald-cipher-9269 |
| 128K | 50% | 50% | pass | 131,072 | 10 | 31.39 | 31.45 | - | emerald-cipher-9269 |
| 128K | 75% | 75% | pass | 131,072 | 10 | 33.23 | 33.29 | - | emerald-cipher-9269 |
| 128K | 100% | 100% | pass | 131,072 | 10 | 31.31 | 31.37 | - | emerald-cipher-9269 |
| 256K | 0% | 0% | pass | 262,144 | 10 | 69.62 | 69.68 | - | emerald-cipher-9269 |
| 256K | 25% | 25% | pass | 262,144 | 10 | 87.31 | 87.37 | - | emerald-cipher-9269 |
| 256K | 50% | 50% | pass | 262,144 | 10 | 69.48 | 69.53 | - | emerald-cipher-9269 |
| 256K | 75% | 75% | pass | 262,144 | 10 | 69.46 | 69.52 | - | emerald-cipher-9269 |
| 256K | 100% | 100% | pass | 262,144 | 10 | 74.60 | 74.66 | - | emerald-cipher-9269 |
| 512K | 0% | 0% | pass | 524,288 | 10 | 190.32 | 190.47 | - | emerald-cipher-9269 |
| 512K | 25% | 25% | pass | 524,288 | 10 | 244.25 | 244.32 | - | emerald-cipher-9269 |
| 512K | 50% | 50% | pass | 524,288 | 10 | 201.36 | 201.44 | - | emerald-cipher-9269 |
| 512K | 75% | 75% | pass | 524,288 | 10 | 197.57 | 197.64 | - | emerald-cipher-9269 |
| 512K | 100% | 100% | pass | 524,288 | 10 | 192.31 | 192.40 | - | emerald-cipher-9269 |
| 1M | 0% | 0% | - | - | - | - | - | context_overflow | - |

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
      1024,
      2048,
      4096,
      8192,
      16384,
      32768,
      65536,
      131072,
      262144,
      524288,
      1048576
    ],
    "repetitions": 5,
    "warmup": 1,
    "decode_tokens": [
      128
    ],
    "order": "ascending",
    "seed": 42,
    "temperature": 0.0,
    "timeout_s": 1800.0,
    "cache_busting": "salt",
    "ignore_eos": true,
    "preflight": true,
    "sample_interval_s": 0.05,
    "skip_larger_after_capacity_failure": false,
    "early_stop_retries": 2
  },
  "niah": {
    "enabled": true,
    "positions": [
      0.0,
      0.25,
      0.5,
      0.75,
      1.0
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
