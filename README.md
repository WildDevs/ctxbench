<div align="center">

# ctxbench

**Context-window performance benchmark for local LLM inference.**

_How fast is your model at a given prompt length — and where does it run out of memory?_

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](#requirements)
[![License: MIT](https://img.shields.io/badge/license-MIT-2ea44f)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-pytest-2ea44f)](#tests)
[![Focus: performance](https://img.shields.io/badge/focus-performance%20%2B%20capacity-0ea5e9)](#scope)
[![GitHub](https://img.shields.io/badge/GitHub-WildDevs%2Fctxbench-181717?logo=github)](https://github.com/WildDevs/ctxbench)

</div>

> **ctxbench is a performance benchmark.** It measures what it costs to serve a prompt of a given
> length on a given model and backend: time to first token, prefill and decode throughput, time to
> completion, VRAM, host RAM, power draw and failure modes, from **1K to 1M tokens**. An optional
> Needle-in-a-Haystack (NIAH) probe comes along as a **retention sanity check** — it only proves that
> the advertised context is actually processed and still readable. ctxbench is **not** a general
> model-quality benchmark: no MMLU-style tasks, no instruction-following or reasoning scores.

ctxbench sweeps a list of prompt lengths (`1K, 2K, 4K, … 1M`), builds every prompt to the exact token
length with the backend's own tokenizer, runs discarded warm-ups plus N measured repetitions with
deterministic decode settings, and writes raw data as JSON and CSV, a resumable checkpoint, PNG
charts and three Markdown reports (`results-short.md`, `results.md`, `results-full.md`). Every prompt
leaves room for its answer: the prompt target is clamped to `context_limit - response_tokens`, so a
1M point on a 1M-token window is a real measurement, not an arithmetic failure. Two optional modes
cover the agent workload: `--warm-cache` measures prompt-cache reuse, `--multi-turn` measures a
growing conversation turn by turn. It talks to `llama.cpp`, vLLM, Ollama, Strata, Basalt and any
OpenAI-compatible endpoint, either as an external server or managed by the benchmark.

## Contents

- [Scope](#scope)
- [Highlights](#highlights)
- [Requirements and installation](#requirements)
- [Quick start](#quick-start)
- [What a run measures](#what-a-run-measures)
- [NIAH: optional retention probe](#niah-optional-retention-probe)
- [Warm-cache mode](#warm-cache-mode)
- [Multi-turn mode](#multi-turn-mode)
- [Backends](#backends)
- [Configuration](#configuration)
- [CLI reference](#cli-reference)
- [Methodology](#methodology)
- [Output files and reports](#output-files-and-reports)
- [Charts](#charts)
- [Comparison mode](#comparison-mode)
- [Reference run](#reference-run)
- [Interpretation guide](#interpretation-guide)
- [Limitations and assumptions](#limitations-and-assumptions)
- [Tests and project layout](#tests)
- [Contributing](#contributing)
- [License](#license)

## Scope

ctxbench answers **performance and capacity** questions:

| In scope | Out of scope |
|---|---|
| TTFT, prefill throughput, decode throughput, time to completion | General model quality (MMLU, coding, math, …) |
| Peak VRAM, host RAM, GPU power, KV-cache estimates | Instruction following, safety, bias evaluations |
| Exact prompt length, silent truncation, cache hits, finish reasons | Multi-turn chat or agent benchmarks |
| Failure classification (OOM, context overflow, timeout, crash) | Kernel-level profiling (roofline, nsys traces) |
| Scaling of decode speed with context occupancy | Training or fine-tuning cost |
| Optional: warm prompt-cache reuse, multi-turn context growth | Model ranking by reasoning or knowledge |
| Optional: NIAH retention curve (position × context length) | Long-context reasoning beyond needle retrieval |

The NIAH probe is the only quality-adjacent number in the report. It is labelled as optional
throughout, can be disabled with `--no-niah` or `niah.enabled: false`, and is never used to rank
models by "intelligence".

## Highlights

- **Exact prompt lengths.** Prompts are fitted with the backend tokenizer (`/tokenize`) so that
  `prompt_tokens` matches the target within ±1 token; the per-run error is recorded and shown.
  Nothing is estimated.
- **Cold prefill by construction.** Every request carries a unique salt derived from a per-run
  nonce, so prefix caches never turn a prefill measurement into a cache hit; cache hits that still
  occur are reported as `cached_tokens` and excluded from prefill throughput.
- **Reproducible statistics.** One discarded warm-up per point, `repetitions` measured runs,
  median, p95, std, min and max; `temperature=0`, fixed seed, hard `max_tokens` cap.
- **Resumable and failure tolerant.** Every finished run is appended to a JSON Lines checkpoint. An
  OOM, a `context_overflow` or a timeout is classified and recorded; the sweep continues, and a
  restart picks up where the last run stopped (SIGINT-safe).
- **Window clamp.** The prompt target of every point is `min(context, context_limit - decode_tokens)`
  (NIAH reserves `niah.max_tokens`), minus the backend's context slack (8 tokens for Strata) and a
  2-token rounding margin; clamped points are marked in the report. A 1M point on a
  1M-token window therefore measures 1,048,438 prompt tokens plus the response instead of failing
  because the prompt filled the whole window; `--no-clamp` restores the raw behaviour.
- **Task-terminated prompts and drafting metrics.** `run.task_prompt` ends every speed prompt with
  the same fixed instruction, so the model produces a real answer instead of continuing filler
  text; the report adds a "Drafting (speculative decoding)" section with the draft acceptance rate
  the runtime reports (`draft_n_accepted` / `draft_n`).
- **Warm-cache and multi-turn modes.** `--warm-cache` repeats an identical prompt to measure
  prompt-cache reuse (cold vs. warm TTFT, cached vs. evaluated tokens); `--multi-turn` runs one
  growing conversation and measures every turn (context growth, TTFT, cache reuse, decode speed).
- **Six backends plus a mock.** llama.cpp (`llama-server`), vLLM, Ollama, Strata, Basalt and a
  generic OpenAI-compatible adapter, external or managed (start, wait, measure, stop).
- **Reports built for reading and for machines.** `results-short.md` for a one-table summary,
  `results.md` for the standard report, `results-full.md` for every number, plus `results.json`,
  per-run and per-point CSVs and five chart types.
- **Comparison mode.** Overlay two or more result JSONs (model vs. model, backend vs. backend,
  setting vs. setting) into one report.

## Requirements

- Python **3.10+** (Linux is the primary platform; macOS works for host metrics).
- Dependencies: `numpy`, `matplotlib`, `requests`, `PyYAML`, `psutil` (installed with the package).
- Optional telemetry: `nvidia-smi` for NVIDIA GPUs, `amdgpu` sysfs/hwmon for AMD GPUs, Linux RAPL
  for CPU package power. Missing sources are recorded as `null` with a reason, never guessed.

### Installation

```bash
git clone https://github.com/WildDevs/ctxbench.git
cd ctxbench

uv venv .venv --python 3.12                              # or: python3 -m venv .venv
uv pip install --python .venv/bin/python -e ".[dev]"     # or: .venv/bin/pip install -e ".[dev]"
source .venv/bin/activate
```

The installed command is `ctxbench`. Inside a checkout, `python bench.py` is the same CLI and needs
no installation of the script.

## Quick start

```bash
# Show the plan without measuring:
ctxbench --config config.example.yaml --quick --dry-run

# Smoke test: 1K / 8K / 32K, one repetition, NIAH probe on (a few minutes on a 35B model):
ctxbench --config config.example.yaml --quick
```

Every run writes a directory under `results/<name>-<fingerprint>/`:

```
results/strata-qwen4-35b-a3b-ud-q4_k_xl-75f6016b/
  results-short.md  results.md  results-full.md  report.md
  results.json  runs.csv  summary.csv  niah.csv  niah.json
  raw_runs.jsonl  run_meta.json  charts/*.png
```

Other entry points:

```bash
ctxbench --config config.example.yaml --only-context 128K   # one prompt length
ctxbench --config config.example.yaml --niah-only           # retention probe only
ctxbench --config config.example.yaml --warm-cache --only-context 32K   # prompt-cache reuse
ctxbench --config config.example.yaml --multi-turn --only-context 8K    # growing conversation
ctxbench --list-backends                                    # adapters, endpoints, managed support
ctxbench --compare results/run-a/results.json results/run-b/results.json \
        --labels "strata qwen4" "llama.cpp qwen3" -o results/compare
```

The example configuration targets the **Strata** desktop app, which is the default on the
development machine. Set `backend.name` (and `backend.model`) to `llamacpp`, `vllm`, `ollama`,
`basalt` or `openai`, or pass `--backend` and `--base-url` on the command line.

### Smoke test (reference machine)

Strata desktop app (`qwen4-35b-a3b-ud-q4_k_xl`, 1M context, KV int8, RX 7900 XT), `--quick`
(3 prompt lengths, 1 repetition, NIAH on, 21 requests, ~2 minutes):

| Context | Prompt tokens | TTFT s | Prefill tok/s | Decode tok/s | TTC s | Peak VRAM MB | NIAH |
|---|---|---|---|---|---|---|---|
| 1K | 1,024 | 0.57 | 1,833 | 102.6 | 1.81 | 21,125 | 5/5 |
| 8K | 8,192 | 1.92 | 4,310 | 134.8 | 2.86 | 21,127 | 5/5 |
| 32K | 32,768 | 8.13 | 4,046 | 86.3 | 9.60 | 21,181 | 5/5 |

Prompt-length error was 0 tokens at every point, `cached_tokens` was 0 in every measured run, and
the achieved sampling rate was 15–17 Hz. Two extra runs are kept as evidence for the robustness
features: a SIGINT after the first of three 16K repetitions, resumed to 3/3 with the same nonce, and
`--niah-only --only-context 64K` (5/5 NIAH at 64K).

## What a run measures

All metrics are stored per run. Per-point statistics are median, p95 (linear interpolation), sample
standard deviation (`n-1`), min and max over the successful measured repetitions.

| Metric | Definition |
|---|---|
| `prompt_tokens` / `prompt_len_error` | Prompt tokens **reported by the backend** (usage field) and the difference to the target length. `abs(error) <= 1` is expected; a negative error means the runtime silently truncated the prompt (`truncated: true`). |
| `prompt_target_tokens` / `clamped` | Effective prompt target after the window clamp and whether it differs from the requested context length; `reserved_tokens` is the response length held back, `clamped_by_tokens` the difference to the requested length. |
| `ttft_s` | Time to first token: client-observed time from request send to the first streamed token of the answer. Includes HTTP and queueing overhead, which is why the server-reported prefill time is reported separately. |
| `prefill_s` / `prefill_tps` | Server-reported prompt-evaluation time and tokens (`timings.prompt_ms` / `prompt_n`, cached tokens excluded) when the backend reports it, otherwise TTFT-based. `prefill_source` says `server` or `client`. |
| `decode_s` / `decode_tps` | Server-reported generation time with completion tokens when available, otherwise the interval between the first and last streamed token with `completion_tokens - 1` tokens. `decode_source` says `server` or `client`. |
| `client_decode_tps` | Always recorded for comparison when at least two tokens were streamed. |
| `ttc_s` | Time to completion: client-observed request start to final streamed chunk. |
| `ttft_s` / `ttc_s` / `decode_tps` by decode length | Time-to-completion for every configured response length (`decode_tokens: [128, 512, 2048]` gives a table per length). |
| `cached_tokens` | Tokens the backend reports as served from its prompt cache (`cache_n` / `prompt_tokens_details.cached_tokens`), or `null` when the runtime does not report it. |
| `draft_n` / `draft_n_accepted` | Speculative-decoding counters reported by the runtime (`timings.draft_n`, `timings.draft_n_accepted`), `null` when it reports none. |
| `draft_accept_rate` / `draft_tokens_per_step` | Draft acceptance = accepted draft tokens / drafted tokens; tokens per draft step = completion tokens / drafted tokens. Shown in the report's "Drafting (speculative decoding)" section. |
| `finish_reason` | `length` when the response hit the `max_tokens` cap, `stop` when the model stopped early. |
| `vram_peak` / `vram_baseline` / `vram_mean` | GPU memory sampled at ≥ 10 Hz (default 20 Hz): peak, first sample before the request, mean. |
| `host_used_peak` / `host_used_baseline` | Host RAM from the same sampler. |
| `proc_rss_peak` | Resident memory of the backend server process(es) when they can be identified. |
| `gpu_power_mean` / `gpu_power_peak` / `gpu_temp_peak` / `cpu_power_mean` | Power and temperature from `nvidia-smi`, `amdgpu` hwmon and Linux RAPL; `null` with a reason when unavailable. |
| `kv_bytes_per_token` | Estimated KV-cache bytes per token when the model geometry is known, else `null` with a reason. The KV type reported by the runtime (e.g. `--kv int8`) is recorded either way. |
| `decode_ratio_vs_baseline` | Decode tokens/s at a context as a fraction of the smallest measured context (the decode speed curve with context occupancy). |
| `success_rate`, `error_classes` | Successful measured repetitions over planned repetitions; every failure is classified as `oom`, `context_overflow`, `timeout`, `server_crash`, `server_unavailable`, `connection_error`, `http_error`, `invalid_request`, `skipped` or `unknown`. |
| `sample_hz` | Achieved sampler rate of the run (must stay ≥ 10 Hz; recorded so it can be checked). |

Unmeasurable values are stored as `null` with a reason; they are never replaced by an estimate.

## NIAH: optional retention probe

Needle-in-a-Haystack is included as a **sanity check, not a quality score**. Its only purpose is to
show that the prompt tokens the backend reports were actually retained and can still be found at
the far end of the context.

- A deterministic passphrase is embedded in one sentence at a depth fraction of a haystack of the
  exact target length (default positions: 10%, 25%, 50%, 75%, 100%); the question asks for it.
- Scoring is a case-insensitive substring match (plus a punctuation-tolerant normalised match).
- The report shows accuracy per context and a heatmap of needle depth × context length, plus the
  measured `needle_depth_actual` (token midpoint of the needle over the haystack length).
- Default: one trial per (context × depth), `niah.max_tokens: 64` (answers are ~10 tokens),
  `ignore_eos=false` so the answer can end naturally.

How to read it:

- **All depths pass, prompts were exact** → the backend really processed the full context.
- **Prompts exact, but deep positions fail** → the model attends poorly near the end (typical of
  RoPE scaling/YaRN extrapolation, or "lost in the middle").
- **All depths fail at one context length** → the effective window is smaller than the nominal one,
  even if the runtime accepted the prompt.

```bash
ctxbench --config config.example.yaml --no-niah          # performance only
ctxbench --config config.example.yaml --niah-only        # retention probe only
```

## Warm-cache mode

Real agent workloads reuse a large prefix; what matters there is how long the runtime needs when the
prompt is already in its cache. `--warm-cache` measures exactly that:

- per context one **cold** request (unique salt, cache-busted like a normal measurement) followed by
  `warm.repetitions` **identical warm** request(s) with the same prompt text;
- the table reports cold TTFT, warm TTFT, TTFT speedup, cached tokens as reported by the backend,
  evaluated (uncached) tokens, warm prefill/decode throughput and TTC;
- the runtime decides whether it caches. llama.cpp needs `cache_prompt: true` (the adapter sends it
  in this mode), vLLM needs `--enable-prefix-caching` on its server, Strata caches prompt prefixes on
  its own. If a backend reports no cache hits, `cached_tokens` stays 0 or `null` and the table says so.

```bash
ctxbench --config config.example.yaml --warm-cache --only-context 32K
```

Warm-cache runs use their own run directory (the mode is part of the config fingerprint), their own
checkpoint record kind (`warm`) and their own `results.json` section (`warm`).

Live check on the reference machine (Strata, 8K): cold TTFT 2.00 s, warm TTFT 0.049 s (40.8x),
8,187 of 8,192 tokens reported cached; results in `docs/reference/warm-cache-smoke/`.

## Multi-turn mode

`--multi-turn` runs one growing conversation and measures every turn:

- turn 1 sends a system message plus an initial context block of `multiturn.start_tokens` nominal
  tokens; each further turn appends the model's previous answer and `multiturn.turn_tokens` new
  tokens of user content, then asks for `multiturn.max_tokens` new tokens;
- per turn the report records context tokens (as reported by the backend), the delta to the previous
  turn, TTFT, cached tokens, evaluated tokens, prefill/decode throughput and TTC;
- multi-turn lengths are nominal (the chat template wraps every message); the per-turn prompt token
  count comes from the backend usage field, not from a target;
- the conversation is rebuilt from the checkpoint on resume: the base block and the per-turn blocks
  are derived from the run nonce, and assistant replies are stored in the turn records.

```bash
ctxbench --config config.example.yaml --multi-turn --only-context 8K
```

The adapter must support an explicit chat message list (`strata`, `llamacpp`, `vllm`, `basalt`,
`openai` and `mock` do; `ollama` does not implement it and records a classified `invalid_request`).

Live check on the reference machine (Strata, 6 turns): context 2,062 to 5,207 tokens, TTFT 1.04 s at
turn 1 then 0.40 s with 2,189 to 4,705 cached tokens per turn; results in
`docs/reference/multiturn-smoke/`.

## Backends

| Name | Endpoint (default) | Tokenizer | Managed lifecycle | Notes |
|---|---|---|---|---|
| `strata` | host `http://127.0.0.1:47831/v1`, engine `http://127.0.0.1:18500` | engine `/v1/tokenize` | no (desktop app) | Host key auto-read from `~/.strata/data/state.json` (`serving.apiKey`), engine key from `~/.strata/data/native-instances/*.json`. Engine `/health` supplies `max_context`; engine argv (e.g. `--kv int8`, `--max-context`) is recorded. Streams with `usage` and llama.cpp-style `timings`; `ignore_eos` and `reasoning_effort` are honoured. |
| `llamacpp` | `http://127.0.0.1:8080/v1` | `/tokenize` | yes (`llama-server`) | External server or `manage: true` with `backend.command` (e.g. `["llama-server","-m","{model}","-c","{context}","--port","{port}","--parallel","1"]`). Requests send `cache_prompt: false`. Managed servers are restarted when the sweep needs a larger context bucket. |
| `vllm` | `http://127.0.0.1:8000/v1` | `/tokenize` | yes (`vllm serve`) | External or managed. Default managed command includes `--no-enable-prefix-caching`; external servers are checked against `max_model_len`. |
| `ollama` | `http://127.0.0.1:11434` | none on 0.34 | yes (`ollama serve`) | Native `/api/chat`; `num_ctx` set per point (power-of-two bucket, reload absorbed by the warm-up). See limitations. |
| `basalt` | `http://127.0.0.1:8080/v1` | `/tokenize` | yes (your command) | OpenAI-compatible adapter with `/health`, `/props`, `/tokenize`. Basalt targets NVIDIA Blackwell, so the adapter was verified against an HTTP stub, not a live server. |
| `openai` | required | tries `/tokenize` | no | Any OpenAI-compatible endpoint. Falls back to `timings` or tokenizer counts when `usage` is missing. |
| `mock` | in-process | whitespace | no | Deterministic fake backend for tests and pipeline dry runs; never for real numbers. |

Managed startup substitutes `{model}`, `{context}`, `{host}`, `{port}`, `{base_url}` in the command
argv, appends `server_args`, writes the server output to `<run_dir>/server-logs/server-<name>.log`
and waits until `/health` (and the model list) is ready. `--no-manage` keeps the benchmark out of
the server lifecycle when the server is started elsewhere.

Strata is a desktop application that loads one model and serves it through an OpenAI-compatible
host; ctxbench never starts or stops it (`backend.manage` must be false). If `backend.model` is
null the first loaded model is used. While the model is still loading the host returns an empty
model list, and the run aborts with a clear message instead of measuring nothing. Useful
`extra_body` key: `reasoning_effort: none` disables thinking so the decode length stays controllable.

## Configuration

`config.example.yaml` is fully commented; the main keys:

```yaml
run:
  contexts: ["1K", "2K", "4K", "8K", "16K", "32K", "64K", "128K", "256K", "512K", "1M"]
  repetitions: 5
  warmup: 1
  decode_tokens: [1000]       # 1000 = stable decode window for reference runs; 128 for smokes
  order: ascending            # ascending | descending | randomized
  cache_busting: salt         # salt (unique leading salt per request) | off
  task_prompt: "Explain, step by step, how to design a token-bucket rate limiter ..."  # fixed task at the prompt end
  ignore_eos: true
  early_stop_retries: 2       # retry a decode that stopped early although ignore_eos was requested
  sample_interval_s: 0.05
niah:
  enabled: true               # optional retention probe; false = performance only
  positions: [0.0, 0.25, 0.5, 0.75, 1.0]
  max_tokens: 64
backend:
  name: strata
  model: qwen4-35b-a3b-ud-q4_k_xl
  extra_body: {reasoning_effort: none}
```

Ready-made configurations for every backend live in [`configs/`](configs/README.md):
`strata.yaml`, `ollama.yaml`, `llamacpp.yaml`, `vllm.yaml`, `basalt.yaml`,
`openai-compatible.yaml` and `mock.yaml` (each standalone, with setup notes and the right
endpoint/lifecycle flags; `strata.yaml` mirrors `config.example.yaml`).

CLI flags override the YAML. Unknown YAML keys produce warnings, invalid values raise a clear
error. `api_key` values are never written to result files. `1K = 1024` and `1M = 1048576`
everywhere; "context length" is the total prompt token count reported by the backend, which
includes the chat template.

## CLI reference

```
ctxbench [--config FILE] [options]        # identical to: python bench.py [options]
```

| Option | Meaning |
|---|---|
| `--config FILE` | YAML config; defaults to `config.yaml`, else `config.example.yaml` |
| `--backend NAME` | `strata`, `basalt`, `llamacpp` (alias `llama.cpp`), `vllm`, `ollama`, `openai`, `mock` |
| `--base-url URL` / `--engine-url URL` | Endpoint overrides |
| `--model NAME` | Model name/path/id as the backend knows it |
| `--contexts 1K,8K,1M` | Explicit prompt lengths |
| `--only-context 128K` | Single prompt length |
| `--decode-tokens 128,512` | Response lengths to test |
| `--repetitions N` / `--warmup N` | Measured repetitions / discarded warm-ups (warm-up is always ≥ 1) |
| `--order ascending\|descending\|randomized` | Order of the context sweep |
| `--seed N` / `--temperature F` | Sampling seed and temperature |
| `--timeout-s F` | Per-request timeout (raise it for 512K/1M on slow hardware) |
| `--sample-interval-s F` | Sampler interval (default 0.05 = 20 Hz) |
| `--extra-body JSON` | JSON object merged into every chat request |
| `--task-prompt TEXT` | Fixed task instruction appended at the end of every speed prompt (empty string disables it) |
| `--manage` / `--no-manage` | Start/stop the server, or use an external one |
| `--quick` | 1K/8K/32K, one repetition |
| `--niah-only` / `--no-niah` | Retention probe only / performance only |
| `--warm-cache` | Warm-cache mode: one cold request per context, then identical warm request(s) |
| `--multi-turn` | Multi-turn mode: one growing conversation, every turn measured |
| `--no-clamp` | Disable the window clamp and send the requested length as prompt (raw behaviour) |
| `--output-dir DIR`, `--name NAME`, `--fresh` | Result directory, run name, archive an existing run directory |
| `--strict` | Exit with code 1 if any point failed |
| `--dry-run` | Print the plan (requests, run directory, fingerprint) and exit |
| `--compare A B [...]`, `--labels`, `-o DIR` | Comparison mode |
| `--list-backends` | List adapters, default endpoints and managed support |
| `--report-only RESULTS` | Rebuild the three Markdown reports and charts from an existing `results.json` |
| `--log-level`, `--log-file` | Console level and optional JSON Lines log file |

Exit codes: `0` sweep completed (individual failed points are recorded; use `--strict` to change
that), `130` interrupted (partial results are finalized), `1` backend unavailable, `2` usage or
configuration error.

## Methodology

- **Deterministic workload.** The payload is a deterministic stream of readable documentation blocks
  (`ctxbench/workloads/documents.py`) plus a short filler appendix, regenerated per seed. Blocks
  differ by index, so prefixes never repeat accidentally.
- **Task at the end.** `run.task_prompt` appends the same fixed instruction after the documents
  (still inside the exact token budget), so the model answers a defined task instead of continuing
  filler text; decode speed and draft acceptance then reflect a real output instead of arbitrary
  continuation. `null` leaves the original filler ending. The task text is part of the methodology
  and the run fingerprint.
- **Exact prompt length.** The backend tokenizer is used to fit the content so that
  `content_tokens + template_delta == target`. `template_delta` is the chat-template token overhead,
  calibrated with two 1-token probe requests at different content sizes and checked for consistency.
  Every run still records the backend-reported `prompt_tokens` and `prompt_len_error`; the report
  tables show those.
- **Window clamp.** With `run.clamp_to_window: true` (default) the prompt target of a point is
  `min(context, context_limit - decode_tokens)` and a NIAH trial reserves `niah.max_tokens`, minus
  the backend's context slack (8 tokens for Strata, reported as `context_slack_tokens` in the backend
  profile) and a 2-token rounding margin, so the response always fits. A 1M point on a 1M-token window measures 1,048,438 prompt tokens plus a
  128-token response; the report marks clamped points with `*` and names requested and effective
  length in a footnote and in the key findings. `--no-clamp` / `run.clamp_to_window: false` restores
  the raw behaviour (a full-window prompt is rejected with `context_overflow` by runtimes that never
  truncate).
- **Cache busting.** Every request starts with a unique salt derived from the seed, a per-run nonce,
  context, decode length, phase and repetition (`blake2b(seed:nonce:context:decode:phase:rep)`); the
  nonce is stored in the run metadata. A fresh run draws a new nonce, so re-running the same config
  never hits the runtime's prompt cache again (this matters: Strata's persisted conversation cache
  served an identical 32K prompt from its SSD tier with `cache_n=32763` and reported 3 tok/s prefill
  on a second run before the nonce existed). Resuming a run keeps the nonce, so prompts stay
  reproducible. Cache hits that still occur (e.g. the fixed chat-template prefix) are recorded as
  `cached_tokens`/`cache_n` and excluded from prefill throughput; a large `cached_tokens` fraction
  marks the run as warm.
- **Warm-up.** At least one discarded warm-up run per point absorbs model reloads and page-cache
  effects (Ollama reloads when `num_ctx` changes; managed llama.cpp/vLLM servers restart per context
  bucket).
- **Repetitions and statistics.** `repetitions` measured runs per point; median, p95, std, min, max.
  Warm-ups and failed runs never enter the statistics.
- **Decode determinism.** `temperature=0`, fixed `seed`, hard `max_tokens`; `ignore_eos=true` where
  supported so the response actually has the requested length (`finish_reason=length`). If a
  generation still stops short (e.g. Strata occasionally emits EOS at large contexts despite
  `ignore_eos`), the run is retried up to `run.early_stop_retries` times with a fresh salt and the
  retry count is recorded; a run that still stops short keeps its actual token count and a note.
  NIAH uses `niah.max_tokens` and `ignore_eos=false`.
- **Order.** `ascending` (default), `descending` or `randomized` (seeded). Rationale is recorded in
  the report: ascending exposes capacity limits early and keeps small points least affected by
  sustained load; randomized decorrelates thermal drift from context length.
- **Preflight.** Before each point: GPU/CPU temperature, CPU frequency vs. maximum (throttling
  suspicion), other GPU processes (excluding the backend's own PIDs), free host RAM and free VRAM
  versus the estimated KV cache at the requested length, plus the CPU governor. Warnings are
  printed and stored per point.
- **Failures.** Every request failure is classified. A failure stops repetitions of that point, the
  sweep continues, and managed backends are probed/restarted before the next point. Capacity errors
  (OOM, context overflow, timeout) optionally skip larger contexts
  (`skip_larger_after_capacity_failure: true`; skipped points are recorded as `skipped`).
- **Checkpointing.** Each finished run is appended to `raw_runs.jsonl` and fsync'ed. Re-running the
  same configuration (same fingerprint) resumes and skips completed keys; a changed configuration
  in the same directory is rejected and `--fresh` archives the old directory instead of deleting it.
- **Interruption.** The first SIGINT/SIGTERM lets the in-flight request finish, then finalizes partial
  results and the reports (exit 130); a second signal aborts immediately. Nothing already written is
  lost.
- **System sampling.** A background thread samples at `sample_interval_s` (default 0.05 s). AMD GPUs
  are read from `amdgpu` sysfs/hwmon (cheap, accurate); NVIDIA through `nvidia-smi`; RAPL supplies
  CPU package power when readable. Unavailable values are `null` with the reason in the profile.

## Output files and reports

```
results/<name>/
  results-short.md   compact results: one table, key findings, total benchmark time
  results.md         standard report with charts, methodology, system profile, timing
  results-full.md    everything: per-point statistics, every run, every NIAH trial, configuration
  report.md          alias, identical to results.md
  results.json       full results document (meta, timing, config, system, backend, methodology, points, niah, warm, multiturn, aggregates)
  runs.csv           one row per run (warm-up and measured, successful and failed)
  summary.csv        one row per point (medians, success rate)
  niah.csv / niah.json   NIAH trials and aggregates
  raw_runs.jsonl     append-only checkpoint
  run_meta.json      run metadata and configuration fingerprint
  charts/            ttft.png, decode_tps.png, prefill_tps.png, vram.png, host_ram.png, niah_heatmap.png
```

**Timing.** `meta.timing` holds the total benchmark time (`session_duration_s` for the current
session, `cumulative_duration_s` across resume sessions, `sessions`, `started_at`, `finished_at`,
`scope`); `context_timing` holds one row per context block with block time, speed phase, NIAH phase,
share of the total, request and trial counts. The timer covers the measurement loop (per-context
preflight, warm-ups, repetitions, NIAH) and excludes backend startup, tokenizer/template calibration
and report generation. Runs recorded before the timing fields existed get a derived total when they
are rebuilt (first request start to last request end, marked `derived: true`).

**The three reports.**

- `results-short.md` — header line, total time, one table:

  ```
  | Context | TTFT s | Prefill tok/s | Decode tok/s | Decode vs base | TTC s | Block time | NIAH |
  | 1K      | 0.47   | 2,240         | 124.9         | 100%           | 1.49  | 13.6 s | 100% |
  ```

- `results.md` — key findings, system profile, backend/model/context-limit details, methodology,
  Timing section, the context × (TTFT, prefill, decode, decode-vs-baseline, TTC, VRAM, RAM, success,
  block time) table, optional response-length table, context-retention/truncation checks, failures,
  NIAH tables, warm-cache and multi-turn tables when those modes ran, KV cache estimate, charts, notes
  and the file list.
- `results-full.md` — all of the above plus per-point statistics (n, median, p95, std, min, max for
  every field), every warm-up and measured run, every NIAH trial, calibration probes and the
  configuration dump.

`ctxbench --report-only <run-dir|results.json>` regenerates the three Markdown files and the charts
from an existing result without measuring. Charts are generated even when a point failed (a
placeholder explains why there is no data).

## Charts

Each run produces five chart types (PNG, embedded in `results.md` and `results-full.md`):

1. **TTFT vs. context length** (log x-axis) — the prefill cost curve.
2. **Decode tokens/s vs. context occupancy** — attention cost scaling.
3. **Prefill tokens/s** — prefill efficiency across lengths.
4. **VRAM usage** — peak VRAM per context (plus host RAM as a separate chart).
5. **NIAH accuracy heatmap** — needle depth × context length (optional probe).

## Comparison mode

```bash
ctxbench --compare results/a/results.json results/b/results.json \
    --labels "strata qwen4" "llamacpp qwen3" -o results/compare
```

Writes `compare.md`, `compare.json` and overlay charts (`compare_ttft_s.png`,
`compare_decode_tps.png`, `compare_prefill_tps.png`, `compare_vram_peak.png`, `compare_ttc_s.png`,
`compare_niah.png`) plus tables for TTFT, decode/prefill throughput, peak VRAM, TTC and NIAH accuracy
by context.

## Reference run

`ctxbench --config config.example.yaml --timeout-s 3600` on the reference machine: 11 prompt
lengths, 5 repetitions, 66 speed requests + 55 NIAH trials, 68 min total. The full artifacts live
in [`docs/reference/strata-qwen4-35b-a3b-ud-q4_k_xl/`](docs/reference/strata-qwen4-35b-a3b-ud-q4_k_xl/)
(medians over 5 measured repetitions):

| Context | TTFT s | Prefill tok/s | Decode tok/s | TTC s | Block time | NIAH |
|---|---|---|---|---|---|---|
| 1K | 0.47 | 2,240 | 124.9 | 1.49 | 13.6 s | 5/5 |
| 2K | 0.69 | 3,045 | 131.8 | 1.65 | 14.8 s | 5/5 |
| 4K | 1.04 | 3,991 | 121.5 | 2.08 | 19.1 s | 5/5 |
| 8K | 1.92 | 4,301 | 134.4 | 2.87 | 29.0 s | 5/5 |
| 16K | 3.73 | 4,417 | 128.8 | 4.74 | 54.8 s | 5/5 |
| 32K | 7.39 | 4,456 | 109.0 | 8.55 | 2 min 25 s | 5/5 |
| 64K | 14.92 | 4,406 | 102.2 | 16.09 | 4 min 16 s | 5/5 |
| 128K | 31.54 | 4,165 | 101.7 | 32.80 | 6 min 40 s | 5/5 |
| 256K | 79.20 | 3,315 | 103.1 | 80.56 | 14 min 26 s | 5/5 |
| 512K | 208.52 | 2,517 | 91.1 | 209.88 | 37 min 47 s | 5/5 |
| 1M | – | – | – | – | 7.0 s | failed: `context_overflow` |

Prompt-length error was 0 at every measured point; decode retention at 512K is 73% of the 1K
baseline; NIAH 50/50. Draft acceptance from the raw `server_timings` of that run was 61.4% at 1K,
rising to 70.0% at 512K. This sweep used 128-token decodes and predates the window clamp and the
task-terminated prompts: the 1M point sent a
full-window prompt and was rejected (`context_overflow`: the prompt filled the window, so no room was
left for the answer). That is a property of the runtime's capacity check, not a memory limit.

![TTFT vs context length](docs/reference/strata-qwen4-35b-a3b-ud-q4_k_xl/charts/ttft.png)
![NIAH accuracy heatmap](docs/reference/strata-qwen4-35b-a3b-ud-q4_k_xl/charts/niah_heatmap.png)

### 1M point with the window clamp

Same machine, config from `config.example.yaml` with `run.contexts: ["1M"]`, `run.repetitions: 1`,
`niah.positions: [0.5]` (one warm-up, one measured request, one NIAH trial; 3 requests, 24 min;
artifacts in [`docs/reference/strata-qwen4-35b-a3b-ud-q4_k_xl-1m-test/`](docs/reference/strata-qwen4-35b-a3b-ud-q4_k_xl-1m-test/)):

| Prompt target | Reported prompt tokens | TTFT s | Prefill tok/s | Decode tok/s | TTC s | Peak VRAM MB | NIAH at 50% depth |
|---|---|---|---|---|---|---|---|
| 1,048,438 | 1,048,438 | 484.28 | 2,167 | 81.9 | 485.81 | 21,194 | PASS (1/1) |

The clamp reserved 128 tokens for the response, 8 tokens of Strata context slack and a 2-token
rounding margin (1,048,576 - 138 = 1,048,438). The 1M point works: prefill 2,167 tok/s (86% of the
512K figure), decode 81.9 tok/s (66% of the 1K baseline), NIAH at 50% depth passed. No OOM occurred,
so the earlier 1M failure was arithmetic (full window leaves no room for an answer), not memory.

### Live checks of the optional modes

- Warm cache (Strata, 8K, `--warm-cache`): cold TTFT 2.00 s, warm TTFT 0.049 s (40.8x), 8,187 of
  8,192 tokens reported cached, 5 tokens evaluated; artifacts in
  [`docs/reference/warm-cache-smoke/`](docs/reference/warm-cache-smoke/).
- Multi-turn (Strata, `--multi-turn`, 6 turns): context 2,062 to 5,207 tokens; TTFT 1.04 s at turn 1,
  0.40 s from turn 2 on with 2,189 to 4,705 cached tokens; artifacts in
  [`docs/reference/multiturn-smoke/`](docs/reference/multiturn-smoke/).

## Interpretation guide

- **TTFT vs. prompt length** shows the prefill cost curve. A roughly linear curve means prefill
  batching is effective; a jump at one length suggests memory pressure or a batch-size cliff.
  Compare TTFT and prefill tokens/s side by side: constant tokens/s with linear TTFT growth is
  expected; a falling tokens/s curve means the runtime is likely spilling KV cache to system RAM or
  lost Flash Attention.
- **Decode tokens/s vs. context occupancy** should decline smoothly as attention reads more KV cache.
  The "Decode vs base" column is the ratio to the 1K point; a collapse (e.g. < 50%) marks the point
  where long contexts become impractical. MoE offload shows up as step changes where experts stop
  fitting in VRAM.
- **Draft acceptance (speculative decoding).** `draft_accept_rate` is the fraction of drafted tokens
  the target model accepted; acceptance depends on the output text, which is why the reference config
  ends prompts with a real task. A drop at long contexts means drafting gets less effective exactly
  where decode is already slower; `tokens_per_draft` close to 1 means drafting barely pays off.
- **VRAM** grows with KV bytes/token × context. If the runtime reports KV quantization
  (`--kv`/`int8`), bytes/token is lower; the KV table shows the size this implies. Failure at the
  context where VRAM runs out is usually `oom`; a runtime that clamps instead of failing shows up as
  a negative `prompt_len_error` (silent truncation) in the retention table.
- **Context retention vs. RoPE/YaRN.** Runtimes rarely expose whether the window is native or
  extended by RoPE scaling (YaRN, linear, NTK). Set `backend.native_context` and
  `backend.rope_scaling` in the config to document what the server was launched with; the report
  prints both. Empirical evidence lives in NIAH: prompts fully processed (no truncation) but
  accuracy collapsing at depth means the extrapolated positions are not attended — a RoPE-scaling
  quality problem rather than a throughput problem. A 100%-depth column far worse than 0% is the
  classic sign of an extension that does not hold up.
- **NIAH heatmap.** Rows are needle depth, columns context length. Uniform green = context retained;
  a green-to-red gradient with depth = "lost in the middle"; all-red at the largest columns =
  effective window smaller than nominal. Watch `n=` in each cell: failed trials are not scored.
- **KV quantization and Flash Attention.** KV quantization (q8/int8/q4) reduces KV bytes/token and
  can let larger contexts fit, at some quality cost (visible in NIAH). Flash Attention lowers
  prefill/attention memory and usually raises long-context decode throughput; it is a server launch
  flag (llama.cpp `--flash-attn on`, vLLM default), not something the benchmark toggles. When
  comparing two configurations, change one thing at a time.
- **Power and thermals.** `gpu_power_mean`, `gpu_temp_peak` and the preflight warnings show if a
  point was measured while throttled; warnings are kept per point so anomalous results can be
  spotted instead of silently compared.

## Limitations and assumptions

1. **1K = 1024 tokens, 1M = 1048576**; "context length" is total prompt tokens reported by the
   backend (chat template included). If a backend reports nothing (no `usage`, no timings, no
   tokenizer), token counts stay `null` with a note instead of being estimated.
2. **Cache busting is salt-based** for every backend (including Strata, whose `cache_prompt: false`
   is ignored); cache hits are reported separately when the runtime reports them.
3. **Strata** is treated as an external desktop application: host `127.0.0.1:47831/v1` (key from
   `~/.strata/data/state.json`), engine `127.0.0.1:18500` for tokenization and `/health`.
   `backend.base_url`, `backend.engine_url` and `backend.options.state_path`/
   `native_instances_dir` override them.
4. **Basalt** is implemented as an OpenAI-compatible adapter at its documented default
   `http://127.0.0.1:8080/v1` with `/health`, `/props` and `/tokenize`. It was verified against an
   HTTP stub only, because Basalt requires an NVIDIA Blackwell GPU and the development machine has
   an AMD RX 7900 XT.
5. **Ollama 0.34.4 has no tokenizer endpoint** (both `/api/tokenize` and `/v1/tokenize` return 404),
   so prompt lengths are fitted by observation and the per-run token error is reported honestly;
   Ollama also lacks `ignore_eos`, so generations may stop before `max_tokens` (`finish_reason`).
6. **KV bytes/token** is only computed when the architecture parameters are known (Ollama
   `model_info`, or `backend.model_info` in the config); otherwise it is `null` with a reason.
   Strata does not expose layer/head geometry through its API, so no KV estimate is invented for
   it; the report still records the KV type from the engine argv (`--kv int8`).
7. **Power:** GPU power comes from `nvidia-smi` or `amdgpu` hwmon. CPU package power needs readable
   RAPL (`/sys/class/powercap/intel-rapl:0/energy_uj`, root-only on the development machine), so it
   is `null` there with the reason recorded. macOS contributes host memory only (unified memory, no
   separate VRAM/power).
8. **Decode throughput** prefers server-reported timings; with client streaming only it is
   `(completion_tokens - 1) / (last_token_time - first_token_time)`.
9. **Non-streaming servers:** if a server ignores `stream: true`, the response still yields usage
   and (if present) server timings, but TTFT is `null` with a note — TTFT cannot be observed
   retrospectively.
10. **llama.cpp** is driven via `llama-server` (HTTP, external or managed), not `llama-bench`:
    llama-bench cannot express exact prompt lengths per test or NIAH, so its numbers would not be
    comparable with the other backends.
11. **The prompt must leave room for the completion.** With the default window clamp the prompt target
    of a point is `min(context, context_limit - decode_tokens)`, minus the backend context slack
    (8 for Strata) and a 2-token rounding margin (1,048,438 for a 1M window and a 128-token
    response), and a NIAH trial leaves `niah.max_tokens` free the same way, so a point that requests
    the whole window is still measured. Without the clamp such a prompt is rejected by runtimes that do
    not truncate (Strata: "prompt (1048576 tokens) leaves no room to answer in the context
    (1048576)"); the benchmark records that as `context_overflow` and continues.
12. **NIAH is a retention probe.** Passing it shows the context was retained; it says nothing about
    reasoning, summarisation or answer quality over long inputs.
13. **Decode length.** The example configuration uses `decode_tokens: [1000]` for reference runs: a
    1000-token decode is a ~8x longer measurement window than 128 tokens and its decode throughput
    scatters far less (the 128-token 128K point varied 88-117 tok/s). 128 stays fine for smoke runs.
    Values from different decode lengths are not directly comparable, and the older reference
    artifacts in `docs/reference/` were recorded with 128-token decodes.

## Tests

```bash
.venv/bin/python -m pytest -q
.venv/bin/ruff check ctxbench tests bench.py --select E,F,W --ignore E501
```

The suite (130 tests, no GPU and no backend required) covers statistics, the prompt builder (exact
token counts with a toy tokenizer, salt behaviour, NIAH needle placement), NIAH scoring,
configuration parsing and mode flags, error classification, the result store (checkpoint, resume,
aggregation, CSV), the OpenAI-compatible HTTP backend against a local stub server (streaming, usage,
timings, fallback paths), the Strata tokenizer call shape, and end-to-end runner behaviour with the
mock backend (warm-up/statistics, OOM and context-overflow recording, skip-larger, SIGINT-style
interruption and resume, reports and chart artifacts, comparison mode, the window clamp
including backend slack, warm-cache mode and multi-turn mode).

Project layout:

```
bench.py                 CLI entry point (zero-install alias for the ctxbench command)
config.example.yaml      documented example configuration (Strata)
configs/                 ready-made configurations: strata, ollama, llamacpp, vllm, basalt, openai-compatible, mock
docs/reference/          a complete reference run (reports, JSON, charts)
ctxbench/
  cli.py                 argument parsing and signal handling
  runner.py              measurement loop, NIAH, calibration, resume
  config/schema.py       YAML schema, validation, fingerprint
  backends/              base.py, openai_compat.py, strata.py, llamacpp.py, vllm.py,
                         ollama.py, basalt.py, mock.py, kv.py, managed.py, http.py
  workloads/             documents.py, prompt_builder.py, niah.py
  metrics/               stats.py, timings.py, system.py
  reporting/             store.py, report.py, charts.py, compare.py
tests/                   pytest suite
```

## Contributing

Issues and pull requests are welcome on [GitHub](https://github.com/WildDevs/ctxbench). Please keep
code, comments, CLI text and documentation in English, run the test suite and the linter before
opening a PR, and add a test for every behaviour change. Backend reports are most useful with the
full result directory attached (`results.json`, `results-short.md`, the system profile) and the exact
command line.

## License

[MIT](LICENSE) © Wild Devs
