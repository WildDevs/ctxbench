# Example configurations per backend

Ready-made, standalone configurations for every ctxbench backend. `config.example.yaml` at the
repo root is the same Strata configuration as `configs/strata.yaml` (it stays the default when no
`--config` is given). Each file carries the same
`run`/`niah` block (5 repetitions, `decode_tokens: [1000]`, the fixed `task_prompt`, the window
clamp on) and a backend section with the right endpoint, model placeholder and lifecycle flags.
All files load cleanly and print a plan with `--dry-run`:

```bash
ctxbench --config configs/ollama.yaml --dry-run
ctxbench --config configs/ollama.yaml --quick          # 1K / 8K / 32K, one repetition
ctxbench --config configs/ollama.yaml                  # the configured sweep
```

| File | Backend | Default endpoint | Managed | Model placeholder | Notes |
|---|---|---|---|---|---|
| `strata.yaml` | `strata` | `http://127.0.0.1:47831/v1` (engine `:18500`) | no (desktop app) | `qwen4-35b-a3b-ud-q4_k_xl` | Strata desktop app; host key auto-read from `~/.strata/data/state.json`; `reasoning_effort: none`; its 8-token context slack is handled by the clamp |
| `ollama.yaml` | `ollama` | `http://127.0.0.1:11434` | optional (`["ollama","serve"]`) | `qwen3:8b` | native `/api/chat`; no tokenizer endpoint (prompt lengths fitted by observation, `prompt_len_error` reported), no `ignore_eos`, `num_ctx` bucket per point |
| `llamacpp.yaml` | `llamacpp` | `http://127.0.0.1:8080/v1` | yes (`llama-server`) | `/models/qwen3-8b-Q4_K_M.gguf` | cold sweep sends `cache_prompt: false`, `--warm-cache` sends `true`; restart per context bucket; add `--flash-attn on`, `-ngl 99` |
| `vllm.yaml` | `vllm` | `http://127.0.0.1:8000/v1` | yes (`vllm serve`) | `Qwen/Qwen3-8B` | `--no-enable-prefix-caching` keeps cold prefills cold; for `--warm-cache` enable prefix caching instead |
| `basalt.yaml` | `basalt` | `http://127.0.0.1:8080/v1` | optional (your command) | `qwen4` | NVIDIA Blackwell engine, OpenAI-compatible; adapter verified against an HTTP stub only |
| `openai-compatible.yaml` | `openai` | `http://127.0.0.1:9000/v1` | no | `my-model` | any OpenAI-compatible server; `api_key_env` names the env var; `options.send_seed` / `send_ignore_eos` can be turned off |
| `mock.yaml` | `mock` | in-process | no | `mock-model` | deterministic fake timings for `--dry-run` and pipeline checks; never for real numbers |

## Common knobs in these files

- `run.contexts`: trim to the model's context window. Per file the list is a typical window
  (32K for Ollama/OpenAI/Basalt; 64K for llama.cpp; 128K for vLLM).
- `run.clamp_to_window: true`: prompt target = `min(context, context_limit - decode_tokens -
  context_slack - 2)`, so the answer always fits (see the main README).
- `run.decode_tokens: [1000]`: stable decode window; `--decode-tokens 128` is fine for a smoke run.
  Do not compare values from different decode lengths with each other.
- `run.task_prompt`: the fixed instruction at the end of every speed prompt. Set it to `null` for
  the older filler ending.
- `niah.enabled`: the optional retention probe; `--no-niah` turns it off for one run.

## Other modes on the same configs

```bash
ctxbench --config configs/llamacpp.yaml --warm-cache --only-context 8K
ctxbench --config configs/vllm.yaml --multi-turn --only-context 16K
ctxbench --config configs/ollama.yaml --no-niah --only-context 16K
```

The model names, paths and flags are placeholders: adjust `backend.model` (and `backend.command`
for managed servers) to what is installed on the machine.
