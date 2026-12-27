"""Command line interface for ctxbench."""

from __future__ import annotations

import argparse
import json
import signal
import sys
import threading
from pathlib import Path
from typing import Any

from . import __version__
from .config import (
    BenchConfig,
    apply_mode_flags,
    load_config,
    parse_context_len,
)
from .errors import BackendUnavailable, ConfigError
from .logging_utils import setup_logging
from .reporting.compare import build_comparison
from .runner import Runner


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ctxbench",
        description=(
            "Context-window performance benchmark for local LLM inference (1K to 1M tokens): TTFT, prefill/decode"
            " throughput, VRAM/RAM/power, error classes, optional NIAH retention probe, warm-cache and\n"
            " multi-turn modes, resumable sweeps."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  ctxbench --config config.example.yaml --quick\n"
            "  ctxbench --config config.example.yaml --only-context 128K\n"
            "  ctxbench --config config.example.yaml --niah-only\n"
            "  ctxbench --compare results/a/results.json results/b/results.json -o results/compare\n"
        ),
    )
    parser.add_argument("--config", "-c", default=None, help="YAML config file (default: config.yaml, else config.example.yaml)")
    parser.add_argument("--version", action="version", version=f"ctxbench {__version__}")
    parser.add_argument("--list-backends", action="store_true", help="List supported backends and exit")

    run_group = parser.add_argument_group("run settings (override the config file)")
    run_group.add_argument("--backend", help="Backend name: strata, basalt, llamacpp, vllm, ollama, openai, mock")
    run_group.add_argument("--base-url", help="Backend base URL (OpenAI-compatible root, e.g. http://127.0.0.1:8080/v1)")
    run_group.add_argument("--engine-url", help="Auxiliary engine URL (strata: http://127.0.0.1:18500)")
    run_group.add_argument("--model", help="Model name/path/id as the backend knows it")
    run_group.add_argument("--contexts", help="Comma-separated prompt lengths, e.g. '1K,8K,32K,1M'")
    run_group.add_argument("--only-context", metavar="LEN", help="Measure a single prompt length (e.g. 128K)")
    run_group.add_argument("--decode-tokens", help="Comma-separated response lengths, e.g. '128,512'")
    run_group.add_argument("--repetitions", type=int, help="Measured repetitions per point")
    run_group.add_argument("--warmup", type=int, help="Discarded warm-up runs per point (minimum 1)")
    run_group.add_argument("--order", choices=("ascending", "descending", "randomized"), help="Order of context lengths")
    run_group.add_argument("--seed", type=int, help="Seed for sampling and cache-busting salts")
    run_group.add_argument("--temperature", type=float, help="Sampling temperature (default 0)")
    run_group.add_argument("--timeout-s", type=float, help="Per-request timeout in seconds")
    run_group.add_argument("--sample-interval-s", type=float, help="System sampling interval (default 0.05 = 20 Hz)")
    run_group.add_argument(
        "--task-prompt",
        help="Fixed task instruction appended at the end of every speed prompt (empty string disables it)",
    )
    run_group.add_argument("--extra-body", help="JSON object merged into every chat request body")
    run_group.add_argument("--manage", dest="manage", action="store_true", default=None, help="Start/stop the server (needs backend.command)")
    run_group.add_argument("--no-manage", dest="manage", action="store_false", help="Use an externally running server")
    run_group.add_argument("--output-dir", help="Directory for result folders")
    run_group.add_argument("--name", help="Run name (result folder name); default is derived from the config fingerprint")
    run_group.add_argument("--fresh", action="store_true", help="Archive an existing run directory and start over")
    run_group.add_argument("--log-level", default=None, help="DEBUG, INFO, WARNING, ERROR")
    run_group.add_argument("--log-file", help="Also write JSON Lines logs to this file")
    run_group.add_argument("--strict", action="store_true", help="Exit with code 1 if any point failed")
    run_group.add_argument("--dry-run", action="store_true", help="Print the plan and exit without measuring")

    mode_group = parser.add_argument_group("modes")
    mode_group.add_argument("--quick", action="store_true", help="Only 1K/8K/32K with 1 repetition")
    mode_group.add_argument("--niah-only", action="store_true", help="Run only the needle-in-a-haystack tests")
    mode_group.add_argument("--no-niah", action="store_true", help="Disable NIAH tests for this run")
    mode_group.add_argument(
        "--warm-cache",
        action="store_true",
        help="Warm-cache mode: per context one cold request, then identical warm request(s) to measure prompt-cache reuse",
    )
    mode_group.add_argument(
        "--multi-turn",
        action="store_true",
        help="Multi-turn mode: one growing conversation, every turn measured separately",
    )
    mode_group.add_argument(
        "--no-clamp",
        action="store_true",
        help="Do not reserve room for the response: send the full context length as prompt (may fail with context_overflow)",
    )

    cmp_group = parser.add_argument_group("comparison mode")
    cmp_group.add_argument("--compare", nargs="+", metavar="RESULTS", help="Two or more results.json files (or run directories)")
    cmp_group.add_argument("--labels", nargs="+", help="Labels for --compare (one per result file)")
    cmp_group.add_argument("-o", "--compare-out", default="results/compare", help="Output directory for the comparison")

    report_group = parser.add_argument_group("report maintenance")
    report_group.add_argument(
        "--report-only",
        metavar="RESULTS",
        help=(
            "Rebuild results-short.md / results.md / results-full.md and the charts from an existing"
            " results.json (or run directory) without measuring"
        ),
    )
    return parser


def _parse_int_list(value: str, name: str) -> list[int]:
    parts = [p.strip() for p in str(value).split(",") if p.strip()]
    if not parts:
        raise ConfigError(f"{name}: empty list")
    try:
        numbers = [int(p) for p in parts]
    except ValueError as exc:
        raise ConfigError(f"{name}: expected comma-separated integers, got {value!r}") from exc
    if any(n < 1 for n in numbers):
        raise ConfigError(f"{name}: all values must be >= 1")
    return numbers


def _parse_context_list(value: str) -> list[int]:
    parts = [p.strip() for p in str(value).split(",") if p.strip()]
    if not parts:
        raise ConfigError("--contexts: empty list")
    return sorted({parse_context_len(p) for p in parts})


def _apply_cli_overrides(cfg: BenchConfig, args: argparse.Namespace) -> None:
    if args.backend:
        cfg.backend.name = args.backend
    if args.base_url:
        cfg.backend.base_url = args.base_url
    if args.engine_url:
        cfg.backend.engine_url = args.engine_url
    if args.model:
        cfg.backend.model = args.model
    if args.contexts:
        cfg.run.contexts = _parse_context_list(args.contexts)
    if args.decode_tokens:
        cfg.run.decode_tokens = _parse_int_list(args.decode_tokens, "--decode-tokens")
    if args.repetitions is not None:
        cfg.run.repetitions = max(1, int(args.repetitions))
    if args.warmup is not None:
        cfg.run.warmup = max(1, int(args.warmup))
    if args.no_clamp:
        cfg.run.clamp_to_window = False
    if args.order:
        cfg.run.order = args.order
    if args.seed is not None:
        cfg.run.seed = int(args.seed)
    if args.temperature is not None:
        cfg.run.temperature = float(args.temperature)
    if args.timeout_s is not None:
        cfg.run.timeout_s = float(args.timeout_s)
    if args.sample_interval_s is not None:
        cfg.run.sample_interval_s = float(args.sample_interval_s)
    if args.task_prompt is not None:
        cfg.run.task_prompt = args.task_prompt.strip() or None
    if args.extra_body:
        try:
            extra = json.loads(args.extra_body)
        except json.JSONDecodeError as exc:
            raise ConfigError(f"--extra-body is not valid JSON: {exc}") from exc
        if not isinstance(extra, dict):
            raise ConfigError("--extra-body must be a JSON object")
        merged = dict(cfg.backend.extra_body or {})
        merged.update(extra)
        cfg.backend.extra_body = merged
    if args.manage is not None:
        cfg.backend.manage = bool(args.manage)
        if cfg.backend.manage and not cfg.backend.command:
            raise ConfigError("--manage needs backend.command in the config (how to start the server)")
    if args.output_dir:
        cfg.run.output_dir = args.output_dir
    if args.name:
        cfg.run.name = args.name
    if args.log_level:
        cfg.run.log_level = args.log_level.upper()
    if args.log_file:
        cfg.run.log_file = args.log_file


def _default_config_path() -> str | None:
    for candidate in ("config.yaml", "config.example.yaml"):
        if Path(candidate).is_file():
            return candidate
    return None


def _print_backends() -> int:
    from .backends import describe_backends

    print(f"{'backend':<10} {'default endpoint':<34} {'managed':<8} description")
    for row in describe_backends():
        print(
            f"{row['name']:<10} {str(row['default_base_url'] or '-'):<34}"
            f" {'yes' if row['managed'] else 'no':<8} {row['description']}"
        )
    return 0


def _print_plan(plan: dict[str, Any]) -> None:
    print("Benchmark plan")
    print(f"  run directory     : {plan['run_dir']}")
    print(f"  config fingerprint: {plan['config_fingerprint']}")
    print(f"  backend / model   : {plan['backend']} / {plan['model']}")
    print(f"  contexts ({len(plan['contexts'])})     : {', '.join(plan['contexts_human'])}")
    print(f"  decode tokens     : {plan['decode_tokens']}")
    print(f"  order             : {plan['order']}")
    print(f"  repetitions       : {plan['repetitions']} (+{plan['warmup']} warm-up)")
    print(f"  speed points      : {plan['speed_points']} ({plan['speed_requests']} requests incl. warm-up)")
    print(f"  NIAH              : {'on' if plan['niah_enabled'] else 'off'} ({plan['niah_trials']} trials)")
    print(f"  window clamp      : {'on' if plan.get('clamp_to_window') else 'off'}")
    if plan.get("warm_requests"):
        print(f"  warm-cache runs   : {plan['warm_requests']}")
    if plan.get("multiturn_requests"):
        print(f"  multi-turn turns  : {plan['multiturn_requests']}")
    print(f"  total requests    : {plan['total_requests']}")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_backends:
        return _print_backends()

    if args.report_only:
        from .reporting import write_report

        target = Path(args.report_only).expanduser()
        results_path = target / "results.json" if target.is_dir() else target
        if not results_path.is_file():
            print(f"error: {results_path} not found", file=sys.stderr)
            return 2
        try:
            results = json.loads(results_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            print(f"error: cannot read {results_path}: {exc}", file=sys.stderr)
            return 2
        if not isinstance(results, dict) or "points" not in results:
            print(f"error: {results_path} is not a results document", file=sys.stderr)
            return 2
        run_dir = results_path.parent
        write_report(results, run_dir)
        print(f"Reports rebuilt in {run_dir}: results-short.md, results.md, results-full.md")
        return 0

    if args.compare:
        try:
            outcome = build_comparison(args.compare, labels=args.labels, out_dir=args.compare_out)
        except Exception as exc:  # noqa: BLE001 - CLI surface
            print(f"error: comparison failed: {exc}", file=sys.stderr)
            return 2
        print(f"Comparison written to {outcome['markdown']}")
        for key, path in outcome["charts"].items():
            print(f"  chart: {path}")
        return 0

    try:
        config_path = args.config or _default_config_path()
        if not config_path:
            print(
                "error: no config file found (looked for config.yaml and config.example.yaml). "
                "Pass --config PATH.",
                file=sys.stderr,
            )
            return 2
        cfg = load_config(config_path)
        if args.quick and args.only_context:
            raise ConfigError("--quick and --only-context cannot be combined")
        if args.no_niah and args.niah_only:
            raise ConfigError("--no-niah and --niah-only cannot be combined")
        _apply_cli_overrides(cfg, args)
        apply_mode_flags(
            cfg,
            quick=args.quick,
            only_context=args.only_context,
            niah_only=args.niah_only,
            no_niah=args.no_niah,
            warm_cache=args.warm_cache,
            multi_turn=args.multi_turn,
        )
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    log_level = args.log_level or cfg.run.log_level or "INFO"
    log_file = args.log_file or cfg.run.log_file
    log = setup_logging(log_level, log_file)
    for warning in cfg.warnings:
        log.warning("config: %s", warning)

    runner = Runner(cfg, argv=list(argv) if argv is not None else sys.argv, fresh=args.fresh, strict=args.strict, logger=log)
    if args.dry_run:
        _print_plan(runner.plan())
        return 0

    stop_event = threading.Event()
    runner.stop_event = stop_event
    signals_seen = {"count": 0}

    def _handle_signal(signum: int, frame: Any) -> None:  # noqa: ARG001
        signals_seen["count"] += 1
        if signals_seen["count"] == 1:
            log.warning(
                "Signal %s received: finishing the current request and writing results (send again to abort now)",
                signum,
            )
            stop_event.set()
        else:
            raise KeyboardInterrupt

    old_int = signal.getsignal(signal.SIGINT)
    old_term = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)
    try:
        return runner.run()
    except BackendUnavailable as exc:
        log.error("Backend unavailable: %s", exc)
        return 1
    except ConfigError as exc:
        log.error("Configuration error: %s", exc)
        return 2
    finally:
        signal.signal(signal.SIGINT, old_int)
        signal.signal(signal.SIGTERM, old_term)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
