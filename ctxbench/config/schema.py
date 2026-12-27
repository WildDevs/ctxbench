"""Configuration schema, parsing and validation for ctxbench."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..errors import ConfigError

# 1K = 1024 tokens, 1M = 1048576 tokens. This is the convention used everywhere
# in this project (and in the LLM serving ecosystem).
K = 1024
M = 1024 * 1024

_CONTEXT_RE = re.compile(r"^(\d+(?:\.\d+)?)\s*([kKmM]?)$")

DEFAULT_CONTEXTS: tuple[str, ...] = (
    "1K",
    "2K",
    "4K",
    "8K",
    "16K",
    "32K",
    "64K",
    "128K",
    "256K",
    "512K",
    "1M",
)
QUICK_CONTEXTS: tuple[int, ...] = (1024, 8192, 32768)

VALID_ORDERS = ("ascending", "descending", "randomized")
MODES = ("full", "niah_only", "warm_cache", "multiturn")
VALID_CACHE_BUSTING = ("salt", "off")


def parse_context_len(value: int | float | str) -> int:
    """Parse a token count such as ``"128K"``, ``"1M"`` or ``4096`` into tokens.

    ``K`` means 1024, ``M`` means 1024*1024. Fractional values are allowed
    (``"1.5K"`` -> 1536) and rounded to the nearest token.
    """
    if isinstance(value, bool):
        raise ConfigError(f"Invalid context length: {value!r}")
    if isinstance(value, (int, float)):
        tokens = int(round(float(value)))
        if tokens <= 0:
            raise ConfigError(f"Context length must be positive, got {value!r}")
        return tokens
    text = str(value).strip().replace("_", "").replace(",", "")
    if not text:
        raise ConfigError("Empty context length")
    match = _CONTEXT_RE.match(text)
    if not match:
        raise ConfigError(
            f"Invalid context length {value!r}: use an integer or a value like '8K', '128K', '1M'"
        )
    number = float(match.group(1))
    suffix = match.group(2).lower()
    multiplier = {"": 1, "k": K, "m": M}[suffix]
    tokens = int(round(number * multiplier))
    if tokens <= 0:
        raise ConfigError(f"Context length must be positive, got {value!r}")
    return tokens


def format_context_len(tokens: int | None) -> str:
    """Format a token count for tables: 1048576 -> '1M', 131072 -> '128K'."""
    if tokens is None:
        return "-"
    tokens = int(tokens)
    if tokens >= M and tokens % M == 0:
        return f"{tokens // M}M"
    if tokens >= K:
        if tokens % K == 0:
            return f"{tokens // K}K"
        return f"{tokens / K:.1f}K"
    return str(tokens)


def _as_bool(value: Any, name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("true", "yes", "on", "1"):
            return True
        if lowered in ("false", "no", "off", "0"):
            return False
    raise ConfigError(f"{name}: expected a boolean, got {value!r}")


def _as_positive_int(value: Any, name: str, *, minimum: int = 1) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{name}: expected an integer, got {value!r}") from exc
    if number < minimum:
        raise ConfigError(f"{name}: must be >= {minimum}, got {number}")
    return number


def _as_positive_float(value: Any, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{name}: expected a number, got {value!r}") from exc
    if number <= 0:
        raise ConfigError(f"{name}: must be > 0, got {number}")
    return number


@dataclass
class RunConfig:
    """Settings that control the measurement loop and the sweep shape."""

    name: str | None = None
    output_dir: str = "results"
    contexts: list[int] = field(default_factory=lambda: [parse_context_len(c) for c in DEFAULT_CONTEXTS])
    repetitions: int = 5
    warmup: int = 1
    decode_tokens: list[int] = field(default_factory=lambda: [128])
    order: str = "ascending"
    seed: int = 42
    temperature: float = 0.0
    timeout_s: float = 1800.0
    cache_busting: str = "salt"
    task_prompt: str | None = None
    ignore_eos: bool = True
    preflight: bool = True
    sample_interval_s: float = 0.05
    skip_larger_after_capacity_failure: bool = False
    early_stop_retries: int = 2
    clamp_to_window: bool = True
    log_level: str = "INFO"
    log_file: str | None = None

    @property
    def primary_decode(self) -> int:
        return self.decode_tokens[0]


@dataclass
class NiahConfig:
    """Needle-in-a-haystack retrieval test settings."""

    enabled: bool = True
    positions: list[float] = field(default_factory=lambda: [0.0, 0.25, 0.5, 0.75, 1.0])
    max_tokens: int = 64
    repetitions: int = 1
    passphrase: str | None = None


@dataclass
class WarmConfig:
    """Warm-cache mode: repeat an identical prompt to measure prompt-cache reuse."""

    repetitions: int = 1


@dataclass
class MultiTurnConfig:
    """Multi-turn conversation mode settings."""

    turns: int = 6
    start_tokens: int = 2048
    turn_tokens: int = 512
    max_tokens: int = 128


@dataclass
class BackendConfig:
    """Backend connection, model and lifecycle settings."""

    name: str = "strata"
    model: str | None = None
    base_url: str | None = None
    engine_url: str | None = None
    api_key: str | None = None
    api_key_env: str | None = None
    quantization: str | None = None
    native_context: int | None = None
    rope_scaling: str | None = None
    extra_body: dict[str, Any] = field(default_factory=dict)
    manage: bool = False
    command: list[str] | None = None
    server_args: list[str] = field(default_factory=list)
    ready_timeout_s: float = 900.0
    model_info: dict[str, Any] | None = None
    options: dict[str, Any] = field(default_factory=dict)

    def public_dict(self) -> dict[str, Any]:
        """Config as stored in result files: never contains API key values."""
        return {
            "name": self.name,
            "model": self.model,
            "base_url": self.base_url,
            "engine_url": self.engine_url,
            "api_key_env": self.api_key_env,
            "api_key_configured": bool(self.api_key),
            "quantization": self.quantization,
            "native_context": self.native_context,
            "rope_scaling": self.rope_scaling,
            "extra_body": self.extra_body,
            "manage": self.manage,
            "command": self.command,
            "server_args": self.server_args,
            "ready_timeout_s": self.ready_timeout_s,
            "model_info": self.model_info,
            "options": self.options,
        }


@dataclass
class SystemConfig:
    """Sampling / system monitoring settings."""

    gpu_index: int | None = None


@dataclass
class BenchConfig:
    """Top-level configuration: run settings, NIAH, backend, system."""

    run: RunConfig = field(default_factory=RunConfig)
    niah: NiahConfig = field(default_factory=NiahConfig)
    warm: WarmConfig = field(default_factory=WarmConfig)
    multiturn: MultiTurnConfig = field(default_factory=MultiTurnConfig)
    backend: BackendConfig = field(default_factory=BackendConfig)
    system: SystemConfig = field(default_factory=SystemConfig)
    mode: str = "full"  # "full" | "niah_only" | "warm_cache" | "multiturn"
    config_path: str | None = None
    warnings: list[str] = field(default_factory=list)

    # ------------------------------------------------------------------ helpers
    def ordered_contexts(self) -> list[int]:
        """Context lengths in the order they will be measured."""
        contexts = list(self.run.contexts)
        if self.run.order == "randomized":
            import random

            random.Random(self.run.seed).shuffle(contexts)
        elif self.run.order == "descending":
            contexts = sorted(contexts, reverse=True)
        else:
            contexts = sorted(contexts)
        return contexts

    def fingerprint(self) -> str:
        """Stable hash of every setting that changes the produced data.

        Used to derive the run name and to detect that an existing result
        directory belongs to a different configuration (protects resumption).
        """
        payload = {
            "backend": self.backend.name,
            "model": self.backend.model,
            "base_url": self.backend.base_url,
            "engine_url": self.backend.engine_url,
            "quantization": self.backend.quantization,
            "extra_body": self.backend.extra_body,
            "options": self.backend.options,
            "manage": self.backend.manage,
            "command": self.backend.command,
            "server_args": self.backend.server_args,
            "contexts": sorted(self.run.contexts),
            "repetitions": self.run.repetitions,
            "warmup": self.run.warmup,
            "decode_tokens": self.run.decode_tokens,
            "order": self.run.order,
            "seed": self.run.seed,
            "temperature": self.run.temperature,
            "cache_busting": self.run.cache_busting,
            "task_prompt": self.run.task_prompt,
            "ignore_eos": self.run.ignore_eos,
            "early_stop_retries": self.run.early_stop_retries,
            "clamp_to_window": self.run.clamp_to_window,
            "mode": self.mode,
            "warm": {"repetitions": self.warm.repetitions},
            "multiturn": {
                "turns": self.multiturn.turns,
                "start_tokens": self.multiturn.start_tokens,
                "turn_tokens": self.multiturn.turn_tokens,
                "max_tokens": self.multiturn.max_tokens,
            },
            "niah": {
                "enabled": self.niah.enabled,
                "positions": self.niah.positions,
                "max_tokens": self.niah.max_tokens,
                "repetitions": self.niah.repetitions,
                "passphrase": self.niah.passphrase,
            },
        }
        blob = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
        return hashlib.sha1(blob).hexdigest()[:8]

    def resolved_name(self) -> str:
        """Run name used for the output directory (stable for resumption)."""
        if self.run.name:
            return self.run.name
        model = self.backend.model or "model"
        slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", model).strip("-")[:48] or "model"
        return f"{self.backend.name}-{slug}-{self.fingerprint()}"

    def run_dir(self) -> Path:
        return Path(self.run.output_dir).expanduser() / self.resolved_name()

    def to_public_dict(self) -> dict[str, Any]:
        """Sanitized configuration for result files."""
        return {
            "mode": self.mode,
            "run": {
                "name": self.run.name,
                "output_dir": self.run.output_dir,
                "contexts": sorted(self.run.contexts),
                "repetitions": self.run.repetitions,
                "warmup": self.run.warmup,
                "decode_tokens": self.run.decode_tokens,
                "order": self.run.order,
                "seed": self.run.seed,
                "temperature": self.run.temperature,
                "timeout_s": self.run.timeout_s,
                "cache_busting": self.run.cache_busting,
                "task_prompt": self.run.task_prompt,
                "ignore_eos": self.run.ignore_eos,
                "preflight": self.run.preflight,
                "sample_interval_s": self.run.sample_interval_s,
                "skip_larger_after_capacity_failure": self.run.skip_larger_after_capacity_failure,
                "early_stop_retries": self.run.early_stop_retries,
                "clamp_to_window": self.run.clamp_to_window,
            },
            "warm": {"repetitions": self.warm.repetitions},
            "multiturn": {
                "turns": self.multiturn.turns,
                "start_tokens": self.multiturn.start_tokens,
                "turn_tokens": self.multiturn.turn_tokens,
                "max_tokens": self.multiturn.max_tokens,
            },
            "niah": {
                "enabled": self.niah.enabled,
                "positions": self.niah.positions,
                "max_tokens": self.niah.max_tokens,
                "repetitions": self.niah.repetitions,
                "passphrase": self.niah.passphrase,
            },
            "backend": self.backend.public_dict(),
            "system": {"gpu_index": self.system.gpu_index},
        }


def _get_section(raw: dict[str, Any], key: str) -> dict[str, Any]:
    value = raw.get(key)
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ConfigError(f"Section '{key}' must be a mapping, got {type(value).__name__}")
    return value


def _check_keys(section: dict[str, Any], allowed: tuple[str, ...], prefix: str, warnings: list[str]) -> None:
    for key in section:
        if key not in allowed:
            warnings.append(f"Unknown config key '{prefix}.{key}' (ignored)")


_RUN_KEYS = (
    "name",
    "output_dir",
    "contexts",
    "repetitions",
    "warmup",
    "decode_tokens",
    "order",
    "seed",
    "temperature",
    "timeout_s",
    "cache_busting",
    "task_prompt",
    "ignore_eos",
    "preflight",
    "sample_interval_s",
    "skip_larger_after_capacity_failure",
    "early_stop_retries",
    "clamp_to_window",
    "log_level",
    "log_file",
)
_NIAH_KEYS = ("enabled", "positions", "max_tokens", "repetitions", "passphrase")
_WARM_KEYS = ("repetitions",)
_MULTITURN_KEYS = ("turns", "start_tokens", "turn_tokens", "max_tokens")
_BACKEND_KEYS = (
    "name",
    "model",
    "base_url",
    "engine_url",
    "api_key",
    "api_key_env",
    "quantization",
    "native_context",
    "rope_scaling",
    "extra_body",
    "manage",
    "command",
    "server_args",
    "ready_timeout_s",
    "model_info",
    "options",
)
_SYSTEM_KEYS = ("gpu_index",)


def _parse_run(section: dict[str, Any], warnings: list[str]) -> RunConfig:
    _check_keys(section, _RUN_KEYS, "run", warnings)
    cfg = RunConfig()

    if "name" in section and section["name"] is not None:
        name = str(section["name"]).strip()
        if not name:
            raise ConfigError("run.name must not be empty")
        if not re.fullmatch(r"[A-Za-z0-9._-]+", name):
            raise ConfigError("run.name may only contain letters, digits, '.', '_' and '-'")
        cfg.name = name
    if "output_dir" in section:
        cfg.output_dir = str(section["output_dir"])
    if "contexts" in section:
        contexts = section["contexts"]
        if isinstance(contexts, (str, int)):
            contexts = [contexts]
        if not isinstance(contexts, (list, tuple)) or not contexts:
            raise ConfigError("run.contexts must be a non-empty list of token counts")
        cfg.contexts = sorted({parse_context_len(c) for c in contexts})
    if "repetitions" in section:
        cfg.repetitions = _as_positive_int(section["repetitions"], "run.repetitions")
    if "warmup" in section:
        warmup_value = _as_positive_int(section["warmup"], "run.warmup", minimum=0)
        if warmup_value < 1:
            warnings.append("run.warmup must be at least 1; using 1")
        cfg.warmup = max(1, warmup_value)
    if cfg.warmup < 1:
        cfg.warmup = 1
        warnings.append("run.warmup must be at least 1; using 1")
    if "decode_tokens" in section:
        decode = section["decode_tokens"]
        if isinstance(decode, int):
            decode = [decode]
        if not isinstance(decode, (list, tuple)) or not decode:
            raise ConfigError("run.decode_tokens must be a non-empty list of integers")
        cfg.decode_tokens = [_as_positive_int(d, "run.decode_tokens") for d in decode]
    if "order" in section:
        order = str(section["order"]).lower()
        if order not in VALID_ORDERS:
            raise ConfigError(f"run.order must be one of {VALID_ORDERS}, got {order!r}")
        cfg.order = order
    if "seed" in section:
        cfg.seed = int(section["seed"])
    if "temperature" in section:
        cfg.temperature = float(section["temperature"])
    if "timeout_s" in section:
        cfg.timeout_s = _as_positive_float(section["timeout_s"], "run.timeout_s")
    if "cache_busting" in section:
        value = str(section["cache_busting"]).lower()
        if value not in VALID_CACHE_BUSTING:
            raise ConfigError(f"run.cache_busting must be one of {VALID_CACHE_BUSTING}, got {value!r}")
        cfg.cache_busting = value
    if "task_prompt" in section:
        task = section["task_prompt"]
        cfg.task_prompt = (str(task).strip() or None) if task is not None else None
    if "ignore_eos" in section:
        cfg.ignore_eos = _as_bool(section["ignore_eos"], "run.ignore_eos")
    if "preflight" in section:
        cfg.preflight = _as_bool(section["preflight"], "run.preflight")
    if "sample_interval_s" in section:
        interval = _as_positive_float(section["sample_interval_s"], "run.sample_interval_s")
        if interval > 0.1:
            warnings.append(
                f"run.sample_interval_s={interval} is below the required 10 Hz sampling rate"
            )
        cfg.sample_interval_s = interval
    if "skip_larger_after_capacity_failure" in section:
        cfg.skip_larger_after_capacity_failure = _as_bool(
            section["skip_larger_after_capacity_failure"], "run.skip_larger_after_capacity_failure"
        )
    if "early_stop_retries" in section:
        cfg.early_stop_retries = _as_positive_int(
            section["early_stop_retries"], "run.early_stop_retries", minimum=0
        )
    if "clamp_to_window" in section:
        cfg.clamp_to_window = _as_bool(section["clamp_to_window"], "run.clamp_to_window")
    if "log_level" in section:
        cfg.log_level = str(section["log_level"]).upper()
    if "log_file" in section and section["log_file"]:
        cfg.log_file = str(section["log_file"])
    return cfg


def _parse_niah(section: dict[str, Any], warnings: list[str]) -> NiahConfig:
    _check_keys(section, _NIAH_KEYS, "niah", warnings)
    cfg = NiahConfig()
    if "enabled" in section:
        cfg.enabled = _as_bool(section["enabled"], "niah.enabled")
    if "positions" in section:
        positions = section["positions"]
        if isinstance(positions, (int, float)):
            positions = [positions]
        if not isinstance(positions, (list, tuple)) or not positions:
            raise ConfigError("niah.positions must be a non-empty list of fractions between 0 and 1")
        parsed: list[float] = []
        for item in positions:
            value = float(item)
            if value > 1.0:  # allow percentages such as 25
                value = value / 100.0
            if not 0.0 <= value <= 1.0:
                raise ConfigError(f"niah.positions entries must be within [0, 1], got {item!r}")
            parsed.append(value)
        cfg.positions = sorted(dict.fromkeys(parsed))
    if "max_tokens" in section:
        cfg.max_tokens = _as_positive_int(section["max_tokens"], "niah.max_tokens")
    if "repetitions" in section:
        cfg.repetitions = _as_positive_int(section["repetitions"], "niah.repetitions")
    if "passphrase" in section and section["passphrase"]:
        cfg.passphrase = str(section["passphrase"])
    return cfg


def _parse_warm(section: dict[str, Any], warnings: list[str]) -> WarmConfig:
    _check_keys(section, _WARM_KEYS, "warm", warnings)
    cfg = WarmConfig()
    if "repetitions" in section:
        cfg.repetitions = _as_positive_int(section["repetitions"], "warm.repetitions")
    return cfg


def _parse_multiturn(section: dict[str, Any], warnings: list[str]) -> MultiTurnConfig:
    _check_keys(section, _MULTITURN_KEYS, "multiturn", warnings)
    cfg = MultiTurnConfig()
    if "turns" in section:
        cfg.turns = _as_positive_int(section["turns"], "multiturn.turns")
    if "start_tokens" in section:
        cfg.start_tokens = _as_positive_int(section["start_tokens"], "multiturn.start_tokens")
    if "turn_tokens" in section:
        cfg.turn_tokens = _as_positive_int(section["turn_tokens"], "multiturn.turn_tokens")
    if "max_tokens" in section:
        cfg.max_tokens = _as_positive_int(section["max_tokens"], "multiturn.max_tokens")
    return cfg


def _parse_backend(section: dict[str, Any], warnings: list[str]) -> BackendConfig:
    _check_keys(section, _BACKEND_KEYS, "backend", warnings)
    cfg = BackendConfig()
    if "name" in section:
        cfg.name = str(section["name"]).strip()
    if "model" in section and section["model"] is not None:
        cfg.model = str(section["model"])
    for key in ("base_url", "engine_url", "quantization", "rope_scaling", "api_key_env"):
        if section.get(key):
            setattr(cfg, key, str(section[key]))
    if section.get("api_key"):
        cfg.api_key = str(section["api_key"])
        warnings.append("backend.api_key is set in the config file; prefer backend.api_key_env")
    if section.get("native_context") is not None:
        cfg.native_context = _as_positive_int(section["native_context"], "backend.native_context")
    if section.get("extra_body"):
        extra = section["extra_body"]
        if not isinstance(extra, dict):
            raise ConfigError("backend.extra_body must be a mapping")
        cfg.extra_body = extra
    if "manage" in section:
        cfg.manage = _as_bool(section["manage"], "backend.manage")
    if section.get("command") is not None:
        command = section["command"]
        if isinstance(command, str):
            raise ConfigError(
                "backend.command must be a list of arguments (e.g. ['llama-server', '-m', '{model}']),"
                " not a shell string"
            )
        if not isinstance(command, (list, tuple)) or not command:
            raise ConfigError("backend.command must be a non-empty list of arguments")
        cfg.command = [str(part) for part in command]
    if section.get("server_args") is not None:
        args = section["server_args"]
        if not isinstance(args, (list, tuple)):
            raise ConfigError("backend.server_args must be a list of arguments")
        cfg.server_args = [str(a) for a in args]
    if "ready_timeout_s" in section:
        cfg.ready_timeout_s = _as_positive_float(section["ready_timeout_s"], "backend.ready_timeout_s")
    if section.get("model_info") is not None:
        info = section["model_info"]
        if not isinstance(info, dict):
            raise ConfigError("backend.model_info must be a mapping")
        cfg.model_info = info
    if section.get("options") is not None:
        options = section["options"]
        if not isinstance(options, dict):
            raise ConfigError("backend.options must be a mapping")
        cfg.options = options
    if cfg.manage and not cfg.command:
        raise ConfigError("backend.manage is true but backend.command is not set")
    if cfg.manage and not cfg.base_url:
        # Managed startup needs a URL to poll for readiness: backends provide a default.
        pass
    return cfg


def bench_config_from_dict(raw: dict[str, Any], *, config_path: str | None = None) -> BenchConfig:
    """Build and validate a :class:`BenchConfig` from a parsed YAML mapping."""
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ConfigError("Top-level config must be a mapping")
    warnings: list[str] = []
    allowed_top = ("run", "niah", "warm", "multiturn", "backend", "system", "mode")
    for key in raw:
        if key not in allowed_top:
            warnings.append(f"Unknown config key '{key}' (ignored)")

    run_cfg = _parse_run(_get_section(raw, "run"), warnings)
    niah_cfg = _parse_niah(_get_section(raw, "niah"), warnings)
    warm_cfg = _parse_warm(_get_section(raw, "warm"), warnings)
    multiturn_cfg = _parse_multiturn(_get_section(raw, "multiturn"), warnings)
    backend_cfg = _parse_backend(_get_section(raw, "backend"), warnings)
    system_section = _get_section(raw, "system")
    _check_keys(system_section, _SYSTEM_KEYS, "system", warnings)
    system_cfg = SystemConfig()
    if system_section.get("gpu_index") is not None:
        system_cfg.gpu_index = int(system_section["gpu_index"])

    mode = str(raw.get("mode", "full")).lower()
    if mode not in MODES:
        raise ConfigError(f"mode must be one of {MODES}")
    if run_cfg.warmup < 1:
        run_cfg.warmup = 1
        warnings.append("run.warmup must be at least 1; using 1")

    return BenchConfig(
        run=run_cfg,
        niah=niah_cfg,
        warm=warm_cfg,
        multiturn=multiturn_cfg,
        backend=backend_cfg,
        system=system_cfg,
        mode=mode,
        config_path=config_path,
        warnings=warnings,
    )


def load_config(path: str | Path) -> BenchConfig:
    """Load and validate a YAML configuration file."""
    import yaml

    cfg_path = Path(path).expanduser()
    if not cfg_path.is_file():
        raise ConfigError(f"Config file not found: {cfg_path}")
    try:
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"Failed to parse YAML config {cfg_path}: {exc}") from exc
    cfg = bench_config_from_dict(raw or {}, config_path=str(cfg_path))
    if cfg.backend.name == "strata" and cfg.run.log_file is None:
        pass
    return cfg


def default_config() -> BenchConfig:
    """A default configuration (used by tests and as a CLI fallback)."""
    return bench_config_from_dict({})


def apply_mode_flags(
    cfg: BenchConfig,
    *,
    quick: bool = False,
    only_context: str | int | None = None,
    niah_only: bool = False,
    no_niah: bool = False,
    warm_cache: bool = False,
    multi_turn: bool = False,
) -> BenchConfig:
    """Apply the single-mode CLI flags (--quick, --only-context, --niah-only, ...) in place."""
    if niah_only and (warm_cache or multi_turn):
        raise ConfigError("--niah-only cannot be combined with --warm-cache or --multi-turn")
    if warm_cache and multi_turn:
        raise ConfigError("--warm-cache and --multi-turn are mutually exclusive")
    if only_context is not None:
        cfg.run.contexts = [parse_context_len(only_context)]
    if quick:
        cfg.run.contexts = list(QUICK_CONTEXTS)
        cfg.run.repetitions = 1
        cfg.run.warmup = max(1, cfg.run.warmup)
    if niah_only:
        cfg.mode = "niah_only"
        cfg.niah.enabled = True
    if warm_cache:
        cfg.mode = "warm_cache"
    if multi_turn:
        cfg.mode = "multiturn"
    if no_niah:
        cfg.niah.enabled = False
        if cfg.mode == "niah_only":
            raise ConfigError("--no-niah cannot be combined with --niah-only")
    return cfg
