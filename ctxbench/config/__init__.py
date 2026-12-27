"""Configuration package: YAML loading, validation and CLI overrides."""

from .schema import (
    DEFAULT_CONTEXTS,
    K,
    M,
    QUICK_CONTEXTS,
    BackendConfig,
    BenchConfig,
    NiahConfig,
    RunConfig,
    SystemConfig,
    apply_mode_flags,
    bench_config_from_dict,
    default_config,
    format_context_len,
    load_config,
    parse_context_len,
)

__all__ = [
    "DEFAULT_CONTEXTS",
    "K",
    "M",
    "QUICK_CONTEXTS",
    "BackendConfig",
    "BenchConfig",
    "NiahConfig",
    "RunConfig",
    "SystemConfig",
    "apply_mode_flags",
    "bench_config_from_dict",
    "default_config",
    "format_context_len",
    "load_config",
    "parse_context_len",
]
