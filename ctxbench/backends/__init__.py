"""Backend registry and factory."""

from __future__ import annotations

import logging
from typing import Any

from ..config.schema import BackendConfig, RunConfig
from ..errors import ConfigError
from .base import Backend, GenerationResult, HealthInfo, ServerTimings, TokenUsage
from .basalt import BasaltBackend
from .llamacpp import LlamaCppBackend
from .mock import MockBackend
from .ollama import OllamaBackend
from .openai_compat import OpenAICompatBackend
from .strata import StrataBackend
from .vllm import VllmBackend

BACKEND_CLASSES: dict[str, type[Backend]] = {
    "strata": StrataBackend,
    "basalt": BasaltBackend,
    "llamacpp": LlamaCppBackend,
    "vllm": VllmBackend,
    "ollama": OllamaBackend,
    "openai": OpenAICompatBackend,
    "mock": MockBackend,
}

ALIASES: dict[str, str] = {
    "llama.cpp": "llamacpp",
    "llama-cpp": "llamacpp",
    "llama_server": "llamacpp",
    "llama-server": "llamacpp",
    "llama": "llamacpp",
    "openai_compat": "openai",
    "openai-compatible": "openai",
    "openai_compatible": "openai",
    "generic": "openai",
    "compat": "openai",
}

BACKEND_DESCRIPTIONS: dict[str, str] = {
    "strata": "Strata desktop app: OpenAI-compatible host (:47831) + engine API (:18500)",
    "basalt": "Basalt local engine (NVIDIA Blackwell), OpenAI-compatible, default :8080",
    "llamacpp": "llama.cpp llama-server (external or managed), default :8080",
    "vllm": "vLLM OpenAI-compatible server (external or managed), default :8000",
    "ollama": "Ollama native /api/chat, default :11434",
    "openai": "Generic OpenAI-compatible endpoint (configure backend.base_url)",
    "mock": "In-process mock backend for tests/dry runs (not real performance data)",
}


def resolve_backend_name(name: str) -> str:
    key = str(name).strip().lower()
    key = ALIASES.get(key, key)
    if key not in BACKEND_CLASSES:
        raise ConfigError(
            f"Unknown backend '{name}'. Available: {', '.join(sorted(BACKEND_CLASSES))}"
        )
    return key


def create_backend(
    cfg: BackendConfig,
    run_cfg: RunConfig,
    log: logging.Logger | None = None,
    log_dir: Any = None,
) -> Backend:
    name = resolve_backend_name(cfg.name)
    cls = BACKEND_CLASSES[name]
    return cls(cfg, run_cfg, log, log_dir)


def describe_backends() -> list[dict[str, Any]]:
    rows = []
    for name, cls in BACKEND_CLASSES.items():
        rows.append(
            {
                "name": name,
                "description": BACKEND_DESCRIPTIONS.get(name, ""),
                "default_base_url": cls.default_base_url,
                "managed": cls.supports_managed,
            }
        )
    return rows


__all__ = [
    "Backend",
    "GenerationResult",
    "HealthInfo",
    "ServerTimings",
    "TokenUsage",
    "BACKEND_CLASSES",
    "ALIASES",
    "resolve_backend_name",
    "create_backend",
    "describe_backends",
]
