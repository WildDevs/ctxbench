"""Configuration parsing, validation and CLI mode tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from ctxbench.config import (
    QUICK_CONTEXTS,
    apply_mode_flags,
    bench_config_from_dict,
    default_config,
    format_context_len,
    load_config,
    parse_context_len,
)
from ctxbench.errors import ConfigError

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "value,expected",
    [
        ("1K", 1024),
        ("1k", 1024),
        ("1M", 1048576),
        ("1.5K", 1536),
        ("128K", 131072),
        ("512K", 524288),
        ("2M", 2 * 1048576),
        ("4096", 4096),
        (4096, 4096),
        (100.4, 100),
        ("1,048,576", 1048576),
        ("1_000", 1000),
    ],
)
def test_parse_context_len(value, expected):
    assert parse_context_len(value) == expected


@pytest.mark.parametrize("value", ["", "K", "abc", "1G", "-5K", 0, -1, True])
def test_parse_context_len_rejects_invalid(value):
    with pytest.raises(ConfigError):
        parse_context_len(value)


def test_format_context_len():
    assert format_context_len(1024) == "1K"
    assert format_context_len(1048576) == "1M"
    assert format_context_len(131072) == "128K"
    assert format_context_len(1536) == "1.5K"
    assert format_context_len(512) == "512"
    assert format_context_len(None) == "-"


def test_default_config_has_full_sweep():
    cfg = default_config()
    assert cfg.run.contexts[0] == 1024
    assert cfg.run.contexts[-1] == 1048576
    assert len(cfg.run.contexts) == 11
    assert cfg.run.warmup >= 1
    assert cfg.run.repetitions == 5
    assert cfg.run.order == "ascending"
    assert cfg.run.decode_tokens == [128]
    assert cfg.run.sample_interval_s <= 0.1


def test_example_config_loads_and_quick_mode():
    cfg = load_config(PROJECT_ROOT / "config.example.yaml")
    assert cfg.backend.name == "strata"
    assert len(cfg.run.contexts) == 11
    assert cfg.warnings == []
    apply_mode_flags(cfg, quick=True)
    assert cfg.run.contexts == list(QUICK_CONTEXTS)
    assert [format_context_len(c) for c in cfg.run.contexts] == ["1K", "8K", "32K"]
    assert cfg.run.repetitions == 1
    assert cfg.run.warmup >= 1


def test_only_context_and_niah_only_flags():
    cfg = default_config()
    apply_mode_flags(cfg, only_context="128K")
    assert cfg.run.contexts == [131072]
    assert cfg.mode == "full"
    cfg2 = default_config()
    apply_mode_flags(cfg2, niah_only=True, only_context="64K")
    assert cfg2.mode == "niah_only"
    assert cfg2.niah.enabled is True
    assert cfg2.run.contexts == [65536]


def test_no_niah_flag():
    cfg = default_config()
    apply_mode_flags(cfg, no_niah=True)
    assert cfg.niah.enabled is False
    cfg.mode = "niah_only"
    with pytest.raises(ConfigError):
        apply_mode_flags(cfg, niah_only=True, no_niah=True)


def test_warmup_is_at_least_one():
    cfg = bench_config_from_dict({"run": {"warmup": 0}})
    assert cfg.run.warmup == 1


def test_invalid_values_raise():
    with pytest.raises(ConfigError):
        bench_config_from_dict({"run": {"order": "shuffled"}})
    with pytest.raises(ConfigError):
        bench_config_from_dict({"run": {"repetitions": 0}})
    with pytest.raises(ConfigError):
        bench_config_from_dict({"run": {"contexts": []}})
    with pytest.raises(ConfigError):
        bench_config_from_dict({"niah": {"positions": [150]}})
    with pytest.raises(ConfigError):
        bench_config_from_dict({"backend": {"manage": True}})
    with pytest.raises(ConfigError):
        bench_config_from_dict({"run": {"cache_busting": "magic"}})


def test_sampling_slower_than_10hz_warns():
    cfg = bench_config_from_dict({"run": {"sample_interval_s": 0.25}})
    assert any("10 Hz" in w for w in cfg.warnings)


def test_unknown_keys_produce_warnings():
    cfg = bench_config_from_dict({"run": {"contxts": ["1K"]}, "backend": {"prot": 1}, "zorp": 1})
    assert len(cfg.warnings) == 3


def test_parse_int_and_percent_positions():
    cfg = bench_config_from_dict({"niah": {"positions": [0, 25, 0.5, 100]}})
    assert cfg.niah.positions == [0.0, 0.25, 0.5, 1.0]


def test_secrets_not_in_public_config():
    cfg = bench_config_from_dict({"backend": {"api_key": "sk-super-secret"}})
    public = cfg.to_public_dict()
    text = str(public)
    assert "sk-super-secret" not in text
    assert public["backend"]["api_key_configured"] is True
    assert any("api_key" in w for w in cfg.warnings)


def test_fingerprint_changes_with_measurement_settings():
    base = bench_config_from_dict({"run": {"contexts": ["1K"], "seed": 1}})
    same = bench_config_from_dict({"run": {"contexts": ["1K"], "seed": 1}, "run_": None})
    assert base.fingerprint() == same.fingerprint()
    other_seed = bench_config_from_dict({"run": {"contexts": ["1K"], "seed": 2}})
    assert base.fingerprint() != other_seed.fingerprint()
    other_ctx = bench_config_from_dict({"run": {"contexts": ["1K", "8K"], "seed": 1}})
    assert base.fingerprint() != other_ctx.fingerprint()
    other_backend = bench_config_from_dict(
        {"run": {"contexts": ["1K"], "seed": 1}, "backend": {"name": "llamacpp"}}
    )
    assert base.fingerprint() != other_backend.fingerprint()
    # Order of configured contexts must not matter (contexts are a set).
    a = bench_config_from_dict({"run": {"contexts": ["1K", "8K"]}})
    b = bench_config_from_dict({"run": {"contexts": ["8K", "1K"]}})
    assert a.fingerprint() == b.fingerprint()


def test_resolved_name_slugifies_model():
    cfg = bench_config_from_dict(
        {"run": {"name": None}, "backend": {"name": "llamacpp", "model": "Qwen/Qwen3 8B:q4"}}
    )
    name = cfg.resolved_name()
    assert name.startswith("llamacpp-Qwen-Qwen3-8B-q4-")
    assert " " not in name and "/" not in name and ":" not in name


def test_config_name_rejects_path_traversal():
    with pytest.raises(ConfigError):
        bench_config_from_dict({"run": {"name": "../escape"}})


def test_ordered_contexts_modes():
    cfg = bench_config_from_dict({"run": {"contexts": ["1K", "8K", "2K"], "order": "randomized", "seed": 5}})
    order_a = cfg.ordered_contexts()
    order_b = cfg.ordered_contexts()
    assert order_a == order_b
    assert sorted(order_a) == [1024, 2048, 8192]
    cfg.run.order = "descending"
    assert cfg.ordered_contexts() == [8192, 2048, 1024]
    cfg.run.order = "ascending"
    assert cfg.ordered_contexts() == [1024, 2048, 8192]


def test_clamp_to_window_default_and_override():
    from ctxbench.config import bench_config_from_dict, default_config

    cfg = default_config()
    assert cfg.run.clamp_to_window is True
    off = bench_config_from_dict({"run": {"clamp_to_window": False}})
    assert off.run.clamp_to_window is False
    assert off.fingerprint() != cfg.fingerprint()


def test_warm_and_multiturn_sections_are_parsed():
    from ctxbench.config import bench_config_from_dict

    cfg = bench_config_from_dict(
        {
            "warm": {"repetitions": 3},
            "multiturn": {"turns": 4, "start_tokens": 1024, "turn_tokens": 256, "max_tokens": 64},
        }
    )
    assert cfg.warm.repetitions == 3
    assert cfg.multiturn.turns == 4
    assert cfg.multiturn.start_tokens == 1024
    assert cfg.multiturn.turn_tokens == 256
    assert cfg.multiturn.max_tokens == 64
    public = cfg.to_public_dict()
    assert public["warm"]["repetitions"] == 3
    assert public["multiturn"]["turns"] == 4


def test_mode_flags_warm_and_multiturn():
    import pytest

    from ctxbench.config import apply_mode_flags, default_config
    from ctxbench.errors import ConfigError

    cfg = default_config()
    apply_mode_flags(cfg, warm_cache=True)
    assert cfg.mode == "warm_cache"
    cfg2 = default_config()
    apply_mode_flags(cfg2, multi_turn=True)
    assert cfg2.mode == "multiturn"
    with pytest.raises(ConfigError):
        apply_mode_flags(default_config(), warm_cache=True, multi_turn=True)
    with pytest.raises(ConfigError):
        apply_mode_flags(default_config(), niah_only=True, warm_cache=True)


def test_invalid_mode_is_rejected():
    import pytest

    from ctxbench.config import bench_config_from_dict
    from ctxbench.errors import ConfigError

    with pytest.raises(ConfigError):
        bench_config_from_dict({"mode": "warm"})
    assert bench_config_from_dict({"mode": "warm_cache"}).mode == "warm_cache"
    assert bench_config_from_dict({"mode": "multiturn"}).mode == "multiturn"
