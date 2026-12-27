"""Unit tests for the prompt generator and exact-length prompt builder."""

from __future__ import annotations

import pytest

from ctxbench.workloads import DocumentStream, PromptFactory, make_salt
from ctxbench.workloads.documents import join_blocks
from conftest import RegexTokenizer


@pytest.fixture(scope="module")
def tokenizer() -> RegexTokenizer:
    return RegexTokenizer()


def test_document_stream_is_deterministic():
    a = DocumentStream(seed=11)
    b = DocumentStream(seed=11)
    assert [a.block(i) for i in range(5)] == [b.block(i) for i in range(5)]
    assert len({a.block(i) for i in range(4)}) == 4


def test_document_stream_varies_with_seed():
    a = DocumentStream(seed=1).block(0)
    b = DocumentStream(seed=2).block(0)
    assert a != b


def test_blocks_are_joined_with_blank_lines():
    stream = DocumentStream(seed=5)
    blocks = stream.blocks(3)
    assert join_blocks(blocks) == "\n\n".join(blocks)


def test_blocks_grow_lazily_without_duplicates():
    stream = DocumentStream(seed=5)
    first = stream.block(2)
    assert stream.block(0) != first
    assert stream.blocks(10)[2] == first


def test_make_salt_is_stable_and_unique():
    assert make_salt(42, 1024, 128, "measure", 0) == make_salt(42, 1024, 128, "measure", 0)
    assert make_salt(42, 1024, 128, "measure", 0) != make_salt(42, 1024, 128, "measure", 1)
    assert len(make_salt(42, "x")) == 12


@pytest.mark.parametrize("target", [300, 1024, 2500])
def test_speed_prompt_hits_exact_token_count(tokenizer, target):
    delta = 7
    factory = PromptFactory(seed=42, count_tokens=tokenizer.count, template_delta=delta)
    built = factory.build_speed_prompt(target, "abc123def456")
    assert built.method == "tokenizer"
    assert built.content_tokens == target - delta
    assert built.prompt_tokens_expected == target
    assert tokenizer.count(built.content) == target - delta
    assert built.content.startswith("Session abc123def456.")
    assert built.content_tokens + delta == target


def test_speed_prompt_salt_changes_content_not_length(tokenizer):
    factory = PromptFactory(seed=42, count_tokens=tokenizer.count, template_delta=5)
    first = factory.build_speed_prompt(1200, "aaaaaaaaaaaa")
    second = factory.build_speed_prompt(1200, "bbbbbbbbbbbb")
    assert first.content != second.content
    assert first.content_tokens == second.content_tokens == 1195
    again = factory.build_speed_prompt(1200, "aaaaaaaaaaaa")
    assert again.content == first.content


def test_speed_prompt_grows_with_target(tokenizer):
    factory = PromptFactory(seed=1, count_tokens=tokenizer.count, template_delta=2)
    small = factory.build_speed_prompt(500, None)
    large = factory.build_speed_prompt(4000, None)
    assert small.content_tokens < large.content_tokens
    assert large.blocks > small.blocks


def test_speed_prompt_padding_reaches_exact_count(tokenizer):
    factory = PromptFactory(seed=9, count_tokens=tokenizer.count, template_delta=0)
    # A target that is unlikely to align with whole blocks forces the padding path.
    for target in (713, 991, 1453):
        built = factory.build_speed_prompt(target, None)
        assert built.content_tokens == target
        assert "Additional notes:" in built.content


def test_niah_prompt_hits_exact_token_count(tokenizer):
    delta = 4
    factory = PromptFactory(seed=42, count_tokens=tokenizer.count, template_delta=delta)
    for position in (0.0, 0.25, 0.5, 0.75, 1.0):
        built = factory.build_niah_prompt(1500, position, "cobalt-orchid-4183", "salt00000001")
        assert built.content_tokens == 1500 - delta
        assert built.prompt_tokens_expected == 1500
        assert built.content.count("cobalt-orchid-4183") == 1
        assert built.content.rstrip().endswith("passphrase only.")


def test_niah_needle_depth_tracks_position(tokenizer):
    factory = PromptFactory(seed=42, count_tokens=tokenizer.count, template_delta=4)
    depths = {}
    for position in (0.0, 0.25, 0.5, 0.75, 1.0):
        built = factory.build_niah_prompt(4000, position, "amber-falcon-1234", None)
        depths[position] = built.meta["needle_depth_actual"]
    assert depths[0.0] < 0.05
    assert depths[1.0] > 0.95
    assert depths[0.0] < depths[0.25] < depths[0.5] < depths[0.75] < depths[1.0]
    assert abs(depths[0.25] - 0.25) < 0.06
    assert abs(depths[0.5] - 0.5) < 0.06
    assert abs(depths[0.75] - 0.75) < 0.06


def test_niah_needle_position_is_measured(tokenizer):
    """The needle for 25% depth must sit earlier in the text than for 75%."""
    factory = PromptFactory(seed=42, count_tokens=tokenizer.count, template_delta=4)
    low = factory.build_niah_prompt(3000, 0.25, "jade-compass-7777", None)
    high = factory.build_niah_prompt(3000, 0.75, "jade-compass-7777", None)
    assert low.content.index("jade-compass-7777") < high.content.index("jade-compass-7777")


def test_exact_fit_across_many_seeds_and_targets(tokenizer):
    """Variable block sizes must never leave the prompt one token off."""
    for seed in (1, 5, 9, 17, 23):
        factory = PromptFactory(seed=seed, count_tokens=tokenizer.count, template_delta=3)
        for target in (700, 1024, 2048):
            built = factory.build_speed_prompt(target, make_salt(seed, target))
            assert built.content_tokens == target - 3, (seed, target, built.content_tokens)
            assert built.prompt_tokens_expected == target


def test_heuristic_mode_marks_method_and_observes_reported_tokens():
    factory = PromptFactory(seed=42, count_tokens=None, template_delta=None)
    built = factory.build_speed_prompt(1000, "abc123def456")
    assert built.method == "heuristic"
    assert built.content_tokens is None
    assert built.prompt_tokens_expected is None
    assert built.words and built.words > 100
    factory.observe(built, reported_prompt_tokens=900)
    second = factory.build_speed_prompt(1000, "abc123def457")
    assert second.words != built.words  # calibration changed the word budget


def test_heuristic_niah_prompt_contains_needle_once():
    factory = PromptFactory(seed=42, count_tokens=None, template_delta=None)
    built = factory.build_niah_prompt(900, 0.5, "onyx-harbor-2222", None)
    assert built.method == "heuristic"
    assert built.content.count("onyx-harbor-2222") == 1
    assert built.meta["needle_depth_actual"] is not None
