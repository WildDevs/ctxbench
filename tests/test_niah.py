"""Tests for NIAH scoring and passphrase helpers."""

from __future__ import annotations

from ctxbench.workloads.niah import default_passphrase, extract_answer, normalize, score_response, trial_key


def test_default_passphrase_format_and_determinism():
    phrase = default_passphrase(42)
    assert phrase == default_passphrase(42)
    assert phrase != default_passphrase(43)
    parts = phrase.split("-")
    assert len(parts) == 3
    assert parts[0].isalpha() and parts[1].isalpha()
    assert parts[2].isdigit() and len(parts[2]) == 4


def test_score_response_direct_substring():
    result = score_response("The passphrase is Cobalt-Orchid-4183, as requested.", "cobalt-orchid-4183")
    assert result["passed"] is True
    assert result["normalized_passed"] is True


def test_score_response_normalized_only():
    result = score_response("cobalt orchid 4183", "cobalt-orchid-4183")
    assert result["passed"] is False
    assert result["normalized_passed"] is True


def test_score_response_failures():
    result = score_response("I do not know the passphrase.", "cobalt-orchid-4183")
    assert result["passed"] is False
    assert result["normalized_passed"] is False
    assert score_response(None, "x") == {"passed": None, "normalized_passed": None}


def test_normalize_strips_punctuation_case():
    assert normalize("Cobalt-Orchid 4183!") == "cobaltorchid4183"


def test_trial_key_is_stable_and_distinct():
    a = trial_key(1, 1024, 0.5, 0)
    assert a == trial_key(1, 1024, 0.5, 0)
    assert a != trial_key(1, 1024, 0.5, 1)
    assert a != trial_key(1, 1024, 0.25, 0)
    assert a != trial_key(2, 1024, 0.5, 0)


def test_extract_answer_compacts():
    text = "  The secret passphrase is amber-x-1.\nThanks.  "
    assert extract_answer(text, "amber-x-1") == "The secret passphrase is amber-x-1. Thanks."
    assert extract_answer(None, "x") is None
    assert len(extract_answer("x" * 500, "x")) == 160
