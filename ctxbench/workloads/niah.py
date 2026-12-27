"""Needle-in-a-haystack (NIAH) helpers: passphrase generation and scoring."""

from __future__ import annotations

import hashlib
import random
import re

_ALNUM_RE = re.compile(r"[^a-z0-9]+")

_ADJECTIVES = (
    "cobalt", "amber", "crimson", "emerald", "ivory", "obsidian", "saffron",
    "silver", "violet", "copper", "indigo", "jade", "onyx", "quartz", "topaz",
)
_NOUNS = (
    "orchid", "falcon", "harbor", "lantern", "meadow", "compass", "cipher",
    "beacon", "glacier", "marble", "osprey", "pebble", "quartz", "thicket",
)


def default_passphrase(seed: int) -> str:
    """Deterministic passphrase for a run, e.g. ``cobalt-orchid-4183``."""
    rng = random.Random(f"niah-passphrase:{seed}")
    return f"{rng.choice(_ADJECTIVES)}-{rng.choice(_NOUNS)}-{rng.randrange(1000, 10000)}"


def normalize(text: str) -> str:
    """Lowercase and strip everything except ASCII alphanumerics."""
    return _ALNUM_RE.sub("", text.lower())


def score_response(response: str | None, passphrase: str) -> dict[str, float | bool | None]:
    """Score a NIAH answer.

    ``passed`` requires the passphrase as a contiguous, case-insensitive
    substring. ``normalized_passed`` additionally tolerates punctuation or
    whitespace inserted inside the passphrase.
    """
    if response is None:
        return {"passed": None, "normalized_passed": None}
    direct = passphrase.lower() in response.lower()
    normalized = normalize(passphrase) in normalize(response)
    return {"passed": bool(direct), "normalized_passed": bool(normalized)}


def trial_key(seed: int, context_tokens: int, position: float, rep: int) -> str:
    """Stable identifier for one NIAH trial."""
    blob = f"{seed}:{context_tokens}:{position:.3f}:{rep}".encode("utf-8")
    return hashlib.blake2b(blob, digest_size=6).hexdigest()


def extract_answer(response: str | None, passphrase: str, max_chars: int = 160) -> str | None:
    """Return a compact representation of the model's answer for result files."""
    if response is None:
        return None
    return response.strip().replace("\n", " ")[:max_chars]
