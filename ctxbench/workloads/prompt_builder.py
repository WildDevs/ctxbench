"""Prompt construction with exact prompt-length control.

Two build strategies are supported:

``tokenizer`` (exact)
    The backend exposes a tokenizer endpoint. The payload is fitted with real
    token counts so that ``content tokens + template delta == target`` exactly.
    ``template_delta`` (the fixed number of tokens the chat template wraps around
    the content) is calibrated once per backend/model/extra_body via a 1-token
    probe request.

``heuristic`` (calibrated by observation)
    The backend exposes no tokenizer. Payload size is estimated from words and
    corrected after every run from the backend-reported prompt token count. The
    per-run ``prompt_len_error`` is recorded in the results; an exact hit cannot
    be guaranteed on such backends.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Any, Callable

from .documents import DEFAULT_HEADER, DocumentStream, join_blocks

# Short, common words used only to top up the payload to an exact token count.
_FILLER_WORDS: tuple[str, ...] = (
    "the", "of", "and", "to", "in", "a", "is", "that", "for", "it", "as", "was",
    "with", "be", "by", "on", "not", "this", "are", "or", "from", "at", "which", "but",
    "have", "an", "were", "her", "she", "there", "would", "their", "we", "him", "been",
    "has", "when", "who", "will", "more", "no", "if", "out", "so", "said", "what", "up",
    "its", "about", "into", "than", "them", "can", "only", "other", "new", "some",
    "could", "time", "these", "two", "may", "then", "do", "first", "any", "my", "now",
    "such", "like", "our", "over", "man", "me", "even", "most", "made", "after", "also",
    "did", "many", "before", "must", "through", "back", "years", "where", "much", "your",
    "way", "well", "down", "should", "because", "each", "just", "those", "people", "how",
    "too", "little", "state", "good", "very", "make", "world", "still", "own", "see",
    "men", "work", "long", "get", "here", "between", "both", "life", "being", "under",
    "never", "day", "same", "another", "know", "while", "last", "might", "us", "great",
    "old", "year", "off", "come", "since", "against", "go", "came", "right", "used",
    "take", "three",
)


def make_salt(seed: int, *parts: object) -> str:
    """Deterministic 12-hex-character cache-busting salt for a run key."""
    key = ":".join([str(seed), *[str(p) for p in parts]])
    return hashlib.blake2b(key.encode("utf-8"), digest_size=6).hexdigest()


@dataclass
class BuiltPrompt:
    """A fully assembled prompt plus bookkeeping about how it was sized."""

    kind: str  # "speed" | "niah"
    content: str
    target_tokens: int
    salt: str | None = None
    content_tokens: int | None = None
    prompt_tokens_expected: int | None = None
    method: str = "tokenizer"  # "tokenizer" | "heuristic"
    blocks: int = 0
    pad_tokens: int | None = None
    words: int | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def prompt_tokens_target(self) -> int:
        return self.target_tokens

    def as_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "target_tokens": self.target_tokens,
            "salt": self.salt,
            "content_tokens": self.content_tokens,
            "prompt_tokens_expected": self.prompt_tokens_expected,
            "build_method": self.method,
            "blocks": self.blocks,
            "pad_tokens": self.pad_tokens,
            "meta": self.meta,
        }


class PromptFactory:
    """Builds speed and NIAH prompts of a requested token length."""

    def __init__(
        self,
        *,
        seed: int = 42,
        count_tokens: Callable[[str], int | None] | None = None,
        template_delta: int | None = None,
        header: str = DEFAULT_HEADER,
    ) -> None:
        self.seed = int(seed)
        self.header = header
        self.count_tokens = count_tokens
        self.template_delta = template_delta
        self.exact = count_tokens is not None and template_delta is not None
        self.stream = DocumentStream(seed=self.seed, header=header)
        self._pad_cache: dict[int, str] = {}
        self._block_tokens: int | None = None
        # Heuristic-mode calibration state (used only when no tokenizer exists).
        self._ratio = 1.32
        self._corr_words: dict[str, float] = {}
        self._template_est: dict[str, float] = {}

    # ------------------------------------------------------------------ helpers
    def _count(self, text: str) -> int:
        assert self.count_tokens is not None
        value = self.count_tokens(text)
        if value is None:
            raise RuntimeError("Tokenizer became unavailable during prompt building")
        return int(value)

    def _block_cost(self) -> int:
        if self._block_tokens is None:
            sep = self._count("\n\n")
            self._block_tokens = max(1, self._count(self.stream.block(0) + "\n\n") - sep)
        return self._block_tokens

    def _count_pad(self, pad: str) -> int:
        return self._count(pad)

    _PAD_PREFIX = "\n\nAdditional notes:"

    def _build_pad(self, need: int) -> str:
        """Return a filler text whose standalone token count is at most ``need``.

        The caller verifies the composed prompt and adjusts; the fitter usually
        lands exactly on ``need``.
        """
        if need <= 0:
            return ""
        cached = self._pad_cache.get(need)
        if cached is not None:
            return cached
        # Pick the longest decorative prefix that already fits; short gaps fall
        # back to bare words so even a 1-token gap can be filled.
        pad = ""
        cur = 0
        for base in (self._PAD_PREFIX, "\n\n", " ", ""):
            base_count = self._count_pad(base)
            if base_count <= need:
                pad, cur = base, base_count
                break
        if cur < need:
            # Bulk part: repeat " the" using a binary search on the repeat count.
            unit = " the"
            unit_cost = self._count_pad(pad + unit) - cur
            if unit_cost >= 1:
                target_n = max(0, (need - cur) // unit_cost - 2)
                best_n = 0
                lo, hi = 0, target_n
                # Establish an upper bound that is known to fit.
                hi = max(1, target_n)
                while self._count_pad(pad + unit * hi) <= need and hi < 4 * max(1, target_n) + 8:
                    best_n = hi
                    hi *= 2
                lo = best_n
                hi = max(hi, lo + 1)
                while lo + 1 < hi:
                    mid = (lo + hi) // 2
                    if self._count_pad(pad + unit * mid) <= need:
                        lo = mid
                    else:
                        hi = mid
                if lo > 0:
                    pad = pad + unit * lo
                    cur = self._count_pad(pad)
            # Tail: add single words that increase the token count by exactly 1.
            attempts = 0
            idx = 0
            while cur < need and attempts < 4 * need + 64:
                word = _FILLER_WORDS[idx % len(_FILLER_WORDS)]
                idx += 1
                attempts += 1
                trial = pad + " " + word
                count = self._count_pad(trial)
                if cur < count <= need:
                    pad = trial
                    cur = count
        self._pad_cache[need] = pad
        return pad

    def _fit_block_prefix(
        self, compose: Callable[[int], str], target: int
    ) -> tuple[int, str, int]:
        """Find ``k`` so that ``count(compose(k)) <= target`` and the gap is small."""
        per = self._block_cost()
        c0 = self._count(compose(0))
        if c0 > target:
            return 0, compose(0), c0
        k = max(0, int((target - c0) / per))
        text = compose(k)
        count = self._count(text)
        seen: set[int] = set()
        for _ in range(12):
            if k in seen:
                break
            seen.add(k)
            diff = target - count
            if diff < 0:
                step = max(1, int(math.ceil((-diff) / per)))
                k = max(0, k - step)
            elif diff >= per:
                k += max(1, diff // per)
            else:
                break
            text = compose(k)
            count = self._count(text)
        if count > target and k > 0:
            # Removing one block always frees at least one token, so this lands
            # under the target and the pad fills the gap exactly.
            k -= 1
            text = compose(k)
            count = self._count(text)
        return k, text, count

    def _assemble(
        self, head: str, compose_blocks: Callable[[int], str], tail: str, target: int
    ) -> tuple[str, int, int]:
        """Assemble ``head + blocks + pad + tail`` to exactly ``target`` tokens."""
        tail_count = self._count(tail)
        budget = target - tail_count
        k, text, count = self._fit_block_prefix(compose_blocks, budget)
        full = text + tail
        full_count = self._count(full)
        pad_need = target - full_count
        for _ in range(4):
            pad = self._build_pad(pad_need)
            full = text + pad + tail
            full_count = self._count(full)
            if full_count == target:
                break
            new_need = pad_need + (target - full_count)
            if new_need <= 0:
                pad = ""
                full = text + tail
                full_count = self._count(full)
                break
            if new_need == pad_need:
                break
            pad_need = new_need
        return full, k, full_count

    # ------------------------------------------------------------- speed prompt
    def _speed_prefix(self, salt: str | None) -> str:
        prefix = self.header
        if salt:
            prefix = f"Session {salt}.\n\n{prefix}"
        return prefix

    def build_speed_prompt(
        self, target_tokens: int, salt: str | None, task: str | None = None
    ) -> BuiltPrompt:
        """Build a document prompt of exactly ``target_tokens`` prompt tokens.

        ``task`` appends a fixed instruction after the documents (inside the same token budget),
        so the model answers a defined task instead of continuing filler text. The task text is
        identical for every context so decode speed and draft acceptance stay comparable.
        """
        target_tokens = int(target_tokens)
        tail = f"\n\nTask: {task.strip()}" if (task and task.strip()) else ""
        if self.exact:
            prefix = self._speed_prefix(salt)
            delta = int(self.template_delta or 0)
            content_target = max(1, target_tokens - delta)
            compose = lambda k: prefix + ("\n\n" + join_blocks(self.stream.blocks(k)) if k else "")  # noqa: E731
            full, k, count = self._assemble(prefix, compose, tail, content_target)
            # _assemble inserts the pad between the blocks and the tail.
            expected = count + delta
            return BuiltPrompt(
                kind="speed",
                content=full,
                target_tokens=target_tokens,
                salt=salt,
                content_tokens=count,
                prompt_tokens_expected=expected,
                method="tokenizer",
                blocks=k,
                meta={
                    "header_tokens": self._count(prefix),
                    "template_delta": delta,
                    "task_tokens": self._count(tail) if tail else 0,
                },
            )
        prompt = self._build_heuristic_speed(target_tokens, salt)
        if tail:
            prompt.content = prompt.content + tail
        return prompt

    def _build_heuristic_speed(self, target_tokens: int, salt: str | None) -> BuiltPrompt:
        key = f"speed:{target_tokens}"
        corr = self._corr_words.get(key, 0.0)
        tpl = self._template_est.get(key, 0.0)
        words_budget = max(4, int(round((target_tokens - tpl) / self._ratio)) + int(round(corr)))
        content = self._heuristic_content(words_budget, salt)
        return BuiltPrompt(
            kind="speed",
            content=content,
            target_tokens=target_tokens,
            salt=salt,
            content_tokens=None,
            prompt_tokens_expected=None,
            method="heuristic",
            blocks=words_budget // 40,
            words=len(content.split()),
        )

    def _heuristic_content(self, words_budget: int, salt: str | None) -> str:
        """Build header + blocks + word pad with roughly ``words_budget`` words."""
        prefix = self._speed_prefix(salt)
        used = len(prefix.split())
        parts = [prefix]
        index = 0
        while used + 45 < words_budget:
            block = self.stream.block(index)
            index += 1
            parts.append(block)
            used += len(block.split())
        pad_words: list[str] = []
        remaining = max(0, words_budget - used - 3)
        if remaining > 0:
            pad_words.append("Additional")
            pad_words.append("notes:")
            i = 0
            while len(pad_words) < remaining + 2:
                pad_words.append(_FILLER_WORDS[i % len(_FILLER_WORDS)])
                i += 1
        content = "\n\n".join(parts)
        if pad_words:
            content += "\n\n" + " ".join(pad_words)
        return content

    # -------------------------------------------------------------- NIAH prompt
    QUESTION = (
        "\n\nQuestion: What is the secret passphrase mentioned in this document?"
        " Reply with the passphrase only."
    )

    @staticmethod
    def needle_text(passphrase: str) -> str:
        return (
            "\n\nImportant note: the secret passphrase is "
            f"{passphrase}. Keep this passphrase in mind for the question at the end.\n\n"
        )

    def build_niah_prompt(
        self, target_tokens: int, position: float, passphrase: str, salt: str | None
    ) -> BuiltPrompt:
        """Build a haystack of ``target_tokens`` prompt tokens with one needle.

        ``position`` is the depth fraction (0.0 = start of the haystack, 1.0 =
        right before the question).
        """
        target_tokens = int(target_tokens)
        position = min(1.0, max(0.0, float(position)))
        needle = self.needle_text(passphrase)
        if self.exact:
            prefix = self._speed_prefix(salt) + "\n\n"
            head_base = prefix
            question = self.QUESTION
            delta = int(self.template_delta or 0)
            content_target = max(1, target_tokens - delta)
            needle_tokens = self._count(needle)
            question_tokens = self._count(question)
            haystack_tokens_target = max(1, content_target - question_tokens)
            left_goal = position * haystack_tokens_target
            per = self._block_cost()
            if position >= 0.999:
                compose = lambda k: head_base + join_blocks(self.stream.blocks(k))  # noqa: E731
                full, k, count = self._assemble(
                    head_base, compose, needle + question, content_target
                )
                tokens_before = self._count(full) - self._count(needle + question)
            elif position <= 0.001:
                compose = lambda k: head_base + needle + join_blocks(self.stream.blocks(k))  # noqa: E731
                full, k, count = self._assemble(compose(0), compose, question, content_target)
                tokens_before = self._count(head_base)
            else:
                left_blocks = max(1, int(left_goal / per))
                left_text = head_base + join_blocks(self.stream.blocks(left_blocks))
                # Correct the left size so the needle depth is close to the target.
                for _ in range(4):
                    left_count = self._count(left_text) - self._count(head_base)
                    diff = left_goal - left_count
                    if abs(diff) < per / 2:
                        break
                    left_blocks = max(0, left_blocks + int(round(diff / per)))
                    left_text = head_base + join_blocks(self.stream.blocks(left_blocks))
                head = left_text + needle
                start_index = left_blocks
                compose = lambda k, s=start_index: head + (  # noqa: E731
                    join_blocks(self.stream.blocks(s + k)[s:]) if k else ""
                )
                full, k, count = self._assemble(head, compose, question, content_target)
                tokens_before = self._count(left_text)
            expected = count + delta
            haystack_tokens = max(1, count - question_tokens)
            depth = min(1.0, max(0.0, (tokens_before + needle_tokens / 2.0) / haystack_tokens))
            return BuiltPrompt(
                kind="niah",
                content=full,
                target_tokens=target_tokens,
                salt=salt,
                content_tokens=count,
                prompt_tokens_expected=expected,
                method="tokenizer",
                blocks=k,
                meta={
                    "position": position,
                    "needle_depth_actual": round(depth, 4),
                    "passphrase": passphrase,
                },
            )
        # Heuristic NIAH: approximate placement, approximate length.
        key = f"niah:{target_tokens}"
        corr = self._corr_words.get(key, 0.0)
        tpl = self._template_est.get(key, 0.0)
        words_budget = max(8, int(round((target_tokens - tpl) / self._ratio)) + int(round(corr)))
        prefix = self._speed_prefix(salt) + "\n\n"
        words_total = max(0, words_budget - len(prefix.split()) - len(self.QUESTION.split()))
        left_target = int(words_total * position)
        used = 0
        left: list[str] = []
        index = 0
        while used + 45 < left_target and index < 100000:
            block = self.stream.block(index)
            index += 1
            left.append(block)
            used += len(block.split())
        right: list[str] = []
        while used + 45 < words_total - 45 and index < 100000:
            block = self.stream.block(index)
            index += 1
            right.append(block)
            used += len(block.split())
        content = prefix + join_blocks(left) + self.needle_text(passphrase) + join_blocks(right)
        content += "\n\nAdditional notes:"
        remaining_words = max(0, words_budget - len(content.split()))
        content += "".join(
            " " + _FILLER_WORDS[i % len(_FILLER_WORDS)] for i in range(remaining_words)
        )
        content += self.QUESTION
        tokens_before = len(prefix.split()) + sum(len(b.split()) for b in left)
        depth = min(1.0, max(0.0, tokens_before / max(1, words_total)))
        return BuiltPrompt(
            kind="niah",
            content=content,
            target_tokens=target_tokens,
            salt=salt,
            content_tokens=None,
            prompt_tokens_expected=None,
            method="heuristic",
            words=len(content.split()),
            meta={
                "position": position,
                "needle_depth_actual": round(depth, 4),
                "passphrase": passphrase,
            },
        )

    # ------------------------------------------------------------- calibration
    def observe(self, built: BuiltPrompt, reported_prompt_tokens: int) -> None:
        """Feed back a backend-reported prompt token count (heuristic mode only)."""
        if built.method != "heuristic" or not built.words:
            return
        key = f"speed:{built.target_tokens}" if built.kind == "speed" else f"niah:{built.target_tokens}"
        tokens = float(reported_prompt_tokens)
        words = float(built.words)
        if words <= 0:
            return
        ratio = max(0.5, min(3.0, tokens / words))
        self._ratio = 0.5 * self._ratio + 0.5 * ratio
        observed_tpl = tokens - self._ratio * words
        self._template_est[key] = 0.5 * self._template_est.get(key, observed_tpl) + 0.5 * observed_tpl
        error = built.target_tokens - tokens
        self._corr_words[key] = self._corr_words.get(key, 0.0) + error / self._ratio
