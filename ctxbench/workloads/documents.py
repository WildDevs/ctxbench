"""Deterministic synthetic document corpus used as benchmark payload.

The corpus consists of repeated, readable documentation blocks. It is generated
deterministically from a seed so runs are reproducible, while block content
changes with the block index (so prefixes of different lengths are distinct and
prompt-cache reuse cannot happen accidentally).
"""

from __future__ import annotations

import random

DEFAULT_HEADER = "# Engineering reference corpus"

_NOUNS = (
    "controller", "pipeline", "scheduler", "buffer", "journal", "registry", "adapter",
    "session", "gateway", "allocator", "monitor", "runtime", "checkpoint", "segment",
    "cache", "queue", "worker", "index", "manifest", "module", "profile", "transport",
    "validator", "resolver", "collector", "dispatcher", "snapshot", "compactor", "ledger",
    "partition", "handler", "renderer", "tracer", "sampler", "emitter", "cursor", "frame",
    "packet", "channel", "endpoint", "shard", "volume", "replica", "tokenizer", "encoder",
    "decoder", "operator", "scheduler", "driver", "probe", "counter",
)

_ADJECTIVES = (
    "asynchronous", "buffered", "coalesced", "deterministic", "elastic", "fixed",
    "gradual", "hierarchical", "incremental", "journaled", "lazy", "modular",
    "nested", "ordered", "parallel", "persistent", "queued", "replicated", "shared",
    "streaming", "temporary", "unified", "versioned", "weighted", "bounded",
    "adaptive", "compact", "segmented", "batched", "layered",
)

_SENTENCE_TEMPLATES = (
    "In section {i}, the {adj} {noun} is described together with the {adj2} {noun2}"
    " that the {noun3} requires.",
    "The {noun} references the {adj} {noun2} and the {noun3} listed in section {i}.1.",
    "According to the {noun}, a {adj} {noun2} reduces the {noun3} before the {noun4} starts.",
    "Section {i}.2 documents how the {noun} handles the {adj} {noun2} after each {noun3}",
    "During the {noun} pass, the {adj} {noun2} copies the {noun3} into the {adj2} {noun4}.",
    "Each {noun} keeps one {adj} {noun2} for the {noun3} and one {noun4} for the {adj2} patch.",
)


class DocumentStream:
    """Lazily generated, deterministic stream of documentation blocks."""

    def __init__(self, seed: int = 42, header: str = DEFAULT_HEADER) -> None:
        self.seed = int(seed)
        self.header = header
        self._blocks: list[str] = []

    def block(self, index: int) -> str:
        """Return block ``index`` (0-based), generating and caching it on demand."""
        while len(self._blocks) <= index:
            self._blocks.append(self._generate(len(self._blocks)))
        return self._blocks[index]

    def blocks(self, count: int) -> list[str]:
        """Return the first ``count`` blocks."""
        count = max(0, int(count))
        while len(self._blocks) < count:
            self._blocks.append(self._generate(len(self._blocks)))
        return self._blocks[:count]

    def _generate(self, index: int) -> str:
        rng = random.Random(f"{self.seed}:{index}")
        number = index + 1
        lines = [f"## Section {number}: {rng.choice(_ADJECTIVES)} {rng.choice(_NOUNS)} notes"]
        sentence_count = 4
        chosen = rng.sample(_SENTENCE_TEMPLATES, k=sentence_count)
        for template in chosen:
            lines.append(
                template.format(
                    i=number,
                    adj=rng.choice(_ADJECTIVES),
                    adj2=rng.choice(_ADJECTIVES),
                    noun=rng.choice(_NOUNS),
                    noun2=rng.choice(_NOUNS),
                    noun3=rng.choice(_NOUNS),
                    noun4=rng.choice(_NOUNS),
                )
            )
        return "\n".join(lines)


def join_blocks(blocks: list[str]) -> str:
    """Join blocks with a blank line between them."""
    return "\n\n".join(blocks)
