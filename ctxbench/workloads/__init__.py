"""Workloads: synthetic document prompts, exact-length prompt building and NIAH."""

from .documents import DEFAULT_HEADER, DocumentStream, join_blocks
from .niah import default_passphrase, extract_answer, normalize, score_response, trial_key
from .prompt_builder import BuiltPrompt, PromptFactory, make_salt

__all__ = [
    "DEFAULT_HEADER",
    "DocumentStream",
    "join_blocks",
    "default_passphrase",
    "extract_answer",
    "normalize",
    "score_response",
    "trial_key",
    "BuiltPrompt",
    "PromptFactory",
    "make_salt",
]
