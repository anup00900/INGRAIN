"""Deterministic R scoring (Innovation B) + preserve/discard rules."""

from __future__ import annotations

from typing import Optional

import numpy as np

from ingrain_lib.config import IngrainConfig
from ingrain_lib.retrieval import cosine_similarity


def compute_R(
    content: str,
    embedding,
    context_vector: Optional[np.ndarray],
    config: IngrainConfig,
) -> float:
    """Compute the R score for a memory.

    Innovation B: when `enable_deterministic_R=True` AND a `context_vector` is
    available, R is the cosine alignment between the memory's embedding and the
    context vector, mapped from [-1, 1] to [0.05, 0.95]. Otherwise returns
    `config.default_R`.

    Preserve and discard rule application happens in both cases.
    """
    if config.enable_deterministic_R and context_vector is not None:
        sim = cosine_similarity(embedding, context_vector.tolist())
        # map [-1, 1] -> [0.05, 0.95] (matches v3.1 engine)
        R = max(0.05, min(0.95, (sim + 1.0) / 2.0))
    else:
        R = config.default_R

    R = _apply_keyword_rules(content, R, config)
    return R


def _apply_keyword_rules(content: str, R: float, config: IngrainConfig) -> float:
    """Apply preserve / discard rules to the R score.

    Preserve match → R = min(R + preserve_boost, preserve_cap)
    Discard match → R = max(R * discard_multiplier, discard_floor)
    Preserve takes precedence (applied first).
    """
    text_lower = content.lower()

    for rule in config.preserve:
        if _keyword_match(text_lower, rule, config.min_keyword_len):
            R = min(R + config.preserve_boost, config.preserve_cap)
            break

    for rule in config.discard:
        if _keyword_match(text_lower, rule, config.min_keyword_len):
            R = max(R * config.discard_multiplier, config.discard_floor)
            break

    return R


def _keyword_match(text_lower: str, rule: str, min_len: int) -> bool:
    """Return True if any keyword in `rule` (length >= min_len) appears in text."""
    keywords = [w.strip().lower() for w in rule.split() if len(w.strip()) >= min_len]
    return any(kw in text_lower for kw in keywords)
