"""IngrainConfig — frozen-during-experiment configuration with 8 feature flags."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Union


@dataclass
class IngrainConfig:
    """All hyperparameters and feature flags for the engine.

    Single source of truth — frozen for an entire experiment per the
    publishable-benchmark spec § 3.1. Hyperparameters chosen on a held-out
    validation slice and never tuned per test item.
    """

    # ── Required ──────────────────────────────────────────────────────────
    agent_role: str

    # ── Hyperparameters (frozen across an experiment) ─────────────────────
    tau: float = 40.0
    durability: float = 8.0
    promote_threshold: float = 0.4
    forget_threshold: float = 0.02
    pyramid_interval: int = 3
    embedding_drift_rate: float = 0.05

    # ── Innovation B (deterministic R) ─────────────────────────────────────
    preserve: list = field(default_factory=list)
    discard: list = field(default_factory=list)
    preserve_boost: float = 0.15
    preserve_cap: float = 0.95
    discard_multiplier: float = 0.2
    discard_floor: float = 0.05
    min_keyword_len: int = 3
    default_R: float = 0.5

    # ── Innovation D (momentum) ────────────────────────────────────────────
    momentum_boost: float = 1.2
    momentum_decay: float = 0.85
    momentum_history_len: int = 5

    # ── Innovation E (entropy adaptive forget) ─────────────────────────────
    entropy_high_threshold: float = 0.85
    entropy_low_threshold: float = 0.4
    entropy_high_multiplier: float = 1.5
    entropy_low_multiplier: float = 0.7

    # ── Innovation G (cross-reinforcement) ─────────────────────────────────
    cross_reinforce_threshold: float = 0.5
    cross_reinforce_max: int = 3

    # ── Engine internals ───────────────────────────────────────────────────
    dedup_threshold: float = 0.90
    min_promote_frequency: int = 2
    max_theme_clusters: int = 5
    embedding_model: str = "text-embedding-3-large"
    formula_name: str = "ingrain"

    # ── 8 innovation flags (A-H) — all ON for the headline result ──────────
    enable_context_vector: bool = True            # A
    enable_deterministic_R: bool = True           # B
    enable_pyramid: bool = True                   # C
    enable_momentum: bool = True                  # D
    enable_entropy_adaptive_forget: bool = True   # E
    enable_evolving_embeddings: bool = True       # F
    enable_cross_reinforcement: bool = True       # G
    enable_entity_augmentation: bool = True       # H

    def __post_init__(self) -> None:
        if self.tau <= 0:
            raise ValueError(f"tau must be > 0, got {self.tau}")
        if not 0.0 <= self.forget_threshold <= 1.0:
            raise ValueError(f"forget_threshold must be in [0, 1], got {self.forget_threshold}")
        if not 0.0 <= self.promote_threshold <= 1.0:
            raise ValueError(f"promote_threshold must be in [0, 1], got {self.promote_threshold}")
        if self.durability <= 0:
            raise ValueError(f"durability must be > 0, got {self.durability}")

    def save(self, path: Union[Path, str]) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path: Union[Path, str]) -> "IngrainConfig":
        return cls(**json.loads(Path(path).read_text()))

    def frozen_dict(self) -> dict:
        """Hashable-ish dict representation for logging / cache keys."""
        return asdict(self)
