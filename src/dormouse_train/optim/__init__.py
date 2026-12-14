"""Optimizer selection: one import for the trainer."""

from __future__ import annotations

from . import rowlr
from .adana import decay_groups
from .eightbit import AdamW8Bit, state_bytes
from .muon import ADAMW_BETAS, BETAS, WEIGHT_DECAY, Muon, build_optimizer

__all__ = [
    "ADAMW_BETAS",
    "BETAS",
    "WEIGHT_DECAY",
    "AdamW8Bit",
    "Muon",
    "build_optimizer",
    "decay_groups",
    "rowlr",
    "state_bytes",
]
