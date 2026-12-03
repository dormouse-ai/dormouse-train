"""Optimizer selection: one import for the trainer."""

from __future__ import annotations

from .eightbit import BLOCK_SIZE, AdamW8Bit, build_8bit, state_bytes
from .muon import (
    BETAS,
    COLROW_EPS,
    MUON_MOMENTUM,
    NS_COEFFS,
    NS_EPS,
    NS_POWER_ITERS,
    NS_STEPS,
    WEIGHT_DECAY,
    Muon,
    build_optimizer,
    colrow,
    polar,
    route,
    spectral_bound,
)

__all__ = [
    "BETAS",
    "BLOCK_SIZE",
    "COLROW_EPS",
    "MUON_MOMENTUM",
    "NS_COEFFS",
    "NS_EPS",
    "NS_POWER_ITERS",
    "NS_STEPS",
    "WEIGHT_DECAY",
    "AdamW8Bit",
    "Muon",
    "build_8bit",
    "build_optimizer",
    "colrow",
    "polar",
    "route",
    "spectral_bound",
    "state_bytes",
]
