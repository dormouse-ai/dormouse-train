"""Optimizer selection: one import for the trainer."""

from __future__ import annotations

from .adana import ALPHA_TILDE, DELTA, EPS, KAPPA, OMEGA, WD_WARMUP_FRACTION, ADana
from .eightbit import BLOCK_SIZE, AdamW8Bit, build_8bit, state_bytes
from .muon import (
    ADAMW_BETAS,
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
    "ADAMW_BETAS",
    "ALPHA_TILDE",
    "BETAS",
    "BLOCK_SIZE",
    "COLROW_EPS",
    "DELTA",
    "EPS",
    "KAPPA",
    "MUON_MOMENTUM",
    "NS_COEFFS",
    "NS_EPS",
    "NS_POWER_ITERS",
    "NS_STEPS",
    "OMEGA",
    "WD_WARMUP_FRACTION",
    "WEIGHT_DECAY",
    "ADana",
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
