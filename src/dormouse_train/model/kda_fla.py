"""The fused KDA backend switch, split from the layer so `kda.py` stays one screen.

`DORMOUSE_KDA_FLA=1` selects the adapter in `dormouse_kernels.engine.kda_fla` on
CUDA; the default is OFF because the app's paired gate refuted it (dBPB +0.0986
at b2 x s1024, 200 steps). A missing dependency is a LoudError, never a silent
fall back to the eager timing.
"""

from __future__ import annotations

import os

import torch
from dormouse_core.errors import LoudError

__all__ = ["fla_requested"]

_FLA_ENV = "DORMOUSE_KDA_FLA"


def fla_requested() -> bool:
    """Whether the caller asked for the fused backend (default: off)."""
    return os.getenv(_FLA_ENV, "0").strip().lower() not in {"0", "off", "false", "no"}


def _chunk_kda_fla(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    *,
    chunk: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Call the frozen FLA adapter in `dormouse_kernels`, naming a missing install."""
    try:
        from dormouse_kernels.engine.kda_fla import chunk_kda_fla
    except ImportError as exc:
        raise LoudError(
            f"{_FLA_ENV}=1 but the kernels package is not importable",
            "put dormouse-kernels/src on PYTHONPATH, or unset the flag to run the eager chunk core",
        ) from exc
    return chunk_kda_fla(q, k, v, alpha, beta, chunk=chunk)
