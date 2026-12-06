"""The fused KDA backend switch, split from the layer so `kda.py` stays one screen.

The adapter in `dormouse_kernels.engine.kda_fla` is the default on CUDA: the
200-step paired gate on the shipped 100M-v2 shape (18L x 576, 14 KDA + 4 GQA,
b1 x 8192, loop2, 3 seeds) measured mean dBPB -0.0005, while the eager chunk
core runs at 857 tok/s against FLA's 19 663. `DORMOUSE_KDA_FLA=0` selects the
eager core. A missing dependency is a LoudError, never a silent fall back.
"""

from __future__ import annotations

import os
from typing import cast

import torch
from dormouse_core.errors import LoudError

__all__ = ["fla_requested"]

_FLA_ENV = "DORMOUSE_KDA_FLA"

#: On since the shipped-shape gate: mean dBPB -0.0005, and 23x the eager step rate.
_DEFAULT = "1"


def fla_requested() -> bool:
    """Whether the fused backend is on (default: on; set the env to 0 to disable)."""
    return os.getenv(_FLA_ENV, _DEFAULT).strip().lower() not in {"0", "off", "false", "no"}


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
            "put dormouse-kernels/src on PYTHONPATH, or set DORMOUSE_KDA_FLA=0 "
            "to run the eager chunk core",
        ) from exc
    return cast(tuple[torch.Tensor, torch.Tensor], chunk_kda_fla(q, k, v, alpha, beta, chunk=chunk))
