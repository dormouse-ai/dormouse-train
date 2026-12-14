"""Backend switch for the fused KDA kernel.

On CUDA the default is the adapter in `dormouse_kernels.engine.kda_fla`;
`DORMOUSE_KDA_FLA=0` selects the eager chunk core in `kda.py`. A missing kernels
package is a LoudError, never a silent fall back to eager timings.
"""

from __future__ import annotations

import os

import torch
from dormouse_core.errors import LoudError

__all__ = ["fla_requested"]

_ENV = "DORMOUSE_KDA_FLA"


def fla_requested() -> bool:
    """True unless the env var names the eager core."""
    return os.getenv(_ENV, "1").strip().lower() not in {"0", "off", "false", "no"}


def _chunk_kda_fla(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    *,
    chunk: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Call the fused adapter, naming the missing dependency when there is one."""
    try:
        from dormouse_kernels.engine.kda_fla import chunk_kda_fla
    except ImportError as exc:
        raise LoudError(
            f"{_ENV}=1 but the kernels package is not importable",
            "put dormouse-kernels/src on PYTHONPATH, or set DORMOUSE_KDA_FLA=0 "
            "to run the eager chunk core",
        ) from exc
    return chunk_kda_fla(q, k, v, alpha, beta, chunk=chunk)
