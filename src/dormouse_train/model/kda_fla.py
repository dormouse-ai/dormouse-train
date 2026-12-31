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
    alpha: torch.Tensor | None,
    beta: torch.Tensor,
    *,
    chunk: int,
    log_alpha: torch.Tensor | None = None,
    use_qk_l2norm_in_kernel: bool = False,
    use_gate_in_kernel: bool = False,
    disable_recompute: bool = False,
    initial_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Call the fused adapter, naming the missing dependency when there is one.

    `initial_state` is an fp32 recurrent state [b, h, d, d] from a previous chunk;
    FLA supports it directly (`initial_state=...`, `output_final_state=True`).
    """
    if initial_state is not None:
        try:
            from fla.ops.kda import chunk_kda
        except ImportError as exc:
            raise LoudError(
                f"{_ENV}=1 but the kernels package is not importable",
                "put dormouse-kernels/src on PYTHONPATH, or set DORMOUSE_KDA_FLA=0 "
                "to run the eager chunk core",
            ) from exc
        qf, kf, vf, bf = q.float(), k.float(), v.float(), beta.float()
        if log_alpha is not None:
            g = log_alpha.float()
        elif alpha is not None:
            g = alpha.float().log()
        else:
            raise LoudError(
                "chunk_kda_fla needs alpha or log_alpha",
                "pass the decay alpha [b,h,s,d], or log-decay/gate logits via log_alpha",
            )
        out, state = chunk_kda(
            qf.transpose(1, 2),
            kf.transpose(1, 2),
            vf.transpose(1, 2),
            g.transpose(1, 2),
            bf.transpose(1, 2),
            scale=1.0,
            initial_state=initial_state,
            output_final_state=True,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            use_gate_in_kernel=use_gate_in_kernel,
            disable_recompute=disable_recompute,
            chunk_size=chunk,
        )
        return out.transpose(1, 2), state
    try:
        from dormouse_kernels.engine.kda_fla import chunk_kda_fla
    except ImportError as exc:
        raise LoudError(
            f"{_ENV}=1 but the kernels package is not importable",
            "put dormouse-kernels/src on PYTHONPATH, or set DORMOUSE_KDA_FLA=0 "
            "to run the eager chunk core",
        ) from exc
    result: tuple[torch.Tensor, torch.Tensor] = chunk_kda_fla(
        q,
        k,
        v,
        alpha,
        beta,
        chunk=chunk,
        log_alpha=log_alpha,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        use_gate_in_kernel=use_gate_in_kernel,
        disable_recompute=disable_recompute,
    )
    return result
