"""GaLore-style optimizer states in a low-rank gradient subspace (Zhao et al. 2024).

For an eligible matrix gradient `G (r, c)` keep an orthonormal basis
`P (c, k)` -- the top-`k` right singular vectors of `G`, `k = min(rank, r, c)`
-- and run AdamW8Bit's int8 moments on the projected gradient `G @ P`
`(r, k)` only. The update is projected back, `dW = dW' @ P^T`. Moment bytes
for the matrix fall from `2 * r * c` (two int8 moments) to `2 * r * k`, but
the fp8 basis `1 * c * k` bytes is held too and is not small: at rank 128
on a 768 x 3168 matrix the moments are 0.20 MB against 4.87 MB full,
while the e4m3 basis adds 0.41 MB, for 0.61 MB held (0.13x). Storage
hierarchy in this engine: int8 codes/states and fp8 bulk float (the
basis) are the tiers; bf16 appears only in the scale ledger (moment
block scales, whose fp8 rounding would move the update by percent --
see `research/VRAM-LEAN.md`); no fp32 tensor is stored, the SVD and
matmuls convert through fp32 registers transiently.

STATE RULE. A parameter projects iff its group marks `\"galore\"` (the builder
marks the decay partition) and it is 2-D with at least 16384 elements and
`c > rank` -- projecting a matrix whose input axis is already <= rank saves
nothing. Everything else (token table, norms, biases, small matrices) keeps
per-element int8 moments in the full space, exactly `AdamW8Bit`'s loop arm.

RE-PROJECTION. Every `reproj_every` steps per parameter the basis is rebuilt
from that step's gradient by SVD and the projected moments are reset to
zero: the old coordinates mean nothing in a new subspace, and GaLore's
reset is the honest cheap choice over rotating stale moments. The reset is
also the mechanism's known cost -- the steps right after a re-projection
run moment-free, and a stale subspace between re-projections ignores
gradient energy that rotates out of it. Both are measured in
`research/VRAM-LEAN.md`, not assumed away.

A per-parameter loop arm, not capturable in a CUDA graph (the SVD is a host
synchronisation). `state_dict` carries one extra tensor per projected
parameter (`proj`) beside the usual codes/scales/step.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import torch
from torch import nn
from torch.optim import Optimizer

from ..config import Config
from .eightbit import BLOCK_SIZE, dequantize, quantize, stochastic_round_bf16_
from .muon import BETAS, WEIGHT_DECAY

__all__ = ["GaLoreAdamW8Bit", "build_galore"]

_LAYOUT = (
    ("m", torch.int8),
    ("v", torch.int8),
    ("m_scale", torch.bfloat16),
    ("v_scale", torch.bfloat16),
    ("proj", torch.float8_e4m3fn),
)

_MIN_NUMEL = 1 << 14


def _projects(param: nn.Parameter, group: dict[str, Any], rank: int) -> bool:
    """Whether this parameter's states live in the projected subspace (state rule)."""
    if not group.get("galore", True):
        return False
    return param.dim() == 2 and param.numel() >= _MIN_NUMEL and param.shape[1] > rank


def _basis(grad32: torch.Tensor, rank: int) -> torch.Tensor:
    """Top-`rank` right singular vectors of `grad32`, as a `(c, k)` fp32 basis."""
    rows, cols = grad32.shape
    k = min(rank, rows, cols)
    _u, _s, vh = torch.linalg.svd(grad32, full_matrices=False)
    basis: torch.Tensor = vh[:k].t().contiguous()
    return basis


class GaLoreAdamW8Bit(Optimizer):
    """AdamW8Bit with projected moments for eligible matrices, full elsewhere."""

    def __init__(
        self,
        params: Iterable[nn.Parameter] | Iterable[dict[str, Any]],
        lr: float = 1e-3,
        betas: tuple[float, float] = BETAS,
        # eps floor is load-bearing in this engine: int8-quantised `v` codes
        # round small elements to zero, and at eps=1e-8 the denominator
        # collapses to eps for them (measured divergence, research/VRAM-LEAN.md).
        # 1e-4 matches fp32 AdamW on the synthetic gate; do not lower it.
        eps: float = 1e-4,
        weight_decay: float = WEIGHT_DECAY,
        block_size: int = BLOCK_SIZE,
        rank: int = 128,
        reproj_every: int = 50,
    ) -> None:
        """Bind the AdamW numbers, the subspace rank and the re-projection cadence."""
        if lr < 0.0:
            raise ValueError(f"lr={lr} is negative")
        if not 0.0 <= betas[0] < 1.0 or not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"betas={betas} must both be in [0, 1)")
        if block_size < 1:
            raise ValueError(f"block_size={block_size} is not a positive block")
        if rank < 1:
            raise ValueError(f"rank={rank} is not positive")
        if reproj_every < 1:
            raise ValueError(f"reproj_every={reproj_every} is not positive")
        defaults = {
            "lr": lr,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay,
            "block_size": block_size,
            "galore": True,
        }
        super().__init__(params, defaults)
        self.rank = rank
        self.reproj_every = reproj_every
        #: Re-projection events so far, across parameters; the bench divides the
        #: SVD time it measures around steps by this to price the cadence.
        self.reproj_count = 0

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore moments and bases, recasting codes/scales the loader widened."""
        super().load_state_dict(state_dict)
        for state in self.state.values():
            for key, dtype in _LAYOUT:
                value = state.get(key)
                if torch.is_tensor(value) and value.dtype != dtype:
                    state[key] = value.to(dtype)

    def _init_full(self, state: dict[str, Any], param: nn.Parameter, block: int) -> None:
        """Per-element int8 moments for a non-projected parameter."""
        size = param.numel()
        padded = size + (-size) % block
        blocks = (size + block - 1) // block
        state["step"] = 0
        state["m"] = torch.zeros(padded, dtype=torch.int8, device=param.device)
        state["v"] = torch.zeros(padded, dtype=torch.int8, device=param.device)
        state["m_scale"] = torch.zeros(blocks, dtype=torch.bfloat16, device=param.device)
        state["v_scale"] = torch.zeros(blocks, dtype=torch.bfloat16, device=param.device)

    def _init_projected(
        self, state: dict[str, Any], param: nn.Parameter, block: int, grad32: torch.Tensor
    ) -> None:
        """Projected int8 moments shaped `(rows, k)`, plus the basis from this grad."""
        rows = param.shape[0]
        basis = _basis(grad32, self.rank)
        size = rows * basis.shape[1]
        padded = size + (-size) % block
        blocks = (size + block - 1) // block
        state["step"] = 0
        state["proj"] = basis.to(device=param.device, dtype=torch.float8_e4m3fn)
        state["m"] = torch.zeros(padded, dtype=torch.int8, device=param.device)
        state["v"] = torch.zeros(padded, dtype=torch.int8, device=param.device)
        state["m_scale"] = torch.zeros(blocks, dtype=torch.bfloat16, device=param.device)
        state["v_scale"] = torch.zeros(blocks, dtype=torch.bfloat16, device=param.device)

    def _reproject(self, state: dict[str, Any], grad32: torch.Tensor) -> None:
        """Rebuild the basis from the current gradient and reset projected moments."""
        state["proj"] = _basis(grad32, self.rank).to(
            device=state["m"].device, dtype=torch.float8_e4m3fn
        )
        state["m"].zero_()
        state["v"].zero_()
        state["m_scale"].zero_()
        state["v_scale"].zero_()
        self.reproj_count += 1

    @torch.no_grad()
    def step(  # type: ignore[override]
        self, closure: Callable[[], torch.Tensor] | None = None
    ) -> torch.Tensor | None:
        """Apply one step; projected parameters update inside their subspace."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = float(group["lr"])
            beta1, beta2 = group["betas"]
            eps = float(group["eps"])
            decay = float(group["weight_decay"])
            block = int(group["block_size"])
            for param in group["params"]:
                if param.grad is None:
                    continue
                grad = param.grad
                if grad.is_sparse:
                    raise RuntimeError("GaLoreAdamW8Bit does not support sparse gradients")
                state = self.state[param]
                if not state:
                    if _projects(param, group, self.rank):
                        self._init_projected(state, param, block, grad.to(torch.float32))
                    else:
                        self._init_full(state, param, block)
                state["step"] = int(state["step"]) + 1
                k_step = int(state["step"])
                grad32 = grad.to(torch.float32)
                if "proj" in state:
                    if k_step > 1 and k_step % self.reproj_every == 0:
                        self._reproject(state, grad32)
                    basis = state["proj"].float()
                    shape = (param.shape[0], basis.shape[1])
                    size = shape[0] * shape[1]
                    projected_grad = grad32.reshape_as(param) @ basis
                    m = dequantize(state["m"], state["m_scale"], block)[:size].reshape(shape)
                    v = dequantize(state["v"], state["v_scale"], block)[:size].reshape(shape)
                    m.mul_(beta1).add_(projected_grad, alpha=1.0 - beta1)
                    v.mul_(beta2).addcmul_(projected_grad, projected_grad, value=1.0 - beta2)
                    denom = (v.sqrt() / (1.0 - beta2**k_step) ** 0.5).add_(eps)
                    update = (m / denom) * (-lr / (1.0 - beta1**k_step))
                    full = update @ basis.t()
                    m_codes, m_scales = quantize(m, block)
                    v_codes, v_scales = quantize(v, block)
                    state["m"], state["m_scale"] = m_codes, m_scales.to(torch.bfloat16)
                    state["v"], state["v_scale"] = v_codes, v_scales.to(torch.bfloat16)
                else:
                    size = param.numel()
                    m = dequantize(state["m"], state["m_scale"], block)[:size].reshape_as(param)
                    v = dequantize(state["v"], state["v_scale"], block)[:size].reshape_as(param)
                    m.mul_(beta1).add_(grad32, alpha=1.0 - beta1)
                    v.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
                    denom = (v.sqrt() / (1.0 - beta2**k_step) ** 0.5).add_(eps)
                    full = (m / denom) * (-lr / (1.0 - beta1**k_step))
                    m_codes, m_scales = quantize(m, block)
                    v_codes, v_scales = quantize(v, block)
                    state["m"], state["m_scale"] = m_codes, m_scales.to(torch.bfloat16)
                    state["v"], state["v_scale"] = v_codes, v_scales.to(torch.bfloat16)
                if param.dtype == torch.bfloat16:
                    new = param.detach().float()
                    if decay:
                        new.mul_(1.0 - lr * decay)
                    new.add_(full.reshape_as(param))
                    stochastic_round_bf16_(param, new)
                else:
                    if decay:
                        param.mul_(1.0 - lr * decay)
                    param.add_(full.reshape_as(param))
        return loss

    def projected_params(self) -> list[nn.Parameter]:
        """The parameters whose states live in the projected subspace."""
        out: list[nn.Parameter] = []
        for group in self.param_groups:
            for param in group["params"]:
                if _projects(param, group, self.rank):
                    out.append(param)
        return out


def build_galore(
    model: nn.Module, config: Config, *, rank: int = 128, reproj_every: int = 50
) -> Optimizer:
    """Build projected AdamW8Bit on `build_8bit`'s decay partition (matrices project)."""
    from .adana import decay_groups
    from .muon import ADAMW_BETAS, WEIGHT_DECAY

    decay, no_decay = decay_groups(model)
    if not decay and not no_decay:
        raise ValueError(
            "the optimizer was handed a model with no trainable parameter: "
            "train.trainable selected a slice that matches nothing"
        )
    groups: list[dict[str, Any]] = [
        {"params": decay, "weight_decay": WEIGHT_DECAY, "galore": True},
        {"params": no_decay, "weight_decay": 0.0, "galore": False},
    ]
    return GaLoreAdamW8Bit(
        groups,
        lr=config.train.lr,
        betas=ADAMW_BETAS,
        rank=rank,
        reproj_every=reproj_every,
    )
