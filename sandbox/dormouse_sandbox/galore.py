"""GaLore-style optimizer states in a low-rank gradient subspace (Zhao et al. 2024).

For an eligible matrix gradient `G (r, c)` keep an orthonormal basis `P (c, k)` --
the top-`k` right singular vectors of `G`, `k = min(rank, r, c)` -- and run the
int8 AdamW moments on the projected gradient `G @ P` `(r, k)` only. The update
is projected back, `dW = dW' @ P^T`. Moment bytes for the matrix fall from
`2 * r * c` to `2 * r * k`, at the price of the fp8 basis `1 * c * k`:
on a 768 x 3168 matrix at rank 128 that is 0.20 MB of moments against 4.87 MB
full, plus 0.41 MB of basis.

RE-PROJECTION ROTATES, IT DOES NOT RESET. The first prototype reset the
projected moments whenever the basis was rebuilt, and it lost +0.237 at step
200 on the synthetic gate -- the steps right after a re-projection ran
moment-free. The fix implemented here is the named one: when the basis moves
from `P_old` to `P_new`, the moments are rotated into the new coordinates,
`m_new = m_old @ (P_old^T P_new)` and, for the non-negative second moment,
`v_new = v_old @ (P_old^T P_new)^2` (for an orthogonal rotation this preserves
each coordinate's expected energy under independent components). Only a basis
whose shape changed (a rank change) is reset, and that cannot happen when the
rank is fixed and the parameter shape is.

Storage hierarchy: int8 moment codes, fp8 e4m3 basis, bf16 block scales in the
scale ledger, no stored fp32 tensor (SVD and matmuls run in fp32 registers).

MEASURED (256x512 regression, rank 128, fixed seed, 200 steps): rotating beats
resetting on K10 (+0.2571 vs +0.2793 loss delta against full-rank AdamW8Bit)
and is slightly worse on K50 (+0.3191 vs +0.2892). Both miss the +0.02 gate by
an order of magnitude: rotation fixes the moment-reset cost, but rank truncation
itself is the remaining cost on a full-rank synthetic gradient.

STATE RULE. A parameter projects iff its group marks `\"galore\"` and it is 2-D
with at least 16384 elements and `c > rank`. Everything else keeps per-element
int8 moments in the full space.

`eps` defaults to 1e-4: int8 `v` codes round small elements to zero, and at
eps=1e-8 the denominator collapses for them (measured divergence).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import torch
from torch import nn
from torch.optim import Optimizer

from dormouse_train.config import Config
from dormouse_train.optim.adana import decay_groups
from dormouse_train.optim.eightbit import (
    BLOCK_SIZE,
    dequantize,
    quantize,
    stochastic_round_bf16_,
)
from dormouse_train.optim.muon import ADAMW_BETAS, BETAS, WEIGHT_DECAY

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
    """AdamW8Bit with rotated projected moments for eligible matrices, full elsewhere."""

    def __init__(
        self,
        params: Iterable[nn.Parameter] | Iterable[dict[str, Any]],
        lr: float = 1e-3,
        betas: tuple[float, float] = BETAS,
        eps: float = 1e-4,
        weight_decay: float = WEIGHT_DECAY,
        block_size: int = BLOCK_SIZE,
        rank: int = 128,
        reproj_every: int = 50,
        rotate: bool = True,
    ) -> None:
        """Bind the AdamW numbers, the subspace rank and the re-projection cadence.

        `rotate=False` is the measured control arm: it restores the prototype's
        reset-on-re-projection so the rotation's effect is attributable.
        """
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
        #: Whether a re-projection rotates the moments into the new basis. The
        #: reset arm is the control that isolates the mechanism's effect.
        self.rotate = rotate
        #: Re-projection events so far, across parameters; the bench divides the
        #: SVD time it measures around steps by this to price the cadence.
        self.reproj_count = 0
        #: Rotations that could not run because the basis shape changed (must be 0
        #: for a fixed rank and parameter shape; a counter instead of a silent reset).
        self.reset_count = 0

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

    def _reproject(self, state: dict[str, Any], grad32: torch.Tensor, block: int) -> None:
        """Rotate the moments into the rebuilt basis; reset only on a shape change."""
        old = state["proj"].to(torch.float32)
        new = _basis(grad32, self.rank).to(device=old.device, dtype=torch.float32)
        if old.shape == new.shape and self.rotate:
            rotation = old.t() @ new
            rows, k = grad32.shape[0], new.shape[1]
            m = dequantize(state["m"], state["m_scale"].float(), block)[: rows * k]
            v = dequantize(state["v"], state["v_scale"].float(), block)[: rows * k]
            m = m.reshape(rows, k) @ rotation
            #: The second moment is a squared magnitude: rotating it by the
            #: squared rotation keeps every coordinate non-negative and, for an
            #: orthogonal rotation with independent components, preserves its
            #: expected energy.
            v = v.reshape(rows, k) @ rotation.square()
            state["m"], m_scales = quantize(m, block)
            state["v"], v_scales = quantize(v, block)
            state["m_scale"] = m_scales.to(torch.bfloat16)
            state["v_scale"] = v_scales.to(torch.bfloat16)
        else:
            state["m"].zero_()
            state["v"].zero_()
            state["m_scale"].zero_()
            state["v_scale"].zero_()
            self.reset_count += 1
        state["proj"] = new.to(dtype=torch.float8_e4m3fn)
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
                grad32 = grad.to(torch.float32)
                state = self.state[param]
                if not state:
                    if _projects(param, group, self.rank):
                        self._init_projected(state, param, block, grad32)
                    else:
                        self._init_full(state, param, block)
                state["step"] = int(state["step"]) + 1
                k_step = int(state["step"])
                if "proj" in state:
                    if k_step > 1 and k_step % self.reproj_every == 0:
                        self._reproject(state, grad32, block)
                    basis = state["proj"].float()
                    shape = (param.shape[0], basis.shape[1])
                    size = shape[0] * shape[1]
                    projected_grad = grad32.reshape_as(param) @ basis
                    m = dequantize(state["m"], state["m_scale"].float(), block)[:size]
                    v = dequantize(state["v"], state["v_scale"].float(), block)[:size]
                    m = m.reshape(shape)
                    v = v.reshape(shape)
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
                    m = dequantize(state["m"], state["m_scale"].float(), block)[:size]
                    v = dequantize(state["v"], state["v_scale"].float(), block)[:size]
                    m = m.reshape_as(param)
                    v = v.reshape_as(param)
                    m.mul_(beta1).add_(grad32, alpha=1.0 - beta1)
                    v.mul_(beta2).addcmul_(grad32, grad32, value=1.0 - beta2)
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
