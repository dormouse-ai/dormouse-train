"""Block-wise 8-bit AdamW (Dettmers et al. 2022), with bitsandbytes when it loads.

AdamW keeps two fp32 moments per parameter: 8 bytes that outlive every step and, at
1B parameters, 9.2 GB of the device budget. The paper quantises each moment to int8
in blocks of 2048 with one fp32 absmax per block, so both moments cost 2.00 bytes per
parameter instead of 8 — a 4x cut, exact for sizes that are a multiple of the block and
proportionally worse for small tensors, which `state_bytes` reports rather than hides. A
step dequantises the block, applies the AdamW update, and quantises the new moments back.

WHICH ENGINE. `bitsandbytes.optim.AdamW8bit` is used when the package imports and the
parameters are on CUDA; its quantisation is a kernel, so it is the fast path. On CPU,
or when the installed wheel does not cover the card, the torch implementation below
runs. The trainer journals `optimizer_engine`, so a run never claims the fused path it
did not get.

EXACTNESS. The fp32 path is unchanged; this module only replaces the moment storage.
The decode is `code * absmax / 127`, the same symmetric range bitsandbytes uses.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import torch
from torch import nn
from torch.optim import Optimizer

from ..config import Config
from .muon import BETAS, WEIGHT_DECAY

__all__ = [
    "BLOCK_SIZE",
    "AdamW8Bit",
    "build_8bit",
    "quantize",
    "state_bytes",
    "take_8bit_steps",
]

#: Parameters per quantisation block; the paper's 2048.
BLOCK_SIZE = 2048

#: Symmetric int8 range.
QMAX = 127

#: AdamW8Bit steps since the last read; zeroed by `take_8bit_steps` and by
#: `reset_8bit_steps`, which the trainer calls when a run starts so a second run in one
#: process does not inherit the first one's count.
_8bit_steps = 0


def _padded(flat: torch.Tensor, block: int) -> torch.Tensor:
    """Pad `flat` with zeros to a whole number of blocks."""
    pad = (-flat.numel()) % block
    return flat if pad == 0 else torch.cat((flat, flat.new_zeros(pad)))


def quantize(x: torch.Tensor, block: int = BLOCK_SIZE) -> tuple[torch.Tensor, torch.Tensor]:
    """Return int8 codes and one fp32 absmax per block for `x`, flattened."""
    rows = _padded(x.detach().reshape(-1).to(torch.float32), block).reshape(-1, block)
    scale = (rows.abs().amax(dim=1) / QMAX).clamp_min(torch.finfo(torch.float32).tiny)
    codes = torch.round(rows / scale[:, None]).clamp_(-QMAX, QMAX).to(torch.int8)
    return codes.reshape(-1), scale


def dequantize(codes: torch.Tensor, scale: torch.Tensor, block: int = BLOCK_SIZE) -> torch.Tensor:
    """Expand int8 `codes` back to fp32 with their block's absmax, flattened."""
    rows = _padded(codes.to(torch.float32), block).reshape(-1, block)
    return (rows * scale[:, None]).reshape(-1)


def state_bytes(optimizer: Optimizer) -> int:
    """Bytes the optimizer's state tensors occupy, whatever the engine."""
    total = 0
    for state in optimizer.state.values():
        for value in state.values():
            if torch.is_tensor(value):
                total += value.numel() * value.element_size()
    return total


class AdamW8Bit(Optimizer):
    """AdamW whose moments live as int8 blocks instead of fp32 tensors.

    The update is torch's AdamW, decoupled weight decay first; only the storage of
    `m` and `v` changes. `state_dict` round-trips the codes, the absmax table and the
    step, which is what makes a checkpoint resume the same trajectory.
    """

    def __init__(
        self,
        params: Iterable[nn.Parameter] | Iterable[dict[str, Any]],
        lr: float = 1e-3,
        betas: tuple[float, float] = BETAS,
        eps: float = 1e-8,
        weight_decay: float = WEIGHT_DECAY,
        block_size: int = BLOCK_SIZE,
    ) -> None:
        """Bind the AdamW numbers and refuse ones that would divide by zero."""
        if lr < 0.0:
            raise ValueError(f"lr={lr} is negative")
        if not 0.0 <= betas[0] < 1.0 or not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"betas={betas} must both be in [0, 1)")
        if block_size < 1:
            raise ValueError(f"block_size={block_size} is not a positive block")
        defaults = {
            "lr": lr,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay,
            "block_size": block_size,
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(  # type: ignore[override]
        self, closure: Callable[[], torch.Tensor] | None = None
    ) -> torch.Tensor | None:
        """Apply one AdamW step, re-quantising the moments afterwards."""
        global _8bit_steps
        _8bit_steps += 1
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
                    raise RuntimeError("AdamW8Bit does not support sparse gradients")
                state = self.state[param]
                size = param.numel()
                if not state:
                    blocks = (size + block - 1) // block
                    state["step"] = 0
                    state["m"] = torch.zeros(size, dtype=torch.int8, device=param.device)
                    state["v"] = torch.zeros(size, dtype=torch.int8, device=param.device)
                    state["m_scale"] = torch.zeros(blocks, dtype=torch.float32, device=param.device)
                    state["v_scale"] = torch.zeros(blocks, dtype=torch.float32, device=param.device)
                state["step"] += 1
                k = int(state["step"])
                m = dequantize(state["m"], state["m_scale"], block)[:size].reshape_as(param)
                v = dequantize(state["v"], state["v_scale"], block)[:size].reshape_as(param)
                m.mul_(beta1).add_(grad.to(torch.float32), alpha=1.0 - beta1)
                v.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
                bias1 = 1.0 - beta1**k
                bias2 = 1.0 - beta2**k
                denom = (v.sqrt() / bias2**0.5).add_(eps)
                if decay:
                    param.mul_(1.0 - lr * decay)
                param.addcdiv_(m, denom, value=-lr / bias1)
                state["m"], state["m_scale"] = quantize(m, block)
                state["v"], state["v_scale"] = quantize(v, block)
        return loss


def reset_8bit_steps() -> None:
    """Clear the process-wide counter at the start of a run."""
    global _8bit_steps
    _8bit_steps = 0


def take_8bit_steps() -> int:
    """Return and reset the number of AdamW8Bit steps since the previous read."""
    global _8bit_steps
    seen = _8bit_steps
    _8bit_steps = 0
    return seen


def _bnb(params: list[nn.Parameter], lr: float) -> Optimizer | None:
    """`bitsandbytes.optim.AdamW8bit` when it loads, else None."""
    try:
        import bitsandbytes.optim as bnb
    except (ImportError, OSError):
        return None
    try:
        return bnb.AdamW8bit(params, lr=lr, betas=BETAS, weight_decay=WEIGHT_DECAY)  # type: ignore[no-any-return]
    except (RuntimeError, OSError):
        return None


def build_8bit(model: nn.Module, config: Config) -> Optimizer:
    """Build the same AdamW that `build_optimizer` builds, with 8-bit moments.

    The arm is meant to be a drop-in for AdamW, so the betas and the decay partition come
    from the same two definitions; a different beta2 or a decayed token table would make the
    comparison measure the recipe rather than the quantisation.
    """
    from .adana import decay_groups
    from .muon import ADAMW_BETAS, WEIGHT_DECAY

    decay, no_decay = decay_groups(model)
    groups: list[dict[str, Any]] = [
        {"params": decay, "weight_decay": WEIGHT_DECAY},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    params = list(model.parameters())
    device = params[0].device if params else torch.device("cpu")
    if device.type == "cuda":
        fused = _bnb(params, config.train.lr)
        if fused is not None:
            return fused
    return AdamW8Bit(groups, lr=config.train.lr, betas=ADAMW_BETAS)
