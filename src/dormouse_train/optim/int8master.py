"""An int8 master weight: block-quantised codes standing in for a bf16 shadow.

A bf16 master costs 2 bytes per parameter and still cannot take a sub-ulp
AdamW delta without stochastic rounding (see `eightbit`'s loop arm). An
int8 master in 2048-blocks costs 1 byte per parameter plus one fp32 absmax
per block (~0.002 B/p) and takes the update the same way: form the fp32
target `dequantise(master) + delta`, then stochastic-round it back onto the
block grid, so the expected step is the fp32 delta. The forward reads
`float()` (or `bf16()` for a bf16 matmul); no fp32 shadow tensor exists.

Prototype boundary, stated plainly: this is the master representation and
its update rule, exercised on synthetic trajectories. Wiring it into the
model -- parameters becoming buffers, the ternary read deriving codes from
`float()` instead of a shadow parameter, the trainer's checkpoint writing
codes -- is the follow-up in `research/VRAM-LEAN.md`; the delta an optimizer
hands it is today's AdamW delta either way.
"""

from __future__ import annotations

import torch

from .eightbit import BLOCK_SIZE, QMAX, dequantize, quantize

__all__ = ["Int8Master"]


class Int8Master:
    """Blockwise int8 master weights for one tensor, updated by stochastic rounding."""

    def __init__(self, weight: torch.Tensor, block: int = BLOCK_SIZE) -> None:
        """Quantise `weight` into int8 codes and per-block fp32 absmax scales."""
        if block < 1:
            raise ValueError(f"block_size={block} is not a positive block")
        self.shape = weight.shape
        self.numel_value = weight.numel()
        self.block = block
        codes, scales = quantize(weight.detach().to(torch.float32), block)
        self.codes = codes
        self.scales = scales

    def float(self) -> torch.Tensor:
        """The fp32 master value, shaped like the original weight."""
        flat = dequantize(self.codes, self.scales, self.block).reshape(-1)[: self.numel_value]
        return flat.reshape(self.shape)

    def bf16(self) -> torch.Tensor:
        """The master value in bf16, for a forward that matmuls in bf16."""
        return self.float().to(torch.bfloat16)

    def bytes(self) -> int:
        """Bytes held now: int8 codes plus fp32 block scales."""
        return self.codes.numel() + 4 * self.scales.numel()

    @torch.no_grad()
    def apply_delta(
        self, delta: torch.Tensor, generator: torch.Generator | None = None
    ) -> torch.Tensor:
        """Add the fp32 `delta` by stochastic rounding onto the block grid.

        Returns the new fp32 master value. The rounding is unbiased per
        element: `floor(x)` plus one with probability `x - floor(x)`, clamped
        to the symmetric int8 range after scaling by the block absmax.
        """
        target = (self.float() + delta.detach().to(torch.float32)).reshape(-1)
        pad = (-target.numel()) % self.block
        rows = (
            torch.cat((target, target.new_zeros(pad))).reshape(-1, self.block)
            if pad
            else target.reshape(-1, self.block)
        )
        scale = (rows.abs().amax(dim=1) / QMAX).clamp_min(torch.finfo(torch.float32).tiny)
        scaled = rows / scale[:, None]
        base = scaled.floor()
        frac = scaled - base
        pick = (
            torch.rand(scaled.shape, generator=generator, device=scaled.device, dtype=torch.float32)
            < frac
        )
        codes = (base + pick.to(torch.float32)).clamp_(-QMAX, QMAX).to(torch.int8)
        self.codes = codes.reshape(-1)
        self.scales = scale
        return self.float()
