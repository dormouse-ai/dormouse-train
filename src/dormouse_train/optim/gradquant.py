"""Int8 gradients with optional error feedback -- a measured prototype, not a default.

Block-quantising a gradient to int8 (2048-blocks, stochastic rounding)
costs 1 byte per element against bf16's 2. The catch this module exists
to price: error feedback only helps if the quantisation error is carried
somewhere, and that somewhere is a residual tensor. In this engine's
storage hierarchy the residual is int8 too (block codes + bf16 block
scales in the scale ledger): int8 grads + int8 residual = 2.00 B/p, the
same bytes as bf16 gradients outright -- so feedback buys fidelity, not
memory. Stochastic rounding without feedback is unbiased, costs
1.00 B/p, and keeps the full per-step noise in the update.

So the honest accounting question is empirical: how large is the gradient
error, and does the loss notice? `research/VRAM-LEAN.md` measures both
arms on the synthetic harness and the stack keeps whichever the loss
gate admits at its stated bytes. Nothing in the trainer calls this.
"""

from __future__ import annotations

import torch

from .eightbit import BLOCK_SIZE, QMAX, dequantize, quantize

__all__ = ["Int8GradQuantizer"]


class Int8GradQuantizer:
    """Per-tensor int8 gradient quantiser with an optional carried residual."""

    def __init__(
        self,
        block: int = BLOCK_SIZE,
        *,
        error_feedback: bool = False,
        stochastic: bool = True,
    ) -> None:
        """Bind the block size and the residual policy (int8 residual when carried)."""
        if block < 1:
            raise ValueError(f"block_size={block} is not a positive block")
        self.block = block
        self.error_feedback = error_feedback
        self.stochastic = stochastic
        self._residual_codes: dict[int, torch.Tensor] = {}
        self._residual_scales: dict[int, torch.Tensor] = {}

    def bytes_per_element(self) -> float:
        """Held bytes per element: int8 codes + bf16 block scales, plus int8 residual."""
        held = 1.0 + 2.0 * (1.0 / self.block)
        if self.error_feedback:
            held += 1.0 + 2.0 * (1.0 / self.block)
        return held

    @torch.no_grad()
    def __call__(
        self, grad: torch.Tensor, key: int, generator: torch.Generator | None = None
    ) -> torch.Tensor:
        """Return the dequantised gradient for `grad` (same dtype), keeping the error."""
        flat = grad.detach().to(torch.float32).reshape(-1)
        if self.error_feedback and key in self._residual_codes:
            residual = dequantize(
                self._residual_codes[key], self._residual_scales[key].float(), self.block
            )
            if residual.numel() >= flat.numel():
                flat = flat + residual.reshape(-1)[: flat.numel()]
        pad = (-flat.numel()) % self.block
        rows = (
            torch.cat((flat, flat.new_zeros(pad))).reshape(-1, self.block)
            if pad
            else flat.reshape(-1, self.block)
        )
        scale = (rows.abs().amax(dim=1) / QMAX).clamp_min(torch.finfo(torch.float32).tiny)
        scaled = rows / scale[:, None]
        if self.stochastic:
            base = scaled.floor()
            pick = torch.rand(
                scaled.shape, generator=generator, device=scaled.device, dtype=torch.float32
            ) < (scaled - base)
            codes = (base + pick.to(torch.float32)).clamp_(-QMAX, QMAX)
        else:
            codes = scaled.round().clamp_(-QMAX, QMAX)
        dequantised = (codes * scale[:, None]).reshape(-1)[: flat.numel()]
        if self.error_feedback:
            codes_r, scales_r = quantize(flat - dequantised, self.block)
            self._residual_codes[key] = codes_r
            self._residual_scales[key] = scales_r.to(torch.bfloat16)
        return dequantised.reshape_as(grad).to(grad.dtype)
