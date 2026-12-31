"""A codes-only ternary master: the weight is its ternary code, nothing else.

No bf16 or fp32 shadow is kept. What's held per matrix: int8 codes in
`{-1, 0, +1}` (2 bits packed in a checkpoint -- the packed and unpacked
accountings are both reported), one bf16 scale per row fixed at init from
the row's absmean (bf16 is the sanctioned float storage in this engine;
fp32 appears only inside the update arithmetic), and an int8 residue
buffer (block-quantised like AdamW8Bit's moments, bf16 block scales) that
accumulates whatever the ternary grid could not represent yet.

UPDATE RULE (exact). Given the optimizer's fp32 delta `d` for this step:

1. `total = code * scale + d + dequantise(residue)`
2. `x = total / scale`; stochastically round `x` to the nearest integer
   (`floor(x)` plus one with probability `x - floor(x)`) and clamp to
   `{-1, 0, +1}` -- the code flips exactly when the accumulated value
   crosses a half-level boundary, in expectation.
3. `residue = quantise_int8(total - new_code * scale)` in 2048-blocks.

The residue is the momentum the master itself needs: an Adam delta is far
below one ternary level, so without it the code would never move. It is
not optimizer momentum -- Adam's `m`/`v` (or their factored/projected
forms) still produce `d` and are accounted separately in the stack table.

Stated limitation: the row scale is fixed at init, so a row whose weight
magnitude must grow or shrink over training cannot. The repo's ternary arm
keeps a trainable scale; a codes-only master would need scale updates from
a separate small state. Measured in `research/VRAM-LEAN.md`.
"""

from __future__ import annotations

import torch

from .eightbit import BLOCK_SIZE, dequantize, quantize

__all__ = ["TernaryMaster"]


class TernaryMaster:
    """Ternary codes + fixed per-row scales + int8 residue, for one 2-D weight."""

    def __init__(self, weight: torch.Tensor, block: int = BLOCK_SIZE) -> None:
        """Initialise codes from `weight`'s per-row absmean scale; residue zero."""
        if weight.dim() != 2:
            raise ValueError(f"TernaryMaster holds a matrix, got shape {tuple(weight.shape)}")
        if block < 1:
            raise ValueError(f"block_size={block} is not a positive block")
        self.shape = weight.shape
        self.block = block
        detached = weight.detach().to(torch.float32)
        self.row_scale = (
            detached.abs().mean(dim=1, keepdim=True).clamp_min(torch.finfo(torch.float32).tiny)
        ).to(torch.bfloat16)
        self.codes = (detached / self.row_scale).round().clamp_(-1, 1).to(torch.int8)
        resid_codes, resid_scales = quantize(torch.zeros_like(detached), block)
        self.resid_codes = resid_codes
        self.resid_scales = resid_scales.to(torch.bfloat16)

    def float(self) -> torch.Tensor:
        """The master value `code * scale`, shaped like the original weight."""
        return self.codes.to(torch.float32) * self.row_scale.float()

    def bytes(self) -> int:
        """In-memory bytes held now: int8 codes + int8 residue + bf16 scales."""
        return (
            self.codes.numel()
            + self.resid_codes.numel()
            + 2 * self.row_scale.numel()
            + 2 * self.resid_scales.numel()
        )

    def packed_bytes(self) -> int:
        """Checkpoint bytes if codes pack at 2 bits: codes/4 + residue int8 + bf16 scales."""
        packed_codes = (self.codes.numel() * 2 + 7) // 8
        return (
            packed_codes
            + self.resid_codes.numel()
            + 2 * (self.row_scale.numel() + self.resid_scales.numel())
        )

    @torch.no_grad()
    def apply_delta(
        self, delta: torch.Tensor, generator: torch.Generator | None = None
    ) -> torch.Tensor:
        """Fold one fp32 optimizer delta in by stochastic rounding to ternary.

        Returns the new fp32 master value. The unrepresented remainder is
        stored back into the int8 residue buffer for the next step.
        """
        total = (
            self.float()
            + delta.detach().to(torch.float32).reshape(self.shape)
            + dequantize(self.resid_codes, self.resid_scales, self.block)
            .reshape(-1)[: self.codes.numel()]
            .reshape(self.shape)
        )
        x = total / self.row_scale.float()
        base = x.floor()
        pick = torch.rand(x.shape, generator=generator, device=x.device, dtype=torch.float32) < (
            x - base
        )
        codes = (base + pick.to(torch.float32)).clamp_(-1, 1).to(torch.int8)
        residue = total - codes.to(torch.float32) * self.row_scale.float()
        self.codes = codes
        resid_codes, resid_scales = quantize(residue, self.block)
        self.resid_codes = resid_codes
        self.resid_scales = resid_scales.to(torch.bfloat16)
        return self.float()
