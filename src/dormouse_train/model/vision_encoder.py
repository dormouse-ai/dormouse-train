"""The native patch encoder: pixels in, stream vectors out (research/NATIVE-MULTIMODAL.md §3).

One image is a fixed span in the causal stream: the `<|image|>` marker token keeps its
own embedding, and the `num_patches` positions after it are overwritten with this
encoder's output (see `loops.insert_vision_encoder`). Patches are not predicted and not
vocab tokens, so the loss masks the marker plus patch span (`model_loss._target_weights`).

This lives beside `vision.Projector`, not inside it: the projector is the placeholder
interface for externally computed features, this module owns raw pixels. Keeping them
apart leaves the text-only and projector paths bit-identical when `vision_encoder` is off.
"""

from __future__ import annotations

from typing import cast

import torch
from torch import nn
from torch.nn import functional as F

from .block import INIT_STD, RMSNorm

__all__ = ["VisionEncoder", "marker_starts", "num_patches", "patchify", "vision_span_mask"]


def num_patches(image_size: int, patch: int) -> int:
    """Patch tokens for a square image: `(image_size / patch)^2`, e.g. 512/16 → 1024."""
    if patch <= 0 or image_size <= 0 or image_size % patch:
        raise ValueError(f"patch {patch} does not tile image_size {image_size}")
    return (image_size // patch) ** 2


def patchify(images: torch.Tensor, patch: int = 16) -> torch.Tensor:
    """`[batch, 3, H, W]` uint8 pixels → `[batch, (H/patch)^2, 3·patch²]` in [-1, 1].

    Raster order (top-left patch first); values within a patch are channel-major, which
    is `F.unfold`'s order and only has to be consistent between training and inference.
    """
    if images.ndim != 4 or images.shape[1] != 3:
        raise ValueError(f"patchify wants [batch, 3, H, W], got {tuple(images.shape)}")
    height, width = int(images.shape[2]), int(images.shape[3])
    if height % patch or width % patch:
        raise ValueError(f"patch {patch} does not tile {height}x{width}")
    pixels = images.to(torch.float32) / 127.5 - 1.0
    patches = F.unfold(pixels, kernel_size=patch, stride=patch)
    return patches.transpose(1, 2).contiguous()


def marker_starts(ids: torch.Tensor, marker: int) -> torch.Tensor:
    """First position ≥ 0 of `marker` per row, or -1 when the row has none."""
    positions = torch.arange(ids.shape[1], device=ids.device).unsqueeze(0).expand_as(ids)
    found = torch.where(ids == marker, positions, torch.full_like(positions, ids.shape[1]))
    starts = found.min(dim=1).values
    return torch.where(starts < ids.shape[1], starts, torch.full_like(starts, -1))


def vision_span_mask(ids: torch.Tensor, marker: int, patches: int) -> torch.Tensor:
    """Bool `[batch, seq]`: true on the marker position and its `patches` successors."""
    starts = marker_starts(ids, marker).unsqueeze(1)
    positions = torch.arange(ids.shape[1], device=ids.device).unsqueeze(0)
    return (starts >= 0) & (positions >= starts) & (positions <= starts + patches)


class VisionEncoder(nn.Module):
    """Patch projection + factorised 2D positions + bidirectional mixer → stream width.

    At the design point (image 512, patch 16, encoder width 256, 2 layers, ff 1024,
    `d_model` 768) this is exactly 1,989,376 params; `tests/test_vision_encoder.py` pins
    that count so a silent shape change cannot pass.
    """

    def __init__(
        self,
        d_model: int,
        image_size: int = 512,
        patch: int = 16,
        encoder_dim: int = 256,
        layers: int = 2,
        heads: int = 4,
        ff: int = 1024,
    ) -> None:
        """Build the projection, row/col tables, mixer, norm and out-projection."""
        super().__init__()
        self.d_model = d_model
        self.image_size = image_size
        self.patch = patch
        self.encoder_dim = encoder_dim
        self.grid = image_size // patch if patch else 0
        self.num_patches = num_patches(image_size, patch)
        self.in_proj = nn.Linear(3 * patch * patch, encoder_dim, bias=False)
        self.row_emb = nn.Embedding(self.grid, encoder_dim)
        self.col_emb = nn.Embedding(self.grid, encoder_dim)
        nn.init.normal_(self.in_proj.weight, std=INIT_STD)
        nn.init.normal_(self.row_emb.weight, std=INIT_STD)
        nn.init.normal_(self.col_emb.weight, std=INIT_STD)
        layer = nn.TransformerEncoderLayer(
            d_model=encoder_dim,
            nhead=heads,
            dim_feedforward=ff,
            batch_first=True,
            activation="gelu",
            dropout=0.0,
        )
        self.mixer = nn.TransformerEncoder(layer, num_layers=layers)
        self.norm = RMSNorm(encoder_dim)
        self.out_proj = nn.Linear(encoder_dim, d_model, bias=False)
        nn.init.normal_(self.out_proj.weight, std=INIT_STD)
        rows = torch.arange(self.grid).repeat_interleave(self.grid)
        cols = torch.arange(self.grid).repeat(self.grid)
        self.register_buffer("patch_rows", rows, persistent=False)
        self.register_buffer("patch_cols", cols, persistent=False)

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        """`[batch, num_patches, 3·patch²]` in [-1, 1] → `[batch, num_patches, d_model]`."""
        if patches.ndim != 3 or patches.shape[1] != self.num_patches:
            raise ValueError(
                f"vision patches have shape {tuple(patches.shape)}, "
                f"want [batch, {self.num_patches}, {3 * self.patch * self.patch}]"
            )
        want = 3 * self.patch * self.patch
        if patches.shape[2] != want:
            raise ValueError(f"patch width {patches.shape[2]} != {want} (3·patch²)")
        h = self.in_proj(patches)
        h = (
            h
            + self.row_emb(self.patch_rows.to(h.device))
            + self.col_emb(self.patch_cols.to(h.device))
        )
        h = self.mixer(h)
        return cast(torch.Tensor, self.out_proj(self.norm(h)))
