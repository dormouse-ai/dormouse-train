"""The vision interface: a two-layer map from a placeholder pair into the stream.

`config.vision` is an interface, not an encoder. The first `vision_tokens` positions of
every row are placeholders whose embedding is concatenated with the matching
`[batch, vision_tokens, d_model]` feature and mapped back into the stream by `Projector`.
The loss drops those positions, because a placeholder predicts no token. `vision=False`
builds no projector, so the state dict stays the text-only one.
"""

from __future__ import annotations

from typing import Any, cast

import torch
from dormouse_core.errors import LoudError
from torch import nn
from torch.nn import functional as F

from dormouse_train.model.block import INIT_STD

__all__ = ["Projector"]


class Projector(nn.Module):
    """Two-layer MLP from a `[placeholder; vision feature]` pair into the stream.

    Both halves are `d_model` wide, so the input is `2·d_model` and the output is the
    `d_model` written where the placeholder token sat. The encoder itself is not part
    of this stack: features arrive from outside, so the interface holds no vision
    weights until one is chosen.
    """

    def __init__(self, d_model: int) -> None:
        """Build the two bias-free projections, drawn like the block's projections."""
        super().__init__()
        self.d_model = d_model
        self.inp = nn.Linear(2 * d_model, d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)
        nn.init.normal_(self.inp.weight, std=INIT_STD)
        nn.init.normal_(self.out.weight, std=INIT_STD)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """`x [batch, vision_tokens, 2·d_model]` → `[batch, vision_tokens, d_model]`."""
        return cast(torch.Tensor, self.out(F.silu(self.inp(x))))


def project_vision(
    model: Any,
    h: torch.Tensor,
    vision: torch.Tensor | None,
    counters: Any,
) -> torch.Tensor:
    """Replace the leading placeholder embeddings with projected features.

    `model` is the engine stack; only the projector, the placeholder count and the
    config's width are read, so a sandbox harness can hand in any object with them.
    """
    projector = model.projector
    assert projector is not None
    if vision is None:
        raise LoudError(
            f"model.vision is on with {model.vision_tokens} placeholders, "
            "but no vision features were passed",
            "pass vision [batch, vision_tokens, d_model], or set model.vision = false",
        )
    want = (h.shape[0], model.vision_tokens, model.config.d_model)
    if tuple(vision.shape) != want:
        raise LoudError(
            f"vision features have shape {tuple(vision.shape)}, the placeholders want {want}",
            "features are [batch, vision_tokens, d_model] in the model's d_model",
        )
    placeholders = h[:, : model.vision_tokens]
    merged = projector(torch.cat((placeholders, vision.to(h.dtype)), dim=-1))
    if counters is not None:
        counters.count("vision_tokens", model.vision_tokens * h.shape[0])
    return torch.cat((merged, h[:, model.vision_tokens :]), dim=1)
