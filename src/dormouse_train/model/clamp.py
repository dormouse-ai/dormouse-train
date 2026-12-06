"""Whether any KDA layer's decay hit its floor since the last read.

The flag is a device tensor set inside the forward, so a captured replay sets it without running
any Python. It is read at eval time rather than every step: the read synchronises, and a clamp is
a property of the run, not of one batch. Without this a run could decay at the floor for a billion
tokens and nothing would say so.
"""

from __future__ import annotations

import torch


def alpha_clamped(model: object) -> torch.Tensor:
    """OR of every KDA layer's clamp flag, as a scalar tensor."""
    flags: list[torch.Tensor] = [
        hit
        for module in model.modules()  # type: ignore[attr-defined]
        if isinstance(hit := getattr(module, "_alpha_floor_hit", None), torch.Tensor)
    ]
    if not flags:
        return torch.zeros((), dtype=torch.bool)
    total = flags[0].reshape(())
    for flag in flags[1:]:
        total = total | flag.reshape(())
    return total
