"""A local encoder and decoder around the global stack.

The global transformer runs once per patch, which is where the saving comes from. But a
position that reads one byte of its patch throws away three quarters of the input, and a head
that emits the patch one byte at a time cannot condition byte `j` on byte `j-1` inside the same
patch. Both are architectural, not tuning, and both are fixed here:

- **Encoder**: a small causal transformer over the bytes of a patch, pooled into one vector.
  Every byte reaches the global model.
- **Decoder**: a small transformer over the bytes of the *next* patch, with a causal mask and
  cross-attention to the global hidden state. All bytes of a patch are predicted in one pass,
  and byte `j` sees bytes `< j` of the same patch.

This is the local-encoder / global-model / local-decoder shape that byte-level work converged
on, wired so the global stack is our looped block with an arbitrary number of passes.
"""

from __future__ import annotations

import torch
from torch import nn

__all__ = ["LocalDecoder", "LocalEncoder", "local_model"]


class LocalEncoder(nn.Module):
    """Bytes of one patch, encoded into one vector for the global model."""

    def __init__(self, alphabet: int, width: int, d_model: int, layers: int = 2) -> None:
        """A causal transformer over the patch, pooled by its last position."""
        super().__init__()
        self.embed = nn.Embedding(alphabet, width)
        self.blocks = nn.ModuleList(
            nn.TransformerEncoderLayer(
                d_model=width, nhead=4, dim_feedforward=width * 2, batch_first=True
            )
            for _ in range(layers)
        )
        self.to_model = nn.Linear(width, d_model)

    def forward(self, patch: torch.Tensor) -> torch.Tensor:
        """`patch [batch, patches, size]` in, `[batch, patches, d_model]` out."""
        size = patch.shape[-1]
        if patch.dtype != torch.long:
            patch = patch.to(torch.long)
        flat = patch.reshape(-1, size)
        hidden = self.embed(flat)
        mask = torch.triu(torch.ones(size, size, device=patch.device), diagonal=1).bool()
        for block in self.blocks:
            hidden = block(hidden, src_mask=mask)
        pooled = hidden[:, -1]
        shaped: torch.Tensor = self.to_model(pooled.reshape(patch.shape[0], patch.shape[1], -1))
        return shaped


class LocalDecoder(nn.Module):
    """One patch decoded from a global state, all of its bytes in a single pass."""

    def __init__(self, alphabet: int, width: int, d_model: int, layers: int = 2) -> None:
        """Causal self-attention over the patch bytes, cross-attention to the global state."""
        super().__init__()
        self.embed = nn.Embedding(alphabet, width)
        self.from_model = nn.Linear(d_model, width)
        self.blocks = nn.ModuleList(
            nn.TransformerDecoderLayer(
                d_model=width, nhead=4, dim_feedforward=width * 2, batch_first=True
            )
            for _ in range(layers)
        )
        self.head = nn.Linear(width, alphabet)

    def forward(self, global_state: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """`global_state [batch, patches, d]`, `targets [batch, patches, size]` in, logits out.

        The target bytes are shifted inside the function: position `j` is read from byte
        `j-1`, so no target can attend to itself.
        """
        size = targets.shape[-1]
        if targets.dtype != torch.long:
            targets = targets.to(torch.long)
        input_bytes = torch.cat(
            [torch.zeros_like(targets[:, :, :1]), targets[:, :, :-1]], dim=-1
        ).reshape(-1, size)
        memory = self.from_model(global_state).reshape(-1, 1, self.from_model.out_features)
        hidden = self.embed(input_bytes)
        mask = torch.triu(torch.ones(size, size, device=targets.device), diagonal=1).bool()
        for block in self.blocks:
            hidden = block(hidden, memory.expand(-1, size, -1), tgt_mask=mask)
        flat_logits: torch.Tensor = self.head(hidden)
        batch, patches = targets.shape[0], targets.shape[1]
        return flat_logits.reshape(batch, patches, size, -1)


def local_model(
    alphabet: int, width: int, d_model: int, layers: int = 2
) -> tuple[LocalEncoder, LocalDecoder]:
    """Both halves, built together so an arm cannot ship with only one."""
    return (
        LocalEncoder(alphabet, width, d_model, layers),
        LocalDecoder(alphabet, width, d_model, layers),
    )
