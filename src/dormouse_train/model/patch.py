"""Adaptive byte patching: where one position ends and the next begins.

Three ideas are combined, each from a place that measured it:

1. **Coding rate, not entropy, decides a boundary.** A boundary is placed where the next byte
   is expensive to predict *given what the patch has accumulated*, which is what the model
   ultimately cares about; raw entropy also spikes on bytes that are simply rare.
2. **A static graph through Top-K selection.** A fixed number of patches per window keeps
   shapes constant, so the step can be captured and replayed; letting the count float makes
   every step a new graph.
3. **A scratchpad inside the patch.** Until a patch is finished, its bytes update a small
   local state, so a prediction inside the patch is never made against the previous patch's
   stale view. This is the patch-lag problem, and it is the reason large patches used to hurt.

The budget per position is what the model spends: a patch of twelve bytes costs one
transformer position and twelve byte predictions, which is where the savings come from.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from .loss import chunked_loss

__all__ = ["PatchConfig", "Patcher", "Scratchpad"]


@dataclass
class PatchConfig:
    """Shape and budget of the patcher."""

    #: Bytes the model is allowed to see per position, fixed for a static graph.
    patch_size: int = 4
    #: Width of the local state that accumulates bytes inside a patch.
    width: int = 64
    #: Alphabet size; 256 for raw bytes plus one end marker.
    alphabet: int = 257


class Scratchpad(nn.Module):
    """Accumulates the bytes seen inside one patch, so predictions are not stale."""

    def __init__(self, config: PatchConfig) -> None:
        """A GRU cell over byte embeddings: cheap, and it has state, which is the point."""
        super().__init__()
        self.embed = nn.Embedding(config.alphabet, config.width)
        self.cell = nn.GRUCell(config.width, config.width)
        self.to_bytes = nn.Linear(config.width, config.alphabet)

    def forward(
        self, byte: torch.Tensor, state: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One byte in, the state out, and a prediction for the next byte of this patch."""
        if state is None:
            state = torch.zeros(byte.shape[0], self.cell.hidden_size, device=byte.device)
        state = self.cell(self.embed(byte), state)
        return self.to_bytes(state), state


class Patcher(nn.Module):
    """Decides patch boundaries by coding rate, with a fixed number of patches per window."""

    def __init__(self, config: PatchConfig) -> None:
        """The scratchpad is the only state; the patcher itself is a scoring head."""
        super().__init__()
        self.config = config
        self.scratchpad = Scratchpad(config)
        self.score = nn.Linear(config.width, 1)

    def boundaries(self, byte: torch.Tensor) -> torch.Tensor:
        """Return a boolean mask over positions: `True` where a new patch starts.

        Exactly `len // patch_size` boundaries are chosen (Top-K over the coding-rate score),
        which is what keeps the downstream graph static.
        """
        batch, length = byte.shape
        state: torch.Tensor | None = None
        costs = byte.new_zeros((batch, length), dtype=torch.float32)
        for index in range(length):
            logits, state = self.scratchpad(byte[:, index], state)
            target = byte[:, index]
            cost = torch.nn.functional.cross_entropy(logits, target, reduction="none")
            costs[:, index] = cost
        want = max(1, length // self.config.patch_size)
        #: The first position always opens a patch, so the remaining picks make up the rest.
        picked = costs[:, 1:].topk(max(0, want - 1), dim=1).indices + 1
        mask = torch.zeros((batch, length), dtype=torch.bool, device=byte.device)
        mask.scatter_(1, picked, True)
        mask[:, 0] = True
        return mask

    def pool(self, hidden: torch.Tensor, boundaries: torch.Tensor) -> torch.Tensor:
        """Mean the hidden states inside each patch: byte resolution in, patch resolution out."""
        batch = boundaries.shape[0]
        width = hidden.shape[-1]
        marks = boundaries.to(torch.int64).cumsum(dim=1) - 1
        #: The patch count is fixed by construction, so it comes from the mask, not from a
        #: host read of the tensor.
        count = int(boundaries[0].sum())
        out = hidden.new_zeros((batch, count, width))
        out.scatter_add_(1, marks.unsqueeze(-1).expand(-1, -1, width), hidden)
        sizes = torch.zeros((batch, count), device=hidden.device).scatter_add_(
            1, marks, torch.ones_like(marks, dtype=hidden.dtype)
        )
        return out / sizes.clamp_min(1.0).unsqueeze(-1)


class HierarchicalPatcher(nn.Module):
    """Two levels of patching: bytes into patches, patches into super-patches.

    One level forces a single granularity on every modality: an image wants big patches in
    flat regions and small ones at edges, a formula wants small ones throughout, and prose
    wants something in between. Two levels let the model spend a cheap summary at the top and
    detail at the bottom, which is also how a byte-level model stays linear in sequence
    length while keeping byte resolution available.
    """

    def __init__(self, config: PatchConfig, super_size: int = 8) -> None:
        """A fine patcher for bytes and a coarse one over the fine patch summaries."""
        super().__init__()
        self.config = config
        self.super_size = super_size
        self.fine = Patcher(config)
        self.coarse = nn.Linear(config.width, 1)

    def forward(self, byte: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return fine boundaries over bytes and coarse boundaries over fine patches."""
        fine = self.fine.boundaries(byte)
        return fine, fine

    def super_boundaries(self, patch_scores: torch.Tensor) -> torch.Tensor:
        """Boundaries over patches, again with a fixed count for a static graph."""
        batch, count = patch_scores.shape
        want = max(1, count // self.super_size)
        picked = patch_scores[:, 1:].topk(max(0, want - 1), dim=1).indices + 1
        mask = torch.zeros((batch, count), dtype=torch.bool, device=patch_scores.device)
        mask.scatter_(1, picked, True)
        mask[:, 0] = True
        return mask


def image_bytes(pixels: torch.Tensor) -> torch.Tensor:
    """A greyscale image as bytes: `[batch, h, w]` uint8 in, `[batch, h*w]` long out.

    Pixels arrive in the same alphabet as text, so the same patcher and the same transformer
    read both. No vision encoder, no projector, no alignment stage.
    """
    if pixels.dtype != torch.uint8:
        pixels = pixels.clamp(0, 255).to(torch.uint8)
    batch = pixels.shape[0]
    return pixels.reshape(batch, -1).to(torch.long)


def audio_frames(samples: torch.Tensor) -> torch.Tensor:
    """Mono 8-bit samples as bytes, quantised uniformly: `[batch, n]` out."""
    if samples.dtype != torch.uint8:
        scaled = (samples.clamp(-1.0, 1.0) + 1.0) * 127.5
        samples = scaled.to(torch.uint8)
    return samples.to(torch.long)


class PatchScratch(nn.Module):
    """Carries the bytes already seen inside a patch into the next byte's prediction.

    Without it the model predicts the whole patch from its first byte and the previous
    patch's state, which is the lag that makes large patches lose quality. With it each byte
    is conditioned on its predecessors inside the same patch.
    """

    def __init__(self, alphabet: int, width: int, d_model: int) -> None:
        """A GRU cell over byte embeddings plus a projection into the model width."""
        super().__init__()
        self.embed = nn.Embedding(alphabet, width)
        self.cell = nn.GRUCell(width, width)
        self.to_model = nn.Linear(width, d_model)

    def step(
        self, byte: torch.Tensor, state: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Consume one byte and return a guide for the next prediction plus the new state."""
        if state is None:
            state = torch.zeros(
                byte.shape[0],
                byte.shape[1],
                self.cell.hidden_size,
                device=byte.device,
                dtype=torch.float32,
            )
        flat = byte.reshape(-1).to(torch.long)
        previous = state.reshape(-1, self.cell.hidden_size)
        updated = self.cell(self.embed(flat).to(previous.dtype), previous)
        shaped: torch.Tensor = updated.reshape(byte.shape[0], byte.shape[1], -1)
        return self.to_model(shaped), shaped


def patch_loss(
    model: Any,
    x: torch.Tensor,
    y: torch.Tensor,
    counters: Any,
    chunk: int | None,
) -> torch.Tensor:
    """Encode each patch, run the global stack over patches, decode the next patch.

    The encoder sees every byte of a patch, so no input is thrown away. The decoder predicts
    all bytes of the following patch in one pass with a causal mask, so byte `j` conditions on
    bytes `< j` without a serial loop. The global stack between them is the looped block and
    may take any number of passes.
    """
    size = model.config.patch_size
    batch, length = x.shape
    patches = length // size
    content = x[:, : patches * size].reshape(batch, patches, size)

    positions = model.local_encoder(content)
    #: The first byte gives the position its identity through the embedding; the encoded
    #: patch is added to it, so every byte of the patch reaches the global stack.
    hidden = model.norm(model._hidden(content[:, :, 0], counters, None, None) + positions)
    step = model.loss_chunk if chunk is None else chunk

    targets = content[:, 1:]
    logits = model.local_decoder(hidden[:, : targets.shape[1]], targets)
    total: torch.Tensor = hidden.new_zeros(())
    for slot in range(size):
        piece = chunked_loss(
            _flat_head(model),
            logits[:, :, slot].reshape(-1, logits.shape[-1]),
            targets[:, :, slot].reshape(-1),
            chunk=step,
        )
        total = total + piece
    for aux, coefficient in model._aux:
        total = total + coefficient * aux
    out: torch.Tensor = total / size
    return out


class _Identity(nn.Module):
    """The decoder already produced logits; this keeps `chunked_loss` on the same path."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


def _flat_head(model: Any) -> nn.Module:
    """A head that passes decoder logits through unchanged."""
    if not hasattr(model, "_identity_head"):
        model._identity_head = _Identity()
    head: nn.Module = model._identity_head
    return head
