"""The model's objective, separated from its forward path.

A mixin because every method needs the assembled submodules; passing the model in
explicitly would only rename `self`. The bodies are unchanged from the 917-line module
they left.
"""

from __future__ import annotations

from typing import Any

import torch
from dormouse_core.counters import Counters
from dormouse_core.errors import LoudError

from .loss import chunked_loss


class LossMixin:
    #: The attributes the objective uses. Declared so mypy can type the mixin without the
    #: model importing it, which would be circular. They are assigned by DormouseModel.
    config: Any
    embed: Any
    head: Any
    norm: Any
    training: bool
    loss_chunk: int
    _aux: list[tuple[torch.Tensor, float]]

    def _hidden(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        raise NotImplementedError

    def loss(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        *,
        mask: torch.Tensor | None = None,
        chunk: int | None = None,
        counters: Counters | None = None,
        fixed_mass: float | None = None,
        cgw_h: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Mean token-level cross-entropy of `y` under the stack, logits in chunks.

        With `mask [batch, seq]` only the true positions enter the mean, which is how
        the SFT path supervises assistant turns instead of prompts and role markers.
        """
        chunk = self.loss_chunk if chunk is None else chunk
        weights = self._target_weights(mask)
        chunks = int(self.config.sleep_chunks)
        auxes: list[tuple[torch.Tensor, float]]
        value: torch.Tensor
        if chunks > 1:
            value, auxes = self._sleep_loss(x, y, weights, counters, chunk, chunks)
        else:
            hidden = self._hidden(x, counters).reshape(-1, self.config.d_model)
            value = chunked_loss(
                self.head,
                hidden,
                y.reshape(-1),
                weights=weights,
                chunk=chunk,
                counters=counters,
                fixed_mass=fixed_mass,
                cgw_h=cgw_h,
            )
            auxes = self._aux
        if self.training:
            for aux, coefficient in auxes:
                value = value + coefficient * aux
        return value

    def _sleep_loss(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        weights: torch.Tensor | None,
        counters: Counters | None,
        chunk: int,
        chunks: int,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, float]]]:
        """Split the window, carry KDA's state and average the chunk means by size."""
        batch, seq = x.shape
        size = seq // chunks
        if size * chunks != seq:
            raise LoudError(
                f"sleep_chunks={chunks} does not tile seq_len={seq}",
                f"seq_len {seq} % {chunks} = {seq % chunks} tokens are left over",
            )
        targets = y.reshape(batch, seq)
        masks = None if weights is None else weights.reshape(batch, seq)
        carry: list[torch.Tensor | None] | None = None
        total = x.new_zeros((), dtype=torch.float32)
        weight_total = 0.0
        auxes: list[tuple[torch.Tensor, float]] = []
        for start in range(0, seq, size):
            stop = start + size
            chunk_targets = targets[:, start:stop].reshape(-1)
            chunk_weights = None if masks is None else masks[:, start:stop].reshape(-1)
            out: list[torch.Tensor | None] = []
            hidden = self._hidden(x[:, start:stop], counters, state=carry, state_out=out)
            carry = out
            auxes.extend(self._aux)
            #: An SFT chunk with no assistant token has no supervised target; the state
            #: still carries, the chunk simply contributes nothing to the mean.
            if chunk_weights is not None and float(chunk_weights.sum()) == 0.0:
                continue
            piece = chunked_loss(
                self.head,
                hidden.reshape(-1, self.config.d_model),
                chunk_targets,
                weights=chunk_weights,
                chunk=chunk,
                counters=counters,
            )
            #: `chunked_loss` already divides by the weight of the chunk it scored, so
            #: the mixture weight is that chunk's supervised mass, not its token count.
            weight = float(batch * size) if chunk_weights is None else float(chunk_weights.sum())
            total = total + piece * weight
            weight_total = weight_total + weight
        self._aux = auxes
        if weight_total <= 0.0:
            raise LoudError(
                "sleep chunks have no supervised tokens",
                "every chunk was masked out; check the SFT mask or the window",
            )
        return total / weight_total, auxes

    def _target_weights(self, mask: torch.Tensor | None) -> torch.Tensor | None:
        """Flatten the supervision mask."""
        return None if mask is None else mask.reshape(-1).to(torch.float32)
