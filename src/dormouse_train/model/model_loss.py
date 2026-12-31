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
from torch.utils.checkpoint import checkpoint

from .loss import chunked_loss


class LossMixin:
    #: The attributes the objective uses. Declared so mypy can type the mixin without the
    #: model importing it, which would be circular. They are assigned by DormouseModel.
    config: Any
    embed: Any
    head: Any
    norm: Any
    blocks: Any
    grad_checkpoint: bool
    training: bool
    loss_chunk: int
    vision_tokens: int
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
        fp32_ce: bool = False,
        images: torch.Tensor | None = None,
        text_valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Mean token-level cross-entropy of `y` under the stack, logits in chunks.

        With `mask [batch, seq]` only the true positions enter the mean, which is how
        the SFT path supervises assistant turns instead of prompts and role markers.
        `fp32_ce` scores CE in fp32; eval sets it so a bf16 model's loss is not on a
        1/32 per-batch grid before batch averaging.
        With `images`, the `vision_tokens` prefix positions carry zero weight and
        dummy targets, so only text positions are supervised.
        """
        chunk = self.loss_chunk if chunk is None else chunk
        chunks = int(self.config.sleep_chunks)
        weights: torch.Tensor | None
        auxes: list[tuple[torch.Tensor, float]]
        value: torch.Tensor
        if images is not None:
            if chunks > 1:
                raise LoudError(
                    "sleep_chunks do not combine with the vision prefix",
                    "set sleep_chunks=0 or drop the images",
                )
            batch, seq = x.shape
            n_vis = int(self.vision_tokens)
            if n_vis < 1:
                raise LoudError(
                    "images were passed but the model has no vision tokens",
                    "set model.vision=true with a valid vision_patch/image_size grid",
                )
            if text_valid is not None and tuple(text_valid.shape) != (batch, seq):
                raise LoudError(
                    f"text_valid shape {tuple(text_valid.shape)} does not match "
                    f"text ids {(batch, seq)}",
                    "one valid flag per text position",
                )
            text_weights = (
                torch.ones(batch, seq, dtype=torch.float32, device=x.device)
                if mask is None
                else mask.to(device=x.device, dtype=torch.float32)
            )
            if text_valid is not None:
                text_weights = text_weights * text_valid.to(device=x.device, dtype=torch.float32)
            weights = torch.cat(
                (text_weights.new_zeros((batch, n_vis)), text_weights), dim=1
            ).reshape(-1)
            hidden = self._hidden(x, counters, images=images, text_valid=text_valid)
            if hidden.shape[1] != n_vis + seq:
                raise LoudError(
                    f"hidden sequence length {hidden.shape[1]} does not match "
                    f"vision_tokens={n_vis} + seq={seq}",
                    "the vision encoder's token count must match the configured grid",
                )
            targets = torch.cat((y.new_zeros((batch, n_vis)), y), dim=1).reshape(-1)
            value = chunked_loss(
                self.head,
                hidden.reshape(-1, self.config.d_model),
                targets,
                weights=weights,
                chunk=chunk,
                counters=counters,
                fp32_ce=fp32_ce,
            )
            auxes = self._aux
        else:
            weights = self._target_weights(mask)
            if chunks > 1:
                value, auxes = self._sleep_loss(x, y, weights, counters, chunk, chunks, fp32_ce)
            else:
                hidden = self._hidden(x, counters).reshape(-1, self.config.d_model)
                value = chunked_loss(
                    self.head,
                    hidden,
                    y.reshape(-1),
                    weights=weights,
                    chunk=chunk,
                    counters=counters,
                    fp32_ce=fp32_ce,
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
        fp32_ce: bool = False,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, float]]]:
        """Split the window, carry block state and average the chunk means by size.

        Every block returns a two-tensor state (KDA S+conv, GQA KV, MSA2 KV cache
        views); `sleep_detach` cuts gradient through carried state (truncated BPTT).
        """
        batch, seq = x.shape
        size = seq // chunks
        if size * chunks != seq:
            raise LoudError(
                f"sleep_chunks={chunks} does not tile seq_len={seq}",
                f"seq_len {seq} % {chunks} = {seq % chunks} tokens are left over",
            )
        targets = y.reshape(batch, seq)
        masks = None if weights is None else weights.reshape(batch, seq)
        blocks = list(self.blocks)
        num_blocks = len(blocks)
        use_ckpt = bool(self.grad_checkpoint) and torch.is_grad_enabled()
        detach = bool(self.config.sleep_detach)
        if use_ckpt and counters is not None:
            counters.count("ckpt_blocks", num_blocks * len(range(0, seq, size)))
        carry: list[Any] | None = None
        total = x.new_zeros((), dtype=torch.float32)
        weight_total = 0.0
        auxes: list[tuple[torch.Tensor, float]] = []

        def run_chunk(
            piece_x: torch.Tensor,
            positions: torch.Tensor,
            *flat: torch.Tensor,
        ) -> tuple[torch.Tensor, ...]:
            states = (
                None if not flat else [(flat[2 * i], flat[2 * i + 1]) for i in range(num_blocks)]
            )
            out: list[Any] = [None] * num_blocks
            hidden = self._hidden(
                piece_x,
                counters,
                state=states,
                state_out=out,
                positions=positions,
                block_ckpt=not use_ckpt,
            )
            flat_out: list[torch.Tensor] = []
            for st in out:
                if not isinstance(st, tuple) or len(st) != 2:
                    raise LoudError(
                        "sleep chunk block did not return a two-tensor state",
                        "carry state needs a KDA, GQA or MSA2 block",
                    )
                flat_out.extend((st[0], st[1]))
            return (hidden, *flat_out)

        for start in range(0, seq, size):
            stop = start + size
            chunk_targets = targets[:, start:stop].reshape(-1)
            chunk_weights = None if masks is None else masks[:, start:stop].reshape(-1)
            positions = torch.arange(start, stop, device=x.device).unsqueeze(0).expand(batch, -1)
            flat_in: list[torch.Tensor] = []
            if carry is not None:
                for st in carry:
                    flat_in.extend((st[0], st[1]))
                if detach:
                    flat_in = [t.detach() for t in flat_in]
            piece_x = x[:, start:stop].contiguous()
            if use_ckpt:
                result = checkpoint(run_chunk, piece_x, positions, *flat_in, use_reentrant=False)
            else:
                result = run_chunk(piece_x, positions, *flat_in)
            hidden = result[0]
            fresh = result[1:]
            carry = [(fresh[2 * i], fresh[2 * i + 1]) for i in range(num_blocks)]
            if detach:
                carry = [(a.detach(), b.detach()) for a, b in carry]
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
                fp32_ce=fp32_ce,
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
