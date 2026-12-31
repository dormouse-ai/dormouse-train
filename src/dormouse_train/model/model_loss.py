"""The model's objective, separated from its forward path.

These methods lived inside a 917-line module and pushed it past the file cap. The split is
mechanical: the bodies are unchanged and only the class they hang off is new. They are a mixin
rather than free functions because every one of them needs the assembled submodules, and passing
the model in explicitly would only rename `self`.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

import torch
from dormouse_core.counters import Counters
from dormouse_core.errors import LoudError
from torch.utils.checkpoint import checkpoint

from . import loops, passes, patch
from .loss import chunked_loss, chunked_slice_loss
from .mtp import chunked_mtp_loss
from .vision_encoder import vision_span_mask


class LossMixin:
    #: The attributes the objective uses. Declared so mypy can type the mixin without the
    #: model importing it, which would be circular. They are assigned by DormouseModel.
    config: Any
    embed: Any
    experts: Any
    head: Any
    norm: Any
    projector: Any
    vision_encoder: Any
    slots: Any
    selfcost: Any
    training: bool
    loop_passes: int
    loss_chunk: int
    log_pass_loss: bool
    vision_tokens: int
    last_pass_losses: list[float]
    pass_states: list[torch.Tensor]
    pass_spans: list[tuple[int, int] | None]
    mtp: Any
    mtp_tokens: int
    mtp_heads: Any
    last_mtp_losses: list[float]
    step_jepa: Any
    last_step_jepa_loss: float | None
    last_step_jepa_pairs: int
    last_step_jepa_parts: tuple[float, float, float, float] | None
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
        vision: torch.Tensor | None = None,
        images: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Mean token-level cross-entropy of `y` under the stack, logits in chunks.

        With `mask [batch, seq]` only the true positions enter the mean, which is how
        the SFT path supervises assistant turns instead of prompts and role markers.
        With `vision`, the `vision_tokens` placeholder positions are never supervised.
        With the native encoder (`images`), the marker plus patch span is not.
        """
        self.last_pass_losses = []
        self.pass_states = []
        self.pass_spans = []
        self.last_mtp_losses = []
        self.last_step_jepa_loss = None
        self.last_step_jepa_pairs = 0
        self.last_step_jepa_parts = None
        if self.config.patch_size > 1:
            if mask is not None:
                raise LoudError(
                    "patch_size > 1 does not take a mask: prompt tokens would be supervised",
                    "run patch mode on pretraining data, or set patch_size = 1 for SFT",
                )
            return patch.patch_loss(self, x, y, counters, chunk)
        chunk = self.loss_chunk if chunk is None else chunk
        weights = self._target_weights(mask, x)
        chunks = int(self.config.sleep_chunks)
        auxes: list[tuple[torch.Tensor, float]]
        #: Set by the single-chunk path; the sleep path scores each pass on its own.
        pass_pieces: list[torch.Tensor] | None = None
        #: The total loss: the single-chunk path writes it directly, the sleep path
        #: returns it; the per-pass pieces travel beside it in `pass_pieces`.
        value: torch.Tensor
        pass_width: int | None = None
        if chunks > 1:
            if vision is not None or images is not None:
                raise LoudError(
                    "sleep chunks and vision placeholders do not combine",
                    "the placeholders sit in the first chunk only; run sleep_chunks=1",
                )
            value, auxes = self._sleep_loss(x, y, weights, counters, chunk, chunks)
        else:
            pass_sink: Callable[[int, torch.Tensor, tuple[int, int] | None], None] | None = None
            if self.log_pass_loss:

                def _record(
                    pass_index: int, hidden: torch.Tensor, span: tuple[int, int] | None
                ) -> None:
                    with torch.no_grad():
                        flat = self.norm(hidden.detach()).reshape(-1, self.config.d_model)
                        target, pass_weights = self._pass_targets(y, weights, span, flat.shape[0])
                        piece = chunked_loss(
                            self.head, flat, target, weights=pass_weights, chunk=chunk
                        )
                        self.last_pass_losses.append(float(piece))
                        if counters is not None:
                            #: `pass_loss_recorded`, not `loop_loss`: this sink only
                            #: observes. With `loop_loss_weight = 0` the journal used to
                            #: show a full per-pass curve and a firing `loop_loss` counter
                            #: for supervision that never entered the loss, which made an
                            #: untrained depth look measured. The applied path below owns
                            #: the `loop_loss` name.
                            counters.count("pass_loss_recorded")

                pass_sink = _record
            hidden = self._hidden(x, counters, pass_sink, vision, images=images).reshape(
                -1, self.config.d_model
            )
            pass_width = self._pass_slice_width(hidden, x)
            if pass_width is None:
                if self.mtp_tokens and self.training:
                    #: Training only: at inference nothing needs t+2, and the held-out
                    #: BPB must stay the ordinary next-token cross-entropy.
                    value, self.last_mtp_losses = chunked_mtp_loss(
                        self.head,
                        hidden,
                        y.reshape(-1),
                        seq_len=self.config.seq_len,
                        spec=self.mtp,
                        weights=weights,
                        chunk=chunk,
                        extra_heads=self.mtp_heads,
                    )
                    if counters is not None:
                        counters.count("mtp_steps")
                else:
                    value = chunked_loss(
                        self.head, hidden, y.reshape(-1), weights=weights, chunk=chunk
                    )
            else:
                value, pass_pieces = chunked_slice_loss(
                    self.head, hidden, y.reshape(-1), width=pass_width, weights=weights, chunk=chunk
                )
            auxes = self._aux
        if (
            self.training
            and self.slots is not None
            and self.config.slot_copy_weight > 0.0
            and self.config.patch_size == 1
            and chunks <= 1
        ):
            #: The copy objective is the one that makes a written fact readable; it is
            #: skipped on evaluation so held-out BPB stays the language loss.
            value = value + self.config.slot_copy_weight * self.slots.copy_loss(
                x,
                self.embed,
                sample=self.config.slot_copy_sample,
                counters=counters,
            )
        if self.training:
            for aux, coefficient in auxes:
                value = value + coefficient * aux
            if (
                self.step_jepa is not None
                and mask is not None
                and chunks <= 1
                and pass_width is None
                and self.config.patch_size == 1
            ):
                #: Next-turn latent prediction over the mask's runs. Training
                #: only, like the copy objective above, so held-out BPB stays
                #: the language loss and the gate scores the same function.
                piece, pairs = self.step_jepa.segment_loss(
                    hidden.view(x.shape[0], x.shape[1], self.config.d_model),
                    mask.reshape(x.shape[0], x.shape[1]),
                )
                self.last_step_jepa_pairs = pairs
                self.last_step_jepa_parts = self.step_jepa.last_parts
                if piece is not None:
                    self.last_step_jepa_loss = float(piece.detach())
                    value = value + self.config.step_jepa_weight * piece
                    if counters is not None:
                        counters.count("step_jepa_loss", pairs)
            if self.pass_states and self.config.loop_self_distill:
                #: The deepest pass is the teacher, and it is the same weights: what is
                #: distilled is the model's own settled judgement, not a bigger model's.
                with torch.no_grad():
                    final = hidden.detach()
                coefficient = self.config.loop_self_distill
                for state in self.pass_states[-1:]:
                    piece = loops.distill(self.head, final, state, chunk)
                    value = value + coefficient * piece
            if self.pass_states:
                value = passes.halt_loss(self, value, y, weights, chunk)
            if self.pass_states and self.config.loop_loss_weight:
                #: Every pass carries the same target, so a pass that does not improve the
                #: answer costs loss. This is what makes extra passes monotone at inference.
                weight = self.config.loop_loss_weight
                #: Only the last few passes need a direct loss. Every state kept alive for a
                #: loss costs memory, and memory is what forbids batch > 1.
                keep = self.config.loop_loss_passes or len(self.pass_states)
                offset = max(len(self.pass_states) - keep, 0)
                kept = self.pass_states[offset:]
                #: The kept states are the last `keep` passes, so slice `index` of the target
                #: is pass `offset + index`, not `index`: a two-pass loss on the eighth pass
                #: used to score the first two slices of the window.
                offset = len(self.pass_states) - len(kept)
                span = max(len(kept) - 1, 1)
                for index, state in enumerate(kept):
                    boost = 1.0 + self.config.loop_loss_late_boost * index / span
                    if pass_pieces is not None:
                        #: This pass's rows are the main head pass's rows, normalised the
                        #: same way; one GEMM scored both, so a second is not run.
                        value = value + weight * boost * pass_pieces[offset + index] / len(kept)
                        if counters is not None:
                            counters.count("pass_loss")
                        continue
                    flat = state.reshape(-1, self.config.d_model)
                    #: A scan pass reads one slice, so its supervision is that slice's
                    #: tokens; scoring the whole window against a slice is a shape error.
                    #: A loop pass reads the whole window and has no span.
                    target, pass_weights = self._pass_targets(
                        y,
                        weights,
                        self._span_at(offset + index),
                        flat.shape[0],
                    )
                    if self.config.loop_stagger and index:
                        #: Pass `p` is asked for the token `p` steps ahead, so each pass has
                        #: its own task instead of re-deriving the first one's answer.
                        ahead = passes.ramp(self)
                        if index <= ahead and index < state.shape[1]:
                            flat, target = passes.staggered(state, y, index, self.config.d_model)
                            if weights is not None:
                                #: The stagger cuts the time axis, so the mask is cut too;
                                #: keeping the full mask made every masked run fail on pass 1.
                                pass_weights = weights.reshape(y.shape)[:, index:].reshape(-1)
                    #: Normalise the rows actually scored: `state` is the whole window while
                    #: `flat` may already be a staggered slice of it.
                    scored = self.norm(flat) if self.config.loop_loss_norm else flat
                    if (
                        os.environ.get("DORMOUSE_LOOP_CHECKPOINT") in ("1", "full", "fp8")
                        and torch.is_grad_enabled()
                    ):
                        #: Eight pass losses retain eight full-vocabulary logits graphs. On
                        #: a shared card the recompute is cheaper than the memory; the
                        #: value and the gradient are identical.
                        piece = checkpoint(
                            self._pass_piece,
                            scored,
                            target,
                            pass_weights,
                            chunk,
                            use_reentrant=False,
                        )
                    else:
                        piece = chunked_loss(
                            self.head, scored, target, weights=pass_weights, chunk=chunk
                        )
                    value = value + weight * boost * piece / len(kept)
                    if counters is not None:
                        counters.count("pass_loss")
                self.pass_states = []
                self.pass_spans = []
        if self.training and self.selfcost is not None:
            #: The expected cost is already a per-token fraction of the hand-set stack's
            #: FLOPs, so it enters the mean loss once and grows with nothing but beta.
            value = value + self.selfcost.penalty()
        return value

    def _pass_piece(
        self,
        scored: torch.Tensor,
        target: torch.Tensor,
        weights: torch.Tensor | None,
        chunk: int,
    ) -> torch.Tensor:
        """One pass's cross-entropy, split out so its logits graph can be recomputed."""
        return chunked_loss(self.head, scored, target, weights=weights, chunk=chunk)

    def _span_at(self, index: int) -> tuple[int, int] | None:
        """The tokens pass `index` read, or None when it read the whole window."""
        spans = getattr(self, "pass_spans", [])
        return spans[index] if index < len(spans) else None

    def _pass_targets(
        self,
        y: torch.Tensor,
        weights: torch.Tensor | None,
        span: tuple[int, int] | None,
        rows: int,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Targets and mask for one pass, cut to the tokens that pass actually read.

        A loop pass read the whole window and gets the flattened target. A scan pass read
        `[start, stop)` of every document, so the window is reshaped to one row per
        document and the same span is taken from each: the packed path and the single
        document path use the same rule, which is what a per-pass loss on a packed window
        needs and what the old `y[:, start:start+width]` could not do.
        """
        if span is None:
            return y.reshape(-1), weights
        start, stop = span
        width = stop - start
        if width < 1 or rows % width:
            raise LoudError(
                f"a pass span of {width} tokens does not tile the {rows} scored rows",
                "score whole slices, or use the loop path when the window has a remainder",
            )
        documents = rows // width
        target = y.reshape(documents, -1)[:, start:stop].reshape(-1)
        if weights is None:
            return target, None
        return target, weights.reshape(documents, -1)[:, start:stop].reshape(-1)

    def _pass_slice_width(self, hidden: torch.Tensor, x: torch.Tensor) -> int | None:
        """Width of one scan slice when the per-pass losses score the main stream's rows.

        Under `loop_scan` with `loop_loss_norm`, pass `i` is scored on `norm` of slice `i`,
        which is exactly the main head input's rows for that slice: one head pass can
        score both. The delta experts sit between the two: the head reads
        `norm(merged + correction)` while a pass state is the pre-expert slice, so with
        experts on the rows differ and each pass keeps its own head call. Any other loop
        form scores states the main pass never produced, and does the same.
        """
        if not (
            self.training
            and self.config.loop_scan
            and self.config.loop_loss_norm
            and not self.config.loop_stagger
            and self.config.loop_loss_weight
            and self.experts is None
            and self.pass_states
            and x.shape[0] == 1
        ):
            return None
        width = int(self.pass_states[0].shape[1])
        if len(self.pass_states) != self.loop_passes or width < 1:
            return None
        return width if hidden.shape[0] == width * self.loop_passes else None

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
            pass_sink: Callable[[int, torch.Tensor, tuple[int, int] | None], None] | None = None
            if self.log_pass_loss:

                def _record(
                    pass_index: int,
                    hidden: torch.Tensor,
                    span: tuple[int, int] | None,
                    chunk_targets: torch.Tensor = chunk_targets,
                    chunk_weights: torch.Tensor | None = chunk_weights,
                ) -> None:
                    with torch.no_grad():
                        flat = self.norm(hidden.detach()).reshape(-1, self.config.d_model)
                        piece = chunked_loss(
                            self.head, flat, chunk_targets, weights=chunk_weights, chunk=chunk
                        )
                        self.last_pass_losses.append(float(piece))
                        if counters is not None:
                            counters.count("loop_loss")

                pass_sink = _record
            out: list[torch.Tensor | None] = []
            hidden = self._hidden(x[:, start:stop], counters, pass_sink, state=carry, state_out=out)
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

    def _target_weights(self, mask: torch.Tensor | None, x: torch.Tensor) -> torch.Tensor | None:
        """Flatten the supervision mask and zero the placeholder positions."""
        weights = None if mask is None else mask.reshape(-1).to(torch.float32)
        if self.vision_encoder is not None:
            #: Marker predicts the first patch and the last patch predicts the next
            #: role marker (supplied by the template at inference), so the whole
            #: marker+patch span is unsupervised (design doc §2).
            span = vision_span_mask(
                x, int(self.config.vision_marker), int(self.vision_encoder.num_patches)
            )
            keep = (~span).to(torch.float32).reshape(-1)
            return keep if weights is None else weights * keep
        if self.projector is None:
            return weights
        keep = torch.ones(x.shape[0], x.shape[1], dtype=torch.float32, device=x.device)
        keep[:, : self.vision_tokens] = 0.0
        keep = keep.reshape(-1)
        return keep if weights is None else weights * keep
