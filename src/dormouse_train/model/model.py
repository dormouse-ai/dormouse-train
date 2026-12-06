"""The stack: token table → L pre-norm blocks → RMSNorm → tied head.

    logits = W_emb · norm(block_L( … block_1(W_emb[ids]) … ))

TIED HEAD. The logits' matrix IS the token table, transposed: `head.weight` and
`embed.weight` are the same `Parameter`, so `vocab · d_model` exists once. At 32 768
rows a separate head would be 18.9M more parameters learning "predict token t"
apart from "read token t".

INITIALISATION. Token rows draw `N(0, 1/d_model)` and projections `N(0, 0.02²)`.
A unit-variance table tied to the head would put the logits' standard deviation at
`√d_model` and the initial cross-entropy near 580 at d=576 instead of `ln(32768) ≈
10.4`; RMSNorm is scale-free, so shrinking the rows changes nothing the blocks see.

CHUNKED LOSS. `loss()` projects hidden states into logits in chunks of `LOSS_CHUNK`
tokens and accumulates `cross_entropy(reduction="sum")`, so the `[batch, seq, vocab]`
tensor is never alive at once. A full 8 192-token window at vocab 32 768 would be
1 GiB of fp32 logits; the chunk is 256 MiB at 2 048 tokens. The result is identical
to one `cross_entropy` over the whole batch up to float summation order.

GRADIENT CHECKPOINTING. With `grad_checkpoint=True` each block's activations are
dropped after the forward and recomputed in the backward. The loss and the
gradients are unchanged; the price is a second forward, the gain is an 8k window at
batch 8 on a card that would otherwise need every block's residual stream alive.
The flag is off by default and skipped under `no_grad` (evaluation), where there is
nothing to recompute for.

VISION. `config.vision` is an interface, not an encoder: the first
`vision_tokens` positions of every row are placeholders whose embedding is
concatenated with the matching `[batch, vision_tokens, d_model]` feature and mapped
back into the stream by a two-layer `Projector`. The loss drops those positions,
because a placeholder predicts no token. `vision=False` builds no projector, so the
state dict stays the text-only one.
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable
from dataclasses import replace
from typing import Any, cast

import torch
from dormouse_core.counters import Counters
from dormouse_core.errors import LoudError
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ..config import ModelConfig, expand_pattern, switch_deepest
from . import embed, hbit, local, loops, patch, scan, tape
from .block import INIT_STD, Block, RMSNorm
from .delta import DeltaExperts, load_balance_loss
from .loops import LoopGates
from .loss import LOSS_CHUNK, chunked_loss, chunked_slice_loss
from .mod import MoDBlock
from .mor import MoRRouter, run_mor
from .slots import SlotMemory

__all__ = ["DormouseModel", "Projector"]

#: Two public classes: the stack and the interface that feeds vision features into it.
__concepts__ = ("Projector", "DormouseModel")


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


class DormouseModel(nn.Module):
    """Decoder-only stack over `config.layers` dense GQA blocks."""

    def __init__(self, config: ModelConfig, *, grad_checkpoint: bool = False) -> None:
        """Build the token table, the blocks, the final norm and the tied head."""
        super().__init__()
        self.config = config
        self.grad_checkpoint = grad_checkpoint
        self.loop_passes = int(config.loop_passes)
        self.adaptive_loop = bool(config.adaptive_loop)
        self.adaptive_threshold = float(config.adaptive_threshold)
        self.log_pass_loss = bool(config.loop_log_pass_loss)
        self.last_pass_losses: list[float] = []  # per-pass, for logs and halting
        self.loop_start = round(config.loop_start_frac * config.layers)
        self.loop_end = max(self.loop_start + 1, round(config.loop_end_frac * config.layers))
        self.loop_start = min(self.loop_start, config.layers - 1)
        self.loop_end = min(self.loop_end, config.layers)
        self.mod = bool(config.mod)
        self.mor = bool(config.mor)
        if self.mor and self.mod:
            raise LoudError(
                "mor and mod are two routers over the same window",
                "MoR routes extra passes and MoD routes tokens inside a block; run one "
                "of them (set mor or mod, not both)",
            )
        self.loop_gates: LoopGates | None = None
        self.tape = tape.Tape(config.tape_cells, config.d_model) if config.tape_cells else None
        if self.loop_passes > 1:
            if not (0.0 <= config.loop_start_frac < config.loop_end_frac <= 1.0):
                raise LoudError(
                    f"loop window [{config.loop_start_frac}, {config.loop_end_frac}] "
                    "is empty or outside the stack",
                    "set loop_start_frac < loop_end_frac, both in [0, 1]",
                )
            if not self.mor:
                # The MoR arm routes per token; a blended loop gate would be dead weight.
                self.loop_gates = LoopGates(config.d_model, self.loop_passes)
                self.loop_gates.set_exposure(float(config.loop_bias_end))
        self.mod_aux_coef = float(config.mod_aux_coef)
        self.mor_aux_coef = float(config.mor_aux_coef)
        if self.mor and self.loop_passes < 2:
            raise LoudError(
                f"mor needs an extra pass, got loop_passes={self.loop_passes}",
                "set loop_passes >= 2 when mor is on",
            )
        self.mor_router: MoRRouter | None = None
        if self.mor:
            self.mor_router = MoRRouter(config.d_model, self.loop_passes)
        self._aux: list[tuple[torch.Tensor, float]] = []
        #: States at every extra pass, kept only while `loop_loss_weight` supervises them.
        self.pass_states: list[torch.Tensor] = []
        #: Reads the loop's trajectory; only built when the config asks for it.
        self.pass_attention = loops.PassAttention(config.d_model) if config.pass_attention else None
        self.halt_head = nn.Linear(config.d_model, 1) if config.loop_halt_head else None
        if config.patch_size > 1:
            #: Local encoder and decoder: every byte of a patch reaches the global model and
            #: every byte is predicted in one pass with causal masking inside the patch.
            self.local_encoder = local.LocalEncoder(
                config.vocab, config.patch_width, config.d_model
            )
            self.local_decoder = local.LocalDecoder(
                config.vocab, config.patch_width, config.d_model
            )
        if config.loop_pass_mix:
            #: A learned, zero-initialised mixing over earlier passes. Twelve by twelve
            #: numbers buy the same "read the trajectory" ability that attention over the
            #: history buys for a full head's cost, and at zero it is the plain loop.
            self.pass_mix = nn.Parameter(torch.zeros(config.loop_passes, config.loop_passes))
        if config.loop_pass_film:
            #: A shared block computes one function at every pass. A bounded per-pass scale
            #: and bias let the same weights behave differently at pass 1 and pass 12 for
            #: 0.05% more parameters, while the 0.9-1.1 range keeps the pass contractive.
            self.pass_shift = nn.Parameter(torch.zeros(config.loop_passes, config.d_model))
            self.pass_scale = nn.Parameter(torch.zeros(config.loop_passes))
        self.experts = (
            DeltaExperts(config.d_model, config.delta_experts, config.delta_rank, config.delta_topk)
            if config.delta_experts
            else None
        )
        self._mor_inputs: list[torch.Tensor] = []
        self.last_recursion_count: torch.Tensor | None = None
        self.vision_tokens = int(config.vision_tokens)
        self.projector: Projector | None = None
        if config.vision:
            if not 0 < self.vision_tokens < config.seq_len:
                raise LoudError(
                    f"vision needs 1..seq_len-1 placeholders, got {self.vision_tokens}",
                    f"set vision_tokens in [1, {config.seq_len - 1}] or turn vision off",
                )
            self.projector = Projector(config.d_model)
        elif self.vision_tokens:
            raise LoudError(
                f"vision_tokens={self.vision_tokens} with vision off",
                "set vision=true to build the projector, or vision_tokens=0",
            )
        kinds = switch_deepest(
            expand_pattern(config.attn_pattern, config.layers), config.attn_parallax
        )
        #: Cross-entropy chunk. A deeper loop holds more checkpoints alive, so the
        #: logits transient has to be tunable without editing the constant.
        self.loss_chunk = int(os.environ.get("DORMOUSE_LOSS_CHUNK", LOSS_CHUNK))
        #: The measured sensitivity map is not uniform: the first block carries about half
        #: the quantisation damage, so it is built at four bits while the rest stay ternary.
        #: The choice has to be made at construction; a ternarised module is not a Linear.
        wide = replace(config, weight_qat="int4_native") if config.hi_precision_blocks else config
        self.blocks = nn.ModuleList(
            MoDBlock(wide if index < config.hi_precision_blocks else config, kind)
            if self.mod and index % config.mod_every == 0
            else Block(wide if index < config.hi_precision_blocks else config, kind)
            for index, kind in enumerate(kinds)
        )
        if config.hbit_bits:
            #: BitNet v2 applies the rotation and INT4 read only to the attention writer
            #: and the FFN down projection; the rest of the stack keeps bf16 activations.
            hbit.apply_to_blocks(self.blocks, config.hbit_bits)
        self.norm = RMSNorm(config.d_model)
        self.embed: nn.Embedding | embed.FactoredEmbedding
        self.head: nn.Linear | embed.FactoredHead
        if config.embed_rank:
            self.embed = embed.FactoredEmbedding(config.vocab, config.embed_rank, config.d_model)
            self.head = embed.FactoredHead(self.embed)
        else:
            self.embed = nn.Embedding(config.vocab, config.d_model)
            nn.init.normal_(self.embed.weight, std=1.0 / math.sqrt(config.d_model))
            self.head = nn.Linear(config.d_model, config.vocab, bias=False)
            self.head.weight = self.embed.weight
        self.slots: SlotMemory | None = None
        if config.slot_bits:
            if config.patch_size > 1:
                raise LoudError(
                    "slot memory and patch_size > 1 do not combine",
                    "the patcher hands vectors, not token ids, to the stack; run one of them",
                )
            self.slots = SlotMemory(
                config.vocab,
                config.d_model,
                slot_bits=config.slot_bits,
                d_slot=config.slot_dim,
                key_dim=config.slot_key_dim,
            )

    def set_loop_progress(self, fraction: float) -> None:
        """Move the gate's exposure bias from `loop_bias_start` to `loop_bias_end`."""
        if self.loop_gates is None:
            return
        progress = min(max(float(fraction), 0.0), 1.0)
        start = float(self.config.loop_bias_start)
        end = float(self.config.loop_bias_end)
        self.loop_gates.set_exposure(start + (end - start) * progress)

    def forward(
        self,
        x: torch.Tensor,
        counters: Counters | None = None,
        vision: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """`x [batch, seq]` token ids → `logits [batch, seq, vocab]`."""
        return cast(torch.Tensor, self.head(self._hidden(x, counters, vision=vision)))

    def loss(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        *,
        mask: torch.Tensor | None = None,
        chunk: int | None = None,
        counters: Counters | None = None,
        vision: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Mean token-level cross-entropy of `y` under the stack, logits in chunks.

        With `mask [batch, seq]` only the true positions enter the mean, which is how
        the SFT path supervises assistant turns instead of prompts and role markers.
        With `vision`, the `vision_tokens` placeholder positions are never supervised.
        """
        self.last_pass_losses = []
        self.pass_states = []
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
        if chunks > 1:
            if vision is not None:
                raise LoudError(
                    "sleep chunks and vision placeholders do not combine",
                    "the placeholders sit in the first chunk only; run sleep_chunks=1",
                )
            value, auxes = self._sleep_loss(x, y, weights, counters, chunk, chunks)
        else:
            pass_sink: Callable[[int, torch.Tensor], None] | None = None
            if self.log_pass_loss:
                targets = y.reshape(-1)

                def _record(pass_index: int, hidden: torch.Tensor) -> None:
                    with torch.no_grad():
                        flat = self.norm(hidden.detach()).reshape(-1, self.config.d_model)
                        piece = chunked_loss(self.head, flat, targets, weights=weights, chunk=chunk)
                        self.last_pass_losses.append(float(piece))
                        if counters is not None:
                            counters.count("loop_loss")

                pass_sink = _record
            hidden = self._hidden(x, counters, pass_sink, vision).reshape(-1, self.config.d_model)
            pass_width = self._pass_slice_width(hidden, x)
            if pass_width is None:
                value = chunked_loss(self.head, hidden, y.reshape(-1), weights=weights, chunk=chunk)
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
                value = loops.halt_loss(self, value, y, weights, chunk)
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
                        continue
                    flat = state.reshape(-1, self.config.d_model)
                    target = y.reshape(-1)
                    if self.config.loop_scan:
                        #: A scan pass sees one slice, so its supervision is that slice's
                        #: tokens; scoring the whole window against a slice is a shape error.
                        width = state.shape[1]
                        start = (offset + index) * width
                        target = y[:, start : start + width].reshape(-1)
                    pass_weights = weights
                    if self.config.loop_stagger and index:
                        #: Pass `p` is asked for the token `p` steps ahead, so each pass has
                        #: its own task instead of re-deriving the first one's answer.
                        ahead = loops.ramp(self)
                        if index <= ahead and index < state.shape[1]:
                            flat, target = loops.staggered(state, y, index, self.config.d_model)
                            if weights is not None:
                                #: The stagger cuts the time axis, so the mask is cut too;
                                #: keeping the full mask made every masked run fail on pass 1.
                                pass_weights = weights.reshape(y.shape)[:, index:].reshape(-1)
                    #: Normalise the rows actually scored: `state` is the whole window while
                    #: `flat` may already be a staggered slice of it.
                    scored = self.norm(flat) if self.config.loop_loss_norm else flat
                    piece = chunked_loss(
                        self.head, scored, target, weights=pass_weights, chunk=chunk
                    )
                    value = value + weight * boost * piece / len(kept)
                self.pass_states = []
        return value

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
            pass_sink: Callable[[int, torch.Tensor], None] | None = None
            if self.log_pass_loss:

                def _record(
                    pass_index: int,
                    hidden: torch.Tensor,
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
        if self.projector is None:
            return weights
        keep = torch.ones(x.shape[0], x.shape[1], dtype=torch.float32, device=x.device)
        keep[:, : self.vision_tokens] = 0.0
        keep = keep.reshape(-1)
        return keep if weights is None else weights * keep

    def _hidden(
        self,
        x: torch.Tensor,
        counters: Counters | None = None,
        on_pass: Callable[[int, torch.Tensor], None] | None = None,
        vision: torch.Tensor | None = None,
        state: list[torch.Tensor | None] | None = None,
        state_out: list[torch.Tensor | None] | None = None,
        embedded: bool = False,
    ) -> torch.Tensor:
        """`x [batch, seq]` → the final normalised stream `[batch, seq, d_model]`.

        With `state`/`state_out`, every block runs through `Block.run`: `state` is the
        previous chunk's carry (indexed by block) and `state_out` receives this
        chunk's, so a KDA layer's `S` crosses the chunk boundary and its gradient
        reaches the earlier chunk.
        """
        self._aux = []
        self._mor_inputs = []
        self.last_recursion_count = None
        #: A bare forward must not accumulate pass states across calls; only `loss` wants them,
        #: and it keeps its own copy.
        if not torch.is_grad_enabled():
            self.pass_states = []
        self.tape_state = None
        if counters is not None:
            if self.loop_passes > 1:
                counters.enable(
                    "loop",
                    counter="loop_fwd",
                    why="K>1: every extra pass through the middle window must run",
                )
            if self.mod:
                counters.enable(
                    "mod",
                    counter="mod_tokens",
                    why="each routed block must report the tokens it processed",
                )
            if self.mor:
                counters.enable(
                    "mor",
                    counter="mor_fwd",
                    why="each adaptive recursion must report the tokens it kept",
                )
            if self.config.loop_gqa_every > 1:
                counters.enable(
                    "gqa_every",
                    counter="gqa_skipped",
                    why="a full-attention layer skipped on a pass must report it",
                )
            if self.tape is not None:
                counters.enable(
                    "tape",
                    counter="tape_write",
                    why="every pass with tape cells must write and read the bank",
                )
            if self.config.attn_parallax:
                counters.enable(
                    "parallax",
                    counter="parallax_fwd",
                    why="every switched layer must run the Parallax kernel, not plain GQA",
                )
            if self.projector is not None:
                counters.enable(
                    "vision",
                    counter="vision_tokens",
                    why="every placeholder must report the feature it projected",
                )
        #: `embedded` lets a caller hand in vectors instead of token ids, which is how the
        #: byte patcher's local encoder reaches the stack.
        h = x if embedded else cast(torch.Tensor, self.embed(x))
        if self.projector is not None:
            h = loops.project_vision(self, h, vision, counters)
        elif vision is not None:
            raise LoudError(
                "vision features were passed to a text-only model",
                "set model.vision = true and model.vision_tokens > 0, or drop the features",
            )
        if self.config.loop_scan and self.loop_passes > 1 and self.training:
            #: The scan applies every block to every slice, so the pass over the whole window
            #: below would be computed and discarded. It is skipped; the stack's tail still
            #: runs on the merged stream, exactly as it does for the loop path.
            h = scan.scan(self, h, counters, on_pass)
            return self._finish(h, x, counters, embedded)
        for index, block in enumerate(self.blocks):
            if self.mor and self.loop_start <= index < self.loop_end:
                self._mor_inputs.append(h)
            if state is not None or state_out is not None:
                if isinstance(block, MoDBlock):
                    raise LoudError(
                        "sleep chunks and mod routing do not combine",
                        "a routed block skips tokens, so the carried state would miss "
                        "them; run one of the two",
                    )
                state0 = None if state is None else state[index]
                if self.grad_checkpoint and torch.is_grad_enabled():
                    if counters is not None:
                        counters.count("ckpt_blocks")
                    outcome = checkpoint(
                        cast(Callable[..., Any], block.run),
                        h,
                        counters,
                        state0,
                        use_reentrant=False,
                    )
                else:
                    outcome = cast(Callable[..., Any], block.run)(h, counters, state0)
                h, new_state = cast(tuple[torch.Tensor, torch.Tensor | None], outcome)
                if state_out is not None:
                    while len(state_out) <= index:
                        state_out.append(None)
                    state_out[index] = new_state
                if counters is not None:
                    counters.count("sleep_fwd")
                    if h.requires_grad:
                        h.register_hook(  # type: ignore[no-untyped-call]
                            lambda _: counters.count("sleep_bwd")
                        )
                continue
            in_window = self.loop_start <= index < self.loop_end
            pure_block = isinstance(block, Block)
            skip_free = self.config.loop_no_skip and in_window and pure_block
            if self.grad_checkpoint and torch.is_grad_enabled():
                if counters is not None:
                    counters.count("ckpt_blocks")
                #: Checkpointing must wrap the skip-free call, not replace it. Taking the
                #: checkpoint branch first silently trained the residual block while the
                #: config asked for the skip-free one.
                if skip_free and isinstance(block, Block):
                    outcome = checkpoint(block.run_pure, h, counters, use_reentrant=False)[0]
                else:
                    outcome = checkpoint(block, h, counters, use_reentrant=False)
            elif skip_free and isinstance(block, Block):
                outcome = block.run_pure(h, counters)[0]
            else:
                outcome = block(h, counters)
            if isinstance(block, MoDBlock):
                stream, aux = cast(tuple[torch.Tensor, torch.Tensor], outcome)
                h = stream
                self._aux.append((aux, self.mod_aux_coef))
            else:
                h = cast(torch.Tensor, outcome)
            if index + 1 == self.loop_end and self.loop_passes > 1:
                if self.config.loop_scan:
                    h = scan.scan(self, h, counters, on_pass)
                    continue
                if self.mor:
                    h = self._run_mor(h, counters, on_pass)
                else:
                    h = loops.run_loop(self, h, counters, on_pass)
        return self._finish(h, x, counters, embedded)

    def _finish(
        self,
        h: torch.Tensor,
        x: torch.Tensor,
        counters: Counters | None,
        embedded: bool,
    ) -> torch.Tensor:
        """The tail plus the slot read; both paths end here."""
        h = self._tail(h)
        if self.slots is not None:
            if embedded:
                raise LoudError(
                    "slot memory needs token ids, the stack was handed vectors",
                    "turn slots off for the patcher or feed ids",
                )
            h = self.slots(h, x, self.embed, counters)
        return h

    def _tail(self, h: torch.Tensor) -> torch.Tensor:
        """The stack's tail: the delta experts, then the final norm the head reads.

        Shared by the loop path and the scan path, because the scan used to return its
        merged stream straight to the head and both the expert correction and the final
        norm were silently dropped.
        """
        if self.experts is not None:
            correction, probabilities, _ = self.experts(h)
            h = h + correction
            self._aux.append((load_balance_loss(probabilities), self.config.delta_balance))
        return cast(torch.Tensor, self.norm(h))

    def _run_mor(
        self,
        h: torch.Tensor,
        counters: Counters | None,
        on_pass: Callable[[int, torch.Tensor], None] | None,
    ) -> torch.Tensor:
        """Route the middle window's extra passes per token, sharing first-pass KV."""
        router = self.mor_router
        assert router is not None
        window = cast(list[Block], list(self.blocks[self.loop_start : self.loop_end]))
        stream, auxes, recursions = run_mor(
            h,
            window,
            router,
            self._mor_inputs,
            passes=self.loop_passes,
            counters=counters,
            adaptive=self.adaptive_loop,
            threshold=self.adaptive_threshold,
            on_pass=on_pass,
        )
        self._aux += [(aux, self.mor_aux_coef) for aux in auxes]
        self.last_recursion_count = recursions
        return stream
