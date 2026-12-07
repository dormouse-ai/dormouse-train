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
from . import actstore, embed, hbit, local, loops, scan, tape
from .block import INIT_STD, Block, RMSNorm
from .delta import DeltaExperts, load_balance_loss
from .loops import LoopGates
from .loss import LOSS_CHUNK
from .mod import MoDBlock
from .model_loss import LossMixin
from .mor import MoRRouter, run_mor
from .slots import SlotMemory
from .token_merge import MergeState, TokenMerge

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


class DormouseModel(LossMixin, nn.Module):
    """Decoder-only stack over `config.layers` dense GQA blocks."""

    def __init__(self, config: ModelConfig, *, grad_checkpoint: bool = False) -> None:
        """Build the token table, the blocks, the final norm and the tied head."""
        super().__init__()
        self.config = config
        self.grad_checkpoint = grad_checkpoint
        self.loop_passes = int(config.loop_passes)
        self.loop_streams = int(config.loop_streams)
        #: Passes each stream runs; with one stream this is `loop_passes`.
        self.pass_budget = max(1, self.loop_passes // max(self.loop_streams, 1))
        self.adaptive_loop = bool(config.adaptive_loop)
        self.adaptive_threshold = float(config.adaptive_threshold)
        self.log_pass_loss = bool(config.loop_log_pass_loss)
        self.last_pass_losses: list[float] = []  # per-pass, for logs and halting
        #: Set when the full-loop segment stored four-bit activations; the counter is a
        #: python side effect a CUDA graph replay cannot run, so GraphStep reads this.
        self.fp4_store_used = False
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
                self.loop_gates = LoopGates(config.d_model, self.pass_budget)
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
        self.stream_exchange = (
            loops.StreamExchange(config.d_model, self.loop_streams)
            if self.loop_streams > 1
            else None
        )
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
        self.token_merge: TokenMerge | None = None
        if config.token_merge_ratio:
            self.token_merge = TokenMerge(config.token_merge_window, config.token_merge_ratio)
        self.last_merge_rate = 0.0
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
                scheme=config.slot_scheme,
                n_attr=config.slot_n_attr,
                attr_base=config.slot_attr_base,
                marker=config.slot_marker,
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

        A window wider than `seq_len` is a packed run of documents: position `d*seq_len`
        starts document `d`, and the stream is reshaped to `[batch*docs, seq_len]` before
        the first block, so every layer sees one document per row. KDA's carry then
        starts at zero at each document's first chunk (the kernel's batch axis is the
        document axis), GQA's causal mask is exactly block diagonal (a separate causal
        SDPA per document, with no mask tensor), RoPE's position 0 is each document's
        first token, and the per-token loss has the same rows either way. The reshape
        back happens before `_finish`, because the tail and the slot read work on the
        flat window.
        """
        window = int(x.shape[1])
        docs = window // self.config.seq_len
        #: A window narrower than `seq_len` is one short document (decode, a sleep chunk,
        #: a unit test), not a ragged pack; only a window wider than one document has to
        #: be a whole number of them.
        if docs >= 1 and window % self.config.seq_len:
            raise LoudError(
                f"a {window}-token window is not a whole number of {self.config.seq_len}-"
                "token documents",
                "packing cuts the window at seq_len; pass a multiple of seq_len, or one "
                "document on the unpacked path",
            )
        batch = int(x.shape[0])
        if docs > 1:
            x = x.reshape(batch * docs, self.config.seq_len)
        flat = x
        self._aux = []
        self._mor_inputs = []
        self.last_recursion_count = None
        self.last_cascade_entropy = None
        self.last_cascade_passes = None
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
            if self.config.loop_depth_cascade:
                counters.enable(
                    "cascade",
                    counter="cascade_stopped",
                    why="the depth cascade must report the tokens that stopped after pass 1",
                )
            if self.config.cascade_entropy_threshold:
                counters.enable(
                    "cascade_window",
                    counter="cascade_passes",
                    why="a window cascade must report the passes it actually ran",
                )
            if self.config.memory_ffn_rows:
                counters.enable(
                    "memory_ffn",
                    counter="memory_ffn_read",
                    why="an addressed FFN must report the rows it gathered; zero would "
                    "mean the table was built and never read",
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
        merge_state: MergeState | None = None
        if self.token_merge is not None:
            if counters is not None:
                counters.enable(
                    "token_merge",
                    counter="token_merge_pairs",
                    why="a merging forward must remove tokens; zero means the blocks ran "
                    "on the full window while the config asked for less",
                )
            h, merge_state = self.token_merge.merge(h, counters)
            self.last_merge_rate = merge_state.rate
            if counters is not None:
                counters.count("token_merge_kept", int(h.shape[0] * h.shape[1]))
        merge_positions = None if merge_state is None else merge_state.keep_index
        if self._full_loop_requested() and torch.is_grad_enabled():
            self._require_full_loop(state)
            h = self._full_loop(h, counters, mode=self._store_mode())
            if merge_state is not None and self.token_merge is not None:
                h = self.token_merge.unmerge(h, merge_state)
            return self._merge_docs(self._finish(h, flat, counters, embedded), batch, docs)
        if self.config.loop_scan and self.loop_passes > 1 and self.training:
            #: The scan applies every block to every slice, so the pass over the whole window
            #: below would be computed and discarded. It is skipped; the stack's tail still
            #: runs on the merged stream, exactly as it does for the loop path.
            h = scan.scan(self, h, counters, on_pass)
            return self._merge_docs(self._finish(h, flat, counters, embedded), batch, docs)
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
            if in_window and self.loop_streams > 1:
                #: The dual loop runs the whole window itself: both streams are batched
                #: into one call per pass, so the outer traversal must not run a first
                #: pass that would then have to be discarded.
                if index + 1 == self.loop_end and self.loop_passes > 1:
                    h = loops.run_dual(self, h, counters, on_pass)
                continue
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
                    outcome = checkpoint(block, h, counters, merge_positions, use_reentrant=False)
            elif skip_free and isinstance(block, Block):
                outcome = block.run_pure(h, counters)[0]
            else:
                outcome = block(h, counters, merge_positions)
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
                elif self.config.loop_depth_cascade:
                    h = loops.run_cascade(self, h, counters, on_pass)
                else:
                    h = loops.run_loop(self, h, counters, on_pass)
        if merge_state is not None and self.token_merge is not None:
            h = self.token_merge.unmerge(h, merge_state)
        return self._merge_docs(self._finish(h, flat, counters, embedded), batch, docs)

    @staticmethod
    def _merge_docs(h: torch.Tensor, batch: int, docs: int) -> torch.Tensor:
        """`[batch*docs, seq, d]` back to the flat `[batch, docs*seq, d]` window."""
        return h if docs <= 1 else h.reshape(batch, -1, h.shape[-1])

    def _store_mode(self) -> str:
        """The checkpointed segment's storage: the config first, the env as an override.

        `activation_store` is the production switch. The environment variable stays so
        the old per-pass checkpoint arm still runs; `bf16` means "the config did not ask
        for a store", and only then does the variable choose one.
        """
        mode: str = self.config.activation_store
        if mode != "bf16":
            return mode
        return os.environ.get("DORMOUSE_LOOP_CHECKPOINT", "").lower() or "off"

    def _full_loop_requested(self) -> bool:
        """Whether the loop should be one checkpointed segment, not per-block checkpoints."""
        return bool(
            self.grad_checkpoint
            and self.loop_passes > 1
            and self._store_mode() in ("full", "fp8", "fp4")
        )

    def _require_full_loop(self, state: list[torch.Tensor | None] | None) -> None:
        """Refuse the configs whose loop reads host state or keeps per-pass graphs.

        The segment is replayed by autograd with grad enabled, so any branch that
        behaves differently under `no_grad` (the inference stops), mutates module
        state (tape), or needs a tensor per pass (pass losses) would make the replay
        a different function from the forward. Each is named instead of ignored.
        """
        blockers: list[str] = []
        if state is not None:
            blockers.append("sleep chunks carry KDA state across windows")
        if self.config.loop_scan:
            blockers.append("loop_scan")
        if self.loop_streams > 1:
            blockers.append("dual streams run their own window segment")
        if self.mor:
            blockers.append("mor")
        if self.mod:
            blockers.append("mod")
        if self.config.loop_depth_cascade or self.config.cascade_entropy_threshold:
            blockers.append("depth or window cascade")
        if self.tape is not None:
            blockers.append("tape cells")
        if self.config.loop_loss_weight or self.config.loop_self_distill:
            blockers.append("per-pass losses need every pass state alive")
        if self.config.loop_log_pass_loss:
            blockers.append("loop_log_pass_loss")
        if self.config.loop_stagger:
            blockers.append("loop_stagger")
        if self.halt_head is not None or self.adaptive_loop:
            blockers.append("adaptive exit")
        if float(self.config.loop_residual_stop) > 0.0:
            blockers.append("loop_residual_stop is an inference-only exit")
        if float(self.config.loop_agree_stop) < 1.0:
            blockers.append("loop_agree_stop is an inference-only exit")
        if blockers:
            raise LoudError(
                "DORMOUSE_LOOP_CHECKPOINT=full asked for one checkpointed loop, "
                f"but the config has: {', '.join(blockers)}",
                "turn those off, or use DORMOUSE_LOOP_CHECKPOINT=1 for a per-pass "
                "checkpoint that keeps the per-pass states",
            )

    def _outer_block(
        self, block: nn.Module, h: torch.Tensor, counters: Counters | None
    ) -> torch.Tensor:
        """One block outside the looped window; checkpointed when the stack asks."""
        if self.grad_checkpoint and torch.is_grad_enabled():
            if counters is not None:
                counters.count("ckpt_blocks")
            return cast(torch.Tensor, checkpoint(block, h, counters, use_reentrant=False))
        return cast(torch.Tensor, block(h, counters))

    def _full_loop(self, h: torch.Tensor, counters: Counters | None, *, mode: str) -> torch.Tensor:
        """The window's first pass and every extra pass as ONE checkpointed segment.

        The forward runs under `no_grad`, so the only activation kept for the backward
        is the state entering the window: bf16 for `full`, one e4m3 byte for `fp8`, or
        two E2M1 codes plus a bf16 scale per 32 values for `fp4`. The backward replays
        the whole loop, which is why the per-pass graph and the per-block checkpoint
        inputs disappear from the stored set.
        """
        start, end = self.loop_start, self.loop_end
        window = list(self.blocks[start:end])
        for block in self.blocks[:start]:
            h = self._outer_block(block, h, counters)
        live = [True]
        dtype = h.dtype

        def segment(state: torch.Tensor) -> torch.Tensor:
            #: The replay must not report a second forward: the counters prove one run.
            counted = counters if live[0] else None
            out = state.to(dtype) if state.dtype != dtype else state
            for block in window:
                if self.config.loop_no_skip and isinstance(block, Block):
                    out = block.run_pure(out, counted)[0]
                else:
                    out = cast(torch.Tensor, block(out, counted))
            return loops.run_loop(self, out, counted, None)

        if mode == "fp4":
            out = actstore.fp4_checkpoint(segment, h)
            self.fp4_store_used = True
            if counters is not None:
                counters.count("fp4_act_store")
        elif mode == "fp8":
            saved = h.to(torch.float8_e4m3fn)
            out = checkpoint(segment, saved, use_reentrant=False)
        else:
            out = checkpoint(segment, h, use_reentrant=False)
        live[0] = False
        if counters is not None:
            counters.count("ckpt_blocks", len(window))
            counters.count("ckpt_full_loop")
        for block in self.blocks[end:]:
            out = self._outer_block(block, out, counters)
        return out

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
