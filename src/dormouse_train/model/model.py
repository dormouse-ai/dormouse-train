"""The stack: token table -> pre-norm blocks -> RMSNorm -> tied head.

`head.weight` IS `embed.weight` (same Parameter), so `vocab*d_model` exists
once. Rows draw N(0, 1/d_model), projections N(0, 0.02^2); RMSNorm is
scale-free, so the initial CE stays near ln(vocab). Chunked loss lives in
`LossMixin`; grad checkpointing recomputes in backward, skipped under
`no_grad`. Vision: the first `vision_tokens` positions are placeholders
mapped by a `Projector`; off builds nothing and the dict stays text-only.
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
from torch.utils.checkpoint import checkpoint

from ..config import ModelConfig, expand_pattern, switch_deepest
from . import actstore, embed, hbit, local, loops, lowbit_mm, passes, scan, scratchpad, tape
from .block import Block, RMSNorm
from .delta import DeltaExperts, load_balance_loss
from .format_head import FormatHead
from .keystore import KeyStore, causal_ngram
from .loops import LoopGates
from .loss import LOSS_CHUNK
from .mod import MoDBlock
from .model_loss import LossMixin
from .mor import MoRRouter, run_mor
from .mtp import build_mtp
from .passsignals import PassSignals
from .selfcost import SelfCost
from .slots import SlotMemory
from .token_merge import MergeState, TokenMerge
from .vision import Projector

__all__ = ["DormouseModel", "Projector"]


class DormouseModel(LossMixin, nn.Module):
    """Decoder-only stack over `config.layers` blocks in the config's pattern."""

    def __init__(self, config: ModelConfig, *, grad_checkpoint: bool = False) -> None:
        """Build the token table, the blocks, the final norm and the tied head."""
        super().__init__()
        self.config = config
        #: Set by loaders after `load_state_dict`/`warm_start` (path or hash);
        #: the prefix cache keys ownership by it. Plain attr: not in state dict.
        self.checkpoint_id: str | None = None
        self.grad_checkpoint = grad_checkpoint
        #: The low-bit arithmetic is a process global the projections read. Setting
        #: it here makes a model mean the same function wherever it is built; a
        #: trainer-only set left eval on the dense branch, a fifth of a nat apart.
        lowbit_mm.set_mode(config.lowbit_mode)
        lowbit_mm.set_backward(config.lowbit_backward)
        #: Built, not read at loss time: the journal prints `mtp_tokens` from here,
        #: so a parsed-but-ignored flag shows up as a zero in the run record.
        self.mtp = build_mtp(config)
        self.mtp_tokens = self.mtp.tokens
        self.mtp_weights = self.mtp.weights
        self.mtp_heads: nn.ModuleList | None = None
        self.last_mtp_losses: list[float] = []
        self.loop_passes = int(config.loop_passes)
        self.loop_streams = int(config.loop_streams)
        #: Passes each stream runs; with one stream this is `loop_passes`.
        self.pass_budget = max(1, self.loop_passes // max(self.loop_streams, 1))
        self.adaptive_loop = bool(config.adaptive_loop)
        self.adaptive_threshold = float(config.adaptive_threshold)
        self.log_pass_loss = bool(config.loop_log_pass_loss)
        self.last_pass_losses: list[float] = []  # per-pass, for logs and halting
        #: Set when the full-loop segment stored four-bit activations; the counter
        #: is a python side effect a CUDA graph replay cannot run, so GraphStep reads this.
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

        def _per_pass(value: float) -> nn.Parameter:
            """One learned scalar per extra pass, at `value` (absent at passes == 1)."""
            return nn.Parameter(
                torch.full((self.loop_passes - 1,), value, dtype=torch.float32),
                requires_grad=True,
            )

        #: One over-relaxation scalar per extra pass, initialised at `loop_omega`.
        #: Absent at zero so every older checkpoint keeps its state dict.
        self.loop_omega: nn.Parameter | None = (
            _per_pass(float(config.loop_omega)) if config.loop_omega > 0.0 else None
        )
        #: One convex-damping logit per extra pass: lambda_p = sigmoid(theta_p).
        self.loop_anchor: nn.Parameter | None = (
            _per_pass(math.log(config.loop_anchor / (1.0 - config.loop_anchor)))
            if config.loop_anchor > 0.0
            else None
        )
        self.tape = tape.Tape(config.tape_cells, config.d_model) if config.tape_cells else None
        self.tape_read_mode = config.tape_read_mode
        #: One scale per extra pass, only for the learned arm, so the additive and
        #: fixed arms keep their old state dicts and optimizer parameter counts.
        self.tape_alpha: nn.Parameter | None = (
            _per_pass(float(config.tape_read_alpha))
            if self.tape is not None and config.tape_read_mode == "learned"
            else None
        )
        #: The lag-one scratchpad: pass t reads what pass t-1 wrote. No parameters.
        self.scratch = scratchpad.Scratchpad(config.scratch_cells) if config.scratch_cells else None
        self.scratch_state: scratchpad.ScratchState | None = None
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
        #: Running max |state| measured on eval forwards; 0 until the first eval pass.
        self.state_absmax = 0.0
        #: States at every extra pass, kept only while `loop_loss_weight` supervises them.
        self.pass_states: list[torch.Tensor] = []
        #: The tokens each pass state read, in per-document positions; None = window.
        self.pass_spans: list[tuple[int, int] | None] = []
        #: Reads the loop's trajectory; only built when the config asks for it.
        self.pass_attention = loops.PassAttention(config.d_model) if config.pass_attention else None
        #: One function per pass, or None; built before the blocks and without
        #: touching the global RNG, so equal-seed arms share identical weights.
        self.pass_signals = (
            PassSignals(config.d_model, self.loop_passes, config.loop_pass_signal)
            if config.loop_pass_signal != "off"
            else None
        )
        self.stream_exchange = (
            loops.StreamExchange(config.d_model, self.loop_streams)
            if self.loop_streams > 1
            else None
        )
        self.halt_head = nn.Linear(config.d_model, 1) if config.loop_halt_head else None
        if config.patch_size > 1:
            #: Local encoder/decoder: every byte of a patch reaches the global
            #: model and is predicted in one pass with in-patch causal masking.
            self.local_encoder = local.LocalEncoder(
                config.vocab, config.patch_width, config.d_model
            )
            self.local_decoder = local.LocalDecoder(
                config.vocab, config.patch_width, config.d_model
            )
        if config.loop_pass_mix:
            #: Learned zero-initialised mixing over earlier passes; at zero, the plain loop.
            self.pass_mix = nn.Parameter(torch.zeros(config.loop_passes, config.loop_passes))
        if config.loop_pass_film:
            #: Bounded per-pass scale/bias: same weights behave differently per pass.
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
        #: The first block carries about half the quantisation damage, so it is
        #: built at four bits while the rest stay ternary. The choice has to be
        #: made at construction; a ternarised module is not a Linear.
        wide = replace(config, weight_qat="int4_native") if config.hi_precision_blocks else config
        self.blocks = nn.ModuleList(
            MoDBlock(wide if index < config.hi_precision_blocks else config, kind)
            if self.mod and index % config.mod_every == 0
            else Block(wide if index < config.hi_precision_blocks else config, kind)
            for index, kind in enumerate(kinds)
        )
        #: Per-block kinds and the loop-end sentinel are properties below:
        #: `loop_passes` mutates after build and blocks may be swapped.
        #: A cost-penalised loss needs its gates before the first forward; the
        #: beta=-1 sentinel keeps the mechanism out of every older checkpoint.
        self.selfcost: SelfCost | None = (
            SelfCost(config, kinds, list(self.blocks)) if config.self_cost >= 0.0 else None
        )
        if config.hbit_bits:
            #: BitNet v2 applies the rotation and INT4 read only to the attention
            #: writer and the FFN down projection; the rest keeps bf16 activations.
            hbit.apply_to_blocks(self.blocks, config.hbit_bits)
        self.norm = RMSNorm(config.d_model)
        self.embed: nn.Embedding | embed.FactoredEmbedding
        self.head: nn.Module
        if config.embed_rank:
            self.embed = embed.FactoredEmbedding(config.vocab, config.embed_rank, config.d_model)
            self.head = embed.FactoredHead(self.embed)
        else:
            self.embed = nn.Embedding(config.vocab, config.d_model)
            nn.init.normal_(self.embed.weight, std=1.0 / math.sqrt(config.d_model))
            self.head = nn.Linear(config.d_model, config.vocab, bias=False)
            self.head.weight = self.embed.weight
        if config.format_rank:
            #: The format correction wraps the tied head, so every scoring path
            #: carries it. The base head keeps its share outside the wrapper, so
            #: the checkpoint holds the shared table once.
            self.head = FormatHead(
                self.head,
                config.format_rank,
                config.d_model,
                config.format_vocab or config.vocab,
                (config.format_vocab or config.vocab) - config.vocab,
            )
        if self.mtp.mode == "separate" and self.mtp_tokens:
            #: Untied by definition: one full-vocabulary GEMM and matrix per horizon.
            self.mtp_heads = nn.ModuleList(
                nn.Linear(config.d_model, config.vocab, bias=False) for _ in range(self.mtp_tokens)
            )
            for extra in self.mtp_heads:
                nn.init.normal_(cast(nn.Linear, extra).weight, std=0.02)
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
        #: The causal n-gram store reads before the final block. Built last, after
        #: every shared parameter, so store/control arms with one seed start
        #: bit-identical everywhere they share a tensor.
        self.keystore: KeyStore | None = None
        if config.keystore_bits:
            refused = [
                name
                for name, on in (
                    ("loop_passes > 1", config.loop_passes > 1),
                    ("loop_scan", config.loop_scan),
                    ("vision", config.vision),
                    ("patch_size > 1", config.patch_size > 1),
                    ("token_merge_ratio > 0", config.token_merge_ratio > 0.0),
                    ("sleep_chunks > 1", config.sleep_chunks > 1),
                    ("mod", config.mod),
                    ("mor", config.mor),
                )
                if on
            ]
            if refused:
                raise LoudError(
                    f"keystore_bits={config.keystore_bits} cannot run with {', '.join(refused)}",
                    "the store is measured on the one-pass pretrain path: no scan, no "
                    "packing of the stream, no mechanism that rewrites the token order",
                )
            self.keystore = KeyStore(config.d_model, bits=config.keystore_bits)

    @property
    def _loop_end_at(self) -> int:
        """Last loop-window index while passes>1, else -1 (dynamic: passes mutate)."""
        return self.loop_end - 1 if self.loop_passes > 1 else -1

    @property
    def _is_mod_block(self) -> list[bool]:
        """Live per-block MoD flags from the current block list."""
        return [isinstance(b, MoDBlock) for b in self.blocks]

    @property
    def _is_plain_block(self) -> list[bool]:
        """Live per-block plain-Block flags from the current block list."""
        return [isinstance(b, Block) for b in self.blocks]

    def prepare_keystore(self, batch: int, tokens: int) -> None:
        """Preallocate the store's cells for one window (trainer / GraphStep)."""
        if self.keystore is not None:
            self.keystore.prepare(batch, tokens, device=self.keystore.cells_key.device)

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
        """`x [batch, seq]` token ids -> `logits [batch, seq, vocab]`."""
        return cast(torch.Tensor, self.head(self._hidden(x, counters, vision=vision)))

    def _update_balances(self) -> None:
        """Refresh routed-FFN balance biases once per forward (never inside a block)."""
        for block in self.blocks:
            #: A mixture-of-depths block wraps a plain `Block` in `.block`; unwrap.
            inner = getattr(block, "block", block)
            mlp = getattr(inner, "mlp", None)
            if mlp is None:
                continue
            update = getattr(mlp, "update_balance", None)
            if update is not None:
                update()
            base = getattr(mlp, "base", None)
            if base is not None:
                update = getattr(base, "update_balance", None)
                if update is not None:
                    update()

    def _arm_counters(self, counters: Counters) -> None:
        """Register every enabled mechanism's proof counter (zero reads = never ran)."""
        cfg = self.config
        rows = (
            (
                self.loop_passes > 1,
                "loop",
                "loop_fwd",
                "K>1: every extra pass through the middle window must run",
            ),
            (
                cfg.loop_depth_cascade,
                "cascade",
                "cascade_stopped",
                "the depth cascade must report the tokens that stopped after pass 1",
            ),
            (
                cfg.cascade_entropy_threshold,
                "cascade_window",
                "cascade_passes",
                "a window cascade must report the passes it actually ran",
            ),
            (
                cfg.memory_ffn_rows,
                "memory_ffn",
                "memory_ffn_read",
                "an addressed FFN must report the rows it gathered; zero would mean "
                "the table was built and never read",
            ),
            (
                cfg.moe_experts,
                "moe",
                "moe_route",
                "a routed FFN must report the token-expert pairs it dispatched; zero "
                "would mean the experts were built and never read",
            ),
            (
                self.mod,
                "mod",
                "mod_tokens",
                "each routed block must report the tokens it processed",
            ),
            (self.mor, "mor", "mor_fwd", "each adaptive recursion must report the tokens it kept"),
            (
                cfg.loop_gqa_every > 1,
                "gqa_every",
                "gqa_skipped",
                "a full-attention layer skipped on a pass must report it",
            ),
            (
                self.scratch is not None,
                "scratchpad",
                "scratch_write",
                "every loop pass with a scratchpad must write a cell; zero writes "
                "means the lag-one read never ran",
            ),
            (
                self.tape is not None,
                "tape",
                "tape_write",
                "every pass with tape cells must write and read the bank",
            ),
            (
                cfg.attn_parallax,
                "parallax",
                "parallax_fwd",
                "every switched layer must run the Parallax kernel, not plain GQA",
            ),
            (
                self.projector is not None,
                "vision",
                "vision_tokens",
                "every placeholder must report the feature it projected",
            ),
        )
        for on, name, counter, why in rows:
            if on:
                counters.enable(name, counter=counter, why=why)

    def _call_block(
        self,
        block: nn.Module,
        h: torch.Tensor,
        counters: Counters | None,
        merge_positions: torch.Tensor | None = None,
        skip_free: bool = False,
        *,
        ckpt: bool = True,
    ) -> torch.Tensor:
        """One block call: checkpoint wraps skip-free; MoD aux appended here."""
        use_ckpt = ckpt and self.grad_checkpoint and torch.is_grad_enabled()
        if use_ckpt and counters is not None:
            counters.count("ckpt_blocks")
        if skip_free and isinstance(block, Block):
            if use_ckpt:
                outcome: Any = checkpoint(block.run_pure, h, counters, use_reentrant=False)[0]
            else:
                outcome = block.run_pure(h, counters)[0]
        elif use_ckpt:
            outcome = checkpoint(block, h, counters, merge_positions, use_reentrant=False)
        else:
            outcome = block(h, counters, merge_positions)
        if isinstance(block, MoDBlock):
            stream, aux = cast(tuple[torch.Tensor, torch.Tensor], outcome)
            self._aux.append((aux, self.mod_aux_coef))
            return stream
        return cast(torch.Tensor, outcome)

    def _run_carry(
        self,
        block: nn.Module,
        h: torch.Tensor,
        counters: Counters | None,
        state0: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """One carry-threaded block call (sleep chunks): `block.run` with checkpointing."""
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
        return cast(tuple[torch.Tensor, torch.Tensor | None], outcome)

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
        """`x [batch, seq]` -> the final normalised stream `[batch, seq, d_model]`.

        With `state`/`state_out`, blocks run via `Block.run` (KDA `S` crosses chunks).

        A wider-than-`seq_len` window is packed documents, reshaped per document
        before block 1 and back before `_finish`.
        """
        window = int(x.shape[1])
        docs = window // self.config.seq_len
        #: A window narrower than `seq_len` is one short document (decode, a sleep
        #: chunk, a unit test); only a wider one must be a whole pack.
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
        self._update_balances()
        if self.selfcost is not None:
            self.selfcost.begin_forward()
        self.last_recursion_count = None
        self.last_cascade_entropy = None
        self.last_cascade_passes = None
        #: A bare forward must not accumulate pass states across calls; only `loss`
        #: wants them, and it keeps its own copy.
        if not torch.is_grad_enabled():
            self.pass_states = []
        self.tape_state = None
        self.scratch_state = None
        self.pass_spans = []
        if counters is not None:
            self._arm_counters(counters)
        #: `embedded` lets a caller hand in vectors instead of token ids (patcher).
        h = x if embedded else cast(torch.Tensor, self.embed(x))
        if self.projector is not None:
            h = loops.project_vision(self, h, vision, counters)
        elif vision is not None:
            raise LoudError(
                "vision features were passed to a text-only model",
                "set model.vision = true and model.vision_tokens > 0, or drop the features",
            )
        merge_state: MergeState | None = None
        if self.keystore is not None:
            #: The address is the causal 4-gram of the input embeddings, the value
            #: the next token's embedding. Window-local; a packed window is still
            #: one document per row.
            if embedded:
                raise LoudError(
                    "the keystore needs token ids to build its causal 4-gram keys",
                    "turn the store off for the patcher, or feed ids",
                )
            self.keystore.reset(int(h.shape[0]), h.device, h.dtype, tokens=int(h.shape[1]))
            keys = causal_ngram(h)
            values = torch.cat((h[:, 1:], h[:, -1:]), dim=1)
            self.keystore.write_pair(keys, values, counters)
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
        scan_width = h.shape[1] // self.loop_passes if self.loop_passes >= 1 else 0
        if (
            self.config.loop_scan
            and state is None
            and h.shape[1] % self.loop_passes == 0
            and scan_width % max(int(self.config.kda_chunk), 1) == 0
        ):
            #: Every block of the loop window applies to every slice; blocks outside
            #: the window run once on the whole stream, as they do for the loop.
            for block in self.blocks[: self.loop_start]:
                h = self._outer_block(block, h, counters)
            h = scan.scan(self, h, counters, on_pass)
            for block in self.blocks[self.loop_end :]:
                h = self._outer_block(block, h, counters)
            return self._merge_docs(self._finish(h, flat, counters, embedded), batch, docs)
        loop_input: torch.Tensor | None = None
        for index, block in enumerate(self.blocks):
            if self.keystore is not None and index == len(self.blocks) - 1:
                #: The store joins the stream before the final block, so it and the
                #: head learn to read what the store retrieved. `read_all` is causal.
                h = h + self.keystore.read_all(h, counters)
            if index == self.loop_start:
                #: The loop's input to the window, before its first traversal.
                loop_input = h
                #: Pass 0 reads the signal when the loop is on; a one-pass model is
                #: the no-loop baseline and stays signal-free for comparability.
                if self.pass_signals is not None and self.loop_passes > 1:
                    h = self.pass_signals.add_index(h, 0)
            if self.mor and self.loop_start <= index < self.loop_end:
                self._mor_inputs.append(h)
            if state is not None or state_out is not None:
                if self._is_mod_block[index]:
                    raise LoudError(
                        "sleep chunks and mod routing do not combine",
                        "a routed block skips tokens, so the carried state would miss "
                        "them; run one of the two",
                    )
                state0 = None if state is None else state[index]
                h, new_state = self._run_carry(block, h, counters, state0)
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
                #: Both streams are batched into one call per pass by the dual loop;
                #: the outer traversal must not run a discarded first pass.
                if index == self._loop_end_at:
                    h = loops.run_dual(self, h, counters, on_pass)
                continue
            skip_free = self.config.loop_no_skip and in_window and self._is_plain_block[index]
            #: A cost gate below one half skips the call: the GEMMs are not run, so
            #: the saving is wall-clock, not a zero multiplier. Block 0 has no gate.
            before = h
            run = True
            gated = self.selfcost is not None and index > 0
            gate: torch.Tensor | float = 1.0
            if self.selfcost is not None and gated:
                gate, run = self.selfcost.block_gate(index, h, counters)
            if run:
                stream_h = self._call_block(block, h, counters, merge_positions, skip_free)
                h = stream_h if not gated else stream_h + (gate - 1.0) * (stream_h - before)
            if index == self._loop_end_at:
                if self.pass_signals is not None:
                    #: The scale/shift sits on the pass output (`film` is specified
                    #: as `h = (1+gamma) * B(h) + beta`); zero at step 0: identity.
                    h = self.pass_signals.after(h, 0)
                if self.config.loop_scan:
                    #: The scan reads a window that tiles exactly; a shorter one has
                    #: no defined slice plan, so it is named rather than guessed.
                    raise LoudError(
                        f"loop_scan reads {self.config.seq_len}-token windows, this one is "
                        f"{h.shape[1]}",
                        "feed a whole window, or set loop_scan = false for short inputs",
                    )
                if self.mor:
                    h = self._run_mor(h, counters, on_pass)
                elif self.config.loop_depth_cascade:
                    h = passes.run_cascade(self, h, counters, on_pass)
                else:
                    #: Pass 0 of the scratchpad recurrence writes its cell here, so
                    #: the first extra pass can read it.
                    if self.scratch is not None:
                        h = loops.apply_scratchpad(self, h, counters, 0)
                    h = loops.run_loop(self, h, counters, on_pass, anchor=loop_input)
        if merge_state is not None and self.token_merge is not None:
            h = self.token_merge.unmerge(h, merge_state)
        return self._merge_docs(self._finish(h, flat, counters, embedded), batch, docs)

    @staticmethod
    def _merge_docs(h: torch.Tensor, batch: int, docs: int) -> torch.Tensor:
        """`[batch*docs, seq, d]` back to the flat `[batch, docs*seq, d]` window."""
        return h if docs <= 1 else h.reshape(batch, -1, h.shape[-1])

    def _store_mode(self) -> str:
        """The checkpointed segment's storage: the config first, the env as override.

        `activation_store` is the production switch; the env variable stays so the
        old per-pass checkpoint arm still runs. `bf16` (no store asked) lets the
        variable choose, otherwise the config wins.
        """
        mode: str = self.config.activation_store
        if mode != "bf16":
            return mode
        return os.environ.get("DORMOUSE_LOOP_CHECKPOINT", "").lower() or "off"

    def _full_loop_requested(self) -> bool:
        """Whether the loop should be one checkpointed segment, not per-block."""
        return bool(
            self.grad_checkpoint
            and self.loop_passes > 1
            and self._store_mode() in ("full", "fp8", "fp4")
        )

    def _require_full_loop(self, state: list[torch.Tensor | None] | None) -> None:
        """Refuse configs whose loop reads host state or keeps per-pass graphs."""
        cfg = self.config
        blockers = [
            name
            for on, name in (
                (state is not None, "sleep chunks carry KDA state across windows"),
                (cfg.loop_scan, "loop_scan"),
                (self.loop_streams > 1, "dual streams run their own window segment"),
                (self.mor, "mor"),
                (self.mod, "mod"),
                (
                    cfg.loop_depth_cascade or cfg.cascade_entropy_threshold,
                    "depth or window cascade",
                ),
                (self.tape is not None, "tape cells"),
                (
                    cfg.loop_loss_weight or cfg.loop_self_distill,
                    "per-pass losses need every pass state alive",
                ),
                (self.log_pass_loss, "loop_log_pass_loss"),
                (cfg.loop_stagger, "loop_stagger"),
                (self.halt_head is not None or self.adaptive_loop, "adaptive exit"),
                (
                    float(cfg.loop_residual_stop) > 0.0,
                    "loop_residual_stop is an inference-only exit",
                ),
                (float(cfg.loop_agree_stop) < 1.0, "loop_agree_stop is an inference-only exit"),
            )
            if on
        ]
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
        """Window passes as ONE checkpointed segment (keeps only the entry state)."""
        start, end = self.loop_start, self.loop_end
        window = list(self.blocks[start:end])
        for block in self.blocks[:start]:
            h = self._outer_block(block, h, counters)
        live = [True]
        dtype = h.dtype

        def segment(state: torch.Tensor) -> torch.Tensor:
            #: The replay must not report a second forward: counters prove one run.
            counted = counters if live[0] else None
            out = state.to(dtype) if state.dtype != dtype else state
            if self.pass_signals is not None:
                #: The first traversal is pass 0, and it is inside this segment.
                out = self.pass_signals.add_index(out, 0)
            for block in window:
                pure = self.config.loop_no_skip and isinstance(block, Block)
                out = self._call_block(block, out, counted, skip_free=pure, ckpt=False)
            if self.pass_signals is not None:
                out = self.pass_signals.after(out, 0)
            return loops.run_loop(self, out, counted, None, anchor=state)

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
        """The tail: delta experts, then the final norm the head reads.

        Shared by the loop and scan paths; the scan once returned its merged
        stream straight to the head, silently dropping both corrections.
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
