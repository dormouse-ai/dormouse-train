"""The stack: token table -> pre-norm blocks -> RMSNorm -> tied head.

`head.weight` IS `embed.weight` (same Parameter), so `vocab*d_model` exists once. Rows
draw N(0, 1/d_model), projections N(0, 0.02^2); RMSNorm is scale-free, so the initial CE
stays near ln(vocab). Chunked loss lives in `LossMixin`; grad checkpointing recomputes in
the backward and is skipped under `no_grad`.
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

from ..config import ModelConfig, expand_pattern
from . import actstore, embed, fused, hbit, loops, lowbit_mm, scan
from .block import Block, RMSNorm
from .delta import DeltaExperts, load_balance_loss
from .format_head import FormatHead
from .loops import LoopGates
from .loss import LOSS_CHUNK
from .model_loss import LossMixin

__all__ = ["DormouseModel"]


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
        self.loop_passes = int(config.loop_passes)
        #: Set when the full-loop segment stored four-bit activations; the counter
        #: is a python side effect a CUDA graph replay cannot run, so GraphStep reads this.
        self.fp4_store_used = False
        self.loop_start = round(config.loop_start_frac * config.layers)
        self.loop_end = max(self.loop_start + 1, round(config.loop_end_frac * config.layers))
        self.loop_start = min(self.loop_start, config.layers - 1)
        self.loop_end = min(self.loop_end, config.layers)
        self.loop_gates: LoopGates | None = None

        if self.loop_passes > 1:
            if not (0.0 <= config.loop_start_frac < config.loop_end_frac <= 1.0):
                raise LoudError(
                    f"loop window [{config.loop_start_frac}, {config.loop_end_frac}] "
                    "is empty or outside the stack",
                    "set loop_start_frac < loop_end_frac, both in [0, 1]",
                )
            self.loop_gates = LoopGates(config.d_model, self.loop_passes)
            self.loop_gates.set_exposure(float(config.loop_bias_end))
        self._aux: list[tuple[torch.Tensor, float]] = []
        #: Running max |state| measured on eval forwards; 0 until the first eval pass.
        self.state_absmax = 0.0
        self.experts = (
            DeltaExperts(config.d_model, config.delta_experts, config.delta_rank, config.delta_topk)
            if config.delta_experts
            else None
        )
        kinds = expand_pattern(config.attn_pattern, config.layers)
        #: Cross-entropy chunk. A deeper loop holds more checkpoints alive, so the
        #: logits transient has to be tunable without editing the constant.
        self.loss_chunk = int(os.environ.get("DORMOUSE_LOSS_CHUNK", LOSS_CHUNK))
        #: The first block carries about half the quantisation damage, so it is
        #: built at four bits while the rest stay ternary. The choice has to be
        #: made at construction; a ternarised module is not a Linear.
        wide = replace(config, weight_qat="int4_native") if config.hi_precision_blocks else config
        self.blocks = nn.ModuleList(
            Block(wide if index < config.hi_precision_blocks else config, kind)
            for index, kind in enumerate(kinds)
        )
        if config.hbit_bits:
            #: BitNet v2 applies the rotation and INT4 read only to the attention
            #: writer and the FFN down projection; the rest keeps bf16 activations.
            hbit.apply_to_blocks(self.blocks, config.hbit_bits)
        #: Per-block kinds and the loop-end sentinel are properties below:
        #: `loop_passes` mutates after build and blocks may be swapped.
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

    @property
    def _loop_end_at(self) -> int:
        """Last loop-window index while passes>1, else -1 (dynamic: passes mutate)."""
        return self.loop_end - 1 if self.loop_passes > 1 else -1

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
    ) -> torch.Tensor:
        """`x [batch, seq]` token ids -> `logits [batch, seq, vocab]`."""
        return cast(torch.Tensor, self.head(self._hidden(x, counters)))

    def _update_balances(self) -> None:
        """Refresh routed-FFN balance biases once per forward (never inside a block)."""
        for block in self.blocks:
            update = getattr(block.mlp, "update_balance", None)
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
                cfg.moe_experts,
                "moe",
                "moe_route",
                "a routed FFN must report the token-expert pairs it dispatched; zero "
                "would mean the experts were built and never read",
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
        *,
        ckpt: bool = True,
    ) -> torch.Tensor:
        """One block call, checkpointed when the stack asks."""
        use_ckpt = ckpt and self.grad_checkpoint and torch.is_grad_enabled()
        if use_ckpt and counters is not None:
            counters.count("ckpt_blocks")
        if use_ckpt:
            outcome: Any = checkpoint(block, h, counters, use_reentrant=False)
        else:
            outcome = block(h, counters)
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
        state: list[torch.Tensor | None] | None = None,
        state_out: list[torch.Tensor | None] | None = None,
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
        self._aux = []
        self._update_balances()
        if counters is not None:
            self._arm_counters(counters)
        h = cast(torch.Tensor, self.embed(x))
        if self._full_loop_requested() and torch.is_grad_enabled():
            self._require_full_loop(state)
            h = self._full_loop(h, counters, mode=self._store_mode())
            return self._merge_docs(self._tail(h), batch, docs)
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
            return self._merge_docs(self._tail(h), batch, docs)
        for index, block in enumerate(self.blocks):
            if state is not None or state_out is not None:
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
            h = self._call_block(block, h, counters)
            if index == self._loop_end_at:
                if self.config.loop_scan:
                    #: The scan reads a window that tiles exactly; a shorter one has
                    #: no defined slice plan, so it is named rather than guessed.
                    raise LoudError(
                        f"loop_scan reads {self.config.seq_len}-token windows, this one is "
                        f"{h.shape[1]}",
                        "feed a whole window, or set loop_scan = false for short inputs",
                    )
                h = loops.run_loop(self, h, counters, on_pass)
        return self._merge_docs(self._tail(h), batch, docs)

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
            for block in window:
                out = self._call_block(block, out, counted, ckpt=False)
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

    def _tail(self, h: torch.Tensor) -> torch.Tensor:
        """The tail: delta experts, then the final norm the head reads.

        Shared by the loop and scan paths; the scan once returned its merged
        stream straight to the head, silently dropping both corrections.
        """
        if self.experts is not None:
            correction, probabilities, _ = self.experts(h)
            #: One fused pass: the correction is added and the sum normalised from the
            #: same registers, so the post-add stream is never a second full write.
            _, h = fused.residual_norm(h, correction, self.norm.weight, self.norm.eps)
            self._aux.append((load_balance_loss(probabilities), self.config.delta_balance))
            return h
        return cast(torch.Tensor, self.norm(h))
