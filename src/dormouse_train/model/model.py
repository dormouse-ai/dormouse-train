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
from .byte_patch import EOS, N_TABLE, BytePatcher
from .delta import DeltaExperts, load_balance_loss
from .format_head import FormatHead
from .loops import AttnResLoop, LoopGates
from .loss import LOSS_CHUNK, chunked_loss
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
        self.attnres_loop: AttnResLoop | None = None
        #: Per-pass normalised hiddens of the last attnres forward, and their
        #: detached CEs from the last loss call (trainer reads at boundaries).
        self._pass_hiddens: list[torch.Tensor] = []
        self._pass_ce: list[torch.Tensor] = []
        #: Device-side gate telemetry accumulators; read once per eval boundary.
        self._gamma_sum: torch.Tensor | None = None
        self._gamma_absmax: torch.Tensor | None = None
        self._gamma_elems = 0

        if self.loop_passes > 1 and not config.attnres:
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
        if config.byte_patcher:
            #: The byte patcher owns its 257-row byte table; there is no token table.
            self.embed = None  # type: ignore[assignment]
            self.head = None  # type: ignore[assignment]
        elif config.embed_rank:
            self.embed = embed.FactoredEmbedding(config.vocab, config.embed_rank, config.d_model)
            self.head = embed.FactoredHead(self.embed)
        else:
            self.embed = nn.Embedding(config.vocab, config.d_model)
            nn.init.normal_(self.embed.weight, std=1.0 / math.sqrt(config.d_model))
            self.head = nn.Linear(config.d_model, config.vocab, bias=False)
            self.head.weight = self.embed.weight
        if config.format_rank:
            assert self.head is not None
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
        if config.attnres:
            #: Built last so the gate's small-random draw cannot shift the
            #: backbone's init draws from the plain twin at the same seed.
            #: The full gate set exists even at loop_passes=1 (unused there),
            #: so a P1 twin loads a P3 state dict strictly.
            self.attnres_loop = AttnResLoop(
                config.d_model,
                self.loop_end - self.loop_start,
                config.layers - self.loop_end,
                anchor=config.loop_anchor,
            )
        #: Byte patcher built last so trunk init draws match the token twin.
        self.byte_patcher: BytePatcher | None = (
            BytePatcher(
                d_l=256,
                d_model=config.d_model,
                max_patch_len=config.patcher_max_patch_len,
            )
            if config.byte_patcher
            else None
        )
        self._patcher_target_T = float(config.patcher_target_T)
        self._last_patcher_stats: dict[str, Any] | None = None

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
        if self.config.byte_patcher:
            raise LoudError(
                "a byte_patcher model has no token forward: score raw byte windows via loss()",
                "set model.byte_patcher=false for token logits, or use byte_eval_batch",
            )
        assert self.head is not None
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
        if cfg.attnres:
            #: Materialise the zero: KDA state resets every pass, so the scan
            #: carry must stay 0. Counted, not enabled: enable() would require
            #: >0 at counters.check(), which a correct attnres run never reaches.
            counters.count("scan_carry", 0)
        if cfg.attnres and self.loop_passes > 1:
            counters.enable(
                "attnres_msg",
                counter="attnres_msg",
                why="every gated message application in passes >= 2 must report",
            )
            for index in range(self.loop_passes - 1):
                counters.enable(
                    f"attnres_pass_ce_{index + 1}",
                    counter=f"attnres_pass_ce_{index + 1}",
                    why=f"per-pass CE for pass {index + 1} must be scored every loss call",
                )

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
        assert self.embed is not None
        h = cast(torch.Tensor, self.embed(x))
        return self._hidden_embedded(
            h,
            counters,
            batch=batch,
            docs=docs,
            on_pass=on_pass,
            state=state,
            state_out=state_out,
        )

    def _hidden_embedded(
        self,
        h: torch.Tensor,
        counters: Counters | None = None,
        *,
        batch: int,
        docs: int,
        on_pass: Callable[[int, torch.Tensor], None] | None = None,
        state: list[torch.Tensor | None] | None = None,
        state_out: list[torch.Tensor | None] | None = None,
    ) -> torch.Tensor:
        """The stack from already-embedded states `h [batch*docs, seq, d_model]`."""
        self._aux = []
        self._update_balances()
        if counters is not None:
            self._arm_counters(counters)
        if self.config.attnres:
            if state is not None or state_out is not None:
                raise LoudError(
                    "attnres cannot run sleep chunks: KDA state does not cross chunks here",
                    "set sleep_chunks=0, or turn attnres off",
                )
            return self._merge_docs(self._hidden_attnres(h, counters), batch, docs)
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

    def _pass_ce_weights(self) -> tuple[float, ...]:
        """Per-pass CE weights: config override, else 0.5 per earlier pass, 1.0 last."""
        weights = self.config.loop_pass_ce_weights
        if weights:
            return tuple(float(weight) for weight in weights)
        passes = max(1, self.loop_passes)
        return (0.5,) * (passes - 1) + (1.0,)

    def loss(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        *,
        mask: torch.Tensor | None = None,
        chunk: int | None = None,
        counters: Counters | None = None,
    ) -> torch.Tensor:
        """AttnRes arms score every pass through coda+head; others defer to LossMixin.

        `_hidden` has no targets, so the per-pass CEs are formed here from
        the stored pass hiddens and appended to `_aux` as raw (ce, weight)
        pairs. The training value is their normalised mean over all passes,
        final pass included; eval returns the final CE only. At init
        `gamma == 0`, so passes 2..P recompute pass 1 exactly and their CEs
        start equal to the final CE, making the normalised value that CE.
        """
        if self.config.byte_patcher:
            return self.byte_loss(x, counters=counters)
        if not self.config.attnres or int(self.config.sleep_chunks) > 1:
            return super().loss(x, y, mask=mask, chunk=chunk, counters=counters)
        chunk = self.loss_chunk if chunk is None else chunk
        weights = self._target_weights(mask)
        hidden = self._hidden(x, counters).reshape(-1, self.config.d_model)
        value = chunked_loss(
            self.head, hidden, y.reshape(-1), weights=weights, chunk=chunk, counters=counters
        )
        pass_weights = self._pass_ce_weights()
        self._pass_ce = []
        #: Aux from the forward itself (e.g. delta balance); pass CEs append below.
        forward_aux = list(self._aux)
        pass_ces: list[torch.Tensor] = []
        for index, pass_hidden in enumerate(self._pass_hiddens[:-1]):
            ce = chunked_loss(
                self.head,
                pass_hidden.reshape(-1, self.config.d_model),
                y.reshape(-1),
                weights=weights,
                chunk=chunk,
                counters=counters,
            )
            pass_ces.append(ce)
            self._pass_ce.append(ce.detach())
            if counters is not None:
                counters.count(f"attnres_pass_ce_{index + 1}")
            self._aux.append((ce, pass_weights[index]))
        if not self.training:
            return value
        #: Normalised per-pass mean, final weight included: at init this is
        #: exactly the final CE (the old plain sum reported 2x it at P3).
        weighted = pass_weights[-1] * value + sum(
            weight * ce for weight, ce in zip(pass_weights[:-1], pass_ces, strict=True)
        )
        value = weighted / sum(pass_weights)
        for aux, coefficient in forward_aux:
            value = value + coefficient * aux
        return value

    def set_patcher_target_T(self, target_T: float) -> None:
        """Curriculum hook: the trainer sets this step's target mean patch length."""
        self._patcher_target_T = float(target_T)

    @staticmethod
    def _patcher_stats(spans: list[list[tuple[int, int]]], target_T: float) -> dict[str, Any]:
        """Patch-length histogram and calibration numbers for the journal."""
        lengths = [end - start for row in spans for start, end in row]
        total = sum(lengths)
        hist: dict[str, int] = {}
        for length in lengths:
            key = str(length)
            hist[key] = hist.get(key, 0) + 1
        return {
            "target_T": round(float(target_T), 4),
            "mean_T": round(total / max(1, len(lengths)), 4),
            "patches": len(lengths),
            "bytes": total,
            "min_len": min(lengths, default=0),
            "max_len": max(lengths, default=0),
            "distinct_lengths": len(hist),
            "histogram": hist,
        }

    def _byte_forward(
        self,
        ids: torch.Tensor,
        target_T: float,
        counters: Counters | None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        list[list[tuple[int, int]]],
    ]:
        """Raw bytes -> encoder -> patches -> trunk -> next-patch decoder CE terms."""
        patcher = self.byte_patcher
        if patcher is None:
            raise LoudError("byte_patcher is off", "set model.byte_patcher = true")
        if ids.dim() != 2:
            raise LoudError(
                f"byte window must be [batch, bytes], got {tuple(ids.shape)}",
                "pass a 2-D byte tensor",
            )
        batch, width = ids.shape
        h = patcher.encode(ids)
        if counters is not None:
            counters.count("patcher_enc_fwd", int(ids.numel()))
            if h.requires_grad:
                h.register_hook(  # type: ignore[no-untyped-call]
                    lambda grad: counters.count("patcher_enc_bwd", int(grad.numel()))
                )
        b_logits = patcher.boundary_logits(h)
        if counters is not None:
            counters.count("patcher_boundary_fwd", int(b_logits.numel()))
            if b_logits.requires_grad:
                b_logits.register_hook(  # type: ignore[no-untyped-call]
                    lambda grad: counters.count("patcher_boundary_bwd", int(grad.numel()))
                )
        cut_probs = torch.sigmoid(b_logits.detach().float())
        limit = int(self.config.seq_len)
        #: Rate quantile plus max-length forced cuts can land below target_T; rescale
        #: the threshold until the actual mean patch length is within 5% of target.
        effective_T = float(target_T)
        spans = patcher.make_patches(ids, cut_probs, target_T=effective_T)
        for _ in range(3):
            if any(len(row) > limit for row in spans):
                #: ponytail: cap patches at the trunk window; overflow bytes stay unscored.
                spans = [row[:limit] for row in spans]
            lengths = [end - start for row in spans for start, end in row]
            mean_T = sum(lengths) / max(1, len(lengths))
            if abs(mean_T / target_T - 1.0) <= 0.05:
                break
            effective_T = max(1.05, effective_T * target_T / max(mean_T, 1e-6))
            spans = patcher.make_patches(ids, cut_probs, target_T=effective_T)
        if any(len(row) > limit for row in spans):
            spans = [row[:limit] for row in spans]
        b_targets = patcher.boundary_targets(h, target_T, ids=ids)
        b_loss = torch.nn.functional.binary_cross_entropy_with_logits(
            b_logits.float(), b_targets.float()
        )
        z, _flat = patcher.pool_embeddings(
            h, spans, first_byte_only=bool(self.config.patcher_first_byte_only)
        )
        counts = [len(row_spans) for row_spans in spans]
        max_m = max(counts, default=0)
        chunk = int(self.config.kda_chunk)
        padded = ((max(1, max_m) + chunk - 1) // chunk) * chunk
        rows_z: list[torch.Tensor] = []
        offset = 0
        for count in counts:
            piece = z[offset : offset + count]
            offset += count
            rows_z.append(torch.nn.functional.pad(piece, (0, 0, 0, padded - count)))
        z_batched = torch.stack(rows_z, dim=0)
        if counters is not None and z_batched.requires_grad:
            z_batched.register_hook(  # type: ignore[no-untyped-call]
                lambda grad: counters.count("patcher_trunk_bwd", int(grad.numel()))
            )
        u = self._hidden_embedded(z_batched, counters, batch=batch, docs=1)
        if counters is not None:
            counters.count("patcher_trunk_fwd", int(batch * max_m))
        nxt_targets, nxt_mask, meta = patcher.next_patch_targets(ids, spans)
        nxt_targets = nxt_targets.to(ids.device)
        nxt_mask = nxt_mask.to(ids.device)
        d_model = int(self.config.d_model)
        u_flat = u.reshape(batch * padded, d_model)
        indices = [0 if slot == 0 else 1 + row * padded + (slot - 1) for row, slot in meta]
        index_t = torch.tensor(indices, dtype=torch.long, device=ids.device)
        u_ext = torch.cat([patcher.u0.unsqueeze(0), u_flat], dim=0)
        u_cond = u_ext[index_t]
        logits = patcher.decode(u_cond, nxt_targets, mask=nxt_mask)
        if counters is not None:
            counters.count("patcher_decoder_fwd", int(nxt_targets.numel()))
            if logits.requires_grad:
                logits.register_hook(  # type: ignore[no-untyped-call]
                    lambda grad: counters.count("patcher_decoder_bwd", int(grad.numel()))
                )
        ce = torch.nn.functional.cross_entropy(
            logits.reshape(-1, N_TABLE),
            nxt_targets.reshape(-1).clamp(min=0, max=EOS),
            reduction="none",
        ).reshape(nxt_targets.shape)
        real_mask = nxt_mask & (nxt_targets <= 255)
        eos_mask = nxt_mask & (nxt_targets == EOS)
        nats_real = (ce * real_mask.to(ce.dtype)).sum()
        scored_real = real_mask.sum().clamp_min(1)
        eos_ce = (ce * eos_mask.to(ce.dtype)).sum() / eos_mask.sum().clamp_min(1)
        local_loss = patcher.local_lm_loss(h, ids)
        if counters is not None:
            counters.count("patched_bytes", int(ids.numel()))
            n_patches = max(1, sum(counts))
            mean_T = batch * width / n_patches
            counters.count("mean_T", round(mean_T * 1000))
        return nats_real, scored_real, eos_ce, b_loss, local_loss, spans

    def byte_loss(
        self,
        ids: torch.Tensor,
        *,
        target_T: float | None = None,
        counters: Counters | None = None,
    ) -> torch.Tensor:
        """Composite training loss: real-byte CE + EOS aux + boundary BCE + local LM."""
        target = self._patcher_target_T if target_T is None else float(target_T)
        nats_real, scored, eos_ce, b_loss, local_loss, spans = self._byte_forward(
            ids, target, counters
        )
        self._last_patcher_stats = self._patcher_stats(spans, target)
        return nats_real / scored + eos_ce + b_loss + local_loss

    def byte_eval_batch(
        self,
        ids: torch.Tensor,
        *,
        target_T: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Held-out real-byte CE nats, scored byte count and patch stats."""
        target = self._patcher_target_T if target_T is None else float(target_T)
        nats_real, scored, _eos, _b, _local, spans = self._byte_forward(ids, target, None)
        return nats_real, scored, self._patcher_stats(spans, target)

    def _accum_gamma(self, gamma: torch.Tensor | None) -> None:
        """Device-side `sum|gamma|`/`max|gamma|` accumulation (no host read)."""
        if gamma is None:
            return
        assert self._gamma_sum is not None and self._gamma_absmax is not None
        #: Detached: telemetry must not pin the gate graph (every site's
        #: fp32 pair/z activations) alive for the rest of the forward.
        flat = gamma.detach().abs()
        self._gamma_sum = self._gamma_sum + flat.sum()
        self._gamma_absmax = torch.maximum(self._gamma_absmax, flat.max())
        self._gamma_elems += int(flat.numel())

    def _call_parts(
        self, block: nn.Module, stream: torch.Tensor, counters: Counters | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """`Block.run_parts` with the stack's checkpointing (state0 always None)."""
        run_parts = cast(Callable[..., Any], block.run_parts)
        if self.grad_checkpoint and torch.is_grad_enabled():
            if counters is not None:
                counters.count("ckpt_blocks")
            outcome = checkpoint(run_parts, stream, counters, None, use_reentrant=False)
        else:
            outcome = run_parts(stream, counters, None)
        return cast(tuple[torch.Tensor, torch.Tensor, torch.Tensor | None], outcome)

    def _attnres_block(
        self,
        block: nn.Module,
        *,
        attnres_layer: int,
        loop_layer: int | None,
        base: list[torch.Tensor],
        running: torch.Tensor,
        prev_sums: list[torch.Tensor] | None,
        x0: torch.Tensor,
        counters: Counters | None,
    ) -> torch.Tensor:
        """One loop/coda block under AttnRes: depth read, gated message, writes.

        `running` is this block-group's sum of sublayer writes so far this
        pass; the returns add this block's two writes to it, in order.
        KDA state is always fresh (`state0=None`): a pass re-reads the same
        tokens from the prelude output, and carrying the gist across passes
        would break the init identity.
        """
        loop = self.attnres_loop
        assert loop is not None
        attn_write = cast(Callable[..., Any], block.attn_write)
        mlp_write = cast(Callable[..., Any], block.mlp_write)
        checkpointed = self.grad_checkpoint and torch.is_grad_enabled()

        def read_stream(sublayer: int, current: torch.Tensor) -> torch.Tensor:
            """Depth read (+ gated message), checkpointed segment when training.

            Counters and gamma telemetry happen here, outside the segment,
            so a checkpoint replay recomputes tensors without re-counting.
            """
            if checkpointed:
                if loop_layer is not None and prev_sums is not None and counters is not None:
                    counters.count("attnres_msg")
                zeros = torch.zeros_like(current)
                prev0 = prev_sums[0] if prev_sums else zeros
                prev1 = prev_sums[1] if prev_sums and len(prev_sums) > 1 else zeros
                outcome = checkpoint(
                    loop.read_segment,
                    attnres_layer,
                    -1 if loop_layer is None else loop_layer,
                    sublayer,
                    1 if prev_sums is not None else 0,
                    current,
                    x0,
                    prev0,
                    prev1,
                    *base,
                    use_reentrant=False,
                )
                stream, gamma = outcome
                if loop_layer is not None and prev_sums is not None:
                    self._accum_gamma(gamma)
                return stream
            stream = loop.depth_input(attnres_layer, sublayer, [*base, current])
            if loop_layer is not None:
                stream, gated_gamma = loop.gated_input(
                    loop_layer, sublayer, stream, prev_sums, x0, counters
                )
                self._accum_gamma(gated_gamma)
            return stream

        gated: list[torch.Tensor] = []
        for sublayer in (0, 1):
            stream = read_stream(sublayer, running)
            gated.append(stream)
            if sublayer == 0:
                if checkpointed:
                    if counters is not None:
                        counters.count("ckpt_blocks")
                    outcome = checkpoint(attn_write, stream, counters, None, use_reentrant=False)
                    attn_out = cast(tuple[torch.Tensor, torch.Tensor | None], outcome)[0]
                else:
                    attn_out = cast(
                        tuple[torch.Tensor, torch.Tensor | None], attn_write(stream, counters, None)
                    )[0]
                #: The hi-precision block's attn write is fp32; the plain path
                #: casts it via residual_norm's cast-like, the tap must too.
                running = running + attn_out.to(running.dtype)
        if checkpointed:
            if counters is not None:
                counters.count("ckpt_blocks")
            mlp_out = cast(
                torch.Tensor, checkpoint(mlp_write, gated[1], counters, use_reentrant=False)
            )
        else:
            mlp_out = cast(torch.Tensor, mlp_write(gated[1], counters))
        return running + mlp_out.to(running.dtype)

    def _hidden_attnres(self, embed_out: torch.Tensor, counters: Counters | None) -> torch.Tensor:
        """Prelude once, loop group P times from the prelude anchor, coda per pass.

        Block sums: `v0` embedding, `v1` prelude writes (also the anchor
        `x0`, reused every pass), `v2[t]`/`v3[t]` per-pass loop-half sums,
        `v4` coda writes. The coda runs after every pass so each pass has a
        normalised hidden for its CE; the last pass's hidden is the output.
        At init (`gamma == 0`) every pass recomputes pass 1 bitwise.
        """
        loop = self.attnres_loop
        assert loop is not None
        passes = max(1, self.loop_passes)
        blocks = list(self.blocks)
        prelude = blocks[: self.loop_start]
        loop_blocks = blocks[self.loop_start : self.loop_end]
        coda = blocks[self.loop_end :]
        half = (len(loop_blocks) + 1) // 2
        v0 = embed_out
        stream = v0
        v1 = torch.zeros_like(v0)
        for block in prelude:
            attn_out, mlp_out, _ = self._call_parts(block, stream, counters)
            stream = stream + attn_out.to(stream.dtype)
            stream = stream + mlp_out.to(stream.dtype)
            v1 = v1 + attn_out.to(v1.dtype)
            v1 = v1 + mlp_out.to(v1.dtype)
        x0 = v1
        self._gamma_sum = v0.new_zeros((), dtype=torch.float32)
        self._gamma_absmax = v0.new_zeros((), dtype=torch.float32)
        self._gamma_elems = 0
        self._pass_hiddens = []
        prev_sums: list[torch.Tensor] | None = None
        hidden = v0
        for pass_index in range(passes):
            running2 = torch.zeros_like(v0)
            for offset, block in enumerate(loop_blocks[:half]):
                running2 = self._attnres_block(
                    block,
                    attnres_layer=offset,
                    loop_layer=offset,
                    base=[v0, v1],
                    running=running2,
                    prev_sums=prev_sums,
                    x0=x0,
                    counters=counters,
                )
            running3 = torch.zeros_like(v0)
            for offset, block in enumerate(loop_blocks[half:]):
                running3 = self._attnres_block(
                    block,
                    attnres_layer=half + offset,
                    loop_layer=half + offset,
                    base=[v0, v1, running2],
                    running=running3,
                    prev_sums=prev_sums,
                    x0=x0,
                    counters=counters,
                )
            running4 = torch.zeros_like(v0)
            for offset, block in enumerate(coda):
                running4 = self._attnres_block(
                    block,
                    attnres_layer=len(loop_blocks) + offset,
                    loop_layer=None,
                    base=[v0, v1, running2, running3],
                    running=running4,
                    prev_sums=None,
                    x0=x0,
                    counters=counters,
                )
            final = loop.final_input([v0, v1, running2, running3, running4])
            hidden = self._tail(final)
            self._pass_hiddens.append(hidden)
            if pass_index > 0 and counters is not None:
                counters.count("loop_fwd")
            prev_sums = [running2, running3]
        return hidden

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
                (cfg.attnres, "attnres (its readers are outside the segment)"),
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
