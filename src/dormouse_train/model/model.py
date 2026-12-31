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
from .step_jepa import StepJepaHead
from .token_merge import MergeState, TokenMerge
from .vision import Projector
from .vision_encoder import VisionEncoder

__all__ = ["DormouseModel", "Projector"]


class DormouseModel(LossMixin, nn.Module):
    """Decoder-only stack over `config.layers` dense GQA blocks."""

    def __init__(self, config: ModelConfig, *, grad_checkpoint: bool = False) -> None:
        """Build the token table, the blocks, the final norm and the tied head."""
        super().__init__()
        self.config = config
        self.grad_checkpoint = grad_checkpoint
        #: The low-bit arithmetic is a process global that the projection reads, and only
        #: the trainer used to set it. Every other construction, evaluation included, then
        #: ran the dense branch: `dorm eval` reported one point zero six bits per byte for
        #: a checkpoint whose own journal said zero point nine seven, a fifth of a nat
        #: apart, because one path quantised the activations and the other did not. Setting
        #: it here makes a model mean the same function wherever it is built.
        lowbit_mm.set_mode(config.lowbit_mode)
        lowbit_mm.set_backward(config.lowbit_backward)
        #: Built, not read from the config at loss time: the journal prints `mtp_tokens`
        #: from here, so a parsed-but-ignored flag shows up as a zero in the run record.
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
        #: One over-relaxation scalar per extra pass, initialised at `loop_omega`. The
        #: parameter is absent at zero so every older checkpoint keeps its state dict.
        self.loop_omega: nn.Parameter | None = None
        if config.loop_omega > 0.0:
            self.loop_omega = nn.Parameter(
                torch.full((self.loop_passes - 1,), float(config.loop_omega)), requires_grad=True
            )
        #: One convex-damping logit per extra pass: lambda_p = sigmoid(theta_p) blends the
        #: pass output with the window's input, so the update is bounded by construction.
        self.loop_anchor: nn.Parameter | None = None
        if config.loop_anchor > 0.0:
            theta = math.log(config.loop_anchor / (1.0 - config.loop_anchor))
            self.loop_anchor = nn.Parameter(
                torch.full((self.loop_passes - 1,), theta), requires_grad=True
            )
        self.tape = (
            tape.Tape(config.tape_cells, config.d_model, address_mode=config.tape_address_mode)
            if config.tape_cells
            else None
        )
        self.tape_read_mode = config.tape_read_mode
        self.tape_address_mode = config.tape_address_mode
        #: One scale per extra pass. It exists only for the learned arm, so the additive
        #: and fixed arms keep their old state dicts and optimizer parameter counts.
        self.tape_alpha: nn.Parameter | None = None
        if self.tape is not None and config.tape_read_mode == "learned":
            self.tape_alpha = nn.Parameter(
                torch.full(
                    (self.loop_passes - 1,), float(config.tape_read_alpha), requires_grad=True
                )
            )
        #: The lag-one scratchpad: pass t reads what pass t-1 wrote. No parameters; the
        #: cells are per-token tensors that live only for one forward.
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
        #: The tokens each pass state read, in per-document positions; None is the whole
        #: window. A scan pass reads one slice, and its loss must score that slice only.
        self.pass_spans: list[tuple[int, int] | None] = []
        #: Reads the loop's trajectory; only built when the config asks for it.
        self.pass_attention = loops.PassAttention(config.d_model) if config.pass_attention else None
        #: One function per pass, or None when the loop is the same map every time. Built
        #: before the blocks and without touching the global RNG, so two arms with the
        #: same seed have identical weights and identical logits at step 0.
        self.pass_signals = (
            PassSignals(
                config.d_model,
                self.loop_passes,
                config.loop_pass_signal,
                config.loop_pass_rank,
            )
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
            DeltaExperts(
                config.d_model,
                config.delta_experts,
                config.delta_rank,
                config.delta_topk,
                weight_qat=config.weight_qat,
                factor_bits=config.factor_bits,
            )
            if config.delta_experts
            else None
        )
        self._mor_inputs: list[torch.Tensor] = []
        self.last_recursion_count: torch.Tensor | None = None
        self.vision_tokens = int(config.vision_tokens)
        self.projector: Projector | None = None
        self.vision_encoder: VisionEncoder | None = None
        if config.vision_encoder:
            if config.vision or config.vision_tokens:
                raise LoudError(
                    "the native vision encoder and the placeholder projector do not combine",
                    "run one vision interface: vision_encoder, or vision + vision_tokens",
                )
            if not 0 <= config.vision_marker < config.vocab:
                raise LoudError(
                    f"vision_encoder needs a <|image|> marker id in [0, vocab), "
                    f"got vision_marker={config.vision_marker} with vocab={config.vocab}",
                    "set model.vision_marker (production 64k plan: 65526)",
                )
            try:
                self.vision_encoder = VisionEncoder(
                    config.d_model,
                    image_size=config.vision_image_size,
                    patch=config.vision_patch,
                    encoder_dim=config.vision_encoder_dim,
                    layers=config.vision_encoder_layers,
                )
            except ValueError as error:
                raise LoudError(str(error), "fix the model.vision_* geometry") from error
        elif config.vision:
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
        elif config.vision_marker != -1:
            raise LoudError(
                f"vision_marker={config.vision_marker} with vision_encoder off",
                "set vision_encoder=true to use a marker, or vision_marker=-1",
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
        #: A cost-penalised loss needs its gates to exist before the first forward; the
        #: beta=-1 sentinel keeps the mechanism out of every older checkpoint.
        self.selfcost: SelfCost | None = (
            SelfCost(config, kinds, list(self.blocks)) if config.self_cost >= 0.0 else None
        )
        if config.hbit_bits:
            #: BitNet v2 applies the rotation and INT4 read only to the attention writer
            #: and the FFN down projection; the rest of the stack keeps bf16 activations.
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
            #: The format correction wraps the tied head, so every path that scores
            #: through `model.head` carries it without a second call site. The base
            #: head keeps its share of the module tree out of the wrapper, so the
            #: checkpoint holds the shared table once.
            self.head = FormatHead(
                self.head,
                config.format_rank,
                config.d_model,
                config.format_vocab or config.vocab,
                (config.format_vocab or config.vocab) - config.vocab,
            )
        if self.mtp.mode == "separate" and self.mtp_tokens:
            #: Untied by definition: the fallback exists because forcing one logits
            #: distribution to serve every horizon cost next-token BPB. Each extra
            #: horizon pays one full-vocabulary GEMM and one matrix of parameters.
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
        #: The causal n-gram store reads before the final block. It is built last, after
        #: every shared parameter, so a control and a store arm with the same seed start
        #: with bit-identical weights everywhere the two models share a tensor.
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
            self.keystore = KeyStore(
                config.d_model,
                bits=config.keystore_bits,
                search=config.keystore_search,
                ivf_clusters=config.keystore_ivf_clusters,
                ivf_probes=config.keystore_ivf_probes,
            )
        #: The StepJEPA head is built last, after every shared parameter (the
        #: keystore's rule): a control and a JEPA arm with the same seed then
        #: start with bit-identical weights everywhere they share a tensor,
        #: and the `step_jepa_weight = 0` arm's state dict has no new keys.
        self.step_jepa: StepJepaHead | None = None
        self.last_step_jepa_loss: float | None = None
        self.last_step_jepa_pairs: int = 0
        self.last_step_jepa_parts: tuple[float, float, float, float] | None = None
        if config.step_jepa_weight > 0.0:
            refused = [
                name
                for name, on in (
                    ("patch_size > 1", config.patch_size > 1),
                    ("sleep_chunks > 1", config.sleep_chunks > 1),
                )
                if on
            ]
            if refused:
                raise LoudError(
                    f"step_jepa_weight={config.step_jepa_weight} cannot run with "
                    f"{', '.join(refused)}; the objective needs the whole turn "
                    "hidden stream in one forward",
                    "run the plain single-window path, or set step_jepa_weight = 0",
                )
            self.step_jepa = StepJepaHead(
                config.d_model,
                var_weight=config.step_jepa_var_weight,
                cov_weight=config.step_jepa_cov_weight,
                contrast_weight=config.step_jepa_contrast_weight,
            )

    def prepare_keystore(self, batch: int, tokens: int) -> None:
        """Preallocate the store's cells and diagnostics for one window.

        Called by the trainer after the model reaches its device, and by `GraphStep`
        before capture. The forward itself never allocates store state.
        """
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
        images: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """`x [batch, seq]` token ids → `logits [batch, seq, vocab]`."""
        return cast(
            torch.Tensor, self.head(self._hidden(x, counters, vision=vision, images=images))
        )

    def _hidden(
        self,
        x: torch.Tensor,
        counters: Counters | None = None,
        on_pass: Callable[[int, torch.Tensor], None] | None = None,
        vision: torch.Tensor | None = None,
        images: torch.Tensor | None = None,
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
        #: The routed bias moves once per model forward, from the previous forward's
        #: counts. Updating it inside the block would make a checkpoint recompute route
        #: differently and rebuild a different-shaped expert gather.
        for block in self.blocks:
            #: A mixture-of-depths block wraps a plain `Block` in `.block`, so reading
            #: `block.mlp` directly raised `AttributeError` on every routed stack. The
            #: unwrap keeps both shapes on one path.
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
        if self.selfcost is not None:
            self.selfcost.begin_forward()
        self.last_recursion_count = None
        self.last_cascade_entropy = None
        self.last_cascade_passes = None
        #: A bare forward must not accumulate pass states across calls; only `loss` wants them,
        #: and it keeps its own copy.
        if not torch.is_grad_enabled():
            self.pass_states = []
        self.tape_state = None
        self.scratch_state = None
        self.pass_spans = []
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
            if self.config.moe_experts:
                counters.enable(
                    "moe",
                    counter="moe_route",
                    why="a routed FFN must report the token-expert pairs it dispatched; "
                    "zero would mean the experts were built and never read",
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
            if self.scratch is not None:
                counters.enable(
                    "scratchpad",
                    counter="scratch_write",
                    why="every loop pass with a scratchpad must write a cell; zero writes "
                    "means the lag-one read never ran",
                )
            if self.tape is not None:
                counters.enable(
                    "tape",
                    counter="tape_write",
                    why="every pass with tape cells must write and read the bank",
                )
                if self.tape_address_mode == "content":
                    counters.enable(
                        "tape_content_reads",
                        counter="tape_content_reads",
                        why="content addressing must report its causal reads; zero "
                        "would mean the stream silently took the per-position path",
                    )
            if self.config.attn_parallax:
                counters.enable(
                    "parallax",
                    counter="parallax_fwd",
                    why="every switched layer must run the Parallax kernel, not plain GQA",
                )
            if self.projector is not None or self.vision_encoder is not None:
                counters.enable(
                    "vision",
                    counter="vision_tokens",
                    why="every placeholder must report the feature it projected",
                )
        #: `embedded` lets a caller hand in vectors instead of token ids, which is how the
        #: byte patcher's local encoder reaches the stack.
        h = x if embedded else cast(torch.Tensor, self.embed(x))
        if self.vision_encoder is not None:
            if embedded:
                raise LoudError(
                    "the vision encoder needs token ids to find its marker",
                    "run token-id input, or turn the byte patcher off",
                )
            h = loops.insert_vision_encoder(self, flat, h, images, counters)
        elif images is not None:
            raise LoudError(
                "images were passed to a model with no vision encoder",
                "set model.vision_encoder = true, or drop the images",
            )
        if self.projector is not None:
            h = loops.project_vision(self, h, vision, counters)
        elif vision is not None:
            raise LoudError(
                "vision features were passed to a text-only model",
                "set model.vision = true and model.vision_tokens > 0, or drop the features",
            )
        merge_state: MergeState | None = None
        if self.keystore is not None:
            #: The address is the causal 4-gram of the input embeddings, and the value is
            #: the next token's embedding: the pair the retrieval experiment measured.
            #: The store is window-local, so a packed window is still one document per row.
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
            #: The scan applies every block of the loop window to every slice, so the pass
            #: over the whole window below would be computed and discarded. It runs in eval
            #: too: keeping it training-only meant eval scored the output of a full first
            #: pass, a different function from the one training optimised. Blocks outside
            #: the window still run once on the whole stream, as they do for the loop.
            for block in self.blocks[: self.loop_start]:
                h = self._outer_block(block, h, counters)
            h = scan.scan(self, h, counters, on_pass)
            for block in self.blocks[self.loop_end :]:
                h = self._outer_block(block, h, counters)
            return self._merge_docs(self._finish(h, flat, counters, embedded), batch, docs)
        loop_input: torch.Tensor | None = None
        for index, block in enumerate(self.blocks):
            if self.keystore is not None and index == len(self.blocks) - 1:
                #: The store joins the residual stream before the final block, so that
                #: block and the head learn to read what the store retrieved. `read_all`
                #: is causal: cell j is readable at query i only when j < i.
                h = h + self.keystore.read_all(h, counters)
            if index == self.loop_start:
                #: The loop's input to the window, before its first traversal.
                loop_input = h
                #: Pass 0 reads the signal when the loop is on. A one-pass model is the
                #: no-loop baseline, and staying identical there keeps the 1-pass curve
                #: comparable across arms after training; the parity check is at 8 passes.
                if self.pass_signals is not None and self.loop_passes > 1:
                    h = self.pass_signals.add_index(h, 0)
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
            #: A cost gate below one half skips the call: the GEMMs are not run, so the
            #: saving is wall-clock and not a zero multiplier. Block 0 is the stem and has
            #: no gate, which keeps the empty stack out of reach.
            before = h
            run = True
            gated = self.selfcost is not None and index > 0
            gate: torch.Tensor | float = 1.0
            if self.selfcost is not None and gated:
                gate, run = self.selfcost.block_gate(index, h, counters)
            if run:
                if self.grad_checkpoint and torch.is_grad_enabled():
                    if counters is not None:
                        counters.count("ckpt_blocks")
                    #: Checkpointing must wrap the skip-free call, not replace it. Taking the
                    #: checkpoint branch first silently trained the residual block while the
                    #: config asked for the skip-free one.
                    if skip_free and isinstance(block, Block):
                        outcome = checkpoint(block.run_pure, h, counters, use_reentrant=False)[0]
                    else:
                        outcome = checkpoint(
                            block, h, counters, merge_positions, use_reentrant=False
                        )
                elif skip_free and isinstance(block, Block):
                    outcome = block.run_pure(h, counters)[0]
                else:
                    outcome = block(h, counters, merge_positions)
                if isinstance(block, MoDBlock):
                    stream, aux = cast(tuple[torch.Tensor, torch.Tensor], outcome)
                    stream_h = stream
                    self._aux.append((aux, self.mod_aux_coef))
                else:
                    stream_h = cast(torch.Tensor, outcome)
                h = stream_h if not gated else stream_h + (gate - 1.0) * (stream_h - before)
            if index + 1 == self.loop_end and self.loop_passes > 1:
                if self.pass_signals is not None:
                    #: The scale/shift or adapter sits on the pass output, as `film` is
                    #: specified: `h = (1+gamma) * B(h) + beta`, with B the pass's block
                    #: map. Zero at step 0, so this is the exact identity.
                    h = self.pass_signals.after(h, 0)
                if self.config.loop_scan:
                    #: The scan only reads a window that tiles its slices exactly, which
                    #: the branch above has already handled. A shorter window has no
                    #: defined slice plan, and scanning the output of the first pass is a
                    #: different function, so it is named rather than guessed.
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
                    #: The first traversal is pass 0 of the scratchpad's recurrence. It
                    #: writes its cell here, so the first extra pass can read it.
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
            if self.pass_signals is not None:
                #: The first traversal is pass 0, and it is inside this segment.
                out = self.pass_signals.add_index(out, 0)
            for block in window:
                if self.config.loop_no_skip and isinstance(block, Block):
                    out = block.run_pure(out, counted)[0]
                else:
                    out = cast(torch.Tensor, block(out, counted))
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
