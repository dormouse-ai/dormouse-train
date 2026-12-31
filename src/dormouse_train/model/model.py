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
from . import actstore, attnres_mix, embed, fused, hbit, loops, lowbit_mm, scan
from .block import Block, RMSNorm
from .delta import DeltaExperts, load_balance_loss
from .format_head import FormatHead
from .loops import AttnResLoop, LoopGates, UpLoop, parse_uploop_layers
from .loss import LOSS_CHUNK, chunked_loss
from .model_loss import LossMixin
from .msa2 import MSA2Attention
from .name_seed import seeded_init
from .ngram_ple import NgramPLE, ngram_keys, selected_layers
from .vision import INIT_STD as VISION_INIT_STD
from .vision import VisionConfig, VisionEncoder
from .vision import _Block as _VisionBlock

__all__ = ["DormouseModel"]


def _layer_selector(
    name: str, default: str = "", value: str = "", kinds: tuple[str, ...] = ()
) -> Callable[[int], bool] | None:
    """Parse a layer selector: all, comma indices, or kda/gqa kinds."""
    spec = os.environ.get(name, default).strip().lower() or value.strip().lower()
    if not spec or spec in ("none", "off"):
        return None
    if spec == "all":
        return lambda _index: True
    tokens = {part.strip() for part in spec.split(",") if part.strip()}
    selected_kinds = {kind for kind in ("kda", "gqa", "msa2") if kind in tokens and kinds}
    if selected_kinds:
        want = selected_kinds & set(kinds)
        return lambda index: str(index) in tokens or (index < len(kinds) and kinds[index] in want)
    return lambda index: str(index) in tokens


class DormouseModel(LossMixin, nn.Module):
    """Decoder-only stack over `config.layers` blocks in the config's pattern."""

    hbs_map: torch.Tensor

    def __init__(
        self,
        config: ModelConfig,
        *,
        grad_checkpoint: bool = False,
        init_seed: int = 0,
        paired_init: bool = False,
    ) -> None:
        """Build the token table, the blocks, the final norm and the tied head."""
        super().__init__()
        self.config = config
        if int(config.loop_passes) > 1 and config.moe_sg_top1:
            raise LoudError(
                "moe_sg_top1 with loop_passes > 1 is not supported: the pending router "
                "mean and Quantile Balancing margins keep only the last pass",
                "run loop_passes=1 for SG-Top1, or disable moe_sg_top1 for a looped model",
            )
        #: HBS static routing: current token id -> expert id; filled by the runner.
        if config.moe_hbs:
            self.register_buffer(
                "hbs_map", torch.zeros(config.vocab, dtype=torch.long), persistent=False
            )
        self._hbs_map_checked = False
        self._route_ids: torch.Tensor | None = None
        #: Set by loaders after `load_state_dict`/`warm_start` (path or hash);
        #: the prefix cache keys ownership by it. Plain attr: not in state dict.
        self.checkpoint_id: str | None = None
        self.grad_checkpoint = grad_checkpoint
        self._unckpt_attn = _layer_selector(
            "DORMOUSE_UNCKPT_ATTN",
            "",
            config.unckpt_attn,
            expand_pattern(config.attn_pattern, config.layers),
        )
        self._unckpt_mlp = _layer_selector(
            "DORMOUSE_UNCKPT_MLP",
            "",
            config.unckpt_mlp,
            expand_pattern(config.attn_pattern, config.layers),
        )
        #: The low-bit arithmetic is a process global the projections read. Setting
        #: it here makes a model mean the same function wherever it is built; a
        #: trainer-only set left eval on the dense branch, a fifth of a nat apart.
        lowbit_mm.set_mode(config.lowbit_mode)
        lowbit_mm.set_backward(config.lowbit_backward)
        #: Shape-selective fp4 backward (in*out >= 1.5M) targets the MoE lowbit slots;
        #: dense 650M keeps its existing shape-blind fp4 arm (measured slightly faster).
        default_min = 1_500_000 if config.moe_experts > 1 else 0
        lowbit_mm.set_min_bwd_elems(int(os.environ.get("DORMOUSE_FP4_MIN_BWD", str(default_min))))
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
            with seeded_init(init_seed, "loop_gates", enabled=paired_init):
                self.loop_gates = LoopGates(config.d_model, self.loop_passes)
            self.loop_gates.set_exposure(float(config.loop_bias_end))
        self._aux: list[tuple[torch.Tensor, float]] = []
        #: Running max |state| measured on eval forwards; 0 until the first eval pass.
        self.state_absmax = 0.0
        self.experts: DeltaExperts | None = None
        if config.delta_experts:
            with seeded_init(init_seed, "delta_experts", enabled=paired_init):
                self.experts = DeltaExperts(
                    config.d_model, config.delta_experts, config.delta_rank, config.delta_topk
                )
        kinds = expand_pattern(config.attn_pattern, config.layers)
        #: Default is everything checkpointed: selective uncheckpointing saved
        #: ~5.5 ms but cost +3.2 GiB peak, a bad trade for a 6-hour train.
        #: DORMOUSE_UNCKPT_ATTN / DORMOUSE_UNCKPT_MLP opt back in for sweeps
        #: (comma indices or "all").
        #: Cross-entropy chunk. A deeper loop holds more checkpoints alive, so the
        #: logits transient has to be tunable without editing the constant.
        self.loss_chunk = int(os.environ.get("DORMOUSE_LOSS_CHUNK", LOSS_CHUNK))
        #: The first block carries about half the quantisation damage, so it is
        #: built at four bits while the rest stay ternary. The choice has to be
        #: made at construction; a ternarised module is not a Linear.
        wide = (
            replace(config, weight_qat=config.hi_precision_qat)
            if config.hi_precision_blocks
            else config
        )
        blocks: list[Block] = []
        for index, kind in enumerate(kinds):
            name = f"blocks.{index}"
            block_config = wide if index < config.hi_precision_blocks else config
            with seeded_init(init_seed, name, enabled=paired_init):
                blocks.append(
                    Block(
                        block_config,
                        kind,
                        init_seed=init_seed,
                        init_name=name,
                        paired_init=paired_init,
                    )
                )
        self.blocks = nn.ModuleList(blocks)
        residuals: list[torch.Tensor | None] = [None] * config.layers
        self._msa2_residuals = residuals
        has_msa2 = "msa2" in kinds
        for index, block in enumerate(self.blocks):
            block._layer_index = index
            if has_msa2:
                block._residual_tap = residuals
            if isinstance(block.attn, MSA2Attention):
                block.attn.layer_index = index
                block.attn._set_residuals(residuals)
        if config.hbit_bits:
            #: BitNet v2 applies the rotation and INT4 read only to the attention
            #: writer and the FFN down projection; the rest keeps bf16 activations.
            hbit.apply_to_blocks(self.blocks, config.hbit_bits)
        #: Per-block kinds and the loop-end sentinel are properties below:
        #: `loop_passes` mutates after build and blocks may be swapped.
        self.norm = RMSNorm(config.d_model)
        self.embed: nn.Embedding | embed.FactoredEmbedding
        self.head: nn.Module
        with seeded_init(init_seed, "embed", enabled=paired_init):
            if config.embed_rank:
                self.embed = embed.FactoredEmbedding(
                    config.vocab, config.embed_rank, config.d_model
                )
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
            with seeded_init(init_seed, "format_head", enabled=paired_init):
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
            with seeded_init(init_seed, "attnres_loop", enabled=paired_init):
                self.attnres_loop = AttnResLoop(
                    config.d_model,
                    self.loop_end - self.loop_start,
                    config.layers - self.loop_end,
                    anchor=config.loop_anchor,
                )
        #: UpLoop layer-wise upcycling gates, env-controlled so the default build
        #: (R=1) keeps the pretrained state dict and function exactly unchanged.
        self.uploop: UpLoop | None = None
        uploop_repeats = int(os.environ.get("DORMOUSE_UPLOOP_R", "1") or "1")
        if uploop_repeats > 1:
            if not config.attnres:
                raise LoudError(
                    "UpLoop layer-wise repeats are wired through the attnres path",
                    "build the upcycled model with attnres=true",
                )
            if self.loop_passes > 1:
                raise LoudError(
                    f"UpLoop R={uploop_repeats} cannot combine with loop_passes={self.loop_passes}",
                    "use loop_passes=1 for layer-wise upcycling",
                )
            uploop_layers = parse_uploop_layers(
                config.layers, os.environ.get("DORMOUSE_UPLOOP_LAYERS", "middle")
            )
            if not uploop_layers:
                raise LoudError(
                    "UpLoop selected no layer to repeat",
                    "set DORMOUSE_UPLOOP_LAYERS=middle, all, lastN or a layer list",
                )
            self.uploop = UpLoop(
                config.d_model,
                config.layers,
                uploop_repeats,
                uploop_layers,
                gate_init=float(os.environ.get("DORMOUSE_UPLOOP_GATE_INIT", "0.3")),
            )
        #: Built last so its draws never shift the backbone's init stream; a
        #: paired_init run gives each layer its own name-keyed seed anyway.
        self.ngram_ple: nn.ModuleList | None = None
        self._ngram_ple_at: dict[int, int] = {}
        if config.ngram_ple:
            ple_layers = selected_layers(config.ngram_ple_layers, config.layers)
            if not ple_layers:
                raise LoudError(
                    f"ngram_ple_layers={config.ngram_ple_layers!r} selects no layer",
                    "use all or comma layer indices in [0, layers)",
                )
            ple_dim = config.ngram_ple_dim or config.d_model
            ple_modules: list[nn.Module] = []
            for index in ple_layers:
                with seeded_init(init_seed, f"blocks.{index}.ple", enabled=paired_init):
                    ple_modules.append(
                        NgramPLE(
                            config.d_model,
                            ple_dim,
                            config.ngram_ple_rows,
                            init_std=config.ngram_ple_init_std / math.sqrt(config.d_model),
                            trainable=not config.ngram_ple_frozen,
                        )
                    )
                self._ngram_ple_at[index] = len(ple_modules) - 1
            self.ngram_ple = nn.ModuleList(ple_modules)
        #: Native vision: built last so the text init stream is unchanged by the switch.
        self.vision: VisionEncoder | None = None
        self.vision_blocks: nn.ModuleList | None = None
        self.vision_proj: nn.Linear | None = None
        self.vision_tokens = 0
        if config.vision:
            vdim = int(config.vision_dim)
            if vdim < 1 or int(config.vision_layers) < 0:
                raise LoudError(
                    f"vision_dim={vdim}, vision_layers={config.vision_layers} are invalid",
                    "vision_dim must be > 0 and vision_layers >= 0",
                )
            with seeded_init(init_seed, "vision", enabled=paired_init):
                v_heads = math.gcd(vdim, max(1, config.n_heads))
                vconfig = VisionConfig(
                    image_size=int(config.vision_image_size),
                    patch_size=int(config.vision_patch),
                    d_model=vdim,
                    n_heads=v_heads,
                    layers=int(config.vision_layers),
                    d_ffn=4 * vdim,
                    vocab=config.vocab,
                    max_text_len=config.seq_len,
                    use_vision=True,
                )
                self.vision = VisionEncoder(vconfig)
                if config.vision_layers:
                    vblocks = nn.ModuleList(
                        _VisionBlock(vconfig) for _ in range(int(config.vision_layers))
                    )
                    for vblock in vblocks:
                        for module in vblock.modules():
                            if isinstance(module, nn.Linear):
                                nn.init.normal_(module.weight, std=VISION_INIT_STD)
                    self.vision_blocks = vblocks
                if vdim != config.d_model:
                    self.vision_proj = nn.Linear(vdim, config.d_model, bias=False)
                    nn.init.normal_(self.vision_proj.weight, std=VISION_INIT_STD)
            self.vision_tokens = self.vision.n_tokens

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
        *,
        images: torch.Tensor | None = None,
        text_valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """`x [batch, seq]` token ids -> `logits [batch, seq, vocab]`.

        With `images`, visual patch tokens are prepended and the output is
        `[batch, Nv + seq, vocab]`; without them the text-only path is unchanged.
        """
        hidden = self._hidden(x, counters, images=images, text_valid=text_valid)
        return cast(torch.Tensor, self.head(hidden))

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
                cfg.moe_experts and not cfg.ffn_wide_swiglu,
                "moe",
                "moe_route",
                "a routed FFN must report the token-expert pairs it dispatched; zero "
                "would mean the experts were built and never read",
            ),
            (
                cfg.vision,
                "vision",
                "vision_fwd",
                "every vision-enabled forward must encode its image batch; zero means "
                "the images were never passed",
            ),
            (
                self.uploop is not None,
                "uploop",
                "uploop_fwd",
                "UpLoop R>1: every extra local loop of a selected layer must report itself",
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
        if cfg.attnres and cfg.activation_store == "fp4" and self.grad_checkpoint:
            counters.enable(
                "activation_store",
                counter="fp4_act_store",
                why="every AttnRes block checkpoint stores its input as four-bit codes",
            )
        if cfg.ngram_ple:
            counters.enable(
                "ngram_ple_fwd",
                counter="ngram_ple_fwd",
                why="every enabled PLE layer must report its per-forward application",
            )

    def _ple_keys(self, x: torch.Tensor) -> torch.Tensor | None:
        """Hashed causal n-gram keys for the whole window, or None when PLE is off."""
        if self.ngram_ple is None:
            return None
        return ngram_keys(
            x, self.config.ngram_ple_n, self.config.ngram_ple_rows, pad_id=self.config.vocab
        )

    def _apply_ple(
        self,
        index: int,
        h: torch.Tensor,
        keys: torch.Tensor | None,
        counters: Counters | None,
    ) -> torch.Tensor:
        """Add layer `index`'s gated n-gram row to the post-block stream."""
        if self.ngram_ple is None:
            return h
        slot = self._ngram_ple_at.get(index)
        if slot is None:
            return h
        assert keys is not None, "ngram_ple requires token ids for its n-gram keys"
        if counters is not None:
            counters.count("ngram_ple_fwd")
        module = self.ngram_ple[slot]
        if self.grad_checkpoint and torch.is_grad_enabled():
            #: The block checkpoints sit around the blocks, not this read-out; without
            #: its own recompute the per-layer gate activations stay live (~1.2 GiB at
            #: 650M) for the whole backward.
            return cast(torch.Tensor, checkpoint(module, h, keys, use_reentrant=False))
        return cast(torch.Tensor, module(h, keys))

    def _encode_images(self, images: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """Pixels `[B, 3, R, R]` -> visual tokens `[B, Nv, d_model]` in `dtype`."""
        assert self.vision is not None
        visual = cast(torch.Tensor, self.vision(images))
        if self.vision_blocks is not None:
            bias = torch.zeros(
                visual.shape[0],
                1,
                visual.shape[1],
                visual.shape[1],
                dtype=visual.dtype,
                device=visual.device,
            )
            for vblock in self.vision_blocks:
                visual = cast(torch.Tensor, vblock(visual, bias))
        if self.vision_proj is not None:
            visual = cast(torch.Tensor, self.vision_proj(visual))
        return visual.to(dtype)

    def _vision_mask(
        self,
        n_vis: int,
        batch: int,
        n_text: int,
        text_valid: torch.Tensor | None,
        device: torch.device,
    ) -> torch.Tensor:
        """Additive `[B,1,Nv+Lt,Nv+Lt]` mask: 0 attend, -inf closed.

        Visual queries see every visual key (bidirectional) and no text key; text
        queries see every visual key plus causally earlier/equal valid text keys;
        padded text keys are closed while every text query keeps its diagonal open.
        """
        total = n_vis + n_text
        if text_valid is None:
            valid = torch.ones(batch, n_text, dtype=torch.bool, device=device)
        else:
            if tuple(text_valid.shape) != (batch, n_text):
                raise LoudError(
                    f"text_valid shape {tuple(text_valid.shape)} does not match "
                    f"text ids {(batch, n_text)}",
                    "one valid flag per text position",
                )
            valid = text_valid.to(device=device, dtype=torch.bool)
        allowed = torch.zeros(batch, total, total, dtype=torch.bool, device=device)
        allowed[:, :n_vis, :n_vis] = True
        allowed[:, n_vis:, :n_vis] = True
        causal = torch.tril(torch.ones(n_text, n_text, dtype=torch.bool, device=device))
        eye = torch.eye(n_text, dtype=torch.bool, device=device)
        text_ok = causal[None] & (valid[:, None, :] | eye[None])
        allowed[:, n_vis:, n_vis:] = text_ok
        bias = torch.zeros(batch, 1, total, total, dtype=torch.float32, device=device)
        bias.masked_fill_(~allowed.unsqueeze(1), float("-inf"))
        return bias

    def _call_block(
        self,
        block: nn.Module,
        h: torch.Tensor,
        counters: Counters | None,
        *,
        ckpt: bool = True,
        attn_mask: torch.Tensor | None = None,
        n_visual: int = 0,
    ) -> torch.Tensor:
        """One block call, checkpointed when the stack asks."""
        use_ckpt = ckpt and self.grad_checkpoint and torch.is_grad_enabled()
        if use_ckpt and counters is not None:
            counters.count("ckpt_blocks")
        skip_attn = (
            use_ckpt
            and attn_mask is None
            and not n_visual
            and self._unckpt_attn is not None
            and isinstance(getattr(block, "attn", None), MSA2Attention)
            and self._unckpt_attn(int(getattr(block, "_layer_index", 0)))
            and hasattr(block, "run_ckpt_mlp")
        )
        skip_mlp = (
            use_ckpt
            and self._unckpt_mlp is not None
            and self._unckpt_mlp(int(getattr(block, "_layer_index", 0)))
        )
        outcome: Any
        if skip_attn and skip_mlp:
            #: MSA2 attention is eager; its block runs with no recompute at all.
            outcome = block(h, counters)
        elif skip_attn:
            #: MSA2 keeps its KL/sparse activations; only the MoE is recomputed.
            run_ckpt_mlp = cast(Callable[..., torch.Tensor], block.run_ckpt_mlp)
            outcome = run_ckpt_mlp(h, counters)
        elif attn_mask is None and not n_visual:
            #: Vision off keeps the exact pre-vision call path and logits.
            if use_ckpt:
                outcome = checkpoint(block, h, counters, use_reentrant=False)
            else:
                outcome = block(h, counters)
        elif use_ckpt:
            outcome = checkpoint(block, h, counters, None, attn_mask, n_visual, use_reentrant=False)
        else:
            outcome = block(h, counters, None, attn_mask, n_visual)
        attn = getattr(block, "attn", None)
        attn_aux = getattr(attn, "last_aux", None) if attn is not None else None
        if attn_aux is not None:
            self._aux.append(attn_aux)
        mlp = getattr(block, "mlp", None)
        aux = getattr(mlp, "last_aux", None) if mlp is not None else None
        if aux is not None:
            self._aux.append(aux)
        return cast(torch.Tensor, outcome)

    def _run_carry(
        self,
        block: nn.Module,
        h: torch.Tensor,
        counters: Counters | None,
        state0: Any,
        positions: torch.Tensor | None = None,
        ckpt: bool = True,
    ) -> tuple[torch.Tensor, Any]:
        """One carry-threaded block call (sleep chunks): `block.run` with checkpointing."""
        if ckpt and self.grad_checkpoint and torch.is_grad_enabled():
            if counters is not None:
                counters.count("ckpt_blocks")
            outcome = checkpoint(
                cast(Callable[..., Any], block.run),
                h,
                counters,
                state0,
                positions,
                True,
                use_reentrant=False,
            )
        else:
            outcome = cast(Callable[..., Any], block.run)(h, counters, state0, positions, True)
        return cast(tuple[torch.Tensor, Any], outcome)

    def _hidden(
        self,
        x: torch.Tensor,
        counters: Counters | None = None,
        on_pass: Callable[[int, torch.Tensor], None] | None = None,
        state: list[Any] | None = None,
        state_out: list[Any] | None = None,
        positions: torch.Tensor | None = None,
        block_ckpt: bool = True,
        images: torch.Tensor | None = None,
        text_valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """`x [batch, seq]` -> the final normalised stream `[batch, seq, d_model]`.

        With `state`/`state_out`, blocks run via `Block.run` (KDA `S` + conv and
        GQA KV caches cross chunks; `positions` are the absolute token indices).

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
        if images is not None:
            if self.vision is None:
                raise LoudError(
                    "images were passed but this model was built with vision=false",
                    "set model.vision=true for a vision model, or drop the images",
                )
            if docs > 1:
                raise LoudError(
                    "vision prefix cannot run a packed multi-document window",
                    "feed one seq_len document per batch row",
                )
            if (
                self.config.attnres
                or self._full_loop_requested()
                or self.loop_passes > 1
                or self.config.loop_scan
            ):
                raise LoudError(
                    "vision prefix is only wired through the plain residual stack",
                    "use loop_passes=1, attnres=false and loop_scan=false",
                )
            if state is not None or state_out is not None or positions is not None:
                raise LoudError(
                    "vision prefix does not combine with carried state or explicit positions",
                    "run the plain forward on one unpacked window",
                )
            if self.config.ngram_ple or self.config.moe_hbs:
                raise LoudError(
                    "vision prefix cannot run with ngram_ple or moe_hbs",
                    "turn those off for a vision run",
                )
            if images.ndim < 1 or int(images.shape[0]) != batch:
                raise LoudError(
                    f"images batch {tuple(images.shape)} does not match x batch {batch}",
                    "one image per sequence row",
                )
            if text_valid is not None and tuple(text_valid.shape) != (batch, window):
                raise LoudError(
                    f"text_valid shape {tuple(text_valid.shape)} does not match text ids "
                    f"{(batch, window)}",
                    "one valid flag per text position",
                )
        if docs > 1:
            x = x.reshape(batch * docs, self.config.seq_len)
        if positions is None and (state is not None or state_out is not None):
            positions = torch.arange(window, device=x.device).unsqueeze(0).expand(batch, -1)
        if self.config.moe_hbs:
            #: Validated once before the first forward: re-reading min/max every step
            #: would sync the device and break CUDA graph capture. The map is a buffer
            #: filled before training; after an in-place mutation clear
            #: `_hbs_map_checked = False` (or assign a new map inside a setter) to
            #: re-run this check.
            if not self._hbs_map_checked:
                if int(self.hbs_map.count_nonzero()) == 0:
                    raise LoudError(
                        "moe_hbs hbs_map is all zeros (its uninitialised default): every "
                        "token would route to expert 0",
                        "fill hbs_map with a token->expert map before the forward",
                    )
                lo = int(self.hbs_map.min())
                hi = int(self.hbs_map.max())
                if lo < 0 or hi >= self.config.moe_experts:
                    raise LoudError(
                        f"moe_hbs hbs_map has expert ids outside "
                        f"[0, {self.config.moe_experts}): min={lo}, max={hi}",
                        "map every token to an expert in [0, moe_experts)",
                    )
                self._hbs_map_checked = True
            route = self.hbs_map[x]
            self._route_ids = route
            idxs = None
            if self.config.moe_dispatch == "eager":
                #: Eager HBS slices need host-side segment lengths; graph capture
                #: requires capacity dispatch, whose sorting stays device-side.
                flat_route = route.reshape(-1)
                order = torch.argsort(flat_route, stable=True)
                counts = torch.bincount(flat_route, minlength=self.config.moe_experts)
                idxs = list(torch.split(order, [int(c) for c in counts.tolist()]))
            self._route_idxs = idxs
            for block in cast(Any, self.blocks):
                mlp = cast(Any, block.mlp)
                mlp._route_ids = route
                mlp._route_idxs = idxs
        self._aux = []
        self._update_balances()
        if counters is not None:
            self._arm_counters(counters)
        if self.ngram_ple is not None and (state is not None or state_out is not None):
            raise LoudError(
                "ngram_ple cannot run the carry-threaded sleep path",
                "set sleep_chunks=0, or turn ngram_ple off",
            )
        keys = self._ple_keys(x)
        h = cast(torch.Tensor, self.embed(x))
        attn_mask: torch.Tensor | None = None
        n_visual = 0
        if images is not None:
            visual = self._encode_images(images, h.dtype)
            n_visual = int(visual.shape[1])
            if int(visual.shape[0]) != int(h.shape[0]):
                raise LoudError(
                    f"vision encoder batch {visual.shape[0]} does not match token batch "
                    f"{h.shape[0]}",
                    "one image per sequence row",
                )
            h = torch.cat((visual, h), dim=1)
            attn_mask = self._vision_mask(n_visual, int(h.shape[0]), window, text_valid, h.device)
            if counters is not None:
                counters.count("vision_fwd", int(h.shape[0]) * n_visual)
        if self.config.attnres:
            if (state is not None or state_out is not None) and self.loop_passes > 1:
                raise LoudError(
                    "attnres with loop_passes>1 cannot carry sleep-chunk state",
                    "use loop_passes=1 for carried attnres chunks, or set sleep_chunks=0",
                )
            return self._merge_docs(
                self._hidden_attnres(h, counters, keys, state, state_out, positions, block_ckpt),
                batch,
                docs,
            )
        if self._full_loop_requested() and torch.is_grad_enabled():
            if self.ngram_ple is not None:
                raise LoudError(
                    "ngram_ple is not wired through the full-loop segment",
                    "use loop_passes=1, attnres, or turn ngram_ple off",
                )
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
            if self.ngram_ple is not None:
                raise LoudError(
                    "ngram_ple is not wired through loop_scan",
                    "set loop_scan=false, or turn ngram_ple off",
                )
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
                h, new_state = self._run_carry(block, h, counters, state0, positions, block_ckpt)
                if state_out is not None:
                    while len(state_out) <= index:
                        state_out.append(None)
                    state_out[index] = new_state
                attn_aux = getattr(block.attn, "last_aux", None)
                if attn_aux is not None:
                    self._aux.append(attn_aux)
                if counters is not None:
                    counters.count("sleep_fwd")
                    if h.requires_grad:
                        h.register_hook(  # type: ignore[no-untyped-call]
                            lambda _: counters.count("sleep_bwd")
                        )
                continue
            h = self._call_block(block, h, counters, attn_mask=attn_mask, n_visual=n_visual)
            h = self._apply_ple(index, h, keys, counters)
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
        fp32_ce: bool = False,
        images: torch.Tensor | None = None,
        text_valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """AttnRes arms score every pass through coda+head; others defer to LossMixin.

        `_hidden` has no targets, so the per-pass CEs are formed here from
        the stored pass hiddens and appended to `_aux` as raw (ce, weight)
        pairs. The training value is their normalised mean over all passes,
        final pass included; eval returns the final CE only. At init
        `gamma == 0`, so passes 2..P recompute pass 1 exactly and their CEs
        start equal to the final CE, making the normalised value that CE.
        """
        if not self.config.attnres or int(self.config.sleep_chunks) > 1:
            return super().loss(
                x,
                y,
                mask=mask,
                chunk=chunk,
                counters=counters,
                fp32_ce=fp32_ce,
                images=images,
                text_valid=text_valid,
            )
        if images is not None:
            raise LoudError(
                "vision is not wired through attnres",
                "set attnres=false, or drop the images",
            )
        chunk = self.loss_chunk if chunk is None else chunk
        weights = self._target_weights(mask)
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
                fp32_ce=fp32_ce,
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
        self,
        block: nn.Module,
        stream: torch.Tensor,
        counters: Counters | None,
        state0: Any = None,
        positions: torch.Tensor | None = None,
        carry: bool = False,
        ckpt: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, Any]:
        """`Block.run_parts` with the stack's checkpointing."""
        run_parts = cast(Callable[..., Any], block.run_parts)
        if ckpt and self.grad_checkpoint and torch.is_grad_enabled():
            if counters is not None:
                counters.count("ckpt_blocks")
            outcome = checkpoint(
                run_parts,
                stream,
                counters,
                state0,
                positions=positions,
                carry=carry,
                use_reentrant=False,
            )
        else:
            outcome = run_parts(stream, counters, state0, positions=positions, carry=carry)
        return cast(tuple[torch.Tensor, torch.Tensor, Any], outcome)

    def _store_checkpoint(
        self,
        fn: Callable[[torch.Tensor], torch.Tensor],
        x: torch.Tensor,
        counters: Counters | None,
    ) -> torch.Tensor:
        """Recompute checkpoint whose saved input is fp4 codes when the store asks."""
        if self._store_mode() == "fp4":
            self.fp4_store_used = True
            if counters is not None:
                counters.count("fp4_act_store")
            return actstore.fp4_checkpoint(fn, x)
        return checkpoint(fn, x, use_reentrant=False)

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
        state0: Any = None,
        positions: torch.Tensor | None = None,
        carry: bool = False,
        ckpt: bool = True,
        gate_attn: torch.Tensor | None = None,
        gate_mlp: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, Any]:
        """One loop/coda block under AttnRes: depth read, gated message, writes.

        `gate_attn`/`gate_mlp` are the hidden-wise UpLoop gate vectors of a later
        local loop (`None` for the unchanged first loop).

        `running` is this block-group's sum of sublayer writes so far this
        pass; the returns add this block's two writes to it, in order.
        With `carry` the attention state crosses chunks (loop_passes=1 only);
        passes >= 2 re-read the same tokens from the prelude and reset state.
        """
        loop = self.attnres_loop
        assert loop is not None
        attn_write = cast(Callable[..., Any], block.attn_write)
        mlp_write = cast(Callable[..., Any], block.mlp_write)
        checkpointed = ckpt and self.grad_checkpoint and torch.is_grad_enabled() and not carry
        skip_attn = (
            self._unckpt_attn is not None
            and self._unckpt_attn(attnres_layer)
            and isinstance(getattr(block, "attn", None), MSA2Attention)
        )
        skip_mlp = self._unckpt_mlp is not None and self._unckpt_mlp(attnres_layer)
        keep_attn = checkpointed and not skip_attn
        keep_mlp = checkpointed and not skip_mlp
        if checkpointed and counters is not None:
            counters.count("ckpt_blocks")

        #: One accumulating gradient buffer per running sum removes the autograd
        #: add_ chain through the residual adds (only when the depth read is the
        #: direct pass-1 read; passes >= 2 checkpoint the mix and stay unchanged).
        #: Shared candidates keep tensor refs on each mix's autograd ctx, outside
        #: checkpoint's saved-tensor hooks; across sleep chunks that pins every
        #: chunk's residuals. Carry chunks use plain autograd accumulation.
        slots_on = (
            not carry
            and prev_sums is None
            and torch.is_grad_enabled()
            and attnres_mix.can_accumulate(running)
        )

        def as_candidate(value: torch.Tensor) -> Any:
            if slots_on and value.requires_grad and attnres_mix.can_accumulate(value):
                return attnres_mix.shared(value, zero=False)
            return value

        def read_stream(sublayer: int, current: Any) -> tuple[torch.Tensor, bool]:
            """Depth read (+ gated message), checkpointed segment when training.

            Counters and gamma telemetry happen here, outside the segment,
            so a checkpoint replay recomputes tensors without re-counting.
            Returns `(stream, already_normed)`; the norm is fused into the Triton
            mix for the direct pass-1/coda read and skipped in the block call.
            """
            #: The fused mix saves only three fp32 stats per (token, candidate), so
            #: the segment no longer needs a recompute checkpoint when it is just
            #: one depth read (`prev_sums is None`: pass 1 and coda); passes >= 2
            #: still checkpoint the gated message and keep its telemetry once.
            if checkpointed and prev_sums is not None:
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
                return stream, False
            q = loop.depth_q[attnres_layer, sublayer]
            norm = cast(Any, block.norm1 if sublayer == 0 else block.norm2)
            candidates = [*base, current]
            if prev_sums is None and attnres_mix.mix_norm_eligible(
                q, candidates, norm.weight, norm.eps
            ):
                return attnres_mix.mix_norm(q, candidates, norm.weight, norm.eps, counters), True
            stream = loop.depth_input(attnres_layer, sublayer, candidates)
            if loop_layer is not None:
                stream, gated_gamma = loop.gated_input(
                    loop_layer, sublayer, stream, prev_sums, x0, counters
                )
                self._accum_gamma(gated_gamma)
            return stream, False

        gated: list[torch.Tensor] = []
        normed_flags: list[bool] = []
        new_state: Any = None
        running_value = running
        running_arg: Any = as_candidate(running_value)
        for sublayer in (0, 1):
            stream, already_normed = read_stream(sublayer, running_arg)
            gated.append(stream)
            normed_flags.append(already_normed)
            if sublayer == 0:
                if keep_attn:

                    def attn_only(
                        value: torch.Tensor, _normed: bool = already_normed
                    ) -> torch.Tensor:
                        return cast(
                            tuple[torch.Tensor, Any],
                            attn_write(value, counters, None, normalized=_normed),
                        )[0]

                    attn_out = self._store_checkpoint(attn_only, stream, counters)
                elif carry:
                    attn_out, new_state = cast(
                        tuple[torch.Tensor, Any],
                        attn_write(
                            stream, counters, state0, positions, True, normalized=already_normed
                        ),
                    )
                else:
                    attn_out = cast(
                        tuple[torch.Tensor, Any],
                        attn_write(stream, counters, None, normalized=already_normed),
                    )[0]
                if gate_attn is not None:
                    attn_out = attn_out * gate_attn.to(device=attn_out.device, dtype=attn_out.dtype)
                #: The hi-precision block's attn write is fp32; fused add+cast
                #: reproduces residual_norm's cast-like and accumulates the shared
                #: running gradient in the same backward kernel.
                running_value = attnres_mix.residual_add(running_arg, attn_out)
                running_arg = as_candidate(running_value)
                tap = getattr(block, "_residual_tap", None)
                if tap is not None and attnres_layer < len(tap):
                    tap[attnres_layer] = running_value.detach()
                attn_aux = getattr(block.attn, "last_aux", None)
                if attn_aux is not None:
                    self._aux.append(attn_aux)
        if keep_mlp:
            normed_mlp = normed_flags[1]

            def mlp_only(value: torch.Tensor) -> torch.Tensor:
                return cast(torch.Tensor, mlp_write(value, counters, normalized=normed_mlp))

            mlp_out = self._store_checkpoint(mlp_only, gated[1], counters)
        else:
            mlp_out = cast(
                torch.Tensor,
                mlp_write(gated[1], counters, normalized=normed_flags[1]),
            )
        if gate_mlp is not None:
            mlp_out = mlp_out * gate_mlp.to(device=mlp_out.device, dtype=mlp_out.dtype)
        return attnres_mix.residual_add(running_arg, mlp_out), new_state

    def _hidden_attnres(
        self,
        embed_out: torch.Tensor,
        counters: Counters | None,
        keys: torch.Tensor | None = None,
        state: list[Any] | None = None,
        state_out: list[Any] | None = None,
        positions: torch.Tensor | None = None,
        block_ckpt: bool = True,
    ) -> torch.Tensor:
        """Prelude once, loop group P times from the prelude anchor, coda per pass.

        Block sums: `v0` embedding, `v1` prelude writes (also the anchor
        `x0`, reused every pass), `v2[t]`/`v3[t]` per-pass loop-half sums,
        `v4` coda writes. The coda runs after every pass so each pass has a
        normalised hidden for its CE; the last pass's hidden is the output.
        At init (`gamma == 0`) every pass recomputes pass 1 bitwise.
        With `state`/`state_out` (loop_passes == 1) every block carries its
        attention state across chunks, like the plain stack path.
        """
        loop = self.attnres_loop
        assert loop is not None
        passes = max(1, self.loop_passes)
        carry = state is not None or state_out is not None
        if carry and passes > 1:
            raise LoudError(
                "attnres with loop_passes>1 cannot carry sleep-chunk state",
                "use loop_passes=1 for carried attnres chunks, or set sleep_chunks=0",
            )
        blocks = list(self.blocks)
        prelude = blocks[: self.loop_start]
        loop_blocks = blocks[self.loop_start : self.loop_end]
        coda = blocks[self.loop_end :]
        half = (len(loop_blocks) + 1) // 2
        if self.uploop is not None and any(
            index < self.loop_start for index in self.uploop.selected
        ):
            raise LoudError(
                "UpLoop selected a prelude layer, which runs outside the loop group",
                "select layers in [loop_start, loop_end), e.g. middle on a full window",
            )

        def run_block(
            block: nn.Module,
            *,
            index: int,
            attnres_layer: int,
            loop_layer: int | None,
            base: list[torch.Tensor],
            running: torch.Tensor,
            prev_sums: list[torch.Tensor] | None,
            x0: torch.Tensor,
            counters: Counters | None,
            state0: Any,
            positions: torch.Tensor | None,
            carry: bool,
            ckpt: bool,
        ) -> tuple[torch.Tensor, Any]:
            """One block, locally repeated R times when UpLoop selects it.

            Round 1 is bitwise the pretrained block (`gate_* = None`); rounds
            r >= 2 wrap the attn and MLP writes in the layer's hidden-wise gates.
            """
            rounds = 1 if self.uploop is None else self.uploop.repeats_for(index)
            if carry and rounds > 1:
                raise LoudError(
                    "UpLoop local repeats cannot carry attention state across sleep chunks",
                    "run sleep_chunks=0 for an UpLoop model",
                )
            out = running
            state: Any = None
            for round_index in range(rounds):
                gate_attn: torch.Tensor | None = None
                gate_mlp: torch.Tensor | None = None
                if round_index > 0:
                    assert self.uploop is not None
                    gate_attn, gate_mlp = self.uploop.gates_for(index, round_index - 1)
                out, state = self._attnres_block(
                    block,
                    attnres_layer=attnres_layer,
                    loop_layer=loop_layer,
                    base=base,
                    running=out,
                    prev_sums=prev_sums,
                    x0=x0,
                    counters=counters,
                    state0=state0,
                    positions=positions,
                    carry=carry,
                    ckpt=ckpt,
                    gate_attn=gate_attn,
                    gate_mlp=gate_mlp,
                )
                if round_index > 0 and counters is not None:
                    counters.count("uploop_fwd")
            return out, state

        def put_state(index: int, value: Any, live: torch.Tensor) -> None:
            if state_out is None:
                return
            while len(state_out) <= index:
                state_out.append(None)
            state_out[index] = value
            if counters is not None:
                counters.count("sleep_fwd")
                if live.requires_grad:
                    live.register_hook(  # type: ignore[no-untyped-call]
                        lambda _: counters.count("sleep_bwd")
                    )

        v0 = embed_out
        stream = v0
        v1 = torch.zeros_like(v0)
        for offset, block in enumerate(prelude):
            if carry:
                st0 = None if state is None else state[offset]
                attn_out, mlp_out, st = self._call_parts(
                    block, stream, counters, st0, positions, True, block_ckpt
                )
                put_state(offset, st, stream)
            else:
                attn_out, mlp_out, _ = self._call_parts(block, stream, counters)
            stream = stream + attn_out.to(stream.dtype)
            stream = stream + mlp_out.to(stream.dtype)
            v1 = v1 + attn_out.to(v1.dtype)
            v1 = v1 + mlp_out.to(v1.dtype)
            if self.ngram_ple is not None:
                added = self._apply_ple(offset, stream, keys, counters)
                v1 = v1 + (added - stream).to(v1.dtype)
                stream = added
        x0 = v1
        #: With no prelude, v0/v1 are read only by the depth mixes; accumulating
        #: each mix's candidate gradient in the fusion kernel removes the chain
        #: of full-size autograd `add_` calls. A prelude block reads v0 directly,
        #: so that layout keeps the ordinary autograd accumulation.
        share_base = not carry and not prelude and attnres_mix.can_accumulate(v0)
        v0_mix: Any = attnres_mix.shared(v0) if share_base else v0
        v1_mix: Any = (
            attnres_mix.shared(v1)
            if share_base and v1.requires_grad and v1.grad_fn is not None
            else v1
        )
        self._gamma_sum = v0.new_zeros((), dtype=torch.float32)
        self._gamma_absmax = v0.new_zeros((), dtype=torch.float32)
        self._gamma_elems = 0
        self._pass_hiddens = []
        prev_sums: list[torch.Tensor] | None = None
        hidden = v0
        for pass_index in range(passes):
            running2 = torch.zeros_like(v0)
            for offset, block in enumerate(loop_blocks[:half]):
                index = self.loop_start + offset
                st0 = None if state is None else state[index]
                running2, st = run_block(
                    block,
                    index=index,
                    attnres_layer=offset,
                    loop_layer=offset,
                    base=[v0_mix, v1_mix],
                    running=running2,
                    prev_sums=prev_sums,
                    x0=x0,
                    counters=counters,
                    state0=st0,
                    positions=positions,
                    carry=carry,
                    ckpt=block_ckpt,
                )
                if carry:
                    put_state(index, st, running2)
                running2 = self._apply_ple(self.loop_start + offset, running2, keys, counters)
            #: The first-half sum is a depth candidate for every second-half and
            #: coda read; one accumulator buffer replaces the chain of autograd
            #: gradient adds those readers would otherwise produce.
            running2_mix: Any = (
                attnres_mix.shared(running2)
                if share_base
                and running2.requires_grad
                and running2.grad_fn is not None
                and attnres_mix.can_accumulate(running2)
                else running2
            )
            running3 = torch.zeros_like(v0)
            for offset, block in enumerate(loop_blocks[half:]):
                index = self.loop_start + half + offset
                st0 = None if state is None else state[index]
                running3, st = run_block(
                    block,
                    index=index,
                    attnres_layer=half + offset,
                    loop_layer=half + offset,
                    base=[v0_mix, v1_mix, running2_mix],
                    running=running3,
                    prev_sums=prev_sums,
                    x0=x0,
                    counters=counters,
                    state0=st0,
                    positions=positions,
                    carry=carry,
                    ckpt=block_ckpt,
                )
                if carry:
                    put_state(index, st, running3)
                running3 = self._apply_ple(
                    self.loop_start + half + offset, running3, keys, counters
                )
            running4 = torch.zeros_like(v0)
            for offset, block in enumerate(coda):
                index = self.loop_end + offset
                st0 = None if state is None else state[index]
                running4, st = run_block(
                    block,
                    index=index,
                    attnres_layer=len(loop_blocks) + offset,
                    loop_layer=None,
                    base=[v0_mix, v1_mix, running2_mix, running3],
                    running=running4,
                    prev_sums=None,
                    x0=x0,
                    counters=counters,
                    state0=st0,
                    positions=positions,
                    carry=carry,
                    ckpt=block_ckpt,
                )
                if carry:
                    put_state(index, st, running4)
                running4 = self._apply_ple(self.loop_end + offset, running4, keys, counters)
            final = loop.final_input([v0_mix, v1_mix, running2_mix, running3, running4])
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
