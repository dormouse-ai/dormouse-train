"""Config schema: one TOML file, validated once at load.

The loader-omitted defaults of the legacy file shape live in `config_load.LOADER_DEFAULTS`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "ADDED_TOKENS",
    "ATTENTION_KINDS",
    "CHAT_VOCAB",
    "DEFAULT_VOCAB",
    "FFN_ACTS",
    "Config",
    "DataConfig",
    "ModelConfig",
    "TrainConfig",
    "expand_pattern",
]

#: The only base vocabulary the BPE was trained to.
DEFAULT_VOCAB = 32_768

#: Role and stop markers appended as added tokens (ids 32768..32772).
ADDED_TOKENS = 5
CHAT_VOCAB = DEFAULT_VOCAB + ADDED_TOKENS

ATTENTION_KINDS: tuple[str, ...] = ("gqa", "kda", "msa2")
FFN_ACTS: tuple[str, ...] = ("swiglu", "situ")

__concepts__ = ("ModelConfig", "DataConfig", "TrainConfig", "Config")


@dataclass(frozen=True)
class ModelConfig:
    """The stack the trainer builds."""

    layers: int
    d_model: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    d_ffn: int
    vocab: int
    seq_len: int
    weight_qat: str = "none"
    weight_bits_schedule: str = ""
    lowbit_mode: str = "off"
    lowbit_backward: str = "off"
    activation_store: str = "fp4"
    #: Grad-checkpoint skips: "all", comma layer indices (and kda/gqa for attn);
    #: empty/off keeps every segment checkpointed. Env DORMOUSE_UNCKPT_MLP/ATTN overrides.
    unckpt_mlp: str = ""
    unckpt_attn: str = ""
    ffn_tsct_rank: int = 0
    factor_bits: int = 2
    embed_rank: int = 0
    format_rank: int = 0
    format_vocab: int = 0
    hbit_bits: int = 0
    hi_precision_blocks: int = 0
    #: Four-bit format of the widened blocks: int4_native (group-32 bf16 scale)
    #: or nvfp4 (per-16 E4M3 scale). Ignored when hi_precision_blocks=0.
    hi_precision_qat: str = "nvfp4"
    rope: bool = True
    ffn_act: str = "swiglu"
    moe_experts: int = 0
    moe_dispatch: str = "eager"
    moe_capacity: int = 0
    moe_topk: int = 2
    moe_shared: int = 1
    moe_expert_ffn: int = 0
    #: K3 Stable LatentMoE: routed experts run in this latent width (0 = off, the
    #: default path); shared expert stays full width, W_down/W_up map d <-> latent.
    moe_latent: int = 0
    #: SG-Top1/Top2 routing: raw sigmoid gate (no renormalisation), top-k selection
    #: (moe_topk 1 or 2) with a sign-step/quantile selection bias, and an always-on
    #: shared expert.
    moe_sg_top1: bool = False
    #: Switch-style load-balance auxiliary loss coefficient for SG-Top1.
    moe_aux_alpha: float = 0.0
    #: SG-Top1/QB controller settings, explicit instead of hidden env state. Defaults
    #: equal the historical env defaults; named ``moe_*`` so they round-trip in TOML.
    moe_router_mean_beta: float = 0.1
    moe_sg_controller: str = "qb"
    moe_sinkhorn_t: float = 1.0
    moe_sinkhorn_iters: int = 5
    moe_sg_cosine: bool = False
    moe_sg_no_ln: bool = False
    moe_sg_temp: float = 1.0
    moe_qb_ema: float = 1.0
    moe_qb_every: int = 1
    moe_sign_eta: float = 0.01
    moe_sign_eta_min: float = 0.01
    moe_eta_decay_steps: float = 0.0
    moe_eta_sqrt_scale: float = 0.0
    moe_bias_soft: bool = False
    moe_bias_decay: float = 1.0
    moe_floor_alpha: float = 0.0
    moe_floor_kick: float = 0.05
    moe_floor_ema: float = 0.9
    #: HBS-FFN: router-free top-1 static routing by the current token id; the map is
    #: a non-persistent buffer installed by the runner (map[token] -> expert), and the
    #: FFN has no shared expert (moe_shared=0, moe_topk=1). No router params/aux loss.
    moe_hbs: bool = False
    #: E=1 only: collapse the shared + routed SwiGLU pair into one SwiGLU at their
    #: summed width (`d_ffn + (moe_expert_ffn or d_ffn)`), same SwiGLU parameter count.
    ffn_wide_swiglu: bool = False
    loop_passes: int = 1
    loop_start_frac: float = 0.25
    loop_end_frac: float = 0.75
    loop_bias_start: float = -2.2
    loop_bias_end: float = 2.2
    loop_scan_halo: int = 0
    loop_scan: bool = False
    #: AttnRes depth reads + gated cross-loop message (prelude/loop/coda form);
    #: allowed at loop_passes=1 (the P1+AttnRes diagnostic arm). Empty weights
    #: mean the spec default built from loop_passes: 0.5 per earlier pass, 1.0 last.
    #: Entries are float strings ("0.5"): the TOML loader's only tuple reader is
    #: tuple[str, ...], and the model parses each entry with float() at use.
    attnres: bool = False
    loop_anchor: bool = False
    loop_pass_ce_weights: tuple[str, ...] = ()
    loop_scan_incompatible: tuple[str, ...] = ()
    delta_experts: int = 0
    delta_rank: int = 32
    delta_topk: int = 1
    delta_balance: float = 0.01
    attn_pattern: tuple[str, ...] = ()
    c_lat: int = 0
    kda_chunk: int = 64
    kda_gamma: int = 0
    #: SDA-style grouped decay: 0 = per-channel KDA, N>0 = N groups of head_dim/N
    #: channels sharing one learned decay gate per head.
    kda_decay_groups: int = 0
    sleep_chunks: int = 0
    #: Causal sliding window for GQA keys (0 = full causal / exact carried KV).
    #: Applied on the carry path and on a normal forward when positive.
    gqa_window: int = 0
    #: MSA2-lite block indexer: blocks selected per 64-token query block.
    #: 0 = auto: 8 for seq_len <= 4096, 16 for longer windows.
    msa2_top_k: int = 0
    #: MSA2-lite indexer distillation KL coefficient (0 = untrained indexer;
    #: fused KL path is still available with 0.1, ~+5% step at seq 2048).
    msa2_kl_coeff: float = 0.0
    #: Cut gradients across sleep-chunk carried state (truncated BPTT at one chunk).
    sleep_detach: bool = False
    #: Per-layer hashed n-gram embeddings with a per-channel sigmoid gate
    #: (research/ngram_ple_screen.py). ``dim=0`` keeps the table at d_model (screen
    #: identity read-out); ``frozen`` leaves the random table static, no optimizer state.
    #: ``init_std`` is relative to the embedding init std 1/sqrt(d_model), which keeps
    #: the screen's table/embed scale ratio (0.02 at its N(0,1) embedding).
    ngram_ple: bool = False
    ngram_ple_rows: int = 65536
    ngram_ple_dim: int = 0
    ngram_ple_n: int = 4
    ngram_ple_layers: str = "all"
    ngram_ple_frozen: bool = False
    ngram_ple_init_std: float = 0.02
    #: Native vision tokens: the encoder turns an image into a prefix of patch tokens
    #: ahead of the text window. `vision` is off by default so text-only state dicts
    #: and logits stay unchanged; `vision_dim` is the patch encoder's width (projected
    #: to `d_model` when different), `vision_layers` optional visual pre-blocks before
    #: the trunk (0 = the trunk's bidirectional mask mixes the patches).
    vision: bool = False
    vision_dim: int = 384
    vision_patch: int = 16
    vision_image_size: int = 224
    vision_layers: int = 0

    @property
    def vision_tokens(self) -> int:
        """Patch tokens per image: `(image_size / patch_size)^2` when vision is on."""
        if not self.vision:
            return 0
        if (
            self.vision_image_size <= 0
            or self.vision_patch <= 0
            or self.vision_image_size % self.vision_patch
        ):
            raise ValueError(
                f"vision_image_size={self.vision_image_size} must be a positive multiple "
                f"of vision_patch={self.vision_patch}"
            )
        grid = self.vision_image_size // self.vision_patch
        return grid * grid

    @property
    def loop_factor(self) -> float:
        """Step FLOP multiplier from the shared-block passes; 1.0 when off."""
        fraction = max(0.0, min(1.0, self.loop_end_frac - self.loop_start_frac))
        return 1.0 + (self.loop_passes - 1) * fraction


@dataclass(frozen=True)
class DataConfig:
    """Where the tokens and the tokenizer live."""

    train: Path
    heldout: Path
    tokenizer: Path
    dtype: str = "uint16"
    kind: str = "pretrain"
    replay: Path | None = None
    replay_fraction: float = 0.0
    base_heldout: Path | None = None


@dataclass(frozen=True)
class TrainConfig:
    """How long and how loudly the run trains."""

    tokens: int
    batch: int
    lr: float
    warmup: float
    schedule: str
    seed: int
    out: Path
    eval_batches: int
    eval_every: int
    ckpt_every: int
    grad_clip: float
    bytes_per_token: float
    grad_checkpoint: bool
    max_file_mb: float = 0.0
    accum: int = 1
    warmup_start: float = 0.0
    min_lr_ratio: float = 0.0
    init_from: Path | None = None
    trainable: str = "all"
    optimizer: str = "adamw"
    #: Optimizer moment width: 8 (int8 blocks) or 4 (packed nibbles, smaller blocks).
    adamw_state_bits: int = 8
    #: Adafactor-style row/column v factors (8-bit m + factored v on matrices).
    adamw_v_factored: bool = False
    row_lr: float = 0.0
    shadow_dtype: str = "fp32"
    lr_muon: float = 2.5e-4
    lr_adamw: float = 2e-4
    flip_gamma: float = 0.9
    flip_tau: float = 1.0
    flip_budget: int = 0
    flip_cautious: bool = False
    omega: float = 4.0
    torch_compile: bool = False
    cuda_graph: bool = True
    pack_docs: int = 8
    param_clip: float = 4.0
    param_clip_decay: float = 0.99
    gate_lr: float = 1.0e-2
    weight_average: float = 0.995
    weight_average_start: float = 0.5
    gate_every: int = 0
    #: Paired init: draw each named module from a seed derived from (seed, name), so
    #: changing another module's shape or count cannot shift its initialization.
    paired_init: bool = False
    #: Freeze SG-Top1 router weights (research diagnostic, formerly DORMOUSE_FREEZE_ROUTER).
    freeze_router: bool = False


@dataclass(frozen=True)
class Config:
    """The whole file."""

    model: ModelConfig
    data: DataConfig
    train: TrainConfig


def expand_pattern(pattern: Sequence[str], layers: int) -> tuple[str, ...]:
    """Tile one period of the attention slot to `layers`; empty is dense GQA."""
    if not pattern:
        return ("gqa",) * layers
    unknown = [name for name in pattern if name not in ATTENTION_KINDS]
    if unknown:
        raise ValueError(f"attn_pattern names {unknown[0]!r}, which is not an attention mechanism")
    if layers % len(pattern):
        raise ValueError(
            f"layers={layers} is not a multiple of the {len(pattern)}-layer attention "
            f"pattern {list(pattern)}: {layers % len(pattern)} layers are left over"
        )
    return tuple(pattern) * (layers // len(pattern))
