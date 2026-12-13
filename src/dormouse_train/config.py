"""Config schema: one TOML file, validated once at load.

Every field lives here and nowhere else. Loader-omitted defaults that differ from
the dataclass defaults (legacy file shape) live in `config_load.LOADER_DEFAULTS`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

__all__ = [
    "ADDED_TOKENS",
    "ATTENTION_KINDS",
    "CHAT_VOCAB",
    "DEFAULT_VOCAB",
    "FFN_ACTS",
    "AntiHallucConfig",
    "Config",
    "DataConfig",
    "ModelConfig",
    "TrainConfig",
    "expand_pattern",
    "switch_deepest",
]

#: The only base vocabulary the BPE was trained to.
DEFAULT_VOCAB = 32_768

#: Role and stop markers appended as added tokens (ids 32768..32772).
ADDED_TOKENS = 5
CHAT_VOCAB = DEFAULT_VOCAB + ADDED_TOKENS

ATTENTION_KINDS: tuple[str, ...] = ("gqa", "kda", "parallax")
FFN_ACTS: tuple[str, ...] = ("swiglu", "situ")

__concepts__ = ("ModelConfig", "DataConfig", "TrainConfig", "AntiHallucConfig", "Config")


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
    ffn_tsct_rank: int = 0
    factor_bits: int = 2
    embed_rank: int = 0
    format_rank: int = 0
    format_vocab: int = 0
    hbit_bits: int = 0
    rope: bool = True
    ffn_act: str = "swiglu"
    memory_ffn_rows: int = 0
    memory_ffn_shards: int = 8
    memory_ffn_act_before: bool = False
    memory_ffn_hybrid: bool = False
    moe_experts: int = 0
    moe_dispatch: str = "eager"
    moe_capacity: int = 0
    moe_topk: int = 2
    moe_shared: int = 1
    moe_expert_ffn: int = 0
    loop_passes: int = 1
    loop_streams: int = 1
    loop_start_frac: float = 0.25
    loop_end_frac: float = 0.75
    adaptive_loop: bool = False
    adaptive_threshold: float = 0.5
    loop_bias_start: float = -2.2
    loop_bias_end: float = 2.2
    loop_depth_sampling: bool = False
    loop_depth_min: int = 2
    loop_depth_cascade: int = 0
    cascade_easy_frac: float = 0.85
    cascade_entropy_threshold: float = 0.0
    loop_loss_passes: int = 0
    delta_experts: int = 0
    delta_rank: int = 32
    delta_topk: int = 1
    delta_balance: float = 0.01
    pass_attention: bool = False
    loop_pass_film: bool = False
    loop_pass_signal: str = "off"
    hi_precision_blocks: int = 0
    loop_stagger: bool = False
    mtp_tokens: int = 0
    mtp_mode: str = "shared"
    loop_loss_late_boost: float = 0.0
    loop_stagger_ramp: float = 0.0
    loop_agree_stop: float = 1.0
    loop_loss_norm: bool = True
    loop_scan_halo: int = 0
    loop_gqa_every: int = 1
    loop_scan: bool = False
    loop_scan_incompatible: tuple[str, ...] = ()
    loop_krylov_step: float = 0.5
    loop_pure_norm: bool = True
    loop_omega: float = 0.0
    loop_anchor: float = 0.0
    tape_cells: int = 0
    tape_read_mode: str = "add"
    tape_read_alpha: float = 0.0
    tape_address_mode: str = "shift"
    scratch_cells: int = 0
    patch_size: int = 1
    patch_width: int = 128
    loop_pass_mix: bool = False
    loop_halt_head: bool = False
    loop_halt_weight: float = 0.1
    loop_halt_threshold: float = 0.0
    loop_self_distill: float = 0.0
    loop_loss_weight: float = 0.0
    loop_residual_stop: float = 0.0
    loop_lipschitz: float = 0.0
    loop_lipschitz_every: int = 200
    loop_no_skip: bool = False
    loop_form: str = "residual"
    loop_spectral: float = 0.0
    loop_contract: float = 1.0
    loop_log_pass_loss: bool = False
    self_cost: float = -1.0
    self_cost_param_weight: float = 0.0
    self_cost_loop_weight: float = 1.0
    self_cost_form: str = "log"
    attn_pattern: tuple[str, ...] = ()
    attn_parallax: int = 0
    c_lat: int = 0
    kda_chunk: int = 64
    kda_gamma: int = 0
    sleep_chunks: int = 0
    mod: bool = False
    mod_capacity: float = 0.5
    mod_every: int = 2
    mod_aux_coef: float = 0.01
    mor: bool = False
    mor_aux_coef: float = 0.01
    vision: bool = False
    vision_tokens: int = 0
    vision_encoder: bool = False
    vision_marker: int = -1
    vision_image_size: int = 512
    vision_patch: int = 16
    vision_encoder_dim: int = 256
    vision_encoder_layers: int = 2
    slot_bits: int = 0
    slot_dim: int = 0
    slot_key_dim: int = 64
    slot_corpus_write: bool = False
    slot_copy_weight: float = 0.0
    slot_copy_sample: int = 64
    slot_scheme: str = "product"
    slot_n_attr: int = 0
    slot_attr_base: int = 0
    slot_marker: int = -1
    keystore_bits: int = 0
    keystore_search: str = "exact"
    keystore_ivf_clusters: int = 1024
    keystore_ivf_probes: int = 16
    step_jepa_weight: float = 0.0
    step_jepa_var_weight: float = 0.01
    step_jepa_cov_weight: float = 0.02
    step_jepa_contrast_weight: float = 0.0
    token_merge_ratio: float = 0.0
    token_merge_window: int = 64

    @property
    def loop_factor(self) -> float:
        """Step FLOP multiplier from the shared-block passes; 1.0 when off."""
        fraction = max(0.0, min(1.0, self.loop_end_frac - self.loop_start_frac))
        return 1.0 + (self.loop_passes - 1) * fraction

    def mtp_conflict(self) -> str | None:
        """Why multi-token prediction cannot run with this config, or None."""
        if self.mtp_tokens < 0:
            return f"mtp_tokens={self.mtp_tokens} is not a horizon count"
        if self.mtp_mode not in ("shared", "separate"):
            return f"mtp_mode={self.mtp_mode!r} is not shared or separate"
        if self.mtp_tokens == 0:
            return None
        if self.mtp_tokens >= self.seq_len:
            return (
                f"mtp_tokens={self.mtp_tokens} needs a window longer than the horizon "
                f"(seq_len={self.seq_len})"
            )
        refused = [
            ("patch_size > 1", self.patch_size > 1, "patch mode supervises the local decoder"),
            (
                "sleep_chunks > 1",
                self.sleep_chunks > 1,
                "a horizon would cross a sleep chunk boundary the chunk never saw",
            ),
            (
                "loop_stagger",
                self.loop_stagger and self.loop_passes > 1,
                "the loop already assigns future tokens to later passes",
            ),
            (
                "token_merge_ratio > 0",
                self.token_merge_ratio > 0.0,
                "merging drops positions, so t+k is not k steps along the hidden stream",
            ),
            (
                "loop_scan",
                self.loop_scan and self.loop_passes > 1,
                "a scan pass reads its own slice, not the flat stream the head scores",
            ),
        ]
        for name, on, why in refused:
            if on:
                return f"mtp_tokens > 0 and {name}: {why}"
        return None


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
    row_lr: float = 0.0
    shadow_dtype: str = "fp32"
    research: bool = False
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


@dataclass(frozen=True)
class AntiHallucConfig:
    """Anti-hallucination switches; every mechanism is off unless asked for."""

    eval: bool = False
    eval_set: Path | None = None
    sft_grounding: bool = False
    verifier: bool = False
    hallucination_steering: bool = False
    steering_strength: float = 1.0
    steering_layer: int = -1
    calibration: Path | None = None


@dataclass(frozen=True)
class Config:
    """The whole file."""

    model: ModelConfig
    data: DataConfig
    train: TrainConfig
    antihalluc: AntiHallucConfig = field(default_factory=AntiHallucConfig)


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


def switch_deepest(kinds: Sequence[str], count: int) -> tuple[str, ...]:
    """Turn the `count` deepest `gqa` slots into `parallax`; `count=0` is a no-op."""
    if count < 0:
        raise ValueError(f"attn_parallax must be >= 0, got {count}")
    if count == 0:
        return tuple(kinds)
    available = [index for index, kind in enumerate(kinds) if kind == "gqa"]
    if count > len(available):
        raise ValueError(
            f"attn_parallax={count} needs {count} gqa layers, the pattern has {len(available)}"
        )
    chosen = set(available[-count:])
    return tuple("parallax" if index in chosen else kind for index, kind in enumerate(kinds))
