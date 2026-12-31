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

ATTENTION_KINDS: tuple[str, ...] = ("gqa", "kda")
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
    ffn_tsct_rank: int = 0
    factor_bits: int = 2
    embed_rank: int = 0
    format_rank: int = 0
    format_vocab: int = 0
    hbit_bits: int = 0
    hi_precision_blocks: int = 0
    rope: bool = True
    ffn_act: str = "swiglu"
    moe_experts: int = 0
    moe_dispatch: str = "eager"
    moe_capacity: int = 0
    moe_topk: int = 2
    moe_shared: int = 1
    moe_expert_ffn: int = 0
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
    sleep_chunks: int = 0
    #: SurprisePatch: raw byte ids -> causal encoder + boundary head + full-patch
    #: pool -> unchanged trunk -> conditioned local byte decoder (BYTE-PATCHER-SPEC).
    byte_patcher: bool = False
    patcher_target_T: float = 4.5
    patcher_start_T: float = 24.0
    patcher_max_patch_len: int = 64
    patcher_window_margin: float = 0.85
    patcher_first_byte_only: bool = False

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
