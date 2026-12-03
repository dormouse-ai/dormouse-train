"""Config schema: one TOML file, validated once at load.

Every field lives here and nowhere else. A literal `32768` under `model/` would be a
second answer to the same question; `DEFAULT_VOCAB` is the only one.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "ATTENTION_KINDS",
    "DEFAULT_VOCAB",
    "FFN_ACTS",
    "Config",
    "DataConfig",
    "ModelConfig",
    "TrainConfig",
    "expand_pattern",
]

#: The only vocabulary size S1 accepts; the tokenizer was trained to it.
DEFAULT_VOCAB = 32_768

#: Names an `attn_pattern` entry may take. `gqa` is the dense baseline slot.
ATTENTION_KINDS: tuple[str, ...] = ("gqa", "kda")

#: FFN gates: `swiglu` is `silu(g)·u`; `situ` is `g·tanh(sigmoid(g))·u`.
FFN_ACTS: tuple[str, ...] = ("swiglu", "situ")

#: Four sections of one file, declared as concepts because `config.py` holds four.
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
    #: `none` is the dense fp32 arm; `ternary_native` reads `scale·{-1,0,+1}` from
    #: step 0, with the fp32 weights kept as the optimizer's shadow.
    weight_qat: str = "none"
    #: `>0` stores each FFN projection as the factor pair `u·v` of that rank.
    ffn_tsct_rank: int = 0
    #: Apply RoPE to GQA q/k. `False` is NoPE; KDA carries no rotation either way.
    rope: bool = True
    #: FFN gate activation, one of `FFN_ACTS`.
    ffn_act: str = "swiglu"
    #: Shared-block recurrence over the middle of the stack. Fractions, not layer
    #: indices, so the same architecture scales with depth without a code change.
    loop_passes: int = 1
    loop_start_frac: float = 0.25
    loop_end_frac: float = 0.75
    #: Stop an inference pass once the gate writes less than the threshold.
    adaptive_loop: bool = False
    adaptive_threshold: float = 0.5
    #: Logit bias the trainer moves over the run, so exposure grows gradually.
    loop_bias_start: float = -2.2
    loop_bias_end: float = 2.2
    #: Measure the held-out loss after every loop pass, not only the last.
    loop_log_pass_loss: bool = False
    #: One period of the attention slot, tiled to `layers`. Empty is the dense GQA
    #: baseline; `("kda",)*14 + ("gqa",)*4` is the 100M-v2 hybrid.
    attn_pattern: tuple[str, ...] = ()
    #: KDA's q/kv bottleneck. 0 means `d_model`, i.e. the compression turned off.
    c_lat: int = 0
    #: KDA's chunk length; `seq_len` must tile it.
    kda_chunk: int = 64
    #: Mixture-of-Depths: every `mod_every`-th block routes top-k tokens through
    #: itself and skips the rest. `mod_capacity` is the top-k fraction C/S.
    mod: bool = False
    mod_capacity: float = 0.5
    mod_every: int = 2
    mod_aux_coef: float = 0.01
    #: Mixture-of-Recursions over the middle-window loop: per-token recursion
    #: counts, shared first-pass KV. Needs `loop_passes >= 2`.
    mor: bool = False
    mor_aux_coef: float = 0.01


@dataclass(frozen=True)
class DataConfig:
    """Where the tokens and the tokenizer live."""

    train: Path
    heldout: Path
    tokenizer: Path
    dtype: str = "uint16"
    kind: str = "pretrain"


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
    init_from: Path | None = None
    optimizer: str = "adamw"
    lr_muon: float = 2.5e-4
    lr_adamw: float = 2e-4
    #: `torch.compile(model.loss)`, the whole forward and backward.
    torch_compile: bool = False
    #: Record one step as a CUDA graph and replay it; AdamW only.
    cuda_graph: bool = False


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
