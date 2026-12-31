"""One decoder layer: RMSNorm → GQA, then RMSNorm → SwiGLU, both pre-norm.

    x = x + attn(norm1(x))
    x = x + ffn(norm2(x))

PRE-NORM. Each sublayer reads a normalised copy and writes its raw output into the
stream, so the residual path from the token table to the head is untouched. The
gradient of an 18-layer stack therefore has no norm chain to shrink through.

RMSNorm (Zhang & Sennrich 2019 eq. 4): `y = x · rsqrt(mean(x²) + ε) · g`. One ε for
every norm in the stack, 1e-6: small enough that a collapsed stream still reads as
collapsed, large enough that `rsqrt` never divides by zero.

SwiGLU (Shazeer 2020): `down(silu(gate(x)) · up(x))`; three bias-free projections.
`ffn_act="situ"` swaps the gate for `x·tanh(sigmoid(x))` at the same parameters.
NoPE (`rope=False`) is the same block with GQA's q/k rotation skipped.

INITIALISATION. Projections draw `N(0, 0.02²)`; the two projections that write the
residual (`attn.o_proj`, `mlp.down`) draw `N(0, (0.02/√(2L))²)` so 18 additions of
unit-RMS deltas land near 1.5x var(x₀) instead of growing with depth.
"""

from __future__ import annotations

from typing import cast

import torch
from dormouse_core.counters import Counters
from dormouse_core.errors import LoudError
from torch import nn

from ..config import ATTENTION_KINDS, FFN_ACTS, ModelConfig
from . import fused, lowbit, quant, tsct
from .gqa import GQA
from .hybrid_ffn import HybridFFN
from .kda import KDA
from .memory_ffn import MemoryFFN
from .moe import MoEFFN

__all__ = ["Block", "RMSNorm", "SwiGLU"]

#: Three classes, declared because a block is defined by its two halves.
__concepts__ = ("RMSNorm", "SwiGLU", "Block")

#: One ε for every norm in the stack.
EPS = 1e-6

#: Std of the atom projections.
INIT_STD = 0.02


class RMSNorm(nn.Module):
    """`x · rsqrt(mean(x²) + ε) · g`, with a learnable gain initialised to 1."""

    def __init__(self, d_model: int, eps: float = EPS) -> None:
        """Build the gain."""
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor, counters: Counters | None = None) -> torch.Tensor:
        """Normalise the last axis in fp32, returning the input's dtype.

        One launch on CUDA: the reduction and the scale over the same loaded row. The
        eager chain this replaced was eight ops per call, and a block calls it twice.
        """
        return fused.norm(x, self.weight, self.eps, counters)


class SwiGLU(nn.Module):
    """`down(silu(gate(x)) · up(x))`: the parameter-neutral dense FFN.

    `rank > 0` stores each of the three matrices as the factor pair `u·v`; `rank=0`
    is the dense `nn.Linear` arm, at the same draw and the same output variance.
    """

    def __init__(
        self,
        d_model: int,
        d_ffn: int,
        *,
        rank: int = 0,
        act: str = "swiglu",
        write_std: float = INIT_STD,
    ) -> None:
        """Build gate, up and down; `down` is a residual write, factorised at `rank`."""
        super().__init__()
        if act not in FFN_ACTS:
            raise LoudError(
                f"ffn act={act!r} is not a gate activation",
                f"use one of: {', '.join(FFN_ACTS)}",
            )
        self.d_model = d_model
        self.d_ffn = d_ffn
        self.rank = rank
        self.act = act
        self.gate = tsct.project(d_model, d_ffn, rank, std=INIT_STD)
        self.up = tsct.project(d_model, d_ffn, rank, std=INIT_STD)
        self.down = tsct.project(d_ffn, d_model, rank, std=write_std)

    def forward(self, x: torch.Tensor, counters: Counters | None = None) -> torch.Tensor:
        """`x [batch, seq, d_model]` → the FFN write, same shape."""
        gate = self.gate(x)
        return cast(
            torch.Tensor,
            self.down(fused.glu(gate, self.up(x), counters, act=self.act)),
        )


class Block(nn.Module):
    """`x + attn(norm1(x))`, then `x + ffn(norm2(x))`.

    `kind` selects the attention slot: `gqa` is the dense baseline, `kda` is the
    diagonal-decay delta rule. The rest of the layer is identical, which is what
    makes a pattern an A/B over one mechanism instead of two architectures.
    """

    def __init__(self, config: ModelConfig, kind: str = "gqa") -> None:
        """Build both pre-norms and both sublayers from the same config."""
        super().__init__()
        if kind not in ATTENTION_KINDS:
            raise LoudError(
                f"block kind={kind!r} is not an attention mechanism",
                f"use one of: {', '.join(ATTENTION_KINDS)}",
            )
        write_std = INIT_STD / (2.0 * config.layers) ** 0.5
        #: Output gain of the pure form; the trainer lowers it until the pass map's
        #: measured Lipschitz constant is below the target. A plain float, not a buffer,
        #: so the state dict and every older checkpoint stay exactly as they were.
        self.pure_scale = 1.0
        self.norm1 = RMSNorm(config.d_model)
        self.attn: GQA | KDA
        #: Recorded so a loop pass can run the full-attention layers less often than the
        #: linear ones: their KV is what costs memory and time on every pass.
        self.is_gqa = kind != "kda"
        if kind == "kda":
            self.attn = KDA(
                config.d_model,
                config.n_heads,
                config.head_dim,
                n_kv_heads=config.n_kv_heads,
                c_lat=config.c_lat or config.d_model,
                chunk=config.kda_chunk,
                gamma=config.kda_gamma,
                write_std=write_std,
            )
        else:
            self.attn = GQA(
                config.d_model,
                config.n_heads,
                config.n_kv_heads,
                config.head_dim,
                max_seq=config.seq_len,
                rope=config.rope,
                write_std=write_std,
                parallax=kind == "parallax",
            )
        self.norm2 = RMSNorm(config.d_model)
        self.mlp: SwiGLU | MemoryFFN | MoEFFN | HybridFFN
        base: SwiGLU | MoEFFN
        if config.moe_experts:
            base = MoEFFN(
                config.d_model,
                config.d_ffn,
                experts=config.moe_experts,
                top_k=config.moe_topk,
                shared=config.moe_shared,
                act=config.ffn_act,
                write_std=write_std,
                dispatch=config.moe_dispatch,
                capacity=config.moe_capacity,
                rank=config.ffn_tsct_rank,
            )
        else:
            base = SwiGLU(
                config.d_model,
                config.d_ffn,
                rank=config.ffn_tsct_rank,
                act=config.ffn_act,
                write_std=write_std,
            )
        if config.memory_ffn_rows and config.memory_ffn_hybrid:
            #: The read sits beside the computed path, not instead of it: the gate
            #: chooses per channel, and `base` is the whole dense or MoE FFN.
            self.mlp = HybridFFN(
                base,
                MemoryFFN(
                    config.d_model,
                    config.d_ffn,
                    rows=config.memory_ffn_rows,
                    shards=config.memory_ffn_shards,
                    act_before=config.memory_ffn_act_before,
                    glu=True,
                    write_std=write_std,
                ),
                config.d_model,
            )
        elif config.memory_ffn_rows:
            #: The addressed read replaces gate and up; `down` stays, and the query is
            #: the only learned map into the address space.
            self.mlp = MemoryFFN(
                config.d_model,
                config.d_ffn,
                rows=config.memory_ffn_rows,
                shards=config.memory_ffn_shards,
                act_before=config.memory_ffn_act_before,
                write_std=write_std,
            )
        else:
            self.mlp = base
        if config.weight_qat == "ternary_native":
            quant.native_ternarize(self)
            tsct.native_ternarize(self, bits=config.factor_bits)
        elif config.weight_qat == "int4_native":
            #: `native_int4ize` swaps only `nn.Linear`; the FFN factor pair is a
            #: `FactorLinear`, so the four-bit body needs its own arm or the factors
            #: would train on their fp32 shadows while the file anchor charges them.
            #: The width is 4 by construction here, not read from `factor_bits`:
            #: this arm also serves `hi_precision_blocks`, whose global config
            #: declares the ternary width for the blocks past the first.
            lowbit.native_int4ize(self)
            tsct.native_ternarize(self, bits=4)

    def forward(
        self,
        x: torch.Tensor,
        counters: Counters | None = None,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """`x [batch, seq, d_model]` in, the residual stream out, same shape."""
        return self.run(x, counters, positions=positions)[0]

    def run(
        self,
        x: torch.Tensor,
        counters: Counters | None = None,
        state0: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """The residual stream and, for a KDA slot, the new recurrent state.

        `state0` bootstraps the KDA carry; a GQA slot has no state and returns
        `None`, so the caller can thread one list over a mixed stack.  `positions`
        carries the original index of a compacted sequence into GQA's RoPE.
        """
        normed = self.norm1(x, counters)
        if isinstance(self.attn, KDA):
            attn_out, state = self.attn.run(normed, counters, state0=state0)
        else:
            attn_out, state = self.attn(normed, counters, positions=positions), None
        x, normed = fused.residual_norm(x, attn_out, self.norm2.weight, self.norm2.eps, counters)
        return cast(torch.Tensor, x + self.mlp(normed, counters)), state

    def run_pure(
        self,
        x: torch.Tensor,
        counters: Counters | None = None,
        state0: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """The block as a map, not a residual write: `mlp(norm2(attn(norm1(x))))`.

        A residual block has Jacobian `I + J_branch`, which cannot fall below one while the
        branch has a positive gain; three attempts to bound it on our checkpoints all left
        the pass map at 1.10. This form drops the identity term, so the Jacobian is the
        branch's own and can be kept below one by construction.
        """
        normed = self.norm1(x, counters)
        if isinstance(self.attn, KDA):
            attn_out, state = self.attn.run(normed, counters, state0=state0)
        else:
            attn_out, state = self.attn(normed, counters), None
        out = self.mlp(self.norm2(attn_out), counters)
        return cast(torch.Tensor, out * self.pure_scale), state

    def project_kv(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """First-pass keys and values for recursive KV sharing (GQA only)."""
        if not isinstance(self.attn, GQA) or self.attn.parallax:
            raise LoudError(
                "recursive KV sharing needs plain GQA",
                "a KDA block keeps a recurrent state and Parallax adds a probe; run MoR on GQA",
            )
        return self.attn.project_kv(self.norm1(x))

    def forward_with_kv(
        self,
        x: torch.Tensor,
        kv: tuple[torch.Tensor, torch.Tensor],
        positions: torch.Tensor,
        counters: Counters | None = None,
    ) -> torch.Tensor:
        """Run the block with queries `x` attending to first-pass `kv`."""
        if not isinstance(self.attn, GQA) or self.attn.parallax:
            raise LoudError(
                "recursive KV sharing needs plain GQA",
                "a KDA block cannot attend to a cached K/V pair and Parallax adds a "
                "probe; run MoR on GQA",
            )
        attn_out = self.attn.attend_from(self.norm1(x, counters), kv, positions, counters)
        x, normed = fused.residual_norm(x, attn_out, self.norm2.weight, self.norm2.eps, counters)
        return cast(torch.Tensor, x + self.mlp(normed, counters))
