"""One decoder layer: `x + attn(norm1(x))`, then `x + ffn(norm2(x))` (pre-norm).

RMSNorm (Zhang & Sennrich 2019, arXiv:1910.07467): `x*rsqrt(mean(x^2)+eps)*g`.
SwiGLU (Shazeer 2020, arXiv:2002.05202): `down(silu(gate)*up)`; `"situ"` swaps the gate
at the same parameters. Residual writes draw N(0, (0.02/sqrt(2L))^2).
"""

from __future__ import annotations

from typing import Any, cast

import torch
from dormouse_core.counters import Counters
from dormouse_core.errors import LoudError
from torch import nn

from ..config import ATTENTION_KINDS, FFN_ACTS, ModelConfig
from . import fused, lowbit, lowbit_mm, packed, quant, tsct
from .gqa import GQA
from .kda import KDA
from .moe import MoEFFN

__all__ = ["Block", "RMSNorm", "SwiGLU"]

#: Three classes, declared because a block is defined by its two halves.
__concepts__ = ("RMSNorm", "SwiGLU", "Block")

#: One eps for every norm in the stack.
EPS = 1e-6

#: Std of the atom projections.
INIT_STD = 0.02

#: Columns of `d_ffn` per tiled factor-GLU pass. Two 8192x512 bf16 tiles are
#: 16.8 MB, inside the L2 of every card this trains on, so a tile is written and
#: read back without an HBM round trip; the full `[tokens, d_ffn]` pair never exists.
GLU_TILE = 512

#: Proof counter: the tiled factor epilogue ran for this many output elements.
FACTOR_GLU = "factor_glu_tiled"


class _FactorGlu(torch.autograd.Function):
    """``silu((x@u_g)@v_g) * ((x@u_u)@v_u)`` tiled over ``d_ffn``.

    Forward writes each output tile from transient gate/up tiles; backward
    recomputes them from the saved ``x@u`` operands and writes the four factor
    gradients directly. The ``[tokens, d_ffn]`` gate/up and their two adjoints
    never exist, which is what the dense packed epilogue buys; the tile width is
    what keeps the transient in cache.
    """

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        u_g: torch.Tensor,
        v_g: torch.Tensor,
        u_u: torch.Tensor,
        v_u: torch.Tensor,
        tile: int,
        counters: Counters | None,
    ) -> torch.Tensor:
        flat = x.reshape(-1, x.shape[-1])
        xu_g = flat @ u_g
        xu_u = flat @ u_u
        out = torch.empty(flat.shape[0], v_g.shape[1], device=x.device, dtype=x.dtype)
        for start in range(0, v_g.shape[1], tile):
            stop = min(start + tile, v_g.shape[1])
            gate = xu_g @ v_g[:, start:stop]
            up = xu_u @ v_u[:, start:stop]
            out[:, start:stop] = fused.glu(gate, up)
        if counters is not None:
            counters.count(FACTOR_GLU, out.numel())
        ctx.save_for_backward(flat, xu_g, xu_u, u_g, u_u, v_g, v_u)
        ctx.tile, ctx.shape, ctx.counters = tile, x.shape, counters
        return out.view(*x.shape[:-1], v_g.shape[1])

    @staticmethod
    def backward(ctx: Any, dout: torch.Tensor | None) -> tuple[torch.Tensor | None, ...]:
        if dout is None:
            return (None,) * 7
        flat, xu_g, xu_u, u_g, u_u, v_g, v_u = ctx.saved_tensors
        d = dout.reshape(-1, dout.shape[-1])
        dxu_g = torch.zeros_like(xu_g)
        dxu_u = torch.zeros_like(xu_u)
        dv_g = torch.zeros_like(v_g)
        dv_u = torch.zeros_like(v_u)
        for start in range(0, v_g.shape[1], ctx.tile):
            stop = min(start + ctx.tile, v_g.shape[1])
            gate = xu_g @ v_g[:, start:stop]
            up = xu_u @ v_u[:, start:stop]
            sig = torch.sigmoid(gate)
            ds = d[:, start:stop]
            d_gate = ds * up * sig * (1.0 + gate * (1.0 - sig))
            d_up = ds * gate * sig
            dv_g[:, start:stop] = xu_g.T @ d_gate
            dv_u[:, start:stop] = xu_u.T @ d_up
            dxu_g += d_gate @ v_g[:, start:stop].T
            dxu_u += d_up @ v_u[:, start:stop].T
        dx = torch.addmm(dxu_u @ u_u.T, dxu_g, u_g.T).view(ctx.shape)
        if ctx.counters is not None:
            ctx.counters.count(FACTOR_GLU + "_bwd", d.numel())
        return dx, flat.T @ dxu_g, dv_g, flat.T @ dxu_u, dv_u, None, None


class RMSNorm(nn.Module):
    """`x * rsqrt(mean(x^2) + eps) * g`, with a learnable gain initialised to 1."""

    def __init__(self, d_model: int, eps: float = EPS) -> None:
        """Build the gain."""
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor, counters: Counters | None = None) -> torch.Tensor:
        """Normalise the last axis in fp32, returning the input's dtype (one fused call)."""
        return fused.norm(x, self.weight, self.eps, counters)


class SwiGLU(nn.Module):
    """`down(silu(gate(x)) * up(x))`: the parameter-neutral dense FFN.

    `rank > 0` stores each matrix as the factor pair `u*v`; `rank=0` is the dense
    `nn.Linear` arm, at the same draw and the same output variance.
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
        """`x [batch, seq, d_model]` -> the FFN write, same shape."""
        # Dense arm only: the epilogue consumes separate dense weight tensors, so an
        # exact `nn.Linear` gate/up pair (rank=0, bias-free) at act="swiglu" goes
        # through it with no repacking. Factorised, quantised (the class-swapped
        # `Native*Linear` arms) and `situ` keep the materialising chain.
        if (
            self.act == "swiglu"
            and type(self.gate) is tsct.NativeFactorLinear
            and type(self.up) is tsct.NativeFactorLinear
            and self.gate.bits == 2
            and self.up.bits == 2
            and not packed.enabled_for(x)
            and not lowbit_mm.enabled()
        ):
            hidden = _FactorGlu.apply(
                x,
                self.gate.u_code(),
                self.gate.v_code(),
                self.up.u_code(),
                self.up.v_code(),
                GLU_TILE,
                counters,
            )
            return cast(torch.Tensor, self.down(hidden))
        if (
            self.act == "swiglu"
            and type(self.gate) is nn.Linear
            and type(self.up) is nn.Linear
            and self.gate.bias is None
            and self.up.bias is None
        ):
            hidden = fused.glu_gate_up(x, self.gate.weight, self.up.weight, counters)
        else:
            gate = self.gate(x)
            hidden = fused.glu(gate, self.up(x), counters, act=self.act)
        return cast(torch.Tensor, self.down(hidden))


class Block(nn.Module):
    """`x + attn(norm1(x))`, then `x + ffn(norm2(x))`.

    `kind` selects the attention slot: `gqa` is the dense baseline, `kda` is the
    diagonal-decay delta rule. The rest of the layer is identical, so a pattern
    is an A/B over one mechanism instead of two architectures.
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
        #: measured Lipschitz constant is below the target. A plain float, not a
        #: buffer, so the state dict and every older checkpoint stay exactly as-is.
        self.pure_scale = 1.0
        self.norm1 = RMSNorm(config.d_model)
        self.attn: GQA | KDA
        #: Recorded so a loop pass can run the full-attention layers less often
        #: than the linear ones: their KV is what costs memory and time per pass.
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
            )
        self.norm2 = RMSNorm(config.d_model)
        self.mlp: SwiGLU | MoEFFN
        if config.moe_experts:
            self.mlp = MoEFFN(
                config.d_model,
                config.d_ffn,
                experts=config.moe_experts,
                top_k=config.moe_topk,
                shared=config.moe_shared,
                act=config.ffn_act,
                write_std=write_std,
                dispatch=config.moe_dispatch,
                capacity=config.moe_capacity,
                expert_ffn=config.moe_expert_ffn,
            )
        else:
            self.mlp = SwiGLU(
                config.d_model,
                config.d_ffn,
                rank=config.ffn_tsct_rank,
                act=config.ffn_act,
                write_std=write_std,
            )
        if config.weight_qat == "ternary_native":
            quant.native_ternarize(self)
            tsct.native_ternarize(self, bits=config.factor_bits)
        elif config.weight_qat == "int4_native":
            #: `native_int4ize` swaps only `nn.Linear`; the FFN factor pair is a
            #: `FactorLinear`, so the four-bit body needs its own arm. `factor_bits`
            #: is the width validation pins to 4 here, so build and accounting agree.
            lowbit.native_int4ize(self)
            tsct.native_ternarize(self, bits=config.factor_bits)

    def _branch(
        self,
        normed: torch.Tensor,
        counters: Counters | None,
        state0: torch.Tensor | None,
        positions: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """The attention write and, for a KDA slot, the new recurrent state."""
        if isinstance(self.attn, KDA):
            return self.attn.run(normed, counters, state0=state0)
        return self.attn(normed, counters, positions=positions), None

    def forward(
        self,
        x: torch.Tensor,
        counters: Counters | None = None,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """`x [batch, seq, d_model]` in, the residual stream out, same shape."""
        return self.run(x, counters, positions=positions)[0]

    def run_parts(
        self,
        x: torch.Tensor,
        counters: Counters | None = None,
        state0: torch.Tensor | None = None,
        *,
        attn_in: torch.Tensor | None = None,
        mlp_in: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """The two sublayer writes and, for KDA, the new state.

        `attn_in`/`mlp_in`, when given, replace the streams the sublayers read
        (the AttnRes depth/message mix, `loops.AttnResLoop`); the writes are
        still `attn(norm1(attn_in))` and `mlp(norm2(mlp_in))`. With neither
        given this is exactly the plain pre-norm block: the MLP reads the
        fused residual-norm of `x + attn_out`, so `run` below is unchanged.
        """
        _, attn_out, mlp_out, state = self._parts(x, counters, state0, attn_in, mlp_in, None)
        return attn_out, mlp_out, state

    def _parts(
        self,
        x: torch.Tensor,
        counters: Counters | None,
        state0: torch.Tensor | None,
        attn_in: torch.Tensor | None,
        mlp_in: torch.Tensor | None,
        positions: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """`run_parts` plus the plain residual stream when the MLP reads it.

        The fused `residual_norm` runs once on the plain path and `run` uses
        its first output, so the plain block is the same kernel sequence
        (and the same counter) as before the tap existed.
        """
        attn_src = x if attn_in is None else attn_in
        attn_out, state = self._branch(self.norm1(attn_src, counters), counters, state0, positions)
        residual: torch.Tensor | None = None
        if mlp_in is None:
            residual, normed = fused.residual_norm(
                x, attn_out, self.norm2.weight, self.norm2.eps, counters
            )
        else:
            normed = self.norm2(mlp_in, counters)
        mlp_out = cast(torch.Tensor, self.mlp(normed, counters))
        return residual, attn_out, mlp_out, state

    def run(
        self,
        x: torch.Tensor,
        counters: Counters | None = None,
        state0: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Residual stream and, for KDA, the new state (`state0` carries it in)."""
        residual, _, mlp_out, state = self._parts(x, counters, state0, None, None, positions)
        assert residual is not None
        return residual + mlp_out, state

    def attn_write(
        self,
        stream: torch.Tensor,
        counters: Counters | None = None,
        state0: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """`attn(norm1(stream))` and the KDA state: the write `run_parts` taps first.

        Split out because the AttnRes MLP read depends on this write through
        the block running sum, so one `run_parts` call cannot serve both
        sublayer reads; the plain path never calls this.
        """
        return self._branch(self.norm1(stream, counters), counters, state0, None)

    def mlp_write(self, stream: torch.Tensor, counters: Counters | None = None) -> torch.Tensor:
        """`mlp(norm2(stream))`: the write `run_parts` taps second (see `attn_write`)."""
        return cast(torch.Tensor, self.mlp(self.norm2(stream, counters), counters))

    def run_pure(
        self,
        x: torch.Tensor,
        counters: Counters | None = None,
        state0: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """The block as a map: `mlp(norm2(attn(norm1(x))))` (Jacobian has no `I` term)."""
        attn_out, state = self._branch(self.norm1(x, counters), counters, state0, None)
        out = self.mlp(self.norm2(attn_out), counters)
        return cast(torch.Tensor, out * self.pure_scale), state

    def _require_gqa(self, escape: str) -> GQA:
        """The plain-GQA slot recursive KV sharing needs, or a named refusal."""
        if not isinstance(self.attn, GQA):
            raise LoudError("recursive KV sharing needs plain GQA", escape)
        return self.attn

    def project_kv(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """First-pass keys and values for recursive KV sharing (GQA only)."""
        return self._require_gqa("a KDA block keeps a recurrent state; run plain GQA").project_kv(
            self.norm1(x)
        )

    def forward_with_kv(
        self,
        x: torch.Tensor,
        kv: tuple[torch.Tensor, torch.Tensor],
        positions: torch.Tensor,
        counters: Counters | None = None,
    ) -> torch.Tensor:
        """Run the block with queries `x` attending to first-pass `kv`."""
        attn = self._require_gqa("a KDA block cannot attend to a cached K/V pair; run plain GQA")
        attn_out = attn.attend_from(self.norm1(x, counters), kv, positions, counters)
        x, normed = fused.residual_norm(x, attn_out, self.norm2.weight, self.norm2.eps, counters)
        return cast(torch.Tensor, x + self.mlp(normed, counters))
