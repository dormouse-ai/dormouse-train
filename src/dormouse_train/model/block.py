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
from torch.utils.checkpoint import checkpoint

from ..config import ATTENTION_KINDS, FFN_ACTS, ModelConfig
from . import fused, lowbit, lowbit_mm, packed, quant, tsct
from .gqa import GQA
from .kda import KDA
from .moe import MoEFFN
from .msa2 import MSA2Attention
from .name_seed import paired_normal_, seeded_init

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
        init_seed: int = 0,
        init_name: str = "",
        paired_init: bool = False,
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
        if paired_init and rank == 0:
            #: Prefix-shared draws: width 523 keeps every weight of width 501.
            assert isinstance(self.gate, nn.Linear)
            assert isinstance(self.up, nn.Linear)
            assert isinstance(self.down, nn.Linear)
            paired_normal_(
                self.gate.weight,
                seed=init_seed,
                name=f"{init_name}.gate",
                std=INIT_STD,
                rows_vary=True,
            )
            paired_normal_(
                self.up.weight,
                seed=init_seed,
                name=f"{init_name}.up",
                std=INIT_STD,
                rows_vary=True,
            )
            paired_normal_(
                self.down.weight,
                seed=init_seed,
                name=f"{init_name}.down",
                std=write_std,
                rows_vary=False,
            )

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

    def __init__(
        self,
        config: ModelConfig,
        kind: str = "gqa",
        *,
        init_seed: int = 0,
        init_name: str = "block",
        paired_init: bool = False,
    ) -> None:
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
        self.kind = kind
        self.norm1 = RMSNorm(config.d_model)
        self.attn: GQA | KDA | MSA2Attention
        #: Per-layer pre-MoE residual tap (MSA2 2-layer lookahead); None when unused.
        self._residual_tap: list[torch.Tensor | None] | None = None
        self._layer_index = 0
        #: Recorded so a loop pass can run the full-attention layers less often
        #: than the linear ones: their KV is what costs memory and time per pass.
        self.is_gqa = kind != "kda"
        self.gqa_window = int(config.gqa_window)
        with seeded_init(init_seed, f"{init_name}.attn", enabled=paired_init):
            if kind == "kda":
                self.attn = KDA(
                    config.d_model,
                    config.n_heads,
                    config.head_dim,
                    n_kv_heads=config.n_kv_heads,
                    c_lat=config.c_lat or config.d_model,
                    chunk=config.kda_chunk,
                    gamma=config.kda_gamma,
                    decay_groups=config.kda_decay_groups,
                    write_std=write_std,
                )
            elif kind == "msa2":
                top_k = int(config.msa2_top_k) or (8 if config.seq_len <= 4096 else 16)
                self.attn = MSA2Attention(
                    config.d_model,
                    head_dim=256,
                    d_rope=64,
                    dv=192,
                    n_index_heads=8,
                    d_index=64,
                    block_size=64,
                    top_k=top_k,
                    pool_window=4,
                    max_seq=config.seq_len,
                    write_std=write_std,
                    kl_coeff=config.msa2_kl_coeff,
                    layer_index=0,
                )
            else:
                self.attn = GQA(
                    config.d_model,
                    config.n_heads,
                    config.n_kv_heads,
                    config.head_dim,
                    max_seq=config.seq_len + config.vision_tokens,
                    rope=config.rope,
                    write_std=write_std,
                )
        self.norm2 = RMSNorm(config.d_model)
        self.mlp: SwiGLU | MoEFFN
        if config.ffn_wide_swiglu:
            #: E=1 collapse: one SwiGLU at the summed width of the shared + routed pair.
            with seeded_init(init_seed, f"{init_name}.mlp", enabled=paired_init):
                self.mlp = SwiGLU(
                    config.d_model,
                    config.d_ffn + (config.moe_expert_ffn or config.d_ffn),
                    rank=config.ffn_tsct_rank,
                    act=config.ffn_act,
                    write_std=write_std,
                    init_seed=init_seed,
                    init_name=f"{init_name}.mlp",
                    paired_init=paired_init,
                )
        elif config.moe_experts:
            with seeded_init(init_seed, f"{init_name}.mlp", enabled=paired_init):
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
                    sg_top1=config.moe_sg_top1,
                    aux_alpha=config.moe_aux_alpha,
                    static_route=config.moe_hbs,
                    latent=config.moe_latent,
                    init_seed=init_seed,
                    init_name=f"{init_name}.mlp",
                    paired_init=paired_init,
                    weight_qat=config.weight_qat,
                    router_mean_beta=config.moe_router_mean_beta,
                    sg_controller=config.moe_sg_controller,
                    sinkhorn_t=config.moe_sinkhorn_t,
                    sinkhorn_iters=config.moe_sinkhorn_iters,
                    sg_cosine=config.moe_sg_cosine,
                    sg_no_ln=config.moe_sg_no_ln,
                    sg_temp=config.moe_sg_temp,
                    qb_ema=config.moe_qb_ema,
                    qb_every=config.moe_qb_every,
                    sign_eta=config.moe_sign_eta,
                    sign_eta_min=config.moe_sign_eta_min,
                    eta_decay_steps=config.moe_eta_decay_steps,
                    eta_sqrt_scale=config.moe_eta_sqrt_scale,
                    bias_soft=config.moe_bias_soft,
                    bias_decay=config.moe_bias_decay,
                    floor_alpha=config.moe_floor_alpha,
                    floor_kick=config.moe_floor_kick,
                    floor_ema=config.moe_floor_ema,
                )
        else:
            with seeded_init(init_seed, f"{init_name}.mlp", enabled=paired_init):
                self.mlp = SwiGLU(
                    config.d_model,
                    config.d_ffn,
                    rank=config.ffn_tsct_rank,
                    act=config.ffn_act,
                    write_std=write_std,
                    init_seed=init_seed,
                    init_name=f"{init_name}.mlp",
                    paired_init=paired_init,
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
        elif config.weight_qat == "nvfp4":
            #: Same dense projections as int4_native, read on the per-16 E4M3 grid.
            lowbit.native_nvfp4ize(self)
            tsct.native_ternarize(self, bits=config.factor_bits)

    def _branch(
        self,
        normed: torch.Tensor,
        counters: Counters | None,
        state0: Any,
        positions: torch.Tensor | None,
        carry: bool = False,
        attn_mask: torch.Tensor | None = None,
        n_visual: int = 0,
    ) -> tuple[torch.Tensor, Any]:
        """The attention write and the new state.

        KDA `(S, conv)`, GQA `(k_cache, v_cache)`, MSA2 `(c_view, k_pool_view)`:
        MSA2 carries its past rotated shared-KV blocks and pooled index keys so
        the block-sparse top-k selects across all previous chunks too.

        With a visual prefix (`n_visual > 0`), KDA is text-only: visual rows bypass the
        recurrent write and the text slice runs on text tokens alone; GQA receives the
        additive visual/text mask.
        """
        if isinstance(self.attn, KDA):
            text = normed[:, n_visual:] if n_visual else normed
            if isinstance(state0, tuple):
                s0, conv0 = state0
            else:
                s0, conv0 = state0, None
            y, new_s = self.attn.run(text, counters, s0, conv0)
            width = self.attn.conv.kernel_size[0] - 1
            projected = self.attn.project(text[:, -width:])
            if projected.shape[1] < width:
                if conv0 is not None:
                    projected = torch.cat((conv0, projected), dim=1)
                if projected.shape[1] < width:
                    pad = projected.new_zeros(
                        (projected.shape[0], width - projected.shape[1], self.attn.packed)
                    )
                    projected = torch.cat((pad, projected), dim=1)
            if n_visual:
                zeros = normed.new_zeros(normed.shape[0], n_visual, normed.shape[2])
                y = torch.cat((zeros, y), dim=1)
            return y, (new_s, projected[:, -width:])
        if carry:
            if attn_mask is not None:
                raise LoudError(
                    "vision attention mask does not combine with carried KV state",
                    "turn off the vision prefix on the carry/sleep path",
                )
            if isinstance(self.attn, MSA2Attention):
                y, state = self.attn.run(
                    normed,
                    counters,
                    state0 if isinstance(state0, tuple) else None,
                    positions,
                )
                return y, state
            y, state = self.attn.run(
                normed,
                counters,
                positions,
                state0 if isinstance(state0, tuple) else None,
                self.gqa_window,
            )
            return y, state
        if isinstance(self.attn, GQA):
            return (
                self.attn(
                    normed,
                    counters,
                    positions=positions,
                    window=self.gqa_window,
                    attn_mask=attn_mask,
                ),
                None,
            )
        if isinstance(self.attn, MSA2Attention):
            return (
                self.attn(normed, counters, positions=positions, attn_mask=attn_mask),
                None,
            )
        return self.attn(normed, counters, positions=positions), None

    def forward(
        self,
        x: torch.Tensor,
        counters: Counters | None = None,
        positions: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        n_visual: int = 0,
    ) -> torch.Tensor:
        """`x [batch, seq, d_model]` in, the residual stream out, same shape."""
        return self.run(x, counters, positions=positions, attn_mask=attn_mask, n_visual=n_visual)[0]

    def run_parts(
        self,
        x: torch.Tensor,
        counters: Counters | None = None,
        state0: Any = None,
        *,
        attn_in: torch.Tensor | None = None,
        mlp_in: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        carry: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, Any]:
        """The two sublayer writes and the new state (carried across chunks).

        `attn_in`/`mlp_in`, when given, replace the streams the sublayers read
        (the AttnRes depth/message mix, `loops.AttnResLoop`); the writes are
        still `attn(norm1(attn_in))` and `mlp(norm2(mlp_in))`. With neither
        given this is exactly the plain pre-norm block: the MLP reads the
        fused residual-norm of `x + attn_out`, so `run` below is unchanged.
        """
        _, attn_out, mlp_out, state = self._parts(
            x, counters, state0, attn_in, mlp_in, positions, carry
        )
        return attn_out, mlp_out, state

    def _parts(
        self,
        x: torch.Tensor,
        counters: Counters | None,
        state0: Any,
        attn_in: torch.Tensor | None,
        mlp_in: torch.Tensor | None,
        positions: torch.Tensor | None,
        carry: bool = False,
        attn_mask: torch.Tensor | None = None,
        n_visual: int = 0,
    ) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor, Any]:
        """`run_parts` plus the plain residual stream when the MLP reads it.

        The fused `residual_norm` runs once on the plain path and `run` uses
        its first output, so the plain block is the same kernel sequence
        (and the same counter) as before the tap existed.
        """
        attn_src = x if attn_in is None else attn_in
        attn_out, state = self._branch(
            self.norm1(attn_src, counters),
            counters,
            state0,
            positions,
            carry,
            attn_mask,
            n_visual,
        )
        residual: torch.Tensor | None = None
        if mlp_in is None:
            residual, normed = fused.residual_norm(
                x, attn_out, self.norm2.weight, self.norm2.eps, counters
            )
        else:
            normed = self.norm2(mlp_in, counters)
        mlp_out = cast(torch.Tensor, self.mlp(normed, counters))
        if self._residual_tap is not None:
            pre_moe = residual if residual is not None else x + attn_out.to(x.dtype)
            self._residual_tap[self._layer_index] = pre_moe.detach()
        return residual, attn_out, mlp_out, state

    def run_ckpt_mlp(
        self,
        x: torch.Tensor,
        counters: Counters | None = None,
        positions: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        n_visual: int = 0,
    ) -> torch.Tensor:
        """Attention eagerly (MSA2 keeps its KL/sparse activations), MLP checkpointed."""
        attn_out, _state = self._branch(
            self.norm1(x, counters), counters, None, positions, False, attn_mask, n_visual
        )
        residual, normed = fused.residual_norm(
            x, attn_out, self.norm2.weight, self.norm2.eps, counters
        )
        if self._residual_tap is not None:
            self._residual_tap[self._layer_index] = residual.detach()

        def mlp_only(value: torch.Tensor) -> torch.Tensor:
            return cast(torch.Tensor, self.mlp(value, counters))

        mlp_out = checkpoint(mlp_only, normed, use_reentrant=False)
        return residual + mlp_out

    def run(
        self,
        x: torch.Tensor,
        counters: Counters | None = None,
        state0: Any = None,
        positions: torch.Tensor | None = None,
        carry: bool = False,
        attn_mask: torch.Tensor | None = None,
        n_visual: int = 0,
    ) -> tuple[torch.Tensor, Any]:
        """Residual stream and the new state (`state0` carries it in)."""
        residual, _, mlp_out, state = self._parts(
            x,
            counters,
            state0,
            None,
            None,
            positions,
            carry,
            attn_mask,
            n_visual,
        )
        assert residual is not None
        return residual + mlp_out, state

    def attn_write(
        self,
        stream: torch.Tensor,
        counters: Counters | None = None,
        state0: Any = None,
        positions: torch.Tensor | None = None,
        carry: bool = False,
        *,
        normalized: bool = False,
    ) -> tuple[torch.Tensor, Any]:
        """`attn(norm1(stream))` and the new state: the write `run_parts` taps first.

        Split out because the AttnRes MLP read depends on this write through
        the block running sum, so one `run_parts` call cannot serve both
        sublayer reads; the plain path never calls this. `normalized=True`
        hands in the already normed stream (fused AttnRes mix+RMSNorm).
        """
        source = stream if normalized else self.norm1(stream, counters)
        return self._branch(source, counters, state0, positions, carry)

    def mlp_write(
        self,
        stream: torch.Tensor,
        counters: Counters | None = None,
        *,
        normalized: bool = False,
    ) -> torch.Tensor:
        """`mlp(norm2(stream))`: the write `run_parts` taps second (see `attn_write`)."""
        source = stream if normalized else self.norm2(stream, counters)
        return cast(torch.Tensor, self.mlp(source, counters))

    def run_pure(
        self,
        x: torch.Tensor,
        counters: Counters | None = None,
        state0: Any = None,
    ) -> tuple[torch.Tensor, Any]:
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
