"""Dense grouped-query attention with RoPE: the S1 baseline block.

THE MECHANISM (Vaswani et al. 2017 eq. 1; Ainslie et al. 2023 §2 for the grouping;
Su et al. 2021 eq. 1-3 for the rotation):

    q = W_q x            [batch, seq, n_heads,    head_dim]
    k = W_k x            [batch, seq, n_kv_heads, head_dim]
    v = W_v x            [batch, seq, n_kv_heads, head_dim]
    q, k = RoPE(q), RoPE(k)   # skipped when `rope=False` (NoPE)
    o_t  = softmax_{s<=t} (q_t · k_s / √head_dim) · v_s
    y    = W_o · o

Every query head reads one key/value head `h // (n_heads // n_kv_heads)`; SDPA's
`enable_gqa` performs the broadcast, so an 9/3 layer writes three times fewer K and
V rows without materialising the repeated copies.

CAUSALITY IS STRUCTURAL. `is_causal=True` masks every position after the query;
RoPE rotates by absolute position, so the mask alone ties `o_t` to `s <= t`.
`tests/test_model.py` moves the last token and checks every earlier logit.

THE ROTARY TABLE IS A BUFFER. It is a function of `(rope_base, head_dim, max_seq)`,
not learned state, so it is non-persistent: a checkpoint carrying it could only
disagree with the config.
"""

from __future__ import annotations

from typing import cast

import torch
from dormouse_core.counters import Counters
from dormouse_core.errors import LoudError
from torch import nn
from torch.nn import functional as F

from .parallax import parallax_attention

__all__ = ["GQA"]

#: Std of the query/key/value projections; the write projection takes the block's.
INIT_STD = 0.02

#: RoPE frequency base, unchanged from the paper.
ROPE_BASE = 10_000.0


class GQA(nn.Module):
    """Causal GQA: `W_o(SDPA(RoPE(W_q x), RoPE(W_k x), W_v x))`."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        head_dim: int,
        *,
        max_seq: int,
        rope: bool = True,
        rope_base: float = ROPE_BASE,
        write_std: float = INIT_STD,
        parallax: bool = False,
    ) -> None:
        """Build the projections and the position table.

        Refuses what dense GQA cannot run: a head split that does not tile the
        key/value heads, an odd `head_dim` (RoPE rotates pairs), and no positions.

        `parallax=True` adds the second query-side projection `W_R` of Parallax
        (arXiv:2605.29157). It is zero-initialised, so the layer starts as exact
        GQA; the first backward still gives `W_R` a non-zero gradient because the
        correction is linear in `r`.
        """
        super().__init__()
        if d_model < 1 or n_heads < 1 or head_dim < 2:
            raise LoudError(
                f"attention needs positive widths and head_dim >= 2, got "
                f"d_model={d_model}, n_heads={n_heads}, head_dim={head_dim}",
                "head_dim 1 has no pair for RoPE to rotate",
            )
        if n_kv_heads < 1 or n_heads % n_kv_heads:
            raise LoudError(
                f"n_heads={n_heads} does not tile {n_kv_heads} key/value heads",
                "GQA shares one key/value head among a whole number of query heads: "
                "pass n_kv_heads dividing n_heads (3 of 9 in the 100M recipe)",
            )
        if rope and head_dim % 2:
            raise LoudError(
                f"head_dim={head_dim} is odd: RoPE rotates pairs of channels",
                "use an even head_dim (64 in the 100M recipe), or rope=false",
            )
        if max_seq < 1:
            raise LoudError(
                f"max_seq={max_seq} holds no positions",
                "set max_seq to the window the run will train on",
            )
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.rope = rope
        self.d_kv = n_heads * head_dim
        self.scale = head_dim**-0.5
        self.max_seq = max_seq
        self.q_proj = nn.Linear(d_model, self.d_kv, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(self.d_kv, d_model, bias=False)
        for linear in (self.q_proj, self.k_proj, self.v_proj):
            nn.init.normal_(linear.weight, std=INIT_STD)
        nn.init.normal_(self.o_proj.weight, std=write_std)
        self.parallax = parallax
        if parallax:
            self.r_proj = nn.Linear(d_model, self.d_kv, bias=False)
            nn.init.zeros_(self.r_proj.weight)
        half = head_dim // 2
        freq = rope_base ** (-2.0 * torch.arange(half, dtype=torch.float32) / head_dim)
        pos = torch.arange(max_seq, dtype=torch.float32)
        angle = torch.outer(pos, freq)
        self.cos: torch.Tensor
        self.sin: torch.Tensor
        self.register_buffer("cos", angle.cos(), persistent=False)
        self.register_buffer("sin", angle.sin(), persistent=False)
        self._rope: dict[tuple[torch.dtype, str], tuple[torch.Tensor, torch.Tensor]] = {}

    def _tables(self, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the rotation tables at `dtype`, cast once per dtype and device."""
        key = (dtype, str(self.cos.device))
        tables = self._rope.get(key)
        if tables is None:
            tables = (self.cos.to(dtype), self.sin.to(dtype))
            self._rope[key] = tables
        return tables

    def forward(
        self,
        x: torch.Tensor,
        counters: Counters | None = None,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """`x [batch, seq, d_model]` → the attention write, same shape.

        `positions [batch, seq]` supplies the original index of every kept token, so a
        compacted sequence still rotates by its absolute position in the window.
        """
        batch, seq, _ = x.shape
        if seq > self.max_seq:
            raise LoudError(
                f"a {seq}-token forward exceeds max_seq={self.max_seq}: positions "
                "past the table have no rotation",
                f"train on <= {self.max_seq} tokens, or rebuild with a longer window",
            )
        if self.parallax:
            return self._parallax_forward(x, counters)
        q, k, v = self._project(x, positions)
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=True,
            scale=self.scale,
            enable_gqa=self.n_kv_heads != self.n_heads,
        )
        y = cast(
            torch.Tensor,
            self.o_proj(out.transpose(1, 2).reshape(batch, seq, self.d_kv)),
        )
        if counters is not None:
            counters.count("gqa_fwd", batch * seq)
        return y

    def _parallax_forward(self, x: torch.Tensor, counters: Counters | None) -> torch.Tensor:
        """Parallax write: the GQA path plus the `W_R` probe rotated like `q`."""
        batch, seq, _ = x.shape
        q, k, v = self._project(x)
        r = self.r_proj(x).view(batch, seq, self.n_heads, self.head_dim).transpose(1, 2)
        if self.rope:
            cos, sin = self._tables(x.dtype)
            cos, sin = cos[:seq], sin[:seq]
            r = self._rotate(r, cos, sin)
        out = parallax_attention(q, r, k, v, scale=self.scale)
        y = cast(
            torch.Tensor,
            self.o_proj(out.transpose(1, 2).reshape(batch, seq, self.d_kv)),
        )
        if counters is not None:
            counters.count("parallax_fwd", batch * seq)
        return y

    def _project(
        self, x: torch.Tensor, positions: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """`x` → rotated `q [b, h, s, d]` and `k, v` at `n_kv_heads`."""
        batch, seq, _ = x.shape
        q = self.q_proj(x).view(batch, seq, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, seq, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, seq, self.n_kv_heads, self.head_dim).transpose(1, 2)
        if not self.rope:
            return q, k, v
        if positions is None:
            cos, sin = self._tables(x.dtype)
            cos, sin = cos[:seq], sin[:seq]
        else:
            #: `[batch, seq, head_dim/2]`, then one singleton head axis to broadcast.
            cos, sin = self._tables(x.dtype)
            cos = cos[positions].unsqueeze(1)
            sin = sin[positions].unsqueeze(1)
        return self._rotate(q, cos, sin), self._rotate(k, cos, sin), v

    def project_kv(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Rotated keys and values `[batch, n_kv_heads, seq, head_dim]` for sharing."""
        batch, seq, _ = x.shape
        k = self.k_proj(x).view(batch, seq, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, seq, self.n_kv_heads, self.head_dim).transpose(1, 2)
        if not self.rope:
            return k, v
        cos, sin = self._tables(x.dtype)
        cos, sin = cos[:seq], sin[:seq]
        return self._rotate(k, cos, sin), v

    def attend_from(
        self,
        x: torch.Tensor,
        kv: tuple[torch.Tensor, torch.Tensor],
        positions: torch.Tensor,
        counters: Counters | None = None,
    ) -> torch.Tensor:
        """Queries at `positions` attend to cached `kv` of the first pass.

        `x [batch, q, d_model]` and `positions [batch, q]` hold original indices;
        `kv` is `[batch, n_kv_heads, seq, head_dim]` from `project_kv`. The mask
        keeps a query causal with respect to the cached sequence.
        """
        if self.parallax:
            raise LoudError(
                "recursive KV sharing needs the plain GQA path",
                "Parallax's correction is not carried by a K/V pair; run MoR on GQA",
            )
        batch, seq, _ = x.shape
        k, v = kv
        if positions.shape != (batch, seq):
            raise LoudError(
                f"positions {tuple(positions.shape)} do not match queries {tuple(x.shape)}",
                "one original position per query token",
            )
        if k.shape[0] != batch or v.shape[0] != batch:
            raise LoudError(
                f"cached KV batch={k.shape[0]} does not match queries batch={batch}",
                "share KV only inside one sequence batch",
            )
        q = self.q_proj(x).view(batch, seq, self.n_heads, self.head_dim).transpose(1, 2)
        if self.rope:
            cos = self.cos[positions].to(x.dtype).unsqueeze(1)
            sin = self.sin[positions].to(x.dtype).unsqueeze(1)
            q = self._rotate(q, cos, sin)
        key_pos = torch.arange(k.shape[-2], device=x.device)
        mask = (key_pos.view(1, 1, -1) <= positions.unsqueeze(-1)).unsqueeze(1)
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=mask,
            scale=self.scale,
            enable_gqa=self.n_kv_heads != self.n_heads,
        )
        y = cast(
            torch.Tensor,
            self.o_proj(out.transpose(1, 2).reshape(batch, seq, self.d_kv)),
        )
        if counters is not None:
            counters.count("gqa_fwd", batch * seq)
        return y

    @staticmethod
    def _rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """Rotate adjacent channel pairs of `x [b, h, t, head_dim]` by absolute position."""
        even, odd = x[..., 0::2], x[..., 1::2]
        return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)
