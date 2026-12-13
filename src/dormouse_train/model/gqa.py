"""Dense grouped-query attention with RoPE (Ainslie et al. 2023; Su et al. 2021).

    q = RoPE(W_q x), k = RoPE(W_k x), v = W_v x;  o_t = softmax_{s<=t}(q_t.k_s/sqrt(d)) v_s

Query head `h` reads kv head `h // (n_heads // n_kv_heads)` (SDPA `enable_gqa`,
no materialised copies). Causality is structural; the rotation table is a
non-persistent buffer, a function of `(rope_base, head_dim, max_seq)`.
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

INIT_STD = 0.02
ROPE_BASE = 10_000.0


def _rope_tables(
    rope_base: float, head_dim: int, max_seq: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """cos/sin tables `[max_seq, head_dim/2]`: pair `i` turns by `pos * base^(-2i/d)`."""
    half = head_dim // 2
    freq = rope_base ** (-2.0 * torch.arange(half, dtype=torch.float32) / head_dim)
    angle = torch.outer(torch.arange(max_seq, dtype=torch.float32), freq)
    return angle.cos(), angle.sin()


def _rotate_pairs(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate adjacent channel pairs of `x [..., head_dim]`; cos/sin broadcast over heads.

    Pair `(x_2i, x_2i+1)` maps to
    `(x_2i cos - x_2i+1 sin, x_2i sin + x_2i+1 cos)` per position.
    """
    even, odd = x[..., 0::2], x[..., 1::2]
    turned = torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1)
    return turned.flatten(-2)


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
                "GQA shares one key/value head among a whole number of query heads",
            )
        if rope and head_dim % 2:
            raise LoudError(
                f"head_dim={head_dim} is odd: RoPE rotates pairs of channels",
                "use an even head_dim, or rope=false",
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
            # Zero-init probe: the layer starts as exact GQA, and the first
            # backward still reaches W_R because the correction is linear in r.
            self.r_proj = nn.Linear(d_model, self.d_kv, bias=False)
            nn.init.zeros_(self.r_proj.weight)
        cos, sin = _rope_tables(rope_base, head_dim, max_seq)
        self.cos: torch.Tensor
        self.sin: torch.Tensor
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self._rope: dict[tuple[torch.dtype, str], tuple[torch.Tensor, torch.Tensor]] = {}

    # Kept public-by-use: decode.py rotates through this name.
    _rotate = staticmethod(_rotate_pairs)

    def _tables(self, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        """Rotation tables at `dtype`, cast once per (dtype, device)."""
        key = (dtype, str(self.cos.device))
        tables = self._rope.get(key)
        if tables is None:
            tables = (self.cos.to(dtype), self.sin.to(dtype))
            self._rope[key] = tables
        return tables

    def _slice(
        self, dtype: torch.dtype, seq: int, positions: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """cos/sin for `seq` steps, or gathered at `positions` with a head axis added."""
        cos, sin = self._tables(dtype)
        if positions is None:
            return cos[:seq], sin[:seq]
        return cos[positions].unsqueeze(1), sin[positions].unsqueeze(1)

    def forward(
        self,
        x: torch.Tensor,
        counters: Counters | None = None,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """`x [b,s,d_model]` -> write; `positions [b,s]` = original token indices."""
        batch, seq, _ = x.shape
        if seq > self.max_seq:
            raise LoudError(
                f"a {seq}-token forward exceeds max_seq={self.max_seq}",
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
        y = cast(torch.Tensor, self.o_proj(out.transpose(1, 2).reshape(batch, seq, self.d_kv)))
        if counters is not None:
            counters.count("gqa_fwd", batch * seq)
        return y

    def _parallax_forward(self, x: torch.Tensor, counters: Counters | None) -> torch.Tensor:
        """GQA path plus the `W_R` probe rotated like `q` (zero at init: exact GQA)."""
        batch, seq, _ = x.shape
        q, k, v = self._project(x)
        r = self.r_proj(x).view(batch, seq, self.n_heads, self.head_dim).transpose(1, 2)
        if self.rope:
            cos, sin = self._slice(x.dtype, seq)
            r = _rotate_pairs(r, cos, sin)
        out = parallax_attention(q, r, k, v, scale=self.scale)
        y = cast(torch.Tensor, self.o_proj(out.transpose(1, 2).reshape(batch, seq, self.d_kv)))
        if counters is not None:
            counters.count("parallax_fwd", batch * seq)
        return y

    def _project(
        self, x: torch.Tensor, positions: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """`x` -> rotated `q [b, h, s, d]`, rotated `k` and `v` at `n_kv_heads`."""
        batch, seq, _ = x.shape
        q = self.q_proj(x).view(batch, seq, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, seq, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, seq, self.n_kv_heads, self.head_dim).transpose(1, 2)
        if not self.rope:
            return q, k, v
        cos, sin = self._slice(x.dtype, seq, positions)
        return _rotate_pairs(q, cos, sin), _rotate_pairs(k, cos, sin), v

    def project_kv(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Rotated keys and values `[batch, n_kv_heads, seq, head_dim]` for sharing."""
        batch, seq, _ = x.shape
        if seq > self.max_seq:
            raise LoudError(
                f"a {seq}-token forward exceeds max_seq={self.max_seq}",
                f"train on <= {self.max_seq} tokens, or rebuild with a longer window",
            )
        k = self.k_proj(x).view(batch, seq, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, seq, self.n_kv_heads, self.head_dim).transpose(1, 2)
        if not self.rope:
            return k, v
        cos, sin = self._slice(x.dtype, seq)
        return _rotate_pairs(k, cos, sin), v

    def attend_from(
        self,
        x: torch.Tensor,
        kv: tuple[torch.Tensor, torch.Tensor],
        positions: torch.Tensor,
        counters: Counters | None = None,
    ) -> torch.Tensor:
        """Queries at `positions` attend causally to cached `kv` from a first pass."""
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
        if (
            k.ndim != 4
            or v.ndim != 4
            or k.shape != v.shape
            or k.shape[1] != self.n_kv_heads
            or k.shape[-1] != self.head_dim
        ):
            raise LoudError(
                f"cached KV shapes k={tuple(k.shape)} v={tuple(v.shape)} do not match "
                f"n_kv_heads={self.n_kv_heads}, head_dim={self.head_dim}",
                "share KV projected by this layer's project_kv",
            )
        if positions.numel():
            lo, hi = int(positions.min()), int(positions.max())
            if lo < 0 or hi >= self.max_seq:
                raise LoudError(
                    f"positions out of range: min={lo}, max={hi} for max_seq={self.max_seq}",
                    f"keep every position in [0, {self.max_seq})",
                )
        q = self.q_proj(x).view(batch, seq, self.n_heads, self.head_dim).transpose(1, 2)
        if self.rope:
            cos, sin = self._slice(x.dtype, seq, positions)
            q = _rotate_pairs(q, cos, sin)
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
        y = cast(torch.Tensor, self.o_proj(out.transpose(1, 2).reshape(batch, seq, self.d_kv)))
        if counters is not None:
            counters.count("gqa_fwd", batch * seq)
        return y
