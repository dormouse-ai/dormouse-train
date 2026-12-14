"""Kimi Delta Attention: delta rule with per-channel diagonal decay.

Per head (Kimi Linear eq. 1; Gated DeltaNet 2412.06464 after DeltaNet):

    S_t = (I - beta_t k_t k_t^T) Diag(alpha_t) S_{t-1} + beta_t k_t v_t^T;  o_t = S_t^T q_t
    alpha_t = exp(-softplus(W_alpha x_t + b_alpha)) in (0,1)^d_k  (per channel)
    beta_t  = sigmoid(W_beta x_t) in (0,1);  q_t, k_t = L2Norm(Swish(ShortConv(W x_t)))

Chunk form (`a_t = prod_{i<=t} alpha_i` in a chunk; A strictly lower, unit diag):
    A[t,i] = beta_t <a_t . k_t, k_i / a_i>;  y = A^-1 Diag(beta)(v - (a.k) S_0)
    o_t = (a_t.q_t) S_0 + sum_{i<=t} <a_t.q_t, k_i/a_i> y_i
    S_C = Diag(a_C) S_0 + sum_i Diag(a_C/a_i) k_i y_i^T

Ratios are exps of log-decays in one tile of at most `GAMMA_WINDOW` (32), so `1/a` and
`1/a^2` stay representable; `alpha` clamps at a floor keeping both. The window caps
arithmetic, not the model (64 = two 32 carries, exact). Backends: eager + fused FLA.
"""

from __future__ import annotations

from typing import cast

import torch
from dormouse_core.counters import Counters
from dormouse_core.errors import LoudError
from torch import nn

from . import scalars
from .kda_fla import _chunk_kda_fla, fla_requested
from .projections import PROJ_STD, LatentProjections

__all__ = ["KDA", "fla_requested"]

#: Per-channel decay bias at init: alpha ~= 0.982/step, ~38-token half-life.
A_BIAS_INIT = -4.0
#: Absolute decay floor; `representable_alpha_floor` raises it per chunk.
ALPHA_FLOOR = 1e-6
#: Longest ratio window whose `1/a^2` gradient still fits fp32 at the floor.
GAMMA_WINDOW = 32


def representable_alpha_floor(chunk: int) -> float:
    """Smallest per-token decay whose `chunk`-long product stays representable."""
    if chunk < 1:
        raise ValueError(f"chunk must be >= 1, got {chunk}")
    decay = (2.0 * float(torch.finfo(torch.float32).tiny)) ** (1.0 / chunk)
    return float(max(ALPHA_FLOOR, decay))


def backward_alpha_floor(window: int) -> float:
    """Smallest per-token decay whose `window`-long product keeps `1/a^2` finite."""
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")
    max_fp32 = float(torch.finfo(torch.float32).max)
    return float(max(ALPHA_FLOOR, (2.0 / max_fp32**0.5) ** (1.0 / window)))


class KDA(LatentProjections):
    """Chunkwise KDA: `W_proj(gate . RMSNorm(chunk_delta_rule(q, k, v, alpha, beta)))`."""

    _alpha_floor_hit: torch.Tensor
    _alpha_floor_seen: torch.Tensor

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        head_dim: int,
        *,
        n_kv_heads: int | None = None,
        c_lat: int | None = None,
        chunk: int = 64,
        gamma: int = 0,
        conv_width: int = 4,
        delta: bool = True,
        decay: bool = True,
        write_std: float = PROJ_STD,
        device: torch.device | str | None = None,
    ) -> None:
        """Projections, short conv, gates. `delta=False`/`decay=False` are refused."""
        super().__init__(
            d_model, n_heads, head_dim, n_kv_heads=n_kv_heads, c_lat=c_lat, device=device
        )
        if not delta:
            raise LoudError(
                "KDA(delta=False): the delta rule is not a switch, it is the mechanism",
                "keep delta=True; a plain accumulation is linear attention, another arm",
            )
        if not decay:
            raise LoudError(
                "KDA(decay=False): without Diag(alpha_t) this is not Kimi Delta Attention",
                "keep decay=True; an undecayed recurrence is Gated DeltaNet with alpha=1",
            )
        if chunk < 1:
            raise LoudError(
                f"chunk={chunk} holds no positions",
                "one chunk is the smallest unit the chunkwise form can run; 64 is the recipe",
            )
        if conv_width < 2:
            raise LoudError(
                f"conv_width={conv_width}: a short conv of one tap is a scale",
                "use 4 (Kimi's ShortConv), or drop the conv if that is the arm you mean",
            )
        self.chunk = chunk
        self._masks: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = {}
        if gamma < 0 or gamma > chunk:
            raise LoudError(
                f"kda_gamma={gamma} is outside 0..chunk={chunk}",
                "use 0 for the legacy window, or a divisor of kda_chunk",
            )
        if gamma and chunk % gamma:
            raise LoudError(
                f"kda_gamma={gamma} does not tile kda_chunk={chunk}",
                "the ratio window must divide the nominal chunk",
            )
        self.gamma = gamma if gamma else min(chunk, GAMMA_WINDOW)
        self.alpha_floor = max(representable_alpha_floor(chunk), backward_alpha_floor(self.gamma))
        self.activation = nn.SiLU()
        self.conv = nn.Conv1d(  # depthwise, left-padded, on packed q|k|v width
            self.packed,
            self.packed,
            conv_width,
            groups=self.packed,
            padding=conv_width - 1,
            device=device,
        )
        self.a_down = nn.Linear(d_model, head_dim, bias=False, device=device)
        self.a_up = nn.Linear(head_dim, self.d_kv, bias=False, device=device)
        self.a_bias = nn.Parameter(torch.full((n_heads, head_dim), A_BIAS_INIT, device=device))
        self.register_buffer(
            "_alpha_floor_hit", torch.zeros((), dtype=torch.bool, device=device), persistent=False
        )
        self.register_buffer(
            "_alpha_floor_seen",
            torch.zeros((), dtype=torch.bool, device=device),
            persistent=False,
        )
        self.beta = nn.Linear(d_model, n_heads, bias=True, device=device)
        self.gate = nn.Linear(d_model, self.d_kv, bias=False, device=device)
        self.head_norm = nn.Parameter(torch.ones(head_dim, device=device))
        self.proj = nn.Linear(self.d_kv, d_model, bias=False, device=device)
        for linear in (self.a_down, self.a_up, self.gate, self.beta):
            nn.init.normal_(linear.weight, std=PROJ_STD)
        nn.init.zeros_(self.beta.bias)
        nn.init.normal_(self.conv.weight, std=PROJ_STD)
        nn.init.normal_(self.proj.weight, std=write_std)

    def extra_repr(self) -> str:
        return f"chunk={self.chunk}, " + super().extra_repr()

    def forward(
        self,
        x: torch.Tensor,
        counters: Counters | None = None,
        state0: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """`x [batch, seq, d_model]` -> attention write, same shape."""
        return self.run(x, counters, state0)[0]

    def run(
        self,
        x: torch.Tensor,
        counters: Counters | None = None,
        state0: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Write plus final state `S_T` per head (`state0=None` is the zero state)."""
        batch, seq, _ = x.shape
        if seq % self.chunk:
            raise LoudError(
                f"a {seq}-token forward does not tile chunk={self.chunk}: "
                f"{seq % self.chunk} tokens are left over",
                f"pad the window to a multiple of {self.chunk}, or build KDA with a "
                "chunk that divides it",
            )
        q, k, v, alpha, beta = self._project(x)
        # Per-forward clamp report. The flag is device-side; this host read is
        # skipped while a CUDA graph captures, and the sticky copy is what
        # eval-boundary reporting reads, so no step depends on this sync.
        capturing = torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
        if not capturing and bool(self._alpha_floor_hit):
            if counters is not None:
                counters.count("alpha_clamped")
            self._alpha_floor_hit.zero_()
        # One state per query head: shared kv heads broadcast to their readers.
        groups = self.n_heads // self.n_kv_heads
        if groups > 1:
            k = k.repeat_interleave(groups, dim=2)
            v = v.repeat_interleave(groups, dim=2)
        out, state = self._chunkwise(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            alpha.transpose(1, 2),
            beta.transpose(1, 2),
            counters=counters,
            state0=state0,
        )
        y = self._write(x, out.transpose(1, 2))
        if counters is not None:
            counters.count("kda_fwd", batch * seq)
            counters.count("kda_chunks", batch * (seq // self.chunk))
            if y.requires_grad:
                # Typed public API; `Tensor.register_hook` is unannotated in torch 2.15.
                torch.autograd.graph.register_multi_grad_hook(
                    [y], lambda _grad: counters.count("kda_bwd", batch * seq), mode="any"
                )
        return y, state

    def recurrent(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        state0: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Eq. 1 verbatim. Kernels shapes: `q,k,v,alpha [b,h,s,d]`, `beta [b,h,s]`."""
        batch, heads, seq, width = q.shape
        state = q.new_zeros(batch, heads, width, width) if state0 is None else state0
        out = []
        for t in range(seq):
            kt = k[:, :, t]
            step = beta[:, :, t].view(batch, heads, 1, 1)
            state = state * alpha[:, :, t].unsqueeze(-1)
            state = state - step * kt.unsqueeze(-1) * (kt.unsqueeze(-2) @ state)
            state = state + step * kt.unsqueeze(-1) * v[:, :, t].unsqueeze(-2)
            out.append(torch.einsum("bhdv,bhd->bhv", state, q[:, :, t]))
        return torch.stack(out, dim=2), state

    def _project(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """`x` -> q,k,v [b,s,h,d], alpha [b,s,h,d], beta [b,s,h] (kv at n_kv)."""
        batch, seq, _ = x.shape
        packed = self.project(x).transpose(1, 2)
        packed = self.activation(self.conv(packed)[..., :seq]).transpose(1, 2)
        q, k, v = self.split(packed)
        q = nn.functional.normalize(q, dim=-1, eps=1e-6)
        k = nn.functional.normalize(k, dim=-1, eps=1e-6)
        # Decay in fp32 before anything rounds it; a fp64 anchor stays fp64.
        with torch.autocast("cuda", enabled=False), torch.autocast("cpu", enabled=False):
            work_x = x.to(torch.float32) if x.dtype in (torch.bfloat16, torch.float16) else x
            work = (
                self.a_up(self.activation(self.a_down(work_x))).view(
                    batch, seq, self.n_heads, self.head_dim
                )
                + self.a_bias
            )
            alpha = torch.exp(-nn.functional.softplus(work))
        floor = scalars.scalar(self.alpha_floor, alpha)
        hit = (alpha < floor).any()
        self._alpha_floor_hit = self._alpha_floor_hit | hit
        self._alpha_floor_seen = self._alpha_floor_seen | hit
        alpha = alpha.clamp_min(floor)
        return q, k, v, alpha, torch.sigmoid(self.beta(x))

    def _write(self, x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        batch, seq, _ = x.shape
        normed = nn.functional.rms_norm(out, (self.head_dim,), self.head_norm, 1e-6)
        gated = normed * torch.sigmoid(self.gate(x)).view_as(normed)
        return cast(torch.Tensor, self.proj(gated.reshape(batch, seq, self.d_kv)))

    def _chunkwise(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        *,
        counters: Counters | None = None,
        state0: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Batched chunk form; only the state carry is sequential."""
        batch, heads, _, _ = q.shape
        tile = self.gamma
        if q.shape[2] % tile:
            raise LoudError(
                f"a {q.shape[2]}-token forward does not tile chunk={tile}: "
                f"{q.shape[2] % tile} tokens are left over",
                f"pad the window to a multiple of {tile}, or build KDA with a "
                "chunk that divides it",
            )
        if (
            state0 is None
            and fla_requested()
            and q.is_cuda
            and q.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and self.chunk in (32, 64)
        ):
            if counters is not None:
                counters.count("kda_fla", q.shape[0] * q.shape[2])
            return _chunk_kda_fla(q, k, v, alpha, beta, chunk=self.chunk)
        if state0 is not None and fla_requested() and q.is_cuda and counters is not None:
            counters.count("kda_eager_for_state", q.shape[0] * q.shape[2])
        count = q.shape[2] // tile

        def split(t: torch.Tensor) -> torch.Tensor:
            return t.reshape(*t.shape[:2], count, tile, t.shape[-1])

        core = (split(q), split(k), split(v), split(alpha), beta.reshape(batch, heads, count, tile))
        # Eager core in the same fp32 arithmetic as the fused solve.
        with torch.autocast("cuda", enabled=False), torch.autocast("cpu", enabled=False):
            written, state = self._chunks(*core, state0=state0)
        return written.reshape(batch, heads, -1, written.shape[-1]), state

    def _chunks(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        *,
        state0: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Eq. 2-9 over all chunks; decay is exp of summed logs, never a reciprocal."""
        work = torch.promote_types(q.dtype, torch.float32)
        out_dtype = q.dtype
        if q.dtype != work:
            q, k, v, alpha, beta = (t.to(work) for t in (q, k, v, alpha, beta))
        tile = q.shape[-2]
        masks = self._masks.get((tile, str(q.device)))
        if masks is None:
            incl = torch.tril(torch.ones(tile, tile, dtype=torch.bool, device=q.device))
            masks = (incl, torch.tril(incl, -1))
            self._masks[(tile, str(q.device))] = masks
        incl, strict = masks
        cs = torch.cumsum(alpha.log(), dim=-2)
        a = torch.exp(cs)
        divided = k * torch.exp(-cs)
        keyed = a * k
        as_query = a * q
        dt = divided.transpose(-1, -2)
        gram = (keyed @ dt).masked_fill(~strict, 0.0)
        qk = (as_query @ dt).masked_fill(~incl, 0.0)
        carried = k * torch.exp(cs[..., -1:, :] - cs)
        last = a[..., -1, :]
        width = q.shape[-1]
        state = q.new_zeros(*q.shape[:2], width, width) if state0 is None else state0.to(work)
        out: list[torch.Tensor] = []
        #: One view per chunk, hoisted: `t[..., i, :, :]` inside the loop is a
        #: SelectBackward per chunk whose backward scatters into a zero-filled
        #: full-size tensor (Memset + add per select, thousands per step).
        #: `unbind` backward is one stack per tensor instead.
        betas = beta.unbind(-2)
        grams = gram.unbind(-3)
        keyeds = keyed.unbind(-3)
        values = v.unbind(-3)
        queries = qk.unbind(-3)
        as_queries = as_query.unbind(-3)
        carries = carried.unbind(-3)
        lasts = last.unbind(-2)
        for i in range(q.shape[-3]):
            step = betas[i][..., None]
            pseudo = torch.linalg.solve_triangular(
                step * grams[i],
                step * (values[i] - keyeds[i] @ state),
                upper=False,
                unitriangular=True,
            )
            out.append(as_queries[i] @ state + queries[i] @ pseudo)
            state = lasts[i].unsqueeze(-1) * state + torch.einsum(
                "bhtd,bhtv->bhdv", carries[i], pseudo
            )
        written = torch.stack(out, dim=-3)
        return (
            written.to(out_dtype) if written.dtype != out_dtype else written,
            state.to(out_dtype) if state.dtype != out_dtype else state,
        )
