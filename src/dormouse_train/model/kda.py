"""Kimi Delta Attention: the delta rule with a per-channel diagonal decay.

THE MECHANISM, per head (Kimi Linear 2510.26692 eq. 1; Kimi K3 2607.24653 §3.1;
the rule itself is Gated DeltaNet 2412.06464 §2, after DeltaNet 2102.11174):

    S_t = (I - β_t k_t k_tᵀ) Diag(alpha_t) S_{t-1} + β_t k_t v_tᵀ     S_t ∈ R^{d_kxd_v}
    o_t = S_tᵀ q_t                                                    o_t ∈ R^{d_v}
    alpha_t = exp(-softplus(W_alpha x_t + b_alpha)) ∈ (0, 1)^{d_k}    per-channel decay
    β_t = sigmoid(W_β x_t) ∈ (0, 1)                                   write strength
    q_t, k_t = L2Norm(Swish(ShortConv(W_q x_t)))                      eq. 1's stability fix

Two things make this KDA and not linear attention, and both are load-bearing: the
DELTA RULE (`I - β k kᵀ` is the gradient step of `½‖Sᵀk_t - v_t‖²`, so the state is
corrected toward `k_t ↦ v_t` instead of merely accumulated) and the DECAY
`Diag(alpha_t)` on the key channels (Kimi's refinement of GDN's scalar gate, and the
reason this layer needs no RoPE). `delta=False` or `decay=False` is refused in
`__init__` rather than silently training something else.

THE CHUNK FORM. Chunks of C tokens: every product inside a chunk is a matmul and only
the state carry is sequential (Kimi eq. 2-9). With `a_t = ∏_{i≤t} alpha_i` the
cumulative decay inside a chunk, the unrolled state is

    S_t = Diag(a_t) S_0 + Σ_{i≤t} Diag(a_t / a_i) k_i y_iᵀ

and substituting it into eq. 1 gives a lower-triangular system for the "pseudo" values
`y` (Kimi eq. 4-7; their Γ^{i→r} ⊙ K is exactly (a_r / a_i) ⊙ k):

    A[t,i] = β_t ⟨a_t ⊙ k_t, k_i / a_i⟩   for i < t, unit diagonal
    y      = A⁻¹ · Diag(β) · (v - (a ⊙ k) S_0)
    o_t    = (a_t ⊙ q_t) S_0 + Σ_{i≤t} ⟨a_t ⊙ q_t, k_i / a_i⟩ y_i
    S_C    = Diag(a_C) S_0 + Σ_i Diag(a_C / a_i) k_i y_iᵀ

The Γ division stays INSIDE one tile of at most `GAMMA_WINDOW` (32) decays
(`0.982³² ≈ 0.56` at the init), so `1/a ≤ 1.8` in the trained regime and no exponent
range is reached. The bounds that matter are the tile's cumulative decay: the forward
needs `1/a_i` representable, and the backward needs its derivative `1/a_i²`
representable, which is the stronger condition (`a_i > 1/√max_float ≈ 1.8e-19`).
`alpha` is therefore clamped at the larger of the forward bound at the nominal chunk
and the backward bound at the Γ window; a channel faster than that forgets within a
token and cannot be represented by the chunk form at all. The clamp is counted, not
hidden. The 32-token window is arithmetic, not architecture: the chunked recurrence
is exact for any tile, so a `kda_chunk = 64` model runs the same function as two
carries.

`recurrent` is eq. 1 verbatim, one token at a time. It is the anchor the chunk path
is tested against, and it is what a sampler runs.

TWO BACKENDS. The eager chunk core runs on CPU and on any CUDA tensor with
`DORMOUSE_KDA_FLA=0`. The fused adapter in `dormouse_kernels.engine.kda_fla` is
the default on CUDA: the shipped-shape 200-step paired gate measured mean dBPB
-0.0005 at 23x the eager step rate, so the old b2 x s1024 refutation does not
transfer. A missing dependency is a LoudError, never a silent fall back.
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

#: Per-channel decay bias at init. `alpha = exp(-softplus(-4)) ≈ 0.982` per step, a
#: half-life of ~38 tokens: long enough that a 64-token chunk carries information
#: across itself, short enough that the state is a rolling memory and not a sum that
#: grows with the window.
A_BIAS_INIT = -4.0

#: Lowest per-channel decay the model may use in an fp32 chunk. Kept as a name for
#: callers that want the absolute floor; `representable_alpha_floor` raises it to the
#: value the chunk product can actually hold.
ALPHA_FLOOR = 1e-6

#: Longest Γ window the eager backward can represent. The ratio spans this many decays,
#: and both `1/a` and its gradient `1/a²` must fit in fp32; at the floor a 32-token
#: product is `1.1e-19`, so `1/a = 9e18` and `1/a² = 8e37 < max`. The chunked recurrence
#: is exact for any tile, so this caps the *arithmetic*, not the model: a 64-token
#: `kda_chunk` still runs as two carries and gives the same function.
GAMMA_WINDOW = 32


def representable_alpha_floor(chunk: int) -> float:
    """Return the smallest per-token decay a `chunk`-long product can still hold.

    The chunk form divides by the cumulative decay at every position. The forward
    bound is `1/a > tiny`; the stronger one is the backward: autograd's reciprocal
    derivative is `1/a²`, so a chunk product below `1/sqrt(max_float) ≈ 5.4e-20`
    makes the gradient of a finite forward overflow. `KDA` takes the larger of this
    forward bound at the nominal chunk and the backward bound at the Γ window. A
    channel that decays faster than that forgets inside a token and cannot be
    represented by the chunk form at all; the clamp is counted, not hidden.
    """
    if chunk < 1:
        raise ValueError(f"chunk must be >= 1, got {chunk}")
    margin = 2.0
    floor = (margin * float(torch.finfo(torch.float32).tiny)) ** (1.0 / chunk)
    return float(max(ALPHA_FLOOR, floor))


def backward_alpha_floor(window: int) -> float:
    """Smallest per-token decay whose `window`-long product keeps `1/a²` finite."""
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")
    margin = 2.0
    product_floor = margin / float(torch.finfo(torch.float32).max) ** 0.5
    return float(max(ALPHA_FLOOR, product_floor ** (1.0 / window)))


class KDA(LatentProjections):
    """Chunkwise KDA: `W_proj(gate · RMSNorm(chunk_delta_rule(q, k, v, alpha, β))))`."""

    #: Declared for the type checker: `register_buffer` returns nothing.
    _alpha_floor_hit: torch.Tensor
    #: Sticky: set when the decay hits its floor and cleared only by whoever reports it. The
    #: per-forward flag above is read and cleared inside an eager forward, so a probe that runs
    #: after an eval forward sees zero: the clamp that happened during the training step is gone.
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
        """Build the projections, the short conv and the two gates.

        `delta` and `decay` exist only so that the degeneracy is refusable: both
        `False` values raise here, because neither is a configuration of KDA.
        """
        super().__init__(
            d_model,
            n_heads,
            head_dim,
            n_kv_heads=n_kv_heads,
            c_lat=c_lat,
            device=device,
        )
        if not delta:
            raise LoudError(
                "KDA(delta=False): the delta rule is not a switch, it is the mechanism",
                "keep delta=True; a state written as `S ← S + β k vᵀ` is plain linear "
                "attention, which belongs to another arm",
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
        #: The eager Γ window: `0` keeps the legacy cap at `GAMMA_WINDOW`, whatever the
        #: kernel tiling says. A caller may raise it up to `chunk`, which halves the
        #: carry loop per doubling and leaves the recurrence exact.
        if gamma < 0 or gamma > chunk:
            raise LoudError(
                f"kda_gamma={gamma} is outside 0..chunk={chunk}",
                "use 0 for the legacy window, or a divisor of kda_chunk",
            )
        if gamma and chunk % gamma:
            raise LoudError(
                f"kda_gamma={gamma} does not tile kda_chunk={chunk}",
                "the Γ window must divide the nominal chunk",
            )
        self.gamma = gamma if gamma else min(chunk, GAMMA_WINDOW)
        #: The nominal chunk sets the trained clamp (unchanged for `kda_chunk=64`); the
        #: Γ window then raises it only if a short chunk's product would break `1/a²`.
        self.alpha_floor = max(representable_alpha_floor(chunk), backward_alpha_floor(self.gamma))
        self.scale = head_dim**-0.5
        #: Swish, as a module so that the call is typed rather than `Any`.
        self.activation = nn.SiLU()
        #: Depthwise, left-padded: tap t reads t-3..t, never t+1 (causal by shape).
        #: It runs on the PACKED `q|k|v` width, i.e. before the heads are split.
        self.conv = nn.Conv1d(
            self.packed,
            self.packed,
            conv_width,
            groups=self.packed,
            padding=conv_width - 1,
            device=device,
        )
        #: Kimi's decay is a low-rank projection of rank = head_dim, then f(·).
        self.a_down = nn.Linear(d_model, head_dim, bias=False, device=device)
        self.a_up = nn.Linear(head_dim, self.d_kv, bias=False, device=device)
        self.a_bias = nn.Parameter(torch.full((n_heads, head_dim), A_BIAS_INIT, device=device))
        #: Sticky device-side record of a collapsed decay, set without a host read so a
        #: captured step stays capturable. The eager half reads it and refuses.
        self.register_buffer(
            "_alpha_floor_hit", torch.zeros((), dtype=torch.bool, device=device), persistent=False
        )
        #: Sticky: the per-forward flag above is cleared inside an eager forward, so a probe that
        #: runs after an eval forward would see zero even if the training step clamped.
        self.register_buffer(
            "_alpha_floor_seen",
            torch.zeros((), dtype=torch.bool, device=device),
            persistent=False,
        )
        self.beta = nn.Linear(d_model, n_heads, bias=True, device=device)
        #: Kimi's output gate: `sigmoid(W_g x)` before the write projection.
        self.gate = nn.Linear(d_model, self.d_kv, bias=False, device=device)
        self.head_norm = nn.Parameter(torch.ones(head_dim, device=device))
        #: `d_kv x d_model`: the attention width is n_heads·head_dim, which is not
        #: d_model (at d=640 with 10 heads of 64 it is 640; at d=832 with 8 it is 512).
        self.proj = nn.Linear(self.d_kv, d_model, bias=False, device=device)
        for linear in (self.a_down, self.a_up, self.gate, self.beta):
            nn.init.normal_(linear.weight, std=PROJ_STD)
        nn.init.zeros_(self.beta.bias)
        nn.init.normal_(self.conv.weight, std=PROJ_STD)
        nn.init.normal_(self.proj.weight, std=write_std)

    def extra_repr(self) -> str:
        """Print the kernel and the compression (the base class prints the widths)."""
        return f"chunk={self.chunk}, " + super().extra_repr()

    # ------------------------------------------------------------------ forward
    def forward(
        self,
        x: torch.Tensor,
        counters: Counters | None = None,
        state0: torch.Tensor | None = None,
        packed_hist: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """`x [batch, seq, d_model]` → the attention write, same shape."""
        return self.run(x, counters, state0, packed_hist)[0]

    def run(
        self,
        x: torch.Tensor,
        counters: Counters | None = None,
        state0: torch.Tensor | None = None,
        packed_hist: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the write and the final recurrent state `S_T` of every head.

        The state is returned, not hidden, because "the state does not grow with the
        window" is a property of this tensor and nothing else. `state0` is the
        carried `S` of the previous chunk (offline recurrence); `None` is the
        literal zero state of a fresh window. `packed_hist` is the last
        `conv_width - 1` packed `q|k|v` rows before `x`: with a carried state the
        short conv at the seam must read them instead of the zero pad a fresh
        window starts with, exactly as the single-token step carries them.
        """
        if packed_hist is not None and state0 is None:
            raise LoudError(
                "a packed conv history with no carried state S_0",
                "pass state0 with packed_hist, or pass neither for a fresh window",
            )
        batch, seq, _ = x.shape
        if seq % self.chunk:
            raise LoudError(
                f"a {seq}-token forward does not tile chunk={self.chunk}: "
                f"{seq % self.chunk} tokens are left over",
                f"pad the window to a multiple of {self.chunk}, or build KDA with a "
                "chunk that divides it",
            )
        q, k, v, alpha, beta = self._project(x, packed_hist)
        #: The clamp already happened inside `_project`; the flag is read only where
        #: no device sync can sit inside a capture.
        capturing = torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
        #: Read and clear: the flag describes THIS forward, so a run that clamped once
        #: does not keep reporting a clamp on every later step.
        if not capturing and bool(self._alpha_floor_hit):
            if counters is not None:
                counters.count("alpha_clamped")
            self._alpha_floor_hit.zero_()
        #: GQA: the kernel keeps one state per QUERY head, so a shared key/value head
        #: is broadcast to the heads that read it. `n_kv_heads == n_heads` skips this
        #: entirely, which is what makes the uncompressed layer bit-identical.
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
                y.register_hook(  # type: ignore[no-untyped-call]
                    lambda _: counters.count("kda_bwd", batch * seq)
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
        """Eq. 1 verbatim: the O(T) reference the chunk path is checked against.

        Shapes are the kernel's: `q, k, v, alpha [batch, heads, seq, head_dim]`
        and `beta [batch, heads, seq]`.
        """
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

    # -------------------------------------------------------------- internals
    def _project(
        self, x: torch.Tensor, packed_hist: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """`x` → `q, k, v [b, s, h, d]`, `alpha [b, s, h, d]`, `beta [b, s, h]`.

        `q` is at `n_heads` and `k`/`v` at `n_kv_heads`; the decay and the write
        strength are per query head, as they were before the compression existed.
        """
        batch, seq, _ = x.shape
        packed = self.project(x).transpose(1, 2)
        if packed_hist is None:
            packed = self.activation(self.conv(packed)[..., :seq]).transpose(1, 2)
        else:
            width = self.conv.kernel_size[0]
            if packed_hist.shape != (batch, width - 1, self.packed):
                raise LoudError(
                    f"packed history {tuple(packed_hist.shape)} cannot feed this conv",
                    f"the history is the last {width - 1} packed rows [batch, {width - 1}, "
                    f"{self.packed}] of the previous chunk",
                )
            buf = torch.cat((packed_hist.transpose(1, 2), packed), dim=2)
            #: The module's own left pad still sits before the history; chunk row `t`
            #: is conv output `width - 1 + t`, whose window is exactly the history
            #: rows it causally reads plus the chunk rows up to `t`.
            packed = self.activation(self.conv(buf)[..., width - 1 : width - 1 + seq]).transpose(
                1, 2
            )
        q, k, v = self.split(packed)
        q = nn.functional.normalize(q, dim=-1, eps=1e-6)
        k = nn.functional.normalize(k, dim=-1, eps=1e-6)
        #: The log-decay is exponentiated by the recurrence, so it must be fp32
        #: BEFORE anything rounds it. Run the projection itself with autocast off and
        #: promote a low-precision INPUT, so a fp64 anchor stays fp64 end to end.
        with torch.autocast("cuda", enabled=False), torch.autocast("cpu", enabled=False):
            work_x = x.float() if x.dtype in (torch.bfloat16, torch.float16) else x
            work = (
                self.a_up(self.activation(self.a_down(work_x))).view(
                    batch, seq, self.n_heads, self.head_dim
                )
                + self.a_bias
            )
            alpha = torch.exp(-nn.functional.softplus(work))
        #: A decay this fast forgets inside three tokens and underflows the chunk
        #: product; clamping it keeps the chunk form equal to the recurrence.
        #: Out of place: the in-place form blocks functorch transforms, and the Jacobian
        #: measurement needs jvp through this projection.
        hit = (alpha < scalars.scalar(self.alpha_floor, alpha)).any()
        self._alpha_floor_hit = self._alpha_floor_hit | hit
        self._alpha_floor_seen = self._alpha_floor_seen | hit
        alpha = alpha.clamp_min(scalars.scalar(self.alpha_floor, alpha))
        return q, k, v, alpha, torch.sigmoid(self.beta(x))

    def _write(self, x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        """Head-wise RMSNorm, the output gate, then the residual-writing projection."""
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
        """Eq. 2-9 with the chunk axis batched: the matmuls once, the carry per chunk.

        The only sequential part of the chunk form is the state carry; every other
        term is a function of one chunk alone. Written per chunk, the Γ ratio
        `a_t/a_i` would materialise as a `[batch, heads, chunk, chunk, head_dim]`
        tensor; batched, the same term is `(a ⊙ k) @ (k / a)ᵀ`, one matmul per chunk.
        """
        #: The Triton backend keeps the state and the log-decay in fp32. CPU (the fp64
        #: anchor) and fp64 stay on the eager path; on CUDA a missing FLA is a
        #: LoudError, never a silent timing of the eager path.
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
        #: A carried state has no fused kernel: FLA cannot bootstrap from `S_0`.
        #: The eager core is the only correct path there, so sleep silently costs the
        #: fused speed instead of refusing a feature the config already accepted.
        if state0 is not None and fla_requested() and q.is_cuda and counters is not None:
            counters.count("kda_eager_for_state", q.shape[0] * q.shape[2])
        batch, heads, _, _ = q.shape
        chunk = self.gamma
        count = q.shape[2] // chunk

        def split(tile: torch.Tensor) -> torch.Tensor:
            """`[b, h, seq, ·]` → `[b, h, chunks, chunk, ·]`, a view."""
            return tile.reshape(*tile.shape[:2], count, chunk, tile.shape[-1])

        gates = beta.reshape(batch, heads, count, chunk)
        core = (split(q), split(k), split(v), split(alpha), gates)
        #: FLA's WY solve runs in fp32. Under autocast the eager matmuls would
        #: silently drop to bf16, so their gradients diverge and an A/B would be a
        #: dtype comparison, not a kernel comparison. Keep the eager core in the same
        #: arithmetic as the Triton one.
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
        """Eq. 2-9 over every chunk at once, with the carry as the one loop.

        `q, k, v, alpha` are `[batch, heads, chunks, chunk, head_dim]`, `beta` is
        `[batch, heads, chunks, chunk]`. With `a_t = ∏_{i≤t} α_i`:

            A[t, i] = β_t ⟨a_t ⊙ k_t, k_i / a_i⟩          strictly lower, unit diagonal
            pseudo  = A⁻¹ · β(v - (a ⊙ k) S_0)             eq. 7, linear in S_0
            o_t     = (a_t ⊙ q_t) S_0 + A_qt · pseudo      eq. 9
            S_C     = Diag(a_C) S_0 + Σ_i Diag(a_C/a_i) k_i y_iᵀ   eq. 8

        The paper's Γ appears here as `1/a_i`, bounded inside ONE chunk. The clamp is
        the arithmetic's normal minimum, not a policy: `run` refuses a chunk whose
        product reaches it, so in a valid forward the clamp never fires and the ratio
        is exact. A clamped ratio would be wrong, not merely imprecise.
        """
        #: ONE dtype for every operand. Under bf16 autocast `q, k, v` arrive bf16
        #: while the decay projection (run with autocast off) is fp32; the state was
        #: built from `q`, so `q @ state` raised "expected Float but found
        #: BFloat16". fp32 is the arithmetic Kimi §3.2 asks of the solve and it is
        #: lossless for bf16/fp16 inputs; fp64 stays fp64.
        work = torch.promote_types(q.dtype, torch.float32)
        out_dtype = q.dtype
        if q.dtype != work:
            q, k, v, alpha, beta = (tensor.to(work) for tensor in (q, k, v, alpha, beta))
        chunk = q.shape[-2]
        masks = self._masks.get((chunk, str(q.device)))
        if masks is None:
            incl = torch.tril(torch.ones(chunk, chunk, dtype=torch.bool, device=q.device))
            masks = (incl, torch.tril(incl, -1))
            self._masks[(chunk, str(q.device))] = masks
        incl, strict = masks
        #: `cumprod`'s ATen backward calls `.item()` to test for zeros, which a CUDA
        #: graph refuses; `exp(cumsum(log))` is the same product and captures.
        cs = torch.cumsum(alpha.log(), dim=-2)
        a = torch.exp(cs)
        #: The Γ ratio spans a whole tile. `1/a` is `exp(-cs)`, not `a.reciprocal()`:
        #: the reciprocal's ATen backward materialises `-1/a²` and overflows fp32 for
        #: every `a` below `1/sqrt(max_float)`, whereas `exp(-cs)` has a backward of
        #: `-exp(-cs)` (one power). The Γ window's floor keeps the tile product above
        #: `2/sqrt(max_float)`, so the ratio and its gradient both fit.
        divided = k * torch.exp(-cs)
        keyed = a * k  # `a_t ⊙ k_t`, the left operand of the Γ gram
        as_query = a * q
        divided_t = divided.transpose(-1, -2)
        gram = (keyed @ divided_t).masked_fill(~strict, 0.0)
        qk = (as_query @ divided_t).masked_fill(~incl, 0.0)
        #: `(a_C / a_i) ⊙ k_i`: the carry's operand, per chunk, `[b, h, chunks, chunk, d]`.
        #: `exp(cs_C - cs_i)` is non-positive by construction, so it cannot overflow and
        #: its backward is itself; forming it as `a_C · (1/a_i)` would reintroduce the
        #: `1/a` factor and its overflow.
        carried = k * torch.exp(cs[..., -1:, :] - cs)
        last = a[..., -1, :]
        width = q.shape[-1]
        state = q.new_zeros(*q.shape[:2], width, width) if state0 is None else state0.to(work)
        out: list[torch.Tensor] = []
        for index in range(q.shape[-3]):
            step = beta[..., index, :, None]
            qi, vi, ki = as_query[..., index, :, :], v[..., index, :, :], keyed[..., index, :, :]
            pseudo = torch.linalg.solve_triangular(
                step * gram[..., index, :, :],
                step * (vi - ki @ state),
                upper=False,
                unitriangular=True,
            )
            out.append(qi @ state + qk[..., index, :, :] @ pseudo)
            state = last[..., index, :].unsqueeze(-1) * state + torch.einsum(
                "bhtd,bhtv->bhdv", carried[..., index, :, :], pseudo
            )
        written = torch.stack(out, dim=-3)
        return (
            written.to(out_dtype) if written.dtype != out_dtype else written,
            state.to(out_dtype) if state.dtype != out_dtype else state,
        )
