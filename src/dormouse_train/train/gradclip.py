"""Per-parameter gradient cap at `multiple` x each parameter's own EMA of max|g|.

One factor <= 1 per parameter (direction untouched), seeded by the first step's
peak. The average reads `min(peak, ceiling)`, so a spike cannot disarm its own
ceiling. State is device tensors only: no host reads, so the clip can sit inside a
captured CUDA graph. First call only measures; a zero peak re-seeds on the first
nonzero one.
"""

# mypy: disable-error-code="untyped-decorator,no-untyped-def,misc"

from __future__ import annotations

import os
from collections.abc import Iterable
from typing import Any

import torch

__all__ = ["PerParamClip", "scale_and_scrub_bf16_", "scrub_bf16_", "scrub_grads"]

_OLD_TAIL = os.getenv("DORMOUSE_TAIL_OLD", "0").strip().lower() in {"1", "on", "true", "yes"}

_EPS = 1e-30  # floor so a zero-average parameter cannot divide by zero
_BLOCK = 2048
_KEEPALIVE: list[Any] = []
_BF16_MAX = 3.3895313892515355e38
_F32_MAX = 3.4028234663852886e38


if True:  # kernels decorated at import; Triton is a hard dependency here
    import triton
    import triton.language as tl

    @triton.jit
    def _scrub_kernel(PTRS, LENS, STARTS, T, BLOCK: tl.constexpr):
        """zero non-finite values across a list of contiguous bf16 tensors."""
        pid = tl.program_id(0)
        lo = 0
        hi = T
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            take = tl.load(STARTS + mid) <= pid
            lo = tl.where(take, mid, lo)
            hi = tl.where(take, hi, mid)
        ptr = tl.load(PTRS + lo).to(tl.pointer_type(tl.bfloat16))
        n = tl.load(LENS + lo)
        start = tl.load(STARTS + lo)
        offs = (pid - start) * BLOCK + tl.arange(0, BLOCK)
        keep = offs < n
        x = tl.load(ptr + offs, mask=keep, other=0.0).to(tl.float32)
        finite = (x == x) & (x != float("inf")) & (x != -float("inf"))
        tl.store(ptr + offs, tl.where(finite, x, 0.0).to(tl.bfloat16), mask=keep)

    @triton.jit
    def _scrub_check_kernel(
        PTRS,
        LENS,
        STARTS,
        BAD,
        T,
        BLOCK: tl.constexpr,
        IS_F32: tl.constexpr,
        CHECK: tl.constexpr,
    ):
        """Zero non-finite values across bf16/fp32 lists; optionally set BAD=1."""
        pid = tl.program_id(0)
        lo = 0
        hi = T
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            take = tl.load(STARTS + mid) <= pid
            lo = tl.where(take, mid, lo)
            hi = tl.where(take, hi, mid)
        if IS_F32:
            ptr = tl.load(PTRS + lo).to(tl.pointer_type(tl.float32))
        else:
            ptr = tl.load(PTRS + lo).to(tl.pointer_type(tl.bfloat16))
        n = tl.load(LENS + lo)
        start = tl.load(STARTS + lo)
        offs = (pid - start) * BLOCK + tl.arange(0, BLOCK)
        keep = offs < n
        x = tl.load(ptr + offs, mask=keep, other=0.0).to(tl.float32)
        finite = (x == x) & (x != float("inf")) & (x != -float("inf"))
        if CHECK:  # noqa: SIM102 - Triton needs the nested device-side branch
            if tl.sum(tl.where(finite, 0, 1)) > 0:
                tl.store(BAD, 1)
        if IS_F32:
            tl.store(ptr + offs, tl.where(finite, x, 0.0), mask=keep)
        else:
            tl.store(ptr + offs, tl.where(finite, x, 0.0).to(tl.bfloat16), mask=keep)

    @triton.jit
    def _tail_kernel(
        PTRS,
        LENS,
        STARTS,
        FACTORS,
        PART,
        BAD,
        T,
        BLOCK: tl.constexpr,
        IS_F32: tl.constexpr,
        STORE_SCALED: tl.constexpr,
    ):
        """Norm pass: rounded factor scale, scrub non-finite, flag bad, sumsq."""
        pid = tl.program_id(0)
        lo = 0
        hi = T
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            take = tl.load(STARTS + mid) <= pid
            lo = tl.where(take, mid, lo)
            hi = tl.where(take, hi, mid)
        p = lo
        if IS_F32:
            ptr = tl.load(PTRS + p).to(tl.pointer_type(tl.float32))
        else:
            ptr = tl.load(PTRS + p).to(tl.pointer_type(tl.bfloat16))
        n = tl.load(LENS + p)
        start = tl.load(STARTS + p)
        offs = (pid - start) * BLOCK + tl.arange(0, BLOCK)
        keep = offs < n
        x = tl.load(ptr + offs, mask=keep, other=0.0).to(tl.float32)
        # Triton needs the constexpr branch (unsafe-fix would evaluate both).
        if IS_F32:  # noqa: SIM108
            factor = tl.load(FACTORS + p)
        else:
            factor = tl.load(FACTORS + p).to(tl.float32)
        y = x * factor
        if not IS_F32:
            y = y.to(tl.bfloat16).to(tl.float32)
        finite = (y == y) & (y != float("inf")) & (y != -float("inf"))
        if tl.sum(tl.where(finite, 0, 1)) > 0:
            tl.store(BAD, 1)
        y = tl.where(finite, y, 0.0)
        if STORE_SCALED:
            if IS_F32:
                tl.store(ptr + offs, y, mask=keep)
            else:
                tl.store(ptr + offs, y.to(tl.bfloat16), mask=keep)
        else:
            #: Only non-finite entries are rewritten; the final scale kernel applies
            #: factor*coef in one pass, after the global clip coefficient is known.
            bad_mask = keep & ~finite
            if IS_F32:
                tl.store(ptr + offs, 0.0, mask=bad_mask)
            else:
                tl.store(ptr + offs, tl.cast(0.0, tl.bfloat16), mask=bad_mask)
        sq = tl.sum(tl.where(keep, y * y, 0.0), axis=0)
        tl.store(PART + pid, sq)

    @triton.jit
    def _peak_sq_kernel(
        PTRS,
        LENS,
        STARTS,
        PEAK_PART,
        SQ_PART,
        BAD,
        T,
        BLOCK: tl.constexpr,
        IS_F32: tl.constexpr,
    ):
        """One grad read: per-block absmax and sumsq, flag and zero non-finite."""
        pid = tl.program_id(0)
        lo = 0
        hi = T
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            take = tl.load(STARTS + mid) <= pid
            lo = tl.where(take, mid, lo)
            hi = tl.where(take, hi, mid)
        p = lo
        if IS_F32:
            ptr = tl.load(PTRS + p).to(tl.pointer_type(tl.float32))
        else:
            ptr = tl.load(PTRS + p).to(tl.pointer_type(tl.bfloat16))
        n = tl.load(LENS + p)
        start = tl.load(STARTS + p)
        offs = (pid - start) * BLOCK + tl.arange(0, BLOCK)
        keep = offs < n
        x = tl.load(ptr + offs, mask=keep, other=0.0).to(tl.float32)
        finite = (x == x) & (x != float("inf")) & (x != -float("inf"))
        if tl.sum(tl.where(finite, 0, 1)) > 0:
            tl.store(BAD, 1)
        xf = tl.where(finite, x, 0.0)
        bad_mask = keep & ~finite
        if IS_F32:
            tl.store(ptr + offs, 0.0, mask=bad_mask)
        else:
            tl.store(ptr + offs, tl.cast(0.0, tl.bfloat16), mask=bad_mask)
        peak = tl.max(tl.where(keep, tl.abs(xf), 0.0), axis=0)
        sq = tl.sum(tl.where(keep, xf * xf, 0.0), axis=0)
        tl.store(PEAK_PART + pid, peak)
        tl.store(SQ_PART + pid, sq)

    @triton.jit
    def _peak_sq_reduce_kernel(PEAK_PART, SQ_PART, STARTS, PEAKS, SQ):
        """Per-parameter max and sequential sum of block partials."""
        p = tl.program_id(0)
        lo = tl.load(STARTS + p)
        hi = tl.load(STARTS + p + 1)
        pk = 0.0
        acc = 0.0
        for b in range(lo, hi):
            pk = tl.maximum(pk, tl.load(PEAK_PART + b))
            acc += tl.load(SQ_PART + b)
        tl.store(PEAKS + p, pk)
        tl.store(SQ + p, acc)

    @triton.jit
    def _tail_reduce_kernel(PART, STARTS, NORMS, BLOCK: tl.constexpr):
        """Per-parameter L2 norm from block partial sums."""
        p = tl.program_id(0)
        lo = tl.load(STARTS + p)
        hi = tl.load(STARTS + p + 1)
        acc = 0.0
        for b in range(lo, hi):
            acc += tl.load(PART + b)
        tl.store(NORMS + p, tl.sqrt(acc))

    @triton.jit
    def _scale_clip_kernel(
        PTRS,
        LENS,
        STARTS,
        FACTORS,
        COEF,
        T,
        BLOCK: tl.constexpr,
        IS_F32: tl.constexpr,
    ):
        """Apply the per-param factor and global clip coef in one pass (two roundings)."""
        pid = tl.program_id(0)
        lo = 0
        hi = T
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            take = tl.load(STARTS + mid) <= pid
            lo = tl.where(take, mid, lo)
            hi = tl.where(take, hi, mid)
        p = lo
        if IS_F32:
            ptr = tl.load(PTRS + p).to(tl.pointer_type(tl.float32))
        else:
            ptr = tl.load(PTRS + p).to(tl.pointer_type(tl.bfloat16))
        n = tl.load(LENS + p)
        start = tl.load(STARTS + p)
        offs = (pid - start) * BLOCK + tl.arange(0, BLOCK)
        keep = offs < n
        x = tl.load(ptr + offs, mask=keep, other=0.0).to(tl.float32)
        if IS_F32:  # noqa: SIM108 - constexpr branch keeps the pointer type monomorphic
            factor = tl.load(FACTORS + p)
        else:
            factor = tl.load(FACTORS + p).to(tl.float32)
        coef = tl.load(COEF)
        if not IS_F32:
            #: `_foreach_mul_` casts the fp32 scalar to the grad dtype on CUDA;
            #: round the coefficient the same way so the two paths agree bitwise.
            cbits = coef.to(tl.int32, bitcast=True)
            cbits = cbits + 0x7FFF + ((cbits >> 16) & 1)
            coef = (cbits & -65536).to(tl.float32, bitcast=True)
        y = x * factor
        if not IS_F32:
            y = y.to(tl.bfloat16).to(tl.float32)
        finite_y = (y == y) & (y != float("inf")) & (y != -float("inf"))
        z = tl.where(finite_y, y * coef, 0.0)
        if IS_F32:
            tl.store(ptr + offs, z, mask=keep)
        else:
            tl.store(ptr + offs, z.to(tl.bfloat16), mask=keep)

    @triton.jit
    def _scale_scrub_kernel(
        PTRS,
        LENS,
        STARTS,
        FACTORS,
        T,
        BLOCK: tl.constexpr,
        IS_F32: tl.constexpr,
    ):
        """x*f then nan_to_num_(nan=0, posinf=max, neginf=min) across bf16/fp32 lists."""
        pid = tl.program_id(0)
        lo = 0
        hi = T
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            take = tl.load(STARTS + mid) <= pid
            lo = tl.where(take, mid, lo)
            hi = tl.where(take, hi, mid)
        if IS_F32:
            ptr = tl.load(PTRS + lo).to(tl.pointer_type(tl.float32))
        else:
            ptr = tl.load(PTRS + lo).to(tl.pointer_type(tl.bfloat16))
        n = tl.load(LENS + lo)
        start = tl.load(STARTS + lo)
        factor = tl.load(FACTORS + lo).to(tl.float32)
        offs = (pid - start) * BLOCK + tl.arange(0, BLOCK)
        keep = offs < n
        x = tl.load(ptr + offs, mask=keep, other=0.0).to(tl.float32)
        y = x * factor
        if not IS_F32:
            y = y.to(tl.bfloat16).to(tl.float32)
        y = tl.where(y != y, 0.0, y)
        maxv = 3.4028234663852886e38 if IS_F32 else 3.3895313892515355e38
        y = tl.where(y == float("inf"), maxv, y)
        y = tl.where(y == -float("inf"), -maxv, y)
        if IS_F32:
            tl.store(ptr + offs, y, mask=keep)
        else:
            tl.store(ptr + offs, y.to(tl.bfloat16), mask=keep)


def _device_meta(device: torch.device, *values: list[int]) -> list[torch.Tensor]:
    out: list[torch.Tensor] = []
    capturing = torch.cuda.is_current_stream_capturing()
    for items in values:
        host = torch.tensor(items, dtype=torch.int64)
        if capturing:
            pinned = host.pin_memory()
            dev = torch.empty(pinned.shape, dtype=torch.int64, device=device)
            dev.copy_(pinned, non_blocking=True)
            _KEEPALIVE.append((dev, pinned))
        else:
            dev = host.to(device)
        out.append(dev)
    return out


def _build_meta(grads: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    ptrs = [g.data_ptr() for g in grads]
    lens = [g.numel() for g in grads]
    starts: list[int] = []
    total = 0
    for n in lens:
        starts.append(total)
        total += (n + _BLOCK - 1) // _BLOCK
    ptr, n_meta, start = _device_meta(grads[0].device, ptrs, lens, starts)
    return ptr, n_meta, start, total


def _ready(grads: list[torch.Tensor]) -> bool:
    if not grads:
        return False
    return all(
        g.is_cuda
        and g.dtype in (torch.bfloat16, torch.float32)
        and g.dtype == grads[0].dtype
        and g.is_contiguous()
        for g in grads
    )


def scrub_bf16_(grads: list[torch.Tensor]) -> bool:
    """In-place zero non-finite grads in one launch; False when the fast path declines."""
    if not _ready(grads):
        return False
    ptrs, lens, starts, total = _build_meta(grads)
    if total == 0:
        return True
    is_f32 = grads[0].dtype == torch.float32
    dummy = torch.zeros((), dtype=torch.int32, device=grads[0].device)
    _scrub_check_kernel[(total,)](
        ptrs,
        lens,
        starts,
        dummy,
        len(grads),
        _BLOCK,
        IS_F32=is_f32,
        CHECK=False,
        num_warps=4,
    )
    return True


def scale_and_scrub_bf16_(grads: list[torch.Tensor], factors: torch.Tensor) -> bool:
    """In-place grad *= factor then nan_to_num in one launch; False declines."""
    if not _ready(grads):
        return False
    ptrs, lens, starts, total = _build_meta(grads)
    if total == 0:
        return True
    is_f32 = grads[0].dtype == torch.float32
    fac = factors.detach().to(grads[0].dtype).contiguous().view(-1)
    _scale_scrub_kernel[(total,)](
        ptrs,
        lens,
        starts,
        fac,
        len(grads),
        _BLOCK,
        IS_F32=is_f32,
        num_warps=4,
    )
    return True


def _scrub_group(grads: list[torch.Tensor], flag: torch.Tensor) -> None:
    """Scrub one same-dtype contiguous CUDA group; mark `flag` when any value was non-finite."""
    ptrs, lens, starts, total = _build_meta(grads)
    if total == 0:
        return
    is_f32 = grads[0].dtype == torch.float32
    _scrub_check_kernel[(total,)](
        ptrs,
        lens,
        starts,
        flag,
        len(grads),
        _BLOCK,
        IS_F32=is_f32,
        CHECK=True,
        num_warps=4,
    )


def scrub_grads(grads: list[torch.Tensor], *, check: bool = True) -> torch.Tensor:
    """One-pass zero of non-finite grads; device bool says every grad was finite before.

    Contiguous CUDA bf16 and fp32 groups each run one Triton launch (bf16 and fp32
    cannot share a pointer type); any leftover dtype/device falls back per tensor.
    """
    if not grads:
        return torch.ones((), dtype=torch.bool, device="cpu")
    device = grads[0].device
    groups: dict[torch.dtype, list[torch.Tensor]] = {}
    rest: list[torch.Tensor] = []
    for grad in grads:
        if grad.numel() == 0:
            continue
        if (
            grad.is_cuda
            and grad.device == device
            and grad.dtype in (torch.bfloat16, torch.float32)
            and grad.is_contiguous()
        ):
            groups.setdefault(grad.dtype, []).append(grad)
        else:
            rest.append(grad)
    flag = torch.zeros((), dtype=torch.int32, device=device)
    for group in groups.values():
        _scrub_group(group, flag)
    ok = flag == 0
    for grad in rest:
        ok = ok & torch.isfinite(grad).all().to(device)
        torch.nan_to_num_(grad, nan=0.0, posinf=0.0, neginf=0.0)
    if not check:
        return torch.ones((), dtype=torch.bool, device=device)
    return ok


def _tail_ready(grads: list[torch.Tensor]) -> bool:
    if not grads:
        return False
    return all(
        g.is_cuda
        and g.numel() > 0
        and g.dtype in (torch.bfloat16, torch.float32)
        and g.dtype == grads[0].dtype
        and g.device == grads[0].device
        and g.is_contiguous()
        for g in grads
    )


def _tail_norm_only(
    grads: list[torch.Tensor],
    factors: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]] | None:
    """Read-only norm pass: rounded factor scale, scrub non-finite, flag bad, sumsq.

    Returns `(ok, per-param fp32 norms, scale_meta)` where `scale_meta` feeds
    `_scale_clip_kernel` after the global clip coefficient is known.
    """
    if not _tail_ready(grads):
        return None
    device = grads[0].device
    ptrs_h = [g.data_ptr() for g in grads]
    lens_h = [g.numel() for g in grads]
    starts_h: list[int] = []
    total = 0
    for n in lens_h:
        starts_h.append(total)
        total += (n + _BLOCK - 1) // _BLOCK
    starts_h.append(total)
    if total == 0:
        return None
    ptrs, lens, starts = _device_meta(device, ptrs_h, lens_h, starts_h)
    is_f32 = grads[0].dtype == torch.float32
    part = torch.empty((total,), dtype=torch.float32, device=device)
    bad = torch.zeros((), dtype=torch.int32, device=device)
    fac = factors.detach().contiguous().view(-1)
    _tail_kernel[(total,)](
        ptrs,
        lens,
        starts,
        fac,
        part,
        bad,
        len(grads),
        _BLOCK,
        IS_F32=is_f32,
        STORE_SCALED=_OLD_TAIL,
        num_warps=4,
    )
    norms = torch.empty((len(grads),), dtype=torch.float32, device=device)
    _tail_reduce_kernel[(len(grads),)](part, starts, norms, _BLOCK, num_warps=1)
    return bad == 0, norms.to(grads[0].dtype), (ptrs, lens, starts, total)


def _as_int(value: object) -> int:
    """A counter saved by an older payload may be absent; anything else must be an int."""
    return value if isinstance(value, int) else 0


class PerParamClip:
    """Cap each gradient at `multiple` x its running max|g| (one-pole over clipped peaks).

    One 0-d reference buffer per parameter; `seeded` says whether it holds a measured
    peak (an unseeded parameter only measures on its first call).
    """

    def __init__(
        self,
        parameters: Iterable[torch.nn.Parameter],
        *,
        multiple: float,
        decay: float = 0.99,
    ) -> None:
        if multiple <= 0.0:
            raise ValueError(f"multiple={multiple} scales every gradient to zero")
        if not 0.0 <= decay < 1.0:
            raise ValueError(f"decay={decay} is not in [0, 1)")
        self.parameters = [parameter for parameter in parameters if parameter.requires_grad]
        self.multiple = float(multiple)
        self.decay = float(decay)
        device = self.parameters[0].device if self.parameters else torch.device("cpu")
        self.reference = [
            torch.zeros((), dtype=parameter.dtype, device=device) for parameter in self.parameters
        ]
        self.seeded = [False] * len(self.parameters)
        self.scaled = torch.zeros(
            (), dtype=torch.int32, device=device
        )  # device counters: no hot-path sync
        self.calls = torch.zeros((), dtype=torch.int32, device=device)
        self.worst = torch.ones((), dtype=torch.float32, device=device)  # smallest factor last step
        self._tail_ids: frozenset[int] | None = None
        self._tail_ok: torch.Tensor | None = None
        self._tail_norms: list[torch.Tensor] | None = None
        self._tail_scale_parts: (
            list[tuple[bool, torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]]]
            | None
        ) = None
        self._tail_groups: list[tuple[torch.dtype, torch.Tensor, list[torch.Tensor]]] | None = None

    @property
    def average(self) -> list[torch.Tensor | None]:
        """The reference per parameter, `None` where the first step has not landed."""
        return [
            reference if seeded else None
            for reference, seeded in zip(self.reference, self.seeded, strict=True)
        ]

    def __call__(self) -> torch.Tensor:
        """Scale every gradient in place; return the smallest factor applied (1 = none).

        On CUDA the scale, non-finite scrub and per-parameter L2 norms share one
        kernel pass; `take_tail(grads)` exposes the norm list and the non-finite
        verdict so the caller can skip its own scrub and norm pass.
        """
        self.calls += 1
        self.worst.fill_(1.0)
        self._tail_ids = None
        self._tail_ok = None
        self._tail_norms = None
        self._tail_scale_parts = None
        self._tail_groups = None
        groups: dict[tuple[torch.device, torch.dtype, torch.dtype], list[int]] = {}
        unseeded: list[torch.Tensor] = []
        seed_bad: list[torch.Tensor] = []
        grads_all: list[torch.Tensor] = []
        for index, parameter in enumerate(self.parameters):
            grad = parameter.grad
            if grad is None:
                continue
            grads_all.append(grad)
            if not self.seeded[index]:
                peak = grad.detach().abs().amax()
                #: A non-finite first gradient must neither poison the reference nor
                #: reach the step: seed from the scrubbed peak and zero bad entries.
                clean = torch.nan_to_num(peak, nan=0.0, posinf=0.0, neginf=0.0)
                self.reference[index].copy_(clean)
                self.seeded[index] = True
                seed_bad.append(~torch.isfinite(peak))
                grad.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
                unseeded.append(grad)
                continue
            key = (parameter.device, self.reference[index].dtype, grad.dtype)
            groups.setdefault(key, []).append(index)
        fast = (
            bool(grads_all)
            and len({g.device for g in grads_all}) == 1
            and all(
                g.is_cuda
                and g.numel() > 0
                and g.dtype in (torch.bfloat16, torch.float32)
                and g.is_contiguous()
                for g in grads_all
            )
        )
        if fast and not unseeded:
            self._cuda_tail(groups, grads_all)
            return self.worst
        pending: list[tuple[list[torch.Tensor], torch.Tensor]] = []
        for (_device, ref_dtype, grad_dtype), indices in groups.items():
            grads: list[torch.Tensor] = []
            refs: list[torch.Tensor] = []
            for index in indices:
                grad = self.parameters[index].grad
                assert grad is not None
                grads.append(grad)
                refs.append(self.reference[index])
            work = torch.promote_types(ref_dtype, grad_dtype)
            peaks = torch.stack(torch._foreach_norm(grads, float("inf"))).to(work)
            clean = torch.nan_to_num(peaks, nan=0.0, posinf=0.0, neginf=0.0)
            reference = torch.stack(refs).to(work)
            empty = reference <= 0  # zero first peak: re-seed from first nonzero peak (device-side)
            ceiling = torch.where(empty, peaks, reference) * self.multiple
            factor = torch.clamp(ceiling / peaks.clamp_min(_EPS), max=1.0)
            self.scaled += (factor < 1.0).sum().to(torch.int32)
            self.worst.copy_(torch.minimum(self.worst, factor.min().to(torch.float32)))
            target = torch.nan_to_num(
                torch.minimum(clean, ceiling), nan=0.0, posinf=0.0, neginf=0.0
            )
            updated = torch.lerp(reference, target, 1.0 - self.decay)
            new_reference = torch.where(empty, clean, updated)
            torch._foreach_copy_(refs, list(new_reference.to(ref_dtype).unbind()))
            factors = factor.to(grad_dtype)
            if fast and grad_dtype in (torch.bfloat16, torch.float32):
                pending.append((grads, factors))
            elif not (
                grad_dtype in (torch.bfloat16, torch.float32)
                and scale_and_scrub_bf16_(grads, factors)
            ):
                torch._foreach_mul_(grads, list(factors.unbind()))
                for grad in grads:  # inf*0=nan must not propagate
                    grad.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
        if not fast:
            ok = torch.ones(
                (), dtype=torch.bool, device=grads_all[0].device if grads_all else self.worst.device
            )
            for bad_flag in seed_bad:
                ok = ok & ~bad_flag
            self._tail_ids = frozenset(id(g) for g in grads_all)
            self._tail_ok = ok
            self._tail_norms = None
            self._tail_scale_parts = None
            return self.worst
        device = grads_all[0].device
        ok = torch.ones((), dtype=torch.bool, device=device)
        norms_list: list[torch.Tensor] = []
        scale_parts: list[
            tuple[bool, torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]]
        ] = []
        tail_groups: list[tuple[torch.dtype, torch.Tensor, list[torch.Tensor]]] = []
        for grads_g, factors_g in pending:
            res = _tail_norm_only(grads_g, factors_g)
            assert res is not None
            ok_g, norms_g, meta_g = res
            ok = ok & ok_g
            norms_list.extend(norms_g.unbind())
            scale_parts.append((grads_g[0].dtype == torch.float32, factors_g, meta_g))
            tail_groups.append((grads_g[0].dtype, factors_g, grads_g))
        if unseeded:
            by_dtype: dict[torch.dtype, list[torch.Tensor]] = {}
            for grad in unseeded:
                by_dtype.setdefault(grad.dtype, []).append(grad)
            for dtype, gs in by_dtype.items():
                ones = torch.ones((len(gs),), dtype=dtype, device=device)
                res = _tail_norm_only(gs, ones)
                assert res is not None
                ok_u, norms_u, meta_u = res
                ok = ok & ok_u
                norms_list.extend(norms_u.unbind())
                scale_parts.append((dtype == torch.float32, ones, meta_u))
                tail_groups.append((dtype, ones, gs))
        for bad_flag in seed_bad:
            ok = ok & ~bad_flag
        self._tail_ids = frozenset(id(g) for g in grads_all)
        self._tail_ok = ok
        self._tail_norms = norms_list
        self._tail_scale_parts = scale_parts
        self._tail_groups = tail_groups
        return self.worst

    def _cuda_tail(
        self,
        groups: dict[tuple[torch.device, torch.dtype, torch.dtype], list[int]],
        grads_all: list[torch.Tensor],
    ) -> None:
        """Steady CUDA cap: one read of every grad yields peak and norm.

        The old path read all grads once for `_foreach_norm(inf)` and again in
        `_tail_norm_only`; here one kernel writes block absmax and sum(x*x) per block,
        and a scalar reduction derives both per-parameter peaks and norms. Factors stay
        deferred to the fused optimizer update. The norm of the rounded scaled grad is
        replaced by `factor * ||x||`; equal when factor == 1, and a bf16-rounding
        difference otherwise (the clip coefficient absorbs it).
        """
        device = grads_all[0].device
        ok = torch.ones((), dtype=torch.bool, device=device)
        norms_list: list[torch.Tensor] = []
        scale_parts: list[
            tuple[bool, torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]]
        ] = []
        tail_groups: list[tuple[torch.dtype, torch.Tensor, list[torch.Tensor]]] = []
        for (_dev, ref_dtype, grad_dtype), indices in groups.items():
            grads: list[torch.Tensor] = []
            refs: list[torch.Tensor] = []
            for index in indices:
                grad = self.parameters[index].grad
                assert grad is not None
                grads.append(grad)
                refs.append(self.reference[index])
            ptrs_h = [g.data_ptr() for g in grads]
            lens_h = [g.numel() for g in grads]
            starts_h: list[int] = []
            total = 0
            for n in lens_h:
                starts_h.append(total)
                total += (n + _BLOCK - 1) // _BLOCK
            starts_h.append(total)
            ptrs, lens, starts = _device_meta(device, ptrs_h, lens_h, starts_h)
            is_f32 = grad_dtype == torch.float32
            peak_part = torch.empty((total,), dtype=torch.float32, device=device)
            sq_part = torch.empty((total,), dtype=torch.float32, device=device)
            bad = torch.zeros((), dtype=torch.int32, device=device)
            _peak_sq_kernel[(total,)](
                ptrs,
                lens,
                starts,
                peak_part,
                sq_part,
                bad,
                len(grads),
                _BLOCK,
                IS_F32=is_f32,
                num_warps=4,
            )
            peaks = torch.empty((len(grads),), dtype=torch.float32, device=device)
            sq = torch.empty((len(grads),), dtype=torch.float32, device=device)
            _peak_sq_reduce_kernel[(len(grads),)](
                peak_part, sq_part, starts, peaks, sq, num_warps=1
            )
            work = torch.promote_types(ref_dtype, grad_dtype)
            peaks_w = peaks.to(work)
            reference = torch.stack(refs).to(work)
            empty = reference <= 0
            ceiling = torch.where(empty, peaks_w, reference) * self.multiple
            factor = torch.clamp(ceiling / peaks_w.clamp_min(_EPS), max=1.0)
            self.scaled += (factor < 1.0).sum().to(torch.int32)
            self.worst.copy_(torch.minimum(self.worst, factor.min().to(torch.float32)))
            updated = torch.lerp(reference, torch.minimum(peaks_w, ceiling), 1.0 - self.decay)
            new_reference = torch.where(empty, peaks_w, updated)
            torch._foreach_copy_(refs, list(new_reference.to(ref_dtype).unbind()))
            factors = factor.to(grad_dtype)
            norms = (torch.sqrt(sq) * factors.to(torch.float32)).to(grad_dtype)
            ok = ok & (bad == 0)
            norms_list.extend(norms.unbind())
            scale_parts.append((is_f32, factors, (ptrs, lens, starts, total)))
            tail_groups.append((grad_dtype, factors, grads))
        self._tail_ids = frozenset(id(g) for g in grads_all)
        self._tail_ok = ok
        self._tail_norms = norms_list
        self._tail_scale_parts = scale_parts
        self._tail_groups = tail_groups

    def take_tail(
        self, grads: list[torch.Tensor]
    ) -> (
        tuple[
            torch.Tensor,
            list[torch.Tensor] | None,
            list[tuple[bool, torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]]]
            | None,
        ]
        | None
    ):
        """Return `(ok, norms, scale_parts)` when `grads` is exactly the set it saw."""
        if self._tail_ids is None or self._tail_ok is None:
            return None
        if frozenset(id(g) for g in grads) != self._tail_ids:
            return None
        result = (self._tail_ok, self._tail_norms, None if _OLD_TAIL else self._tail_scale_parts)
        self._tail_ids = None
        return result

    def capture(self) -> dict[str, Any]:
        """The buffers a CUDA graph's undo has to restore, by identity."""
        return {
            "scaled": self.scaled,
            "calls": self.calls,
            "worst": self.worst,
            "reference": self.reference,
        }

    def state(self) -> dict[str, object]:
        """The averages and counters, for a checkpoint that must keep its ceilings."""
        return {
            "multiple": self.multiple,
            "decay": self.decay,
            "average": [None if value is None else value.cpu() for value in self.average],
            "scaled": int(self.scaled),  # cumulative across resume
            "calls": int(self.calls),
        }

    def load_state(self, values: dict[str, object]) -> None:
        """Restore averages written by `state()`."""
        averages = values.get("average")
        if not isinstance(averages, list) or len(averages) != len(self.parameters):
            raise ValueError("gradient clip state does not match this model's parameters")
        for index, value in enumerate(averages):
            if value is None:
                self.seeded[index] = False
            else:
                assert isinstance(value, torch.Tensor)
                self.reference[index].copy_(value)
                self.seeded[index] = True
        self.scaled.fill_(_as_int(values.get("scaled")))
        self.calls.fill_(_as_int(values.get("calls")))
