"""Packed weight codes: two bits per ternary weight, four per int4 weight.

THE STORAGE. `ternarized` keeps its `{-1, 0, +1}` read as fp32, which is four bytes for
two bits of information; an int4 read is four bytes for four bits. A decode reads every
weight of the stack on every token, so the fp32 read is the bill: 380.9 MB of block
weights per token against 23.8 MB of actual code.

THE READ. Codes are packed along the input axis, four ternary codes per byte at bit
shifts 0, 2, 4, 6, and two int4 codes per byte, low nibble first. The unpack happens in
the Triton kernel that multiplies them, so no fp32 copy of a weight is ever materialised
on the device; `unpack` exists for tests and for a CPU fallback.

THE ARITHMETIC. The kernel accumulates fp32 with FMA in a different order than cuBLAS,
so its logits differ from the dense read by reassociation, not by value. The unpacked
codes themselves are exact: a ternary code is one of `00, 01, 11` (two's complement),
and an int4 nibble indexes the same `E2M1` level table the dense arm rounds to.
"""

#: Triton's decorator and kernels are untyped by construction: py.typed stops at the
#: launch, and every kernel argument is a pointer or a constexpr.
# mypy: disable-error-code="untyped-decorator,no-untyped-def,misc"

from __future__ import annotations

from typing import Any, cast

import torch
from dormouse_core.errors import LoudError
from torch.nn import functional

__all__ = [
    "dense_int4",
    "enabled_for",
    "int4_codes",
    "int4_matmul",
    "pack_int4",
    "pack_ternary",
    "set_packed",
    "ternary_codes",
    "ternary_matmul",
    "transposed_codes",
    "transposed_int4_codes",
    "unpack_int4",
    "unpack_ternary",
]

#: Off only in tests that compare the packed read against the dense one.
_packed = True

#: Bit shift of code `i` inside its byte, for the 2-bit layout.
_SHIFT2 = (0, 2, 4, 6)

#: `E2M1` level with the sign folded in: nibble `j` is `+level[j]`, `j + 8` is `-level[j]`.
_SIGNED_LEVELS = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)

#: One level table per device: a fresh H2D copy per step would capture as a graph node.
_LEVEL_TABLES: dict[str, torch.Tensor] = {}
_SHIFT_TABLES: dict[str, torch.Tensor] = {}


def _shifts(device: torch.device) -> torch.Tensor:
    """The four bit offsets, built on the device so a capture never touches the host."""
    key = str(device)
    table = _SHIFT_TABLES.get(key)
    if table is None:
        table = torch.tensor(_SHIFT2, dtype=torch.uint8, device=device)
        _SHIFT_TABLES[key] = table
    return table


def set_packed(enabled: bool) -> None:
    """Turn the packed read on or off; off is the dense `scale·code` reference."""
    global _packed
    _packed = bool(enabled)


def enabled_for(x: torch.Tensor) -> bool:
    """Whether this input should read packed codes: one row, fp32, on the card.

    Only one row: at `m > 1` the dense GEMM amortises the weight read across rows better
    than an unpacked tile can (measured 1.2-2x faster at m=16), so a batch and a prefill
    keep the cached `scale·code` read. The packed read is a single-sequence lever, and
    this is the switch that says so.
    """
    if not (_packed and x.is_cuda and x.dtype == torch.float32):
        return False
    if torch.is_grad_enabled():
        return False
    return x.numel() == x.shape[-1]


def pack_ternary(codes: torch.Tensor) -> torch.Tensor:
    """`[rows, k]` code in `{-1, 0, +1}` → `[rows, k/4]` uint8, four per byte.

    `-1 → 10`, `0 → 00`, `+1 → 01`. Two bit-planes, so the kernel reads `+1` from
    bit 0 and `-1` from bit 1 and never has to compare: `t = bit0 - bit1`. The last
    axis must divide by four, which every projection width in the stack does.
    """
    if codes.shape[-1] % 4:
        raise ValueError(f"ternary packing needs k % 4 == 0, got {codes.shape[-1]}")
    two = (codes.to(torch.int8).to(torch.int32) & 0b11) - (codes < 0).to(torch.int32)
    grouped = two.to(torch.uint8).reshape(*codes.shape[:-1], codes.shape[-1] // 4, 4)
    return (grouped << _shifts(codes.device)).sum(-1).to(torch.uint8)


def unpack_ternary(packed: torch.Tensor, k: int) -> torch.Tensor:
    """`[rows, k/4]` uint8 → `[rows, k]` fp32 code in `{-1, 0, +1}`; the test reference."""
    two = ((packed.unsqueeze(-1) >> _shifts(packed.device)) & 0b11).to(torch.int8)
    value = (two & 1) - ((two >> 1) & 1)
    return value.to(torch.float32).reshape(*packed.shape[:-1], k)


def ternary_codes(module: Any, slot: str, shadow: torch.Tensor) -> torch.Tensor:
    """The packed code of `shadow`, cached on the module until the weight changes."""
    from . import quant

    return quant.cached_read(
        module,
        f"packed/{slot}/{quant.threshold_mode()}",
        (shadow,),
        lambda: pack_ternary(quant.ternary_codes(shadow)),
    )


def transposed_codes(module: Any, slot: str, shadow: torch.Tensor) -> torch.Tensor:
    """Packed codes of `shadow.T`, for a factor stored `[in, rank]`: `x @ u`.

    A `FactorLinear` reads `x @ u`, not `x @ u.T`; packing the transpose once per
    weight version lets both reads use the same out-by-in kernel, and the transpose
    is paid at pack time instead of on every token.
    """
    from . import quant

    return quant.cached_read(
        module,
        f"packedT/{slot}/{quant.threshold_mode()}",
        (shadow,),
        lambda: pack_ternary(quant.ternary_codes(shadow).T.contiguous()),
    )


def pack_int4(codes: torch.Tensor) -> torch.Tensor:
    """`[rows, k]` nibble in `0..15` → `[rows, k/2]` uint8, low nibble first."""
    if codes.shape[-1] % 2:
        raise ValueError(f"int4 packing needs k % 2 == 0, got {codes.shape[-1]}")
    c = codes.to(torch.uint8)
    return (c[..., 0::2] | (c[..., 1::2] << 4)).to(torch.uint8)


def unpack_int4(packed: torch.Tensor, k: int) -> torch.Tensor:
    """`[rows, k/2]` uint8 → `[rows, k]` nibble index in `0..15`; the test reference."""
    lo = packed & 0b1111
    hi = (packed >> 4) & 0b1111
    out = torch.stack((lo, hi), dim=-1)
    return out.reshape(*packed.shape[:-1], k)


def _levels(device: torch.device) -> torch.Tensor:
    key = str(device)
    table = _LEVEL_TABLES.get(key)
    if table is None:
        table = torch.tensor(_SIGNED_LEVELS, dtype=torch.float32, device=device)
        _LEVEL_TABLES[key] = table
    return table


def int4_codes(module: Any, slot: str, shadow: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The packed nibbles of `shadow` and its per-32-weight scale, cached."""
    from . import quant

    return cast(
        tuple[torch.Tensor, torch.Tensor],
        quant.cached_read(module, f"packed4/{slot}", (shadow,), lambda: _int4_pack(shadow)),
    )


def _int4_pack(shadow: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Nibbles of `shadow` and the per-32 absmax scale they were cut with."""
    from .lowbit import E2M1_LEVELS, INT4_GROUP

    if shadow.shape[-1] % INT4_GROUP:
        raise LoudError(
            f"int4 packing needs k % {INT4_GROUP} == 0, got {shadow.shape[-1]}",
            "the packed read applies one scale to each group of 32 weights",
        )
    rows = shadow.detach().reshape(-1, INT4_GROUP)
    scale = (rows.abs().amax(dim=1, keepdim=True) / 6.0).clamp_min(1e-8)
    levels = torch.tensor(E2M1_LEVELS, dtype=torch.float32, device=shadow.device)
    index = (
        (rows.abs().unsqueeze(-1) / scale.unsqueeze(-1) - levels.view(1, 1, -1))
        .abs()
        .argmin(-1)
    )
    nibble = index.to(torch.uint8) | ((rows < 0).to(torch.uint8) << 3)
    return pack_int4(nibble.reshape(shadow.shape)), scale.reshape(
        *shadow.shape[:-1], shadow.shape[-1] // INT4_GROUP
    )


def transposed_int4_codes(
    module: Any, slot: str, shadow: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Packed nibbles of `shadow.T`, for a factor stored `[in, rank]`: `x @ shadow`.

    `int4_matmul` contracts `x @ code.T`, so a `[in, rank]` factor has to be packed
    transposed or the read is `x @ shadow.T`. A square factor is refused: at
    `in == rank` the transposed product has the same shape as the intended one, so a
    shape coincidence would quietly be a different function.
    """
    from . import quant

    if shadow.shape[0] == shadow.shape[1]:
        raise LoudError(
            f"int4 factor {slot!r} at {tuple(shadow.shape)} is square",
            "the packed read transposes the factor and a square factor cannot be "
            "checked for orientation; use the dense read for a square factor",
        )
    return cast(
        tuple[torch.Tensor, torch.Tensor],
        quant.cached_read(
            module,
            f"packed4T/{slot}",
            (shadow,),
            lambda: _int4_pack(shadow.T.contiguous()),
        ),
    )


def _triton_ok() -> bool:
    try:
        import triton  # noqa: F401
    except ImportError:
        return False
    return True


if _triton_ok():  # pragma: no cover - the kernel body runs only on CUDA
    import triton
    import triton.language as tl

    @triton.jit
    def _ternary_gemv_kernel(
        X,
        W,
        OUT,
        SCALE,
        N,
        K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """`out[n] = scale · Σ_k x[k] · code[n, k]`, one vector, codes at 2 bits.

        `code = bit0 - bit1`, so the four sub-codes of a byte are four separate sums.
        The activation is 1-D and broadcast against the code tile: writing it as
        `x[:, None] * t[None, :]` over a `BLOCK_M`-shaped axis instead costs 6x on this
        card, because the 3-D product is what spills the tile out of registers.
        """
        pid = tl.program_id(0)
        rows = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        rmask = rows < N
        kp: tl.constexpr = K // 4
        s = tl.load(SCALE)
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for k0 in range(0, kp, BLOCK_K):
            cols = k0 + tl.arange(0, BLOCK_K)
            cmask = cols < kp
            byte = tl.load(
                W + rows[:, None] * kp + cols[None, :],
                mask=rmask[:, None] & cmask[None, :],
                other=0,
            ).to(tl.int32)
            for i in tl.static_range(4):
                t = (((byte >> (2 * i)) & 1) - ((byte >> (2 * i + 1)) & 1)).to(tl.float32)
                kk = 4 * cols + i
                x = tl.load(X + kk, mask=kk < K, other=0.0)
                acc += tl.sum(x[None, :] * t, axis=1)
        tl.store(OUT + rows, acc * s, mask=rmask)

    @triton.jit
    def _int4_gemv_kernel(
        X,
        W,
        OUT,
        S,
        LEVELS,
        N,
        K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """`out[n] = Σ_k x[k] · level(code[n, k]) · scale[n, k // 32]`, codes at 4 bits."""
        pid = tl.program_id(0)
        rows = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        rmask = rows < N
        kp: tl.constexpr = K // 2
        groups: tl.constexpr = K // 32
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for k0 in range(0, kp, BLOCK_K):
            cols = k0 + tl.arange(0, BLOCK_K)
            cmask = cols < kp
            byte = tl.load(
                W + rows[:, None] * kp + cols[None, :],
                mask=rmask[:, None] & cmask[None, :],
                other=0,
            ).to(tl.int32)
            for i in tl.static_range(2):
                code = (byte >> (4 * i)) & 15
                kk = 2 * cols + i
                level = tl.load(LEVELS + code, mask=kk[None, :] < K, other=0.0)
                scale = tl.load(
                    S + rows[:, None] * groups + (kk // 32)[None, :],
                    mask=rmask[:, None] & (kk[None, :] < K),
                    other=0.0,
                )
                t = tl.where(kk[None, :] < K, level * scale, 0.0)
                x = tl.load(X + kk, mask=kk < K, other=0.0)
                acc += tl.sum(x[None, :] * t, axis=1)
        tl.store(OUT + rows, acc, mask=rmask)

    def _launch(
        kernel: Any,
        x: torch.Tensor,
        weight: torch.Tensor,
        n: int,
        k: int,
        extra: tuple[Any, ...],
    ) -> torch.Tensor:
        """One row through the packed kernel; a batch has to fall back to cuBLAS.

        Measured on this card: at `m > 1` the padded `tl.dot` path is 1.2-2x slower
        than the dense GEMM, because cuBLAS amortises the weight read across rows
        better than a tile of unpacked fp32 can. The packed read is a single-sequence
        lever, so it is not used where it loses.
        """
        flat = x.reshape(-1, k)
        m, kp = flat.shape[0], weight.shape[1]
        if m != 1:  #: `enabled_for` already refuses a batch; keep the guard local too
            raise ValueError(f"packed read is one row, got {m}")
        out = torch.empty(n, dtype=torch.float32, device=x.device)
        block_k = max(16, min(128, kp))
        block_n = 32 if kp <= 64 else 16
        kernel[(triton.cdiv(n, block_n),)](
            flat.reshape(k).contiguous(),
            weight,
            out,
            *extra,
            n,
            k,
            block_n,
            block_k,
            num_warps=4,
            num_stages=1,
        )
        return out.reshape(*x.shape[:-1], n)

else:  # pragma: no cover - only on an install without Triton

    def _launch(
        kernel: Any,
        x: torch.Tensor,
        weight: torch.Tensor,
        n: int,
        k: int,
        extra: tuple[Any, ...],
    ) -> torch.Tensor:
        raise RuntimeError("packed matmul needs Triton; call set_packed(False)")


def ternary_matmul(x: torch.Tensor, packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """`x @ (scale · code).T` with the code read from 2-bit storage."""
    n, kp = packed.shape
    if not x.is_cuda or not _triton_ok():
        return _ternary_reference(x, packed, scale)
    return _launch(_ternary_gemv_kernel, x, packed, n, kp * 4, (scale,))


def int4_matmul(x: torch.Tensor, packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """`x @ (level(code) · group_scale).T` with the code read from 4-bit storage."""
    n, kp = packed.shape
    if not x.is_cuda or not _triton_ok():
        return _int4_reference(x, packed, scales)
    return _launch(_int4_gemv_kernel, x, packed, n, kp * 2, (scales, _levels(x.device)))


def dense_int4(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """The fp32 weight a packed int4 matrix stands for; the exactness reference."""
    n, kp = packed.shape
    k = kp * 2
    nibble = unpack_int4(packed, k)
    level = _levels(packed.device)[nibble.long()]
    return (level.reshape(n, k // 32, 32) * scales.reshape(n, k // 32, 1)).reshape(n, k)


def _ternary_reference(x: torch.Tensor, packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """The dense read of a packed ternary matrix: exact, and it materialises fp32."""
    return functional.linear(x, unpack_ternary(packed, packed.shape[1] * 4) * scale)


def _int4_reference(x: torch.Tensor, packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """The dense read of a packed int4 matrix: exact, and it materialises fp32."""
    return functional.linear(x, dense_int4(packed, scales))
