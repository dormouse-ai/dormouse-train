"""Packed weight codes: 2 bits/ternary weight, 4 bits/int4 weight (decode read).

Ternary: 4 codes/byte at shifts 0,2,4,6 (`-1=10, 0=00, +1=01`, t=bit0-bit1).
Int4: 2 nibbles/byte, low first, nibble = E2M1 level index + sign bit 3.
Int4 groups are 32 along the last dim. FactorLinear stores u[in,rank], v[rank,out]
and reads x@u, x@v: packed reads therefore pack the TRANSPOSE
(`transposed_int4_codes`); a square factor is refused (orientation uncheckable).
"""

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

_packed = True
_SHIFT2 = (0, 2, 4, 6)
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
_LEVEL_TABLES: dict[str, torch.Tensor] = {}
_SHIFT_TABLES: dict[str, torch.Tensor] = {}


def _shifts(device: torch.device) -> torch.Tensor:
    key = str(device)
    table = _SHIFT_TABLES.get(key)
    if table is None:
        table = torch.tensor(_SHIFT2, dtype=torch.uint8, device=device)
        _SHIFT_TABLES[key] = table
    return table


def _levels(device: torch.device) -> torch.Tensor:
    key = str(device)
    table = _LEVEL_TABLES.get(key)
    if table is None:
        table = torch.tensor(_SIGNED_LEVELS, dtype=torch.float32, device=device)
        _LEVEL_TABLES[key] = table
    return table


def set_packed(enabled: bool) -> None:
    global _packed
    _packed = bool(enabled)


def enabled_for(x: torch.Tensor) -> bool:
    """Packed read only for one-row fp32 no-grad inputs (decode); batch keeps dense GEMM."""
    if not (_packed and x.is_cuda and x.dtype == torch.float32):
        return False
    if torch.is_grad_enabled():
        return False
    return x.numel() == x.shape[-1]


def pack_ternary(codes: torch.Tensor) -> torch.Tensor:
    if codes.shape[-1] % 4:
        raise ValueError(f"ternary packing needs k % 4 == 0, got {codes.shape[-1]}")
    two = (codes.to(torch.int8).to(torch.int32) & 0b11) - (codes < 0).to(torch.int32)
    grouped = two.to(torch.uint8).reshape(*codes.shape[:-1], codes.shape[-1] // 4, 4)
    return (grouped << _shifts(codes.device)).sum(-1).to(torch.uint8)


def unpack_ternary(packed: torch.Tensor, k: int) -> torch.Tensor:
    two = ((packed.unsqueeze(-1) >> _shifts(packed.device)) & 0b11).to(torch.int8)
    value = (two & 1) - ((two >> 1) & 1)
    return value.to(torch.float32).reshape(*packed.shape[:-1], k)


def ternary_codes(module: Any, slot: str, shadow: torch.Tensor) -> torch.Tensor:
    from . import quant

    return quant.cached_read(
        module,
        f"packed/{slot}/{quant.threshold_mode()}",
        (shadow,),
        lambda: pack_ternary(quant.ternary_codes(shadow)),
    )


def transposed_codes(module: Any, slot: str, shadow: torch.Tensor) -> torch.Tensor:
    """Packed codes of shadow.T (for [in,rank] factors read as x@u)."""
    from . import quant

    return quant.cached_read(
        module,
        f"packedT/{slot}/{quant.threshold_mode()}",
        (shadow,),
        lambda: pack_ternary(quant.ternary_codes(shadow).T.contiguous()),
    )


def pack_int4(codes: torch.Tensor) -> torch.Tensor:
    if codes.shape[-1] % 2:
        raise ValueError(f"int4 packing needs k % 2 == 0, got {codes.shape[-1]}")
    c = codes.to(torch.uint8)
    return (c[..., 0::2] | (c[..., 1::2] << 4)).to(torch.uint8)


def unpack_int4(packed: torch.Tensor, k: int) -> torch.Tensor:
    out = torch.stack((packed & 0b1111, (packed >> 4) & 0b1111), dim=-1)
    return out.reshape(*packed.shape[:-1], k)


def _int4_pack(shadow: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Nibbles of shadow + per-32 absmax/6 scale. LoudError unless last dim % 32 == 0."""
    from .lowbit import E2M1_LEVELS, INT4_GROUP

    if shadow.shape[-1] % INT4_GROUP:
        raise LoudError(
            f"int4 packing needs k % {INT4_GROUP} == 0, got {shadow.shape[-1]}",
            "the packed read applies one scale to each group of 32 weights",
        )
    rows = shadow.detach().reshape(-1, INT4_GROUP)
    scale = (rows.abs().amax(dim=1, keepdim=True) / 6.0).clamp_min(1e-8)
    levels = torch.tensor(E2M1_LEVELS, dtype=torch.float32, device=shadow.device)
    normalised = rows.abs().unsqueeze(-1) / scale.unsqueeze(-1)
    index = (normalised - levels.view(1, 1, -1)).abs().argmin(-1)
    nibble = index.to(torch.uint8) | ((rows < 0).to(torch.uint8) << 3)
    return pack_int4(nibble.reshape(shadow.shape)), scale.reshape(
        *shadow.shape[:-1], shadow.shape[-1] // INT4_GROUP
    )


def int4_codes(module: Any, slot: str, shadow: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Packed nibbles of shadow and its per-32 scale, cached per weight version."""
    from . import quant

    return cast(
        tuple[torch.Tensor, torch.Tensor],
        quant.cached_read(module, f"packed4/{slot}", (shadow,), lambda: _int4_pack(shadow)),
    )


def transposed_int4_codes(
    module: Any, slot: str, shadow: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Packed nibbles of shadow.T for a factor stored [in,rank] (read is x@shadow).

    `int4_matmul` contracts x@code.T, so [in,rank] must be packed transposed or
    the read is x@shadow.T. Square factors refused: same shape, wrong function.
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


if _triton_ok():  # pragma: no cover - kernel body runs only on CUDA
    import triton
    import triton.language as tl

    @triton.jit
    def _ternary_gemv_kernel(
        X, W, OUT, SCALE, N, K: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr
    ):
        """out[n] = scale * sum_k x[k]*code[n,k]; code = bit0-bit1 of each 2-bit field."""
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
        X, W, OUT, S, LEVELS, N, K: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr
    ):
        """out[n] = sum_k x[k]*level(code[n,k])*scale[n,k//32]."""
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
        kernel: Any, x: torch.Tensor, weight: torch.Tensor, n: int, k: int, extra: tuple[Any, ...]
    ) -> torch.Tensor:
        flat = x.reshape(-1, k)
        m, kp = flat.shape[0], weight.shape[1]
        if m != 1:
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

else:  # pragma: no cover - install without Triton

    def _launch(
        kernel: Any, x: torch.Tensor, weight: torch.Tensor, n: int, k: int, extra: tuple[Any, ...]
    ) -> torch.Tensor:
        raise RuntimeError("packed matmul needs Triton; call set_packed(False)")


def ternary_matmul(x: torch.Tensor, packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """x @ (scale*code).T from 2-bit storage (dense reference off CUDA / no Triton)."""
    n, kp = packed.shape
    if not x.is_cuda or not _triton_ok():
        return _ternary_reference(x, packed, scale)
    return _launch(_ternary_gemv_kernel, x, packed, n, kp * 4, (scale,))


def int4_matmul(x: torch.Tensor, packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """x @ (level(code)*group_scale).T from 4-bit storage."""
    n, kp = packed.shape
    if not x.is_cuda or not _triton_ok():
        return _int4_reference(x, packed, scales)
    return _launch(_int4_gemv_kernel, x, packed, n, kp * 2, (scales, _levels(x.device)))


def dense_int4(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """fp32 weight a packed int4 matrix stands for (exactness reference)."""
    n, kp = packed.shape
    k = kp * 2
    level = _levels(packed.device)[unpack_int4(packed, k).long()]
    return (level.reshape(n, k // 32, 32) * scales.reshape(n, k // 32, 1)).reshape(n, k)


def _ternary_reference(x: torch.Tensor, packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return functional.linear(x, unpack_ternary(packed, packed.shape[1] * 4) * scale)


def _int4_reference(x: torch.Tensor, packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    return functional.linear(x, dense_int4(packed, scales))
