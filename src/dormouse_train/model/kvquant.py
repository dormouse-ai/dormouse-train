"""IsoQuant 3-bit KV-cache codec (blockwise SO(4) quaternion / 2D Givens rotations).

Pipeline per head vector: norm separately, normalize, rotate 4D blocks with a fixed
isoclinic quaternion pair (IsoQuant-Full) or 2D Givens angles (PlanarQuant), scalar
Lloyd-Max quantize to 3-bit Gaussian levels, pack 8 codes per 3 bytes. Decode applies
the inverse rotation and restores the norm. The codebook is unit-variance Gaussian;
encoding scales by sqrt(d) so normalized coordinates match it, decoding divides back.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from dormouse_core.errors import LoudError
from torch.nn import functional as F

# Triton kernels are untyped by construction (repo convention, cf. actstore).
# mypy: disable-error-code="untyped-decorator,no-untyped-def,misc"

__all__ = [
    "BITS",
    "CENTROIDS",
    "IsoQuantCodec",
    "block_rotation",
    "gaussian_centroids",
    "isoclinic_matrix",
    "pack_3bit",
    "quat_conj",
    "quat_mul",
    "unpack_3bit",
]

BITS = 3
LEVELS = 1 << BITS
#: Lloyd-Max centroids for N(0, 1), 8 levels (3 bits); midpoints separate buckets.
CENTROIDS: tuple[float, ...] = (
    -2.1519739683,
    -1.3439318080,
    -0.7560143795,
    -0.2450952438,
    0.2450952438,
    0.7560143795,
    1.3439318080,
    2.1519739683,
)


def gaussian_centroids(
    device: torch.device | str | None = None, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """Return the 8 Gaussian Lloyd-Max centroids as a flat tensor."""
    return torch.tensor(CENTROIDS, device=device, dtype=dtype)


def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Hamilton product of quaternions `[..., 4]` in `(w, x, y, z)` order."""
    aw, ax, ay, az = a.unbind(dim=-1)
    bw, bx, by, bz = b.unbind(dim=-1)
    return torch.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        dim=-1,
    )


def quat_conj(q: torch.Tensor) -> torch.Tensor:
    """Quaternion conjugate `(w, -x, -y, -z)`."""
    return torch.stack((q[..., 0], -q[..., 1], -q[..., 2], -q[..., 3]), dim=-1)


def _quat_left(q: torch.Tensor) -> torch.Tensor:
    """4x4 column-action matrix for left multiplication by `q [..., 4]`."""
    w, x, y, z = q.unbind(dim=-1)
    return torch.stack(
        (
            torch.stack((w, -x, -y, -z), dim=-1),
            torch.stack((x, w, -z, y), dim=-1),
            torch.stack((y, z, w, -x), dim=-1),
            torch.stack((z, -y, x, w), dim=-1),
        ),
        dim=-2,
    )


def _quat_right(q: torch.Tensor) -> torch.Tensor:
    """4x4 column-action matrix for right multiplication by `q [..., 4]`."""
    w, x, y, z = q.unbind(dim=-1)
    return torch.stack(
        (
            torch.stack((w, -x, -y, -z), dim=-1),
            torch.stack((x, w, z, -y), dim=-1),
            torch.stack((y, -z, w, x), dim=-1),
            torch.stack((z, y, -x, w), dim=-1),
        ),
        dim=-2,
    )


def isoclinic_matrix(q_l: torch.Tensor, q_r: torch.Tensor | None = None) -> torch.Tensor:
    """4x4 row-action matrices for `v -> q_l v conj(q_r)` (None keeps left only)."""
    col = _quat_left(q_l)
    if q_r is not None:
        col = col @ _quat_right(quat_conj(q_r))
    return col.transpose(-1, -2)


def block_rotation(
    head_dim: int,
    *,
    block: str = "iso",
    variant: str = "full",
    seed: int = 0,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Orthogonal block rotations `[ceil(head_dim/size), size, size]` (row convention).

    Row vectors multiply on the right (`x @ M`). `block="iso"` uses 4D quaternion
    blocks (`variant="full"` qL*x*conj(qR), `"fast"` qL*x); `block="planar"` uses 2D
    Givens rotations. Matrices are Haar-like fixed random draws from `seed`.
    """
    if block not in ("iso", "planar"):
        raise LoudError(f"rotation block={block!r} is unknown", "use block='iso' or 'planar'")
    if block == "iso" and variant not in ("full", "fast"):
        raise LoudError(f"IsoQuant variant={variant!r} is unknown", "use variant='full' or 'fast'")
    if head_dim < 1:
        raise LoudError(f"head_dim={head_dim} has no coordinates", "pass head_dim >= 1")
    size = 4 if block == "iso" else 2
    groups = (head_dim + size - 1) // size
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 1009 * size)
    if block == "planar":
        angles = torch.rand(groups, generator=gen, dtype=torch.float32) * (2.0 * math.pi)
        c, s = angles.cos(), angles.sin()
        mat = torch.stack((torch.stack((c, -s), dim=-1), torch.stack((s, c), dim=-1)), dim=-2)
        return mat.to(device=device, dtype=dtype)
    q_l = torch.randn(groups, 4, generator=gen, dtype=torch.float32)
    q_l = q_l / q_l.norm(dim=-1, keepdim=True)
    if variant == "fast":
        col = _quat_left(q_l)
    else:
        q_r = torch.randn(groups, 4, generator=gen, dtype=torch.float32)
        q_r = q_r / q_r.norm(dim=-1, keepdim=True)
        mat = isoclinic_matrix(q_l, q_r)
        return mat.to(device=device, dtype=dtype)
    #: Convert column-action `col` to row-action `col.T`.
    return col.transpose(-1, -2).to(device=device, dtype=dtype)


_ROTATION_CACHE: dict[tuple[Any, ...], torch.Tensor] = {}


def _cached_rotation(
    head_dim: int, block: str, variant: str, seed: int, device: torch.device
) -> torch.Tensor:
    key = (head_dim, block, variant, seed, str(device))
    cached = _ROTATION_CACHE.get(key)
    if cached is None:
        cached = block_rotation(
            head_dim, block=block, variant=variant, seed=seed, device=device, dtype=torch.float32
        )
        _ROTATION_CACHE[key] = cached
    return cached


def _apply_blocks(x: torch.Tensor, mat: torch.Tensor, *, inverse: bool = False) -> torch.Tensor:
    """Apply block-diagonal `mat [g, b, b]` to last dim of `x`; pad/trim if needed."""
    dim = x.shape[-1]
    groups, size = int(mat.shape[0]), int(mat.shape[1])
    if groups * size != dim:
        x = F.pad(x, (0, groups * size - dim))
    lead = x.shape[:-1]
    xb = x.reshape(-1, groups, size).unsqueeze(2)
    m = mat.transpose(-1, -2) if inverse else mat
    out = torch.matmul(xb, m).squeeze(2).reshape(*lead, groups * size)
    return out[..., :dim]


def pack_3bit(codes: torch.Tensor) -> torch.Tensor:
    """Pack integer codes `[..., d]` in 0..7 into uint8 `[..., 3*ceil(d/8)]`."""
    if codes.dtype.is_floating_point or codes.dtype == torch.bool:
        raise LoudError(f"3-bit packing needs integer codes, got {codes.dtype}", "pass uint8 codes")
    dim = codes.shape[-1]
    pad = (-int(dim)) % 8
    if pad:
        codes = F.pad(codes, (0, pad))
    c = codes.to(torch.int32).reshape(*codes.shape[:-1], -1, 8)
    b0 = c[..., 0] | (c[..., 1] << 3) | ((c[..., 2] & 3) << 6)
    b1 = (c[..., 2] >> 2) | (c[..., 3] << 1) | (c[..., 4] << 4) | ((c[..., 5] & 1) << 7)
    b2 = (c[..., 5] >> 1) | (c[..., 6] << 2) | (c[..., 7] << 5)
    return torch.stack((b0, b1, b2), dim=-1).flatten(-2).to(torch.uint8)


def unpack_3bit(packed: torch.Tensor, dim: int) -> torch.Tensor:
    """Unpack uint8 `[..., 3*ceil(dim/8)]` into int64 codes `[..., dim]`."""
    if packed.shape[-1] % 3:
        raise LoudError(
            f"packed last dim {packed.shape[-1]} is not a multiple of 3",
            "3-bit codes pack 8 values per 3 bytes",
        )
    b = packed.reshape(*packed.shape[:-1], -1, 3).to(torch.int32)
    #: 24 little-endian bits hold eight contiguous 3-bit codes.
    word = b[..., 0] | (b[..., 1] << 8) | (b[..., 2] << 16)
    codes = torch.stack(tuple((word >> shift) & 7 for shift in range(0, 24, 3)), dim=-1)
    return codes.reshape(*packed.shape[:-1], -1)[..., : int(dim)].to(torch.int64)


def _triton_ok() -> bool:
    try:
        import triton  # noqa: F401
    except ImportError:
        return False
    return True


def _pow2_dim(dim: int) -> int:
    """Power-of-two tile width covering `dim`, at least one 3-bit pack group."""
    return max(8, 1 << (int(dim) - 1).bit_length())


def _device_ok(x: torch.Tensor, device: torch.device) -> bool:
    """True when `x` is on `device` (an index-less cuda device matches any index)."""
    return x.device.type == device.type and (device.index is None or x.device.index == device.index)


if _triton_ok():  # pragma: no cover - kernel bodies run only on CUDA
    import triton
    import triton.language as tl

    @triton.jit
    def _iso_encode_kernel(
        X,
        ROT,
        MIDS,
        OUT_PACK,
        OUT_NORM,
        D: tl.constexpr,
        PAD: tl.constexpr,
        B: tl.constexpr,
        GP: tl.constexpr,
        PB: tl.constexpr,
        NG8: tl.constexpr,
        G8: tl.constexpr,
        SQRT_D: tl.constexpr,
        NORM_FP16: tl.constexpr,
    ):
        """One row: norm, normalize, block rotate, Lloyd-Max bucketize, 3-bit pack."""
        pid = tl.program_id(0)
        offs = tl.arange(0, PAD)
        valid = offs < D
        x = tl.load(X + pid * D + offs, mask=valid, other=0.0).to(tl.float32)
        norm = tl.sqrt(tl.sum(x * x, axis=0))
        direction = x / tl.maximum(norm, 1e-12)
        xb = tl.reshape(direction, (GP, B))
        g = tl.arange(0, GP)[:, None, None]
        k = tl.arange(0, B)[None, :, None]
        j = tl.arange(0, B)[None, None, :]
        mat = tl.load(ROT + g * (B * B) + k * B + j)
        rot = tl.reshape(tl.sum(xb[:, :, None] * mat, axis=1) * SQRT_D, (PAD,))
        j8 = tl.arange(0, 8)
        mids = tl.load(MIDS + j8, mask=j8 < 7, other=1.0e30)
        codes = tl.sum((rot[:, None] > mids[None, :]).to(tl.int32), axis=1)
        codes = tl.where(valid, codes, 0)
        c2 = tl.reshape(codes, (G8, 8))
        words = tl.sum(c2 << (j8 * 3)[None, :], axis=1)
        g8 = tl.arange(0, G8)
        gm = g8 < NG8
        base = pid * PB + g8 * 3
        tl.store(OUT_PACK + base, (words & 0xFF).to(tl.uint8), mask=gm)
        tl.store(OUT_PACK + base + 1, ((words >> 8) & 0xFF).to(tl.uint8), mask=gm)
        tl.store(OUT_PACK + base + 2, ((words >> 16) & 0xFF).to(tl.uint8), mask=gm)
        if NORM_FP16:
            tl.store(OUT_NORM + pid, norm.to(tl.float16))
        else:
            tl.store(OUT_NORM + pid, norm)

    @triton.jit
    def _iso_store_kernel(
        KIN,
        VIN,
        KCACHE,
        KNCACHE,
        VCACHE,
        VNCACHE,
        ROT,
        MIDS,
        AT,
        HKV,
        L,
        D: tl.constexpr,
        PAD: tl.constexpr,
        B: tl.constexpr,
        GP: tl.constexpr,
        PB: tl.constexpr,
        NG8: tl.constexpr,
        G8: tl.constexpr,
        SQRT_D: tl.constexpr,
        NORM_FP16: tl.constexpr,
        PACKED_V: tl.constexpr,
    ):
        """Encode one K and one V vector and write them at position AT in one pass."""
        pid = tl.program_id(0)
        b = pid // HKV
        kv = pid - b * HKV
        at = tl.load(AT).to(tl.int32)
        row = (b * HKV + kv) * L + at
        offs = tl.arange(0, PAD)
        valid = offs < D
        g = tl.arange(0, GP)[:, None, None]
        k3 = tl.arange(0, B)[None, :, None]
        j3 = tl.arange(0, B)[None, None, :]
        mat = tl.load(ROT + g * (B * B) + k3 * B + j3)
        j8 = tl.arange(0, 8)
        mids = tl.load(MIDS + j8, mask=j8 < 7, other=1.0e30)
        g8 = tl.arange(0, G8)
        gm = g8 < NG8
        kbase = row * PB + g8 * 3

        kx = tl.load(KIN + pid * D + offs, mask=valid, other=0.0).to(tl.float32)
        knorm = tl.sqrt(tl.sum(kx * kx, axis=0))
        kdir = kx / tl.maximum(knorm, 1e-12)
        krot = tl.reshape(
            tl.sum(tl.reshape(kdir, (GP, B))[:, :, None] * mat, axis=1) * SQRT_D, (PAD,)
        )
        kcodes = tl.sum((krot[:, None] > mids[None, :]).to(tl.int32), axis=1)
        kcodes = tl.where(valid, kcodes, 0)
        kwords = tl.sum(tl.reshape(kcodes, (G8, 8)) << (j8 * 3)[None, :], axis=1)
        tl.store(KCACHE + kbase, (kwords & 0xFF).to(tl.uint8), mask=gm)
        tl.store(KCACHE + kbase + 1, ((kwords >> 8) & 0xFF).to(tl.uint8), mask=gm)
        tl.store(KCACHE + kbase + 2, ((kwords >> 16) & 0xFF).to(tl.uint8), mask=gm)
        if NORM_FP16:
            tl.store(KNCACHE + row, knorm.to(tl.float16))
        else:
            tl.store(KNCACHE + row, knorm)

        vx = tl.load(VIN + pid * D + offs, mask=valid, other=0.0).to(tl.float32)
        if PACKED_V:
            vnorm = tl.sqrt(tl.sum(vx * vx, axis=0))
            vdir = vx / tl.maximum(vnorm, 1e-12)
            vrot = tl.reshape(
                tl.sum(tl.reshape(vdir, (GP, B))[:, :, None] * mat, axis=1) * SQRT_D, (PAD,)
            )
            vcodes = tl.sum((vrot[:, None] > mids[None, :]).to(tl.int32), axis=1)
            vcodes = tl.where(valid, vcodes, 0)
            vwords = tl.sum(tl.reshape(vcodes, (G8, 8)) << (j8 * 3)[None, :], axis=1)
            vbase = row * PB + g8 * 3
            tl.store(VCACHE + vbase, (vwords & 0xFF).to(tl.uint8), mask=gm)
            tl.store(VCACHE + vbase + 1, ((vwords >> 8) & 0xFF).to(tl.uint8), mask=gm)
            tl.store(VCACHE + vbase + 2, ((vwords >> 16) & 0xFF).to(tl.uint8), mask=gm)
            if NORM_FP16:
                tl.store(VNCACHE + row, vnorm.to(tl.float16))
            else:
                tl.store(VNCACHE + row, vnorm)
        else:
            vv = tl.load(VIN + pid * D + offs, mask=valid, other=0.0)
            tl.store(VCACHE + row * D + offs, vv, mask=valid)

    @triton.jit
    def _iso_decode_kernel(
        PACK,
        NORM,
        CENT,
        OUT,
        D: tl.constexpr,
        PB: tl.constexpr,
        NG8: tl.constexpr,
        G8: tl.constexpr,
        SQRT_D: tl.constexpr,
    ):
        """One row: unpack 3-bit codes, centroid lookup, norm/sqrt(d) scale."""
        pid = tl.program_id(0)
        g8 = tl.arange(0, G8)
        gm = g8 < NG8
        base = pid * PB + g8 * 3
        b0 = tl.load(PACK + base, mask=gm, other=0).to(tl.int32)
        b1 = tl.load(PACK + base + 1, mask=gm, other=0).to(tl.int32)
        b2 = tl.load(PACK + base + 2, mask=gm, other=0).to(tl.int32)
        words = b0 | (b1 << 8) | (b2 << 16)
        j8 = tl.arange(0, 8)
        codes = (words[:, None] >> (3 * j8)[None, :]) & 7
        vals = tl.load(CENT + codes)
        scale = tl.load(NORM + pid).to(tl.float32) / SQRT_D
        d = g8[:, None] * 8 + j8[None, :]
        tl.store(OUT + pid * D + d, vals * scale, mask=d < D)

    @triton.jit
    def _iso_rotate_kernel(
        X,
        MAT,
        OUT,
        SCALE,
        D: tl.constexpr,
        PAD: tl.constexpr,
        B: tl.constexpr,
        GP: tl.constexpr,
        INVERSE: tl.constexpr,
    ):
        """One row block-diagonal rotation `x @ M` (or `x @ M^T` when INVERSE)."""
        pid = tl.program_id(0)
        offs = tl.arange(0, PAD)
        x = tl.load(X + pid * D + offs, mask=offs < D, other=0.0).to(tl.float32) * SCALE
        xb = tl.reshape(x, (GP, B))
        g = tl.arange(0, GP)[:, None, None]
        k = tl.arange(0, B)[None, :, None]
        j = tl.arange(0, B)[None, None, :]
        if INVERSE:
            mat = tl.load(MAT + g * (B * B) + j * B + k)
        else:
            mat = tl.load(MAT + g * (B * B) + k * B + j)
        out = tl.reshape(tl.sum(xb[:, :, None] * mat, axis=1), (PAD,))
        tl.store(OUT + pid * D + offs, out, mask=offs < D)

    @triton.jit
    def _iso_qk_kernel(
        Q,
        KP,
        KN,
        CENT,
        POS,
        SCORES,
        ROT,
        HKV,
        G,
        L,
        INV_SQRT,
        Q_SCALE,
        D: tl.constexpr,
        BLOCK_L: tl.constexpr,
        PAD: tl.constexpr,
        B: tl.constexpr,
        GP: tl.constexpr,
        G8: tl.constexpr,
        PB: tl.constexpr,
        NG8: tl.constexpr,
        ROTATE_Q: tl.constexpr,
    ):
        """Single-token decode scores: (optionally rotated) q . decode_rotated(K)."""
        pid_h = tl.program_id(0)
        pid_l = tl.program_id(1)
        nh = HKV * G
        b = pid_h // nh
        rem = pid_h - b * nh
        kv = rem // G
        pos = tl.load(POS).to(tl.int32)
        l_offs = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)
        valid_l = (l_offs < L) & (l_offs <= pos)
        g8 = tl.arange(0, G8)
        j8 = tl.arange(0, 8)
        valid_g = g8 < NG8
        row_k = (b * HKV + kv) * L + l_offs
        base = row_k[:, None] * PB + g8[None, :] * 3
        m2 = valid_l[:, None] & valid_g[None, :]
        b0 = tl.load(KP + base, mask=m2, other=0).to(tl.int32)
        b1 = tl.load(KP + base + 1, mask=m2, other=0).to(tl.int32)
        b2 = tl.load(KP + base + 2, mask=m2, other=0).to(tl.int32)
        word = b0 | (b1 << 8) | (b2 << 16)
        qbase = pid_h * D
        if ROTATE_Q:
            qoff = tl.arange(0, PAD)
            qx = tl.load(Q + qbase + qoff, mask=qoff < D, other=0.0).to(tl.float32)
            qb = tl.reshape(qx * Q_SCALE, (GP, B))
            g3 = tl.arange(0, GP)[:, None, None]
            k3 = tl.arange(0, B)[None, :, None]
            j3 = tl.arange(0, B)[None, None, :]
            qmat = tl.load(ROT + g3 * (B * B) + k3 * B + j3)
            qr = tl.reshape(tl.sum(qb[:, :, None] * qmat, axis=1), (PAD,))
            qr2 = tl.reshape(qr, (G8, 8))
        acc = tl.zeros([BLOCK_L], tl.float32)
        for j in tl.static_range(0, 8):
            code = (word >> (3 * j)) & 7
            val = tl.load(CENT + code)
            d_idx = g8 * 8 + j
            if ROTATE_Q:
                qd = tl.sum(qr2 * (j8 == j).to(tl.float32)[None, :], axis=1)
            else:
                qd = tl.load(Q + qbase + d_idx, mask=d_idx < D, other=0.0).to(tl.float32)
            acc += tl.sum(val * qd[None, :], axis=1)
        norm = tl.load(KN + row_k, mask=valid_l, other=0.0).to(tl.float32)
        score = tl.where(valid_l, acc * norm * INV_SQRT, -1.0e30)
        tl.store(SCORES + pid_h * L + l_offs, score, mask=l_offs < L)

    @triton.jit
    def _iso_pv_kernel(
        PROBS,
        VP,
        VN,
        CENT,
        POS,
        OUT,
        ROT,
        HKV,
        G,
        L,
        INV_SQRT,
        NHEADS,
        D: tl.constexpr,
        BLOCK_L: tl.constexpr,
        CHUNK: tl.constexpr,
        PAD: tl.constexpr,
        B: tl.constexpr,
        GP: tl.constexpr,
        G8: tl.constexpr,
        PB: tl.constexpr,
        NG8: tl.constexpr,
        UNROTATE: tl.constexpr,
    ):
        """Decode P @ decode_rotated(V) from packed V, split over key chunks."""
        pid_h = tl.program_id(0)
        pid_c = tl.program_id(1)
        nh = HKV * G
        b = pid_h // nh
        rem = pid_h - b * nh
        kv = rem // G
        pos = tl.load(POS).to(tl.int32)
        g8 = tl.arange(0, G8)
        j8 = tl.arange(0, 8)
        valid_g = g8 < NG8
        acc = tl.zeros([G8, 8], tl.float32)
        start0 = pid_c * CHUNK
        end_c = tl.minimum(start0 + CHUNK, L)
        for start in range(start0, end_c, BLOCK_L):
            l_offs = start + tl.arange(0, BLOCK_L)
            valid_l = (l_offs < end_c) & (l_offs <= pos)
            p = tl.load(PROBS + pid_h * L + l_offs, mask=valid_l, other=0.0).to(tl.float32)
            row_v = (b * HKV + kv) * L + l_offs
            base = row_v[:, None] * PB + g8[None, :] * 3
            m2 = valid_l[:, None] & valid_g[None, :]
            b0 = tl.load(VP + base, mask=m2, other=0).to(tl.int32)
            b1 = tl.load(VP + base + 1, mask=m2, other=0).to(tl.int32)
            b2 = tl.load(VP + base + 2, mask=m2, other=0).to(tl.int32)
            word = b0 | (b1 << 8) | (b2 << 16)
            vn = tl.load(VN + row_v, mask=valid_l, other=0.0).to(tl.float32)
            w = p * vn * INV_SQRT
            codes = (word[:, :, None] >> (3 * j8)[None, None, :]) & 7
            vals = tl.load(CENT + codes)
            acc += tl.sum(w[:, None, None] * vals, axis=0)
        if UNROTATE:
            ab = tl.reshape(tl.reshape(acc, (PAD,)), (GP, B))
            g = tl.arange(0, GP)[:, None, None]
            k = tl.arange(0, B)[None, :, None]
            j = tl.arange(0, B)[None, None, :]
            inv = tl.load(ROT + g * (B * B) + j * B + k)
            d = tl.arange(0, PAD)
            out = tl.reshape(tl.sum(ab[:, :, None] * inv, axis=1), (PAD,))
            tl.store(OUT + (pid_c * NHEADS + pid_h) * D + d, out, mask=d < D)
        else:
            d = g8[:, None] * 8 + j8[None, :]
            tl.store(OUT + (pid_c * NHEADS + pid_h) * D + d, acc, mask=d < D)


class IsoQuantCodec:
    """Encode/decode head vectors as packed 3-bit Lloyd-Max codes plus a norm."""

    def __init__(
        self,
        head_dim: int,
        *,
        bits: int = BITS,
        block: str = "iso",
        variant: str = "full",
        seed: int = 0,
        norm_dtype: torch.dtype | None = None,
        centroids: torch.Tensor | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        if bits != BITS:
            raise LoudError(
                f"IsoQuant codec supports bits=3 only, got bits={bits}",
                "the 8-level Gaussian Lloyd-Max codebook is fixed at 3 bits",
            )
        if head_dim < 1:
            raise LoudError(f"head_dim={head_dim} has no coordinates", "pass head_dim >= 1")
        self.head_dim = int(head_dim)
        self.bits = bits
        self.block = block
        self.variant = variant
        self.seed = int(seed)
        self.norm_dtype = norm_dtype
        self.device = torch.device(device) if device is not None else torch.device("cpu")
        self.rotation = _cached_rotation(self.head_dim, block, variant, self.seed, self.device)
        values = (
            gaussian_centroids(self.device, torch.float32)
            if centroids is None
            else centroids.to(device=self.device, dtype=torch.float32).flatten()
        )
        if values.numel() != LEVELS or not bool(torch.all(values[1:] > values[:-1])):
            raise LoudError(
                f"centroids must be {LEVELS} strictly increasing levels, got {values.numel()}",
                "pass sorted Lloyd-Max centroids",
            )
        self.centroids = values
        self.midpoints = (values[:-1] + values[1:]) * 0.5
        self.sqrt_dim = math.sqrt(self.head_dim)
        self.packed_bytes = 3 * ((self.head_dim + 7) // 8)
        self._pad = _pow2_dim(self.head_dim)
        self._size = 4 if block == "iso" else 2
        self._groups_pad = self._pad // self._size
        self._g8 = self._pad // 8
        self._ng8 = self.packed_bytes // 3
        #: Rotation padded to the power-of-two tile with identity blocks.
        eye = torch.eye(self._size, dtype=torch.float32)
        rot_pad = eye.expand(self._groups_pad, self._size, self._size).clone()
        groups = int(self.rotation.shape[0])
        rot_pad[:groups] = self.rotation.to(device="cpu", dtype=torch.float32)
        self._rot_pad = rot_pad.to(device=self.device).contiguous()
        self._midpoints = self.midpoints.to(device=self.device, dtype=torch.float32).contiguous()
        self.centroids = self.centroids.to(device=self.device, dtype=torch.float32).contiguous()
        #: 12-bit (4 codes) lookup straight to centroid values, 16 KiB.
        word = torch.arange(4096, dtype=torch.int32)
        idx = torch.stack(tuple((word >> shift) & 7 for shift in range(0, 12, 3)), dim=-1)
        self._centroid_lut = values.cpu()[idx].to(device=self.device, dtype=torch.float32)

    @property
    def fused_ready(self) -> bool:
        """True when the CUDA Triton fast paths can run."""
        return self.device.type == "cuda" and _triton_ok()

    def _launch_encode_cuda(
        self, x: torch.Tensor, norm_dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        xc = x.contiguous()
        rows = xc.numel() // self.head_dim
        packed = torch.empty(
            (*xc.shape[:-1], self.packed_bytes), device=self.device, dtype=torch.uint8
        )
        norms = torch.empty(xc.shape[:-1], device=self.device, dtype=norm_dtype)
        if rows == 0:
            return packed, norms
        _iso_encode_kernel[(rows,)](
            xc,
            self._rot_pad,
            self._midpoints,
            packed,
            norms,
            D=self.head_dim,
            PAD=self._pad,
            B=self._size,
            GP=self._groups_pad,
            PB=self.packed_bytes,
            NG8=self._ng8,
            G8=self._g8,
            SQRT_D=self.sqrt_dim,
            NORM_FP16=norm_dtype == torch.float16,
            num_warps=1,
        )
        return packed, norms

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """`x [..., head_dim]` -> packed uint8 codes and per-vector norms."""
        if x.shape[-1] != self.head_dim:
            raise LoudError(
                f"IsoQuant encode got last dim {x.shape[-1]}, expected {self.head_dim}",
                "match the codec head_dim",
            )
        norm_dtype = self.norm_dtype or (
            torch.float16 if x.dtype in (torch.bfloat16, torch.float16) else torch.float32
        )
        if (
            self.fused_ready
            and _device_ok(x, self.device)
            and x.dtype in (torch.float32, torch.bfloat16, torch.float16)
        ):
            return self._launch_encode_cuda(x, norm_dtype)
        xf = x.to(device=self.device, dtype=torch.float32)
        norm = xf.norm(dim=-1)
        direction = xf / norm.clamp_min(1e-12).unsqueeze(-1)
        rotated = _apply_blocks(direction, self.rotation) * self.sqrt_dim
        codes = torch.bucketize(rotated, self.midpoints)
        return pack_3bit(codes), norm.to(dtype=norm_dtype)

    def decode_rotated(self, packed: torch.Tensor, norms: torch.Tensor) -> torch.Tensor:
        """Decoded values in the rotated basis (original scale), float32."""
        p = packed.to(device=self.device)
        if self.fused_ready and p.dtype == torch.uint8:
            if p.shape[-1] != self.packed_bytes:
                raise LoudError(
                    f"IsoQuant decode got {p.shape[-1]} packed bytes, expected {self.packed_bytes}",
                    "use codes from this codec's encode",
                )
            pc = p.contiguous()
            rows = pc.numel() // self.packed_bytes
            out = torch.empty(
                (*pc.shape[:-1], self.head_dim), device=self.device, dtype=torch.float32
            )
            if rows == 0:
                return out
            nf = norms.to(device=self.device)
            if nf.numel() != rows:
                raise LoudError(
                    f"IsoQuant decode got {nf.numel()} norms for {rows} codes",
                    "pass one norm per packed vector",
                )
            _iso_decode_kernel[(rows,)](
                pc,
                nf.contiguous(),
                self.centroids,
                out,
                D=self.head_dim,
                PB=self.packed_bytes,
                NG8=self._ng8,
                G8=self._g8,
                SQRT_D=self.sqrt_dim,
                num_warps=1,
            )
            return out
        b = p.to(torch.int32).reshape(*p.shape[:-1], -1, 3)
        word = b[..., 0] | (b[..., 1] << 8) | (b[..., 2] << 16)
        lut = self._centroid_lut
        low = word & 4095
        high = (word >> 12) & 4095
        vals = torch.cat((lut[low], lut[high]), dim=-1)
        vals = vals.reshape(*p.shape[:-1], -1)[..., : self.head_dim]
        scale = norms.to(device=self.device, dtype=torch.float32) / self.sqrt_dim
        return vals * scale.unsqueeze(-1)

    def _rotate_impl(self, x: torch.Tensor, *, inverse: bool, scale: float = 1.0) -> torch.Tensor:
        if (
            self.fused_ready
            and _device_ok(x, self.device)
            and x.dtype
            in (
                torch.float32,
                torch.bfloat16,
                torch.float16,
            )
        ):
            xc = x.contiguous()
            rows = xc.numel() // self.head_dim
            out = torch.empty(
                (*xc.shape[:-1], self.head_dim), device=self.device, dtype=torch.float32
            )
            if rows:
                _iso_rotate_kernel[(rows,)](
                    xc,
                    self._rot_pad,
                    out,
                    float(scale),
                    D=self.head_dim,
                    PAD=self._pad,
                    B=self._size,
                    GP=self._groups_pad,
                    INVERSE=inverse,
                    num_warps=1,
                )
            return out
        return _apply_blocks(
            x.to(device=self.device, dtype=torch.float32) * scale,
            self.rotation,
            inverse=inverse,
        )

    def rotate(self, x: torch.Tensor, *, scale: float = 1.0) -> torch.Tensor:
        """Apply the forward block rotation to last-dim vectors, float32."""
        return self._rotate_impl(x, inverse=False, scale=scale)

    def unrotate(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the inverse block rotation to last-dim vectors, float32."""
        return self._rotate_impl(x, inverse=True)

    def store_kv(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        k_cache: torch.Tensor,
        kn_cache: torch.Tensor,
        v_cache: torch.Tensor,
        vn_cache: torch.Tensor | None,
        at: torch.Tensor,
        length: int,
        *,
        packed_v: bool,
    ) -> None:
        """Encode K (and V) and write both into the decode pool at position `at`."""
        if not self.fused_ready:
            raise LoudError("fused IsoQuant store needs CUDA Triton", "use the eager path")
        kc = k.contiguous()
        vc = v.contiguous()
        batch, hkv = int(kc.shape[0]), int(kc.shape[1])
        if kc.shape[-1] != self.head_dim or vc.shape[-1] != self.head_dim:
            raise LoudError("fused IsoQuant store head_dim mismatch", "match the codec head_dim")
        norm_fp16 = k_cache.dtype == torch.uint8 and kn_cache.dtype == torch.float16
        _iso_store_kernel[(batch * hkv,)](
            kc,
            vc,
            k_cache,
            kn_cache,
            v_cache,
            kn_cache if vn_cache is None else vn_cache,
            self._rot_pad,
            self._midpoints,
            at,
            hkv,
            int(length),
            D=self.head_dim,
            PAD=self._pad,
            B=self._size,
            GP=self._groups_pad,
            PB=self.packed_bytes,
            NG8=self._ng8,
            G8=self._g8,
            SQRT_D=self.sqrt_dim,
            NORM_FP16=norm_fp16,
            PACKED_V=packed_v,
            num_warps=1,
        )

    def _attn_scores(
        self,
        q: torch.Tensor,
        packed: torch.Tensor,
        norms: torch.Tensor,
        pos: torch.Tensor,
        *,
        scale: float,
        rotate_q: bool,
    ) -> torch.Tensor:
        qc = q.contiguous()
        b, hkv, group, dim = qc.shape
        length = int(packed.shape[2])
        out = torch.empty((b, hkv * group, 1, length), device=self.device, dtype=torch.float32)
        if length == 0:
            return out
        block_l = 64
        grid = (b * hkv * group, (length + block_l - 1) // block_l)
        _iso_qk_kernel[grid](
            qc,
            packed.contiguous(),
            norms.contiguous(),
            self.centroids,
            pos,
            out,
            self._rot_pad,
            hkv,
            group,
            length,
            1.0 / self.sqrt_dim,
            float(scale),
            D=dim,
            BLOCK_L=block_l,
            PAD=self._pad,
            B=self._size,
            GP=self._groups_pad,
            G8=self._g8,
            PB=self.packed_bytes,
            NG8=self._ng8,
            ROTATE_Q=rotate_q,
            num_warps=4,
        )
        return out

    def attn_scores(
        self,
        q_rot: torch.Tensor,
        packed: torch.Tensor,
        norms: torch.Tensor,
        pos: torch.Tensor,
    ) -> torch.Tensor:
        """Decode scores `[B, n_heads, 1, L]` from packed K without unpacking the cache."""
        if not self.fused_ready:
            raise LoudError("fused IsoQuant attention needs CUDA Triton", "use the eager path")
        return self._attn_scores(q_rot, packed, norms, pos, scale=1.0, rotate_q=False)

    def attn_scores_raw(
        self,
        q: torch.Tensor,
        packed: torch.Tensor,
        norms: torch.Tensor,
        pos: torch.Tensor,
        *,
        scale: float = 1.0,
    ) -> torch.Tensor:
        """Decode scores from unrotated q: rotates q inside the QK kernel."""
        if not self.fused_ready:
            raise LoudError("fused IsoQuant attention needs CUDA Triton", "use the eager path")
        return self._attn_scores(q, packed, norms, pos, scale=scale, rotate_q=True)

    def attn_values(
        self,
        probs: torch.Tensor,
        packed: torch.Tensor,
        norms: torch.Tensor,
        pos: torch.Tensor,
        *,
        unrotate: bool = False,
    ) -> torch.Tensor:
        """Decode `P @ decode_rotated(V)` `[B, n_kv_heads, group, D]` from packed V."""
        if not self.fused_ready:
            raise LoudError("fused IsoQuant attention needs CUDA Triton", "use the eager path")
        p = probs.contiguous()
        b, hkv, group, length = p.shape
        if length == 0:
            return torch.empty(
                (b, hkv, group, self.head_dim), device=self.device, dtype=torch.float32
            )
        block_l = 32
        chunk = 256
        splits = max(1, (length + chunk - 1) // chunk)
        nheads = b * hkv * group
        partial = torch.empty(
            (splits, nheads, self.head_dim), device=self.device, dtype=torch.float32
        )
        _iso_pv_kernel[(nheads, splits)](
            p,
            packed.contiguous(),
            norms.contiguous(),
            self.centroids,
            pos,
            partial,
            self._rot_pad,
            hkv,
            group,
            length,
            1.0 / self.sqrt_dim,
            nheads,
            D=self.head_dim,
            BLOCK_L=block_l,
            CHUNK=chunk,
            PAD=self._pad,
            B=self._size,
            GP=self._groups_pad,
            G8=self._g8,
            PB=self.packed_bytes,
            NG8=self._ng8,
            UNROTATE=unrotate,
            num_warps=4,
        )
        return partial.sum(dim=0).reshape(b, hkv, group, self.head_dim)

    def decode(
        self, packed: torch.Tensor, norms: torch.Tensor, *, dtype: torch.dtype | None = None
    ) -> torch.Tensor:
        """Packed codes + norms -> reconstructed `[..., head_dim]`."""
        if packed.shape[-1] != self.packed_bytes:
            raise LoudError(
                f"IsoQuant decode got {packed.shape[-1]} packed bytes, "
                f"expected {self.packed_bytes}",
                "use codes from this codec's encode",
            )
        out = self.unrotate(self.decode_rotated(packed, norms))
        return out.to(dtype or torch.float32)

    #: Names callers reach for when thinking in quantizer terms.
    quantize = encode
    dequantize = decode
