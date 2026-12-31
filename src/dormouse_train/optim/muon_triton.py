"""Fused fp32 Muon step: batched Newton-Schulz, spectral bound and update in Triton.

The torch reference materialises one normalised fp32 copy per tensor, transposes every
tall matrix, and launches ~20k small kernels per optimizer step.  This module instead
groups the Muon matrices by original `(rows, cols)` shape and processes homogeneous
chunks through a small fixed set of kernels:

* momentum update fuses the row-norm reduction for the spectral bound;
* block power iteration (`NS_BLOCK=4`, `NS_POWER_ITERS=3`) is a sequence of tiled
  mat-vec kernels with a transposed block layout `[4, cols]`, so the bound matches
  `spectral_bound` without a copy;
* Newton-Schulz works on the short side (`m=min(r,c)`) with a symmetric rank-k update
  (`G = A A^T`, only the upper triangle is computed and mirrored), then
  `P = b G + c G^2` and `A' = a A + P A` for the logical `[m, n]` orientation; tall
  matrices read and write the original `[n, m]` layout directly, so no transpose
  copy is made;
* column/row normalisation and the decayed parameter write are two passes over a
  chunk-sized fp32 work buffer.

Workspaces are chunk-sized and reused across chunks, so the transient fp32 memory is
~0.2 GiB for the 650M model and bounds the transient work per chunk.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import torch
import triton
import triton.language as tl

__all__ = ["CHUNK_ELEMS", "CHUNK_GRAM", "FusedPlan", "available", "build_plan", "run"]

#: Tiles and chunk budgets chosen for the 5070 Ti (m=1280, n=1024/1280 shapes).
BM = 64
BK = 64
CHUNK_ELEMS = 16 * 1024 * 1024  # floats in one chunk: 2 work buffers * 64 MB
CHUNK_GRAM = 8 * 1024 * 1024  # floats in one chunk: G + P * 32 MB
MAX_VEC = 2048  # row/column vector block; model shapes are <= 1280


def available() -> bool:
    """True when CUDA and Triton are usable."""
    return torch.cuda.is_available()


@triton.jit
def _momentum_row_norms(
    PTRS_G,
    PTRS_M,
    SCRATCH,
    r,
    c,
    maxrc,
    mu,
    one_minus_mu,
    BR: tl.constexpr,
    BC: tl.constexpr,
):
    pid_r = tl.program_id(0)
    mat = tl.program_id(1)
    g_ptr = tl.load(PTRS_G + mat).to(tl.pointer_type(tl.float32))
    m_ptr = tl.load(PTRS_M + mat).to(tl.pointer_type(tl.float32))
    rows = pid_r * BR + tl.arange(0, BR)
    row_mask = rows < r
    acc = tl.zeros((BR,), dtype=tl.float32)
    for c0 in range(0, c, BC):
        cols = c0 + tl.arange(0, BC)
        mask = row_mask[:, None] & (cols[None, :] < c)
        offs = rows[:, None] * c + cols[None, :]
        old = tl.load(m_ptr + offs, mask=mask, other=0.0)
        g = tl.load(g_ptr + offs, mask=mask, other=0.0)
        new = old * mu + g * one_minus_mu
        tl.store(m_ptr + offs, new, mask=mask)
        acc += tl.sum(new * new, axis=1)
    norm = tl.sqrt(acc)
    tl.store(SCRATCH + mat * maxrc + rows, norm, mask=row_mask)


@triton.jit
def _sb_init(
    PTRS_M,
    SCRATCH,
    B_BUF,
    r,
    c,
    maxrc,
    RMAX: tl.constexpr,
    BC: tl.constexpr,
):
    mat = tl.program_id(0)
    m_ptr = tl.load(PTRS_M + mat).to(tl.pointer_type(tl.float32))
    offs = tl.arange(0, RMAX)
    vals = tl.load(SCRATCH + mat * maxrc + offs, mask=offs < r, other=-float("inf"))
    b_base = B_BUF + mat * 4 * c
    for j in tl.static_range(4):
        mx = tl.max(vals, axis=0)
        is_max = (vals == mx) & (offs < r)
        idx = tl.min(tl.where(is_max, offs, 2147483647), axis=0)
        norm = tl.maximum(mx, 1e-30)
        row_base = idx * c
        for c0 in range(0, c, BC):
            cols = c0 + tl.arange(0, BC)
            mask = cols < c
            row = tl.load(m_ptr + row_base + cols, mask=mask, other=0.0)
            tl.store(b_base + j * c + cols, row / norm, mask=mask)
        vals = tl.where(offs == idx, -float("inf"), vals)


@triton.jit
def _sb_y(
    PTRS_M,
    B_BUF,
    Y_BUF,
    r,
    c,
    BR: tl.constexpr,
    BC: tl.constexpr,
):
    pid_r = tl.program_id(0)
    mat = tl.program_id(1)
    m_ptr = tl.load(PTRS_M + mat).to(tl.pointer_type(tl.float32))
    rows = pid_r * BR + tl.arange(0, BR)
    row_mask = rows < r
    b_base = B_BUF + mat * 4 * c
    y_base = Y_BUF + mat * 4 * r
    y0 = tl.zeros((BR,), dtype=tl.float32)
    y1 = tl.zeros((BR,), dtype=tl.float32)
    y2 = tl.zeros((BR,), dtype=tl.float32)
    y3 = tl.zeros((BR,), dtype=tl.float32)
    for c0 in range(0, c, BC):
        cols = c0 + tl.arange(0, BC)
        cmask = cols < c
        mask = row_mask[:, None] & cmask[None, :]
        x = tl.load(m_ptr + rows[:, None] * c + cols[None, :], mask=mask, other=0.0)
        b0 = tl.load(b_base + 0 * c + cols, mask=cmask, other=0.0)
        b1 = tl.load(b_base + 1 * c + cols, mask=cmask, other=0.0)
        b2 = tl.load(b_base + 2 * c + cols, mask=cmask, other=0.0)
        b3 = tl.load(b_base + 3 * c + cols, mask=cmask, other=0.0)
        y0 += tl.sum(x * b0[None, :], axis=1)
        y1 += tl.sum(x * b1[None, :], axis=1)
        y2 += tl.sum(x * b2[None, :], axis=1)
        y3 += tl.sum(x * b3[None, :], axis=1)
    tl.store(y_base + 0 * r + rows, y0, mask=row_mask)
    tl.store(y_base + 1 * r + rows, y1, mask=row_mask)
    tl.store(y_base + 2 * r + rows, y2, mask=row_mask)
    tl.store(y_base + 3 * r + rows, y3, mask=row_mask)


@triton.jit
def _sb_bt(
    PTRS_M,
    Y_BUF,
    B_BUF,
    r,
    c,
    BR: tl.constexpr,
    BC: tl.constexpr,
):
    pid_c = tl.program_id(0)
    mat = tl.program_id(1)
    m_ptr = tl.load(PTRS_M + mat).to(tl.pointer_type(tl.float32))
    y_base = Y_BUF + mat * 4 * r
    b_base = B_BUF + mat * 4 * c
    cols = pid_c * BC + tl.arange(0, BC)
    cmask = cols < c
    a0 = tl.zeros((BC,), dtype=tl.float32)
    a1 = tl.zeros((BC,), dtype=tl.float32)
    a2 = tl.zeros((BC,), dtype=tl.float32)
    a3 = tl.zeros((BC,), dtype=tl.float32)
    for r0 in range(0, r, BR):
        rows = r0 + tl.arange(0, BR)
        rmask = rows < r
        mask = rmask[:, None] & cmask[None, :]
        x = tl.load(m_ptr + rows[:, None] * c + cols[None, :], mask=mask, other=0.0)
        y0 = tl.load(y_base + 0 * r + rows, mask=rmask, other=0.0)
        y1 = tl.load(y_base + 1 * r + rows, mask=rmask, other=0.0)
        y2 = tl.load(y_base + 2 * r + rows, mask=rmask, other=0.0)
        y3 = tl.load(y_base + 3 * r + rows, mask=rmask, other=0.0)
        a0 += tl.sum(x * y0[:, None], axis=0)
        a1 += tl.sum(x * y1[:, None], axis=0)
        a2 += tl.sum(x * y2[:, None], axis=0)
        a3 += tl.sum(x * y3[:, None], axis=0)
    tl.store(b_base + 0 * c + cols, a0, mask=cmask)
    tl.store(b_base + 1 * c + cols, a1, mask=cmask)
    tl.store(b_base + 2 * c + cols, a2, mask=cmask)
    tl.store(b_base + 3 * c + cols, a3, mask=cmask)


@triton.jit
def _sb_norm(
    B_BUF,
    c,
    CMASK: tl.constexpr,
):
    mat = tl.program_id(0)
    b_base = B_BUF + mat * 4 * c
    offs = tl.arange(0, CMASK)
    cmask = offs < c
    for j in range(4):
        v = tl.load(b_base + j * c + offs, mask=cmask, other=0.0)
        norm = tl.maximum(tl.sqrt(tl.sum(v * v, axis=0)), 1e-30)
        tl.store(b_base + j * c + offs, v / norm, mask=cmask)


@triton.jit
def _sb_bound(
    Y_BUF,
    BOUND,
    r,
    RMAX: tl.constexpr,
    eps,
):
    mat = tl.program_id(0)
    y_base = Y_BUF + mat * 4 * r
    offs = tl.arange(0, RMAX)
    rmask = offs < r
    v0 = tl.load(y_base + 0 * r + offs, mask=rmask, other=0.0)
    v1 = tl.load(y_base + 1 * r + offs, mask=rmask, other=0.0)
    v2 = tl.load(y_base + 2 * r + offs, mask=rmask, other=0.0)
    v3 = tl.load(y_base + 3 * r + offs, mask=rmask, other=0.0)
    n0 = tl.sqrt(tl.sum(v0 * v0, axis=0))
    n1 = tl.sqrt(tl.sum(v1 * v1, axis=0))
    n2 = tl.sqrt(tl.sum(v2 * v2, axis=0))
    n3 = tl.sqrt(tl.sum(v3 * v3, axis=0))
    bound = tl.maximum(tl.maximum(tl.maximum(n0, n1), tl.maximum(n2, n3)), eps)
    tl.store(BOUND + mat, bound)


@triton.jit
def _scale_copy(
    PTRS_SRC,
    PTRS_DST,
    BOUND,
    numel,
    BLOCK: tl.constexpr,
):
    pid_x = tl.program_id(0)
    mat = tl.program_id(1)
    src = tl.load(PTRS_SRC + mat).to(tl.pointer_type(tl.float32))
    dst = tl.load(PTRS_DST + mat).to(tl.pointer_type(tl.float32))
    inv = 1.0 / tl.load(BOUND + mat)
    offs = pid_x * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    v = tl.load(src + offs, mask=mask, other=0.0)
    tl.store(dst + offs, v * inv, mask=mask)


@triton.jit
def _syrk(
    SRC_PTRS,
    G_BUF,
    TRI_I,
    TRI_J,
    r,
    c,
    m,
    n,
    TALL: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
):
    pid_t = tl.program_id(0)
    mat = tl.program_id(1)
    bi = tl.load(TRI_I + pid_t)
    bj = tl.load(TRI_J + pid_t)
    src = tl.load(SRC_PTRS + mat).to(tl.pointer_type(tl.float32))
    g_ptr = G_BUF + mat * m * m
    ri = bi * BM + tl.arange(0, BM)
    rj = bj * BM + tl.arange(0, BM)
    mask_i = ri < m
    mask_j = rj < m
    acc = tl.zeros((BM, BM), dtype=tl.float32)
    if TALL:
        for k0 in range(0, n, BK):
            kk = k0 + tl.arange(0, BK)
            kmask = kk < n
            xi = tl.load(
                src + kk[:, None] * c + ri[None, :],
                mask=kmask[:, None] & mask_i[None, :],
                other=0.0,
            )
            xj = tl.load(
                src + kk[:, None] * c + rj[None, :],
                mask=kmask[:, None] & mask_j[None, :],
                other=0.0,
            )
            acc += tl.dot(tl.trans(xi), xj, input_precision="ieee")
    else:
        for k0 in range(0, n, BK):
            kk = k0 + tl.arange(0, BK)
            kmask = kk < n
            xi = tl.load(
                src + ri[:, None] * c + kk[None, :],
                mask=mask_i[:, None] & kmask[None, :],
                other=0.0,
            )
            xj = tl.load(
                src + rj[:, None] * c + kk[None, :],
                mask=mask_j[:, None] & kmask[None, :],
                other=0.0,
            )
            acc += tl.dot(xi, tl.trans(xj), input_precision="ieee")
    mask_ij = mask_i[:, None] & mask_j[None, :]
    tl.store(g_ptr + ri[:, None] * m + rj[None, :], acc, mask=mask_ij)
    is_off = bi != bj
    tl.store(
        g_ptr + rj[:, None] * m + ri[None, :],
        tl.trans(acc),
        mask=(mask_j[:, None] & mask_i[None, :]) & is_off,
    )


@triton.jit
def _poly(
    G_BUF,
    P_BUF,
    TRI_I,
    TRI_J,
    m,
    coef_b,
    coef_c,
    BM: tl.constexpr,
    BK: tl.constexpr,
):
    pid_t = tl.program_id(0)
    mat = tl.program_id(1)
    bi = tl.load(TRI_I + pid_t)
    bj = tl.load(TRI_J + pid_t)
    g_base = G_BUF + mat * m * m
    p_base = P_BUF + mat * m * m
    ri = bi * BM + tl.arange(0, BM)
    rj = bj * BM + tl.arange(0, BM)
    mask_i = ri < m
    mask_j = rj < m
    acc = tl.zeros((BM, BM), dtype=tl.float32)
    for k0 in range(0, m, BK):
        kk = k0 + tl.arange(0, BK)
        kmask = kk < m
        g_ik = tl.load(
            g_base + ri[:, None] * m + kk[None, :],
            mask=mask_i[:, None] & kmask[None, :],
            other=0.0,
        )
        g_kj = tl.load(
            g_base + kk[:, None] * m + rj[None, :],
            mask=kmask[:, None] & mask_j[None, :],
            other=0.0,
        )
        acc += tl.dot(g_ik, g_kj, input_precision="ieee")
    g_ij = tl.load(
        g_base + ri[:, None] * m + rj[None, :],
        mask=mask_i[:, None] & mask_j[None, :],
        other=0.0,
    )
    p = coef_b * g_ij + coef_c * acc
    mask_ij = mask_i[:, None] & mask_j[None, :]
    tl.store(p_base + ri[:, None] * m + rj[None, :], p, mask=mask_ij)
    is_off = bi != bj
    tl.store(
        p_base + rj[:, None] * m + ri[None, :],
        tl.trans(p),
        mask=(mask_j[:, None] & mask_i[None, :]) & is_off,
    )


@triton.jit
def _ns_apply(
    SRC_PTRS,
    DST_PTRS,
    P_BUF,
    r,
    c,
    m,
    n,
    coef_a,
    TALL: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)
    mat = tl.program_id(2)
    src = tl.load(SRC_PTRS + mat).to(tl.pointer_type(tl.float32))
    dst = tl.load(DST_PTRS + mat).to(tl.pointer_type(tl.float32))
    p_base = P_BUF + mat * m * m
    ri = pid_i * BM + tl.arange(0, BM)
    rj = pid_j * BN + tl.arange(0, BN)
    mask_i = ri < m
    mask_j = rj < n
    if TALL:
        # original layout is [n, m]; B' = a B + B P
        acc = tl.zeros((BN, BM), dtype=tl.float32)
        for k0 in range(0, m, BK):
            kk = k0 + tl.arange(0, BK)
            kmask = kk < m
            w = tl.load(
                src + rj[:, None] * c + kk[None, :],
                mask=mask_j[:, None] & kmask[None, :],
                other=0.0,
            )
            p = tl.load(
                p_base + kk[:, None] * m + ri[None, :],
                mask=kmask[:, None] & mask_i[None, :],
                other=0.0,
            )
            acc += tl.dot(w, p, input_precision="ieee")
        w_ij = tl.load(
            src + rj[:, None] * c + ri[None, :],
            mask=mask_j[:, None] & mask_i[None, :],
            other=0.0,
        )
        out = coef_a * w_ij + acc
        tl.store(
            dst + rj[:, None] * c + ri[None, :],
            out,
            mask=mask_j[:, None] & mask_i[None, :],
        )
    else:
        # original layout is [m, n]; B' = a B + P B
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, m, BK):
            kk = k0 + tl.arange(0, BK)
            kmask = kk < m
            p = tl.load(
                p_base + ri[:, None] * m + kk[None, :],
                mask=mask_i[:, None] & kmask[None, :],
                other=0.0,
            )
            w = tl.load(
                src + kk[:, None] * c + rj[None, :],
                mask=kmask[:, None] & mask_j[None, :],
                other=0.0,
            )
            acc += tl.dot(p, w, input_precision="ieee")
        w_ij = tl.load(
            src + ri[:, None] * c + rj[None, :],
            mask=mask_i[:, None] & mask_j[None, :],
            other=0.0,
        )
        out = coef_a * w_ij + acc
        tl.store(
            dst + ri[:, None] * c + rj[None, :],
            out,
            mask=mask_i[:, None] & mask_j[None, :],
        )


@triton.jit
def _col_norms(
    SRC_PTRS,
    SCRATCH,
    r,
    c,
    maxrc,
    eps,
    BR: tl.constexpr,
    BC: tl.constexpr,
):
    pid_c = tl.program_id(0)
    mat = tl.program_id(1)
    src = tl.load(SRC_PTRS + mat).to(tl.pointer_type(tl.float32))
    cols = pid_c * BC + tl.arange(0, BC)
    cmask = cols < c
    acc = tl.zeros((BC,), dtype=tl.float32)
    for r0 in range(0, r, BR):
        rows = r0 + tl.arange(0, BR)
        rmask = rows < r
        mask = rmask[:, None] & cmask[None, :]
        x = tl.load(src + rows[:, None] * c + cols[None, :], mask=mask, other=0.0)
        acc += tl.sum(x * x, axis=0)
    norm = tl.sqrt(acc) + eps
    tl.store(SCRATCH + mat * maxrc + cols, norm, mask=cmask)


@triton.jit
def _row_update(
    SRC_PTRS,
    PTRS_W,
    SCRATCH,
    r,
    c,
    maxrc,
    eps,
    alpha,
    decay_factor,
    CMAX: tl.constexpr,
):
    row = tl.program_id(0)
    mat = tl.program_id(1)
    src = tl.load(SRC_PTRS + mat).to(tl.pointer_type(tl.float32))
    w_ptr = tl.load(PTRS_W + mat).to(tl.pointer_type(tl.float32))
    offs = tl.arange(0, CMAX)
    cmask = offs < c
    x = tl.load(src + row * c + offs, mask=cmask, other=0.0)
    cn = tl.load(SCRATCH + mat * maxrc + offs, mask=cmask, other=1.0)
    y = x / cn
    rn = tl.sqrt(tl.sum(y * y, axis=0)) + eps
    direction = y / rn
    p = tl.load(w_ptr + row * c + offs, mask=cmask, other=0.0)
    p = p * decay_factor - alpha * direction
    tl.store(w_ptr + row * c + offs, p, mask=cmask)


@dataclass
class _Chunk:
    """One homogeneous-shape chunk of matrices (all same r, c)."""

    r: int
    c: int
    m: int
    n: int
    tall: bool
    count: int
    recs: list[tuple[torch.Tensor, int, torch.Tensor]]  # (param, elem offset, momentum)
    ptrs_w: torch.Tensor
    ptrs_m: torch.Tensor
    ptrs_g: torch.Tensor
    ptrs_a: torch.Tensor
    ptrs_b: torch.Tensor
    tri_i: torch.Tensor
    tri_j: torch.Tensor
    last_grads: list[int] | None = field(default=None)

    @property
    def num(self) -> int:
        return len(self.recs)


@dataclass
class FusedPlan:
    """Chunked workspace plus metadata for one Muon parameter group."""

    device: torch.device
    chunks: list[_Chunk]
    work_a: torch.Tensor
    work_b: torch.Tensor
    gram_g: torch.Tensor
    gram_p: torch.Tensor
    scratch: torch.Tensor
    b_buf: torch.Tensor
    y_buf: torch.Tensor
    bound: torch.Tensor

    def sync_grads(self) -> None:
        """Refresh the gradient pointer table when a step allocated new grad buffers."""
        for chunk in self.chunks:
            vals = []
            for param, off, _ in chunk.recs:
                assert param.grad is not None
                vals.append(param.grad.data_ptr() + off * 4)
            if vals != chunk.last_grads:
                chunk.ptrs_g.copy_(torch.tensor(vals, dtype=torch.int64))
                chunk.last_grads = vals


def _tri_table(m: int, device: torch.device, cache: dict[int, tuple[Any, Any]]) -> tuple[Any, Any]:
    if m not in cache:
        nt = triton.cdiv(m, BM)
        ii: list[int] = []
        jj: list[int] = []
        for bi in range(nt):
            for bj in range(bi, nt):
                ii.append(bi)
                jj.append(bj)
        cache[m] = (
            torch.tensor(ii, dtype=torch.int32, device=device),
            torch.tensor(jj, dtype=torch.int32, device=device),
        )
    return cache[m]


def build_plan(
    params: list[torch.Tensor],
    momenta: dict[int, torch.Tensor],
    device: torch.device,
) -> FusedPlan | None:
    """Return a reusable fused plan for fp32 contiguous CUDA matrices, else None."""
    if device.type != "cuda":
        return None
    groups: dict[tuple[int, int], list[tuple[torch.Tensor, int, torch.Tensor]]] = {}
    for p in params:
        if p.dtype != torch.float32 or p.device != device or not p.is_contiguous():
            return None
        g = p.grad
        if g is None or g.dtype != torch.float32 or not g.is_contiguous():
            return None
        mom = momenta.get(id(p))
        if mom is None or mom.dtype != torch.float32 or not mom.is_contiguous():
            return None
        if p.ndim == 2:
            r, c = int(p.shape[0]), int(p.shape[1])
            if max(r, c) > MAX_VEC or min(r, c) < 4:
                return None
            groups.setdefault((r, c), []).append((p, 0, mom))
        elif p.ndim == 3:
            e, r, c = (int(v) for v in p.shape)
            if max(r, c) > MAX_VEC or min(r, c) < 4:
                return None
            off = r * c
            for i in range(e):
                groups.setdefault((r, c), []).append((p, i * off, mom))
        else:
            return None
    if not groups:
        return None

    raw_chunks: list[tuple[int, int, list[tuple[torch.Tensor, int, torch.Tensor]]]] = []
    for (r, c), recs in groups.items():
        m = min(r, c)
        per_elems = max(1, CHUNK_ELEMS // (r * c))
        per_gram = max(1, CHUNK_GRAM // (m * m))
        per = max(1, min(per_elems, per_gram))
        for i in range(0, len(recs), per):
            raw_chunks.append((r, c, recs[i : i + per]))

    max_elems = 0
    max_gram = 0
    max_scratch = 0
    max_b = 0
    max_y = 0
    max_n = 0
    for r, c, recs in raw_chunks:
        n_mat = len(recs)
        max_n = max(max_n, n_mat)
        max_elems = max(max_elems, n_mat * r * c)
        max_gram = max(max_gram, n_mat * min(r, c) * min(r, c))
        max_scratch = max(max_scratch, n_mat * max(r, c))
        max_b = max(max_b, n_mat * 4 * c)
        max_y = max(max_y, n_mat * 4 * r)

    work_a = torch.empty(max_elems, dtype=torch.float32, device=device)
    work_b = torch.empty(max_elems, dtype=torch.float32, device=device)
    gram_g = torch.empty(max_gram, dtype=torch.float32, device=device)
    gram_p = torch.empty(max_gram, dtype=torch.float32, device=device)
    scratch = torch.empty(max_scratch, dtype=torch.float32, device=device)
    b_buf = torch.empty(max_b, dtype=torch.float32, device=device)
    y_buf = torch.empty(max_y, dtype=torch.float32, device=device)
    bound = torch.empty(max_n, dtype=torch.float32, device=device)

    tri_cache: dict[int, tuple[Any, Any]] = {}
    wa_ptr = work_a.data_ptr()
    wb_ptr = work_b.data_ptr()
    chunks: list[_Chunk] = []
    for r, c, recs in raw_chunks:
        m, n = min(r, c), max(r, c)
        n_mat = len(recs)
        numel = r * c
        ptrs_w = torch.tensor(
            [p.data_ptr() + off * 4 for p, off, _ in recs], dtype=torch.int64, device=device
        )
        ptrs_m = torch.tensor(
            [mom.data_ptr() + off * 4 for _, off, mom in recs], dtype=torch.int64, device=device
        )
        ptrs_g = torch.empty(n_mat, dtype=torch.int64, device=device)
        ptrs_a = torch.tensor(
            [wa_ptr + i * numel * 4 for i in range(n_mat)], dtype=torch.int64, device=device
        )
        ptrs_b = torch.tensor(
            [wb_ptr + i * numel * 4 for i in range(n_mat)], dtype=torch.int64, device=device
        )
        tri_i, tri_j = _tri_table(m, device, tri_cache)
        chunks.append(
            _Chunk(
                r=r,
                c=c,
                m=m,
                n=n,
                tall=r > c,
                count=min(4, r, c),
                recs=recs,
                ptrs_w=ptrs_w,
                ptrs_m=ptrs_m,
                ptrs_g=ptrs_g,
                ptrs_a=ptrs_a,
                ptrs_b=ptrs_b,
                tri_i=tri_i,
                tri_j=tri_j,
            )
        )
    return FusedPlan(
        device=device,
        chunks=chunks,
        work_a=work_a,
        work_b=work_b,
        gram_g=gram_g,
        gram_p=gram_p,
        scratch=scratch,
        b_buf=b_buf,
        y_buf=y_buf,
        bound=bound,
    )


def run(
    plan: FusedPlan,
    *,
    lr: float,
    momentum: float,
    decay: float,
    steps: int,
    ns_coeffs: tuple[float, float, float],
    bound_eps: float = 1e-7,
    colrow_eps: float = 1e-7,
) -> None:
    """Execute one fused Muon step over every chunk in `plan`."""
    plan.sync_grads()
    a, b, ccoef = ns_coeffs
    for ch in plan.chunks:
        r, c, m, n = ch.r, ch.c, ch.m, ch.n
        n_mat = ch.num
        maxrc = max(r, c)
        grid_rows = (triton.cdiv(r, 16), n_mat)
        _momentum_row_norms[grid_rows](
            ch.ptrs_g,
            ch.ptrs_m,
            plan.scratch,
            r,
            c,
            maxrc,
            momentum,
            1.0 - momentum,
            BR=16,
            BC=256,
            num_warps=4,
        )
        _sb_init[(n_mat,)](
            ch.ptrs_m,
            plan.scratch,
            plan.b_buf,
            r,
            c,
            maxrc,
            RMAX=MAX_VEC,
            BC=256,
            num_warps=4,
        )
        for _ in range(3):
            _sb_y[(triton.cdiv(r, 16), n_mat)](
                ch.ptrs_m,
                plan.b_buf,
                plan.y_buf,
                r,
                c,
                BR=16,
                BC=128,
                num_warps=4,
            )
            _sb_bt[(triton.cdiv(c, 64), n_mat)](
                ch.ptrs_m,
                plan.y_buf,
                plan.b_buf,
                r,
                c,
                BR=32,
                BC=64,
                num_warps=4,
            )
            _sb_norm[(n_mat,)](plan.b_buf, c, CMASK=MAX_VEC, num_warps=4)
        _sb_y[(triton.cdiv(r, 16), n_mat)](
            ch.ptrs_m,
            plan.b_buf,
            plan.y_buf,
            r,
            c,
            BR=16,
            BC=128,
            num_warps=4,
        )
        _sb_bound[(n_mat,)](plan.y_buf, plan.bound, r, RMAX=MAX_VEC, eps=bound_eps, num_warps=4)

        tri_count = ch.tri_i.numel()
        _scale_copy[(triton.cdiv(r * c, 4096), n_mat)](
            ch.ptrs_m,
            ch.ptrs_a,
            plan.bound,
            r * c,
            BLOCK=4096,
            num_warps=4,
        )
        src_ptrs = ch.ptrs_a
        final_ptrs = ch.ptrs_b
        for it in range(steps):
            dst_ptrs = ch.ptrs_b if it % 2 == 0 else ch.ptrs_a
            grid_tri = (tri_count, n_mat)
            _syrk[grid_tri](
                src_ptrs,
                plan.gram_g,
                ch.tri_i,
                ch.tri_j,
                r,
                c,
                m,
                n,
                TALL=ch.tall,
                BM=BM,
                BK=BK,
                num_warps=4,
            )
            _poly[grid_tri](
                plan.gram_g,
                plan.gram_p,
                ch.tri_i,
                ch.tri_j,
                m,
                b,
                ccoef,
                BM=BM,
                BK=BK,
                num_warps=4,
            )
            _ns_apply[(triton.cdiv(m, BM), triton.cdiv(n, BM), n_mat)](
                src_ptrs,
                dst_ptrs,
                plan.gram_p,
                r,
                c,
                m,
                n,
                a,
                TALL=ch.tall,
                BM=BM,
                BN=BM,
                BK=BK,
                num_warps=4,
            )
            src_ptrs = dst_ptrs
            final_ptrs = dst_ptrs
        _col_norms[(triton.cdiv(c, 64), n_mat)](
            final_ptrs,
            plan.scratch,
            r,
            c,
            maxrc,
            colrow_eps,
            BR=64,
            BC=64,
            num_warps=4,
        )
        alpha = lr * math.sqrt(c)
        decay_factor = 1.0 - lr * decay
        _row_update[(r, n_mat)](
            final_ptrs,
            ch.ptrs_w,
            plan.scratch,
            r,
            c,
            maxrc,
            colrow_eps,
            alpha,
            decay_factor,
            CMAX=MAX_VEC,
            num_warps=4,
        )
