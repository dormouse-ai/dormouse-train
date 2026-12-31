"""IsoQuant 3-bit codec: Lloyd-Max, quaternion rotation, 3-bit packing, roundtrip."""

from __future__ import annotations

import importlib.util
import math

import numpy as np
import pytest
import torch
from dormouse_core.errors import LoudError

from dormouse_train.model.kvquant import (
    BITS,
    CENTROIDS,
    LEVELS,
    IsoQuantCodec,
    block_rotation,
    gaussian_centroids,
    isoclinic_matrix,
    pack_3bit,
    quat_conj,
    quat_mul,
    unpack_3bit,
)


def _numpy_qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Independent scalar quaternion product in (w, x, y, z) order."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ]
    )


def test_gaussian_centroids_are_the_3bit_lloyd_max_levels() -> None:
    """External anchor: 8 sorted levels, symmetric, Gaussian 3-bit distortion."""
    c = gaussian_centroids(dtype=torch.float64).numpy()
    assert len(CENTROIDS) == LEVELS == 1 << BITS == 8
    assert np.all(np.diff(c) > 0)
    assert np.allclose(c + c[::-1], 0.0, atol=2e-3)
    assert np.allclose(np.sort(np.abs(c)), sorted([0.2451, 0.7560, 1.3439, 2.1520] * 2), atol=2e-3)
    # Independent grid integration of the Gaussian nearest-centroid MSE.
    z = np.linspace(-8.0, 8.0, 200001)
    pdf = np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    dist = np.min(np.abs(z[:, None] - c[None, :]), axis=1)
    mse = float((dist * dist * pdf).sum() / pdf.sum())
    assert 0.033 < mse < 0.036


def test_quaternion_sandwich_matrix_matches_independent_formula() -> None:
    """`isoclinic_matrix` row action equals `qL * v * conj(qR)` from numpy."""
    rng = np.random.default_rng(0)
    q_l = rng.normal(size=(4, 4))
    q_l /= np.linalg.norm(q_l, axis=1, keepdims=True)
    q_r = rng.normal(size=(4, 4))
    q_r /= np.linalg.norm(q_r, axis=1, keepdims=True)
    ql_t = torch.tensor(q_l, dtype=torch.float32)
    qr_t = torch.tensor(q_r, dtype=torch.float32)
    matrix = isoclinic_matrix(ql_t, qr_t).numpy()
    left = isoclinic_matrix(ql_t, None).numpy()
    conj = np.array([1.0, -1.0, -1.0, -1.0])
    for block in range(4):
        v = rng.normal(size=4)
        want = _numpy_qmul(q_l[block], _numpy_qmul(v, q_r[block] * conj))
        assert np.allclose(v @ matrix[block], want, atol=1e-5)
        assert np.allclose(v @ left[block], _numpy_qmul(q_l[block], v), atol=1e-5)


@pytest.mark.parametrize(
    ("block", "variant", "size"),
    [("iso", "full", 4), ("iso", "fast", 4), ("planar", "full", 2)],
)
def test_block_rotation_is_orthogonal_and_deterministic(
    block: str, variant: str, size: int
) -> None:
    first = block_rotation(64, block=block, variant=variant, seed=7)
    second = block_rotation(64, block=block, variant=variant, seed=7)
    assert torch.equal(first, second)
    assert first.shape == (64 // size, size, size)
    eye = torch.eye(size).expand_as(first)
    assert float((first @ first.transpose(-1, -2) - eye).abs().max()) < 1e-5


def test_pack_3bit_matches_reference_layout_and_roundtrips() -> None:
    """8 codes -> 3 bytes: c0|(c1<<3)|(c2&3)<<6, ... independent bit construction."""
    codes = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7], [7, 6, 5, 4, 3, 2, 1, 0]])
    packed = pack_3bit(codes)
    assert packed.dtype == torch.uint8
    assert packed.shape == (2, 3)
    want = np.array(
        [
            [
                0 | (1 << 3) | ((2 & 3) << 6),
                (2 >> 2) | (3 << 1) | (4 << 4) | ((5 & 1) << 7),
                (5 >> 1) | (6 << 2) | (7 << 5),
            ],
            [
                7 | (6 << 3) | ((5 & 3) << 6),
                (5 >> 2) | (4 << 1) | (3 << 4) | ((2 & 1) << 7),
                (2 >> 1) | (1 << 2) | (0 << 5),
            ],
        ],
        dtype=np.uint8,
    )
    assert np.array_equal(packed.numpy(), want)
    assert torch.equal(unpack_3bit(packed, 8), codes.to(torch.int64))

    torch.manual_seed(0)
    random_codes = torch.randint(0, 8, (5, 64))
    assert torch.equal(unpack_3bit(pack_3bit(random_codes), 64), random_codes)
    odd = torch.randint(0, 8, (3, 13))
    packed_odd = pack_3bit(odd)
    assert packed_odd.shape == (3, 6)  # ceil(13/8) * 3
    assert torch.equal(unpack_3bit(packed_odd, 13), odd)


@pytest.mark.parametrize("variant", ["full", "fast"])
def test_codec_reconstructs_with_gaussian_distortion_and_separate_norm(variant: str) -> None:
    codec = IsoQuantCodec(64, variant=variant)
    assert codec.packed_bytes == 24
    g = torch.Generator().manual_seed(1)
    x = torch.randn(64, 64, generator=g)
    packed, norms = codec.encode(x)
    assert packed.shape == (64, 24) and packed.dtype == torch.uint8
    assert norms.shape == (64,) and norms.dtype == torch.float32
    x_hat = codec.decode(packed, norms)
    rel = float((x_hat - x).norm() / x.norm())
    assert 0.15 < rel < 0.21  # sqrt(Gaussian 3-bit MSE ~0.0345) = 0.186

    scaled = x * 7.5
    packed_s, norms_s = codec.encode(scaled)
    assert torch.equal(packed_s, packed)
    assert torch.allclose(norms_s, norms * 7.5, rtol=1e-5)
    assert torch.allclose(codec.decode(packed_s, norms_s), x_hat * 7.5, atol=1e-4)

    zero = torch.zeros(2, 64)
    pz, nz = codec.encode(zero)
    assert torch.isfinite(codec.decode(pz, nz)).all()
    assert torch.equal(codec.decode(pz, nz), zero)


def test_codec_norm_storage_is_fp16_for_half_inputs_and_bf16_output() -> None:
    codec = IsoQuantCodec(32, norm_dtype=torch.float16)
    x = torch.randn(4, 32, dtype=torch.bfloat16)
    packed, norms = codec.encode(x)
    assert packed.shape == (4, 12) and packed.dtype == torch.uint8
    assert norms.dtype == torch.float16
    out = codec.decode(packed, norms, dtype=torch.bfloat16)
    assert out.dtype == torch.bfloat16 and out.shape == x.shape


def test_codec_accepts_learned_centroids_and_refuses_bad_ones() -> None:
    learned = torch.tensor([-1.5, -1.0, -0.5, -0.1, 0.1, 0.5, 1.0, 1.5], dtype=torch.float32)
    codec = IsoQuantCodec(16, centroids=learned)
    x = torch.randn(8, 16)
    packed, norms = codec.encode(x)
    assert torch.isfinite(codec.decode(packed, norms)).all()
    with pytest.raises(LoudError, match="centroids"):
        IsoQuantCodec(16, centroids=torch.arange(4.0))
    with pytest.raises(LoudError, match="bits=3"):
        IsoQuantCodec(16, bits=4)
    with pytest.raises(LoudError, match="encode"):
        codec.encode(torch.randn(2, 8))


def test_iso3_kv_bytes_ratio() -> None:
    """Measured storage: K+V 52 B vs bf16 256 B per (token, kv-head), 4.92x."""
    codec = IsoQuantCodec(64, norm_dtype=torch.float16)
    per_vector = codec.packed_bytes + 2  # fp16 norm
    assert per_vector == 26
    ratio = (2 * 64 * 2) / (2 * per_vector)  # K and V, bf16 2 B vs 26 B each
    assert ratio == pytest.approx(256 / 52)
    assert 4.9 < ratio < 5.0


def test_quat_mul_and_conj_identities() -> None:
    a = torch.randn(3, 4)
    b = torch.randn(3, 4)
    assert torch.allclose(quat_mul(a, quat_conj(a))[..., 0], (a * a).sum(-1), atol=1e-5)
    assert torch.allclose(quat_mul(a, quat_conj(a))[..., 1:], torch.zeros(3, 3), atol=1e-5)
    b = torch.randn(3, 4)
    assert torch.allclose(
        quat_mul(quat_conj(a), quat_conj(b)), quat_conj(quat_mul(b, a)), atol=1e-5
    )


_HAS_CUDA = torch.cuda.is_available()
_HAS_TRITON = importlib.util.find_spec("triton") is not None


@pytest.mark.gpu
@pytest.mark.skipif(not (_HAS_CUDA and _HAS_TRITON), reason="needs CUDA and Triton")
@pytest.mark.parametrize(("dim", "variant"), [(32, "full"), (64, "full"), (64, "fast")])
def test_fused_codec_matches_cpu_reference(dim: int, variant: str) -> None:
    """Triton encode/decode/rotate match the eager float32 codec on the same inputs."""
    device = torch.device("cuda")
    torch.manual_seed(10)
    gpu = IsoQuantCodec(dim, norm_dtype=torch.float16, variant=variant, device=device)
    cpu = IsoQuantCodec(dim, norm_dtype=torch.float16, variant=variant, device="cpu")
    assert gpu.fused_ready
    x = torch.randn(37, dim, device=device, dtype=torch.bfloat16)
    packed, norms = gpu.encode(x)
    want_p, want_n = cpu.encode(x.cpu().float())
    assert packed.shape == want_p.shape and packed.dtype == torch.uint8
    assert norms.shape == want_n.shape and norms.dtype == torch.float16
    mismatch = float((packed.cpu() != want_p).float().mean())
    assert mismatch < 0.01
    assert torch.allclose(norms.cpu().float(), want_n.float(), rtol=1e-2, atol=1e-2)

    dec = gpu.decode_rotated(packed, norms).cpu()
    want_dec = cpu.decode_rotated(want_p, want_n)
    assert torch.allclose(dec, want_dec, atol=1e-3, rtol=1e-5)

    rot = gpu.rotate(x).cpu()
    want_rot = cpu.rotate(x.cpu().float())
    assert torch.allclose(rot, want_rot, atol=1e-3, rtol=1e-5)
    assert torch.allclose(gpu.unrotate(rot.to(device)).cpu(), cpu.unrotate(want_rot), atol=1e-3)
    full = gpu.decode(packed, norms).cpu()
    assert torch.allclose(full, cpu.decode(want_p, want_n), atol=1e-3, rtol=1e-5)


@pytest.mark.gpu
@pytest.mark.skipif(not (_HAS_CUDA and _HAS_TRITON), reason="needs CUDA and Triton")
def test_fused_attention_reads_packed_codes_in_flight() -> None:
    """Decode scores and P@V from packed codes match eager rotated attention."""
    device = torch.device("cuda")
    torch.manual_seed(11)
    dim, batch, hkv, group, length, pos_value = 64, 2, 2, 3, 80, 50
    gpu = IsoQuantCodec(dim, norm_dtype=torch.float16, device=device)
    cpu = IsoQuantCodec(dim, norm_dtype=torch.float16, device="cpu")
    k = torch.randn(batch, hkv, length, dim) * 0.7
    v = torch.randn(batch, hkv, length, dim) * 0.7
    kp, kn = cpu.encode(k)
    vp, vn = cpu.encode(v)
    q = torch.randn(batch, hkv, group, dim) * 0.5
    pos = torch.tensor(pos_value, device=device, dtype=torch.long)
    scores = gpu.attn_scores(q.to(device), kp.to(device), kn.to(device), pos)
    k_rot = cpu.decode_rotated(kp, kn)
    want_scores = torch.matmul(q, k_rot.transpose(-2, -1)).reshape(batch, hkv * group, 1, length)
    mask = torch.zeros(1, 1, 1, length)
    mask[..., pos_value + 1 :] = -1e30
    want_scores = want_scores + mask
    assert torch.allclose(scores.cpu(), want_scores, atol=1e-4, rtol=1e-4)
    assert bool((scores.cpu()[..., pos_value + 1 :] == -1e30).all())
    raw_q = torch.randn(batch, hkv, group, dim, device=device, dtype=torch.bfloat16)
    scores_raw = gpu.attn_scores_raw(raw_q, kp.to(device), kn.to(device), pos, scale=0.125)
    want_raw = torch.matmul(cpu.rotate(raw_q.cpu().float() * 0.125), k_rot.transpose(-2, -1))
    want_raw = want_raw.reshape(batch, hkv * group, 1, length) + mask
    assert torch.allclose(scores_raw.cpu(), want_raw, atol=1e-4, rtol=1e-4)

    probs = torch.softmax(scores, dim=-1)
    grouped = probs.view(batch, hkv, group, length)
    out = gpu.attn_values(grouped, vp.to(device), vn.to(device), pos)
    v_rot = cpu.decode_rotated(vp, vn)
    want_out = torch.matmul(grouped.cpu(), v_rot)
    assert torch.allclose(out.cpu(), want_out, atol=1e-4, rtol=1e-4)
    out_un = gpu.attn_values(grouped, vp.to(device), vn.to(device), pos, unrotate=True)
    assert torch.allclose(out_un.cpu(), cpu.unrotate(want_out), atol=1e-4, rtol=1e-4)


@pytest.mark.gpu
@pytest.mark.skipif(not (_HAS_CUDA and _HAS_TRITON), reason="needs CUDA and Triton")
def test_fused_store_kv_writes_the_same_rows_as_encode() -> None:
    """One-pass encode+store matches encode + index_copy for iso3 and iso3k."""
    device = torch.device("cuda")
    torch.manual_seed(12)
    gpu = IsoQuantCodec(64, norm_dtype=torch.float16, device=device)
    cpu = IsoQuantCodec(64, norm_dtype=torch.float16, device="cpu")
    batch, hkv, length, at = 2, 2, 16, 5
    k = torch.randn(batch, hkv, 1, 64, device=device, dtype=torch.bfloat16)
    v = torch.randn(batch, hkv, 1, 64, device=device, dtype=torch.bfloat16)
    kp, kn = cpu.encode(k[:, :, 0].cpu().float())
    vp, vn = cpu.encode(v[:, :, 0].cpu().float())

    kc = torch.zeros(batch, hkv, length, gpu.packed_bytes, device=device, dtype=torch.uint8)
    knc = torch.zeros(batch, hkv, length, device=device, dtype=torch.float16)
    vc = torch.zeros(batch, hkv, length, gpu.packed_bytes, device=device, dtype=torch.uint8)
    vnc = torch.zeros(batch, hkv, length, device=device, dtype=torch.float16)
    pos = torch.tensor([at], device=device, dtype=torch.long)
    gpu.store_kv(k, v, kc, knc, vc, vnc, pos, length, packed_v=True)
    assert torch.equal(kc[:, :, at].cpu(), kp)
    assert torch.equal(knc[:, :, at].cpu(), kn)
    assert torch.equal(vc[:, :, at].cpu(), vp)
    assert torch.equal(vnc[:, :, at].cpu(), vn)
    assert int(kc[:, :, at - 1].sum()) == 0 and int(kc[:, :, at + 1].sum()) == 0

    vc_bf = torch.zeros(batch, hkv, length, 64, device=device, dtype=torch.bfloat16)
    gpu.store_kv(k, v, kc, knc, vc_bf, None, pos, length, packed_v=False)
    assert torch.equal(vc_bf[:, :, at].cpu(), v[:, :, 0].cpu())
    assert torch.equal(kc[:, :, at].cpu(), kp)
