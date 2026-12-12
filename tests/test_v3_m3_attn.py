"""V3 M3 parity: KDA chunked vs recurrent vs numpy delta rule; GQA grouping; RoPE.

Oracles are independent: numpy sequential recurrence (eq. 1), numpy GQA with
explicit head grouping, numpy complex-multiplication RoPE. CPU, tiny shapes.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from dormouse_train.model.gqa import GQA, _rope_tables, _rotate_pairs
from dormouse_train.model.kda import KDA, backward_alpha_floor, representable_alpha_floor

torch.set_num_threads(2)


def _np_delta_rule(q, k, v, alpha, beta, state0=None):
    """Sequential delta rule in numpy. q,k,v,alpha [B,H,T,D], beta [B,H,T]."""
    B, H, T, D = q.shape
    S = np.zeros((B, H, D, D)) if state0 is None else state0.copy()
    out = np.zeros_like(v)
    for t in range(T):
        S = S * alpha[:, :, t][..., None]
        kt = k[:, :, t]
        pred = np.einsum("bhdv,bhd->bhv", S, kt)
        S = S + beta[:, :, t][..., None, None] * (
            kt[..., :, None] * (v[:, :, t] - pred)[..., None, :]
        )
        out[:, :, t] = np.einsum("bhdv,bhd->bhv", S, q[:, :, t])
    return out, S


def _rand_kda_inputs(B=2, H=3, T=16, D=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(B, H, T, D, generator=g, dtype=torch.float64)
    k = torch.randn(B, H, T, D, generator=g, dtype=torch.float64)
    k = torch.nn.functional.normalize(k, dim=-1)
    v = torch.randn(B, H, T, D, generator=g, dtype=torch.float64)
    alpha = 0.85 + 0.14 * torch.rand(B, H, T, D, generator=g, dtype=torch.float64)
    beta = torch.rand(B, H, T, generator=g, dtype=torch.float64)
    return q, k, v, alpha, beta


def test_kda_recurrent_matches_numpy_delta_rule() -> None:
    q, k, v, alpha, beta = _rand_kda_inputs()
    layer = KDA(16, 3, 8, chunk=16, device="cpu")
    out, state = layer.recurrent(q, k, v, alpha, beta)
    exp_out, exp_state = _np_delta_rule(
        q.numpy(), k.numpy(), v.numpy(), alpha.numpy(), beta.numpy()
    )
    assert np.max(np.abs(out.numpy() - exp_out)) < 1e-10
    assert np.max(np.abs(state.numpy() - exp_state)) < 1e-10


@pytest.mark.parametrize("chunk,gamma,T", [(8, 0, 16), (16, 8, 32), (64, 32, 64)])
def test_kda_chunkwise_matches_recurrent(chunk, gamma, T) -> None:
    q, k, v, alpha, beta = _rand_kda_inputs(T=T, D=8)
    layer = KDA(24, 3, 8, chunk=chunk, gamma=gamma, device="cpu")
    rec_out, rec_state = layer.recurrent(q, k, v, alpha, beta)
    got_out, got_state = layer._chunkwise(q, k, v, alpha, beta)
    assert got_out.shape == rec_out.shape
    assert torch.max(torch.abs(got_out - rec_out)).item() < 1e-9
    assert torch.max(torch.abs(got_state - rec_state)).item() < 1e-9


def test_kda_chunkwise_matches_fla_scalar_gate_convention() -> None:
    """Scalar per-head decay (FLA `g` log-space) is the alpha-constant special case.

    FLA's naive recurrent scales q by 1/sqrt(D); feeding q/sqrt(D) makes the
    conventions coincide, which pins exactly where they differ.
    """
    B, H, T, D = 2, 2, 12, 8
    q, k, v, _alpha, beta = _rand_kda_inputs(B, H, T, D, seed=3)
    g = torch.log(torch.full((B, H, T, 1), 0.9, dtype=torch.float64))
    alpha_scalar = torch.exp(g).expand(B, H, T, D).contiguous()
    layer = KDA(16, H, D, chunk=12, device="cpu")
    got, _ = layer._chunkwise(q / D**0.5, k, v, alpha_scalar, beta)
    exp, _ = _np_delta_rule(
        (q / D**0.5).numpy(), k.numpy(), v.numpy(), alpha_scalar.numpy(), beta.numpy()
    )
    assert np.max(np.abs(got.numpy() - exp)) < 1e-9


def test_kda_chunk_tiling_and_floors() -> None:
    layer = KDA(32, 2, 16, chunk=64, gamma=32, device="cpu")
    assert layer.gamma == 32 and layer.chunk == 64
    assert layer.alpha_floor == max(representable_alpha_floor(64), backward_alpha_floor(32))
    from dormouse_core.errors import LoudError

    with pytest.raises(LoudError):
        KDA(32, 2, 16, chunk=64, gamma=24, device="cpu")  # does not tile


def test_kda_clamp_flags_are_device_buffers() -> None:
    layer = KDA(32, 2, 16, n_kv_heads=1, chunk=8, device="cpu")
    with torch.no_grad():
        layer.a_bias.fill_(50.0)  # alpha collapses to the floor
    x = torch.randn(1, 8, 32)
    layer.run(x)
    assert layer._alpha_floor_seen.item() == 1.0
    min_alpha = layer._project(x)[3].min().item()
    assert abs(min_alpha - layer.alpha_floor) < 1e-6


def test_kda_run_shapes_and_state_carry() -> None:
    layer = KDA(32, 4, 16, n_kv_heads=2, chunk=8, device="cpu")
    x = torch.randn(2, 16, 32, dtype=torch.float64).to(torch.float32)
    y, state = layer.run(x)
    assert y.shape == x.shape and state.shape == (2, 4, 16, 16)
    # Kernel-level carry: split _chunkwise at a tile boundary with state0.
    # (run() splits would also need the short-conv history, which decode.py owns.)
    q, k, v, alpha, beta = _rand_kda_inputs(B=2, H=4, T=16, D=16, seed=5)
    full_out, full_state = layer._chunkwise(q, k, v, alpha, beta)
    part_out, mid = layer._chunkwise(
        q[:, :, :8], k[:, :, :8], v[:, :, :8], alpha[:, :, :8], beta[:, :, :8]
    )
    rest_out, end = layer._chunkwise(
        q[:, :, 8:], k[:, :, 8:], v[:, :, 8:], alpha[:, :, 8:], beta[:, :, 8:], state0=mid
    )
    assert torch.allclose(torch.cat([part_out, rest_out], dim=2), full_out, atol=1e-9)
    assert torch.allclose(end, full_state, atol=1e-9)


def test_rope_matches_complex_multiplication() -> None:
    x = np.random.default_rng(0).standard_normal((2, 3, 5, 8))
    cos, sin = _rope_tables(10000.0, 8, 32)
    cos5 = cos[:5].numpy()
    sin5 = sin[:5].numpy()
    got = _rotate_pairs(torch.from_numpy(x), torch.from_numpy(cos5), torch.from_numpy(sin5)).numpy()
    # Complex form: pair i as complex, multiply by exp(i * theta_{t,i}).
    z = x[..., 0::2] + 1j * x[..., 1::2]
    rot = np.exp(1j * (np.arctan2(sin5, cos5)))[None, None, :, :]
    w = z * rot
    exp = np.stack([w.real, w.imag], axis=-1).reshape(x.shape)
    assert np.max(np.abs(got - exp)) < 1e-6


def test_gqa_matches_numpy_grouped_attention() -> None:
    torch.manual_seed(0)
    d, H, HKV, D, T = 16, 6, 2, 8, 7
    layer = GQA(d, H, HKV, D, max_seq=16, rope=False)
    with torch.no_grad():
        for lin in (layer.q_proj, layer.k_proj, layer.v_proj, layer.o_proj):
            lin.weight.copy_(torch.eye(lin.weight.shape[0], lin.weight.shape[1]) * 0.5)
    x = torch.randn(1, T, d, dtype=torch.float64).to(torch.float32)
    with torch.no_grad():
        y = layer(x).numpy()
    xn = x.numpy().astype(np.float64)
    q = (xn @ layer.q_proj.weight.detach().numpy().T).reshape(1, T, H, D).transpose(0, 2, 1, 3)
    k = (xn @ layer.k_proj.weight.detach().numpy().T).reshape(1, T, HKV, D).transpose(0, 2, 1, 3)
    v = (xn @ layer.v_proj.weight.detach().numpy().T).reshape(1, T, HKV, D).transpose(0, 2, 1, 3)
    groups = H // HKV
    out = np.zeros((1, H, T, D))
    scale = D**-0.5
    for h in range(H):
        kv = h // groups  # Ainslie grouping: contiguous query heads share one kv head
        s = q[0, h] @ k[0, kv].T * scale
        s = np.where(np.triu(np.ones((T, T), bool), 1), -np.inf, s)
        p = np.exp(s - s.max(-1, keepdims=True))
        p /= p.sum(-1, keepdims=True)
        out[0, h] = p @ v[0, kv]
    exp = out.transpose(0, 2, 1, 3).reshape(1, T, H * D) @ layer.o_proj.weight.detach().numpy().T
    assert np.max(np.abs(y - exp)) < 1e-5


def test_gqa_rope_and_kv_sharing_consistency() -> None:
    torch.manual_seed(1)
    layer = GQA(16, 4, 2, 8, max_seq=16, rope=True)
    x = torch.randn(1, 6, 16)
    k1, v1 = layer.project_kv(x)
    assert k1.shape == (1, 2, 6, 8)
    y_full = layer(x)
    pos = torch.arange(6).unsqueeze(0)
    y_shared = layer.attend_from(x, (k1, v1), pos)
    assert torch.allclose(y_full, y_shared, atol=1e-6)
    # Causality: changing the last token cannot move earlier outputs.
    x2 = x.clone()
    x2[:, -1] += 10.0
    assert torch.allclose(layer(x2)[:, :-1], y_full[:, :-1], atol=1e-6)
