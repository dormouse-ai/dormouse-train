"""Regression checks for the batch-12 KDA pack-norm and deferred clip fusion."""

from __future__ import annotations

import importlib.util

import pytest
import torch

_HAVE_FLA = importlib.util.find_spec("fla") is not None


def test_pack_norm_env_escape(monkeypatch: pytest.MonkeyPatch) -> None:
    from dormouse_train.model.kda import _pack_norm_requested

    monkeypatch.delenv("DORMOUSE_KDA_PACK_NORM", raising=False)
    assert _pack_norm_requested() is True
    monkeypatch.setenv("DORMOUSE_KDA_PACK_NORM", "0")
    assert _pack_norm_requested() is False
    monkeypatch.setenv("DORMOUSE_KDA_PACK_NORM", "1")
    assert _pack_norm_requested() is True


@pytest.mark.gpu
@pytest.mark.skipif(
    not (_HAVE_FLA and torch.cuda.is_available()),
    reason="fused KDA pack norm needs CUDA and flash-linear-attention",
)
def test_pack_norm_kernel_is_bitwise_the_old_pack_plus_fla_l2norm() -> None:
    from fla.modules.norm.l2norm import l2norm_fwd

    from dormouse_train.model.kda import _kda_pack_fwd_kernel, _kda_pack_fwd_norm_kernel

    torch.manual_seed(0)
    device = "cuda"
    batch, seq, heads, kv_heads, head_dim = 2, 2048, 20, 2, 64
    rows, channels = batch * seq, heads * head_dim + 2 * kv_heads * head_dim
    packed = torch.randn(rows, channels, device=device, dtype=torch.bfloat16)
    weight = torch.randn(channels, 4, device=device, dtype=torch.bfloat16) * 0.05
    bias = torch.randn(channels, device=device, dtype=torch.bfloat16) * 0.05

    q_ref = torch.empty((batch, seq, heads, head_dim), device=device, dtype=torch.bfloat16)
    k_ref = torch.empty_like(q_ref)
    v_ref = torch.empty_like(q_ref)
    _kda_pack_fwd_kernel[(rows, channels // 128)](
        packed,
        weight,
        bias,
        q_ref,
        k_ref,
        v_ref,
        seq,
        channels,
        heads * head_dim,
        kv_heads * head_dim,
        head_dim,
        GROUPS=heads // kv_heads,
        BLOCK_C=128,
        num_warps=1,
    )
    q_ref, qr_ref = l2norm_fwd(q_ref)
    k_ref, kr_ref = l2norm_fwd(k_ref)

    q = torch.empty_like(q_ref)
    k = torch.empty_like(k_ref)
    v = torch.empty_like(v_ref)
    qr = torch.empty((batch, seq, heads), device=device, dtype=torch.float32)
    kr = torch.empty_like(qr)
    _kda_pack_fwd_norm_kernel[(rows // 64, heads + 2 * kv_heads)](
        packed,
        weight,
        bias,
        q,
        k,
        v,
        qr,
        kr,
        rows,
        seq,
        channels,
        heads * head_dim,
        HEAD_DIM=head_dim,
        BT=64,
        GROUPS=heads // kv_heads,
        N_HEADS=heads,
        N_KV=kv_heads,
        EPS=1e-6,
        num_warps=8,
    )
    for got, want in ((q, q_ref), (k, k_ref), (v, v_ref), (qr, qr_ref), (kr, kr_ref)):
        assert torch.equal(got, want)
