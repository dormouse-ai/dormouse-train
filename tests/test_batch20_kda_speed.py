"""Batch-20 speed regressions: fused KDA train epilogues and the decode cell."""

from __future__ import annotations

import pytest
import torch


def _bf16_ulp_max(a: torch.Tensor, b: torch.Tensor) -> int:
    """Max distance in bf16 representable steps (sign-magnitude -> ordered)."""

    def ordered(x: torch.Tensor) -> torch.Tensor:
        u = x.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
        mag = u & 0x7FFF
        return torch.where(u >= 0x8000, -mag, mag)

    same = (a >= 0) == (b >= 0)
    diff = (ordered(a) - ordered(b)).abs()[same]
    return int(diff.max().item()) if diff.numel() else 0


def test_rms_quant_env_escape(monkeypatch: pytest.MonkeyPatch) -> None:
    from dormouse_train.model.kda import _rms_quant_requested

    monkeypatch.delenv("DORMOUSE_KDA_RMS_QUANT", raising=False)
    assert _rms_quant_requested() is True
    monkeypatch.setenv("DORMOUSE_KDA_RMS_QUANT", "0")
    assert _rms_quant_requested() is False
    monkeypatch.setenv("DORMOUSE_KDA_RMS_QUANT", "1")
    assert _rms_quant_requested() is True


@pytest.mark.skipif(not torch.cuda.is_available(), reason="KDA tiled clamp needs CUDA")
def test_bias_clamp_tiled_matches_the_eager_formula() -> None:
    from dormouse_train.model.kda import _BiasClamp

    torch.manual_seed(0)
    batch, seq, heads, dim = 2, 64, 20, 64
    work = torch.randn(batch, seq, heads, dim, device="cuda", dtype=torch.float32)
    bias = torch.randn(heads, dim, device="cuda", dtype=torch.bfloat16)
    wmax = 0.5
    got, rowmax = _BiasClamp.apply(work, bias, wmax)
    v = work + bias.float()
    assert torch.equal(got, v.clamp_max(wmax))
    assert torch.equal(rowmax, v.max(dim=-1).values.reshape(-1))
    grad = torch.randn_like(got)
    w = work.clone().requires_grad_(True)
    out, _ = _BiasClamp.apply(w, bias, wmax)
    (out * grad).sum().backward()
    want_dx = grad * (v <= wmax)
    assert torch.equal(w.grad, want_dx)
    _, got_db, _ = _BiasClamp.backward(
        type(
            "Ctx",
            (),
            {
                "saved_tensors": ((v <= wmax).to(torch.uint8).reshape(-1, dim),),
                "shape": work.shape,
                "bias_dtype": bias.dtype,
            },
        )(),
        grad,
        None,
    )
    want_db = want_dx.reshape(-1, heads, dim).sum(0).to(bias.dtype)
    assert torch.equal(got_db, want_db)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="rms+quant kernel needs CUDA")
def test_rms_gate_quant_matches_rms_gate_and_quantise_pair() -> None:
    from dormouse_train.model import fp4_bwd
    from dormouse_train.model.kda import _RmsGate, _RmsGateQuant

    torch.manual_seed(1)
    batch, seq, heads, dim = 1, 16, 2, 64
    out = torch.randn(batch, seq, heads, dim, device="cuda", dtype=torch.bfloat16)
    gate = torch.randn(batch, seq, heads, dim, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(dim, device="cuda", dtype=torch.float32)
    y_old = _RmsGate.apply(out, gate, weight, 1e-6)
    y, codes, scales, tcodes, tscales = _RmsGateQuant.apply(out, gate, weight, 1e-6)
    assert torch.equal(y, y_old.reshape_as(y))
    ref = fp4_bwd.quantise_pair(y.reshape(-1, heads * dim))
    assert ref is not None
    r_codes, r_scales, r_tcodes, r_tscales = ref
    assert torch.equal(codes.view(torch.uint8), r_codes.view(torch.uint8))
    # Both sides allocate the scales buffers with torch.empty: only the written
    # lane slots are defined (kernel layout below), the rest is padding.
    kb4, m_, k_ = heads * dim // 64, batch * seq, heads * dim
    rows = torch.arange(m_, device="cuda")
    rbase = (rows // 128) * (kb4 * 512) + (rows % 32) * 16 + ((rows % 128) // 32) * 4
    idx = (
        rbase[:, None, None]
        + (torch.arange(kb4, device="cuda") * 512)[None, :, None]
        + torch.arange(4, device="cuda")[None, None, :]
    ).reshape(-1)
    cols = torch.arange(k_, device="cuda")
    mb4 = (m_ + 63) // 64
    tidx = (
        (cols // 128) * (mb4 * 512)
        + (cols % 32) * 16
        + ((cols % 128) // 32) * 4
        + (0 // 64) * 512
        + (0 % 64) // 16
    )
    assert torch.equal(scales.view(torch.uint8)[idx], r_scales.view(torch.uint8)[idx])
    assert torch.equal(tcodes.view(torch.uint8), r_tcodes.view(torch.uint8))
    assert torch.equal(tscales.view(torch.uint8)[tidx], r_tscales.view(torch.uint8)[tidx])
    # Backward shares `_rms_gate_bwd_kernel` with `_RmsGate`.
    dy = torch.randn_like(y)
    o1 = out.clone().requires_grad_(True)
    g1 = gate.clone().requires_grad_(True)
    w1 = weight.clone().requires_grad_(True)
    yo = _RmsGate.apply(o1, g1, w1, 1e-6)
    (yo * dy.reshape_as(yo)).sum().backward()
    o2 = out.clone().requires_grad_(True)
    g2 = gate.clone().requires_grad_(True)
    w2 = weight.clone().requires_grad_(True)
    yn, *_ = _RmsGateQuant.apply(o2, g2, w2, 1e-6)
    (yn * dy).sum().backward()
    assert torch.equal(o2.grad, o1.grad)
    assert torch.equal(g2.grad, g1.grad)
    assert torch.equal(w2.grad, w1.grad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="fused pack backward needs CUDA")
def test_kda_pack_backward_fused_matches_torch() -> None:
    """One-launch conv+SiLU+group-expand backward matches torch autograd."""
    import torch.nn.functional as F

    from dormouse_train.model.kda import _KdaPackFast

    torch.manual_seed(3)
    batch, seq, n_heads, n_kv, head_dim = 2, 64, 20, 2, 64
    d_kv, d_kv_kv = n_heads * head_dim, n_kv * head_dim
    channels, groups = d_kv + 2 * d_kv_kv, n_heads // n_kv
    packed = torch.randn(batch, seq, channels, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(channels, 4, device="cuda", dtype=torch.bfloat16) * 0.05
    bias = torch.randn(channels, device="cuda", dtype=torch.bfloat16) * 0.05
    packed.requires_grad_(True)
    weight.requires_grad_(True)
    bias.requires_grad_(True)
    q, k, v = _KdaPackFast.apply(packed, weight, bias, n_heads, n_kv, head_dim, True, False)
    gq, gk, gv = (torch.randn_like(t) for t in (q, k, v))
    ((q * gq).sum() + (k * gk).sum() + (v * gv).sum()).backward()
    got_dp, got_dw, got_db = packed.grad.clone(), weight.grad.clone(), bias.grad.clone()
    x, wref, bref = (t.detach().clone().requires_grad_(True) for t in (packed, weight, bias))
    conv = F.conv1d(
        x.transpose(1, 2), wref.reshape(channels, 1, 4), bref, padding=3, groups=channels
    )[:, :, :seq].transpose(1, 2)
    rows = F.silu(conv)
    qr = rows[..., :d_kv].reshape(batch, seq, n_heads, head_dim)
    kr = rows[..., d_kv : d_kv + d_kv_kv].reshape(batch, seq, n_kv, head_dim)
    kr = kr.repeat_interleave(groups, dim=2)
    vr = rows[..., d_kv + d_kv_kv :].reshape(batch, seq, n_kv, head_dim)
    vr = vr.repeat_interleave(groups, dim=2)
    ((qr * gq).sum() + (kr * gk).sum() + (vr * gv).sum()).backward()
    assert torch.equal(got_dp, x.grad)
    assert _bf16_ulp_max(got_dw, wref.grad) <= 1
    assert torch.equal(got_db, bref.grad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="fused decode cell needs CUDA")
def test_kda_decode_cell_matches_eager_step(monkeypatch: pytest.MonkeyPatch) -> None:
    from dormouse_train.model import lowbit_mm, quant
    from dormouse_train.model.decode import DecodeSession, _kda_cell_eligible, _KDAState
    from dormouse_train.model.kda import KDA

    prev_mode, prev_bwd = lowbit_mm.mode(), lowbit_mm.backward_mode()
    try:
        lowbit_mm.set_mode("fp4")
        lowbit_mm.set_backward("both")
        quant.set_width(2)
        torch.manual_seed(7)
        kda = KDA(128, 2, 64, n_kv_heads=1, c_lat=64, chunk=64, device="cuda")
        quant.native_ternarize(kda)
        kda = kda.to(torch.bfloat16).eval()
        x = torch.randn(1, 1, 128, device="cuda", dtype=torch.bfloat16)
        torch.manual_seed(5)
        s0 = torch.randn(1, 2, 64, 64, device="cuda", dtype=torch.float32) * 0.05
        c0 = torch.randn(1, 3, kda.packed, device="cuda", dtype=torch.bfloat16) * 0.05
        sess = DecodeSession.__new__(DecodeSession)
        st_e = _KDAState(kda, "cuda", 1, torch.bfloat16)
        st_f = _KDAState(kda, "cuda", 1, torch.bfloat16)
        for st in (st_e, st_f):
            st.S.copy_(s0)
            st.conv.copy_(c0)
        monkeypatch.setenv("DORMOUSE_KDA_DECODE_FUSED", "0")
        with torch.no_grad():
            out_e = sess._kda_step(kda, x, st_e)
        monkeypatch.setenv("DORMOUSE_KDA_DECODE_FUSED", "1")
        with torch.no_grad():
            assert _kda_cell_eligible(kda, x, st_f)
            out_f = sess._kda_step(kda, x, st_f)
        assert torch.equal(out_f, out_e)
        assert torch.equal(st_f.conv, st_e.conv)
        assert torch.equal(st_f.gated, _eager_gated(kda, x, s0, c0))
        assert torch.allclose(st_f.S, st_e.S, atol=1e-5, rtol=0.0)
    finally:
        lowbit_mm.set_mode(prev_mode)
        lowbit_mm.set_backward(prev_bwd)


def _eager_gated(kda: object, x: torch.Tensor, s0: torch.Tensor, c0: torch.Tensor) -> torch.Tensor:
    from dormouse_train.model.decode import _KDAState
    from dormouse_train.model.kda import _RmsGate

    st = _KDAState(kda, "cuda", 1, torch.bfloat16)  # type: ignore[arg-type]
    st.S.copy_(s0)
    st.conv.copy_(c0)
    with torch.no_grad():
        packed = kda.project(x)  # type: ignore[attr-defined]
        buf = torch.cat((st.conv, packed), dim=1)
        conv = kda.conv(buf.transpose(1, 2))  # type: ignore[attr-defined]
        rows = kda.activation(conv[:, :, buf.shape[1] - 1 : buf.shape[1]]).transpose(1, 2)  # type: ignore[attr-defined]
        q, k, v = kda.split(rows)  # type: ignore[attr-defined]
        q = torch.nn.functional.normalize(q, dim=-1, eps=1e-6).transpose(1, 2)[:, :, 0]
        k = torch.nn.functional.normalize(k, dim=-1, eps=1e-6).transpose(1, 2)[:, :, 0]
        v = v.transpose(1, 2)[:, :, 0]
        if (g := kda.n_heads // kda.n_kv_heads) > 1:  # type: ignore[attr-defined]
            k, v = k.repeat_interleave(g, dim=1), v.repeat_interleave(g, dim=1)
        q, k, v = q.to(torch.float32), k.to(torch.float32), v.to(torch.float32)
        work_x = x.float()
        with torch.autocast("cuda", enabled=False):
            decay = kda.a_up(kda.activation(kda.a_down(work_x))).view(  # type: ignore[attr-defined]
                1,
                1,
                kda.n_heads,
                kda.head_dim,  # type: ignore[attr-defined]
            )
            alpha = torch.exp(-torch.nn.functional.softplus(decay + kda.a_bias))  # type: ignore[attr-defined]
            alpha = alpha.transpose(1, 2)[:, :, 0]
        alpha = alpha.clamp_min(kda.alpha_floor).unsqueeze(-1)  # type: ignore[attr-defined]
        beta = (
            torch.sigmoid(kda.beta(x))  # type: ignore[attr-defined]
            .to(torch.float32)
            .transpose(1, 2)
            .unsqueeze(-1)
        )
        state = st.S * alpha
        state = state - beta * k.unsqueeze(-1) * (k.unsqueeze(-2) @ state)
        state = state + beta * k.unsqueeze(-1) * v.unsqueeze(-2)
        out = (
            torch.einsum("bhdv,bhd->bhv", state, q)
            .to(x.dtype)
            .view(
                1,
                1,
                kda.n_heads,
                kda.head_dim,  # type: ignore[attr-defined]
            )
        )
        gate_pre = kda.gate(x)  # type: ignore[attr-defined]
        return _RmsGate.apply(
            out,
            gate_pre.view(1, 1, kda.n_heads, kda.head_dim),  # type: ignore[attr-defined]
            kda.head_norm,  # type: ignore[attr-defined]
            1e-6,
        ).reshape(1, 1, kda.d_kv)  # type: ignore[attr-defined]
