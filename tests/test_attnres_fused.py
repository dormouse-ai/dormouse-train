"""AttnRes fused mix+RMSNorm and residual add: CUDA parity against the unfused path."""

from __future__ import annotations

import pytest
import torch

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton path needs CUDA")


def _ulp_max(a: torch.Tensor, b: torch.Tensor) -> int:
    """Max bf16 representable-step distance between two bf16 tensors."""

    def ordered(x: torch.Tensor) -> torch.Tensor:
        u = x.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
        mag = u & 0x7FFF
        return torch.where(u >= 0x8000, -mag, mag)

    oa, ob = ordered(a), ordered(b)
    return int((oa - ob).abs().max().item())


@needs_cuda
def test_mix_norm_matches_mix_then_norm() -> None:
    from dormouse_train.model import attnres_mix, fused

    torch.manual_seed(0)
    device = "cuda"
    batch, seq, width = 4, 32, 128
    q = torch.randn(width, device=device, dtype=torch.bfloat16)
    base = [torch.randn(batch, seq, width, device=device, dtype=torch.bfloat16) for _ in range(3)]
    w0 = torch.randn(width, device=device, dtype=torch.bfloat16)
    gout = torch.randn(batch, seq, width, device=device, dtype=torch.bfloat16)
    a = [t.clone().requires_grad_(True) for t in base]
    wr = w0.clone().requires_grad_(True)
    ref = fused.norm(attnres_mix.mix(q, a), wr, 1e-6)
    ref_loss = (ref.float() * gout.float()).sum()
    gref = torch.autograd.grad(ref_loss, [*a, wr])
    b = [t.clone().requires_grad_(True) for t in base]
    wg = w0.clone().requires_grad_(True)
    got = attnres_mix.mix_norm(q, b, wg, 1e-6)
    got_loss = (got.float() * gout.float()).sum()
    ggot = torch.autograd.grad(got_loss, [*b, wg])
    assert torch.equal(ref, got)
    for index, (want, have) in enumerate(zip(gref, ggot, strict=True)):
        if index == 3:
            assert torch.equal(want, have)
        else:
            assert _ulp_max(want, have) <= 1, index


@needs_cuda
def test_residual_add_matches_torch_cast_plus_add() -> None:
    from dormouse_train.model import attnres_mix

    torch.manual_seed(1)
    x = torch.randn(4, 32, 128, device="cuda", dtype=torch.bfloat16)
    o = torch.randn(4, 32, 128, device="cuda", dtype=torch.float32)
    assert torch.equal(attnres_mix.residual_add(x, o), x + o.to(torch.bfloat16))


@needs_cuda
def test_attnres_fused_path_matches_unfused_loss_and_grads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dormouse_train.config import ModelConfig
    from dormouse_train.model import attnres_mix
    from dormouse_train.model.model import DormouseModel

    cfg = ModelConfig(
        layers=2,
        d_model=128,
        n_heads=4,
        n_kv_heads=2,
        head_dim=32,
        d_ffn=128,
        vocab=256,
        seq_len=16,
        attn_pattern=("kda", "gqa"),
        kda_chunk=16,
        c_lat=32,
        attnres=True,
        activation_store="bf16",
    )
    torch.manual_seed(2)
    new = DormouseModel(cfg, grad_checkpoint=True).to("cuda").to(torch.bfloat16)
    old = DormouseModel(cfg, grad_checkpoint=True).to("cuda").to(torch.bfloat16)
    old.load_state_dict(new.state_dict())
    gen = torch.Generator(device="cuda").manual_seed(3)
    x = torch.randint(0, cfg.vocab, (2, cfg.seq_len), generator=gen, device="cuda")
    y = torch.randint(0, cfg.vocab, (2, cfg.seq_len), generator=gen, device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        got = new.loss(x, y)
    got.backward()
    got_grads = {n: p.grad.clone() for n, p in new.named_parameters() if p.grad is not None}
    monkeypatch.setattr(attnres_mix, "_NORM_ON", False)
    monkeypatch.setattr(attnres_mix, "_ADD_ON", False)
    monkeypatch.setattr(attnres_mix, "_ACC_ON", False)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        want = old.loss(x, y)
    want.backward()
    assert torch.equal(want.detach(), got.detach())
    for name, p in old.named_parameters():
        if p.grad is None:
            assert name not in got_grads
            continue
        have = got_grads[name]
        assert torch.isfinite(have).all(), name
        torch.testing.assert_close(have, p.grad, rtol=5e-3, atol=1e-4, msg=name)
