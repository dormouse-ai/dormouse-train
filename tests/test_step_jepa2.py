"""Tests for faithful StepJEPA (model/step_jepa2.py): role passes, SIGReg,
backbone-pass parity, causality, gradient flow, and the <2% overhead."""

from __future__ import annotations

import torch
from torch.nn import functional as F

from dormouse_train.model.step_jepa2 import FaithfulStepJEPA, sigreg_loss
from tools.step_jepa2_action_test import PAD, VOCAB, gen_batch, make_backbone


def _model(seed: int = 0) -> FaithfulStepJEPA:
    torch.manual_seed(seed)
    return FaithfulStepJEPA(make_backbone(seed))


def test_backbone_pass_parity_with_hidden() -> None:
    """Explicit arange positions must reproduce _hidden(embedded=True)."""
    torch.manual_seed(0)
    m = _model()
    bb = m.backbone
    emb = bb.embed(torch.randint(0, VOCAB, (2, 9)))
    with torch.no_grad():
        ref = bb._hidden(emb, embedded=True)
        pos = torch.arange(9).unsqueeze(0).expand(2, 9)
        got = m.backbone_pass(emb, pos)
    assert torch.allclose(ref, got, atol=1e-5), float((ref - got).abs().max())


def test_encoder_latents_on_sphere() -> None:
    m = _model()
    batch = gen_batch(__import__("random").Random(1), 4, 2)
    z = m.encode_steps(batch["steps"])
    assert z.shape == (4, 3, 2, m.latent_dim)
    # parameter-free LN: zero mean, unit variance per slot vector
    assert torch.allclose(z.mean(dim=-1), torch.zeros(4, 3, 2), atol=1e-4)
    assert torch.allclose(z.var(dim=-1, unbiased=False), torch.ones(4, 3, 2), atol=1e-3)


def test_sigreg_gaussian_low_collapsed_high() -> None:
    torch.manual_seed(0)
    dirs = torch.randn(128, 64)
    dirs = dirs / dirs.norm(dim=-1, keepdim=True)
    gauss = torch.randn(512, 64)
    collapsed = torch.zeros(512, 64) + torch.randn(64)  # one constant vector
    low = float(sigreg_loss(gauss, dirs))
    high = float(sigreg_loss(collapsed, dirs))
    assert low < 0.05, low
    assert high > low + 0.05, (low, high)


def test_predictor_future_independence() -> None:
    """Changing a later action spec must not change an earlier candidate:
    the causal ordering inside the pass is the block-causal mask."""
    import random

    m = _model()
    m.eval()
    batch = gen_batch(random.Random(7), 4, 3)
    with torch.no_grad():
        z0 = m.encode_steps(batch["steps"][:, :1])[:, 0]
        pred_a, _ = m.rollout_sequential(batch["prompt"], batch["actions"], z0)
        actions_b = batch["actions"].clone()
        actions_b[:, 2] = (actions_b[:, 2] + 1) % VOCAB
        pred_b, _ = m.rollout_sequential(batch["prompt"], actions_b, z0)
    assert torch.allclose(pred_a[:, 0], pred_b[:, 0], atol=1e-5)
    assert torch.allclose(pred_a[:, 1], pred_b[:, 1], atol=1e-5)
    assert not torch.allclose(pred_a[:, 2], pred_b[:, 2], atol=1e-4)


def test_decoder_and_readout_shapes_and_grad() -> None:
    import random

    m = _model()
    batch = gen_batch(random.Random(3), 4, 2)
    z = m.encode_steps(batch["steps"])
    logits = m.decode_steps(z[:, 1:], batch["steps"][:, 1:])
    assert logits.shape == (4, 2, 6, VOCAB)
    loss = F.cross_entropy(logits.reshape(-1, VOCAB), batch["steps"][:, 1:].reshape(-1))
    loss.backward()
    # gold decoder loss must train the encoder side through the backbone pass
    assert m.pool_queries.grad is not None and float(m.pool_queries.grad.abs().sum()) > 0
    assert m.w_in.weight.grad is not None and float(m.w_in.weight.grad.abs().sum()) > 0
    ans = m.readout_logits(batch["prompt"], z[:, 1:], 3)
    assert ans.shape == (4, VOCAB)


def test_overhead_under_two_percent() -> None:
    m = _model()
    bb = sum(p.numel() for p in m.backbone.parameters())
    extra = m.extra_params
    assert extra / bb < 0.02, (extra, bb, extra / bb)
    total = sum(p.numel() for p in m.parameters())
    assert total == bb + extra


def test_rollout_grad_flows_to_predictor_projections() -> None:
    import random

    m = _model()
    batch = gen_batch(random.Random(11), 4, 2)
    z0 = m.encode_steps(batch["steps"][:, :1])[:, 0]
    pred, halt = m.rollout_sequential(batch["prompt"], batch["actions"], z0)
    loss = pred.float().pow(2).mean() + halt.float().pow(2).mean()
    loss.backward()
    for name, p in (("w_in", m.w_in.weight), ("w_out", m.w_out.weight), ("draft", m.draft_init)):
        assert p.grad is not None and float(p.grad.abs().sum()) > 0, name


def test_chunked_readout_shapes_and_grad() -> None:
    import random

    from tools.step_jepa2_action_test import VAL0

    m = _model()
    batch = gen_batch(random.Random(13), 4, 3)
    emitted = VAL0 + batch["values"][:, 1:]
    for full in (True, False):
        z = m.encode_steps(batch["steps"])[:, 1:]
        logits = m.readout_chunked_logits(batch["prompt"], z, emitted, 3, full_chain=full)
        assert logits.shape == (4, 3, VOCAB)
        loss = logits.float().mean()
        m.zero_grad()
        loss.backward()
        assert m.roles.grad is not None and float(m.roles.grad.abs().sum()) > 0


def test_chunked_readout_depth_beyond_chunk() -> None:
    import random

    m = _model()
    m.eval()
    batch = gen_batch(random.Random(17), 2, 8)
    z0 = m.encode_steps(batch["steps"][:, :1])[:, 0]
    with torch.no_grad():
        pred, _ = m.rollout_sequential(batch["prompt"], batch["actions"], z0)
        for full in (True, False):
            gen = m.readout_chunked_generate(batch["prompt"], pred, 3, full_chain=full)
            assert gen.shape == (2, 8)
            gen1 = m.readout_chunked_generate(
                batch["prompt"], pred, 3, window_chunks=1, full_chain=full
            )
            assert gen1.shape == (2, 8)


def test_rollout_scheduled_endpoints_match_tf_and_sequential() -> None:
    """v4 scheduled sampling: p=0 is teacher forcing, p=1 is closed loop."""
    import random

    m = _model()
    m.eval()
    batch = gen_batch(random.Random(23), 2, 6)
    gold_z = m.encode_steps(batch["steps"])
    z0 = gold_z[:, 0]
    with torch.no_grad():
        tf_pred, _ = m.predict_from_chain(batch["prompt"], gold_z, batch["actions"])
        sched0, _ = m.rollout_scheduled(batch["prompt"], batch["actions"], z0, gold_z[:, 1:], 0.0)
        seq_pred, _ = m.rollout_sequential(batch["prompt"], batch["actions"], z0)
        sched1, _ = m.rollout_scheduled(batch["prompt"], batch["actions"], z0, gold_z[:, 1:], 1.0)
        sched_mid, halt_mid = m.rollout_scheduled(
            batch["prompt"], batch["actions"], z0, gold_z[:, 1:], 0.5
        )
    assert torch.allclose(sched0, tf_pred, atol=1e-5), float((sched0 - tf_pred).abs().max())
    assert torch.allclose(sched1, seq_pred, atol=1e-5), float((sched1 - seq_pred).abs().max())
    assert sched_mid.shape == (2, 6, 2, m.latent_dim)
    assert halt_mid.shape == (2, 6)


def test_rollout_scheduled_grad_through_own_priors() -> None:
    """At p=1 the loss must reach the predictor projections via fed-back priors."""
    import random

    m = _model()
    batch = gen_batch(random.Random(29), 4, 6)
    gold_z = m.encode_steps(batch["steps"])
    pred, halt = m.rollout_scheduled(
        batch["prompt"], batch["actions"], gold_z[:, 0], gold_z[:, 1:], 1.0
    )
    loss = ((pred - gold_z[:, 1:].detach()) ** 2).mean() + halt.float().pow(2).mean()
    loss.backward()
    for name, p in (("w_in", m.w_in.weight), ("w_out", m.w_out.weight)):
        assert p.grad is not None and float(p.grad.abs().sum()) > 0, name


def test_gen_batch_depth_range_4_to_6() -> None:
    """v4 predictor training draws depths 1..6 (extends the 1..3 train stream)."""
    import random

    batch = gen_batch(random.Random(31), 64, None, depth_max=6)
    dep = batch["depth"].tolist()
    assert min(dep) >= 1 and max(dep) <= 6
    assert max(dep) >= 4  # depths 4..6 actually occur
    assert batch["actions"].shape[1] == max(dep)
    legacy = gen_batch(random.Random(31), 64, None)
    assert max(legacy["depth"].tolist()) <= 3


def test_depth8_rollout_shapes_no_crash() -> None:
    import random

    m = _model()
    m.eval()
    batch = gen_batch(random.Random(5), 4, 8)
    with torch.no_grad():
        z0 = m.encode_steps(batch["steps"][:, :1])[:, 0]
        pred, halt = m.rollout_sequential(batch["prompt"], batch["actions"], z0)
        ans = m.readout_logits(batch["prompt"], pred, 3)
    assert pred.shape == (4, 8, 2, m.latent_dim)
    assert halt.shape == (4, 8)
    assert ans.shape == (4, VOCAB)
    assert all(int(v) != PAD for v in batch["actions"].reshape(-1).tolist()[:8])
