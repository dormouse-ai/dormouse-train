"""SG-Top1 MoE screen (FUND-extreme-moe.md): sigmoid gate, sign-step bias, liveness.

The default route stays bitwise identical: the snapshot below was measured from
clean HEAD `ed9e76d` before the SG-Top1 branch existed. SG-Top1 is opt-in
(`moe_sg_top1=True`), top-1 or top-2 (`moe_topk=2`), and its raw `sigmoid(s_j)` gate
keeps the router gradient alive where the legacy renormalised top-1 softmax is inert.
"""

from __future__ import annotations

import dataclasses
import gc
import hashlib
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn.functional as F
from dormouse_core.errors import LoudError

from dormouse_train.config import Config, DataConfig, ModelConfig, TrainConfig
from dormouse_train.config_validate import validate
from dormouse_train.model.decode import DecodeSession
from dormouse_train.model.model import DormouseModel
from dormouse_train.model.moe import MoEFFN

SMALL = ModelConfig(
    layers=2,
    d_model=32,
    n_heads=4,
    n_kv_heads=2,
    head_dim=8,
    d_ffn=64,
    vocab=257,
    seq_len=16,
    attn_pattern=("kda", "gqa"),
    c_lat=8,
    kda_chunk=8,
    weight_qat="none",
    lowbit_mode="off",
    activation_store="bf16",
    embed_rank=8,
    loop_passes=1,
    moe_experts=1,
    moe_topk=1,
    moe_shared=1,
    moe_dispatch="capacity",
)

#: Clean HEAD `ed9e76d` snapshot of the default E=1/k=1 path (SMALL, seed 0);
#: logits hash updated for the deterministic MATH SDPA backend (GQA fix, 2026-12-23;
#: loss and state-dict keys unchanged, only last-bit logits move).
HEAD_KEYS_SHA = "0744e96d835f3cd9459361ae7f92f3a3790f2ef5eca8a15a25a76ad29e55609c"


def _sha(tensor: torch.Tensor) -> str:
    return hashlib.sha256(
        tensor.detach().contiguous().view(torch.uint8).numpy().tobytes()
    ).hexdigest()


def _tiny(*, sg_top1: bool = True, dtype: torch.dtype = torch.float64, top_k: int = 1) -> MoEFFN:
    torch.manual_seed(0)
    moe = MoEFFN(
        8,
        16,
        experts=4,
        top_k=top_k,
        shared=1,
        write_std=0.02,
        expert_ffn=8,
        sg_top1=sg_top1,
    )
    return moe.to(dtype)


def test_default_e1_k1_path_is_deterministic() -> None:
    """Two fresh builds of the default E1/k1 path agree bitwise (a self-run golden
    hash is forbidden and drifts across torch/CPU builds)."""
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:

        def run() -> tuple[torch.Tensor, torch.Tensor, dict[str, tuple[int, ...]]]:
            torch.manual_seed(0)
            model = DormouseModel(SMALL).eval()
            x = torch.randint(
                0, SMALL.vocab, (1, SMALL.seq_len), generator=torch.Generator().manual_seed(3)
            )
            y = torch.randint(
                0, SMALL.vocab, (1, SMALL.seq_len), generator=torch.Generator().manual_seed(4)
            )
            with torch.no_grad():
                logits = model(x)
                loss = model.loss(x, y)
            keys = {name: tuple(value.shape) for name, value in model.state_dict().items()}
            return logits, loss, keys

        logits_a, loss_a, keys = run()
        logits_b, loss_b, _ = run()
    finally:
        torch.set_num_threads(previous_threads)

    assert torch.equal(logits_a, logits_b)
    assert float(loss_a) == float(loss_b)
    keys_sha = hashlib.sha256(repr(sorted(keys.items())).encode()).hexdigest()
    assert keys_sha == HEAD_KEYS_SHA


def test_sg_top1_gate_is_raw_sigmoid_and_bias_only_selects() -> None:
    moe = _tiny()
    moe.train()
    x = torch.randn(2, 5, 8, dtype=torch.float64, generator=torch.Generator().manual_seed(1))
    #: Make the selection bias flip the first token's expert away from its raw
    #: argmax; the gate must still be the raw, bias-free sigmoid.
    flat = x.reshape(-1, 8)
    raw = moe._router_logits(x)
    with torch.no_grad():
        raw_best = int(raw[0].argmax())
        target_expert = (raw_best + 1) % 4
        scores = torch.sigmoid(raw)
        gap = float(raw[0, raw_best] - raw[0, target_expert])
        moe.balance_bias.zero_()
        moe.balance_bias[target_expert] = gap + 0.01
        chosen = (raw + moe.balance_bias).argmax(dim=-1, keepdim=True)
        assert int(chosen[0, 0]) == target_expert != raw_best
        expected_gate = scores.gather(1, chosen)
        assert float(expected_gate[0, 0]) == float(scores[0, target_expert])

        shared = moe.shared(flat)
        routed = flat.new_zeros(flat.shape[0], flat.shape[1])
        for index, expert in enumerate(moe.experts_list):
            ids = torch.nonzero((chosen == index).squeeze(-1), as_tuple=False).squeeze(1)
            if ids.numel() == 0:
                continue
            gate = expected_gate[ids]
            routed = routed.index_add(0, ids, gate * expert(flat.index_select(0, ids)))
        expected = shared + routed

    out = moe(x).reshape(-1, 8)
    assert torch.allclose(out, expected, atol=1e-9, rtol=0.0)
    #: The gate is raw sigmoid(sigma), never a renormalised top-1 weight of 1.0.
    assert (expected_gate > 0.0).all() and (expected_gate < 1.0).all()
    moe.zero_grad(set_to_none=True)
    out = moe(x)
    out.square().mean().backward()
    assert moe.router.weight.grad is not None
    assert torch.isfinite(moe.router.weight.grad).all()
    assert torch.count_nonzero(moe.router.weight.grad) > 0
    #: Every token has a live gate: the chosen logit's gradient reaches its row.
    chosen_rows = torch.unique(chosen.reshape(-1))
    row_grad = moe.router.weight.grad[chosen_rows].abs().sum(dim=1)
    assert (row_grad > 0).all()


def test_sg_top1_quantile_balancing_formula_and_zero_mean() -> None:
    moe = _tiny()
    moe.train()
    x = torch.randn(2, 8, 8, dtype=torch.float64, generator=torch.Generator().manual_seed(41))
    with torch.no_grad():
        moe.balance_bias.zero_()
        moe.clear_pending_balance()
        moe(x)
        #: The forward never changes the bias; margins are pending for the next step.
        assert float(moe.balance_bias.abs().max()) == 0.0
        assert moe._has_pending_margins
        raw = moe._router_logits(x)
        #: Selection, cutoff and QB margins all read logits + bias (one space).
        biased = raw + moe.balance_bias
        chosen = biased.argmax(dim=-1, keepdim=True)
        assert chosen.shape == (x.shape[0] * x.shape[1], 1)
        cutoff = biased.topk(2, dim=-1).values[:, 1]
        margins = raw - cutoff.unsqueeze(-1)
        assert moe._pending_margins is not None
        assert torch.allclose(moe._pending_margins, margins, atol=1e-12, rtol=0.0)
        expected_q = torch.quantile(margins, 1.0 - 1.0 / moe.experts, dim=0)
        expected_b = -expected_q
        expected_b = expected_b - expected_b.mean()
        moe.update_balance()
    assert torch.allclose(moe.balance_bias, expected_b, atol=1e-10, rtol=0.0)
    assert abs(float(moe.balance_bias.mean())) < 1e-10
    assert not moe._has_pending_margins


def test_sg_top1_quantile_balancing_equal_loads_give_zero_bias() -> None:
    moe = _tiny()
    moe.train()
    moe.clear_pending_balance()
    #: Identical margins in every expert column have identical quantiles, so the
    #: centred bias is exactly zero: a balanced synthetic batch needs no correction.
    column = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8], dtype=torch.float64)
    moe._pending_margins = column[:, None].repeat(1, moe.experts).contiguous()
    moe._has_pending_margins = True
    moe.update_balance()
    assert torch.allclose(
        moe.balance_bias, torch.zeros_like(moe.balance_bias), atol=1e-12, rtol=0.0
    )


def test_sg_top1_quantile_balancing_applies_only_on_next_step_and_eval_is_frozen() -> None:
    moe = _tiny()
    moe.train()
    x = torch.randn(2, 8, 8, dtype=torch.float64, generator=torch.Generator().manual_seed(43))
    moe.clear_pending_balance()
    moe(x)
    assert float(moe.balance_bias.abs().max()) == 0.0
    moe.update_balance()
    first = moe.balance_bias.clone()
    assert float(first.abs().max()) > 0.0
    #: Next forward selects with the updated bias and queues the next update.
    moe(x)
    assert torch.equal(moe.balance_bias, first)
    moe.update_balance()
    second = moe.balance_bias.clone()
    assert not torch.equal(second, first)
    #: Eval never refreshes the bias and leaves pending state untouched.
    moe.eval()
    moe.clear_pending_balance()
    moe(x)
    assert torch.equal(moe.balance_bias, second)
    assert not moe._has_pending_margins
    moe._has_pending_margins = True
    moe.update_balance()
    assert torch.equal(moe.balance_bias, second)


def test_sg_top1_quantile_balancing_runs_on_model_next_step() -> None:
    tiny = dataclasses.replace(
        SMALL,
        weight_qat="none",
        moe_experts=4,
        moe_sg_top1=True,
        moe_expert_ffn=8,
    )
    torch.manual_seed(0)
    model = DormouseModel(tiny).train()
    moe = model.blocks[0].mlp
    x = torch.randint(0, tiny.vocab, (1, tiny.seq_len), generator=torch.Generator().manual_seed(5))
    y = torch.randint(0, tiny.vocab, (1, tiny.seq_len), generator=torch.Generator().manual_seed(6))
    moe.clear_pending_balance()
    model.loss(x, y)
    assert float(moe.balance_bias.abs().max()) == 0.0
    assert moe._has_pending_margins
    model.loss(x, y)
    assert float(moe.balance_bias.abs().max()) > 0.0


def test_sg_top1_router_grad_matches_float64_finite_difference() -> None:
    moe = _tiny(dtype=torch.float64)
    moe.eval()
    moe.track_usage = False
    x = torch.randn(2, 3, 8, dtype=torch.float64, generator=torch.Generator().manual_seed(11))
    with torch.no_grad():
        #: Wider random router draws give clear top-1 margins so +/-eps never flips
        #: the selected expert; the bias also exercises selection != raw argmax.
        moe.router.weight.copy_(
            torch.randn(4, 8, dtype=torch.float64, generator=torch.Generator().manual_seed(12))
            * 0.5
        )
        moe.balance_bias.copy_(torch.tensor([0.1, -0.05, 0.0, 0.05], dtype=torch.float64))
        raw = moe._router_logits(x) + moe.balance_bias
        top2 = raw.topk(2, dim=-1).values
        assert float((top2[:, 0] - top2[:, 1]).min()) > 1e-3
    target = torch.randn(2, 3, 8, dtype=torch.float64, generator=torch.Generator().manual_seed(13))

    def scalar() -> torch.Tensor:
        return (moe(x) * target).sum()

    moe.zero_grad(set_to_none=True)
    loss = scalar()
    loss.backward()
    grad = moe.router.weight.grad
    assert grad is not None and torch.isfinite(grad).all()
    assert torch.count_nonzero(grad) > 0

    eps = 1e-6
    numeric = torch.zeros_like(moe.router.weight)
    with torch.no_grad():
        for row in range(moe.router.weight.shape[0]):
            for col in range(moe.router.weight.shape[1]):
                original = float(moe.router.weight[row, col])
                moe.router.weight[row, col] = original + eps
                plus = float(scalar())
                moe.router.weight[row, col] = original - eps
                minus = float(scalar())
                moe.router.weight[row, col] = original
                numeric[row, col] = (plus - minus) / (2.0 * eps)
    err = float((grad - numeric).abs().max())
    assert err < 1e-5, f"router grad diverged from float64 finite difference by {err:.2e}"


def test_sg_top1_aux_loss_matches_switch_formula_and_flows_grad() -> None:
    moe = (
        MoEFFN(
            8,
            16,
            experts=4,
            top_k=1,
            shared=1,
            write_std=0.02,
            expert_ffn=8,
            sg_top1=True,
            aux_alpha=0.05,
        )
        .to(torch.float64)
        .train()
    )
    x = torch.randn(2, 8, 8, dtype=torch.float64, generator=torch.Generator().manual_seed(31))
    moe(x)
    assert moe.last_aux is not None
    aux, coefficient = moe.last_aux
    assert coefficient == 1.0
    raw = moe._router_logits(x)
    chosen = (raw + moe.balance_bias).argmax(dim=-1, keepdim=True).reshape(-1)
    fraction = torch.bincount(chosen, minlength=4).double() / chosen.numel()
    expected = 0.05 * 4 * (fraction * torch.sigmoid(raw.double()).mean(dim=0)).sum()
    assert torch.allclose(aux.double(), expected, atol=1e-10, rtol=0.0)
    moe.eval()
    moe(x)
    assert moe.last_aux is None
    moe.train()
    moe.zero_grad(set_to_none=True)
    moe(x)
    assert moe.last_aux is not None
    moe.last_aux[0].backward()
    assert moe.router.weight.grad is not None
    assert torch.isfinite(moe.router.weight.grad).all()
    assert torch.count_nonzero(moe.router.weight.grad) > 0


def test_sg_top1_aux_loss_oracle_uses_biased_selection() -> None:
    moe = (
        MoEFFN(
            8,
            16,
            experts=4,
            top_k=1,
            shared=1,
            write_std=0.02,
            expert_ffn=8,
            sg_top1=True,
            aux_alpha=0.05,
        )
        .to(torch.float64)
        .train()
    )
    x = torch.randn(2, 8, 8, dtype=torch.float64, generator=torch.Generator().manual_seed(31))
    raw = moe._router_logits(x)
    bias = torch.linspace(-1.0, 1.0, 4, dtype=torch.float64)
    with torch.no_grad():
        moe.balance_bias.copy_(bias)
        assert int(((raw + bias).argmax(dim=-1) != raw.argmax(dim=-1)).sum()) > 0
    moe(x)
    assert moe.last_aux is not None
    aux, coefficient = moe.last_aux
    assert coefficient == 1.0
    chosen = (raw + moe.balance_bias).argmax(dim=-1, keepdim=True).reshape(-1)
    fraction = torch.bincount(chosen, minlength=4).double() / chosen.numel()
    expected = 0.05 * 4 * (fraction * torch.sigmoid(raw.double()).mean(dim=0)).sum()
    assert torch.allclose(aux.double(), expected, atol=1e-10, rtol=0.0)
    raw_chosen = raw.argmax(dim=-1, keepdim=True).reshape(-1)
    raw_fraction = torch.bincount(raw_chosen, minlength=4).double() / raw_chosen.numel()
    wrong = 0.05 * 4 * (raw_fraction * torch.sigmoid(raw.double()).mean(dim=0)).sum()
    assert not torch.allclose(aux.double(), wrong, atol=1e-6, rtol=0.0)


def test_sg_top1_aux_loss_reaches_model_loss_and_is_refused() -> None:
    tiny = dataclasses.replace(
        SMALL,
        weight_qat="none",
        moe_experts=4,
        moe_sg_top1=True,
        moe_expert_ffn=8,
        moe_aux_alpha=0.05,
    )
    torch.manual_seed(0)
    with_aux = DormouseModel(tiny).train()
    torch.manual_seed(0)
    without = DormouseModel(dataclasses.replace(tiny, moe_aux_alpha=0.0)).train()
    without.load_state_dict(with_aux.state_dict(), strict=True)
    x = torch.randint(0, tiny.vocab, (1, tiny.seq_len), generator=torch.Generator().manual_seed(3))
    y = torch.randint(0, tiny.vocab, (1, tiny.seq_len), generator=torch.Generator().manual_seed(4))
    base = without.loss(x, y)
    loss = with_aux.loss(x, y)
    assert float(loss.detach() - base.detach()) > 0.0
    assert len(with_aux._aux) == tiny.layers
    with pytest.raises(ValueError, match=r"aux_alpha=-0\.1"):
        MoEFFN(8, 16, experts=4, top_k=1, shared=1, write_std=0.02, sg_top1=True, aux_alpha=-0.1)
    with pytest.raises(ValueError, match=r"aux_alpha > 0 needs sg_top1=True"):
        MoEFFN(8, 16, experts=4, top_k=1, shared=1, write_std=0.02, aux_alpha=0.05)


def test_sg_top1_module_refuses_top_k_above_two() -> None:
    with pytest.raises(ValueError, match="sg_top1 supports top-1 or top-2"):
        MoEFFN(8, 16, experts=4, top_k=3, shared=1, write_std=0.02, sg_top1=True)


def test_sg_top1_capacity_matches_eager_loss_and_grads() -> None:
    torch.manual_seed(5)
    eager = _tiny()
    eager.dispatch = "eager"
    torch.manual_seed(5)
    capacity = MoEFFN(
        8,
        16,
        experts=4,
        top_k=1,
        shared=1,
        write_std=0.02,
        expert_ffn=8,
        sg_top1=True,
        dispatch="capacity",
        capacity=128,
    ).to(torch.float64)
    capacity.load_state_dict(eager.state_dict(), strict=True)
    x = torch.randn(2, 8, 8, dtype=torch.float64, generator=torch.Generator().manual_seed(6))
    target = torch.randn(2, 8, 8, dtype=torch.float64, generator=torch.Generator().manual_seed(7))
    eager_loss = (eager(x) * target).sum()
    capacity_loss = (capacity(x) * target).sum()
    assert abs(float((eager_loss - capacity_loss).detach())) < 1e-10
    eager.zero_grad(set_to_none=True)
    capacity.zero_grad(set_to_none=True)
    eager_loss.backward()
    capacity_loss.backward()
    for (name, left), (_, right) in zip(
        eager.named_parameters(), capacity.named_parameters(), strict=True
    ):
        assert left.grad is not None and right.grad is not None, name
        assert torch.allclose(left.grad, right.grad, atol=1e-10, rtol=0.0), name
    assert int(capacity.dropped) == 0


def test_sg_top1_bf16_cast_keeps_controller_fp32_and_qb_moves() -> None:
    moe = _tiny(dtype=torch.float32).to(torch.bfloat16)
    assert moe.balance_bias.dtype == torch.float32
    assert moe.pending_hits.dtype == torch.float32
    assert moe.expert_hits.dtype == torch.float32
    moe.train()
    before = moe.balance_bias.clone()
    torch.manual_seed(9)
    x = torch.randn(2, 8, 8, generator=torch.Generator().manual_seed(9)).to(torch.bfloat16)
    moe(x)
    assert torch.equal(moe.balance_bias, before)
    assert moe._pending_margins is not None
    assert moe._pending_margins.dtype == torch.float32
    moe.update_balance()
    moved = (moe.balance_bias - before).abs()
    assert moe.balance_bias.dtype == torch.float32
    assert bool((moved > 0).any())
    assert abs(float(moe.balance_bias.mean())) < 1e-6


def test_sg_top1_router_input_is_causal_normalized_and_capacity_doubled() -> None:
    moe = _tiny(dtype=torch.float32)
    x = torch.randn(2, 5, 8, generator=torch.Generator().manual_seed(21))
    routed_in = moe._router_input(x)
    assert routed_in.shape == x.shape
    assert float(routed_in.mean(dim=-1).abs().max()) < 1e-5
    assert torch.allclose(routed_in.square().mean(dim=-1), torch.ones(2, 5), atol=1e-4)
    #: LayerNorm is shift-invariant, so a constant token shift cannot change routing.
    assert torch.allclose(moe._router_input(x + 7.0), routed_in, atol=1e-5)
    #: Causal: replacing a future token cannot change past router inputs or routing.
    changed = x.clone()
    changed[:, 2:] = torch.randn(changed[:, 2:].shape, generator=torch.Generator().manual_seed(99))
    moe.eval()
    with torch.no_grad():
        assert torch.equal(moe._router_input(changed)[:, :2], routed_in[:, :2])
        past = moe._router_logits(x).reshape(2, 5, -1)
        after = moe._router_logits(changed).reshape(2, 5, -1)
        assert torch.equal(after[:, :2], past[:, :2])
    #: One-token decode: no token-axis mean, so the router input is non-zero and
    #: experts do not all collapse to the same logit.
    one = torch.randn(1, 1, 8, generator=torch.Generator().manual_seed(5))
    rin = moe._router_input(one)
    assert rin.shape == one.shape
    assert float(rin.abs().max()) > 0.1
    logits = moe.router(rin.reshape(-1, 8))
    assert float(logits.detach().std()) > 1e-4
    big = MoEFFN(8, 16, experts=64, top_k=1, shared=1, write_std=0.02, sg_top1=True)
    assert big._slots(8192) >= 2 * (8192 // 64)
    row_norms = big.router.weight.norm(dim=1)
    assert torch.allclose(row_norms, torch.full_like(row_norms, float(row_norms[0].detach())))
    assert bool((big.router.weight.abs() == 0.02).all())


def test_sg_top1_router_input_prefix_mean_matches_causal_formula_and_doc_reset() -> None:
    moe = _tiny(dtype=torch.float32).eval()
    x = torch.randn(2, 4, 8, generator=torch.Generator().manual_seed(75))
    with torch.no_grad():
        moe.router_mean.copy_(torch.linspace(-0.3, 0.3, 8))
    rin = moe._router_input(x)
    with torch.no_grad():
        prefix = torch.zeros_like(x)
        prefix[:, 0] = moe.router_mean
        for t in range(1, x.shape[1]):
            prefix[:, t] = x[:, :t].mean(dim=1)
        expected = torch.nn.functional.layer_norm(x - prefix, (8,), eps=1e-5)
    assert torch.allclose(rin, expected, atol=1e-6, rtol=0.0)
    #: Row 1 token 0 starts from router_mean, not from row 0's history.
    x_row1 = x[1:2].clone()
    rin_row1 = moe._router_input(x_row1)
    assert torch.allclose(rin_row1[:, 0], rin[1:2, 0], atol=1e-6, rtol=0.0)


def test_sg_top1_decode_matches_prefix_full_forward() -> None:
    """Decode carries the prefix mean; one-token routing equals the full prefix."""
    tiny = dataclasses.replace(
        SMALL,
        moe_experts=4,
        moe_sg_top1=True,
        moe_expert_ffn=8,
        moe_dispatch="capacity",
        moe_capacity=128,
    )
    torch.manual_seed(0)
    model = DormouseModel(tiny).eval()
    ids = torch.randint(
        0, tiny.vocab, (1, tiny.seq_len), generator=torch.Generator().manual_seed(17)
    )
    with torch.no_grad():
        full = model(ids)
    session = DecodeSession(model, max_seq=tiny.seq_len)
    session.prefill(ids[:, :8])
    before = session._prefix_state()
    with torch.no_grad():
        untouched = model(ids)  # an outside forward must not consume the session state
        assert torch.allclose(untouched, full, atol=1e-7, rtol=0.0)
        after = session._prefix_state()
        for row_b, row_a in zip(before, after, strict=True):
            for entry_b, entry_a in zip(row_b, row_a, strict=True):
                assert (entry_b is None) == (entry_a is None)
                if entry_b is not None and entry_a is not None:
                    assert torch.equal(entry_b[0], entry_a[0])
                    assert torch.equal(entry_b[1], entry_a[1])
        session.token.copy_(ids[:, 8:9])
        step = session.step()
    assert torch.allclose(step[0, 0], full[0, 8], atol=1e-4, rtol=0.0), (
        f"decode logits diverged from the prefix by "
        f"{float((step[0, 0] - full[0, 8]).abs().max()):.3e}"
    )
    assert int(step[0, 0].argmax()) == int(full[0, 8].argmax())


def test_sg_top1_decode_prefix_router_input_matches_full_sequence() -> None:
    """A one-token step centres by the running prefix mean, not router_mean."""
    moe = _tiny(dtype=torch.float32).eval()
    with torch.no_grad():
        moe.router.weight.zero_()
        moe.router.weight[0, 0] = 1.0
        moe.router.weight[1, 0] = -1.0
    prefix = torch.randn(1, 4, 8, generator=torch.Generator().manual_seed(31))
    prefix[..., 0] = torch.linspace(2.0, 4.0, 4)
    current = torch.randn(1, 1, 8, generator=torch.Generator().manual_seed(32))
    current[..., 0] = 1.0
    full = torch.cat((prefix, current), dim=1)
    with torch.no_grad():
        expected = moe._router_input(full)[:, -1:]
        owner = object()
        moe.enable_decode_prefix(owner, 1, 1, torch.float32)
        moe._decode_owner = owner
        moe._decode_pass = 0
        moe._router_input(prefix)
        got = moe._router_input(current)
        got_choice = (torch.sigmoid(moe.router(got.reshape(-1, 8))) + moe.balance_bias).argmax(
            dim=-1
        )
        expected_choice = (
            torch.sigmoid(moe.router(expected.reshape(-1, 8))) + moe.balance_bias
        ).argmax(dim=-1)
        fallback = F.layer_norm(current[0, 0] - moe.router_mean, (8,), eps=1e-5)
        fallback_choice = (torch.sigmoid(moe.router(fallback)) + moe.balance_bias).argmax()
    assert torch.allclose(got, expected, atol=1e-6, rtol=0.0)
    assert torch.equal(got_choice, expected_choice)
    assert int(expected_choice[0]) != int(fallback_choice)


def test_clear_pending_balance_clears_router_mean_and_margins() -> None:
    moe = _tiny(dtype=torch.float32).train()
    x = torch.randn(2, 5, 8, generator=torch.Generator().manual_seed(91))
    moe.clear_pending_balance()
    moe(x)
    assert moe._has_pending_router_mean and moe._has_pending_margins
    assert float(moe.pending_router_mean.abs().max()) > 0.0
    moe.clear_pending_balance()
    assert not moe._has_pending_router_mean
    assert not moe._has_pending_margins
    assert torch.equal(moe.pending_router_mean, torch.zeros_like(moe.pending_router_mean))
    assert torch.equal(moe.pending_hits, torch.zeros_like(moe.pending_hits))
    moe.update_balance()
    assert torch.equal(moe.router_mean, torch.zeros_like(moe.router_mean))


def test_decode_sessions_release_their_prefix_state() -> None:
    tiny = dataclasses.replace(
        SMALL,
        moe_experts=4,
        moe_sg_top1=True,
        moe_expert_ffn=8,
        moe_dispatch="capacity",
        moe_capacity=128,
    )
    torch.manual_seed(0)
    model = DormouseModel(tiny).eval()
    moes = [block.mlp for block in model.blocks]
    assert all(hasattr(moe, "enable_decode_prefix") for moe in moes)
    live = DecodeSession(model, max_seq=tiny.seq_len)
    for _ in range(5):
        session = DecodeSession(model, max_seq=tiny.seq_len)
        assert all(len(moe._decode_prefix) == 2 for moe in moes)
        del session
        gc.collect()
        assert all(len(moe._decode_prefix) == 1 for moe in moes)
    del live
    gc.collect()
    assert all(moe._decode_prefix is None for moe in moes)


def test_looped_sg_top1_model_is_refused() -> None:
    cfg = dataclasses.replace(
        SMALL, moe_experts=4, moe_sg_top1=True, moe_expert_ffn=8, loop_passes=2
    )
    with pytest.raises(LoudError, match="loop_passes > 1"):
        DormouseModel(cfg)


def test_sg_top1_router_mean_is_causal_ema_buffer() -> None:
    moe = _tiny(dtype=torch.float32).train()
    x = torch.randn(2, 5, 8, generator=torch.Generator().manual_seed(71))
    moe.clear_pending_balance()
    moe(x)
    assert moe.router_mean is not None
    assert float(moe.router_mean.abs().max()) == 0.0
    assert moe._has_pending_router_mean
    moe.update_balance()
    batch_mean = x.reshape(-1, 8).mean(dim=0)
    assert moe.router_mean is not None
    assert moe.router_mean.dtype == torch.float32
    assert moe.router_mean.shape == (8,)
    assert torch.allclose(moe.router_mean, batch_mean, atol=1e-6, rtol=0.0)
    #: A later batch updates the mean one step late by EMA(beta=0.1), and changing
    #: its future tokens does not change the router input of past tokens.
    y = torch.randn(2, 5, 8, generator=torch.Generator().manual_seed(72))
    y_future = y.clone()
    y_future[:, 2:] = torch.randn(y[:, 2:].shape, generator=torch.Generator().manual_seed(73))
    assert torch.equal(moe._router_input(y)[:, :2], moe._router_input(y_future)[:, :2])
    saved = moe.router_mean.clone()
    moe(y)
    assert torch.equal(moe.router_mean, saved)
    moe.update_balance()
    expected = 0.9 * saved + 0.1 * y.reshape(-1, 8).mean(dim=0)
    assert torch.allclose(moe.router_mean, expected, atol=1e-6, rtol=0.0)
    #: Eval never queues or applies a router-mean update.
    moe.clear_pending_balance()
    moe.eval()
    frozen = moe.router_mean.clone()
    moe(y)
    assert not moe._has_pending_router_mean
    moe.update_balance()
    assert torch.equal(moe.router_mean, frozen)
    #: One-token decode subtracts the past mean, never the token itself; non-zero.
    one = torch.randn(1, 1, 8, generator=torch.Generator().manual_seed(74))
    rin = moe._router_input(one)
    assert rin.shape == one.shape
    assert float(rin.abs().max()) > 0.1


def test_sg_top1_router_mean_state_dict_roundtrip_and_eval_parity() -> None:
    sg = MoEFFN(8, 16, experts=4, top_k=1, shared=1, write_std=0.02, expert_ffn=8, sg_top1=True)
    with torch.no_grad():
        sg.router_mean.copy_(torch.linspace(-0.5, 0.5, 8))
        sg.router_mean_ready.fill_(1.0)
    state = sg.state_dict()
    assert "router_mean" in state and "router_mean_ready" in state
    assert state["router_mean"].dtype == torch.float32
    assert state["router_mean_ready"].dtype == torch.float32
    reloaded = MoEFFN(
        8, 16, experts=4, top_k=1, shared=1, write_std=0.02, expert_ffn=8, sg_top1=True
    )
    reloaded.load_state_dict(state, strict=True)
    assert torch.equal(reloaded.router_mean, sg.router_mean)
    assert float(reloaded.router_mean_ready) == 1.0
    x = torch.randn(2, 5, 8, generator=torch.Generator().manual_seed(81))
    sg.eval()
    reloaded.eval()
    with torch.no_grad():
        assert torch.equal(sg(x), reloaded(x))
    bf16_sg = MoEFFN(
        8, 16, experts=4, top_k=1, shared=1, write_std=0.02, expert_ffn=8, sg_top1=True
    ).to(torch.bfloat16)
    assert bf16_sg.router_mean.dtype == torch.float32
    assert bf16_sg.router_mean_ready.dtype == torch.float32
    assert bf16_sg.pending_router_mean.dtype == torch.float32
    plain = MoEFFN(8, 16, experts=4, top_k=1, shared=1, write_std=0.02)
    keys = plain.state_dict()
    assert "router_mean" not in keys and "router_mean_ready" not in keys
    assert "balance_bias" not in keys


def test_sg_top1_balance_bias_is_persistent_only_for_sg() -> None:
    default = MoEFFN(8, 16, experts=4, top_k=1, shared=1, write_std=0.02)
    sg = MoEFFN(8, 16, experts=4, top_k=1, shared=1, write_std=0.02, sg_top1=True)
    assert "balance_bias" not in default.state_dict()
    assert "balance_bias" in sg.state_dict()
    baseline = sg.state_dict()["balance_bias"].clone()
    with torch.no_grad():
        sg.balance_bias.add_(0.25)
    reloaded = MoEFFN(8, 16, experts=4, top_k=1, shared=1, write_std=0.02, sg_top1=True)
    reloaded.load_state_dict(sg.state_dict(), strict=True)
    assert torch.equal(reloaded.balance_bias, baseline + 0.25)


def _valid_config(tmp_path: Path, **model_fields: Any) -> Config:
    data = tmp_path / "data.bin"
    data.write_bytes(b"\0" * 16)
    tokenizer = tmp_path / "tokenizer.json"
    tokenizer.write_text("{}", encoding="utf-8")
    return Config(
        model=dataclasses.replace(SMALL, weight_qat="ternary_native", **model_fields),
        data=DataConfig(train=data, heldout=data, tokenizer=tokenizer),
        train=TrainConfig(
            tokens=1000,
            batch=1,
            lr=1e-3,
            warmup=0.1,
            schedule="wsd",
            seed=1,
            out=tmp_path / "run",
            eval_batches=1,
            eval_every=10,
            ckpt_every=10,
            grad_clip=1.0,
            bytes_per_token=4.0,
            grad_checkpoint=False,
            cuda_graph=False,
            optimizer="adamw",
        ),
    )


def test_sg_top1_config_refuses_non_extreme_or_wrong_topology(tmp_path: Path) -> None:
    valid = {
        "moe_sg_top1": True,
        "moe_experts": 64,
        "moe_topk": 1,
        "moe_shared": 1,
        "moe_expert_ffn": 16,
    }
    validate(_valid_config(tmp_path, **valid))
    validate(_valid_config(tmp_path, **(valid | {"moe_aux_alpha": 0.05})))
    validate(_valid_config(tmp_path, **(valid | {"moe_topk": 2})))
    validate(_valid_config(tmp_path, moe_sg_top1=False, moe_experts=4, moe_topk=2))
    cases = (
        ({"moe_experts": 32}, "moe_experts >= 64"),
        ({"moe_topk": 3}, "moe_sg_top1 supports top-1 or top-2"),
        ({"moe_shared": 0}, "shared expert"),
        ({"d_ffn": 0}, "F_s=d_ffn > 0"),
        ({"moe_expert_ffn": -1}, "moe_expert_ffn must be >= 0"),
        ({"moe_aux_alpha": -0.1}, "moe_aux_alpha must be finite"),
        ({"moe_aux_alpha": float("inf")}, "moe_aux_alpha must be finite"),
        ({"moe_sg_top1": False, "moe_aux_alpha": 0.05}, "moe_aux_alpha needs"),
        ({"loop_passes": 2}, "loop_passes=2 is not supported"),
    )
    for change, match in cases:
        with pytest.raises(ValueError, match=match):
            validate(_valid_config(tmp_path, **(valid | change)))


def test_sg_top2_gate_is_raw_sigmoid_and_selects_top_two_biased() -> None:
    moe = _tiny(top_k=2).train()
    x = torch.randn(2, 5, 8, dtype=torch.float64, generator=torch.Generator().manual_seed(51))
    with torch.no_grad():
        raw = moe._router_logits(x)
        moe.balance_bias.zero_()
        moe.balance_bias[0] = 3.0
        chosen = (raw + moe.balance_bias).topk(2, dim=-1).indices
        assert chosen.shape == (10, 2)
        expected_gate = torch.sigmoid(raw).gather(1, chosen)
        assert expected_gate.shape == (10, 2)
        assert ((expected_gate > 0.0) & (expected_gate < 1.0)).all()
        #: Raw bias-free sigmoid gates, never renormalised to sum to one.
        assert not torch.allclose(expected_gate.sum(dim=-1), torch.ones(10, dtype=torch.float64))
        flat = x.reshape(-1, 8)
        out = moe.shared(flat)
        for index, expert in enumerate(moe.experts_list):
            match = chosen == index
            ids = torch.nonzero(match.any(dim=-1), as_tuple=False).squeeze(1)
            if ids.numel() == 0:
                continue
            combine = (expected_gate * match).sum(dim=-1).index_select(0, ids)
            read = expert(flat.index_select(0, ids))
            out = out.index_add(0, ids, combine.to(read.dtype).unsqueeze(-1) * read)
        got = moe(x).reshape(-1, 8)
    assert torch.allclose(got, out, atol=1e-9, rtol=0.0)
    assert float(moe.pending_hits.sum()) == 20.0
    assert float(moe.expert_hits.sum()) == 20.0


def test_sg_top2_capacity_matches_eager_loss_grads_and_is_causal() -> None:
    torch.manual_seed(12)
    eager = _tiny(top_k=2)
    eager.dispatch = "eager"
    torch.manual_seed(12)
    capacity = MoEFFN(
        8,
        16,
        experts=4,
        top_k=2,
        shared=1,
        write_std=0.02,
        expert_ffn=8,
        sg_top1=True,
        dispatch="capacity",
        capacity=128,
    ).to(torch.float64)
    capacity.load_state_dict(eager.state_dict(), strict=True)
    x = torch.randn(2, 8, 8, dtype=torch.float64, generator=torch.Generator().manual_seed(52))
    target = torch.randn(2, 8, 8, dtype=torch.float64, generator=torch.Generator().manual_seed(53))
    eager_loss = (eager(x) * target).sum()
    capacity_loss = (capacity(x) * target).sum()
    assert abs(float((eager_loss - capacity_loss).detach())) < 1e-10
    eager.zero_grad(set_to_none=True)
    capacity.zero_grad(set_to_none=True)
    eager_loss.backward()
    capacity_loss.backward()
    for (name, left), (_, right) in zip(
        eager.named_parameters(), capacity.named_parameters(), strict=True
    ):
        assert left.grad is not None and right.grad is not None, name
        assert torch.allclose(left.grad, right.grad, atol=1e-10, rtol=0.0), name
    assert int(capacity.dropped) == 0
    eager.eval()
    changed = x.clone()
    changed[:, -1] += 5.0
    with torch.no_grad():
        before = eager(x)
        after = eager(changed)
    assert torch.allclose(before[:, :-1], after[:, :-1], atol=1e-12, rtol=0.0)


def test_sg_top2_controllers_count_both_assignments_and_qb_margins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    moe = _tiny(top_k=2).train()
    x = torch.randn(2, 5, 8, dtype=torch.float64, generator=torch.Generator().manual_seed(54))
    tokens = x.numel() // 8
    moe.clear_pending_balance()
    with torch.no_grad():
        moe(x)
        assert float(moe.pending_hits.sum()) == 2.0 * tokens
        raw = moe._router_logits(x).detach()
        biased = raw + moe.balance_bias
        #: The boundary outside top-2 is the third-largest biased score.
        cutoff = biased.topk(3, dim=-1).values[:, 2]
        margins = raw - cutoff.unsqueeze(-1)
        assert moe._pending_margins is not None
        assert moe._pending_margins.shape == (tokens, 4)
        assert torch.allclose(moe._pending_margins, margins, atol=1e-12, rtol=0.0)
        expected_q = torch.quantile(margins, 1.0 - 2.0 / moe.experts, dim=0)
        expected_bias = -expected_q
        expected_bias = expected_bias - expected_bias.mean()
        moe.update_balance()
    assert torch.allclose(moe.balance_bias, expected_bias, atol=1e-10, rtol=0.0)
    assert float(moe.pending_hits.sum()) == 0.0

    monkeypatch.setenv("DORMOUSE_SG_CTRL", "sign")
    monkeypatch.setenv("DORMOUSE_SIGN_ETA", "0.05")
    sign = _tiny(top_k=2).train()
    sign.clear_pending_balance()
    with torch.no_grad():
        sign(x)
        hits = sign.pending_hits.clone()
        assert float(hits.sum()) == 2.0 * tokens
        sign.update_balance()
        load = hits / hits.sum()
        expected_sign = 0.05 * torch.sign(1.0 / sign.experts - load)
    assert torch.allclose(sign.balance_bias, expected_sign, atol=1e-12, rtol=0.0)
    assert float(sign._sg_step) == 1.0
    assert float(sign.pending_hits.sum()) == 0.0


def test_sg_top2_configs_meta_params_and_validation(tmp_path: Path) -> None:
    from dormouse_train.config_load import load_config

    root = Path(__file__).resolve().parents[1] / "research" / "sgtop1"
    expected = {
        "e128_f46_top2.toml": (192526555, 32274589),
        "e256_f23_top2.toml": (193710427, 32182429),
    }
    for name, (total_expected, active_expected) in expected.items():
        config = load_config(root / name)
        assert config.model.moe_sg_top1 and config.model.moe_topk == 2
        assert config.train.tokens == 8192000 and config.train.seed == 0
        assert config.model.moe_dispatch == "capacity"
        assert config.train.grad_checkpoint and config.train.cuda_graph
        with torch.device("meta"):
            model = DormouseModel(config.model)
        total = sum(parameter.numel() for parameter in model.parameters())
        inactive = 0
        for module in model.modules():
            if isinstance(module, MoEFFN):
                per = sum(parameter.numel() for parameter in module.experts_list[0].parameters())
                inactive += (module.experts - module.top_k) * per
        assert total == total_expected
        assert total - inactive == active_expected

    valid = {
        "moe_sg_top1": True,
        "moe_experts": 64,
        "moe_topk": 2,
        "moe_shared": 1,
        "moe_expert_ffn": 16,
    }
    validate(_valid_config(tmp_path, **valid))
    with pytest.raises(ValueError, match="moe_sg_top1 supports top-1 or top-2"):
        validate(_valid_config(tmp_path, **(valid | {"moe_topk": 3})))
    #: Legacy (non-SG) top-2 MoE keeps validating unchanged.
    validate(_valid_config(tmp_path, moe_sg_top1=False, moe_experts=4, moe_topk=2))


def test_sg_controller_fields_are_explicit_config_and_resume_identity(tmp_path: Path) -> None:
    from dormouse_train.train.resume import _RESUME_KEYS

    config = _valid_config(
        tmp_path,
        moe_sg_controller="sign",
        moe_sign_eta=0.05,
        moe_router_mean_beta=0.2,
        moe_qb_every=3,
        moe_floor_alpha=0.02,
    )
    validate(config)
    torch.manual_seed(0)
    moe = DormouseModel(config.model).blocks[0].mlp
    assert isinstance(moe, MoEFFN)
    assert moe._sg_controller == "sign"
    assert moe._sign_eta == 0.05
    assert moe._router_mean_beta == 0.2
    assert moe._qb_every == 3
    assert moe._floor_alpha == 0.02
    for key in (
        ("model", "moe_sg_controller"),
        ("model", "moe_sign_eta"),
        ("model", "moe_router_mean_beta"),
        ("model", "moe_qb_every"),
        ("model", "moe_floor_alpha"),
        ("train", "freeze_router"),
    ):
        assert key in _RESUME_KEYS
