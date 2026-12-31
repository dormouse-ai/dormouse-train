"""Fixed-capacity MoE dispatch computes the eager gather's function.

A captured CUDA graph cannot hold `nonzero`'s data-dependent shape: the replay would
read the routing indices the capture saw. The capacity path sorts the assignments and
reads a fixed number of rows per expert, so every launch has the same shape. This test
pins the two paths to the same loss and gradients on one batch, and pins the drop
accounting to zero at the default slack.
"""

from __future__ import annotations

import dataclasses

import pytest
import torch
from dormouse_core.errors import LoudError

from dormouse_train.config import ModelConfig
from dormouse_train.model.decode import DecodeSession
from dormouse_train.model.model import DormouseModel
from dormouse_train.model.moe import MoEFFN

CONFIG = ModelConfig(
    layers=2,
    d_model=64,
    n_heads=2,
    n_kv_heads=1,
    head_dim=32,
    d_ffn=128,
    vocab=256,
    seq_len=32,
    attn_pattern=(),
    embed_rank=16,
    weight_qat="none",
    lowbit_mode="off",
    activation_store="bf16",
    loop_passes=1,
    moe_experts=4,
    moe_topk=1,
    moe_shared=1,
)


def _batch() -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.randint(
        0, CONFIG.vocab, (2, CONFIG.seq_len), generator=torch.Generator().manual_seed(3)
    )
    return x, (x + 1) % CONFIG.vocab


def _step(config: ModelConfig) -> tuple[float, dict[str, torch.Tensor], int]:
    torch.manual_seed(11)
    model = DormouseModel(config)
    x, y = _batch()
    loss = model.loss(x, y)
    loss.backward()
    grads = {
        name: parameter.grad.detach().clone()
        for name, parameter in model.named_parameters()
        if parameter.grad is not None
    }
    dropped = sum(int(block.mlp.dropped) for block in model.blocks)
    return float(loss.detach()), grads, dropped


def test_capacity_dispatch_matches_the_eager_gather() -> None:
    """One batch, same weights: loss and every gradient agree."""
    eager_loss, eager_grads, _ = _step(CONFIG)
    capacity = dataclasses.replace(CONFIG, moe_dispatch="capacity", moe_capacity=256)
    capacity_loss, capacity_grads, dropped = _step(capacity)

    assert dropped == 0, "the parity batch overflowed the fixed capacity"
    assert abs(eager_loss - capacity_loss) < 1e-4, (
        f"capacity loss {capacity_loss:.7f} against eager {eager_loss:.7f}"
    )
    assert set(eager_grads) == set(capacity_grads)
    worst = max(
        float((value - capacity_grads[name]).abs().max()) for name, value in eager_grads.items()
    )
    assert worst < 1e-5, f"a gradient diverged by {worst:.2e}"


def test_capacity_dispatch_counts_what_it_drops() -> None:
    """A capacity of one slot per expert proves the overflow is counted, not hidden."""
    tight = dataclasses.replace(CONFIG, moe_dispatch="capacity", moe_capacity=1)
    _, _, dropped = _step(tight)
    #: Two rows of 32 tokens over four experts: at least 60 assignments do not fit.
    assert dropped >= 60


def test_hbs_static_route_capacity_drops_and_has_no_host_sync(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Static HBS routing honours capacity, drops overflow, and stays device-side."""
    eager_cfg = dataclasses.replace(CONFIG, moe_hbs=True, moe_shared=0)
    cap_cfg = dataclasses.replace(eager_cfg, moe_dispatch="capacity", moe_capacity=256)
    torch.manual_seed(11)
    eager = DormouseModel(eager_cfg)
    torch.manual_seed(11)
    capacity = DormouseModel(cap_cfg)
    route = torch.arange(CONFIG.vocab) % 4
    eager.hbs_map.copy_(route)
    capacity.hbs_map.copy_(route)
    capacity.load_state_dict(eager.state_dict(), strict=True)
    x, y = _batch()
    with torch.no_grad():
        eager_loss = eager.loss(x, y)
        capacity_loss = capacity.loss(x, y)
    assert abs(float(eager_loss - capacity_loss)) < 1e-5
    assert sum(int(block.mlp.dropped) for block in capacity.blocks) == 0

    tight_cfg = dataclasses.replace(cap_cfg, moe_capacity=1)
    torch.manual_seed(11)
    tight = DormouseModel(tight_cfg)
    used = set(x.reshape(-1).tolist())
    unused = next(token for token in range(CONFIG.vocab) if token not in used)
    tight.hbs_map.fill_(0)
    tight.hbs_map[unused] = 1  # non-default map; every batch token still routes to expert 0

    def no_bincount(*args: object, **kwargs: object) -> torch.Tensor:
        raise AssertionError("HBS capacity dispatch called host-sync torch.bincount")

    monkeypatch.setattr(torch, "bincount", no_bincount)
    with torch.no_grad():
        loss = tight.loss(x, y)
    assert torch.isfinite(loss)
    dropped = sum(int(block.mlp.dropped) for block in tight.blocks)
    assert dropped == CONFIG.layers * (x.numel() - 1)


def test_hbs_decode_session_is_refused() -> None:
    """DecodeSession cannot install HBS route ids: fail loudly before decode."""
    cfg = dataclasses.replace(CONFIG, moe_hbs=True, moe_shared=0)
    torch.manual_seed(11)
    model = DormouseModel(cfg).eval()
    with pytest.raises(LoudError, match="moe_hbs"):
        DecodeSession(model, max_seq=cfg.seq_len)


def test_hbs_zero_map_is_refused() -> None:
    """The uninitialised all-zero hbs_map must not silently route to expert 0."""
    cfg = dataclasses.replace(CONFIG, moe_hbs=True, moe_shared=0)
    torch.manual_seed(11)
    model = DormouseModel(cfg)
    x, y = _batch()
    with pytest.raises(LoudError, match="all zeros"):
        model.loss(x, y)


@pytest.mark.parametrize("bad", [-1, CONFIG.moe_experts])
def test_hbs_map_out_of_range_ids_are_refused(bad: int) -> None:
    """Expert ids outside [0, moe_experts) must fail loudly, not index out of bounds."""
    cfg = dataclasses.replace(CONFIG, moe_hbs=True, moe_shared=0)
    torch.manual_seed(11)
    model = DormouseModel(cfg)
    model.hbs_map.fill_(0)
    model.hbs_map[0] = bad
    x, y = _batch()
    with pytest.raises(LoudError, match="outside"):
        model.loss(x, y)


def test_counts_are_exact_int64() -> None:
    """Routing counts stay int64 so overflow accounting is exact past 2^24."""
    moe = MoEFFN(8, 16, experts=4, top_k=1, shared=0, write_std=0.02, expert_ffn=8)
    ids = torch.tensor([0, 1, 1, 3, 3, 3], dtype=torch.long)
    counts = moe._counts(ids)
    assert counts.dtype == torch.long
    assert counts.tolist() == [1, 2, 0, 3]


def test_top_two_capacity_matches_the_eager_gather() -> None:
    """The second expert of a top-2 route arrives through its own slot, not a sum."""
    top2 = dataclasses.replace(CONFIG, moe_topk=2)
    eager_loss, eager_grads, _ = _step(top2)
    capacity = dataclasses.replace(top2, moe_dispatch="capacity", moe_capacity=256)
    capacity_loss, capacity_grads, dropped = _step(capacity)

    assert dropped == 0
    assert abs(eager_loss - capacity_loss) < 1e-4
    worst = max(
        float((value - capacity_grads[name]).abs().max()) for name, value in eager_grads.items()
    )
    assert worst < 1e-5


def _canonical_grads(model: DormouseModel) -> dict[str, torch.Tensor]:
    """Gradients keyed by the per-expert state-dict spelling of either storage."""
    out: dict[str, torch.Tensor] = {}
    marker = "experts_list."
    for name, parameter in model.named_parameters():
        grad = parameter.grad
        if grad is None:
            continue
        if marker in name and name.endswith("_weight"):
            head, slot = name.split(marker, 1)
            for index in range(grad.shape[0]):
                out[f"{head}{marker}{index}.{slot[: -len('_weight')]}.weight"] = grad[
                    index
                ].reshape(-1)
        elif marker in name and name.endswith("_scale"):
            head, slot = name.split(marker, 1)
            for index in range(grad.shape[0]):
                out[f"{head}{marker}{index}.{slot[: -len('_scale')]}.scale"] = grad[index].reshape(
                    -1
                )
        else:
            out[name] = grad.reshape(-1)
    return out


def test_stacked_dispatch_one_expert_matches_capacity() -> None:
    """At E=1 the stacked path reads the same rows and loss/grads as capacity."""
    one = dataclasses.replace(CONFIG, moe_experts=1)
    capacity_cfg = dataclasses.replace(one, moe_dispatch="capacity", moe_capacity=256)
    stacked_cfg = dataclasses.replace(one, moe_dispatch="stacked")
    torch.manual_seed(11)
    capacity = DormouseModel(capacity_cfg)
    torch.manual_seed(11)
    stacked = DormouseModel(stacked_cfg)
    stacked.load_state_dict(capacity.state_dict(), strict=True)
    x, y = _batch()
    capacity_loss = capacity.loss(x, y)
    stacked_loss = stacked.loss(x, y)
    capacity_loss.backward()
    stacked_loss.backward()
    assert abs(float(capacity_loss.detach()) - float(stacked_loss.detach())) < 1e-4
    assert sum(int(block.mlp.dropped) for block in stacked.blocks) == 0
    capacity_grads = _canonical_grads(capacity)
    stacked_grads = _canonical_grads(stacked)
    assert set(capacity_grads) == set(stacked_grads)
    worst = max(
        float((value - stacked_grads[name]).abs().max()) for name, value in capacity_grads.items()
    )
    assert worst < 1e-5, f"a gradient diverged by {worst:.2e}"


def test_stacked_dispatch_state_dict_round_trips_with_capacity() -> None:
    """The stacked storage emits the per-expert checkpoint key layout."""
    one = dataclasses.replace(CONFIG, moe_experts=1)
    capacity_cfg = dataclasses.replace(one, moe_dispatch="capacity", moe_capacity=256)
    stacked_cfg = dataclasses.replace(one, moe_dispatch="stacked")
    torch.manual_seed(3)
    capacity = DormouseModel(capacity_cfg)
    torch.manual_seed(4)
    stacked = DormouseModel(stacked_cfg)
    assert set(capacity.state_dict()) == set(stacked.state_dict())
    stacked.load_state_dict(capacity.state_dict(), strict=True)
    for name, value in capacity.state_dict().items():
        assert torch.equal(value, stacked.state_dict()[name]), name


def test_stacked_dispatch_shape_determinism_and_no_drops() -> None:
    """Grouped dispatch keeps the eager shape, is deterministic, and never drops."""
    cfg = dataclasses.replace(CONFIG, moe_dispatch="stacked")
    torch.manual_seed(11)
    model = DormouseModel(cfg).eval()
    x, y = _batch()
    with torch.no_grad():
        first = model.loss(x, y)
        second = model.loss(x, y)
    assert first.shape == second.shape
    assert torch.equal(first, second)
    _, grads, dropped = _step(cfg)
    assert dropped == 0
    assert grads


def test_stacked_int4_refuses_groups_crossing_rows() -> None:
    for in_dim, ffn in ((32, 48), (48, 32)):
        with pytest.raises(ValueError, match="divisible by 32"):
            MoEFFN(
                in_dim,
                ffn,
                experts=2,
                top_k=1,
                shared=0,
                write_std=0.02,
                expert_ffn=ffn,
                dispatch="stacked",
                weight_qat="int4_native",
            )


def test_stacked_int4_groups_match_per_expert_when_divisible() -> None:
    from dormouse_train.model.lowbit import int4_quantized

    moe = MoEFFN(
        32,
        32,
        experts=2,
        top_k=1,
        shared=0,
        write_std=0.02,
        expert_ffn=32,
        dispatch="stacked",
        weight_qat="int4_native",
    )
    stacked = moe.experts_list
    gate_w, up_w, down_w = stacked.effective_weights(torch.float32)
    for index in range(2):
        for got, shadow in (
            (gate_w[index], stacked.gate_weight[index]),
            (up_w[index], stacked.up_weight[index]),
            (down_w[index], stacked.down_weight[index]),
        ):
            assert torch.equal(got, int4_quantized(shadow.detach(), stacked.levels))


def test_stacked_nvfp4_refuses_groups_crossing_rows() -> None:
    for in_dim, ffn in ((16, 24), (24, 16)):
        with pytest.raises(ValueError, match="divisible by 16"):
            MoEFFN(
                in_dim,
                ffn,
                experts=2,
                top_k=1,
                shared=0,
                write_std=0.02,
                expert_ffn=ffn,
                dispatch="stacked",
                weight_qat="nvfp4",
            )


def test_stacked_nvfp4_groups_match_per_expert_when_divisible() -> None:
    from dormouse_train.model.lowbit import nvfp4_quantized

    moe = MoEFFN(
        32,
        32,
        experts=2,
        top_k=1,
        shared=0,
        write_std=0.02,
        expert_ffn=32,
        dispatch="stacked",
        weight_qat="nvfp4",
    )
    stacked = moe.experts_list
    gate_w, up_w, down_w = stacked.effective_weights(torch.float32)
    for index in range(2):
        for got, shadow in (
            (gate_w[index], stacked.gate_weight[index]),
            (up_w[index], stacked.up_weight[index]),
            (down_w[index], stacked.down_weight[index]),
        ):
            assert torch.equal(got, nvfp4_quantized(shadow.detach()))


def test_stacked_ternary_scales_stay_fp32_under_bf16_cast() -> None:
    torch.manual_seed(0)
    moe = MoEFFN(
        8,
        16,
        experts=2,
        top_k=1,
        shared=1,
        write_std=0.02,
        expert_ffn=32,
        dispatch="stacked",
        weight_qat="ternary_native",
    ).to(torch.bfloat16)
    stacked = moe.experts_list
    assert stacked.gate_weight.dtype == torch.bfloat16
    for name in ("gate_scale", "up_scale", "down_scale"):
        assert getattr(stacked, name).dtype == torch.float32, name
    x = torch.randn(2, 5, 8).to(torch.bfloat16)
    out = moe(x)
    assert out.dtype == torch.bfloat16
    out.float().square().mean().backward()
    for name in ("gate_scale", "up_scale", "down_scale"):
        grad = getattr(stacked, name).grad
        assert grad is not None and grad.dtype == torch.float32, name


def test_zero_tokens_returns_empty_without_index_error() -> None:
    for dispatch in ("eager", "capacity", "stacked"):
        moe = MoEFFN(
            8,
            16,
            experts=4,
            top_k=1,
            shared=1,
            write_std=0.02,
            expert_ffn=8,
            dispatch=dispatch,
            capacity=16 if dispatch == "capacity" else 0,
        )
        for shape in ((0, 8), (2, 0, 8)):
            out = moe(torch.empty(shape))
            assert out.shape == shape
            assert out.numel() == 0


def test_overflow_dispatch_matches_capacity_of_the_same_total_slots() -> None:
    """Two fixed passes (cap + overflow) equal one pass at cap + overflow."""
    base = dataclasses.replace(CONFIG, moe_dispatch="overflow", moe_capacity=8)
    #: E=4, tokens=2*32=64, top-1: overflow width = round8(64/4) = 16.
    same = dataclasses.replace(CONFIG, moe_dispatch="capacity", moe_capacity=24)
    torch.manual_seed(11)
    overflow = DormouseModel(base)
    torch.manual_seed(11)
    capacity = DormouseModel(same)
    capacity.load_state_dict(overflow.state_dict(), strict=True)
    x, y = _batch()
    overflow_loss = overflow.loss(x, y)
    capacity_loss = capacity.loss(x, y)
    overflow_loss.backward()
    capacity_loss.backward()
    assert abs(float(overflow_loss.detach()) - float(capacity_loss.detach())) < 1e-5
    assert sum(int(b.mlp.dropped) for b in overflow.blocks) == sum(
        int(b.mlp.dropped) for b in capacity.blocks
    )
    a = _canonical_grads(overflow)
    b = _canonical_grads(capacity)
    assert set(a) == set(b)
    worst = max(float((a[name] - b[name]).abs().max()) for name in a)
    assert worst < 1e-5, f"overflow gradient diverged by {worst:.2e}"


def test_overflow_dispatch_counts_drops_and_matches_eager_with_slack() -> None:
    """With enough capacity the two-pass path is the eager gather; tight caps count drops."""
    cfg = dataclasses.replace(CONFIG, moe_dispatch="overflow", moe_capacity=64)
    torch.manual_seed(11)
    eager = DormouseModel(CONFIG)
    torch.manual_seed(11)
    overflow = DormouseModel(cfg)
    overflow.load_state_dict(eager.state_dict(), strict=True)
    x, y = _batch()
    eager_loss_t = eager.loss(x, y)
    overflow_loss_t = overflow.loss(x, y)
    eager_loss_t.backward()
    overflow_loss_t.backward()
    assert abs(float(eager_loss_t.detach()) - float(overflow_loss_t.detach())) < 1e-4
    eager_grads = _canonical_grads(eager)
    overflow_grads = _canonical_grads(overflow)
    assert set(eager_grads) == set(overflow_grads)
    worst = max(float((eager_grads[n] - overflow_grads[n]).abs().max()) for n in eager_grads)
    assert worst < 1e-5, f"overflow vs eager gradient diverged by {worst:.2e}"
    dropped = sum(int(b.mlp.dropped) for b in overflow.blocks)
    assert dropped == 0

    tight = dataclasses.replace(CONFIG, moe_dispatch="overflow", moe_capacity=1)
    _, _, tight_dropped = _step(tight)
    #: Total slots = 1 + round8(mean=16) = 17 per expert over 64 assignments in 4 experts.
    assert tight_dropped > 0, "overflow past cap + overflow must be counted, not hidden"


def test_stacked_compact_dispatch_is_dropless_past_capacity() -> None:
    """The compact path reads every assignment even when capacity is tiny."""

    def run(cfg: ModelConfig) -> tuple[float, dict[str, torch.Tensor], int]:
        torch.manual_seed(11)
        model = DormouseModel(cfg)
        x, y = _batch()
        loss = model.loss(x, y)
        loss.backward()
        dropped = sum(int(block.mlp.dropped) for block in model.blocks)
        return float(loss.detach()), _canonical_grads(model), dropped

    eager_loss, eager_grads, _ = run(CONFIG)
    compact_loss, compact_grads, dropped = run(
        dataclasses.replace(CONFIG, moe_dispatch="stacked", moe_capacity=1)
    )
    assert dropped == 0
    assert abs(eager_loss - compact_loss) < 1e-4
    assert set(eager_grads) == set(compact_grads)
    worst = max(
        float((value - compact_grads[name]).abs().max()) for name, value in eager_grads.items()
    )
    assert worst < 1e-5, f"compact dispatch diverged by {worst:.2e}"


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="grouped GEMM kernel needs CUDA")
def test_grouped_mm_matches_per_expert_on_skewed_counts() -> None:
    """Fixed-grid grouped GEMM reads segment offsets, including >capacity and empty experts."""
    from dormouse_train.model.moe import _GROUPED_BLOCK, _grouped_mm

    counts = torch.tensor([320, 1, 0, 64, 200, 33, 128, 22], device="cuda", dtype=torch.int64)
    total = int(counts.sum())
    offsets = torch.zeros(9, dtype=torch.int32, device="cuda")
    torch.cumsum(counts.to(torch.int32), 0, out=offsets[1:])
    tiles = (counts.to(torch.int32) + _GROUPED_BLOCK - 1) // _GROUPED_BLOCK
    tile_offsets = torch.zeros(9, dtype=torch.int32, device="cuda")
    torch.cumsum(tiles, 0, out=tile_offsets[1:])
    max_tiles = total // _GROUPED_BLOCK + counts.numel()
    torch.manual_seed(7)
    x = torch.randn(total, 64, device="cuda", dtype=torch.bfloat16)
    weight = (torch.randint(-1, 2, (8, 128, 64), device="cuda").float() / 8).to(torch.bfloat16)
    xa = x.clone().requires_grad_()
    wa = weight.clone().requires_grad_()
    out = _grouped_mm(xa, wa, counts, offsets, tile_offsets, max_tiles)
    starts = [0] + [int(v) for v in counts.cumsum(0).tolist()]
    refs = []
    for index in range(8):
        start, end = starts[index], starts[index + 1]
        if end > start:
            refs.append(x[start:end] @ weight[index].t())
    ref = torch.cat(refs, dim=0)
    assert out.shape == (total, 128) and out.dtype == torch.bfloat16
    assert torch.allclose(out.float(), ref.float(), atol=0.05, rtol=0.02)
    grad = torch.randn_like(out)
    out.backward(grad)
    xr = x.clone().requires_grad_()
    wr = weight.clone().requires_grad_()
    ref2 = torch.cat(
        [xr[starts[i] : starts[i + 1]] @ wr[i].t() for i in range(8) if starts[i + 1] > starts[i]],
        dim=0,
    )
    ref2.backward(grad)
    assert xa.grad is not None and wa.grad is not None
    assert torch.allclose(xa.grad.float(), xr.grad.float(), atol=0.05, rtol=0.02)
    assert torch.allclose(wa.grad.float(), wr.grad.float(), atol=0.05, rtol=0.02)


def test_stacked_ternary_codes_refresh_in_prepare_and_reuse() -> None:
    """Prepare rebuilds E expert codes once; forward reuses them instead of recoding."""
    from dormouse_train.model import quant
    from dormouse_train.model.moe import _StackedExperts

    moe = MoEFFN(
        8,
        16,
        experts=4,
        top_k=1,
        shared=1,
        write_std=0.02,
        expert_ffn=8,
        dispatch="stacked",
        weight_qat="ternary_native",
    )
    stacked = moe.experts_list
    assert isinstance(stacked, _StackedExperts)
    previous_full, previous_step = quant._code_cache, quant._step_cache
    try:
        quant.set_code_cache(False)
        quant.set_step_code_cache(True)
        assert quant.prepare(moe) == 3
        first = stacked.__dict__["_ternary_codes"]["gate"][2]
        assert quant.prepare(moe) == 3
        second = stacked.__dict__["_ternary_codes"]["gate"][2]
        assert second is not first
        x = torch.randn(2, 5, 8)
        gate_w, up_w, down_w = stacked.effective_weights(x.dtype)
        assert stacked.__dict__["_ternary_codes"]["gate"][2] is second
        shadow = stacked.gate_weight.detach()
        threshold = shadow.abs().mean(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
        expected = (shadow / threshold).round().clamp(-1, 1)
        assert torch.equal(
            gate_w.detach().float(),
            stacked.gate_scale.detach().reshape(-1, 1, 1) * expected,
        )
        assert gate_w.dtype == x.dtype and up_w.dtype == x.dtype and down_w.dtype == x.dtype
        out = moe(x)
        out.float().square().mean().backward()
        assert stacked.gate_weight.grad is not None
        quant.set_step_code_cache(False)
        assert quant.prepare(moe) == 0
    finally:
        quant.set_code_cache(previous_full)
        quant.set_step_code_cache(previous_step)
