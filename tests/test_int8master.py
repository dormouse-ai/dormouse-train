"""Int8/ternary masters and the int8 gradient quantiser: fidelity and bytes."""

from __future__ import annotations

import torch

from dormouse_train.optim.gradquant import Int8GradQuantizer
from dormouse_train.optim.int8master import Int8Master
from dormouse_train.optim.ternarymaster import TernaryMaster


def test_int8_master_zero_delta_is_identity_and_bytes_are_one_byte() -> None:
    """A zero delta re-rounds onto the same grid points; held bytes ~1 B/p."""
    torch.manual_seed(5)
    weight = torch.randn(128, 256) * 0.02
    master = Int8Master(weight)
    before = master.codes.clone()
    master.apply_delta(torch.zeros_like(weight))
    assert torch.equal(master.codes, before)
    assert master.bytes() * 100 < 105 * weight.numel()  # codes + scales < 1.05 B/p
    assert torch.allclose(master.float(), master.bf16().float(), atol=1e-3)


def test_int8_master_tracks_small_deltas_in_expectation() -> None:
    """Many sub-grid deltas accumulate to the fp32 sum within a few percent."""
    torch.manual_seed(5)
    generator = torch.Generator().manual_seed(11)
    weight = torch.randn(64, 64) * 0.02
    master = Int8Master(weight)
    delta = torch.full_like(weight, 1e-5)
    for _ in range(100):
        master.apply_delta(delta, generator=generator)
    target = weight + 100 * delta
    rel = (master.float() - target).norm() / target.norm()
    assert rel.item() < 0.05


def test_ternary_master_codes_scale_residue_and_packing() -> None:
    """Codes stay ternary, saturate under huge deltas, and pack below memory bytes."""
    torch.manual_seed(5)
    weight = torch.randn(32, 64) * 0.02
    master = TernaryMaster(weight)
    assert set(master.codes.unique().tolist()) <= {-1, 0, 1}
    assert master.packed_bytes() < master.bytes()
    huge = torch.full_like(weight, 10.0)
    master.apply_delta(huge, generator=torch.Generator().manual_seed(1))
    assert (master.codes == 1).all()
    master.apply_delta(-20.0 * huge, generator=torch.Generator().manual_seed(2))
    assert (master.codes == -1).all()
    # Packed codes (0.25 B/p) + int8 residue (1 B/p) is the ~1.25 B/p column.
    assert master.packed_bytes() * 100 < 140 * weight.numel()


def test_ternary_master_zero_delta_keeps_codes() -> None:
    """Grid values re-round to themselves; only the residue path can move a code."""
    torch.manual_seed(5)
    weight = torch.randn(16, 32) * 0.02
    master = TernaryMaster(weight)
    before = master.codes.clone()
    master.apply_delta(torch.zeros_like(weight))
    assert torch.equal(master.codes, before)


def test_grad_quantizer_error_and_residual_price() -> None:
    """Deterministic int8 grads land within a few percent; the residual is priced."""
    torch.manual_seed(5)
    grad = torch.randn(256, 256) * 1e-3
    quantizer = Int8GradQuantizer(error_feedback=True, stochastic=False)
    out = quantizer(grad, key=0)
    rel = (out.float() - grad).norm() / grad.norm()
    assert rel.item() < 0.05
    # Codes ~1.00 B/p; the int8 residual that makes feedback work doubles it:
    # feedback buys fidelity at bf16-gradient bytes (2.00 B/p), not a saving.
    assert 2.0 < quantizer.bytes_per_element() < 2.01
    plain = Int8GradQuantizer(error_feedback=False, stochastic=False)
    assert plain.bytes_per_element() < 1.01
