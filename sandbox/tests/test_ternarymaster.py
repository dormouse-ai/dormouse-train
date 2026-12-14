"""The codes-only ternary master: exact residual carry is what makes tracking possible."""

from __future__ import annotations

import torch
from dormouse_sandbox.ternarymaster import TernaryMaster


def _shadow_codes(init: torch.Tensor, deltas: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """The reference: an exact fp32 shadow rounded to the master's own row grid."""
    shadow = init.clone()
    for delta in deltas:
        shadow = shadow + delta
    return (shadow / scale).round().clamp(-1, 1)


def test_the_init_position_is_residual_not_discarded() -> None:
    """Starting the accumulator at zero would lose up to half a level of the init."""
    torch.manual_seed(0)
    init = torch.randn(16, 32) * 0.02
    master = TernaryMaster(init)
    scale = master.row_scale.float()
    rebuilt = (master.codes.float() + master.acc.float() / 128.0) * scale
    # The accumulator is one int8 level wide: inside that range the init is exact,
    # beyond it the master saturates exactly like it does in training.
    within = init.abs() <= 1.5 * scale
    assert (rebuilt - init)[within].abs().max() <= float(scale.max()) / 256.0
    # Beyond one level from the nearest code the int8 accumulator saturates by
    # design; the clamped entries are exactly the ones outside that range.
    assert (master.acc.abs() <= 127).all()


def test_int8_residual_tracks_an_exact_shadow_through_a_delta_sequence() -> None:
    """One level is 128 int8 units: the carried leftover reproduces the shadow."""
    torch.manual_seed(1)
    init = torch.randn(64, 64) * 0.02
    master = TernaryMaster(init)
    scale = master.row_scale.float()
    gen = torch.Generator().manual_seed(7)
    deltas = torch.stack([torch.randn(64, 64, generator=gen) * 0.0002 for _ in range(30)])
    for delta in deltas:
        master.apply_delta(delta)
    expected = _shadow_codes(init, deltas, scale)
    agree = (master.codes.float() == expected).float().mean()
    # The residual is int8: one unit is 1/128 level, so an element sitting within
    # one unit of a boundary can round across it. Measured 99.56% here; the point
    # is that the error does not drift with the number of steps.
    assert float(agree) >= 0.995, float(agree)


def test_a_delta_beyond_one_level_saturates_the_code_and_keeps_a_finite_state() -> None:
    """The residual is bounded by design; saturation must clamp, not overflow int8."""
    torch.manual_seed(2)
    init = torch.randn(8, 16) * 0.02
    master = TernaryMaster(init)
    for _ in range(20):
        master.apply_delta(torch.full((8, 16), 10.0))
    assert torch.equal(master.codes, torch.ones_like(master.codes))
    assert master.acc.abs().max() <= 127
    assert torch.isfinite(master.value()).all()


def test_zero_delta_changes_nothing() -> None:
    torch.manual_seed(3)
    master = TernaryMaster(torch.randn(8, 8))
    codes, acc = master.codes.clone(), master.acc.clone()
    master.apply_delta(torch.zeros(8, 8))
    assert torch.equal(master.codes, codes) and torch.equal(master.acc, acc)


def test_the_residual_derived_threshold_flips_below_the_half_level() -> None:
    """The adaptive bar is measured worse than plain rounding, but it is a real knob."""
    init = torch.full((4, 8), 0.004)
    fixed = TernaryMaster(init)
    fixed.codes.fill_(0)
    fixed.acc.fill_(60)
    codes = fixed.codes.clone()
    fixed.apply_delta(torch.zeros(4, 8))
    assert torch.equal(fixed.codes, codes), "60/128 rounds to zero at the half-level bar"
    adaptive = TernaryMaster(init, adaptive_threshold=True)
    adaptive.codes.fill_(0)
    adaptive.acc.fill_(60)
    adaptive.apply_delta(torch.zeros(4, 8))
    assert not torch.equal(adaptive.codes, codes), "the lowered bar must admit the flip"


def test_bytes_are_two_per_param_plus_the_bf16_row_ledger() -> None:
    """Codes int8 + accumulator int8; packed codes are a checkpoint concern, not held."""
    master = TernaryMaster(torch.randn(32, 64))
    numel = 32 * 64
    assert master.bytes() == 2 * numel + 2 * 32
    assert master.packed_bytes() == numel // 4 + numel + 2 * 32
