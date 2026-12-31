from __future__ import annotations


def test_the_first_call_only_measures() -> None:
    """No history means no ceiling: the first step's gradient must pass untouched."""
    import torch

    from dormouse_train.train.gradclip import PerParamClip

    parameter = torch.nn.Parameter(torch.zeros(4))
    parameter.grad = torch.tensor([1.0, -2.0, 3.0, -4.0])
    clip = PerParamClip([parameter], multiple=10.0)
    clip()

    assert torch.equal(parameter.grad, torch.tensor([1.0, -2.0, 3.0, -4.0]))
    assert int(clip.scaled) == 0
    assert float(clip.average[0]) == 4.0


def test_a_spike_is_scaled_to_the_ceiling_and_keeps_its_direction() -> None:
    """A step six orders above the reference lands on `multiple` times it."""
    import torch

    from dormouse_train.train.gradclip import PerParamClip

    parameter = torch.nn.Parameter(torch.zeros(4))
    parameter.grad = torch.tensor([0.01, -0.02, 0.03, -0.04])
    clip = PerParamClip([parameter], multiple=10.0, decay=0.0)
    clip()  #: sets the reference to 0.04

    spiked = torch.tensor([1.0, -2.0, 3.0, -4.0]) * 1e6
    parameter.grad = spiked.clone()
    clip()

    ceiling = 10.0 * 0.04
    assert abs(float(parameter.grad.abs().max()) - ceiling) < 1e-3
    #: One factor for the whole tensor: the direction survives the cap.
    ratio = (parameter.grad / spiked)[spiked != 0]
    assert float(ratio.max() - ratio.min()) < 1e-6
    assert int(clip.scaled) == 1


def test_an_infinite_gradient_is_zeroed_not_propagated() -> None:
    """`inf * 0` is `nan`; the cap has to clear it or the guard drops the whole step."""
    import torch

    from dormouse_train.train.gradclip import PerParamClip

    parameter = torch.nn.Parameter(torch.zeros(3))
    parameter.grad = torch.tensor([0.01, 0.02, 0.03])
    clip = PerParamClip([parameter], multiple=10.0, decay=0.0)
    clip()

    parameter.grad = torch.tensor([float("inf"), 1.0, float("nan")])
    clip()

    assert bool(torch.isfinite(parameter.grad).all())
    assert float(parameter.grad.abs().max()) == 0.0


def test_a_quiet_parameter_is_left_alone() -> None:
    """A gradient under its own ceiling is not touched."""
    import torch

    from dormouse_train.train.gradclip import PerParamClip

    parameter = torch.nn.Parameter(torch.zeros(2))
    parameter.grad = torch.tensor([0.5, 0.5])
    clip = PerParamClip([parameter], multiple=10.0, decay=0.0)
    clip()
    parameter.grad = torch.tensor([0.4, -0.4])
    clip()

    assert torch.equal(parameter.grad, torch.tensor([0.4, -0.4]))
    assert int(clip.scaled) == 0


def test_a_zero_first_gradient_does_not_pin_the_ceiling_to_zero() -> None:
    """A low-rank `down` factor starts with a zero gradient; it must still learn later."""
    import torch

    from dormouse_train.train.gradclip import PerParamClip

    parameter = torch.nn.Parameter(torch.zeros(2))
    parameter.grad = torch.zeros(2)
    clip = PerParamClip([parameter], multiple=4.0, decay=0.99)
    clip()
    assert float(clip.average[0]) == 0.0

    parameter.grad = torch.tensor([1.0, -2.0])
    clip()
    assert torch.equal(parameter.grad, torch.tensor([1.0, -2.0]))
    assert float(clip.average[0]) > 0.0


def test_sustained_overload_releases_at_base_rate_in_109_steps() -> None:
    """J=100 sustained at the single base rate: ref grows 1.03x/step while clipped,
    so the ceiling reaches the peak after ceil(ln(100/4)/ln(1.03)) = 109 clipped steps.
    (v1's fast rate released in 13 and failed the paired quality gate; see
    research/CLIP-REDESIGN.md sections 7-8.)"""
    import torch

    from dormouse_train.train.gradclip import PerParamClip

    parameter = torch.nn.Parameter(torch.zeros(2))
    parameter.grad = torch.tensor([1.0, 1.0])
    clip = PerParamClip([parameter], multiple=4.0, decay=0.99)
    clip()
    assert float(clip.average[0]) == 1.0

    clipped_steps = 0
    for _ in range(150):
        parameter.grad = torch.tensor([100.0, -100.0])
        before = int(clip.scaled)
        clip()
        if int(clip.scaled) == before:
            break
        clipped_steps += 1

    assert clipped_steps == 109
    #: The reference is a convex combination: it never passes the largest peak.
    assert float(clip.average[0]) <= 100.0


def test_one_spike_moves_ref_by_at_most_30_percent() -> None:
    """Growth-cap regression: at the base rate one spike moves ref by 3% (1.0 -> 1.03),
    inside the 1.30x-per-step bound; the next ceiling stays <= 5.2 * ref0."""
    import torch

    from dormouse_train.train.gradclip import PerParamClip

    parameter = torch.nn.Parameter(torch.zeros(2))
    parameter.grad = torch.tensor([1.0, 1.0])
    clip = PerParamClip([parameter], multiple=4.0, decay=0.99)
    clip()

    parameter.grad = torch.tensor([100.0, -100.0])
    clip()

    ref = float(clip.average[0])
    assert 1.0 < ref <= 1.30 * (1.0 + 1e-6)
    assert 4.0 * ref <= 5.2 * (1.0 + 1e-6)
    assert int(clip.scaled) == 1


def test_a_downward_move_keeps_the_decay_floor() -> None:
    """Single base rate: a downward move loses at most 1% - ref >= 0.99 * ref per step."""
    import torch

    from dormouse_train.train.gradclip import PerParamClip

    parameter = torch.nn.Parameter(torch.zeros(2))
    parameter.grad = torch.tensor([100.0, 100.0])
    clip = PerParamClip([parameter], multiple=4.0, decay=0.99)
    clip()
    parameter.grad = torch.tensor([1.0, 1.0])
    clip()
    assert float(clip.average[0]) >= 0.99 * 100.0

    #: With multiple < 1 a clipped target sits below the reference; the same
    #: 1% base-rate floor must hold there too (no separate rate anywhere).
    steep = torch.nn.Parameter(torch.zeros(2))
    steep.grad = torch.tensor([100.0, 100.0])
    tight = PerParamClip([steep], multiple=0.5, decay=0.99)
    tight()
    steep.grad = torch.tensor([100.0, 100.0])
    tight()
    assert float(tight.average[0]) >= 0.99 * 100.0


def test_reference_stays_within_the_step_bounds() -> None:
    """All three bounds at the single base rate: growth <= 1.30x/step, floor >= 0.99x/step
    (fp32, multiple=4.0 - emergent from alpha=0.01 with the target capped at the
    ceiling, tighter in practice: <= 1.03x up), and ref <= largest peak seen so far."""
    import torch

    from dormouse_train.train.gradclip import PerParamClip

    parameter = torch.nn.Parameter(torch.zeros(2))
    clip = PerParamClip([parameter], multiple=4.0, decay=0.99)
    peaks = [1.0, 100.0, 100.0, 1.0, 0.5, 50.0, 200.0, 0.1, 3.0, 0.05]
    previous: float | None = None
    seen_max = 0.0
    for peak in peaks:
        parameter.grad = torch.tensor([peak, -peak])
        clip()
        ref = float(clip.average[0])
        seen_max = max(seen_max, peak)
        if previous is not None:
            assert ref <= 1.30 * previous * (1.0 + 1e-6)
            assert ref >= 0.99 * previous * (1.0 - 1e-6)
        assert ref <= seen_max
        previous = ref


def test_snapshot_window_counts_min_factor_and_resets() -> None:
    """Boundary reporting: per-row counts/min factor, group totals, then a fresh window."""
    import torch

    from dormouse_train.train.gradclip import PerParamClip

    attn = torch.nn.Parameter(torch.zeros(2))
    embed = torch.nn.Parameter(torch.zeros(3))
    attn.grad = torch.tensor([1.0, 1.0])
    embed.grad = torch.tensor([0.5, 0.5, 0.5])
    clip = PerParamClip(
        [attn, embed],
        multiple=4.0,
        decay=0.99,
        names=["blocks.0.attn.weight", "embed.weight"],
    )
    clip()  #: seeding step: measures only, clips nothing
    for _ in range(2):
        attn.grad = torch.tensor([100.0, -100.0])
        embed.grad = torch.tensor([0.1, 0.1, 0.1])
        clip()

    window = clip.snapshot_window()

    assert window["steps"] == 3
    assert abs(window["frac"] - 2 / 6) < 1e-12
    assert window["top8"] == [["blocks.0.attn.weight", [2], 2, 0.04]]
    assert window["groups"] == {
        "embedding": 0,
        "attn": 2,
        "mlp": 0,
        "norm_scale": 0,
        "other": 0,
    }
    again = clip.snapshot_window()
    assert again["steps"] == 0
    assert again["frac"] == 0.0
    assert again["top8"] == []


def test_names_must_align_with_the_parameters() -> None:
    """Names follow the requires-grad filter; a length mismatch is refused."""
    import pytest
    import torch

    from dormouse_train.train.gradclip import PerParamClip

    frozen = torch.nn.Parameter(torch.zeros(2), requires_grad=False)
    live = torch.nn.Parameter(torch.zeros(2))
    clip = PerParamClip([frozen, live], multiple=4.0, names=["embed.weight", "blocks.0.mlp.weight"])
    assert clip.names == ["blocks.0.mlp.weight"]
    with pytest.raises(ValueError, match="names do not match"):
        PerParamClip([live], multiple=4.0, names=["a", "b"])


def test_an_infinite_seeding_gradient_is_scrubbed_and_the_reference_recovers() -> None:
    """Audit case 1: a first-step `inf` must not seed an infinite reference.

    The seeding step used to copy the raw peak into the reference and return the
    gradient untouched, so the `inf` element walked into the optimizer and every
    later step lerp-ed toward `inf`, landing on `nan` and zeroing the parameter
    forever. The seeding grad is scrubbed like production's pre-scrub (non-finite
    elements to zero) and the reference seeds from the scrubbed peak.
    """
    import torch

    from dormouse_train.train.gradclip import PerParamClip

    parameter = torch.nn.Parameter(torch.zeros(3))
    parameter.grad = torch.tensor([float("inf"), 1.0, 2.0])
    clip = PerParamClip([parameter], multiple=4.0, decay=0.99)
    clip()

    assert torch.isfinite(parameter.grad).all()
    assert torch.equal(parameter.grad, torch.tensor([0.0, 1.0, 2.0]))
    assert float(clip.average[0]) == 0.0  # scrubbed peak: never inf

    for _ in range(3):
        parameter.grad = torch.tensor([1.0, 1.0, 1.0])
        clip()
        assert torch.equal(parameter.grad, torch.tensor([1.0, 1.0, 1.0]))
        reference = float(clip.average[0])
        assert reference == reference and reference != float("inf")  # finite again


def test_a_nan_seeding_gradient_is_scrubbed_and_the_reference_stays_finite() -> None:
    """Audit case 2: an all-NaN first gradient used to poison the reference for good."""
    import torch

    from dormouse_train.train.gradclip import PerParamClip

    parameter = torch.nn.Parameter(torch.zeros(3))
    parameter.grad = torch.tensor([float("nan"), float("nan"), float("nan")])
    clip = PerParamClip([parameter], multiple=4.0, decay=0.99)
    clip()

    assert torch.isfinite(parameter.grad).all()
    assert torch.equal(parameter.grad, torch.zeros(3))
    assert float(clip.average[0]) == 0.0  # scrubbed peak: never nan

    for _ in range(3):
        parameter.grad = torch.tensor([1.0, -1.0, 1.0])
        clip()
        assert torch.equal(parameter.grad, torch.tensor([1.0, -1.0, 1.0]))
        reference = float(clip.average[0])
        assert reference == reference and reference != float("inf")


def test_a_nan_gradient_after_seeding_does_not_poison_the_reference() -> None:
    """The ref update reads the scrubbed peak, so a later NaN step cannot nan it.

    `torch.minimum` propagates a NaN operand, so the old update moved the reference
    to NaN in one step; every later gradient for that parameter was then zeroed.
    """
    import torch

    from dormouse_train.train.gradclip import PerParamClip

    parameter = torch.nn.Parameter(torch.zeros(2))
    parameter.grad = torch.tensor([1.0, 1.0])
    clip = PerParamClip([parameter], multiple=4.0, decay=0.99)
    clip()
    assert float(clip.average[0]) == 1.0

    parameter.grad = torch.tensor([float("nan"), 1.0])
    clip()
    assert torch.isfinite(parameter.grad).all()
    reference = float(clip.average[0])
    assert reference == reference and reference != float("inf")

    parameter.grad = torch.tensor([0.5, -0.5])
    clip()
    assert torch.equal(parameter.grad, torch.tensor([0.5, -0.5]))
    reference = float(clip.average[0])
    assert reference == reference and reference != float("inf")
