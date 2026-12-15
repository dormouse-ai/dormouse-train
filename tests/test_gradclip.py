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
