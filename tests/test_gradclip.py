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


def test_a_non_finite_first_gradient_is_scrubbed_and_does_not_poison_the_reference() -> None:
    """The audited seed path: a first nan/inf gradient is scrubbed and cannot poison the cap."""
    import torch

    from dormouse_train.train.gradclip import PerParamClip

    parameter = torch.nn.Parameter(torch.zeros(3))
    parameter.grad = torch.tensor([float("inf"), 1.0, float("nan")])
    clip = PerParamClip([parameter], multiple=10.0, decay=0.0)
    clip()

    assert bool(torch.isfinite(parameter.grad).all())
    assert torch.equal(parameter.grad, torch.tensor([0.0, 1.0, 0.0]))
    assert float(clip.average[0]) == 0.0

    parameter.grad = torch.tensor([0.5, 0.5, 0.5])
    clip()

    assert torch.equal(parameter.grad, torch.tensor([0.5, 0.5, 0.5]))
    assert float(clip.average[0]) == 0.5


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


def test_bf16_scrub_and_scale_scrub_kernels_match_torch() -> None:
    """The pointer-table Triton kernels are a memcpy-identical rewrite of the loops."""
    import pytest
    import torch

    from dormouse_train.train import gradclip

    if not torch.cuda.is_available():
        pytest.skip("the fused grad kernels need CUDA")
    device = "cuda"
    torch.manual_seed(4)
    shapes = [(64, 1280), (1280, 64), (1, 1280), (3, 5, 7)]
    grads = [torch.randn(s, dtype=torch.bfloat16, device=device) for s in shapes]
    for grad in grads[:2]:
        grad.view(-1)[0] = float("inf")
        grad.view(-1)[1] = float("-inf")
        grad.view(-1)[2] = float("nan")
    want = []
    for grad in grads:
        ref = grad.clone()
        torch.nan_to_num_(ref, nan=0.0, posinf=0.0, neginf=0.0)
        want.append(ref)
    assert gradclip.scrub_bf16_(grads)
    torch.cuda.synchronize()
    for got, ref in zip(grads, want, strict=True):
        assert torch.equal(got, ref)

    factors = torch.tensor([1.0, 0.0, 0.5, float("nan")], dtype=torch.bfloat16, device=device)
    refs = [g.clone() for g in grads]
    for ref, factor in zip(refs, factors, strict=True):
        ref.mul_(factor)
        ref.nan_to_num_(0.0)
    assert gradclip.scale_and_scrub_bf16_(grads, factors)
    torch.cuda.synchronize()
    for got, ref in zip(grads, refs, strict=True):
        assert torch.equal(got, ref)


def test_a_non_finite_seeded_gradient_sets_the_tail_verdict() -> None:
    """A seeded (pending) parameter must flag nan/inf; an inactive check once hid it."""
    import pytest
    import torch

    from dormouse_train.train.gradclip import PerParamClip

    if not torch.cuda.is_available():
        pytest.skip("the fused grad kernels need CUDA")
    for bad_value in (float("nan"), float("inf")):
        parameter = torch.nn.Parameter(torch.zeros(4, device="cuda"))
        parameter.grad = torch.tensor([0.01, -0.02, 0.03, -0.04], device="cuda")
        clip = PerParamClip([parameter], multiple=10.0, decay=0.0)
        clip()
        grad = torch.tensor([0.1, 0.2, 0.3, 0.4], device="cuda")
        grad[3] = bad_value
        parameter.grad = grad
        clip()
        tail = clip.take_tail([parameter.grad])
        assert tail is not None
        assert bool(tail[0]) is False
        assert bool(torch.isfinite(parameter.grad).all())
