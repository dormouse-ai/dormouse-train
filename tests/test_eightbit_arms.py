"""The two arms of AdamW8Bit must be one optimizer, not two.

The reference arm is the per-parameter loop; `triton` is the one-kernel-per-parameter
update. The fused test checks that the kernel stays within one code LSB of the loop.
"""

from __future__ import annotations

import pytest
import torch

#: One of every shape the 1.605B model has, including the 0-dim scales and a size that
#: is not a multiple of the 2048 block, so the padded tail is exercised.
SHAPES = [
    (3168, 768),
    (768, 3168),
    (768,),
    (64, 768),
    (8, 768),
    (512, 64),
    (768, 512),
    (128, 768),
    (8, 64),
    (64,),
    (512,),
    (),
    (2049,),
]


def _zoo(dtype: torch.dtype, device: torch.device) -> list[torch.nn.Parameter]:
    torch.manual_seed(0)
    generator = torch.Generator(device=device).manual_seed(7)
    params = [
        torch.nn.Parameter(torch.randn(shape, generator=generator, device=device) * 0.02)
        for shape in SHAPES
    ]
    for param in params:
        param.data = param.data.to(dtype)
        param.grad = (torch.randn_like(param) * 1e-3).to(dtype)
    return params


def _run(
    mode: str, dtype: torch.dtype, device: torch.device, steps: int, seed: int = 0
) -> list[torch.Tensor]:
    """Step a fresh zoo and return the weights, with only the rounding stream varying."""
    params = _zoo(dtype, device)
    from dormouse_train.optim import eightbit

    optimizer = eightbit.AdamW8Bit(params, lr=1e-4, mode=mode)
    torch.manual_seed(seed)
    for _ in range(steps):
        optimizer.step()
    return [param.detach().double().flatten().cpu() for param in params]


def test_the_fused_arm_is_the_loop_arm_on_the_card() -> None:
    """The kernel is a different expression of the same update: one code LSB at most."""
    if not torch.cuda.is_available():
        pytest.skip("the Triton arm runs on CUDA only")
    device = torch.device("cuda")
    reference = _run("loop", torch.float32, device, steps=2)
    fused = _run("triton", torch.float32, device, steps=2)
    for x, y in zip(reference, fused, strict=False):
        rel = (x - y).abs() / x.abs().clamp_min(1e-30)
        assert rel.max().item() < 1e-2, "the kernel moved a weight by more than a code"


def test_a_captured_fused_step_replays_the_same_weights() -> None:
    """The rounding draw is Philox over the element index, so a replay is not noise."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA graphs need a card")
    from dormouse_train.optim.eightbit import AdamW8Bit

    device = torch.device("cuda")
    params = _zoo(torch.bfloat16, device)
    optimizer = AdamW8Bit(params, lr=1e-4, mode="triton")
    optimizer.prepare(1)
    optimizer._launch_fused()
    state = {
        param: {
            key: value.clone()
            for key, value in optimizer.state[param].items()
            if torch.is_tensor(value)
        }
        for param in params
    }
    weights = [param.detach().clone() for param in params]
    for k in range(2, 5):
        optimizer.prepare(k)
        optimizer._launch_fused()
    torch.cuda.synchronize()
    eager = [param.detach().clone() for param in params]

    #: Back to the state right after step 1, then run steps 2-4 as replays.
    with torch.no_grad():
        for param, weight in zip(params, weights, strict=False):
            param.copy_(weight)
            for key, value in state[param].items():
                optimizer.state[param][key].copy_(value)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        optimizer._launch_fused()
    for k in range(2, 5):
        optimizer.prepare(k)
        graph.replay()
    torch.cuda.synchronize()
    assert all(torch.equal(a, b.detach()) for a, b in zip(eager, params, strict=False)), (
        "a replayed step moved a weight differently from the eager step"
    )
