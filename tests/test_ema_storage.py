"""The weight average's storage: int8 codes with block scales, the single path.

A 0.5% EMA step is below one int8 ulp at weight magnitude, so round-to-nearest storage
would freeze the average; the int8 codec rounds stochastically. These checks pin the
storage type, the tracked value against an exact fp32 average, and the round trip.
"""

from __future__ import annotations

import torch
from torch import nn

from dormouse_train.optim.eightbit import BLOCK_SIZE
from dormouse_train.train.ema import WeightAverage


def _walk(model: nn.Module, steps: int, seed: int = 0):
    """Advance the weights and yield the model after every step (one trajectory)."""
    generator = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        with torch.no_grad():
            for value in model.state_dict().values():
                if value.is_floating_point():
                    value.add_(torch.randn(value.shape, generator=generator) * 0.05)
        yield model


def test_int8_storage_is_the_single_path_and_still_tracks() -> None:
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(8, 8), nn.LayerNorm(8))
    average = WeightAverage(model, decay=0.9, start=0.0)
    exact: dict[str, torch.Tensor] = {}
    for index, walked in enumerate(_walk(model, 64)):
        for name, value in walked.state_dict().items():
            if index == 0:
                exact[name] = value.detach().clone()
            elif value.is_floating_point():
                exact[name].mul_(0.9).add_(value, alpha=0.1)
            else:
                exact[name].copy_(value)
        average.update(walked, progress=1.0)
    for name, value in average.average.items():
        if name in average.scales:
            assert value.dtype == torch.int8, name
        else:
            assert value.dtype == exact[name].dtype, name
    weight = "0.weight"
    gap = (average._expand(weight, average.average[weight]) - exact[weight]).abs().mean()
    scale = exact[weight].abs().mean()
    assert float(gap) < 0.05 * float(scale), (float(gap), float(scale))
    assert average.updates == 64


def test_average_storage_is_one_byte_per_param_plus_block_scales() -> None:
    model = nn.Linear(64, 64)
    average = WeightAverage(model, decay=0.5, start=0.0)
    stored = average.average["weight"]
    assert stored.dtype == torch.int8 and stored.shape == (64, 64)
    blocks = (stored.numel() + BLOCK_SIZE - 1) // BLOCK_SIZE
    assert average.scales["weight"].numel() == blocks
    held = stored.numel() + 4 * blocks
    assert held < 1.01 * stored.numel()


def test_state_round_trips_through_the_int8_codec() -> None:
    model = nn.Linear(4, 4)
    average = WeightAverage(model, decay=0.5, start=0.0)
    average.update(model, progress=1.0)
    payload = average.state()
    assert payload["model"]["weight"].dtype == torch.float32
    restored = WeightAverage(model, decay=0.5, start=0.0)
    restored.load_state({"model": payload["model"], "updates": payload["updates"]})
    for name, value in average.average.items():
        got = restored._expand(name, restored.average[name])
        want = average._expand(name, value)
        assert torch.allclose(got, want, rtol=0.02, atol=1e-6), name
    target = nn.Linear(4, 4)
    restored.copy_to(target)
    assert torch.allclose(target.weight, payload["model"]["weight"], rtol=0.02, atol=1e-6)
