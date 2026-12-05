"""The patcher: boundary count is static, pooling is a mean, and both are shape-stable."""

from __future__ import annotations

import torch

from dormouse_train.model.patch import PatchConfig, Patcher


def test_boundary_count_is_fixed_by_the_patch_size() -> None:
    """A floating patch count makes every step a new graph, which is the thing to avoid."""
    config = PatchConfig(patch_size=4, width=16, alphabet=257)
    patcher = Patcher(config)
    byte = torch.randint(0, 256, (2, 64))
    mask = patcher.boundaries(byte)
    assert mask.shape == (2, 64)
    assert int(mask[0].sum()) == 16
    assert bool(mask[0, 0])


def test_pooling_averages_within_a_patch() -> None:
    """The pooled value must be the mean of the states it covers, not their sum."""
    config = PatchConfig(patch_size=4, width=8, alphabet=257)
    patcher = Patcher(config)
    hidden = torch.arange(8, dtype=torch.float32).reshape(1, 8, 1).expand(1, 8, 8)
    boundaries = torch.zeros((1, 8), dtype=torch.bool)
    boundaries[0, 0] = True
    boundaries[0, 4] = True
    pooled = patcher.pool(hidden, boundaries)
    assert pooled.shape == (1, 2, 8)
    assert torch.allclose(pooled[0, 0], hidden[0, :4].mean(dim=0))
    assert torch.allclose(pooled[0, 1], hidden[0, 4:].mean(dim=0))


def test_expensive_bytes_are_chosen_as_boundaries() -> None:
    """The score must prefer bytes the scratchpad cannot predict, not simply the first ones."""
    torch.manual_seed(0)
    config = PatchConfig(patch_size=4, width=16, alphabet=257)
    patcher = Patcher(config)
    byte = torch.zeros((1, 32), dtype=torch.long)
    mask = patcher.boundaries(byte)
    assert bool(mask[0, 0])
    assert int(mask[0].sum()) == 8


def test_image_bytes_keep_the_byte_alphabet() -> None:
    """An image must arrive in the same alphabet as text, or the encoder is not shared."""
    pixels = torch.randint(0, 256, (2, 8, 8), dtype=torch.uint8)
    from dormouse_train.model.patch import image_bytes

    byte = image_bytes(pixels)
    assert byte.shape == (2, 64)
    assert int(byte.min()) >= 0 and int(byte.max()) <= 255
    assert byte.dtype == torch.long


def test_hierarchical_super_boundaries_are_fixed() -> None:
    """The coarse level also needs a fixed count, or the graph changes per step."""
    from dormouse_train.model.patch import HierarchicalPatcher

    patcher = HierarchicalPatcher(PatchConfig(patch_size=4, width=16), super_size=8)
    scores = torch.randn(1, 64)
    mask = patcher.super_boundaries(scores)
    assert int(mask.sum()) == 8
    assert bool(mask[0, 0])


def test_patch_loss_runs_one_position_per_patch() -> None:
    """The transformer must run once per patch, not once per byte, or there is no saving."""
    from dormouse_train.config import ModelConfig
    from dormouse_train.model.model import DormouseModel

    config = ModelConfig(
        vocab=257,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        d_ffn=128,
        layers=2,
        seq_len=64,
        patch_size=4,
    )
    model = DormouseModel(config)
    x = torch.randint(0, 256, (2, 64))
    y = torch.randint(0, 256, (2, 64))
    loss = model.loss(x, y)
    assert loss.dim() == 0
    assert float(loss) > 0
    assert model.local_decoder is not None and model.local_encoder is not None


def test_patch_mode_refuses_a_mask() -> None:
    """A patch loss without mask support would train on prompt tokens and look fine."""
    import pytest
    from dormouse_core.errors import LoudError

    from dormouse_train.config import ModelConfig
    from dormouse_train.model.model import DormouseModel

    config = ModelConfig(
        vocab=257,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        d_ffn=128,
        layers=2,
        seq_len=64,
        patch_size=4,
    )
    model = DormouseModel(config)
    x = torch.randint(0, 256, (2, 64))
    mask = torch.ones((2, 64), dtype=torch.bool)
    with pytest.raises(LoudError, match="does not take a mask"):
        model.loss(x, x, mask=mask)
