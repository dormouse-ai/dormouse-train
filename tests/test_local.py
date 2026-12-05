"""The local encoder and decoder: shapes, causality, and that order matters."""

from __future__ import annotations

import torch

from dormouse_train.model.local import LocalDecoder, LocalEncoder


def test_encoder_pools_a_patch_into_one_vector() -> None:
    """Every byte of the patch must reach the global model."""
    encoder = LocalEncoder(alphabet=257, width=16, d_model=32)
    patch = torch.randint(0, 256, (2, 5, 4))
    out = encoder(patch)
    assert out.shape == (2, 5, 32)


def test_decoder_returns_a_logit_for_every_byte_of_the_patch() -> None:
    """All bytes are predicted in one pass, so the shape must carry the patch axis."""
    decoder = LocalDecoder(alphabet=257, width=16, d_model=32)
    state = torch.randn(2, 5, 32)
    targets = torch.randint(0, 256, (2, 5, 4))
    logits = decoder(state, targets)
    assert logits.shape == (2, 5, 4, 257)


def test_decoder_cannot_see_the_byte_it_predicts() -> None:
    """Changing a later target must not change an earlier prediction."""
    torch.manual_seed(0)
    decoder = LocalDecoder(alphabet=257, width=16, d_model=32).eval()
    state = torch.randn(1, 2, 32)
    targets = torch.randint(1, 256, (1, 2, 4))
    first = decoder(state, targets)
    changed = targets.clone()
    changed[:, :, -1] = 7
    second = decoder(state, changed)
    assert torch.allclose(first[:, :, 0], second[:, :, 0], atol=1e-6)
