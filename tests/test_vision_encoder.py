"""Native vision encoder (research/NATIVE-MULTIMODAL.md §§2-3, 7).

The checks the mechanism can fail silently:
* patch arithmetic and the exact design parameter count (1,989,376 at d_model 768);
* vision off must be bit-identical to the pre-encoder stack (golden logits hash taken
  from the code before this module existed, seeded SMALL model, CPU fp32; verified
  identical on the pre-encoder commits and the current tree);
* the counter counts patch positions only (1024/image at the design point; the marker
  is a real vocab token), every encoder tensor gets a gradient, and a future text
  token cannot move an image-token logit (stream causality; the mixer being
  bidirectional applies inside the span only);
* the loss never supervises the marker+patch span.
"""

from __future__ import annotations

import dataclasses
import hashlib

import pytest
import torch
from dormouse_core.counters import Counters
from dormouse_core.errors import LoudError
from torch.nn import functional as F

from dormouse_train.config import ModelConfig
from dormouse_train.model import DormouseModel, VisionEncoder
from dormouse_train.model.vision_encoder import num_patches, patchify

SMALL = ModelConfig(
    layers=2,
    d_model=64,
    n_heads=4,
    n_kv_heads=2,
    head_dim=16,
    d_ffn=256,
    vocab=512,
    seq_len=64,
    weight_qat="none",
)

#: SHA-256 of the seeded SMALL logits; identical on the pre-vision-encoder history
#: (8e86c32..HEAD) and with weight_qat="none" pinned in SMALL.
GOLDEN_SHA256 = "635e2090804d5e75e0879c42513edcce2e0271aff8abcee1b74a4a1f099c69a7"

#: 64px image, patch 16 gives 4x4 = 16 patches; marker id 500 in the 512 vocab.
VISION = dataclasses.replace(
    SMALL, vision_encoder=True, vision_marker=500, vision_image_size=64, vision_patch=16
)
PATCHES = 16
MARKER_POS = 10


def _rows(batch: int = 2, seq: int = 64, seed: int = 5) -> torch.Tensor:
    """Random rows with the marker at 10 and placeholder 0s over the 16 patch slots."""
    generator = torch.Generator().manual_seed(seed)
    x = torch.randint(0, 500, (batch, seq), generator=generator)
    x[:, MARKER_POS] = 500
    x[:, MARKER_POS + 1 : MARKER_POS + 1 + PATCHES] = 0
    return x


def _images(batch: int = 2, seed: int = 6) -> torch.Tensor:
    """Patches for a 64px image, exactly as a collator would hand them over."""
    generator = torch.Generator().manual_seed(seed)
    pixels = torch.randint(0, 255, (batch, 3, 64, 64), generator=generator, dtype=torch.uint8)
    return patchify(pixels, 16)


def test_patch_count_math() -> None:
    assert num_patches(512, 16) == 1024
    assert num_patches(64, 16) == 16
    encoder = VisionEncoder(768)
    assert encoder.grid == 32
    assert encoder.num_patches == 1024
    with pytest.raises(ValueError, match="does not tile"):
        num_patches(500, 16)


def test_encoder_param_count_matches_the_design_point() -> None:
    encoder = VisionEncoder(768)
    assert sum(param.numel() for param in encoder.parameters()) == 1_989_376


def test_patchify_is_raster_order_and_scaled_to_unit_range() -> None:
    image = torch.zeros(1, 3, 32, 32, dtype=torch.uint8)
    image[:, :, :16, 16:] = 255  # top-right black
    image[:, :, 16:, :16] = 128  # bottom-left mid-grey
    patches = patchify(image, 16)
    assert patches.shape == (1, 4, 3 * 16 * 16)
    means = patches[0].mean(dim=1)
    assert means[0] == pytest.approx(-1.0)  # top-left
    assert means[1] == pytest.approx(1.0)  # top-right
    assert means[3] == pytest.approx(-1.0)  # bottom-right


def test_vision_off_logits_match_the_pre_change_golden() -> None:
    torch.manual_seed(0)
    model = DormouseModel(SMALL)
    x = torch.randint(0, SMALL.vocab, (2, 16))
    with torch.no_grad():
        logits = model(x)
    assert hashlib.sha256(logits.numpy().tobytes()).hexdigest() == GOLDEN_SHA256
    assert model.vision_encoder is None
    assert not any(name.startswith("vision_encoder.") for name in model.state_dict())


def test_vision_on_counter_counts_patch_positions_only() -> None:
    """1024 per image at the design point; here 16 patches per row, marker excluded."""
    model = DormouseModel(VISION)
    counters = Counters()
    with torch.no_grad():
        model(_rows(), counters, images=_images())
    assert counters.counts["vision_tokens"] == 2 * PATCHES
    counters.check()


def test_encoder_gradients_flow_after_one_backward() -> None:
    torch.manual_seed(7)
    model = DormouseModel(VISION)
    x = _rows()
    y = x.clone()
    mask = torch.zeros_like(x)
    mask[:, MARKER_POS + 1 + PATCHES : MARKER_POS + 5 + PATCHES] = 1
    model.loss(x, y, mask=mask, images=_images()).backward()
    grads = {
        name: param.grad
        for name, param in model.named_parameters()
        if name.startswith("vision_encoder.")
    }
    assert grads, "the encoder built no parameters"
    for name, grad in grads.items():
        assert grad is not None, name
        assert torch.isfinite(grad).all(), name
        assert float(grad.abs().sum()) > 0.0, name


def test_future_text_cannot_change_image_token_logits() -> None:
    torch.manual_seed(8)
    model = DormouseModel(VISION)
    x = _rows(batch=1)
    images = _images(batch=1)
    moved = x.clone()
    moved[:, 40] = (moved[:, 40] + 7) % 500
    with torch.no_grad():
        before = model(x, images=images)
        after = model(moved, images=images)
    assert torch.equal(before[:, :40], after[:, :40])
    assert not torch.equal(before[:, 40], after[:, 40])


def test_the_marker_plus_patch_span_is_not_supervised() -> None:
    torch.manual_seed(9)
    model = DormouseModel(VISION)
    x = _rows()
    y = torch.randint(0, SMALL.vocab, x.shape)
    logits = model(x, images=_images())
    span = slice(MARKER_POS, MARKER_POS + 1 + PATCHES)
    keep = [position for position in range(x.shape[1]) if not span.start <= position < span.stop]
    want = F.cross_entropy(logits[:, keep].reshape(-1, SMALL.vocab), y[:, keep].reshape(-1))
    assert torch.allclose(
        model.loss(x, y, mask=torch.ones_like(x), images=_images()), want, atol=1e-5
    )


def test_images_without_a_marker_are_refused() -> None:
    model = DormouseModel(VISION)
    x = torch.randint(0, 500, (1, 64))
    with pytest.raises(LoudError, match="exactly one marker"):
        model(x, images=_images(batch=1))


def test_encoder_without_images_is_refused() -> None:
    model = DormouseModel(VISION)
    with pytest.raises(LoudError, match="no images were passed"):
        model(_rows(batch=1))


def test_images_are_refused_when_vision_is_off() -> None:
    model = DormouseModel(SMALL)
    with pytest.raises(LoudError, match="no vision encoder"):
        model(_rows(batch=1), images=_images(batch=1))


def test_encoder_and_projector_do_not_combine() -> None:
    config = dataclasses.replace(VISION, vision=True, vision_tokens=2)
    with pytest.raises(LoudError, match="do not combine"):
        DormouseModel(config)


def test_marker_outside_the_vocab_is_refused() -> None:
    config = dataclasses.replace(VISION, vision_marker=512)
    with pytest.raises(LoudError, match="marker id"):
        DormouseModel(config)
