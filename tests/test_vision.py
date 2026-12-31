"""Vision patch tokens: shapes, masking/causality, vision-off parity, loss mask, data."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from dormouse_train.data.desktop_use import (
    DesktopUseExample,
    bbox_iou,
    center_hit,
    char_accuracy,
    format_bbox,
    load_desktop_use,
    load_image,
    ocr_target_text,
    parse_bbox,
    split_desktop_use,
    split_ocr_rows,
)
from dormouse_train.model.vision import VisionConfig, VisionEncoder, VisionLanguageModel

TINY = VisionConfig(
    image_size=32,
    patch_size=8,
    d_model=32,
    n_heads=4,
    layers=2,
    d_ffn=64,
    vocab=128,
    max_text_len=16,
)

NV = TINY.n_patches  # 4x4 = 16 visual tokens


def _model(seed: int = 0, **overrides: object) -> VisionLanguageModel:
    torch.manual_seed(seed)
    config = VisionConfig(**{**TINY.__dict__, **overrides})
    return VisionLanguageModel(config)


def _text(length: int, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, TINY.vocab, (1, length), generator=generator)


def test_patch_encoder_shapes_and_manual_projection() -> None:
    torch.manual_seed(0)
    encoder = VisionEncoder(TINY)
    images = torch.randn(2, 3, TINY.image_size, TINY.image_size)
    out = encoder(images)
    assert out.shape == (2, NV, TINY.d_model)
    assert encoder.n_tokens == NV
    # Manual unfold + one linear per patch must match the Conv2d patch projection.
    patch = TINY.patch_size
    patches = images.unfold(2, patch, patch).unfold(3, patch, patch)
    flat = patches.permute(0, 2, 3, 1, 4, 5).reshape(2, NV, 3 * patch * patch)
    weight = encoder.patch_proj.weight.reshape(TINY.d_model, -1)
    want = flat @ weight.T + encoder.patch_proj.bias
    want = want + encoder.pos_embed
    assert torch.allclose(out, want, atol=1e-5)
    # Every patch position has its own learned embedding.
    assert not torch.allclose(encoder.pos_embed[0, 0], encoder.pos_embed[0, 1])


def test_cls_token_prepends_one_learned_token() -> None:
    torch.manual_seed(1)
    config = VisionConfig(**{**TINY.__dict__, "cls_token": True})
    encoder = VisionEncoder(config)
    assert encoder.n_tokens == NV + 1
    images = torch.randn(2, 3, TINY.image_size, TINY.image_size)
    out = encoder(images)
    assert out.shape == (2, NV + 1, TINY.d_model)
    assert out[:, 0].shape == (2, TINY.d_model)
    assert torch.allclose(out[:, 0], encoder.cls_token[0].expand(2, -1) + encoder.pos_embed[0, 0])


def test_encoder_refuses_wrong_image_shape() -> None:
    encoder = VisionEncoder(TINY)
    with pytest.raises(ValueError, match="images must have shape"):
        encoder(torch.randn(1, 3, TINY.image_size + 1, TINY.image_size))
    with pytest.raises(ValueError, match="multiple"):
        _ = VisionConfig(image_size=30, patch_size=8).grid


def test_output_is_visual_prefix_then_text_and_batch_padding_is_masked() -> None:
    model = _model().eval()
    images = torch.randn(1, 3, TINY.image_size, TINY.image_size)
    text = _text(6)
    logits = model(images, text)
    assert logits.shape == (1, NV + 6, TINY.vocab)
    text_only = model(None, text)
    assert text_only.shape == (1, 6, TINY.vocab)
    # Batch a long row and a shorter padded row; valid positions must agree with singles.
    long_text = torch.cat([text, _text(4, seed=5)], dim=1)
    padded = torch.zeros(2, 10, dtype=torch.long)
    padded[0] = long_text[0]
    padded[1, :6] = text[0]
    valid = torch.zeros(2, 10, dtype=torch.bool)
    valid[0] = True
    valid[1, :6] = True
    batch_logits = model(images.expand(2, -1, -1, -1), padded, text_valid=valid)
    assert torch.allclose(batch_logits[1, NV : NV + 6], logits[0, NV : NV + 6], atol=1e-5)
    assert torch.allclose(batch_logits[0], model(images, long_text)[0], atol=1e-5)
    # Padded token ids are invisible to valid positions.
    changed = padded.clone()
    changed[1, 6:] = 7
    again = model(images.expand(2, -1, -1, -1), changed, text_valid=valid)
    assert torch.equal(again[1, : NV + 6], batch_logits[1, : NV + 6])


def test_visual_tokens_do_not_see_text() -> None:
    model = _model(seed=2).eval()
    images = torch.randn(1, 3, TINY.image_size, TINY.image_size)
    text = _text(5)
    before = model(images, text)
    after = model(images, torch.flip(text, dims=[1]))
    assert torch.equal(before[:, :NV], after[:, :NV])
    assert not torch.equal(before[:, NV:], after[:, NV:])


def test_visual_tokens_see_each_other_bidirectionally() -> None:
    model = _model(seed=3).eval()
    images = torch.randn(1, 3, TINY.image_size, TINY.image_size)
    text = _text(4)
    base = model(images, text)
    # Perturb only the last 8x8 patch (positions 8..31 of both axes).
    tail = images.clone()
    tail[:, :, 24:, 24:] += 3.0
    moved_tail = model(tail, text)
    assert not torch.equal(moved_tail[:, 0], base[:, 0])
    # Perturb only the first patch; the last visual token must still change.
    head = images.clone()
    head[:, :, :8, :8] += 3.0
    moved_head = model(head, text)
    assert not torch.equal(moved_head[:, NV - 1], base[:, NV - 1])
    assert not torch.equal(moved_head[:, NV:], base[:, NV:])


def test_text_is_causal_and_sees_every_visual_token() -> None:
    model = _model(seed=4).eval()
    images = torch.randn(1, 3, TINY.image_size, TINY.image_size)
    text = _text(6)
    base = model(images, text)
    later = text.clone()
    later[:, -1] = (later[:, -1] + 1) % TINY.vocab
    moved = model(images, later)
    # Text positions before the changed token are untouched.
    assert torch.equal(base[:, : NV + 5], moved[:, : NV + 5])
    assert not torch.equal(base[:, NV + 5], moved[:, NV + 5])
    # The first text position sees the last image patch (all visual keys are open).
    shifted = images.clone()
    shifted[:, :, 24:, 24:] += 2.0
    assert not torch.equal(model(shifted, text)[:, NV], base[:, NV])


def test_vision_off_is_bitwise_identical_to_text_only_model() -> None:
    torch.manual_seed(7)
    on = VisionLanguageModel(TINY)
    torch.manual_seed(7)
    off = VisionLanguageModel(VisionConfig(**{**TINY.__dict__, "use_vision": False}))
    on_state = on.state_dict()
    off_state = off.state_dict()
    assert on.vision is not None and off.vision is None
    shared = [key for key in off_state if not key.startswith("vision.")]
    assert shared
    for key in shared:
        assert torch.equal(on_state[key], off_state[key]), key
    text = _text(6)
    images = torch.randn(1, 3, TINY.image_size, TINY.image_size)
    on.eval()
    off.eval()
    text_logits = on(None, text)
    assert torch.equal(text_logits, off(None, text))
    assert torch.equal(on(images, text, use_vision=False), off(None, text))
    with pytest.raises(ValueError, match="use_vision=False"):
        off(images, text)


def test_loss_masks_to_answer_positions_and_reaches_vision_encoder() -> None:
    model = _model(seed=5)
    images = torch.randn(2, 3, TINY.image_size, TINY.image_size)
    prompt = torch.randint(0, TINY.vocab, (2, 3))
    answer = torch.randint(0, TINY.vocab, (2, 4))
    text_ids = torch.cat([prompt, answer], dim=1)
    loss_mask = torch.zeros_like(text_ids, dtype=torch.bool)
    loss_mask[:, 3:] = True
    loss = model.loss(images, text_ids, loss_mask=loss_mask)
    model.eval()
    with torch.no_grad():
        logits = model(images, text_ids)
        scored = logits[:, NV - 1 : NV - 1 + 7, :]
        ce = F.cross_entropy(
            scored.reshape(-1, TINY.vocab), text_ids.reshape(-1), reduction="none"
        ).reshape(2, 7)
        want = ce[:, 3:].mean()
    assert torch.allclose(loss, want, atol=1e-5)
    # No scored position -> zero loss, no error.
    empty = model.loss(images, text_ids, loss_mask=torch.zeros_like(loss_mask))
    assert float(empty.detach()) == 0.0
    # Answer loss backpropagates into the patch projection and the tied token table.
    model.train()
    model.zero_grad(set_to_none=True)
    loss.backward()
    assert model.vision is not None
    assert model.vision.patch_proj.weight.grad is not None
    assert model.vision.patch_proj.weight.grad.abs().sum() > 0
    assert model.vision.pos_embed.grad is not None
    assert model.embed.weight.grad is not None
    assert torch.isfinite(model.embed.weight.grad).all()
    # Text-only path: forward logits shift by one; position 0 has no prediction.
    only = model.loss(None, text_ids, loss_mask=loss_mask)
    with torch.no_grad():
        text_logits = model(None, text_ids)[:, :-1, :]
        ce_only = F.cross_entropy(
            text_logits.reshape(-1, TINY.vocab),
            text_ids[:, 1:].reshape(-1),
            reduction="none",
        ).reshape(2, 6)
        want_only = ce_only[:, 2:].mean()
    assert torch.allclose(only, want_only, atol=1e-5)


def test_generate_returns_greedy_tokens_up_to_budget() -> None:
    model = _model(seed=6).eval()
    images = torch.randn(2, 3, TINY.image_size, TINY.image_size)
    prompt = torch.randint(0, TINY.vocab, (2, 4))
    out = model.generate(images, prompt, max_new_tokens=5, eos_id=2)
    assert len(out) == 2
    for row in out:
        assert 1 <= len(row) <= 5
        assert all(0 <= token < TINY.vocab for token in row)
    # Greedy choice matches one manual forward step.
    with torch.no_grad():
        first = model(images, prompt)[:, -1, :].argmax(dim=-1).tolist()
    assert [row[0] for row in out] == first
    # Prompt already at max_text_len is refused.
    with pytest.raises(ValueError, match="no room"):
        model.generate(images, torch.zeros(1, TINY.max_text_len, dtype=torch.long))


def test_bbox_text_and_metric_helpers() -> None:
    assert format_bbox((0.9449, 0.14444, 1.2, -0.1)) == "0.94,0.14,1.00,0.00"
    assert parse_bbox("0.94,0.14,0.99,0.21") == (0.94, 0.14, 0.99, 0.21)
    assert parse_bbox("box is 0.5 0.25 0.75 0.5 </s>") == (0.5, 0.25, 0.75, 0.5)
    assert parse_bbox("1.5,0.8,0.2,0.1") == (0.2, 0.1, 1.0, 0.8)
    assert parse_bbox("no coordinates here") is None
    assert parse_bbox("0.1,0.2,0.3") is None
    assert format_bbox(parse_bbox(format_bbox((0.123, 0.456, 0.789, 0.999))) or (0, 0, 0, 0)) == (
        "0.12,0.46,0.79,1.00"
    )
    assert bbox_iou((0.0, 0.0, 1.0, 1.0), (0.0, 0.0, 1.0, 1.0)) == 1.0
    assert bbox_iou((0.0, 0.0, 0.5, 1.0), (0.0, 0.0, 1.0, 1.0)) == pytest.approx(0.5)
    assert bbox_iou((0.0, 0.0, 0.2, 0.2), (0.5, 0.5, 0.8, 0.8)) == 0.0
    assert center_hit((0.2, 0.2, 0.4, 0.4), (0.3, 0.3, 0.9, 0.9))
    assert not center_hit((0.2, 0.2, 0.4, 0.4), (0.6, 0.6, 0.9, 0.9))
    assert char_accuracy("0.94,0.14", "0.94,0.14") == 1.0
    assert char_accuracy("abc", "ab") == pytest.approx(2.0 / 3.0)


def test_desktop_use_loader_and_image_level_split(tmp_path: Path) -> None:
    rows_path = tmp_path / "mini.jsonl"
    records = [
        {
            "image": "/img/a.jpg",
            "instruction": 'locate the text "Like."',
            "target_bbox": [0.1, 0.2, 0.3, 0.4],
            "click_point": [0.2, 0.3],
            "action_type": "ocr",
            "source": "zexanima_web2",
            "split": "train",
            "dedup_hash": f"ocr{i}",
        }
        for i in range(6)
    ] + [
        {
            "image": "/img/b.jpg",
            "instruction": "click the button",
            "target_bbox": [0.5, 0.5, 0.7, 0.7],
            "click_point": [0.6, 0.6],
            "action_type": "grounding",
            "source": "zexanima_web2",
            "split": "train",
            "dedup_hash": "g1",
        },
        {
            "image": "/img/c.jpg",
            "instruction": "close this window",
            "target_bbox": [0.9, 0.1, 1.0, 0.2],
            "click_point": [0.95, 0.15],
            "action_type": "grounding",
            "source": "screenspot_v2",
            "split": "eval",
            "dedup_hash": "g2",
        },
        {
            "image": "/img/d.jpg",
            "instruction": "click on the screen",
            "target_bbox": None,
            "click_point": [0.5, 0.5],
            "action_type": "click",
            "source": "gaze_passive",
            "split": "train",
            "dedup_hash": "c1",
        },
    ]
    rows_path.write_text("\n".join(json.dumps(record) for record in records), encoding="utf-8")
    loaded = load_desktop_use(rows_path)
    assert len(loaded) == 9
    assert loaded[0].target_text() == "0.10,0.20,0.30,0.40"
    with pytest.raises(ValueError, match="no target_bbox"):
        loaded[-1].target_text()
    split = split_desktop_use(loaded, eval_image_fraction=0.0, max_ocr_per_image_train=3)
    assert len(split.train) == 3 + 1  # capped OCR rows on a + grounding train b
    assert len(split.grounding_eval) == 1
    assert split.ocr_eval == ()
    # Held-out images drop their grounding train rows too and feed OCR eval.
    bucket = int.from_bytes(hashlib.sha256(b"/img/a.jpg").digest()[:4], "big") % 256
    fraction = (bucket + 0.6) / 256.0
    held = split_desktop_use(loaded, eval_image_fraction=fraction, max_ocr_per_image_eval=2)
    assert len(held.ocr_eval) == 2
    assert all(row.image == "/img/a.jpg" for row in held.ocr_eval)
    assert all(row.image != "/img/a.jpg" for row in held.train)
    assert len(held.grounding_eval) == 1
    assert held == split_desktop_use(loaded, eval_image_fraction=fraction, max_ocr_per_image_eval=2)


def test_load_image_resizes_to_rgb_uint8(tmp_path: Path) -> None:
    image_module = pytest.importorskip("PIL.Image")
    path = tmp_path / "tiny.png"
    image_module.new("RGBA", (40, 20), (255, 0, 0, 128)).save(path)
    array = load_image(path, image_size=16)
    assert array.shape == (16, 16, 3)
    assert array.dtype == np.uint8
    assert int(array[..., 0].mean()) > int(array[..., 1].mean())


def test_ocr_label_extraction_and_image_split() -> None:
    assert ocr_target_text('locate the text "Like."') == "Like."
    assert ocr_target_text('locate the text ""') is None
    assert ocr_target_text("no quoted label") is None
    rows = [
        DesktopUseExample(
            image="/img/ocr_a.jpg",
            instruction=f'locate the text "word{i}"',
            target_bbox=(0.1, 0.2, 0.2, 0.3),
            click_point=None,
            action_type="ocr",
            source="zexanima_web2",
            split="train",
            dedup_hash=f"h{i}",
        )
        for i in range(6)
    ] + [
        DesktopUseExample(
            image="/img/gr.jpg",
            instruction="click the button",
            target_bbox=(0.1, 0.2, 0.2, 0.3),
            click_point=None,
            action_type="grounding",
            source="zexanima_web2",
            split="train",
            dedup_hash="g",
        )
    ]
    bucket = int.from_bytes(hashlib.sha256(b"/img/ocr_a.jpg").digest()[:4], "big") % 256
    fraction = (bucket + 0.6) / 256.0
    train, eval_ = split_ocr_rows(
        rows,
        eval_image_fraction=fraction,
        max_train_per_image=2,
        max_eval_per_image=3,
    )
    assert train == []
    assert len(eval_) == 3
    assert all(row.action_type == "ocr" for row in eval_)
    train_all, eval_none = split_ocr_rows(rows, eval_image_fraction=0.0, max_train_per_image=2)
    assert len(train_all) == 2
    assert eval_none == []
    with pytest.raises(ValueError, match="eval_image_fraction"):
        split_ocr_rows(rows, eval_image_fraction=1.0)


def _main_config(**overrides: object) -> object:
    """Tiny DormouseModel config with a 4x4 visual grid at 32/8."""
    import dataclasses

    from dormouse_train.config import ModelConfig

    base = ModelConfig(
        layers=2,
        d_model=32,
        n_heads=4,
        n_kv_heads=2,
        head_dim=8,
        d_ffn=64,
        vocab=128,
        seq_len=32,
    )
    visual = {
        "vision": True,
        "vision_dim": 32,
        "vision_patch": 8,
        "vision_image_size": 32,
        "vision_layers": 0,
    }
    return dataclasses.replace(base, **{**visual, **overrides})


def _main_model(seed: int, **overrides: object):
    from dormouse_train.model.model import DormouseModel

    torch.manual_seed(seed)
    return DormouseModel(_main_config(**overrides))


NV_MAIN = 16


def test_dormouse_model_vision_off_is_bitwise_text_only() -> None:
    from dormouse_train.model.model import DormouseModel

    torch.manual_seed(12)
    off = DormouseModel(_main_config(vision=False))
    torch.manual_seed(12)
    on = DormouseModel(_main_config())
    assert off.vision is None and on.vision is not None
    # The text modules draw from the same stream; vision is built last.
    off_state = off.state_dict()
    on_state = on.state_dict()
    for key, value in off_state.items():
        assert torch.equal(value, on_state[key]), key
    x = torch.randint(0, 128, (2, 16))
    y = torch.randint(0, 128, (2, 16))
    before = off(x).detach()
    after = on(x).detach()
    assert torch.equal(before, after)
    assert (
        hashlib.sha256(before.numpy().tobytes()).hexdigest()
        == hashlib.sha256(after.numpy().tobytes()).hexdigest()
    )
    assert torch.equal(off.loss(x, y).detach(), on.loss(x, y).detach())


def test_dormouse_model_vision_shapes_and_block_mask_semantics() -> None:
    model = _main_model(13).eval()
    images = torch.randn(2, 3, 32, 32)
    x = torch.randint(0, 128, (2, 16))
    base = model(x, images=images)
    assert base.shape == (2, NV_MAIN + 16, 128)

    # visual queries never see text (flip text)
    moved_text = model(x.flip(1), images=images)
    assert torch.equal(base[:, :NV_MAIN], moved_text[:, :NV_MAIN])

    # visual queries see each other bidirectionally
    tail = images.clone()
    tail[:, :, 24:, 24:] += 3.0
    moved_tail = model(x, images=tail)
    assert not torch.equal(moved_tail[:, 0], base[:, 0])
    head = images.clone()
    head[:, :, :8, :8] += 3.0
    moved_head = model(x, images=head)
    assert not torch.equal(moved_head[:, NV_MAIN - 1], base[:, NV_MAIN - 1])

    # text sees every visual token
    assert not torch.equal(moved_head[:, NV_MAIN:], base[:, NV_MAIN:])

    # text is causal
    later = x.clone()
    later[:, -1] = (later[:, -1] + 1) % 128
    moved_later = model(later, images=images)
    assert torch.equal(base[:, : NV_MAIN + 15], moved_later[:, : NV_MAIN + 15])
    assert not torch.equal(base[:, NV_MAIN + 15], moved_later[:, NV_MAIN + 15])


def test_dormouse_model_vision_pad_keys_are_closed() -> None:
    from dormouse_core.errors import LoudError

    model = _main_model(14).eval()
    images = torch.randn(1, 3, 32, 32)
    short = torch.randint(1, 128, (1, 6))
    single = model(short, images=images)
    long = torch.cat([short, torch.randint(1, 128, (1, 6))], dim=1)
    padded = torch.zeros(2, 12, dtype=torch.long)
    padded[0] = long[0]
    padded[1, :6] = short[0]
    valid = torch.zeros(2, 12, dtype=torch.bool)
    valid[0] = True
    valid[1, :6] = True
    batch_logits = model(padded, images=images.expand(2, -1, -1, -1), text_valid=valid)
    assert torch.allclose(
        batch_logits[1, NV_MAIN : NV_MAIN + 6],
        single[0, NV_MAIN : NV_MAIN + 6],
        atol=1e-5,
    )
    # Pad token ids are invisible to valid text/visual positions.
    changed = padded.clone()
    changed[1, 6:] = 7
    again = model(changed, images=images.expand(2, -1, -1, -1), text_valid=valid)
    assert torch.equal(again[1, : NV_MAIN + 6], batch_logits[1, : NV_MAIN + 6])
    assert torch.isfinite(again).all()
    with pytest.raises(LoudError, match="text_valid shape"):
        model(padded, images=images.expand(2, -1, -1, -1), text_valid=valid[:1])


def test_dormouse_model_vision_loss_mask_and_encoder_gradient() -> None:
    model = _main_model(15)
    images = torch.randn(2, 3, 32, 32)
    x = torch.randint(0, 128, (2, 8))
    y = torch.randint(0, 128, (2, 8))
    mask = torch.zeros(2, 8)
    mask[:, 4:] = 1.0
    loss = model.loss(x, y, mask=mask, images=images)
    model.eval()
    with torch.no_grad():
        logits = model(x, images=images)
        assert logits.shape == (2, NV_MAIN + 8, 128)
        scored = logits[:, NV_MAIN:, :]
        ce = F.cross_entropy(scored.reshape(-1, 128), y.reshape(-1), reduction="none").reshape(2, 8)
        want = (ce * mask).sum() / mask.sum()
    assert torch.allclose(loss.detach(), want, atol=1e-5)
    # No mask: every text position is supervised, no visual position is.
    unmasked = model.loss(x, y, images=images)
    with torch.no_grad():
        assert torch.allclose(
            unmasked,
            F.cross_entropy(
                model(x, images=images)[:, NV_MAIN:, :].reshape(-1, 128),
                y.reshape(-1),
            ),
            atol=1e-5,
        )
    # Pads are not supervised either.
    valid = torch.ones(2, 8, dtype=torch.bool)
    valid[1, 4:] = False
    loss_valid = model.loss(x, y, images=images, text_valid=valid)
    with torch.no_grad():
        masked = F.cross_entropy(
            model(x, images=images, text_valid=valid)[:, NV_MAIN:, :].reshape(-1, 128),
            y.reshape(-1),
            reduction="none",
        ).reshape(2, 8)
        want_valid = (masked * valid).sum() / valid.sum()
    assert torch.allclose(loss_valid, want_valid, atol=1e-5)

    model.train()
    model.zero_grad(set_to_none=True)
    loss.backward()
    assert model.vision is not None
    assert model.vision.patch_proj.weight.grad is not None
    assert model.vision.patch_proj.weight.grad.abs().sum() > 0
    assert model.vision.pos_embed.grad is not None
    assert model.vision.pos_embed.grad.abs().sum() > 0
    assert model.embed.weight.grad is not None
    assert torch.isfinite(model.embed.weight.grad).all()


def test_dormouse_model_vision_hybrid_kda_is_text_only() -> None:
    config = _main_config(
        attn_pattern=("kda", "gqa"),
        seq_len=32,
        kda_chunk=8,
        c_lat=16,
        vision_image_size=32,
    )
    from dormouse_train.config import ModelConfig
    from dormouse_train.model.model import DormouseModel

    plain = ModelConfig(**{**config.__dict__, "vision": False})
    torch.manual_seed(16)
    off = DormouseModel(plain)
    torch.manual_seed(16)
    on = DormouseModel(config)
    x = torch.randint(1, 128, (2, 16))
    y = torch.randint(1, 128, (2, 16))
    assert torch.equal(on(x).detach(), off(x).detach())
    images = torch.randn(2, 3, 32, 32)
    out = on(x, images=images)
    assert out.shape == (2, NV_MAIN + 16, 128)
    assert torch.isfinite(out).all()
    # Text sees the image through at least the GQA layer.
    moved = images.clone()
    moved[:, :, 24:, 24:] += 2.0
    assert not torch.equal(on(x, images=moved)[:, NV_MAIN:], out[:, NV_MAIN:])
    loss = on.loss(x, y, images=images)
    loss.backward()
    assert on.vision is not None
    assert on.vision.patch_proj.weight.grad is not None
    assert on.vision.patch_proj.weight.grad.abs().sum() > 0


def test_dormouse_model_vision_layers_and_adapter_run() -> None:
    from dormouse_train.model.model import DormouseModel

    config = _main_config(vision_dim=16, vision_layers=1)
    torch.manual_seed(17)
    model = DormouseModel(config)
    assert model.vision is not None and model.vision_blocks is not None
    assert model.vision_proj is not None
    images = torch.randn(1, 3, 32, 32)
    x = torch.randint(0, 128, (1, 8))
    out = model(x, images=images)
    assert out.shape == (1, NV_MAIN + 8, 128)
    assert torch.isfinite(out).all()
    loss = model.loss(x, torch.randint(0, 128, (1, 8)), images=images)
    loss.backward()
    assert model.vision_proj.weight.grad is not None
    assert model.vision_proj.weight.grad.abs().sum() > 0


def test_vision_config_validation_and_resume_keys(tmp_path: Path) -> None:
    import dataclasses

    from dormouse_core.errors import LoudError

    from dormouse_train.config import Config, DataConfig, ModelConfig, TrainConfig
    from dormouse_train.config_validate import validate
    from dormouse_train.train.resume import _RESUME_KEYS

    data_file = tmp_path / "c.bin"
    data_file.write_bytes(b"\0\0" * 128)
    model = ModelConfig(
        layers=2,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        d_ffn=128,
        vocab=257,
        seq_len=64,
        weight_qat="ternary_native",
        activation_store="bf16",
        vision=True,
        vision_dim=64,
        vision_patch=16,
        vision_image_size=64,
        vision_layers=0,
    )
    data = DataConfig(train=data_file, heldout=data_file, tokenizer=data_file)
    train = TrainConfig(
        tokens=1000,
        batch=1,
        lr=0.001,
        warmup=0.1,
        schedule="wsd",
        seed=1,
        out=tmp_path / "run",
        eval_batches=1,
        eval_every=10,
        ckpt_every=10,
        grad_clip=1.0,
        bytes_per_token=4.0,
        grad_checkpoint=False,
        optimizer="adamw",
        pack_docs=1,
    )
    validate(Config(model=model, data=data, train=train))
    assert model.vision_tokens == 16
    for key in (
        "vision",
        "vision_dim",
        "vision_patch",
        "vision_image_size",
        "vision_layers",
    ):
        assert ("model", key) in _RESUME_KEYS

    def bad(**overrides: object) -> None:
        with pytest.raises((ValueError, LoudError), match=r"vision|gqa"):
            validate(
                Config(
                    model=dataclasses.replace(model, **overrides),
                    data=data,
                    train=train,
                )
            )

    bad(vision_dim=0)
    bad(vision_patch=12)
    bad(vision_layers=-1)
    bad(attn_pattern=("kda", "kda"))
    bad(attn_pattern=("kda", "gqa"), kda_chunk=16, sleep_chunks=2)
    bad(ngram_ple=True)
