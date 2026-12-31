"""Batch-16 speed regressions: config-driven grad-checkpoint skips (`unckpt_*`)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from dormouse_train.config import ModelConfig, expand_pattern
from dormouse_train.config_load import load_config


def test_unckpt_config_fields_load_and_validate(tmp_path: Path) -> None:
    """unckpt_mlp/unckpt_attn are config fields: all, indices, or kda/gqa kinds."""
    data = tmp_path / "c.bin"
    data.write_bytes(b"\0\0" * 64)
    text = (
        "[model]\n"
        "vocab = 257\nd_model = 64\nd_ffn = 128\nn_heads = 4\nhead_dim = 16\n"
        "n_kv_heads = 2\nlayers = 2\nseq_len = 64\nkda_chunk = 16\n"
        'attn_pattern = ["kda", "gqa"]\n'
        'unckpt_mlp = "all"\n'
        'unckpt_attn = "gqa"\n'
        f'\n[train]\nout = "{tmp_path / "run"}"\nlr = 0.001\nwarmup = 0.1\n'
        'schedule = "wsd"\nmin_lr_ratio = 0.1\ntokens = 1000\nbatch = 1\naccum = 1\nseed = 1\n'
        "grad_clip = 1.0\ngrad_checkpoint = false\ntorch_compile = false\ncuda_graph = false\n"
        "eval_batches = 2\nbytes_per_token = 4.0\nmax_file_mb = 100.0\n"
        'eval_every = 10\nckpt_every = 10\noptimizer = "adamw"\n'
        f'\n[data]\ndtype = "uint16"\nkind = "pretrain"\ntrain = "{data}"\n'
        f'heldout = "{data}"\ntokenizer = "{data}"\n'
    )
    path = tmp_path / "c.toml"
    path.write_text(text)
    config = load_config(path)
    assert config.model.unckpt_mlp == "all"
    assert config.model.unckpt_attn == "gqa"

    bad = path.read_text().replace('unckpt_attn = "gqa"', 'unckpt_attn = "bogus"')
    path.write_text(bad)
    with pytest.raises(ValueError, match="unckpt_attn"):
        load_config(path)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="KDA model needs CUDA")
def test_unckpt_selectors_cover_kinds_and_indices() -> None:
    """gqa resolves to the GQA layers only; indices resolve to exact layers."""
    kinds = expand_pattern(("kda", "kda", "gqa"), 6)
    assert kinds == ("kda", "kda", "gqa", "kda", "kda", "gqa")
    config = ModelConfig(
        layers=6,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        d_ffn=64,
        vocab=257,
        seq_len=16,
        attn_pattern=("kda", "kda", "gqa"),
        unckpt_attn="gqa",
        unckpt_mlp="all",
        activation_store="bf16",
        loop_passes=1,
        attnres=True,
    )
    from dormouse_train.model.model import DormouseModel

    model = DormouseModel(config, grad_checkpoint=True)
    assert [i for i in range(6) if model._unckpt_attn is not None and model._unckpt_attn(i)] == [
        2,
        5,
    ]
    assert all(model._unckpt_mlp(i) for i in range(6))  # type: ignore[misc]


def _tiny_attnres_config(**kwargs: object) -> ModelConfig:
    return ModelConfig(
        layers=2,
        d_model=32,
        n_heads=2,
        n_kv_heads=1,
        head_dim=16,
        d_ffn=64,
        vocab=257,
        seq_len=8,
        attn_pattern=("gqa",),
        weight_qat="ternary_native",
        lowbit_mode="off",
        activation_store="bf16",
        loop_passes=1,
        attnres=True,
        **kwargs,
    )


def test_unckpt_loss_and_grads_match_checkpointed_bitwise() -> None:
    """Skipping the attnres checkpoint keeps the same forward loss bitwise."""
    from dormouse_train.model.model import DormouseModel

    torch.manual_seed(3)
    base = DormouseModel(_tiny_attnres_config(), grad_checkpoint=True)
    other = DormouseModel(
        _tiny_attnres_config(unckpt_attn="gqa", unckpt_mlp="all"), grad_checkpoint=True
    )
    other.load_state_dict(base.state_dict())
    x = torch.randint(0, 257, (1, 8))
    y = torch.randint(0, 257, (1, 8))
    losses = []
    grads = []
    for model in (base, other):
        model.train()
        loss = model.loss(x, y)
        loss.backward()
        losses.append(loss.detach().clone())
        grads.append([p.grad.detach().clone() for p in model.parameters() if p.grad is not None])
    assert torch.equal(losses[0], losses[1])
    for want, have in zip(grads[0], grads[1], strict=True):
        assert torch.equal(want, have)
