"""Wiring tests for SurprisePatch inside DormouseModel (BYTE-PATCHER-SPEC Sec. 6.1)."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
import torch
from dormouse_core.counters import Counters

from dormouse_train.config import Config, DataConfig, ModelConfig, TrainConfig
from dormouse_train.config_validate import validate
from dormouse_train.data.bytes import ByteBin
from dormouse_train.model.byte_patch import target_T_at
from dormouse_train.model.model import DormouseModel
from dormouse_train.train.wiring import wire


def model_config(**overrides: object) -> ModelConfig:
    values: dict[str, object] = {
        "layers": 2,
        "d_model": 64,
        "n_heads": 4,
        "n_kv_heads": 2,
        "head_dim": 16,
        "d_ffn": 128,
        "vocab": 257,
        "seq_len": 64,
        "attn_pattern": ("gqa",),
        "kda_chunk": 16,
        "weight_qat": "none",
        "lowbit_mode": "off",
        "activation_store": "bf16",
        "byte_patcher": True,
        "patcher_target_T": 4.5,
        "patcher_start_T": 24.0,
        "patcher_max_patch_len": 16,
    }
    values.update(overrides)
    return ModelConfig(**values)  # type: ignore[arg-type]


def full_config(tmp_path: Path, **model_overrides: object) -> Config:
    train_file = tmp_path / "train.bytes"
    heldout_file = tmp_path / "heldout.bytes"
    train_file.write_bytes(bytes(range(256)) * 2)
    heldout_file.write_bytes(bytes(range(256)) * 2)
    tokenizer = tmp_path / "tok.json"
    tokenizer.write_text("{}", encoding="utf-8")
    return Config(
        model=model_config(**model_overrides),
        data=DataConfig(
            train=train_file,
            heldout=heldout_file,
            tokenizer=tokenizer,
            dtype="uint8",
        ),
        train=TrainConfig(
            tokens=64,
            batch=1,
            lr=1e-3,
            warmup=0.0,
            schedule="constant",
            seed=1,
            out=tmp_path / "run",
            eval_batches=1,
            eval_every=1,
            ckpt_every=1,
            grad_clip=1.0,
            bytes_per_token=4.5,
            grad_checkpoint=False,
            cuda_graph=False,
        ),
    )


def test_byte_model_loss_backward_and_every_patcher_counter() -> None:
    torch.manual_seed(0)
    config = full_config(Path("/tmp"), byte_patcher=True)
    model = DormouseModel(config.model)
    counters = Counters()
    #: Same wiring the trainer uses, minus the filesystem-bound run checks.
    for mechanism, counter in (
        ("patcher_enc_fwd", "patcher_enc_fwd"),
        ("patcher_enc_bwd", "patcher_enc_bwd"),
        ("patcher_boundary_fwd", "patcher_boundary_fwd"),
        ("patcher_boundary_bwd", "patcher_boundary_bwd"),
        ("patcher_decoder_fwd", "patcher_decoder_fwd"),
        ("patcher_decoder_bwd", "patcher_decoder_bwd"),
        ("patcher_trunk_fwd", "patcher_trunk_fwd"),
        ("patcher_trunk_bwd", "patcher_trunk_bwd"),
        ("patcher_bytes", "patched_bytes"),
        ("patcher_mean_T", "mean_T"),
    ):
        counters.enable(mechanism, counter=counter)
    assert wire(config, model, engine="AdamW", clip=None, device=torch.device("cpu"))
    ids = torch.randint(0, 256, (2, 64), generator=torch.Generator().manual_seed(7))
    model.set_patcher_target_T(4.5)
    loss = model.loss(ids, ids, counters=counters)
    assert torch.isfinite(loss)
    loss.backward()
    counters.check()
    for name in (
        "patcher_enc_fwd",
        "patcher_enc_bwd",
        "patcher_boundary_fwd",
        "patcher_boundary_bwd",
        "patcher_decoder_fwd",
        "patcher_decoder_bwd",
        "patcher_trunk_fwd",
        "patcher_trunk_bwd",
        "patched_bytes",
        "mean_T",
    ):
        assert counters.counts[name] > 0, name
    stats = model._last_patcher_stats
    assert stats is not None
    assert 0.85 * 4.5 <= float(stats["mean_T"]) <= 1.15 * 4.5
    assert int(stats["distinct_lengths"]) > 1
    assert 1 <= int(stats["min_len"]) <= int(stats["max_len"]) <= 16
    assert model.byte_patcher is not None
    assert model.byte_patcher.byte_embed.weight.grad is not None
    assert torch.count_nonzero(model.byte_patcher.byte_embed.weight.grad) > 0


def test_byte_model_eval_scores_only_real_bytes_and_reports_stats() -> None:
    torch.manual_seed(1)
    config = full_config(Path("/tmp"))
    model = DormouseModel(config.model)
    ids = torch.randint(0, 256, (1, 64), generator=torch.Generator().manual_seed(9))
    with torch.no_grad():
        nats, scored, stats = model.byte_eval_batch(ids, target_T=4.5)
    assert torch.isfinite(nats)
    assert int(scored) == ids.numel()
    assert float(stats["mean_T"]) > 0.0
    assert int(stats["bytes"]) == ids.numel()


def test_target_T_schedule_follows_spec_2_2() -> None:
    assert target_T_at(0, 1000, start_T=24.0, final_T=4.5) == 24.0
    mid = target_T_at(125, 1000, start_T=24.0, final_T=4.5)
    assert 4.5 < mid < 24.0
    assert target_T_at(500, 1000, start_T=24.0, final_T=4.5) == 4.5
    assert target_T_at(999, 1000, start_T=24.0, final_T=4.5) == 4.5
    assert target_T_at(10, 100, start_T=4.5, final_T=4.5) == 4.5


def test_byte_patcher_config_refusals(tmp_path: Path) -> None:
    product = {"weight_qat": "ternary_native", "lowbit_mode": "off"}
    config = full_config(tmp_path, **product)
    validate(config)
    with pytest.raises(ValueError, match="vocab=257"):
        validate(dataclasses.replace(config, model=model_config(vocab=32768, **product)))
    with pytest.raises(ValueError, match="uint8"):
        validate(dataclasses.replace(config, data=dataclasses.replace(config.data, dtype="uint16")))
    with pytest.raises(ValueError, match="cuda_graph"):
        validate(
            dataclasses.replace(config, train=dataclasses.replace(config.train, cuda_graph=True))
        )


def test_byte_bin_windows_are_deterministic_and_tile_eval(tmp_path: Path) -> None:
    path = tmp_path / "bytes.bin"
    path.write_bytes(bytes(range(64)))
    bin_file = ByteBin(path)
    x1, _ = bin_file.batch(3, 2, 8, 11)
    x2, _ = bin_file.batch(3, 2, 8, 11)
    assert torch.equal(x1, x2)
    assert x1.shape == (2, 8)
    assert int(x1.min()) >= 0 and int(x1.max()) < 64
    e0, _ = bin_file.eval_batch(0, 2, 8)
    e1, _ = bin_file.eval_batch(1, 2, 8)
    assert torch.equal(e0.reshape(-1), torch.arange(0, 16))
    assert torch.equal(e1.reshape(-1), torch.arange(16, 32))


def test_token_path_still_builds_embed_and_head() -> None:
    config = model_config(byte_patcher=False, vocab=257, patcher_max_patch_len=16)
    model = DormouseModel(config)
    assert model.byte_patcher is None
    assert model.embed is not None and model.head is not None
