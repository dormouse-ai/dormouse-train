"""`dorm eval` must read held-out data through the loader the run was trained with."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from dormouse_core.errors import LoudError

from dormouse_train import cli
from dormouse_train.config import Config, DataConfig, ModelConfig, TrainConfig
from dormouse_train.config_load import load_config
from dormouse_train.model.model import DormouseModel
from dormouse_train.train.checkpoint import save

SMALL = ModelConfig(
    layers=1,
    d_model=16,
    n_heads=2,
    n_kv_heads=1,
    head_dim=8,
    d_ffn=32,
    vocab=64,
    seq_len=8,
)


def test_a_pretrain_config_reads_the_token_bin(tmp_path: Path) -> None:
    config = load_config(Path("configs/train_100m_loop2.toml"))
    heldout = tmp_path / "heldout.bin"
    heldout.write_bytes(b"\0" * 16)
    object.__setattr__(config.data, "heldout", heldout)
    assert type(cli.heldout_loader(config)).__name__ == "TokenBin"


def test_a_wrong_shape_checkpoint_names_the_file(tmp_path: Path) -> None:
    """A shape mismatch must say which checkpoint, not only which tensor."""
    config = Config(
        model=SMALL,
        data=DataConfig(
            train=tmp_path / "train.bin",
            heldout=tmp_path / "heldout.bin",
            tokenizer=tmp_path / "tokenizer.json",
            dtype="uint16",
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
            eval_every=10,
            ckpt_every=10,
            grad_clip=1.0,
            bytes_per_token=4.0,
            grad_checkpoint=False,
            cuda_graph=False,
            pack_docs=1,
        ),
    )
    model = DormouseModel(SMALL)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    path = save(tmp_path / "ckpt.pt", model=model, optimizer=optimizer, step=1, config=config)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    payload["model"]["embed.weight"] = torch.zeros(2, 3)
    torch.save(payload, path)

    with pytest.raises(LoudError, match=rf"checkpoint {path} does not fit"):
        cli._evaluate(config, path, torch.device("cpu"))


def test_an_sft_config_reads_the_mask_aware_bin(monkeypatch) -> None:
    config = load_config(Path("configs/train_100m_loop2.toml"))
    object.__setattr__(config.data, "kind", "sft")
    sentinel = object()
    calls: list[tuple[object, ...]] = []

    def fake(path, tokenizer, dtype):
        calls.append((path, tokenizer, dtype))
        return sentinel

    monkeypatch.setattr(cli.SFTBin, "from_tokenizer", staticmethod(fake))
    assert cli.heldout_loader(config) is sentinel
    assert calls and calls[0][0] == config.data.heldout
