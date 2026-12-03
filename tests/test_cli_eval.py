"""`dorm eval` must read held-out data through the loader the run was trained with."""

from __future__ import annotations

from pathlib import Path

from dormouse_train import cli
from dormouse_train.config_load import load_config


def test_a_pretrain_config_reads_the_token_bin() -> None:
    config = load_config(Path("configs/train_100m_loop2.toml"))
    assert type(cli.heldout_loader(config)).__name__ == "TokenBin"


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
