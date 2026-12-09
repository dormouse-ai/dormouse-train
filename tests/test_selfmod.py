"""The structural transforms: every allowed move rebuilds a loadable model.

The loop's verdict is only as honest as the transform: a state dict that loads into a
different tree would be a silent shape change. These tests pin the six moves, the
parent-state immutability that makes a revert bit-identical, and the checkpoint's
structure record.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import torch

from dormouse_train.config import Config, DataConfig, ModelConfig, TrainConfig
from dormouse_train.model.model import DormouseModel
from dormouse_train.train.checkpoint import load, save
from dormouse_train.train.selfmod import Proposal, digest, make_candidate, shape_of

TINY = ModelConfig(
    layers=2,
    d_model=16,
    n_heads=2,
    n_kv_heads=1,
    head_dim=8,
    d_ffn=32,
    vocab=64,
    seq_len=8,
    loop_passes=2,
    loop_start_frac=0.0,
    loop_end_frac=1.0,
    loop_no_skip=True,
    loop_form="pure",
    loop_pure_norm=True,
    loop_spectral=0.9,
    attn_pattern=("kda", "gqa"),
    c_lat=8,
    kda_chunk=8,
)


def tiny_config(tmp_path: Path) -> Config:
    train = tmp_path / "train.bin"
    train.write_bytes(b"\0" * 64)
    heldout = tmp_path / "heldout.bin"
    heldout.write_bytes(b"\0" * 64)
    return Config(
        model=TINY,
        data=DataConfig(
            train=train,
            heldout=heldout,
            tokenizer=tmp_path / "tokenizer.json",
            dtype="uint16",
        ),
        train=TrainConfig(
            tokens=256,
            batch=1,
            lr=1e-3,
            warmup=0.0,
            schedule="wsd",
            seed=7,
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


def base_state(config: Config) -> dict[str, torch.Tensor]:
    return {
        name: value.detach().clone()
        for name, value in DormouseModel(config.model).state_dict().items()
    }


def test_every_allowed_move_rebuilds(tmp_path: Path) -> None:
    config = tiny_config(tmp_path)
    state = base_state(config)
    before = digest(state)
    moves = [
        Proposal("add_block", {"source": 0, "insert": 1}),
        Proposal("remove_block", {"block": 1}),
        Proposal("passes", {"delta": 1}),
        Proposal("spectral", {"target": 0.8}),
        Proposal("swap_attn", {"block": 1}),
        Proposal("width", {"block": 8}),
    ]
    shapes = []
    for proposal in moves:
        transform = make_candidate(config, state, proposal, seed=11)
        # `make_candidate` already strict-loads; assert the visible shape moved.
        shapes.append(shape_of(transform.config))
        assert digest(state) == before, f"{proposal.kind} mutated the parent state"
    assert shapes[0]["layers"] == 3
    assert shapes[1]["layers"] == 1
    assert shapes[2]["loop_passes"] == 3
    assert shapes[3]["loop_spectral"] == 0.8
    assert shapes[4]["attn_pattern"] == ["kda", "kda"]
    assert shapes[5]["d_model"] == 24


def test_width_does_not_expand_the_packed_conv(tmp_path: Path) -> None:
    """KDA's packed conv is 32 wide at d=16; it must stay 32 when the residual grows."""
    config = tiny_config(tmp_path)
    state = base_state(config)
    transform = make_candidate(config, state, Proposal("width", {"block": 8}), seed=3)
    model = DormouseModel(transform.config.model)
    model.load_state_dict(transform.state, strict=True)
    conv = model.blocks[0].attn.conv
    assert tuple(conv.weight.shape) == (32, 1, 4)
    assert model.blocks[0].norm1.weight.shape == (24,)


def test_structure_survives_a_checkpoint(tmp_path: Path) -> None:
    config = tiny_config(tmp_path)
    model = DormouseModel(config.model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    structure = {"kind": "selfmod", "shape": shape_of(config), "mutations": []}
    path = tmp_path / "ckpt.pt"
    save(
        path,
        model=model,
        optimizer=optimizer,
        step=0,
        config=config,
        structure=structure,
    )
    loaded = load(path)
    assert loaded.structure == structure
    assert loaded.config["model"]["layers"] == TINY.layers
    assert asdict(config)["model"]["attn_pattern"] == TINY.attn_pattern
