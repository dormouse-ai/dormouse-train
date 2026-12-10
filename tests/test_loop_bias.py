"""The loop-gate exposure A/B: the flag, the per-arm config, the gate measurement."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from types import ModuleType

import pytest
import torch

from dormouse_train.config import Config, DataConfig, ModelConfig, TrainConfig
from dormouse_train.model import DormouseModel

#: Four layers keep the middle window at blocks 1..2, and 32 tokens train fast on CPU.
SMALL = dict(
    layers=4,
    d_model=64,
    n_heads=4,
    n_kv_heads=2,
    head_dim=16,
    d_ffn=256,
    vocab=512,
    seq_len=32,
    loop_passes=2,
)


def load_tool() -> ModuleType:
    """Import `tools/loop_bias_ab.py` without packaging it."""
    path = Path(__file__).resolve().parent.parent / "tools" / "loop_bias_ab.py"
    spec = importlib.util.spec_from_file_location("loop_bias_ab", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tiny_config(out: Path) -> Config:
    """A config with the loop on and no files behind it."""
    return Config(
        model=ModelConfig(**SMALL),  # type: ignore[arg-type]
        data=DataConfig(
            train=Path("train.bin"),
            heldout=Path("heldout.bin"),
            tokenizer=Path("t"),
            dtype="uint16",
        ),
        train=TrainConfig(
            tokens=1000,
            batch=1,
            lr=1e-3,
            warmup=0.0,
            schedule="wsd",
            seed=7,
            out=out,
            eval_batches=1,
            eval_every=100,
            ckpt_every=100,
            grad_clip=1.0,
            bytes_per_token=4.0,
            grad_checkpoint=False,
            cuda_graph=False,
            pack_docs=1,
        ),
    )


def test_cli_defaults_and_the_bias_flag() -> None:
    module = load_tool()
    args = module.parse_args([])
    assert (args.steps, args.batch) == (2000, 1)
    assert module.parse_biases(args.biases) == [-2.2, 0.1, 0.5, 0.8]
    assert module.parse_biases("0.8,-2.2") == [0.8, -2.2]


def test_variant_moves_only_the_gate_end(tmp_path: Path) -> None:
    module = load_tool()
    base = tiny_config(tmp_path / "base")
    variant = module.variant_config(base, bias=0.5, seed=17, steps=2000, out=tmp_path)
    assert variant.model.loop_bias_end == 0.5
    assert variant.model.loop_bias_start == base.model.loop_bias_start
    assert variant.train.seed == 17
    assert variant.train.out == tmp_path / "bias+0.50" / "s17"
    assert base.model.loop_bias_end == 2.2


class Heldout:
    """A stand-in for `TokenBin` over one fixed window."""

    def __init__(self) -> None:
        self.tokens = torch.randint(0, 512, (1, 33))

    def batch(
        self, index: int, batch: int, seq_len: int, seed: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Ignore the window index: every batch is the same deterministic row."""
        del index, seed
        x = self.tokens[:, :seq_len].expand(batch, -1)
        y = self.tokens[:, 1 : seq_len + 1].expand(batch, -1)
        return x, y


def test_gate_mean_reads_the_score_at_the_current_exposure() -> None:
    """Zero gate weights mean the score is `sigmoid(exposure)` for every token."""
    module = load_tool()
    model = DormouseModel(ModelConfig(**SMALL))  # type: ignore[arg-type]
    model.loop_gates.set_exposure(0.5)
    loss, gate = module.heldout_gate(
        model,
        Heldout(),
        batches=2,
        batch=1,
        seq_len=32,
        seed=7,
        device=torch.device("cpu"),
    )
    assert math.isfinite(loss) and loss > 0.0
    assert gate == pytest.approx(1.0 / (1.0 + math.exp(-0.5)), rel=1e-6)
