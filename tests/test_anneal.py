"""The annealed width: the schedule's grammar, a straight-through read at every width,
the counter that proves which width ran, and the refusal of a run that never reaches
ternary.

The published anchors: four-bit-then-QAT beats from-scratch quantisation at every width
(arXiv:2502.02631), and post-training quantisation to ternary has capacity 0.000 against
QAT's 0.155 (arXiv:2609.32902). The anneal has to stay inside the low-bit widths the card
already computes in, so the schedule moves four -> three -> ternary.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest
import torch
from dormouse_core.errors import LoudError
from torch.nn import functional as F

from dormouse_train.config import Config, DataConfig, ModelConfig, TrainConfig
from dormouse_train.config_load import load_config
from dormouse_train.model import quant
from dormouse_train.model.quant import (
    NativeTernaryLinear,
    take_ste_backward,
    width_quantized,
)
from dormouse_train.train.schedule import bits_at, parse_bits_schedule
from dormouse_train.train.trainer import Trainer

TINY = ModelConfig(
    layers=2,
    d_model=32,
    n_heads=4,
    n_kv_heads=2,
    head_dim=8,
    d_ffn=64,
    vocab=256,
    seq_len=16,
    weight_qat="ternary_native",
    activation_store="bf16",
)


def codes(shadow: torch.Tensor) -> torch.Tensor:
    """The `{-1,0,+1}` code the ternary forward must read."""
    threshold = shadow.detach().abs().mean().clamp_min(1e-8)
    return (shadow.detach() / threshold).round().clamp(-1, 1)


# --------------------------------------------------------------- the schedule's grammar


def test_the_schedule_reads_four_then_three_then_ternary() -> None:
    schedule = parse_bits_schedule("4:0.8,3:0.9,2:1.0")
    assert schedule == ((4, 0.8), (3, 0.9), (2, 1.0))
    steps = (0, 239, 240, 269, 270, 299)
    assert [bits_at(schedule, step, 300) for step in steps] == [4, 4, 3, 3, 2, 2]


def test_a_width_that_does_not_fall_is_refused() -> None:
    with pytest.raises(ValueError, match="widths must fall"):
        parse_bits_schedule("4:0.8,4:0.9,2:1.0")
    with pytest.raises(ValueError, match="widths must fall"):
        parse_bits_schedule("3:0.8,4:0.9,2:1.0")


def test_a_schedule_that_does_not_end_at_ternary_is_refused() -> None:
    with pytest.raises(ValueError, match="not ternary"):
        parse_bits_schedule("4:0.9,3:1.0")


def test_a_ternary_tail_under_five_percent_is_refused() -> None:
    with pytest.raises(ValueError, match="ternary tail"):
        parse_bits_schedule("4:0.8,3:0.98,2:1.0")


def test_a_malformed_entry_is_refused() -> None:
    for bad in ("4-0.8,2:1.0", "4:0.9,2:1.5", "4:0.9,2:0.5", "5:0.9,2:1.0", "", "2:1.0"):
        with pytest.raises(ValueError, match="weight_bits_schedule"):
            parse_bits_schedule(bad)


def test_a_schedule_on_a_dense_model_is_refused(tmp_path: Path) -> None:
    model = {"weight_bits_schedule": '"4:0.8,3:0.9,2:1.0"'}
    with pytest.raises((ValueError, LoudError), match="needs weight_qat=ternary_native"):
        load_config(
            write_config(tmp_path, weight_qat="none", train={"research": True}, model=model)
        )


def test_a_schedule_with_a_factor_pair_is_refused(tmp_path: Path) -> None:
    model = {"weight_bits_schedule": '"4:0.8,3:0.9,2:1.0"'}
    with pytest.raises(LoudError, match="factor pair"):
        load_config(
            write_config(tmp_path, weight_qat="ternary_native", ffn_tsct_rank=16, model=model)
        )


def test_a_schedule_with_an_moe_factor_pair_is_refused(tmp_path: Path) -> None:
    """The schedule refusal keys on the config rank, not on the dense FFN: an MoE with a
    ranking builds the same unannealed factor pairs in every expert, shared included."""
    model = {
        "weight_bits_schedule": '"4:0.8,3:0.9,2:1.0"',
        "moe_experts": 4,
        "moe_topk": 2,
    }
    with pytest.raises(LoudError, match="factor pair"):
        load_config(
            write_config(tmp_path, weight_qat="ternary_native", ffn_tsct_rank=16, model=model)
        )
    #: The dense MoE control loads: the refusal targets the rank, not the routing.
    config = load_config(write_config(tmp_path, weight_qat="ternary_native", model=model))
    assert config.model.moe_experts == 4
    assert config.model.ffn_tsct_rank == 0


def test_a_schedule_with_cuda_graph_is_refused(tmp_path: Path) -> None:
    model = {"weight_bits_schedule": '"4:0.8,3:0.9,2:1.0"'}
    with pytest.raises(LoudError, match="cuda_graph"):
        load_config(
            write_config(
                tmp_path, weight_qat="ternary_native", model=model, train={"cuda_graph": True}
            )
        )


# ------------------------------------------------------------------- the width's read


def test_the_three_and_four_bit_reads_are_uniform_rows_with_ste() -> None:
    torch.manual_seed(0)
    shadow = torch.randn(8, 16, requires_grad=True)
    for bits in (3, 4):
        qmax = 2 ** (bits - 1) - 1
        step = shadow.detach().abs().mean(dim=1, keepdim=True) / qmax
        want = (shadow.detach() / step).round().clamp(-qmax, qmax) * step
        read = width_quantized(shadow, bits)
        assert torch.allclose(read, want, atol=1e-6)
        assert torch.unique((read.detach() / step).round()).abs().max() <= qmax
        take_ste_backward()
        read.sum().backward()
        assert torch.equal(shadow.grad, torch.ones_like(shadow))
        assert take_ste_backward() >= 1
        shadow.grad = None


def test_the_scheduled_forward_reads_the_width_it_is_given() -> None:
    torch.manual_seed(1)
    layer = NativeTernaryLinear(8, 4)
    x = torch.randn(3, 8)
    try:
        quant.set_width(4)
        assert torch.allclose(
            layer(x), F.linear(x, width_quantized(layer.weight.detach(), 4)), atol=1e-6
        )
        quant.set_width(3)
        assert torch.allclose(
            layer(x), F.linear(x, width_quantized(layer.weight.detach(), 3)), atol=1e-6
        )
        quant.set_width(2)
        assert torch.allclose(
            layer(x), F.linear(x, layer.scale.detach() * codes(layer.weight)), atol=1e-6
        )
    finally:
        quant.set_width(2)


def test_every_width_lends_the_shadow_a_full_gradient() -> None:
    """A width change that detaches the shadow would read as `scaled` in the journal."""
    torch.manual_seed(2)
    for bits in (2, 3, 4):
        quant.set_width(bits)
        try:
            layer = NativeTernaryLinear(8, 4)
            layer(torch.randn(3, 8)).sum().backward()
            assert layer.weight.grad is not None
            assert torch.count_nonzero(layer.weight.grad) == layer.weight.numel(), bits
        finally:
            quant.set_width(2)


# ------------------------------------------------------------------- the run's proof


def test_the_run_journals_each_width_and_counts_it(tmp_path: Path) -> None:
    config = tiny_config(tmp_path, schedule="4:0.5,3:0.75,2:1.0", steps=4)
    Trainer(config, steps=4, device="cpu").run()

    steps = [r for r in records(config) if r["kind"] == "step"]
    assert [r["weight_bits"] for r in steps] == [4, 4, 3, 2]
    counts = [r for r in records(config) if r["kind"] == "eval"][-1]["counters"]
    assert counts["weight_bits_4"] == 2  # type: ignore[index]
    assert counts["weight_bits_3"] == 1  # type: ignore[index]
    assert counts["weight_bits_2"] == 1  # type: ignore[index]


def test_a_run_too_short_for_the_tail_is_refused_before_step_zero(tmp_path: Path) -> None:
    config = tiny_config(tmp_path, schedule="4:0.8,3:0.9,2:1.0", steps=4)
    with pytest.raises(LoudError, match="never reaches ternary"):
        Trainer(config, steps=4, device="cpu").run()
    assert not (config.train.out / "run.jsonl").exists()


# --------------------------------------------------------------------------- fixtures


def tiny_config(tmp_path: Path, *, schedule: str, steps: int) -> Config:
    """A four-step ternary run whose schedule marks the width of every step."""
    data = tmp_path / "data"
    data.mkdir(exist_ok=True)
    train = data / "train.bin"
    (np.arange(4096, dtype=np.uint16) % TINY.vocab).tofile(train)
    heldout = data / "heldout.bin"
    (np.arange(1024, dtype=np.uint16) % TINY.vocab).tofile(heldout)
    return Config(
        model=dataclasses.replace(TINY, weight_bits_schedule=schedule),
        data=DataConfig(
            train=train,
            heldout=heldout,
            tokenizer=data / "tokenizer.json",
            dtype="uint16",
        ),
        train=TrainConfig(
            tokens=steps * 2 * TINY.seq_len,
            batch=2,
            lr=1e-3,
            warmup=0.0,
            schedule="wsd",
            seed=7,
            out=tmp_path / "run",
            eval_batches=1,
            eval_every=1,
            ckpt_every=1,
            grad_clip=1.0,
            bytes_per_token=4.0,
            grad_checkpoint=True,
            cuda_graph=False,
            pack_docs=1,
        ),
    )


def records(config: Config) -> list[dict[str, object]]:
    """Read the journal of one run."""
    from dormouse_core.journal import Journal

    return Journal.open(config.train.out / "run.jsonl").records


def write_config(
    tmp_path: Path,
    *,
    weight_qat: str | None = None,
    ffn_tsct_rank: int | None = None,
    model: dict[str, object] | None = None,
    train: dict[str, object] | None = None,
) -> Path:
    """Write a complete config whose data paths exist, for the loader's refusals."""
    train_path = tmp_path / "train.bin"
    heldout = tmp_path / "heldout.bin"
    tokenizer = tmp_path / "tokenizer.json"
    train_path.write_bytes(b"\0" * 16)
    heldout.write_bytes(b"\0" * 16)
    tokenizer.write_text("{}", encoding="utf-8")
    extra = ""
    if weight_qat is not None:
        extra += f'weight_qat = "{weight_qat}"\n'
    if ffn_tsct_rank is not None:
        extra += f"ffn_tsct_rank = {ffn_tsct_rank}\n"
    for key, value in (model or {}).items():
        extra += f"{key} = {value}\n"
    train_extra = ""
    for key, value in (train or {}).items():
        rendered = str(value).lower() if isinstance(value, bool) else value
        train_extra += f"{key} = {rendered}\n"
    config = tmp_path / "config.toml"
    config.write_text(
        f"""
[model]
layers = 2
d_model = 64
n_heads = 4
n_kv_heads = 2
head_dim = 16
d_ffn = 256
vocab = 32768
seq_len = 128
{extra}
[data]
train = "{train_path}"
heldout = "{heldout}"
tokenizer = "{tokenizer}"
dtype = "uint16"
kind = "sft"

[train]
tokens = 1_000_000
batch = 2
lr = 1e-3
warmup = 0.01
schedule = "wsd"
seed = 7
out = "runs/test"
eval_batches = 4
eval_every = 500
ckpt_every = 500
grad_clip = 1.0
bytes_per_token = 4.5
grad_checkpoint = false
{train_extra}
""",
        encoding="utf-8",
    )
    return config
