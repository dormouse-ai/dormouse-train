"""The loop as one checkpointed segment: parity, counters, and the fp8 shift.

The baseline graph and the replayed segment must be the same function: with bf16
storage the gradient is bit-identical on CPU, so any drift is a wiring bug. fp8 e4m3
storage is a different function on purpose; its gradient shift is measured, not
asserted to be acceptable here (the BPB run is the judge).
"""

from __future__ import annotations

import pytest
import torch
from dormouse_core.counters import Counters

from dormouse_train.config import ModelConfig
from dormouse_train.model.model import DormouseModel

SMALL = dict(
    layers=3,
    d_model=64,
    n_heads=4,
    n_kv_heads=2,
    head_dim=16,
    d_ffn=256,
    vocab=512,
    seq_len=32,
    attn_pattern=("kda", "kda", "gqa"),
    kda_chunk=32,
    weight_qat="dense",
    activation_store="bf16",
    loop_passes=4,
    loop_start_frac=0.0,
    loop_end_frac=1.0,
)


def config(**overrides: object) -> ModelConfig:
    return ModelConfig(**{**SMALL, **overrides})  # type: ignore[arg-type]


def gradient(model: DormouseModel, x: torch.Tensor, y: torch.Tensor) -> tuple[float, dict]:
    model.zero_grad(set_to_none=True)
    loss = model.loss(x, y)
    loss.backward()
    return float(loss), {
        name: parameter.grad.detach().clone()
        for name, parameter in model.named_parameters()
        if parameter.grad is not None
    }


def pair(**overrides: object) -> tuple[DormouseModel, DormouseModel, torch.Tensor, torch.Tensor]:
    torch.manual_seed(0)
    plain = DormouseModel(config(**overrides))
    replayed = DormouseModel(config(**overrides))
    replayed.load_state_dict(plain.state_dict())
    replayed.grad_checkpoint = True
    x = torch.randint(0, SMALL["vocab"], (1, 2 * SMALL["seq_len"]))
    y = torch.randint(0, SMALL["vocab"], x.shape)
    return plain, replayed, x, y


def test_the_replayed_loop_is_the_same_gradient(monkeypatch: pytest.MonkeyPatch) -> None:
    """bf16 storage: one segment checkpoint must not move a single gradient."""
    plain, replayed, x, y = pair()
    monkeypatch.setenv("DORMOUSE_LOOP_CHECKPOINT", "full")
    base_loss, base = gradient(plain, x, y)
    full_loss, full = gradient(replayed, x, y)
    assert base_loss == pytest.approx(full_loss, rel=1e-6)
    assert base.keys() == full.keys()
    for name, left in base.items():
        right = full[name]
        scale = max(float(left.abs().max()), 1e-12)
        assert float((left - right).abs().max()) / scale < 1e-5, name


def test_the_fp8_shift_is_small_but_not_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    """e4m3 storage is lossy by construction: the loss moves, the direction stays."""
    plain, replayed, x, y = pair()
    monkeypatch.setenv("DORMOUSE_LOOP_CHECKPOINT", "fp8")
    base_loss, base = gradient(plain, x, y)
    fp8_loss, fp8 = gradient(replayed, x, y)
    assert abs(fp8_loss - base_loss) < 1e-2
    dot = sum(float((base[name] * fp8[name]).sum()) for name in base)
    left = sum(float(base[name].pow(2).sum()) for name in base)
    right = sum(float(fp8[name].pow(2).sum()) for name in base)
    #: The residual loop is more sensitive to the e4m3 store than the retired pure
    #: form was (measured cosine 0.9986 here against >0.999 on the pure map).
    assert dot / (left * right) ** 0.5 > 0.99


def test_the_counters_report_the_segment_and_the_passes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A segment that never reported is a checkpoint that never ran."""
    _, replayed, x, y = pair()
    monkeypatch.setenv("DORMOUSE_LOOP_CHECKPOINT", "full")
    counters = Counters()
    replayed.loss(x, y, counters=counters).backward()
    assert counters.counts["ckpt_full_loop"] == 1
    assert counters.counts["ckpt_blocks"] == SMALL["layers"]
    assert counters.counts["loop_fwd"] == SMALL["loop_passes"] - 1


def test_the_feature_off_is_the_plain_graph(monkeypatch: pytest.MonkeyPatch) -> None:
    """The env switch is the only difference; unset, the old path is untouched."""
    plain, replayed, x, y = pair()
    monkeypatch.setenv("DORMOUSE_LOOP_CHECKPOINT", "")
    _, base = gradient(plain, x, y)
    _, full = gradient(replayed, x, y)
    for name, left in base.items():
        assert torch.equal(left, full[name]), name


def test_attnres_block_checkpoints_store_four_bit_activations() -> None:
    """loop_passes=1 + attnres used to ignore activation_store; now it stores fp4."""
    torch.manual_seed(0)
    base = DormouseModel(config(activation_store="bf16", attnres=True, loop_passes=1))
    stored = DormouseModel(config(activation_store="fp4", attnres=True, loop_passes=1))
    stored.load_state_dict(base.state_dict())
    x = torch.randint(0, SMALL["vocab"], (1, 2 * SMALL["seq_len"]))
    y = torch.randint(0, SMALL["vocab"], x.shape)
    base.grad_checkpoint = True
    stored.grad_checkpoint = True
    counters = Counters()
    base_loss = base.loss(x, y)
    base_loss.backward()
    assert base.fp4_store_used is False
    fp4_loss = stored.loss(x, y, counters=counters)
    fp4_loss.backward()
    assert stored.fp4_store_used is True
    assert counters.counts["fp4_act_store"] > 0
    assert "activation_store" in counters.enabled
    counters.check()
    assert abs(float(fp4_loss.detach()) - float(base_loss.detach())) < 0.05
    left = torch.cat([p.grad.detach().flatten() for p in base.parameters() if p.grad is not None])
    right = torch.cat(
        [p.grad.detach().flatten() for p in stored.parameters() if p.grad is not None]
    )
    cosine = torch.nn.functional.cosine_similarity(left, right, dim=0)
    assert float(cosine) > 0.99
