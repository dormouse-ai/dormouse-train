"""Failing evidence for the anomaly audit. Run with pytest; every test is expected to fail."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from dormouse_train.config import ModelConfig
from dormouse_train.data.sft import SFTBin
from dormouse_train.eval.bpb import bpb, heldout_bytes_per_token
from dormouse_train.eval.sft import sft_heldout_loss
from dormouse_train.model.model import DormouseModel
from dormouse_train.model.slots import SlotMemory
from dormouse_train.train.gradclip import PerParamClip


def _slot() -> SlotMemory:
    return SlotMemory(
        16,
        8,
        slot_bits=4,
        d_slot=4,
        key_dim=2,
        scheme="two_level",
        n_attr=2,
        attr_base=0,
        marker=1,
    )


def test_a_written_slot_survives_state_dict_round_trip() -> None:
    """The table is the memory; a checkpoint that drops it drops every written fact."""
    a = _slot()
    values = torch.arange(8, dtype=torch.float32).reshape(2, 4) / 8
    a.write_keys(torch.tensor([0, 1]), torch.tensor([0, 1]), values, token_ids=torch.tensor([3, 4]))
    state = a.state_dict()
    assert not any(name.startswith("keys") or name.startswith("codes") for name in state), (
        "the slot table is not in the state dict at all"
    )
    b = _slot()
    b.load_state_dict(state)
    x = torch.tensor([[0, 0, 1, 2], [1, 1, 1, 2]])
    _, hit, token = b.lookup(x, embed=None)  # type: ignore[arg-type]
    assert hit[:, 2].all(), "the two written facts were lost by the state-dict round trip"
    assert token[:, 2].tolist() == [3, 4]


def test_the_per_parameter_clip_recovers_from_a_zero_first_gradient() -> None:
    """A zero reference makes ceiling zero, so the parameter never learns again."""
    p = nn.Parameter(torch.zeros(8))
    clip = PerParamClip([p], multiple=4.0, decay=0.99)
    p.grad = torch.zeros(8)
    clip()
    p.grad = torch.ones(8)
    clip()
    assert p.grad.abs().max() > 0.0, "a zero first gradient wedged the cap at zero forever"


def test_the_fp4_forward_scale_is_not_zero_below_the_e4m3_floor() -> None:
    """The kernel quantises with `max(scale, 2^-9)` but stores `scale` unfloored."""
    floor = 0.001953125
    for amax in (0.005, 0.01):
        step = amax / 6.0
        stored = float(torch.tensor(step).to(torch.float8_e4m3fn))
        quantiser = max(stored, floor)
        levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
        x = torch.linspace(-amax, amax, 65)
        v = x / quantiser
        a = v.abs()
        idx = (a >= 0.25).long()
        for bound in (0.75, 1.25, 1.75, 2.5, 3.5, 5.0):
            idx += (a >= bound).long()
        code = torch.sign(v) * levels[idx]
        decoded = code * stored
        assert decoded.abs().max() > 0.5 * amax, (
            f"amax={amax}: stored e4m3 scale is {stored}, so the GEMM multiplies the "
            f"whole row by zero (decoded max {float(decoded.abs().max())})"
        )


def test_sft_bpb_divides_assistant_nats_by_assistant_bytes(tmp_path: Path) -> None:
    """The journal's SFT BPB uses bytes per stream token, the loss is per assistant token."""
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(
        str(Path(__file__).resolve().parents[2] / "app" / "tokenizer32k.json")
    )
    text = ("<|user|>" + "x" * 400 + "<|end|><|assistant|>Hi there.<|end|>") * 20
    ids = np.asarray(tok.encode(text).ids, dtype=np.uint16)
    stream = tmp_path / "heldout.bin"
    stream.write_bytes(ids.tobytes())
    bpt = len(text.encode()) / len(ids)
    stream.with_suffix(".bin.json").write_text(f'{{"bytes_per_token": {bpt}}}')
    sb = SFTBin.from_tokenizer(
        stream, Path(__file__).resolve().parents[2] / "app" / "tokenizer32k.json"
    )
    model = DormouseModel(
        ModelConfig(
            layers=1,
            d_model=16,
            n_heads=2,
            n_kv_heads=1,
            head_dim=8,
            d_ffn=32,
            vocab=32773,
            seq_len=32,
        )
    )
    loss = sft_heldout_loss(model, sb, batches=1, batch=2, seq_len=32, seed=0)
    reported = bpb(loss, heldout_bytes_per_token(stream, bpt))
    _x, y, mask = sb.eval_batch(0, 2, 32)
    supervised = y[mask.bool()]
    sup_bytes = sum(len(tok.decode([int(i)]).encode()) for i in supervised)
    correct = loss / math.log(2.0) / (sup_bytes / supervised.numel())
    assert reported == pytest.approx(correct, rel=1e-6)
