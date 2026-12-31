"""The replay rows are supervised: base text must reach the loss and the gradient.

A zero mask on the replay rows made the SFT mean ignore them, so `replay_fraction=0.1`
was a 10% smaller supervised batch and the base language never came back. These tests
pin the mask to the pretraining objective: every replay target is scored, the assistant
mask on the SFT rows is untouched, and the counters report the mass that was counted.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from dormouse_core.counters import Counters

from dormouse_train.config import ModelConfig
from dormouse_train.data.bin import TokenBin
from dormouse_train.data.replay import ReplayMix
from dormouse_train.data.sft import SFTBin
from dormouse_train.model.model import DormouseModel
from dormouse_train.train.step import train_step

#: The ids the shipped tokenizer assigns: end 4, user 6, assistant 7.
END, USER, ASSISTANT = 4, 6, 7

#: One prompt/answer pair, repeated: the same SFT stream every test starts from.
STREAM = [USER, 30, 31, ASSISTANT, 40, 41, END, USER, 50, ASSISTANT, 51, END]

SMALL = ModelConfig(
    layers=1,
    d_model=32,
    n_heads=4,
    n_kv_heads=2,
    head_dim=8,
    d_ffn=64,
    vocab=256,
    seq_len=8,
)


def write_ids(tmp_path: Path, ids: list[int], name: str) -> Path:
    """Write `ids` as a `uint16` stream, the on-disk format both bins read."""
    path = tmp_path / name
    np.asarray(ids, dtype=np.uint16).tofile(path)
    return path


def build(
    tmp_path: Path, replay_ids: list[int], fraction: float, *, label: str = "one", **kwargs
) -> ReplayMix:
    """A mix over one SFT stream and the given base text, at a fixed step and seed.

    `label` keeps two mixes in one test on two files: `tofile` truncates in place, and a
    second write to the same path would silently re-point the first memmap at it.
    """
    sft = SFTBin(
        write_ids(tmp_path, STREAM * 20, f"sft-{label}.bin"),
        assistant_ids=[ASSISTANT],
        end_ids=[END],
    )
    replay = TokenBin(write_ids(tmp_path, replay_ids, f"replay-{label}.bin"))
    return ReplayMix(sft, replay, fraction, **kwargs)


def test_replay_rows_are_supervised(tmp_path) -> None:
    """The replay row's mask is all ones: it is a plain next-token target."""
    mix = build(tmp_path, [20, 21, 22, 23] * 40, 0.5)
    _, _, mask = mix.batch_masked(step=0, batch_size=2, seq_len=8, seed=7)
    rows = mix.rows(step=0, batch_size=2, seed=7)
    #: A quota, not a coin: batch=2 at 0.5 always draws exactly one row.
    assert rows.size == 1
    assert mask[rows].eq(1).all()
    #: Nothing else changed: the SFT row keeps its assistant-only mask.
    assert (mask.sum(dim=1) > 0).all()


def test_the_sft_rows_keep_the_assistant_mask(tmp_path) -> None:
    """Only the replay rows change; prompts on the SFT rows stay unscored."""
    mix = build(tmp_path, [20, 21, 22, 23] * 40, 0.5)
    base_x, base_y, base_mask = mix.primary.batch_masked(0, 2, 8, 7)
    x, y, mask = mix.batch_masked(step=0, batch_size=2, seq_len=8, seed=7)
    rows = set(mix.rows(step=0, batch_size=2, seed=7).tolist())
    kept = [index for index in range(2) if index not in rows]
    assert kept
    assert torch.equal(x[kept], base_x[kept])
    assert torch.equal(y[kept], base_y[kept])
    assert torch.equal(mask[kept], base_mask[kept])


def test_replay_text_reaches_the_loss_and_the_gradient(tmp_path) -> None:
    """Swap the base text and the step must move: a zero mask makes both identical."""
    torch.manual_seed(0)
    model = DormouseModel(SMALL)
    snapshot = {name: value.detach().clone() for name, value in model.state_dict().items()}
    numbers = [20 + index % 40 for index in range(220)]
    low = build(tmp_path, numbers, 0.5, label="low")
    high = build(tmp_path, [200 - value for value in numbers], 0.5, label="high")

    def one(mix: ReplayMix) -> tuple[float, list[torch.Tensor]]:
        model.load_state_dict(snapshot)
        x, y, mask = mix.batch_masked(step=0, batch_size=2, seq_len=8, seed=7)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
        result = train_step(model, optimizer, x, y, clip=1.0, mask=mask)
        grads = [p.grad.detach().clone() for p in model.parameters() if p.grad is not None]
        return float(result.loss), grads

    loss_low, grads_low = one(low)
    loss_high, grads_high = one(high)
    assert loss_low != loss_high
    assert any(not torch.equal(a, b) for a, b in zip(grads_low, grads_high, strict=True))


def test_a_pure_replay_batch_is_the_plain_language_loss(tmp_path) -> None:
    """At fraction 1.0 the window IS the base stream: same CE as pretraining, nonzero grad."""
    torch.manual_seed(0)
    model = DormouseModel(SMALL)
    mix = build(tmp_path, [20 + index % 40 for index in range(220)], 1.0)
    x, y, mask = mix.batch_masked(step=0, batch_size=2, seq_len=8, seed=7)
    assert mask.eq(1).all()
    plain = model.loss(x, y)
    scored = model.loss(x, y, mask=mask)
    assert torch.allclose(plain.detach(), scored.detach())
    scored.backward()
    total = sum(
        float(parameter.grad.abs().sum())
        for parameter in model.parameters()
        if parameter.grad is not None
    )
    assert total > 0.0


def test_the_counters_see_the_replay_mass(tmp_path) -> None:
    """The counter proves the mask mass the loss divides by, not just that rows were drawn."""
    counters = Counters()
    mix = build(tmp_path, [20 + index % 40 for index in range(220)], 0.5, counters=counters)
    _, _, mask = mix.batch_masked(step=0, batch_size=2, seq_len=8, seed=7)
    rows = mix.rows(step=0, batch_size=2, seed=7)
    assert counters.counts["replay_rows"] == rows.size
    assert counters.counts["replay_loss_mass"] == int(mask[rows].sum())
    assert counters.counts["replay_loss_mass"] == rows.size * 8
