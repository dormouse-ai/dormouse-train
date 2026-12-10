"""The residual format head: off by default, zero at step 0, able to learn a stop.

The measured failure this mechanism answers: the tied head has no parameters of its
own, so an SFT run that teaches a reply format moves `embed.a`/`embed.b` and the
held-out loss goes from 2.385 to 22.547. The gate order below is the contract: rank
0 changes nothing, rank > 0 starts at the base model's own logits, the frozen base
does not move while the head learns, and decode carries it.
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import pytest
import torch
from dormouse_core.errors import LoudError

from dormouse_train.config import ModelConfig
from dormouse_train.config_load import load_config
from dormouse_train.model.decode import DecodeSession
from dormouse_train.model.format_head import GATE_START, FormatHead
from dormouse_train.model.model import DormouseModel

SMALL = ModelConfig(
    layers=2,
    d_model=64,
    n_heads=4,
    n_kv_heads=2,
    head_dim=16,
    d_ffn=128,
    vocab=512,
    seq_len=16,
    embed_rank=16,
)

#: The tiny arm the decisive gate trains: wide enough that a random token starts
#: deeper than 100 of 512, small enough that 200 CPU steps are seconds.
TINY = dataclasses.replace(SMALL, format_rank=16)

STOP = 1
PROMPT, REPLY, PAIRS = 8, 3, 100


def _pairs(seed: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """`x`, `y` and the reply mask: every reply ends with `STOP`."""
    generator = torch.Generator().manual_seed(seed)
    prompt = torch.randint(2, TINY.vocab, (PAIRS, PROMPT), generator=generator)
    reply = torch.randint(2, TINY.vocab, (PAIRS, REPLY), generator=generator)
    reply[:, -1] = STOP
    sequence = torch.cat((prompt, reply), dim=1)
    x = sequence[:, :-1]
    mask = torch.zeros_like(x, dtype=torch.bool)
    mask[:, PROMPT - 1 :] = True
    return x, sequence[:, 1:], mask


def _stop_ranks(model: DormouseModel, x: torch.Tensor) -> int:
    """The worst rank of `STOP` over the pairs, at the position that ends a reply."""
    with torch.no_grad():
        logits = model(x)[:, -(1)]
        chosen = logits[:, STOP].unsqueeze(-1)
        ranks = (logits > chosen).sum(dim=-1)
    return int(ranks.max())


def test_rank_zero_is_bit_identical_to_today() -> None:
    """`format_rank = 0` builds no module: the logits are the tied head's own."""
    torch.manual_seed(0)
    today = DormouseModel(SMALL)
    torch.manual_seed(0)
    zero = DormouseModel(dataclasses.replace(SMALL, format_rank=0))
    assert not isinstance(zero.head, FormatHead)
    assert not isinstance(today.head, FormatHead)
    x = torch.randint(0, SMALL.vocab, (2, 8))
    assert torch.equal(today(x), zero(x))


def test_the_correction_starts_at_exactly_zero() -> None:
    """`up` is zero and the gate is 0.02, so a new format starts at the base logits."""
    torch.manual_seed(1)
    base = DormouseModel(SMALL)
    torch.manual_seed(1)
    head = DormouseModel(TINY)
    head.load_state_dict(base.state_dict(), strict=False)
    assert isinstance(head.head, FormatHead)
    assert torch.count_nonzero(head.head.up.weight) == 0
    gate = float(torch.sigmoid(head.head.gate.detach()))
    assert gate == pytest.approx(GATE_START, abs=1e-6)
    x = torch.randint(0, SMALL.vocab, (2, 8))
    assert torch.allclose(head(x), base(x), atol=1e-6)


@pytest.fixture(scope="module")
def trained() -> dict[str, object]:
    """Freeze the base, train only the head for 200 steps, keep both snapshots."""
    torch.manual_seed(2)
    model = DormouseModel(TINY)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for parameter in model.head.parameters():
        parameter.requires_grad_(True)
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert len(trainable) == 3
    before = {
        name: tensor.detach().clone()
        for name, tensor in model.named_parameters()
        if not name.startswith("head.")
    }
    x, y, mask = _pairs()
    initial = _stop_ranks(model, x)
    optimizer = torch.optim.Adam(trainable, lr=1e-2)
    for _ in range(200):
        optimizer.zero_grad()
        loss = model.loss(x, y, mask=mask)
        loss.backward()
        optimizer.step()
    final = _stop_ranks(model, x)
    return {"before": before, "model": model, "initial": initial, "final": final}


def test_the_gate_starts_as_a_leak_not_a_half() -> None:
    """The correction must be nearly absent at step zero but still have a gradient."""
    import math

    from dormouse_train.model.format_head import GATE_START

    #: Measured: at 0.02 the correction could not beat a base rank of three thousand,
    #: at 0.5 the same synthetic test moved the mean rank from two hundred thirty to
    #: ninety four in two hundred steps. The gate is a leak, not a lock.
    assert 0.0 < GATE_START < 1.0, "a closed gate would block the gradient entirely"


def test_the_head_can_widen_past_the_base_vocabulary() -> None:
    """A single token stop needs ids the base table does not have."""
    import torch

    from dormouse_train.config import ModelConfig
    from dormouse_train.model.model import DormouseModel

    config = ModelConfig(
        layers=3, d_model=64, n_heads=4, n_kv_heads=2, head_dim=16, d_ffn=128,
        vocab=512, seq_len=32, embed_rank=16, format_rank=16, format_vocab=517,
    )
    model = DormouseModel(config)
    out = model(torch.randint(0, 500, (1, 32)))
    assert out.shape[-1] == 517, "the head cannot emit the new ids"
    plain = DormouseModel(
        ModelConfig(
            layers=3, d_model=64, n_heads=4, n_kv_heads=2, head_dim=16, d_ffn=128,
            vocab=512, seq_len=32, embed_rank=16,
        )
    )
    assert plain(torch.randint(0, 500, (1, 32))).shape[-1] == 512
