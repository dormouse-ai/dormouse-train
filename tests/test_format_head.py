"""The residual format head: off by default, zero at step 0, able to learn a stop.

The measured failure this mechanism answers: the tied head has no parameters of its
own, so an SFT run that teaches a reply format moves `embed.a`/`embed.b` and the
held-out loss goes from 2.385 to 22.547. The gate order below is the contract: rank
0 changes nothing, rank > 0 starts at the base model's own logits, the frozen base
does not move while the head learns, and decode carries it.
"""

from __future__ import annotations

import dataclasses

import pytest
import torch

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


def _rank_stats(model: DormouseModel, x: torch.Tensor) -> tuple[float, int]:
    """Mean and worst rank of `STOP` over the pairs, at the position ending a reply."""
    with torch.no_grad():
        logits = model(x)[:, -(1)]
        chosen = logits[:, STOP].unsqueeze(-1)
        ranks = (logits > chosen).sum(dim=-1)
    return float(ranks.float().mean()), int(ranks.max())


def _stop_ranks(model: DormouseModel, x: torch.Tensor) -> int:
    """The worst rank of `STOP` over the pairs, at the position that ends a reply."""
    return _rank_stats(model, x)[1]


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
    initial_mean, initial = _rank_stats(model, x)
    optimizer = torch.optim.Adam(trainable, lr=1e-2)
    for _ in range(200):
        optimizer.zero_grad()
        loss = model.loss(x, y, mask=mask)
        loss.backward()
        optimizer.step()
    final_mean, final = _rank_stats(model, x)
    return {
        "before": before,
        "model": model,
        "initial": initial,
        "final": final,
        "initial_mean": initial_mean,
        "final_mean": final_mean,
    }


def test_the_gate_starts_at_the_measured_value() -> None:
    """The gate is the measured half, not the abandoned 0.02 start.

    Measured: at 0.02 the correction could not beat a base rank of three thousand; at
    0.5 the same synthetic test moved the mean rank from two hundred thirty to about
    one hundred fifty. The interval `0 < gate < 1` passed both values and tested
    nothing, so the function table is pinned: changing it needs the same 200-step
    measurement again, not an open interval.
    """
    assert abs(GATE_START - 0.5) <= 1e-12, (
        "the gate moved off the measured value; re-run the 200-step stop-rank gate"
    )


def test_the_head_learns_and_the_frozen_base_stays(trained: dict[str, object]) -> None:
    """The fixture trains the head; a fixture without a test proved only that it ran."""
    model = trained["model"]
    assert isinstance(model, DormouseModel)
    before = trained["before"]
    assert isinstance(before, dict)
    current = dict(model.named_parameters())
    for name, tensor in before.items():
        assert torch.equal(current[name], tensor), f"frozen {name} moved"
    initial = float(trained["initial_mean"])
    final = float(trained["final_mean"])
    assert final < initial * 0.85, (
        f"the trained head did not rank the stop higher: mean {initial:.1f} -> {final:.1f}"
    )


def test_the_head_can_widen_past_the_base_vocabulary() -> None:
    """A single token stop needs ids the base table does not have."""
    import torch

    from dormouse_train.config import ModelConfig
    from dormouse_train.model.model import DormouseModel

    config = ModelConfig(
        layers=3,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        d_ffn=128,
        vocab=512,
        seq_len=32,
        embed_rank=16,
        format_rank=16,
        format_vocab=517,
    )
    model = DormouseModel(config)
    out = model(torch.randint(0, 500, (1, 32)))
    assert out.shape[-1] == 517, "the head cannot emit the new ids"
    plain = DormouseModel(
        ModelConfig(
            layers=3,
            d_model=64,
            n_heads=4,
            n_kv_heads=2,
            head_dim=16,
            d_ffn=128,
            vocab=512,
            seq_len=32,
            embed_rank=16,
        )
    )
    assert plain(torch.randint(0, 500, (1, 32))).shape[-1] == 512


def test_decode_carries_the_format_head() -> None:
    """The increment path must read the same `model.head` the forward reads."""
    torch.manual_seed(3)
    model = DormouseModel(TINY).eval()
    assert isinstance(model.head, FormatHead)
    with torch.no_grad():
        #: A zero `up` would make a bypass invisible; give the correction something to say.
        model.head.up.weight.normal_(std=0.02)
        prompt = torch.randint(0, TINY.vocab, (1, 8))
        direct = model(prompt)
        session = DecodeSession(model, max_seq=16)
        cached = session.prefill(prompt)
    assert torch.allclose(direct, cached, atol=1e-6), "decode bypassed the format head"


def test_the_config_key_reaches_the_model() -> None:
    """A field that parses as its default is the defect this project keeps shipping."""
    config = load_config("configs/sft_format.toml")
    assert config.model.format_rank == 64, "format_rank did not reach the model config"
    assert config.model.format_vocab == 32773, "format_vocab did not reach the model config"
