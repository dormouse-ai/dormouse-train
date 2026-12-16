"""Loop+prelude+AttnRes arms: init identity, gate, message block, counters, QAT.

The load-bearing claims are the Inkling ones made checkable: at init the
gated message is blocked exactly (gamma == 0), so a P3 attnres model IS its
P1 attnres twin bitwise, and the gate still receives gradient through the
nonzero bottleneck. CE decrease is deliberately not asserted at unit scale.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from dormouse_core.counters import Counters

from dormouse_train.config import Config, DataConfig, ModelConfig, TrainConfig
from dormouse_train.config_validate import validate
from dormouse_train.model import DormouseModel
from dormouse_train.model.loops import AttnResLoop

BASE = dict(
    layers=15,
    d_model=64,
    n_heads=4,
    n_kv_heads=2,
    head_dim=16,
    d_ffn=256,
    vocab=512,
    seq_len=32,
    kda_chunk=16,
    loop_start_frac=4 / 15,
    loop_end_frac=12 / 15,
    attn_pattern=("kda", "kda", "gqa"),
)


def attnres_cfg(passes: int = 3, **overrides: object) -> ModelConfig:
    """The 15-layer prelude(0-3)/loop(4-11)/coda(12-14) partition, small width."""
    fields = {**BASE, "loop_passes": passes, "attnres": True, **overrides}
    return ModelConfig(**fields)  # type: ignore[arg-type]


def batch(seed: int = 5) -> tuple[torch.Tensor, torch.Tensor]:
    """One fixed token window and its targets."""
    gen = torch.Generator().manual_seed(seed)
    x = torch.randint(0, 512, (1, 32), generator=gen)
    y = torch.randint(0, 512, (1, 32), generator=gen)
    return x, y


def test_block_run_parts_sums_to_run_bitwise() -> None:
    """The tap is a pure observation: run_parts writes recompose run() exactly."""
    torch.manual_seed(0)
    model = DormouseModel(attnres_cfg(passes=1))
    block = model.blocks[4]
    x = torch.randn(1, 32, 64)
    plain, _ = block.run(x)
    attn_out, mlp_out, _ = block.run_parts(x)
    assert torch.equal(plain, (x + attn_out) + mlp_out)


def test_init_identity_p3_equals_p1_twin_bitwise() -> None:
    """gamma=0 at init: P3 forward IS the P1 attnres twin, twin loop_fwd=0."""
    torch.manual_seed(7)
    model = DormouseModel(attnres_cfg(passes=3))
    twin = DormouseModel(attnres_cfg(passes=1))
    twin.load_state_dict(model.state_dict())
    x, _ = batch()
    counters = Counters()
    with torch.no_grad():
        looped = model(x)
        single = twin(x, counters)
    assert torch.equal(looped, single)
    assert counters.counts.get("loop_fwd", 0) == 0


def test_gate_init_gamma_zero_kappa_one_and_gradients_flow() -> None:
    """F=G=0 blocks the message exactly, yet G (then P) receive gradient."""
    torch.manual_seed(0)
    loop = AttnResLoop(16, loop_layers=2, coda_layers=1)
    x = torch.randn(2, 5, 16)
    message_in = torch.randn(2, 5, 16)
    counters = Counters()
    out, gamma = loop.gated_input(0, 0, x, [message_in], x, counters)
    assert gamma is not None and torch.equal(gamma, torch.zeros_like(gamma))
    assert torch.equal(out, x)  # kappa == 1 wherever x != 0, gamma == 0 everywhere
    assert counters.counts["attnres_msg"] == 1

    model = DormouseModel(attnres_cfg(passes=3))
    assert model.attnres_loop is not None
    x_tokens, y_tokens = batch()
    loss = model.loss(x_tokens, y_tokens)
    loss.backward()
    # First step: F and G gradients are nonzero through the nonzero z.
    assert float(model.attnres_loop.gate_G.grad.abs().max()) > 0.0  # type: ignore[union-attr]
    assert float(model.attnres_loop.gate_F.grad.abs().max()) > 0.0  # type: ignore[union-attr]
    # One plain SGD nudge so F/G leave zero; then P's gradient can wake.
    with torch.no_grad():
        for param in model.attnres_loop.parameters():
            if param.grad is not None:
                param -= 0.1 * param.grad
    for param in model.parameters():
        param.grad = None
    loss = model.loss(x_tokens, y_tokens)
    loss.backward()
    assert float(model.attnres_loop.gate_P.grad.abs().max()) > 0.0


def test_message_blocked_identity_and_open_gate_moves_output() -> None:
    """Zeroing F/G at pass>=2 reproduces the twin; a live gate changes the output."""
    torch.manual_seed(7)
    model = DormouseModel(attnres_cfg(passes=3))
    x, _ = batch()
    twin = DormouseModel(attnres_cfg(passes=1))
    twin.load_state_dict(model.state_dict())
    with torch.no_grad():
        model.attnres_loop.gate_G.normal_(std=0.5)  # type: ignore[union-attr]
        model.attnres_loop.gate_F.normal_(std=0.5)  # type: ignore[union-attr]
        opened = model(x)
        single = twin(x)
        assert not torch.equal(opened, single)
        closed = DormouseModel(attnres_cfg(passes=3))
        weights = model.state_dict()
        weights = dict(weights)
        for key in list(weights):
            if key.endswith(("gate_G", "gate_F")):
                weights[key] = torch.zeros_like(weights[key])
        closed.load_state_dict(weights)
        assert torch.equal(closed(x), single)


def test_per_pass_ce_counters_aux_and_weights() -> None:
    """Earlier-pass CEs are scored, counted, weighted 0.5 in _aux; loss is normalised.

    The training value is sum(w*CE)/sum(w) over all passes, final included.
    At init the pass CEs equal the final CE, so it is exactly that CE; the
    old plain sum reported 2.0x it at P3 (1.0 + 0.5 + 0.5).
    """
    torch.manual_seed(7)
    model = DormouseModel(attnres_cfg(passes=3))
    model.train()
    x, y = batch()
    counters = Counters()
    loss = model.loss(x, y, counters=counters)
    assert torch.isfinite(loss)
    assert counters.counts["attnres_pass_ce_1"] == 1
    assert counters.counts["attnres_pass_ce_2"] == 1
    assert counters.counts["loop_fwd"] == 2
    assert counters.counts["attnres_msg"] == 32  # 8 loop layers x 2 sublayers x 2 passes
    # Materialised zero, not a missing key read back as 0 by Counter.
    assert "scan_carry" in counters.counts
    assert counters.counts["scan_carry"] == 0
    assert len(model._pass_ce) == 2
    aux_weights = [weight for _, weight in model._aux]
    assert aux_weights == [0.5, 0.5]
    pass_ces = [float(value) for value in model._pass_ce]
    model.eval()
    final_ce = float(model.loss(x, y).detach())
    assert pass_ces == pytest.approx([final_ce, final_ce], abs=1e-6)
    assert float(loss.detach()) == pytest.approx(final_ce, abs=1e-5)  # old: 2.0 * final_ce

    # Uneven custom weights, gate opened so the pass CEs actually differ.
    # Old plain sum: final + 0.25*C1 + 0.75*C2; normalised: that sum / 2.0
    # with the final CE's 1.0 weight in both numerator and denominator.
    weighted = DormouseModel(attnres_cfg(passes=3, loop_pass_ce_weights=("0.25", "0.75", "1.0")))
    weighted.load_state_dict(model.state_dict())
    with torch.no_grad():
        weighted.attnres_loop.gate_G.normal_(std=0.5)  # type: ignore[union-attr]
        weighted.attnres_loop.gate_F.normal_(std=0.5)  # type: ignore[union-attr]
    weighted.train()
    weighted_loss = weighted.loss(x, y)
    assert [w for _, w in weighted._aux] == [0.25, 0.75]
    weighted_pass_ces = [float(value) for value in weighted._pass_ce]
    assert weighted_pass_ces[0] != pytest.approx(weighted_pass_ces[1], abs=1e-4)
    weighted.eval()
    weighted_final = float(weighted.loss(x, y).detach())
    expected = (0.25 * weighted_pass_ces[0] + 0.75 * weighted_pass_ces[1] + weighted_final) / 2.0
    assert float(weighted_loss.detach()) == pytest.approx(expected, abs=1e-5)


def test_qat_exclusion_attnres_params_never_ternarised() -> None:
    """Ternarisation swaps block Linears only; the raw attnres tensors stay plain."""
    torch.manual_seed(7)
    model = DormouseModel(attnres_cfg(passes=3, weight_qat="ternary_native"))
    swapped = [
        type(module).__name__
        for module in model.blocks.modules()
        if type(module).__name__ == "NativeTernaryLinear"
    ]
    assert swapped, "the ternary build must actually ternarise the block body"
    assert model.attnres_loop is not None
    assert [type(module) for module in model.attnres_loop.modules()] == [AttnResLoop]
    for name, param in model.named_parameters():
        if name.startswith("attnres_loop."):
            assert type(param) is torch.nn.Parameter


def test_attnres_refuses_loop_scan() -> None:
    """Validation refuses attnres+loop_scan before any step can run."""
    fields = {
        **BASE,
        "vocab": 257,
        "loop_passes": 2,
        "loop_scan": True,
        "attnres": True,
        "activation_store": "bf16",
        "weight_qat": "ternary_native",
    }
    config = Config(
        model=ModelConfig(**fields),  # type: ignore[arg-type]
        data=DataConfig(
            train=Path("train.bin"), heldout=Path("held.bin"), tokenizer=Path("tok.json")
        ),
        train=TrainConfig(
            tokens=8192,
            batch=1,
            lr=1e-4,
            warmup=0.0,
            schedule="constant",
            seed=7,
            out=Path("runs/test_scan_refusal"),
            eval_batches=1,
            eval_every=1,
            ckpt_every=10,
            grad_clip=1.0,
            bytes_per_token=3.0,
            grad_checkpoint=False,
        ),
    )
    with pytest.raises(ValueError, match="attnres refuses loop_scan"):
        validate(config)


def test_attnres_p1_without_anchor_validates(tmp_path: Path) -> None:
    """AttnRes at loop_passes=1 with loop_anchor off (the a2 shape) validates."""
    fields = {
        **BASE,
        "vocab": 257,
        "loop_passes": 1,
        "attnres": True,
        "activation_store": "bf16",
        "weight_qat": "ternary_native",
    }
    for name in ("train.bin", "held.bin", "tok.json"):
        (tmp_path / name).touch()
    config = Config(
        model=ModelConfig(**fields),  # type: ignore[arg-type]
        data=DataConfig(
            train=tmp_path / "train.bin",
            heldout=tmp_path / "held.bin",
            tokenizer=tmp_path / "tok.json",
        ),
        train=TrainConfig(
            tokens=8192,
            batch=1,
            lr=1e-4,
            warmup=0.0,
            schedule="constant",
            seed=7,
            out=Path("runs/test_attnres_p1"),
            eval_batches=1,
            eval_every=1,
            ckpt_every=10,
            grad_clip=1.0,
            bytes_per_token=3.0,
            grad_checkpoint=False,
        ),
    )
    validate(config)
    assert not config.model.loop_anchor


def test_anchor_arm_init_identity_holds() -> None:
    """Anchor framing is inside the gamma=0 block: P3 anchored IS its P1 twin."""
    torch.manual_seed(7)
    model = DormouseModel(attnres_cfg(passes=3, loop_anchor=True))
    twin = DormouseModel(attnres_cfg(passes=1, loop_anchor=True))
    twin.load_state_dict(model.state_dict())
    x, _ = batch()
    with torch.no_grad():
        assert torch.equal(model(x), twin(x))
    assert model.attnres_loop is not None
    assert model.attnres_loop.anchor_down is not None
    assert float(model.attnres_loop.gate_G.detach().abs().max()) == 0.0
