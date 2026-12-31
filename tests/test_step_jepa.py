"""StepJEPA auxiliary objective: default-off isolation and the loss itself.

The isolation test is the load-bearing one: with the weight at its shipped
default the run must be the old run (no head built, no counter, same
logits), and with the weight on, the control and the arm must still start
from bit-identical shared weights, so an A/B compares the objective and
nothing else. The training test pins the three ways this head can be inert
without anyone noticing: a loss that is not finite, latents collapsed to a
constant, and a predictor no gradient reaches.
"""

from __future__ import annotations

import dataclasses
import math

import pytest
import torch
from dormouse_core.counters import Counters

from dormouse_train.config import ModelConfig
from dormouse_train.model.model import DormouseModel

BASE = ModelConfig(
    layers=1,
    d_model=32,
    n_heads=4,
    n_kv_heads=2,
    head_dim=8,
    d_ffn=64,
    vocab=64,
    seq_len=16,
)


def _batch(seed: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Two rows, each with two supervised runs (two assistant turns)."""
    gen = torch.Generator().manual_seed(seed)
    x = torch.randint(0, 64, (2, 16), generator=gen)
    y = torch.randint(0, 64, (2, 16), generator=gen)
    mask = torch.zeros(2, 16, dtype=torch.float32)
    mask[:, 2:6] = 1.0
    mask[:, 9:14] = 1.0
    return x, y, mask


def _model(weight: float, seed: int = 0) -> DormouseModel:
    torch.manual_seed(seed)
    config = dataclasses.replace(BASE, step_jepa_weight=weight)
    return DormouseModel(config)


def test_weight_zero_builds_no_head_and_leaves_logits_and_counters_untouched() -> None:
    x, y, mask = _batch()
    control = _model(0.0)
    arm = _model(1.0)
    assert control.step_jepa is None
    assert arm.step_jepa is not None
    control.eval()
    arm.eval()
    with torch.no_grad():
        assert torch.equal(control(x), arm(x))
    counters = Counters()
    control.train()
    control.loss(x, y, mask=mask, counters=counters)
    assert counters.counts.get("step_jepa_loss", 0) == 0
    assert control.last_step_jepa_loss is None


def test_jepa_loss_is_finite_decreases_and_trains_all_three_parts() -> None:
    x, y, mask = _batch()
    model = _model(1.0)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    counters = Counters()
    losses: list[float] = []
    for _ in range(20):
        opt.zero_grad()
        loss = model.loss(x, y, mask=mask, counters=counters)
        assert torch.isfinite(loss)
        assert model.last_step_jepa_loss is not None
        losses.append(model.last_step_jepa_loss)
        loss.backward()
        opt.step()
    first = sum(losses[:5]) / 5
    last = sum(losses[-5:]) / 5
    assert last < first, f"JEPA loss did not fall over 20 steps: {losses}"
    assert counters.counts.get("step_jepa_loss", 0) >= 2 * 20
    assert model.last_step_jepa_pairs == 2
    assert model.step_jepa is not None
    assert model.step_jepa.last_latent_std > 0.05
    grads = [
        param.grad for param in model.step_jepa.predictor.parameters() if param.grad is not None
    ]
    assert grads
    grad_norm = math.sqrt(sum(float((grad**2).sum()) for grad in grads))
    assert grad_norm > 0.0


def test_single_turn_rows_score_no_pairs() -> None:
    x, y, mask = _batch()
    mask[:] = 0.0
    mask[:, 4:12] = 1.0
    model = _model(1.0)
    model.train()
    counters = Counters()
    model.loss(x, y, mask=mask, counters=counters)
    assert model.last_step_jepa_loss is None
    assert model.last_step_jepa_pairs == 0
    assert counters.counts.get("step_jepa_loss", 0) == 0


def test_toml_weight_reaches_the_model_config() -> None:
    """The loader must pass the key through.

    The dataclass default is 0.0, so a loader that forgets the field turns a
    `step_jepa_weight = 1.0` arm into a silent control: the head is never
    built, the counter is never enabled, and nothing anywhere reports it.
    Only the journal's `step_jepa_weight: null` gave it away.
    """
    from pathlib import Path

    from dormouse_train.config_load import load_config

    root = Path(__file__).resolve().parents[1]
    arm = load_config(root / "configs" / "step_jepa_b_arm.toml")
    control = load_config(root / "configs" / "step_jepa_a_control.toml")
    shipped = load_config(root / "configs" / "sft_posttrain_full.toml")
    b2 = load_config(root / "configs" / "step_jepa_b2_arm.toml")
    assert arm.model.step_jepa_weight == 1.0
    assert control.model.step_jepa_weight == 0.0
    assert shipped.model.step_jepa_weight == 0.0
    assert b2.model.step_jepa_weight == 1.0
    assert b2.model.step_jepa_var_weight == 0.01
    assert b2.model.step_jepa_cov_weight == 0.02
    assert shipped.model.step_jepa_var_weight == 0.01
    assert shipped.model.step_jepa_cov_weight == 0.02
    carm = load_config(root / "configs" / "step_jepa_c_arm.toml")
    assert carm.model.step_jepa_weight == 1.0
    assert carm.model.step_jepa_contrast_weight == 0.1
    assert b2.model.step_jepa_contrast_weight == 0.0
    assert shipped.model.step_jepa_contrast_weight == 0.0


def test_latent_vectors_are_unit_variance_per_slot() -> None:
    """Encoder and predictor outputs sit on the unit sphere per slot vector.

    The fix iteration: without per-vector normalisation the variance hinge's
    unit-std target was unreachable (batch std ~0.2) and the hinge was ~94% of
    the loss. `Tensor.std` is unbiased, so exact LayerNorm reads sqrt(64/63).
    """
    model = _model(1.0)
    assert model.step_jepa is not None
    pooled = torch.randn(16, BASE.d_model)
    with torch.no_grad():
        z = model.step_jepa.encode(pooled)
        pred = model.step_jepa.predict(z)
    for name, vec in (("encode", z), ("predict", pred)):
        std = vec.std(dim=-1)
        assert torch.all((std - 1.0).abs() < 0.05), f"{name} per-vector std off: {std}"
        assert vec.mean(dim=-1).abs().max() < 0.05, f"{name} per-vector mean off"


def test_anti_collapse_share_is_a_quarter_at_init() -> None:
    """Weighted variance+covariance <= 25% of the total JEPA loss at init.

    Arm B ran with weights (1.0, 0.2) and measured MSE 0.051 / var 0.899: the
    anti-collapse part was the objective. The shipped fix weights keep it a
    regulariser; the raw parts are exposed so this ratio is checkable.

    Measured at head level on aligned segments (one shared direction plus
    noise — the regime a trained backbone's turn latents are in: real step-0
    decomposition was MSE 0.069 / var 0.934 / cov 0.002). A tiny random model
    sits in the opposite regime (independent directions, covariance estimator
    explodes at 2 pairs), so it cannot pin this ratio.
    """
    from dormouse_train.model.step_jepa import StepJepaHead

    torch.manual_seed(0)
    head = StepJepaHead(BASE.d_model, var_weight=0.01, cov_weight=0.02).train()
    batch, width, dim = 8, 16, BASE.d_model
    base = torch.randn(1, 1, dim)
    hidden = base.repeat(batch, width, 1) + 0.2 * torch.randn(batch, width, dim)
    hidden[:, 9:14] += 0.3 * torch.randn(1, 1, dim)
    mask = torch.zeros(batch, width)
    mask[:, 2:6] = 1.0
    mask[:, 9:14] = 1.0
    piece, pairs = head.segment_loss(hidden, mask)
    assert piece is not None and pairs == batch
    assert head.last_parts is not None
    mse, var, cov, nce = head.last_parts
    anti = head.var_weight * var + head.cov_weight * cov
    total = mse + anti + head.contrast_weight * nce
    assert total > 0.0
    assert anti / total <= 0.25, (
        f"anti-collapse share {anti / total:.3f} (mse={mse}, var={var}, cov={cov})"
    )
    assert abs(float(piece) - total) < 1e-5


def _aligned_hidden(seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Segments sharing one direction plus noise: the trained-backbone regime."""
    torch.manual_seed(seed)
    batch, width, dim = 8, 16, BASE.d_model
    base = torch.randn(1, 1, dim)
    hidden = base.repeat(batch, width, 1) + 0.2 * torch.randn(batch, width, dim)
    hidden[:, 9:14] += 0.3 * torch.randn(1, 1, dim)
    mask = torch.zeros(batch, width)
    mask[:, 2:6] = 1.0
    mask[:, 9:14] = 1.0
    return hidden, mask


def test_random_predictor_is_not_identity_at_init() -> None:
    """Iteration C: at init the predictor must score worse than predicting \"same\".

    Arms B/B2 zero-initialised the output layer, so the predictor was exactly
    the identity at step 0 and consecutive-latent MSE was already ~0.05 — the
    measured collapse to 0.002 in B2. With the output layer small-random
    (std 0.05, the synthetic package arm's init), prediction error at init
    must exceed the identity baseline on the same latents: there is something
    to learn, and every predictor layer gets gradient from step 0.
    """
    from dormouse_train.model.step_jepa import StepJepaHead, _unit

    torch.manual_seed(0)
    head = StepJepaHead(BASE.d_model, var_weight=0.01, cov_weight=0.02).train()
    hidden, _mask = _aligned_hidden()
    with torch.no_grad():
        prevs, targets = [], []
        for row in range(hidden.shape[0]):
            pooled = torch.stack([hidden[row, 2:6].mean(dim=0), hidden[row, 9:14].mean(dim=0)])
            z = head.encode(pooled)
            prevs.append(z[:-1])
            targets.append(z[1:])
        prev, target = torch.cat(prevs), torch.cat(targets)
        identity_mse = float((_unit(prev) - target).pow(2).mean())
        predictor_mse = float((head.predict(prev) - target).pow(2).mean())
    assert predictor_mse > identity_mse, (
        f"random predictor MSE {predictor_mse:.4f} <= identity MSE {identity_mse:.4f}: "
        "the predictor is still effectively identity at init"
    )


def test_infonce_is_finite_and_decreases_over_20_steps() -> None:
    """The contrastive term must train, not merely exist.

    Same fixed tiny batch as the finite/decrease test, with the contrastive
    weight on: the raw InfoNCE part (temperature 0.2, in-batch negatives) is
    finite every step and falls over training, and the loss counter fires.
    60 steps, not 20: at 20 the first-step value (0.30, two pairs, luck of the
    draw) plus language-loss churn on a random-token batch swamp the trend;
    over 60 steps the first-5 mean 0.52 falls to a last-5 mean of 0.43.
    """
    x, y, mask = _batch()
    torch.manual_seed(0)
    config = dataclasses.replace(BASE, step_jepa_weight=1.0, step_jepa_contrast_weight=0.1)
    model = DormouseModel(config)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    counters = Counters()
    nces: list[float] = []
    for _ in range(60):
        opt.zero_grad()
        loss = model.loss(x, y, mask=mask, counters=counters)
        assert torch.isfinite(loss)
        assert model.last_step_jepa_parts is not None
        nce = model.last_step_jepa_parts[3]
        assert math.isfinite(nce)
        nces.append(nce)
        loss.backward()
        opt.step()
    first = sum(nces[:5]) / 5
    last = sum(nces[-5:]) / 5
    assert last < first, f"InfoNCE did not fall over 60 steps: {nces}"
    assert counters.counts.get("step_jepa_loss", 0) >= 2 * 20
    assert model.step_jepa is not None
    assert model.step_jepa.last_latent_std > 0.05


def test_refused_combinations_are_loud_at_build_time() -> None:
    from dormouse_core.errors import LoudError

    with pytest.raises(LoudError):
        _model(1.0, seed=0)  # control: builds
        bad = dataclasses.replace(BASE, step_jepa_weight=1.0, patch_size=4)
        torch.manual_seed(0)
        DormouseModel(bad)


def test_jepa_weight_refuses_at_load_when_the_loss_cannot_fire(tmp_path) -> None:
    """`step_jepa_weight > 0` on a path where `model_loss` never scores JEPA refuses at load.

    The loss gate needs an SFT mask, no cuda_graph capture and no scan pass
    slices; configured on anyway, the head was built, the counter never fired,
    and only `counters.check()` after the first step said so.
    """
    from test_config import write_config

    from dormouse_train.config_load import load_config

    def load(model: dict, train: dict | None = None, kind: str = "sft"):
        path = write_config(tmp_path, model=model, train=train)
        if kind != "sft":
            path.write_text(
                path.read_text().replace('kind = "sft"', f'kind = "{kind}"'), encoding="utf-8"
            )
        return load_config(path)

    #: The SFT control loads: the refusal is the dead path, not the weight.
    assert load({"step_jepa_weight": 1.0}).model.step_jepa_weight == 1.0
    with pytest.raises(ValueError, match=r"step_jepa_weight.*data\.kind"):
        load({"step_jepa_weight": 1.0}, kind="pretrain")
    with pytest.raises(ValueError, match=r"step_jepa_weight.*cuda_graph"):
        load({"step_jepa_weight": 1.0}, train={"cuda_graph": True})
    with pytest.raises(ValueError, match=r"step_jepa_weight.*loop_scan"):
        load({"step_jepa_weight": 1.0, "loop_scan": True})
