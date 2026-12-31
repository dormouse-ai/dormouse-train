"""Wave1b M1 fix tests: graph hbit counting, eightbit betas, clip/mask/shape guards.

CPU only, threads <= 2. Graph capture needs CUDA, so the capture-time
behaviour is pinned at the seams capture feeds: `_refuse` accepts hbit,
`_report_replay` credits the per-replay rotation constant measured at
capture (the `take_rotations` drain `_capture` runs), `set_lr` fills every
group tensor, and `step` refuses a wrong shape before any copy. The bnb
betas are pinned with a fake `bitsandbytes.optim` module in sys.modules --
no real wheel required. (AdamW8Bit's direct-construction default stays
BETAS: an existing coeff test pins that legacy default; the production
builder passes ADAMW_BETAS explicitly on both arms, which is the recipe
the unification covers.)
"""

from __future__ import annotations

import math
import sys
import types

import pytest
import torch
from dormouse_core.counters import Counters
from dormouse_core.errors import LoudError

from dormouse_train.config import ModelConfig
from dormouse_train.model import hbit
from dormouse_train.model.model import DormouseModel
from dormouse_train.optim.eightbit import AdamW8Bit, _bnb, build_8bit
from dormouse_train.optim.muon import ADAMW_BETAS
from dormouse_train.train.graph import FLOOR, GraphStep, _refuse
from dormouse_train.train.step import train_step

torch.set_num_threads(2)

SMALL = ModelConfig(
    layers=1,
    d_model=32,
    n_heads=4,
    n_kv_heads=2,
    head_dim=8,
    d_ffn=64,
    vocab=256,
    seq_len=16,
    attn_pattern=("gqa",),
)


def _model(config: ModelConfig = SMALL) -> DormouseModel:
    torch.manual_seed(0)
    return DormouseModel(config)


def _batch() -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.zeros(1, SMALL.seq_len, dtype=torch.long)
    return x, x.clone()


# ---------------------------------------------------------------- T1 / T8 masks


def test_all_zero_mask_is_refused() -> None:
    """T1: an all-zero step mask is a named LoudError, not a silent zero share."""
    model = _model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    x, y = _batch()
    mask = torch.zeros(1, SMALL.seq_len, dtype=torch.bool)
    with pytest.raises(LoudError, match="all-zero mask"):
        train_step(model, optimizer, x, y, clip=1.0, mask=mask)


def test_one_empty_micro_batch_is_refused_before_any_backward() -> None:
    """T8/F4: an empty micro is refused with its index, params untouched."""
    model = _model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    before = [p.detach().clone() for p in model.parameters()]
    x = torch.zeros(2, 1, SMALL.seq_len, dtype=torch.long)
    y = x.clone()
    mask = torch.zeros(2, 1, SMALL.seq_len, dtype=torch.bool)
    mask[0, 0, :4] = True  # micro 0 supervised, micro 1 empty (total > 0)
    with pytest.raises(LoudError, match=r"micro-batch 1.*empty mask"):
        train_step(model, optimizer, x, y, clip=1.0, mask=mask)
    for parameter, prior in zip(model.parameters(), before, strict=True):
        assert torch.equal(parameter.detach(), prior)


# ---------------------------------------------------------------- T7 / F3 clip


def test_nan_clip_is_refused_eager_and_graph_inf_still_means_none() -> None:
    model = _model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    x, y = _batch()
    with pytest.raises(LoudError, match="clip=nan is NaN"):
        train_step(model, optimizer, x, y, clip=math.nan)
    with pytest.raises(LoudError, match="scales every gradient to zero"):
        train_step(model, optimizer, x, y, clip=0.0)
    # clip=inf is the documented "none" and still steps.
    result = train_step(model, optimizer, x, y, clip=math.inf)
    assert float(result.loss) == float(result.loss)
    # Graph guard runs before the lr/device refusals (cheap validation first).
    with pytest.raises(LoudError, match="clip=nan is NaN"):
        GraphStep(
            model,
            optimizer,
            batch=1,
            seq_len=SMALL.seq_len,
            clip=math.nan,
            device=torch.device("cpu"),
        )


# ---------------------------------------------------------------- T2 / F1 hbit


def test_graph_does_not_refuse_the_hbit_arm() -> None:
    """F1 chose counting, not refusal: hbit_bits passes _refuse."""
    import dataclasses

    model = _model(dataclasses.replace(SMALL, hbit_bits=4))
    _refuse(model)  # no raise


def test_rotation_counter_drains() -> None:
    """The primitive _capture resets/reads: one forward, one counted rotation."""
    hbit.take_rotations()  # drain any prior state in this process
    wrapped = hbit.wrap(torch.nn.Linear(8, 8), bits=4)
    wrapped(torch.randn(2, 8))
    assert hbit.take_rotations() == 1
    assert hbit.take_rotations() == 0


def test_report_replay_counts_rotations_per_replay() -> None:
    """_report_replay credits the capture-measured constant like ste does."""
    graph = object.__new__(GraphStep)
    graph.tokens = 32
    graph.model = types.SimpleNamespace(  # type: ignore[attr-defined]
        keystore=None, grad_checkpoint=False, loop_passes=1
    )
    graph.ste_per_replay = 0
    graph.rotations_per_replay = 7
    graph.param_clip = None
    graph.body_only = False
    graph.codes_per_replay = 0
    graph._fp4_store = False
    graph.lowbit_per_replay = {}
    graph.lowbit_totals = {}
    counters = Counters()
    counters.enable("hbit", counter="hbit_act", why="test")
    graph._report_replay(counters)
    assert counters.snapshot()["hbit_act"] == 7
    counters.check()


# ---------------------------------------------------------------- T3 / F6 shape


def test_graph_step_refuses_a_broadcastable_wrong_shape() -> None:
    """F6: [1, seq] into a [2, seq] capture is refused, never broadcast-copied."""
    graph = object.__new__(GraphStep)
    graph.batch = 2
    graph.seq_len = SMALL.seq_len
    graph.host_x = torch.zeros(2, SMALL.seq_len, dtype=torch.int64)
    graph.host_y = torch.zeros(2, SMALL.seq_len, dtype=torch.int64)
    x = torch.full((1, SMALL.seq_len), 9, dtype=torch.int64)
    y = torch.full((2, SMALL.seq_len - 1), 9, dtype=torch.int64)
    with pytest.raises(LoudError, match=r"cuda_graph step got x shape \(1, 16\)"):
        graph.step(x, y, lr=1e-3)
    assert int(graph.host_x.sum()) == 0
    assert int(graph.host_y.sum()) == 0


# ---------------------------------------------------------------- T4 / F2 betas


def test_both_eightbit_arms_receive_adamw_betas(monkeypatch: pytest.MonkeyPatch) -> None:
    """F2 method: fake bnb module captures kwargs; builtin pinned by default+builder."""
    captured: dict[str, object] = {}

    class FakeAdamW8bit:
        def __init__(self, params: object, **kwargs: object) -> None:
            captured.update(kwargs)
            self.params = params

    fake_opt = types.ModuleType("bitsandbytes.optim")
    fake_opt.AdamW8bit = FakeAdamW8bit  # type: ignore[attr-defined]
    fake_pkg = types.ModuleType("bitsandbytes")
    monkeypatch.setitem(sys.modules, "bitsandbytes", fake_pkg)
    monkeypatch.setitem(sys.modules, "bitsandbytes.optim", fake_opt)

    param = torch.nn.Parameter(torch.zeros(4))
    assert _bnb([param], lr=1e-3) is not None
    assert captured["betas"] == ADAMW_BETAS == (0.9, 0.999)

    from dormouse_train.config_load import load_config

    config = load_config("configs/production.toml")
    model = DormouseModel(config.model)
    built = build_8bit(model, config)
    assert {group["betas"] for group in built.param_groups} == {ADAMW_BETAS}


# ---------------------------------------------------------------- F7 set_lr groups


def test_set_lr_fills_every_group_tensor() -> None:
    """F7: distinct per-group tensors all take the schedule (0 becomes FLOOR)."""
    graph = object.__new__(GraphStep)
    graph.body_only = False
    first, second = torch.tensor(0.0), torch.tensor(0.0)
    graph.lr_tensor = first
    graph.lr_tensors = [first, second]
    graph.set_lr(2e-3)
    assert float(first) == pytest.approx(2e-3)
    assert float(second) == pytest.approx(2e-3)
    graph.set_lr(0.0)
    assert float(first) == FLOOR
    assert float(second) == FLOOR


# ---------------------------------------------------------------- F8 body_only


def test_body_only_folds_a_scalar_tensor_lr_once_at_load() -> None:
    """F8: a resumed scalar tensor lr folds to float before capture, so replay stays sync-free."""
    model = _model()
    params = list(model.parameters())
    optimizer = AdamW8Bit([{"params": params, "lr": torch.tensor(1e-3)}])
    with pytest.raises(LoudError, match="needs a CUDA device"):
        GraphStep(
            model,
            optimizer,
            batch=1,
            seq_len=SMALL.seq_len,
            clip=1.0,
            device=torch.device("cpu"),
            body_only=True,
        )
    assert isinstance(optimizer.param_groups[0]["lr"], float)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(1e-3)


def test_body_only_refuses_a_non_8bit_optimizer_at_load() -> None:
    """F8: the late capture assert is now a load-time LoudError."""
    model = _model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    with pytest.raises(LoudError, match="body_only needs AdamW8Bit"):
        GraphStep(
            model,
            optimizer,
            batch=1,
            seq_len=SMALL.seq_len,
            clip=1.0,
            device=torch.device("cpu"),
            body_only=True,
        )


def test_body_only_refuses_a_non_scalar_tensor_lr_in_any_group() -> None:
    """F8: a non-scalar tensor lr has no float reading and is refused in any group."""
    model = _model()
    params = list(model.parameters())
    for first, second in [
        (1e-3, torch.tensor([1e-3, 2e-3])),
        (torch.tensor([1e-3, 2e-3]), 1e-3),
    ]:
        optimizer = AdamW8Bit(
            [{"params": params[:1], "lr": first}, {"params": params[1:], "lr": second}]
        )
        with pytest.raises(LoudError, match="body_only needs a scalar learning rate"):
            GraphStep(
                model,
                optimizer,
                batch=1,
                seq_len=SMALL.seq_len,
                clip=1.0,
                device=torch.device("cpu"),
                body_only=True,
            )
    # Scalar tensor lr folds in every group and stops at the CPU device check.
    for first, second in [
        (1e-3, torch.tensor(2e-3)),
        (torch.tensor(1e-3), 2e-3),
    ]:
        optimizer = AdamW8Bit(
            [{"params": params[:1], "lr": first}, {"params": params[1:], "lr": second}]
        )
        with pytest.raises(LoudError, match="needs a CUDA device"):
            GraphStep(
                model,
                optimizer,
                batch=1,
                seq_len=SMALL.seq_len,
                clip=1.0,
                device=torch.device("cpu"),
                body_only=True,
            )
        assert all(isinstance(group["lr"], float) for group in optimizer.param_groups)
    # All-float passes both body_only refusals and stops at the CPU device check.
    optimizer = AdamW8Bit([{"params": params[:1], "lr": 1e-3}, {"params": params[1:], "lr": 2e-3}])
    with pytest.raises(LoudError, match="needs a CUDA device"):
        GraphStep(
            model,
            optimizer,
            batch=1,
            seq_len=SMALL.seq_len,
            clip=1.0,
            device=torch.device("cpu"),
            body_only=True,
        )


def test_non_body_only_tensor_lr_path_is_unchanged() -> None:
    """F7: non-body_only still requires a tensor lr in every group (unchanged)."""
    model = _model()
    params = list(model.parameters())
    # All-tensor passes the lr validation and stops at the CUDA device check.
    optimizer = torch.optim.AdamW(
        [
            {"params": params[:1], "lr": torch.tensor(1e-3)},
            {"params": params[1:], "lr": torch.tensor(2e-3)},
        ],
        capturable=True,
    )
    with pytest.raises(LoudError, match="needs a CUDA device"):
        GraphStep(
            model,
            optimizer,
            batch=1,
            seq_len=SMALL.seq_len,
            clip=1.0,
            device=torch.device("cpu"),
        )
    # A float lr in any group is still refused by the per-group tensor rule.
    optimizer = torch.optim.AdamW(
        [
            {"params": params[:1], "lr": 1e-3},
            {"params": params[1:], "lr": torch.tensor(1e-3)},
        ],
        capturable=True,
    )
    with pytest.raises(LoudError, match="needs a tensor learning rate"):
        GraphStep(
            model,
            optimizer,
            batch=1,
            seq_len=SMALL.seq_len,
            clip=1.0,
            device=torch.device("cpu"),
        )
