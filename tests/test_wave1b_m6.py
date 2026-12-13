"""Wave1b M6 LOW fixes: loaded-group wd default, partial AdamW state, flip tau/gamma
guards, NS polar edges, gradclip capture routing. Pins are exact outcomes, not
re-runs of the code under test (0.0 is eb34394's Flip setdefault; 0.2285 is the
measured NS undershoot factor for smax=1e-9 < NS_EPS)."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
import torch
from dormouse_core.errors import LoudError
from test_config_m8 import _valid_config
from torch import nn

from dormouse_train.config_validate import validate
from dormouse_train.optim.adana import ADana
from dormouse_train.optim.flip import FlipOpt
from dormouse_train.optim.muon import Muon, polar
from dormouse_train.train.gradclip import PerParamClip


def test_loaded_groups_missing_weight_decay_default_to_zero() -> None:
    muon_w = nn.Parameter(torch.randn(4, 4))
    muon_p = nn.Parameter(torch.randn(4))
    muon = Muon(
        [
            {"params": [muon_w], "use_muon": True, "lr": 0.01, "peak_lr": 0.01},
            {"params": [muon_p], "use_muon": False, "lr": 0.01, "peak_lr": 0.01},
        ]
    )
    flip_p = nn.Parameter(torch.randn(4))
    flip = FlipOpt([{"params": [flip_p]}], lr=1e-3)
    for group in (*muon.param_groups, *flip.param_groups):
        del group["weight_decay"]  # what a hand-truncated load_state_dict leaves behind
    muon_w.grad = torch.randn(4, 4)
    muon_p.grad = torch.randn(4)
    flip_p.grad = torch.randn(4)
    muon.step()
    flip.step()
    assert muon.param_groups[0]["weight_decay"] == 0.0
    assert muon.param_groups[1]["weight_decay"] == 0.0
    assert flip.param_groups[0]["weight_decay"] == 0.0


def test_empty_adamw_state_inits_fresh_but_partial_state_raises() -> None:
    fresh_w = nn.Parameter(torch.zeros(4))
    fresh = ADana([fresh_w], lr=1e-3, total_steps=40)
    fresh_w.grad = torch.ones(4)
    fresh.step()
    state = fresh.state[fresh_w]
    assert state["step"] == 1 and "exp_avg" in state and "exp_avg_sq" in state

    partial_w = nn.Parameter(torch.zeros(4))
    partial = ADana([partial_w], lr=1e-3, total_steps=40)
    partial.state[partial_w] = {"step": 5}
    partial_w.grad = torch.ones(4)
    with pytest.raises(KeyError, match="exp_avg"):
        partial.step()

    muon_w = nn.Parameter(torch.zeros(4))
    muon = Muon([{"params": [muon_w], "use_muon": False, "lr": 0.01, "peak_lr": 0.01}])
    muon.state[muon_w] = {"step": 5}
    muon_w.grad = torch.ones(4)
    with pytest.raises(KeyError, match="exp_avg"):
        muon.step()


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 0.0, -1.0])
def test_config_refuses_non_finite_or_non_positive_flip_tau(tmp_path: Path, bad: float) -> None:
    base = _valid_config(tmp_path)
    with pytest.raises(ValueError, match="flip_tau"):
        validate(dataclasses.replace(base, train=dataclasses.replace(base.train, flip_tau=bad)))


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 0.0, -1.0])
def test_flipopt_rejects_bad_tau_at_construction(bad: float) -> None:
    with pytest.raises(LoudError, match="flip_tau"):
        FlipOpt([{"params": [nn.Parameter(torch.zeros(4))], "flip": True, "flip_tau": bad}])


@pytest.mark.parametrize("bad", [-0.5, 1.0, 1.5, float("nan"), float("inf")])
def test_flipopt_rejects_gamma_outside_0_1(bad: float) -> None:
    # evidence = gamma*e + (1-gamma)*g: gamma=1 freezes, >1 flips the new-grad sign, <0 oscillates.
    with pytest.raises(LoudError, match="flip_gamma"):
        FlipOpt([{"params": [nn.Parameter(torch.zeros(4))], "flip": True, "flip_gamma": bad}])


@pytest.mark.parametrize("steps", [0, -1])
def test_polar_refuses_steps_below_one(steps: int) -> None:
    with pytest.raises(LoudError, match="runs no iteration"):
        polar(torch.eye(4), steps=steps)


def test_polar_undershoots_when_smax_below_ns_eps() -> None:
    tiny = torch.zeros(4, 4)
    tiny[0, 0] = 1e-9  # smax < NS_EPS: clamp undershoots, NS stops partway (pinned)
    factor = float(torch.linalg.matrix_norm(polar(tiny), 2))
    assert factor == pytest.approx(0.2285, abs=5e-3)
    assert factor < 0.5


def test_capture_is_routed_through_table_row() -> None:
    parameter = nn.Parameter(torch.zeros(4))
    clip = PerParamClip([parameter], multiple=10.0)
    table = next(iter(clip.tables.values()))
    captured = clip.capture()
    assert captured["torch.float32"]["ref"] is table.ref
    assert captured["torch.float32"]["seeded"] is table.seeded

    clip._slots[0] = (torch.float64, 0)  # a dtype this clip has no table for
    with pytest.raises((AssertionError, KeyError)):
        clip.capture()

    clip._slots[0] = (torch.float32, 0)
    table.ref = None
    with pytest.raises(AssertionError):
        clip.capture()
