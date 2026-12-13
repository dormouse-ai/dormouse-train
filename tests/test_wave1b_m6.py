"""Wave1b M6 LOW fixes: loaded-group wd default, partial AdamW state, NS polar edges,
gradclip capture routing. Pins are exact outcomes, not re-runs of the code under test
(0.2285 is the measured NS undershoot factor for smax=1e-9 < NS_EPS).

The flip arm's tests (test_config_refuses_non_finite_or_non_positive_flip_tau,
test_flipopt_rejects_bad_tau_at_construction, test_flipopt_rejects_gamma_outside_0_1)
were removed with FlipOpt: the optimizer is gone and `validate` now refuses its knobs.
"""

from __future__ import annotations

import pytest
import torch
from dormouse_core.errors import LoudError
from torch import nn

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
    adamw_p = nn.Parameter(torch.randn(4))
    adamw = Muon([{"params": [adamw_p], "use_muon": False, "lr": 1e-3, "peak_lr": 1e-3}])
    for group in (*muon.param_groups, *adamw.param_groups):
        del group["weight_decay"]  # what a hand-truncated load_state_dict leaves behind
    muon_w.grad = torch.randn(4, 4)
    muon_p.grad = torch.randn(4)
    adamw_p.grad = torch.randn(4)
    muon.step()
    adamw.step()
    assert muon.param_groups[0]["weight_decay"] == 0.0
    assert muon.param_groups[1]["weight_decay"] == 0.0
    assert adamw.param_groups[0]["weight_decay"] == 0.0


def test_empty_adamw_state_inits_fresh_but_partial_state_raises() -> None:
    fresh_w = nn.Parameter(torch.zeros(4))
    fresh = Muon([{"params": [fresh_w], "use_muon": False, "lr": 1e-3, "peak_lr": 1e-3}])
    fresh_w.grad = torch.ones(4)
    fresh.step()
    state = fresh.state[fresh_w]
    assert state["step"] == 1 and "exp_avg" in state and "exp_avg_sq" in state

    partial_w = nn.Parameter(torch.zeros(4))
    partial = Muon([{"params": [partial_w], "use_muon": False, "lr": 1e-3, "peak_lr": 1e-3}])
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


def test_capture_returns_the_live_buffers_by_identity() -> None:
    parameter = nn.Parameter(torch.zeros(4))
    clip = PerParamClip([parameter], multiple=10.0)
    captured = clip.capture()
    assert captured["scaled"] is clip.scaled
    assert captured["calls"] is clip.calls
    assert captured["worst"] is clip.worst
    assert captured["reference"] is clip.reference

    parameter.grad = torch.ones(4)
    clip()
    restored = clip.capture()
    assert restored["reference"][0] is clip.reference[0]
    assert int(restored["calls"]) == 1
