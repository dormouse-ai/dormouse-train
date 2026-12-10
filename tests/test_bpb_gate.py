"""A mean over unequal, partly diverged seed arms may not decide the gate."""

from __future__ import annotations

import math

from tools import bpb_gate


def test_a_diverged_adamw_seed_refuses_every_comparison() -> None:
    results = {
        "adamw": [1.00, float("nan"), 1.10],
        "muon_2p50e-02": [1.02, 1.02, 1.02],
    }
    assert math.isinf(bpb_gate.compare(results)["muon_2p50e-02"])


def test_a_diverged_muon_seed_refuses_that_arm() -> None:
    results = {
        "adamw": [1.00, 1.00, 1.00],
        "muon_2p50e-02": [1.02, 1.02, float("nan")],
    }
    assert math.isinf(bpb_gate.compare(results)["muon_2p50e-02"])


def test_seed_counts_name_the_finite_pairs_behind_each_mean() -> None:
    assert bpb_gate.seed_counts([1.0, float("nan"), 1.1]) == (2, 3)
