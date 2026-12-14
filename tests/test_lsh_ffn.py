"""The finite-check must hold no growing cache when the gradient set changes.

A sparse MoE changes the gradient total every step; nothing may accumulate. The old
implementation reused one device buffer keyed by size and the test measured that
cache. The current one stacks the per-parameter flags into a single host read and
keeps no module-level state, so the invariant worth testing is that no cache appears
at all, which the second assertion pins.

The LSH-memory arm this file used to share moved to the sandbox with its mechanism.
"""

from __future__ import annotations

import torch

from dormouse_train.train import step as step_module


def test_the_finite_check_holds_no_growing_cache_when_the_grad_set_moves() -> None:
    before = set(vars(step_module))
    assert bool(step_module._grads_finite([torch.zeros(3)]))
    assert bool(step_module._grads_finite([torch.zeros(7)]))
    assert bool(step_module._grads_finite([torch.zeros(7)] * 3))
    after = set(vars(step_module))
    assert after - before == set(), f"the finite check grew module state: {after - before}"
    assert not hasattr(step_module, "_FINITE")
