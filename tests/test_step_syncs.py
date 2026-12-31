"""A step must not synchronise once per parameter.

`if not torch.isfinite(grad).all()` inside `for parameter in model.parameters()` is a
device sync each. On the 3x12 flagship that is 102 round trips before the clip, and
the step's wall time then never falls with the window: the 8 ms floor that made a
2048-token step cost the same as a 320-token one. The gate counts the scalar reads at
the dispatcher for two depths; a per-parameter check makes the count grow with the
depth, a device-side stack does not.

The `sync_checks` arm is the pre-fix step the graph bench compares against; it must
stay available and must produce the same loss.
"""

from __future__ import annotations

import dataclasses

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from dormouse_train.config import ModelConfig
from dormouse_train.model.model import DormouseModel
from dormouse_train.train.step import train_step

SMALL = ModelConfig(
    layers=2,
    d_model=64,
    n_heads=4,
    n_kv_heads=2,
    head_dim=16,
    d_ffn=256,
    vocab=512,
    seq_len=64,
)


class Scalars(TorchDispatchMode):
    """Count the device-to-host scalar reads a block of code performs."""

    def __init__(self) -> None:
        self.n = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):  # type: ignore[no-untyped-def]
        out = func(*args, **(kwargs or {}))
        if str(func) == "aten._local_scalar_dense.default":
            self.n += 1
        return out


class NoOp:
    """The optimizer's interface without its arithmetic.

    Torch's eager AdamW converts a 0-dim `step_size` to a Python float once per
    parameter, so a real optimizer adds a host read per parameter on the CPU and the
    step's own reads cannot be seen. This bench owns only what `train_step` reads.
    """

    def __init__(self, parameters) -> None:  # type: ignore[no-untyped-def]
        self.param_groups = [{"params": list(parameters)}]

    def zero_grad(self, set_to_none: bool = True) -> None:
        for parameter in self.param_groups[0]["params"]:
            parameter.grad = None

    def step(self) -> None:
        pass


def _run(sync_checks: bool, layers: int) -> tuple[int, float]:
    config = dataclasses.replace(SMALL, layers=layers)
    torch.manual_seed(0)
    model = DormouseModel(config, grad_checkpoint=False)
    optimizer = NoOp(model.parameters())
    ids = torch.randint(0, config.vocab, (1, config.seq_len))
    probe = Scalars()
    with probe:
        result = train_step(
            model,
            optimizer,  # type: ignore[arg-type]
            ids,
            (ids + 1) % config.vocab,
            clip=1.0,
            sync_checks=sync_checks,
        )
    return probe.n, float(result.loss)  # the harness is the boundary reader


def test_the_host_reads_do_not_grow_with_the_parameter_count() -> None:
    """Two more layers add parameters; a device-side finite check adds no host read."""
    shallow, _ = _run(sync_checks=False, layers=2)
    deep, _ = _run(sync_checks=False, layers=4)
    assert deep - shallow <= 4, f"{deep - shallow} extra reads for two layers"


def test_the_pre_fix_arm_reads_once_per_parameter_and_agrees() -> None:
    """The A/B arm is the same mathematics: many more reads, the same loss."""
    shallow, _ = _run(sync_checks=True, layers=2)
    deep, _ = _run(sync_checks=True, layers=4)
    assert deep - shallow > 10, "the pre-fix arm must still show the per-parameter sync"
    assert _run(sync_checks=True, layers=2)[1] == _run(sync_checks=False, layers=2)[1]
