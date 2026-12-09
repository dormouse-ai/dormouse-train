"""The fused tail: same numbers as the per-tensor loop, a handful of launches."""

from __future__ import annotations

import pytest
import torch

from dormouse_train.train import ema, paramtail
from dormouse_train.train.gradclip import PerParamClip

GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA card")


def _params(*sizes: int, device: str = "cuda") -> list[torch.nn.Parameter]:
    out = [torch.nn.Parameter(torch.randn(n, device=device).to(torch.bfloat16)) for n in sizes]
    out.append(torch.nn.Parameter(torch.randn(97, device=device)))
    return out


@GPU
def test_the_cap_matches_the_loop_and_the_reference_after_one_call() -> None:
    """One call must leave both the scaled gradient and the reference exactly right."""
    torch.manual_seed(0)
    params = _params(512, 4096, 97 * 4096, 5)
    for parameter in params:
        parameter.grad = (torch.randn(parameter.shape, device="cuda") * 0.01).to(parameter.dtype)

    fused = PerParamClip(params, multiple=4.0, decay=0.99)
    loop = PerParamClip(params, multiple=4.0, decay=0.99)
    loop._fused = False
    assert fused._fused

    for step in range(3):
        for parameter in params:
            scale = 1.0 if step == 0 else 1e5
            parameter.grad = (torch.randn(parameter.shape, device="cuda") * scale).to(
                parameter.dtype
            )
        original = [parameter.grad.clone() for parameter in params]

        fused()
        got = [parameter.grad.clone() for parameter in params]
        fused_refs = fused.state()["average"]

        for parameter, grad in zip(params, original, strict=True):
            parameter.grad.copy_(grad)
        loop()
        want = [parameter.grad.clone() for parameter in params]
        loop_refs = loop.state()["average"]

        assert torch.equal(torch.tensor(float(fused.worst)), torch.tensor(float(loop.worst)))
        assert int(fused.scaled) == int(loop.scaled)
        for mine, theirs in zip(got, want, strict=True):
            assert torch.equal(mine, theirs)
        for mine, theirs in zip(fused_refs, loop_refs, strict=True):
            assert (mine is None) == (theirs is None)
            if mine is not None:
                assert torch.equal(mine, theirs)

    #: The spike is 1e5 above the reference, so the reference cannot still be the seed.
    assert int(fused.scaled) > 0
    assert float(fused.worst) < 1.0


@GPU
def test_the_average_matches_the_loop_over_several_steps() -> None:
    """Two roundings per step, the same ones `stored.mul_().add_()` performs."""
    torch.manual_seed(1)
    live = [torch.randn(n, device="cuda").to(torch.bfloat16) for n in (512, 4096, 97 * 4096, 5)]
    live.append(torch.randn(97, device="cuda"))

    class Fake(torch.nn.Module):
        def state_dict(self, *a, **k):  # type: ignore[no-untyped-def]
            return {f"w{index}": value for index, value in enumerate(live)}

    model = Fake()
    fused = ema.WeightAverage(model, decay=0.995, start=0.0)
    loop = ema.WeightAverage(model, decay=0.995, start=0.0)
    loop._fused = False
    for _ in range(4):
        for value in live:
            value.add_(torch.randn(value.shape, device="cuda").to(value.dtype) * 0.01)
        assert fused.update(model, progress=1.0)
        assert loop.update(model, progress=1.0)
        for key in fused.average:
            assert torch.equal(fused.average[key], loop.average[key]), key


@GPU
def test_the_whole_tail_is_a_handful_of_launches() -> None:
    """The cap and the average together are under ten kernels, not two thousand."""
    torch.manual_seed(2)
    params = _params(4096, 97 * 4096)
    for parameter in params:
        parameter.grad = torch.randn(parameter.shape, device="cuda").to(parameter.dtype)
    clip = PerParamClip(params, multiple=4.0, decay=0.99)
    clip()
    for parameter in params:
        parameter.grad = torch.randn(parameter.shape, device="cuda").to(parameter.dtype)
    clip()
    average = ema.WeightAverage(
        _Module([parameter.detach() for parameter in params]), decay=0.995, start=0.0
    )
    average.update(_Module([parameter.detach() for parameter in params]), progress=1.0)

    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        clip()
        average.update(_Module([parameter.detach() for parameter in params]), progress=1.0)
        torch.cuda.synchronize()
    kernels = sum(event.count for event in prof.key_averages() if event.self_device_time_total > 0)
    #: Three for the cap and one for the average per dtype (bf16 and fp32 here), plus the
    #: scalar ops. The loop path is about 2,000 at this size, which is the measured 34 ms
    #: of eager tail.
    assert kernels <= 12, kernels


class _Module(torch.nn.Module):
    def __init__(self, values: list[torch.Tensor]) -> None:
        super().__init__()
        self.values = values

    def state_dict(self, *a: object, **k: object) -> dict[str, torch.Tensor]:
        return {f"w{index}": value for index, value in enumerate(self.values)}


def test_the_tables_group_by_dtype_and_keep_the_row_order() -> None:
    """A mixed model gets one table per dtype and a row slice that covers every block."""
    first = torch.zeros(4096, dtype=torch.bfloat16)
    second = torch.zeros(3, dtype=torch.float32)
    third = torch.zeros(4097, dtype=torch.bfloat16)
    tables, slots = paramtail.dtype_tables([first, second, third], device=torch.device("cpu"))

    assert set(tables) == {torch.bfloat16, torch.float32}
    assert tables[torch.bfloat16].slots == [0, 2]
    assert slots[1] == (torch.float32, 0)
    #: 4097 elements is two blocks, and the second row starts on a block boundary.
    bf16 = tables[torch.bfloat16]
    assert bf16.param_of_block.tolist() == [0, 1, 1]
    assert bf16.starts.tolist() == [0, 4096]
    assert bf16.block_start.tolist() == [0, 1]


def test_a_non_float_buffer_does_not_break_the_average() -> None:
    """An int64 cursor in the state must be copied, not looked up among the floats.

    The fused path iterated the non-float names and read them from the dictionary that
    only holds averaged floats, which raised on the first update of any model carrying
    bookkeeping state, the key store's write cursor among them.
    """
    from dormouse_train.train.ema import WeightAverage

    model = torch.nn.Sequential(torch.nn.Linear(4, 4))
    model.register_buffer("written", torch.zeros(3, dtype=torch.int64))
    average = WeightAverage(model, decay=0.9, start=0.0)
    assert average.update(model, progress=1.0) is True
    model.written.fill_(7)
    assert average.update(model, progress=1.0) is True
    assert torch.equal(average.average["written"], torch.full((3,), 7, dtype=torch.int64))


def test_the_fused_branch_handles_a_non_float_buffer(monkeypatch) -> None:
    """The branch that crashed must be the branch the suite exercises.

    On CPU `_fused` is False, so the earlier test never reached the `_plain` copy that
    raised. This forces the fused path with the kernel stubbed and checks the integer
    entry is carried across.
    """
    from dormouse_train.train import ema as ema_module
    from dormouse_train.train import paramtail

    model = torch.nn.Sequential(torch.nn.Linear(4, 4))
    model.register_buffer("written", torch.zeros(2, dtype=torch.int64))
    average = ema_module.WeightAverage(model, decay=0.9, start=0.0)
    assert average._fused is False
    average._fused = True
    calls: list[bool] = []
    monkeypatch.setattr(paramtail, "average_step", lambda *a, **k: calls.append(True))
    model.written.fill_(5)
    assert average.update(model, progress=1.0) is True
    assert calls, "the stubbed kernel was not called, so the fused branch did not run"
    assert torch.equal(average.average["written"], torch.full((2,), 5, dtype=torch.int64))
