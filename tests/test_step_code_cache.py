"""Step-scoped code cache (`DORMOUSE_STEP_CODE_CACHE`): hit, invalidation, parity.

The low-bit weight builders rebuild through `quant.cached_read`. With the code cache
off for checkpointing, every projection call rebuilt them; the step generation stamps
one build per step instead. These checks pin that contract on CPU:

* within one generation the builder runs once and hands back the same tensor;
* a new generation, or an in-place version bump on the dependency, rebuilds;
* with the step cache off the old per-call behaviour is unchanged;
* a checkpointed forward whose Function saves the cached tensor differentiates the
  same with the cache on and off (the recompute reads the forward's tensor);
* the fp4 weight pack is bitwise the masked-assign version it replaced.
"""

from __future__ import annotations

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from dormouse_train.model import lowbit_mm, quant


@pytest.fixture(autouse=True)
def _restore_globals() -> None:
    yield
    quant.set_code_cache(True)
    quant.set_step_code_cache(False)


def _counting_gain(counter: list[int], dep: torch.Tensor) -> object:
    def build() -> torch.Tensor:
        counter[0] += 1
        return (dep.detach() * 2.0).round().clamp(-1.0, 1.0)

    return build


def test_step_cache_hits_within_one_generation() -> None:
    module = nn.Module()
    dep = torch.randn(8, 8, requires_grad=True)
    quant.set_code_cache(False)
    quant.set_step_code_cache(True)
    quant.begin_step_code_cache()
    counter = [0]
    build = _counting_gain(counter, dep)
    first = quant.cached_read(module, "slot", (dep,), build)  # type: ignore[arg-type]
    second = quant.cached_read(module, "slot", (dep,), build)  # type: ignore[arg-type]
    assert second is first
    assert counter[0] == 1


def test_step_cache_rebuilds_on_new_generation_and_version_bump() -> None:
    module = nn.Module()
    dep = torch.randn(8, 8, requires_grad=True)
    quant.set_code_cache(False)
    quant.set_step_code_cache(True)
    quant.begin_step_code_cache()
    counter = [0]
    build = _counting_gain(counter, dep)
    quant.cached_read(module, "slot", (dep,), build)  # type: ignore[arg-type]
    quant.begin_step_code_cache()
    quant.cached_read(module, "slot", (dep,), build)  # type: ignore[arg-type]
    assert counter[0] == 2
    with torch.no_grad():
        dep.add_(1.0)
    quant.cached_read(module, "slot", (dep,), build)  # type: ignore[arg-type]
    assert counter[0] == 3


def test_step_cache_off_rebuilds_per_call() -> None:
    module = nn.Module()
    dep = torch.randn(8, 8, requires_grad=True)
    quant.set_code_cache(False)
    quant.set_step_code_cache(False)
    counter = [0]
    build = _counting_gain(counter, dep)
    quant.cached_read(module, "slot", (dep,), build)  # type: ignore[arg-type]
    quant.cached_read(module, "slot", (dep,), build)  # type: ignore[arg-type]
    assert counter[0] == 2


class _CachedLinear(torch.autograd.Function):
    """Mimics `_LowBitLinear`: builds a weight read via `cached_read`, saves it."""

    @staticmethod
    def forward(ctx: object, x: torch.Tensor, dep: torch.Tensor, module: nn.Module) -> torch.Tensor:
        code = quant.cached_read(
            module, "w", (dep,), lambda: (dep.detach() * 2.0).round().clamp(-1.0, 1.0)
        )
        out = x @ code.t()
        ctx.save_for_backward(code)  # type: ignore[attr-defined]
        return out

    @staticmethod
    def backward(ctx: object, grad: torch.Tensor) -> tuple[torch.Tensor, None, None]:
        (code,) = ctx.saved_tensors  # type: ignore[attr-defined]
        return grad @ code, None, None


def test_checkpointed_cached_read_gradients_match_cache_off() -> None:
    torch.manual_seed(0)
    module = nn.Module()
    dep = torch.randn(16, 16, requires_grad=True)
    x = torch.randn(4, 16, requires_grad=True)

    def run() -> tuple[torch.Tensor, torch.Tensor]:
        dx = x.detach().clone().requires_grad_(True)
        ddep = dep.detach().clone().requires_grad_(True)
        quant.begin_step_code_cache()
        out = checkpoint(lambda v: _CachedLinear.apply(v, ddep, module), dx, use_reentrant=False)
        out.sum().backward()
        return dx.grad.clone(), out.detach().clone()  # type: ignore[union-attr]

    quant.set_code_cache(False)
    quant.set_step_code_cache(False)
    grad_off, out_off = run()
    quant.set_step_code_cache(True)
    grad_on, out_on = run()
    assert torch.equal(out_on, out_off)
    assert torch.equal(grad_on, grad_off)


def test_fp4_weight_pack_matches_masked_reference() -> None:
    def reference(t: torch.Tensor) -> torch.Tensor:
        nib = torch.zeros_like(t, dtype=torch.uint8)
        nib[t > 0] = 2
        nib[t < 0] = 2 | 8
        return (nib[:, 0::2] | (nib[:, 1::2] << 4)).to(torch.uint8).view(torch.float4_e2m1fn_x2)

    gen = torch.Generator().manual_seed(7)
    for shape in [(5, 8), (17, 64), (128, 3), (64, 128)]:
        ternary = torch.randint(-1, 2, shape, generator=gen, dtype=torch.int8)
        full = torch.randint(-128, 128, shape, generator=gen, dtype=torch.int8)
        for t in (ternary, full):
            got = lowbit_mm.weight_codes(t, "fp4").view(torch.uint8)
            want = reference(t).view(torch.uint8)
            assert torch.equal(got, want), shape
