"""CPU checks for the fp4 backward's scale grad and dx buffer lifetime.

* `dw`-only backward already computes dense `dx = (g @ code) * scale`. By linearity
  `sum(g * (x @ code^T)) == sum(x * (g @ code))`, so the scale grad reuses that
  product and launches no extra dense identity GEMM. Accuracy is compared with the
  fp32 dense reference on CPU small shapes (bf16 operands, ~1e-3 relative error).
* `both` uses the forward-output identity `sum(g * out) / scale_b`, which is
  approximate under per-16 E4M3 activation quantisation; the test pins the scale
  grad to that forward output, not to the dense identity.
* `dx`/`both` under CUDA graph keep `dx_pack`/`dx_scale` on the module (`_lowbit_dx`)
  instead of only on the autograd ctx, so replay does not read freed allocations
  when the code caches are off. These tests pin the ownership/reuse logic on CPU.
"""

from __future__ import annotations

import math

import pytest
import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

from dormouse_train.model import fp4_bwd, lowbit_mm, quant

needs_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the fused kernels are CUDA kernels"
)


@pytest.fixture(autouse=True)
def _restore() -> None:
    previous_full, previous_step = quant._code_cache, quant._step_cache
    previous_min = lowbit_mm._BWD_MIN_ELEMS
    lowbit_mm.set_min_bwd_elems(0)
    yield
    lowbit_mm.set_min_bwd_elems(previous_min)
    lowbit_mm.set_mode("off")
    lowbit_mm.set_backward("off")
    fp4_bwd.clear_tpacks()
    lowbit_mm.clear_quantised()
    quant.set_code_cache(previous_full)
    quant.set_step_code_cache(previous_step)


class _NoopKernel:
    """Stand-in for a Triton launch: optionally zero a table."""

    def __init__(self, zero: bool = False) -> None:
        self.zero = zero
        self.calls = 0

    def __getitem__(self, grid: object) -> object:
        def launch(*args: object, **kwargs: object) -> None:
            self.calls += 1
            if self.zero and args:
                table = args[0]
                assert isinstance(table, torch.Tensor)
                table.zero_()

        return launch


class _MatmulCount(TorchDispatchMode):
    def __init__(self) -> None:
        super().__init__()
        self.count = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):  # type: ignore[no-untyped-def]
        if str(func).startswith(("aten.mm", "aten.matmul", "aten.bmm")):
            self.count += 1
        return func(*args, **(kwargs or {}))


def _fake_fp4(monkeypatch: pytest.MonkeyPatch) -> None:
    """Patch the Triton-only fp4 pieces so the autograd branch runs on CPU."""

    def fake_transposed(
        x: torch.Tensor, module: object | None = None, key: str = "dw"
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return x.t().contiguous(), torch.ones(1)

    def fake_scaled_mm(
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        scale_a: torch.Tensor | None = None,
        scale_b: torch.Tensor | None = None,
        out_dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        factor = 1.0
        if scale_b is not None and scale_b.numel():
            factor = float(scale_b.float().reshape(-1)[0])
        return ((a.float() @ b.float()) * factor).to(out_dtype)

    monkeypatch.setattr(fp4_bwd, "quantise_transposed", fake_transposed)
    monkeypatch.setattr(fp4_bwd, "unscale", lambda t, module, key: t)
    monkeypatch.setattr(fp4_bwd, "step", lambda module, key, device=None: None)
    monkeypatch.setattr(torch, "_scaled_mm", fake_scaled_mm, raising=False)


def _arm(
    m: int, k: int, n: int, seed: int = 1
) -> tuple[nn.Module, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    torch.manual_seed(seed)
    module = nn.Module()
    shadow = torch.randn(n, k, dtype=torch.bfloat16, requires_grad=True)
    scale = nn.Parameter(torch.tensor(0.02, dtype=torch.bfloat16))
    quant._register(module, "w", shadow, scale)
    x = torch.randn(m, k, dtype=torch.bfloat16, requires_grad=True)
    g = torch.randn(m, n, dtype=torch.bfloat16)
    return module, x, shadow, scale, g


def _run_backward(
    monkeypatch: pytest.MonkeyPatch,
    deferred: bool,
    m: int = 64,
    k: int = 256,
    n: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    module, x, shadow, scale, g = _arm(m, k, n)
    code = quant.ternary_codes(shadow.detach())
    _fake_fp4(monkeypatch)

    def fake_matmul(
        x_in: torch.Tensor,
        packed: torch.Tensor,
        scale_in: torch.Tensor,
        weight_scale: torch.Tensor,
        n_out: int,
    ) -> torch.Tensor:
        return (x_in @ code.to(x_in.dtype).t()) * scale_in.to(x_in.dtype)

    monkeypatch.setattr(lowbit_mm, "_matmul", fake_matmul)
    lowbit_mm.set_mode("fp4")
    lowbit_mm.set_backward("dw")
    out = lowbit_mm._LowBitLinear.apply(
        x,
        shadow,
        scale,
        code,
        torch.empty(1),
        torch.empty(1),
        "fp4",
        False,
        None,
        None,
        module,
        "w",
    )
    if deferred:
        with quant.deferred_scale():
            counter = _MatmulCount()
            with counter:
                out.backward(g)
            quant.scale_grads(module)
        matmuls = counter.count
    else:
        counter = _MatmulCount()
        with counter:
            out.backward(g)
        matmuls = counter.count
    assert x.grad is not None and shadow.grad is not None and scale.grad is not None
    return x.grad, scale.grad, matmuls


@pytest.mark.parametrize("deferred", [False, True])
def test_both_scale_grad_uses_forward_output_identity(
    monkeypatch: pytest.MonkeyPatch, deferred: bool
) -> None:
    module, x, shadow, scale, g = _arm(64, 256, 128)
    code = quant.ternary_codes(shadow.detach())
    _fake_fp4(monkeypatch)
    monkeypatch.setattr(
        fp4_bwd,
        "quantise_rows",
        lambda value, module=None, key="dx": (value, torch.ones(1)),
    )

    def fake_matmul(
        x_in: torch.Tensor,
        packed: torch.Tensor,
        scale_in: torch.Tensor,
        weight_scale: torch.Tensor,
        n_out: int,
    ) -> torch.Tensor:
        #: Deliberately 1% off the dense identity: the forward output carries
        #: per-16 E4M3 activation quantisation, and the both-fp4 scale grad
        #: follows the forward output rather than the dense identity.
        return ((x_in @ code.to(x_in.dtype).t()) * 1.01) * scale_in.to(x_in.dtype)

    monkeypatch.setattr(lowbit_mm, "_matmul", fake_matmul)
    lowbit_mm.set_mode("fp4")
    lowbit_mm.set_backward("both")
    dx_scale = torch.tensor([float(scale.detach())], dtype=torch.float32)
    out = lowbit_mm._LowBitLinear.apply(
        x,
        shadow,
        scale,
        code,
        torch.empty(1),
        torch.tensor([float(scale.detach())]),
        "fp4",
        False,
        code.t().contiguous(),
        dx_scale,
        module,
        "w",
    )
    if deferred:
        with quant.deferred_scale():
            out.backward(g)
            assert quant.scale_grads(module) == 1
    else:
        out.backward(g)
    assert x.grad is not None and shadow.grad is not None and scale.grad is not None
    with torch.no_grad():
        dense = float(torch.sum(g.float() * (x.float() @ code.float().t())))
        want = float(torch.sum(g.float() * out.detach().float())) / float(scale.detach())
    got = float(scale.grad.detach())
    rel = abs(got - want) / abs(want)
    assert rel < 5e-3, f"scale grad rel err {rel:.2e}"
    assert abs(got - dense) / abs(dense) > 5e-3, (
        "scale grad followed the dense identity, not the forward output"
    )
    stats = lowbit_mm.take_stats()
    assert stats.get("bwd_dx_fp4") == 1
    assert stats.get("bwd_dw_fp4") == 1
    assert "bwd_dx_dense" not in stats


@pytest.mark.parametrize("deferred", [False, True])
def test_dw_scale_grad_reuses_dense_dx_without_identity_gemm(
    monkeypatch: pytest.MonkeyPatch, deferred: bool
) -> None:
    dx, dscale, matmuls = _run_backward(monkeypatch, deferred)
    _module, x, shadow, scale, g = _arm(64, 256, 128)
    code = quant.ternary_codes(shadow.detach())
    # Dense reference in fp32 (the same bf16 operands, accumulated in fp32).
    xf = x.detach().float()
    gf = g.float()
    cf = code.float()
    want_dx = (gf @ cf) * float(scale.detach())
    want_dscale = torch.sum(gf * (xf @ cf.t()))
    assert torch.allclose(dx.float(), want_dx, rtol=1e-2, atol=1e-2)
    rel = abs(float(dscale) - float(want_dscale)) / abs(float(want_dscale))
    assert rel < 5e-3, f"scale grad rel err {rel:.2e}"
    # One dense dx GEMM + one fake fp4 dw GEMM; no dense identity GEMM.
    assert matmuls == 2, f"expected 2 matmuls, got {matmuls}"
    stats = lowbit_mm.take_stats()
    assert stats.get("bwd_dx_dense") == 1
    assert stats.get("bwd_dw_fp4") == 1


def test_quantise_pair_accepts_wide_k_and_ragged_m_without_launching() -> None:
    """The pair window is M%16/K%64 for any K; >1024 tiles in 256-col chunks."""
    calls: list[tuple[object, tuple[object, ...], dict[str, object]]] = []

    class _Capture:
        def __getitem__(self, grid: object) -> object:
            def launch(*args: object, **kwargs: object) -> None:
                calls.append((grid, args, kwargs))

            return launch

    real = fp4_bwd._quant_pair_kernel
    fp4_bwd._quant_pair_kernel = _Capture()  # type: ignore[assignment]
    try:
        codes, scales, tcodes, tscales = fp4_bwd.quantise_pair(torch.zeros(64, 1280))  # type: ignore[misc]
        assert tuple(codes.shape) == (64, 640)
        assert scales.numel() == (1280 // 64) * 512
        assert tuple(tcodes.shape) == (1280, 32)
        assert tscales.numel() == ((1280 + 127) // 128) * 512
        grid, args, _ = calls[-1]
        assert grid == (4, 5)
        assert args[5] == 1280 and args[6] == 256 and args[8] == 4 and args[9] == 1

        codes, scales, tcodes, tscales = fp4_bwd.quantise_pair(torch.zeros(96, 1280))  # type: ignore[misc]
        assert tuple(codes.shape) == (96, 640)
        assert tuple(tcodes.shape) == (1280, 64)
        assert tscales.numel() == ((1280 + 127) // 128) * 2 * 512
        assert torch.count_nonzero(tcodes.view(torch.uint8)) == 0
        assert torch.count_nonzero(tscales.view(torch.uint8)) == 0
        assert fp4_bwd.quantise_pair(torch.zeros(8, 1280)) is None
        assert fp4_bwd.quantise_pair(torch.zeros(64, 96)) is None
    finally:
        fp4_bwd._quant_pair_kernel = real  # type: ignore[assignment]


@needs_cuda
def test_seed_amax_kernel_matches_torch_and_clears_rowmax() -> None:
    class _Noop:
        def __getitem__(self, grid: object) -> object:
            return lambda *args, **kwargs: None

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(fp4_bwd, "_pack_t_kernel", _Noop())
    try:
        torch.manual_seed(11)
        module = nn.Module()
        x = torch.randn(256, 192, dtype=torch.bfloat16, device="cuda") * 1e-3
        fp4_bwd.quantise_transposed(x, module, "dwA")
        state, rowmax, seeded = module.__dict__["_fp4_shift"]["dwA"]
        amax = float(x.float().abs().amax(dim=0).amax())
        k = min(max(math.ceil(math.log2((8.0 * fp4_bwd.FLOOR * fp4_bwd.CEIL) / amax)), 0), 24)
        assert seeded[0] is True
        assert float(state[0]) == pytest.approx(float(2**k), rel=1e-6)
        assert torch.count_nonzero(rowmax) == 0
        # x is a column max in the transposed seed; rows exercise the other kernel branch.
        module2 = nn.Module()
        monkeypatch.setattr(fp4_bwd, "_quant_rows_kernel", _Noop())
        fp4_bwd.quantise_rows(x[:64], module2, "dx")
        state2 = module2.__dict__["_fp4_shift"]["dx"][0]
        amax2 = float(x[:64].float().abs().amax(dim=1).amax())
        k2 = min(max(math.ceil(math.log2((8.0 * fp4_bwd.FLOOR * fp4_bwd.CEIL) / amax2)), 0), 24)
        assert float(state2[0]) == pytest.approx(float(2**k2), rel=1e-6)
    finally:
        monkeypatch.undo()


@needs_cuda
def test_fused_dot_matches_fp32_and_is_bit_deterministic() -> None:
    torch.manual_seed(12)
    a = torch.randn(256, 320, dtype=torch.bfloat16, device="cuda")
    b = torch.randn(256, 320, dtype=torch.bfloat16, device="cuda")
    got = fp4_bwd.dot_bf16(a, b)
    want = torch.sum(a.float() * b.float(), dtype=torch.float32)
    assert float(got) == pytest.approx(float(want), rel=1e-5)
    assert torch.equal(got, fp4_bwd.dot_bf16(a, b))
    mixed = fp4_bwd.dot_fp32_bf16(a.float(), b)
    assert float(mixed) == pytest.approx(float(want), rel=1e-5)


def test_dx_pair_is_module_owned_and_reused_with_caches_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The graph replay fix: dx_pack/dx_scale live on the module, not only ctx."""
    quant.set_code_cache(False)
    quant.set_step_code_cache(False)
    monkeypatch.setattr(lowbit_mm, "_fill_scale_kernel", _NoopKernel(zero=True))
    builds: list[torch.Tensor] = []

    def fake_pack(t: torch.Tensor) -> torch.Tensor:
        value = torch.zeros((t.shape[1], t.shape[0] // 2), dtype=torch.uint8)
        builds.append(value)
        return value

    monkeypatch.setattr(fp4_bwd, "weight_pack", fake_pack)
    module = nn.Linear(128, 64, bias=False)
    module.scale = nn.Parameter(torch.tensor(0.5))
    shadow = module.weight
    code = quant.ternary_codes(shadow)

    pack1, table1 = lowbit_mm._dx_pair(module, shadow, code, "w")
    entry = module.__dict__["_lowbit_dx"]["w"]
    assert entry[4] is pack1 and entry[5] is table1
    pack2, table2 = lowbit_mm._dx_pair(module, shadow, code, "w")
    assert pack2 is pack1 and table2 is table1
    assert len(builds) == 1

    # prepare(force=True) inside capture rebuilds; the forward call then reuses
    # the same module-owned tensors even though both code caches are off.
    lowbit_mm.set_mode("fp4")
    lowbit_mm.set_backward("dx")
    module.__dict__["_lowbit_slots"] = {"w": (shadow, False)}
    lowbit_mm.prepare(module)
    prepared_pack, prepared_table = lowbit_mm._dx_pair(module, shadow, code, "w")
    assert prepared_pack is not pack1 and prepared_table is not table1
    assert module.__dict__["_lowbit_dx"]["w"][4] is prepared_pack
    assert module.__dict__["_lowbit_dx"]["w"][5] is prepared_table
    # A weight update invalidates the module-owned pair on the next read.
    with torch.no_grad():
        shadow.add_(1.0)
    rebuilt_pack, _ = lowbit_mm._dx_pair(module, shadow, code, "w")
    assert rebuilt_pack is not prepared_pack


@needs_cuda
@pytest.mark.gpu
@pytest.mark.parametrize("dispatch", ["stacked", "capacity"])
def test_both_backward_with_shared_expert_does_not_mutate_saved_output(
    dispatch: str,
) -> None:
    """Full-width MoE accumulates routed reads without mutating the shared output.

    `lowbit_backward="both"` saves the forward `out` of every tiled fp4 linear for
    the `output_dscale` identity. Full-width MoE used to scatter routed experts
    in place into the shared down-projection output, bumping its version and
    failing `ctx.saved_tensors` in eager backward (the latent path adds a fresh
    tensor, so it passed).
    """
    from dormouse_train.config import ModelConfig
    from dormouse_train.model.model import DormouseModel

    config = ModelConfig(
        layers=1,
        d_model=128,
        n_heads=4,
        n_kv_heads=2,
        head_dim=32,
        d_ffn=128,
        vocab=256,
        seq_len=16,
        attn_pattern=("gqa",),
        weight_qat="ternary_native",
        lowbit_mode="fp4",
        lowbit_backward="both",
        embed_rank=16,
        activation_store="bf16",
        loop_passes=1,
        moe_experts=2,
        moe_topk=1,
        moe_shared=1,
        moe_dispatch=dispatch,
        moe_capacity=64,
        hi_precision_blocks=0,
    )
    torch.manual_seed(11)
    model = DormouseModel(config).cuda().to(torch.bfloat16)
    lowbit_mm.set_min_bwd_elems(0)  # tiny shapes: exercise the fp4 path this test guards
    x = torch.randint(0, config.vocab, (2, config.seq_len), device="cuda")
    y = (x + 1) % config.vocab
    lowbit_mm.set_stats(True)
    loss = model.loss(x, y)
    loss.backward()
    stats = lowbit_mm.take_stats()
    assert stats.get("bwd_dx_fp4", 0) > 0
    assert stats.get("bwd_dw_fp4", 0) > 0
    assert torch.isfinite(loss)
    scale_grad = model.blocks[0].mlp.shared.down.scale.grad
    assert scale_grad is not None and bool(torch.isfinite(scale_grad).all())
