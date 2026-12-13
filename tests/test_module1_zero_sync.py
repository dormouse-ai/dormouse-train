"""V3 Module 1 targeted tests: zero-sync step/graph, F1/F2 semantics, eightbit coeffs.

Coverage rationale (checked first): the committed tests count host reads at
the dispatcher (test_step_syncs) and compare eager vs graph on CUDA
(test_graph), but nothing pins (a) a source-level sync census with named
boundary allowlist entries, (b) the seeded-param_clip inf rescue or its
absence unseeded (F1), (c) one bad_steps producer definition (F2), or
(d) the StepResult/boundary_values boundary contract (F5; journal null
off-boundary is trainer-owned, M7). CPU only, threads <= 2.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

torch.set_num_threads(2)

SRC = Path(__file__).resolve().parents[1] / "src" / "dormouse_train"


def _tiny_model():
    from dormouse_train.config import ModelConfig
    from dormouse_train.model.model import DormouseModel

    config = ModelConfig(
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
    return config, DormouseModel(config)


def _batch(config):
    x = torch.zeros(1, config.seq_len, dtype=torch.long)
    y = torch.zeros(1, config.seq_len, dtype=torch.long)
    return x, y


def _inf_hook(param: torch.nn.Parameter):
    """Backward hook replacing one gradient element with inf (loss stays finite)."""

    def hook(grad: torch.Tensor) -> torch.Tensor:
        out = grad.clone()
        out.view(-1)[0] = float("inf")
        return out

    return param.register_hook(hook)


def _decay_only(before: list[torch.Tensor], lr: float = 1e-2, wd: float = 1e-2):
    return [p * (1.0 - lr * wd) for p in before]


# ---------------------------------------------------------------- census


def test_production_step_source_has_no_blocking_host_reads() -> None:
    """Grep census: banned patterns absent except named boundary/bench entries."""
    step = (SRC / "train" / "step.py").read_text()
    graph = (SRC / "train" / "graph.py").read_text()
    eightbit = (SRC / "optim" / "eightbit.py").read_text()

    # step.py: no scalar reads of device results anywhere.
    for banned in (".item(", ".tolist(", "float(loss_sum", "float(norm", "float(self.loss"):
        assert banned not in step, f"step.py contains {banned!r}"
    # bool(torch...) reads exist only inside the sync_checks bench arm.
    bench = step[
        step.index("if sync_checks:") : step.index("\n    else:", step.index("if sync_checks:"))
    ]
    assert "bool(torch" in bench
    assert "bool(torch" not in step.replace(bench, "")
    # float(masses...) is the documented SFT-mask conditional (1 site: the
    # per-step total; per-micro shares are device divisions by it).
    assert step.count("float(masses") == 1
    assert 'count("sft_tokens", int(mask.sum()))' not in step  # reuses the total read

    # graph.py: the only boundary read is boundary_values' single stacked tolist.
    assert "_last_loss" not in graph
    assert "float(self.loss" not in graph and "float(self.norm" not in graph
    assert ".item(" not in graph
    boundary = graph[graph.index("def boundary_values") : graph.index("def _report_replay")]
    assert boundary.count(".tolist()") == 1 and "torch.stack" in boundary
    assert "_nan_steps" in boundary and "_nan_reported" in boundary
    # .cpu( only in the capture snapshot helper; synchronize only in capture.
    cpu_lines = [line for line in graph.splitlines() if ".cpu(" in line]
    assert cpu_lines and all("detach().cpu().clone()" in line for line in cpu_lines)
    assert graph.count("torch.cuda.synchronize") == 1

    # eightbit.py: pinned staging gone; coeffs computed from the device step index.
    assert "_host_coeff" not in eightbit and "_host_seed" not in eightbit
    prepare = eightbit[eightbit.index("def prepare") : eightbit.index("def _launch_fused")]
    assert "_k64.fill_" in prepare and "pin_memory" not in prepare
    assert ".copy_(self._host" not in prepare
    # The fused Triton arm is the production CUDA path; the loop stays its fallback.
    assert (SRC / "optim" / "eightbit_triton.py").exists()
    assert "from .eightbit_triton import launch" in eightbit
    assert 'mode = "triton"' in eightbit
    step_src = eightbit[eightbit.index("def step(") : eightbit.index("def _ready")]
    assert 'if self.mode == "triton":' in step_src
    assert "self._step_fused()" in step_src and "self._step_per_parameter()" in step_src


def test_cap_before_mask_order_pinned_in_both_arms() -> None:
    """F1/F2 source contract: cap, then loss-or-grad mask, then scrub (eager+graph)."""
    body = (SRC / "train" / "step.py").read_text()
    graph = (SRC / "train" / "graph.py").read_text()
    assert body.index("param_clip()") < body.index("finite_mask =")
    assert body.index("finite_mask =") < body.index("_scrub(grads, finite_mask)")
    gbody = graph[graph.index("def _body") : graph.index("def _capture")]
    assert gbody.index("self.param_clip()") < gbody.index("finite_bool = torch.isfinite(loss)")
    mask_at = gbody.index("finite_bool = torch.isfinite(loss)")
    assert mask_at < gbody.index("nan_to_num_", mask_at)
    assert "bad = (~finite_bool).to(torch.int64)" in gbody


# ---------------------------------------------------------------- F1/F2


def test_seeded_param_clip_rescues_an_inf_gradient_and_steps() -> None:
    """F1 Option A: seeded cap zeroes the inf element per-parameter; step proceeds."""
    from dormouse_train.train.gradclip import PerParamClip
    from dormouse_train.train.step import train_step

    config, model = _tiny_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    clip = PerParamClip(list(model.parameters()), multiple=4.0)
    x, y = _batch(config)
    train_step(model, optimizer, x, y, clip=1.0, param_clip=clip)  # seeds the references

    target = next(p for p in model.parameters() if p.numel() > 0)
    before = [p.detach().clone() for p in model.parameters()]
    handle = _inf_hook(target)
    try:
        result = train_step(model, optimizer, x, y, clip=1.0, param_clip=clip)
    finally:
        handle.remove()
    assert int(result.bad_steps) == 0  # rescued: not a bad step
    assert all(torch.isfinite(p).all() for p in model.parameters())
    decayed = _decay_only(before)
    moved = [
        not torch.allclose(p.detach(), d, rtol=1e-5, atol=1e-8)
        for p, d in zip(model.parameters(), decayed, strict=True)
    ]
    assert any(moved), "healthy parameters must update on a rescued inf-grad step"


def test_unseeded_param_clip_does_not_rescue_a_first_step_inf() -> None:
    """F1 boundary: an unseeded cap only measures, so a first-step inf is bad."""
    from dormouse_train.train.gradclip import PerParamClip
    from dormouse_train.train.step import train_step

    config, model = _tiny_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    clip = PerParamClip(list(model.parameters()), multiple=4.0)
    target = next(p for p in model.parameters() if p.numel() > 0)
    before = [p.detach().clone() for p in model.parameters()]
    x, y = _batch(config)
    handle = _inf_hook(target)
    try:
        result = train_step(model, optimizer, x, y, clip=1.0, param_clip=clip)
    finally:
        handle.remove()
    assert int(result.bad_steps) == 1
    for parameter, prior in zip(model.parameters(), before, strict=True):
        torch.testing.assert_close(parameter, prior * (1.0 - 1e-2 * 1e-2), rtol=1e-5, atol=1e-8)


def test_grad_only_bad_step_counts_in_eager_bad_steps() -> None:
    """F2 eager definition: finite loss + inf grad (no cap) is bad, zeroed, finite."""
    from dormouse_train.train.step import train_step

    config, model = _tiny_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    target = next(p for p in model.parameters() if p.numel() > 0)
    before = [p.detach().clone() for p in model.parameters()]
    x, y = _batch(config)
    handle = _inf_hook(target)
    try:
        result = train_step(model, optimizer, x, y, clip=1.0)
    finally:
        handle.remove()
    assert float(result.loss) == float(result.loss)  # loss itself finite
    assert int(result.bad_steps) == 1  # grad term of the unified definition
    for parameter, prior in zip(model.parameters(), before, strict=True):
        assert torch.isfinite(parameter).all()
        torch.testing.assert_close(parameter, prior * (1.0 - 1e-2 * 1e-2), rtol=1e-5, atol=1e-8)


# ---------------------------------------------------------------- F5 boundary


def test_step_result_contract_is_device_tensors_for_one_boundary_read() -> None:
    """F5: M1 exposes tensors; the single stacked boundary read is the caller's job.

    Journal fields (loss present at eval boundaries, null off-boundary) are
    trainer-owned (M7); this pins the M1 side of that contract.
    """
    from dormouse_train.train.step import train_step

    config, model = _tiny_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    x, y = _batch(config)
    result = train_step(model, optimizer, x, y, clip=1.0)
    assert isinstance(result.loss, torch.Tensor) and result.loss.ndim == 0
    assert isinstance(result.grad_norm, torch.Tensor) and result.grad_norm.ndim == 0
    assert isinstance(result.bad_steps, torch.Tensor) and result.bad_steps.dtype == torch.int64
    assert isinstance(result.tokens, int)
    # The boundary reader (trainer at eval boundaries) performs ONE stacked read.
    values = torch.stack(
        [result.loss.double(), result.grad_norm.double(), result.bad_steps.double()]
    ).tolist()
    assert values[0] == pytest.approx(float(result.loss.detach()))
    assert values[2] == 0.0


def test_graph_boundary_values_is_the_single_stacked_read() -> None:
    """F5 graph side: boundary_values stacks loss+norm+cumulative-bad in one tolist."""
    from dormouse_train.train.graph import GraphStep

    assert callable(GraphStep.boundary_values)
    source = (SRC / "train" / "graph.py").read_text()
    method = source[source.index("def boundary_values") : source.index("def _report_replay")]
    assert method.count(".tolist()") == 1
    for token in ("self.loss.double()", "self.norm.double()", "self._nan_steps.double()"):
        assert token in method


# ---------------------------------------------------------------- eightbit coeffs


def _coeff_optimizer():
    from dormouse_train.optim.eightbit import AdamW8Bit

    p1 = torch.nn.Parameter(torch.zeros(4))
    p2 = torch.nn.Parameter(torch.zeros(4))
    opt = AdamW8Bit(
        [
            {"params": [p1], "lr": 3e-3, "weight_decay": 0.1},
            {"params": [p2], "lr": 1e-3, "weight_decay": 0.0},
        ],
        mode="loop",
    )
    return opt


def test_prepare_coefficients_match_the_formula_bitwise_on_cpu() -> None:
    """Coeff anchor: device-computed coeffs are bitwise the host fp64->fp32 formula."""
    opt = _coeff_optimizer()
    groups = [(3e-3, 0.1), (1e-3, 0.0)]
    for k in (1, 2, 7, 50):
        opt.prepare(k)
        for row, (lr, decay) in enumerate(groups):
            expected = np.array(
                [-lr / (1.0 - 0.9**k), (1.0 - 0.95**k) ** 0.5, 1.0 - lr * decay],
                dtype=np.float64,
            ).astype(np.float32)
            assert np.array_equal(opt._coeff[row].numpy(), expected), f"k={k} row={row}"
            assert int(opt._seed[row]) == (opt.seed ^ (k * 0x9E3779B1 & 0x7FFFFFFF))
    with pytest.raises(ValueError, match="k >= 1"):
        opt.prepare(0)


class _PinnedCopies(TorchDispatchMode):
    """Count copy_ calls whose source is pinned host memory (the old staging path)."""

    def __init__(self) -> None:
        self.n = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):  # type: ignore[no-untyped-def]
        out = func(*args, **(kwargs or {}))
        if str(func).startswith("aten.copy_") and len(args) >= 2:
            src = args[1]
            if isinstance(src, torch.Tensor) and src.is_pinned():
                self.n += 1
        return out


def test_prepare_allocates_once_and_makes_no_pinned_h2d_copy() -> None:
    opt = _coeff_optimizer()
    opt.prepare(1)
    coeff_ptr, k_ptr = opt._coeff.data_ptr(), opt._k64.data_ptr()
    probe = _PinnedCopies()
    with probe:
        opt.prepare(7)
        opt.prepare(50)
    assert probe.n == 0
    assert opt._coeff.data_ptr() == coeff_ptr and opt._k64.data_ptr() == k_ptr
    assert not hasattr(opt, "_host_coeff") and not hasattr(opt, "_host_seed")


# ---------------------------------------------------------------- triple anchor


def _paper_numpy(
    p0: np.ndarray, grads: list[np.ndarray], *, lr=3e-3, wd=0.01
) -> dict[int, np.ndarray]:
    """Loshchilov & Hutter AdamW in float64 numpy: decoupled WD, bias-corrected moments."""
    beta1, beta2, eps = 0.9, 0.95, 1e-8
    x = p0.astype(np.float64).copy()
    m = np.zeros_like(x)
    v = np.zeros_like(x)
    snaps: dict[int, np.ndarray] = {}
    for k, g in enumerate(grads, start=1):
        x *= 1.0 - lr * wd
        m = beta1 * m + (1.0 - beta1) * g
        v = beta2 * v + (1.0 - beta2) * g * g
        m_hat = m / (1.0 - beta1**k)
        v_hat = v / (1.0 - beta2**k)
        x -= lr * m_hat / (np.sqrt(v_hat) + eps)
        if k in (1, 2, 7, 50):
            snaps[k] = x.copy()
    return snaps


def _relrms(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a - b) ** 2)) / np.sqrt(np.mean(a**2)))


def test_eightbit_trajectory_matches_torch_adamw_and_paper_formula() -> None:
    """Triple anchor on healthy-magnitude grads, k in {1,2,7,50}.

    Metric/tolerance (stated): RMS relative error vs the fp32 master.
    Gate <= 1e-3 for the int8-state arm. Rationale: blockwise int8 codes
    (2048/block, absmax/127) quantize moments with ~0.4% code-step error;
    with grad magnitudes bounded away from zero no v-code collapses to 0,
    so trajectory RMS error stays at quantization scale. Max-element
    relative error is reported in the module report, not gated here:
    near-zero grad elements quantize v to code 0 while m keeps a code,
    which spikes that element's update (pre-existing arm behaviour).
    """
    from dormouse_train.optim.eightbit import AdamW8Bit

    torch.manual_seed(1)
    n = 4096
    p0 = torch.randn(n) * 0.5
    grads_t = [
        (0.05 + 0.1 * torch.rand(n)) * torch.where(torch.rand(n) < 0.5, -1.0, 1.0)
        for _ in range(50)
    ]
    kw = dict(lr=3e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01)

    def run(make) -> dict[int, np.ndarray]:  # type: ignore[no-untyped-def]
        p = torch.nn.Parameter(p0.clone())
        opt = make(p)
        snaps: dict[int, np.ndarray] = {}
        for k, g in enumerate(grads_t, start=1):
            p.grad = g.clone()
            opt.step()
            if k in (1, 2, 7, 50):
                snaps[k] = p.detach().numpy().copy()
        return snaps

    torch_snaps = run(lambda p: torch.optim.AdamW([p], **kw))
    eight_snaps = run(lambda p: AdamW8Bit([p], mode="loop", **kw))
    paper_snaps = _paper_numpy(p0.numpy(), [g.numpy().astype(np.float64) for g in grads_t])

    for k in (1, 2, 7, 50):
        # Paper formula fidelity vs torch: float64 numpy vs fp32 torch.
        assert _relrms(torch_snaps[k], paper_snaps[k]) <= 1e-5, f"paper vs torch k={k}"
        # int8-state arm vs both fp32 masters: quantization-scale gate.
        assert _relrms(torch_snaps[k], eight_snaps[k]) <= 1e-3, f"eightbit vs torch k={k}"
        assert _relrms(paper_snaps[k], eight_snaps[k]) <= 1e-3, f"eightbit vs paper k={k}"
