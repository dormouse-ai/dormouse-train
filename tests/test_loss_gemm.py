"""Fused CE: the float64 anchor, the Triton kernel, the counter, and the chunk invariant.

The kernel is `dormouse_train.model.ce_fused`, shipped in the package. Its value and
gradient run in Triton's CPU interpreter here (no GPU needed) and on hardware when one
is present. The counter tests are the reason the wiring exists: a CPU chunk must leave
`loss_ce_fused` at zero and a CUDA chunk must raise it, so the eager fallback cannot
come back silently.
"""

from __future__ import annotations

import os
import subprocess
import sys

import pytest
import torch
from dormouse_core.counters import Counters
from torch.nn import functional as F

from dormouse_train.model.loss import chunked_loss

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton CE needs a GPU")

#: One interpreter process checks the kernel against the float64 anchor. It runs in a
#: subprocess because TRITON_INTERPRET is read when Triton loads.
_INTERPRET_SCRIPT = """
import torch
from torch.nn import functional as F
from dormouse_train.model.ce_fused import fused_ce, linear_ce

torch.manual_seed(0)
base = torch.randn(5, 37)
targets = torch.randint(0, 37, (5,))
want_in = base.clone().requires_grad_(True)
got_in = base.clone().requires_grad_(True)
want = F.cross_entropy(want_in.double(), targets)
got = fused_ce(got_in, targets)
assert abs(float(got) - float(want)) <= 1e-5 * abs(float(want)), (float(got), float(want))
want.backward()
got.backward()
rel = float((got_in.grad.double() - want_in.grad.double()).abs().max()
            / want_in.grad.double().abs().max())
assert rel <= 1e-5, rel

logits = torch.randn(8, 41)
targets = torch.randint(0, 41, (8,))
weights = torch.rand(8)
per_row = F.cross_entropy(logits.double(), targets, reduction='none')
want = float((per_row * weights.double()).sum() / weights.double().sum())
got = float(fused_ce(logits, targets, weights))
assert abs(got - want) <= 1e-5 * abs(want), (got, want)

M, V, K = 32, 64, 32
u = torch.randn(M, K)
w = torch.randn(V, K)
targets = torch.randint(0, V, (M,))
weights = torch.rand(M)
for wt in (None, weights):
    u1 = u.clone().requires_grad_(True)
    w1 = w.clone().requires_grad_(True)
    got = linear_ce(u1, w1, targets, wt)
    u2 = u.clone().requires_grad_(True)
    w2 = w.clone().requires_grad_(True)
    per_row = F.cross_entropy(u2 @ w2.T, targets, reduction='none')
    want = per_row.mean() if wt is None else (per_row * wt).sum() / wt.sum()
    assert abs(float(got) - float(want)) <= 1e-5 * abs(float(want)), (float(got), float(want))
    got.backward()
    want.backward()
    for got_g, want_g in ((u1.grad, u2.grad), (w1.grad, w2.grad)):
        rel = float((got_g - want_g).abs().max() / want_g.abs().max())
        assert rel <= 1e-5, rel
print('interpreter parity ok')
"""


def _run_interpreter() -> str:
    env = {**os.environ, "TRITON_INTERPRET": "1"}
    done = subprocess.run(
        [sys.executable, "-c", _INTERPRET_SCRIPT],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    return done.stdout


def _rel(got: torch.Tensor, want: torch.Tensor) -> float:
    got64 = got.double()
    want64 = want.double()
    return float((got64 - want64).abs().max() / want64.abs().max())


def test_kernel_matches_float64_anchor_in_interpreter() -> None:
    assert "interpreter parity ok" in _run_interpreter()


def test_cpu_chunk_leaves_the_fused_counter_at_zero() -> None:
    """The CPU arm is the eager CE; the counter proves the fused kernel did not run."""
    counters = Counters()
    torch.manual_seed(0)
    head = torch.nn.Linear(16, 97, bias=False)
    hidden = torch.randn(64, 16)
    targets = torch.randint(0, 97, (64,))
    got = chunked_loss(head, hidden, targets, chunk=128, counters=counters)
    want = F.cross_entropy(head(hidden), targets)
    assert abs(float(got) - float(want)) <= 1e-5 * abs(float(want))
    assert counters.snapshot().get("loss_ce_fused", 0) == 0


@CUDA
def test_gpu_production_config_counts_the_fused_kernel() -> None:
    """Production head (vocab 32768, d 768, rank 128, chunk 2048): counter > 0, parity."""
    from dormouse_train.model.embed import FactoredEmbedding, FactoredHead

    counters = Counters()
    torch.manual_seed(0)
    table = FactoredEmbedding(32768, 128, 768, device="cuda")
    head = FactoredHead(table)
    base = torch.randn(2048, 768, device="cuda")
    targets = torch.randint(0, 32768, (2048,), device="cuda")
    got_in = base.clone().requires_grad_(True)
    want_in = base.clone().requires_grad_(True)
    got = chunked_loss(head, got_in, targets, chunk=2048, counters=counters)
    want = F.cross_entropy(head(want_in), targets)
    assert counters.snapshot().get("loss_ce_fused", 0) > 0
    assert abs(float(got) - float(want)) <= 1e-5 * abs(float(want))
    got.backward()
    want.backward()
    assert _rel(got_in.grad, want_in.grad) <= 1e-5


@CUDA
def test_fused_ce_parity_on_gpu() -> None:
    from dormouse_train.model.ce_fused import fused_ce

    torch.manual_seed(0)
    base = torch.randn(64, 1000, device="cuda")  # 1000 is not a multiple of BLOCK_V
    targets = torch.randint(0, 1000, (64,), device="cuda")
    want_in = base.clone().requires_grad_(True)
    got_in = base.clone().requires_grad_(True)
    want = F.cross_entropy(want_in, targets)
    got = fused_ce(got_in, targets)
    assert abs(float(got) - float(want)) <= 1e-5 * abs(float(want))
    want.backward()
    got.backward()
    assert _rel(got_in.grad, want_in.grad) <= 1e-5


@CUDA
def test_linear_ce_parity_on_gpu() -> None:
    from dormouse_train.model.ce_fused import linear_ce

    torch.manual_seed(0)
    u = torch.randn(256, 128, device="cuda")
    w = torch.randn(4096, 128, device="cuda")
    targets = torch.randint(0, 4096, (256,), device="cuda")
    weights = torch.rand(256, device="cuda")
    for wt in (None, weights):
        u1 = u.clone().requires_grad_(True)
        w1 = w.clone().requires_grad_(True)
        got = linear_ce(u1, w1, targets, wt)
        u2 = u.clone().requires_grad_(True)
        w2 = w.clone().requires_grad_(True)
        per_row = F.cross_entropy(u2 @ w2.T, targets, reduction="none")
        want = per_row.mean() if wt is None else (per_row * wt).sum() / wt.sum()
        assert abs(float(got) - float(want)) <= 1e-5 * abs(float(want))
        got.backward()
        want.backward()
        assert _rel(u1.grad, u2.grad) <= 1e-5
        assert _rel(w1.grad, w2.grad) <= 1e-5


def test_chunk_sizes_agree_on_a_fixed_batch() -> None:
    torch.manual_seed(0)
    head = torch.nn.Linear(16, 97, bias=False)
    hidden = torch.randn(64, 16)
    targets = torch.randint(0, 97, (64,))
    losses = [
        float(chunked_loss(head, hidden, targets, chunk=chunk).detach())
        for chunk in (128, 256, 512, 1024)
    ]
    assert max(losses) - min(losses) <= 1e-5 * abs(losses[0])
