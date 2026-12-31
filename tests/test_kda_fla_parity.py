"""FLA parity gate: the fused adapter against an independent fp64 reference.

The gate is skipped unless CUDA, `flash-linear-attention`, and `dormouse_kernels`
are all present, which is the GPU interpreter only (`make check` runs CPU). The
forward anchor is numpy float64, written here so neither backend is its own oracle;
the gradient anchor is the same recurrence differentiated in float64, because the
numpy forward is what proves that recurrence is the paper's eq. 1.

If these pass, the fused backend computes the same function as the eager chunk
core; the remaining decision is the quality gate (the paired dBPB arm), not parity.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

_HAVE_FLA = importlib.util.find_spec("fla") is not None
_HAVE_KERNELS = importlib.util.find_spec("dormouse_kernels") is not None

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not (_HAVE_FLA and _HAVE_KERNELS and torch.cuda.is_available()),
        reason="FLA parity needs CUDA, flash-linear-attention and dormouse_kernels",
    ),
]

#: One shipped chunk, a window of one chunk, two heads: the smallest real shape.
CHUNK, SEQ, HEADS, HEAD_DIM = 64, 64, 2, 8
#: This gate checks wiring, not tf32 accuracy. `tl.dot` defaults to tf32 on this
#: card (about 5e-3 relative against the fp64 anchor); a wrong head layout, a bf16
#: state or a quantized decay is orders of magnitude larger. The IEEE test below
#: pins the arithmetic once the precision switch is off.
TF32_REL = 1e-2
#: IEEE `tl.dot` against the fp64 anchor: measured 1.06e-3 on the gradients.
#: Half of tf32's 4.6e-3, so the switch is visible in the gate.
IEEE_REL = 2e-3


def inputs(seed: int) -> tuple[torch.Tensor, ...]:
    """`q, k, v, alpha [b, h, s, d]` and `beta [b, h, s]` in float64."""
    generator = torch.Generator().manual_seed(seed)
    shape = (2, HEADS, SEQ, HEAD_DIM)
    q = torch.randn(shape, generator=generator, dtype=torch.float64)
    k = torch.randn(shape, generator=generator, dtype=torch.float64)
    v = torch.randn(shape, generator=generator, dtype=torch.float64)
    alpha = torch.exp(
        -torch.nn.functional.softplus(torch.randn(shape, generator=generator, dtype=torch.float64))
    )
    beta = torch.sigmoid(torch.randn((2, HEADS, SEQ), generator=generator, dtype=torch.float64))
    return q, k, v, alpha, beta


def numpy_rule(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, alpha: torch.Tensor, beta: torch.Tensor
) -> tuple[np.ndarray, np.ndarray]:
    """Eq. 1 in numpy float64: no torch line is shared with either backend."""
    q, k, v, alpha, beta = (
        tile.detach().cpu().numpy().astype(np.float64) for tile in (q, k, v, alpha, beta)
    )
    batch, heads, seq, width = q.shape
    state = np.zeros((batch, heads, width, width), dtype=np.float64)
    out = np.empty_like(q)
    for t in range(seq):
        kt, vt = k[:, :, t], v[:, :, t]
        step = beta[:, :, t][..., None, None]
        state = state * alpha[:, :, t][..., None]
        state = state - step * kt[..., None] * (kt[..., None, :] @ state)
        state = state + step * kt[..., None] * vt[..., None, :]
        out[:, :, t] = np.einsum("bhdv,bhd->bhv", state, q[:, :, t])
    return out, state


def torch_rule(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, alpha: torch.Tensor, beta: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The same recurrence in torch float64, for autograd."""
    batch, heads, seq, width = q.shape
    state = q.new_zeros(batch, heads, width, width)
    out = []
    for t in range(seq):
        kt = k[:, :, t]
        step = beta[:, :, t].view(batch, heads, 1, 1)
        state = state * alpha[:, :, t].unsqueeze(-1)
        state = state - step * kt.unsqueeze(-1) * (kt.unsqueeze(-2) @ state)
        state = state + step * kt.unsqueeze(-1) * v[:, :, t].unsqueeze(-2)
        out.append(torch.einsum("bhdv,bhd->bhv", state, q[:, :, t]))
    return torch.stack(out, dim=2), state


def _rel(got: np.ndarray, want: np.ndarray) -> float:
    """Scale-free error: max abs difference over the reference's max magnitude."""
    scale = max(float(np.max(np.abs(want))), 1e-12)
    return float(np.max(np.abs(got - want))) / scale


def test_fla_matches_numpy_fp64_forward() -> None:
    from dormouse_kernels.engine.kda_fla import chunk_kda_fla

    base = inputs(0)
    got, got_state = chunk_kda_fla(*(tile.float().cuda() for tile in base), chunk=CHUNK)
    want, want_state = numpy_rule(*base)
    assert _rel(got.cpu().double().numpy(), want) <= TF32_REL
    assert _rel(got_state.cpu().double().numpy(), want_state) <= TF32_REL


def test_fla_gradients_match_the_fp64_recurrence() -> None:
    from dormouse_kernels.engine.kda_fla import chunk_kda_fla

    base = inputs(1)
    fla_inputs = [tile.float().cuda().requires_grad_(True) for tile in base]
    out, state = chunk_kda_fla(*fla_inputs, chunk=CHUNK)
    fla_grads = torch.autograd.grad(out.square().sum() + state.square().sum(), fla_inputs)

    ref_inputs = [tile.clone().requires_grad_(True) for tile in base]
    ref_out, ref_state = torch_rule(*ref_inputs)
    ref_grads = torch.autograd.grad(ref_out.square().sum() + ref_state.square().sum(), ref_inputs)

    for index, (got, want) in enumerate(zip(fla_grads, ref_grads, strict=True)):
        assert _rel(got.cpu().double().numpy(), want.numpy()) <= TF32_REL, index


def test_fast_path_flags_match_the_fp64_recurrence() -> None:
    """Raw gate logits + in-kernel L2norm + saved intermediates: same function."""
    from dormouse_kernels.engine.kda_fla import chunk_kda_fla

    base = inputs(2)
    q, k, v, alpha, beta = base
    # Raw pre-softplus gate logits whose `-softplus` equals `log(alpha)`.
    work = torch.log(torch.expm1(-torch.log(alpha)))
    qn = q / torch.sqrt((q * q).sum(-1, keepdim=True) + 1e-6)
    kn = k / torch.sqrt((k * k).sum(-1, keepdim=True) + 1e-6)
    want, want_state = numpy_rule(qn, kn, v, alpha, beta)

    fla_inputs = [tile.float().cuda().requires_grad_(True) for tile in base[:3] + base[4:5]]
    work_in = work.float().cuda().requires_grad_(True)
    out, state = chunk_kda_fla(
        fla_inputs[0],
        fla_inputs[1],
        fla_inputs[2],
        None,
        fla_inputs[3],
        chunk=CHUNK,
        log_alpha=work_in,
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True,
        disable_recompute=True,
    )
    assert _rel(out.detach().cpu().double().numpy(), want) <= TF32_REL
    assert _rel(state.detach().cpu().double().numpy(), want_state) <= TF32_REL
    got = torch.autograd.grad(out.square().sum() + state.square().sum(), [*fla_inputs, work_in])
    ref_inputs = [tile.clone().requires_grad_(True) for tile in base]
    rq, rk, rv, ralpha, rbeta = ref_inputs
    rqn = rq / torch.sqrt((rq * rq).sum(-1, keepdim=True) + 1e-6)
    rkn = rk / torch.sqrt((rk * rk).sum(-1, keepdim=True) + 1e-6)
    ref_out, ref_state = torch_rule(rqn, rkn, rv, ralpha, rbeta)
    ref_grads = torch.autograd.grad(ref_out.square().sum() + ref_state.square().sum(), ref_inputs)
    for index, (got_g, want_g) in enumerate(
        zip(got[:4], [ref_grads[0], ref_grads[1], ref_grads[2], ref_grads[4]], strict=True)
    ):
        assert _rel(got_g.cpu().double().numpy(), want_g.numpy()) <= TF32_REL, index
    # d/d(work) of exp(-softplus(work)) chains the alpha gradient.
    dalpha = -alpha * torch.sigmoid(work)
    want_work = ref_grads[3] * dalpha
    assert _rel(got[4].cpu().double().numpy(), want_work.numpy()) <= TF32_REL


#: The same two anchors with Triton's fp32 dot forced to IEEE, in a fresh process
#: and a fresh kernel cache so no tf32 binary from another test is reused.
_IEEE_PROBE = r"""
import json
import numpy as np
import torch
from test_kda_fla_parity import CHUNK, inputs, numpy_rule, torch_rule
from dormouse_kernels.engine.kda_fla import chunk_kda_fla

base = inputs(0)
got, got_state = chunk_kda_fla(*(tile.float().cuda() for tile in base), chunk=CHUNK)
want, want_state = numpy_rule(*base)

def rel(a, b):
    scale = max(float(np.max(np.abs(b))), 1e-12)
    return float(np.max(np.abs(a - b))) / scale

fwd = rel(got.cpu().double().numpy(), want)
state = rel(got_state.cpu().double().numpy(), want_state)

base = inputs(1)
fla_inputs = [tile.float().cuda().requires_grad_(True) for tile in base]
out, final = chunk_kda_fla(*fla_inputs, chunk=CHUNK)
fla_grads = torch.autograd.grad(out.square().sum() + final.square().sum(), fla_inputs)
ref_inputs = [tile.clone().requires_grad_(True) for tile in base]
ref_out, ref_state = torch_rule(*ref_inputs)
ref_grads = torch.autograd.grad(
    ref_out.square().sum() + ref_state.square().sum(), ref_inputs
)
grad = max(
    rel(got.cpu().double().numpy(), want.numpy())
    for got, want in zip(fla_grads, ref_grads, strict=True)
)
print(json.dumps({"fwd": fwd, "state": state, "grad": grad}))
"""


def test_fla_with_ieee_dot_matches_the_fp64_recurrence() -> None:
    """With tf32 off, the adapter must reproduce the fp64 recurrence tightly.

    The cache is stable across runs but separates precision: Triton's key
    includes `TRITON_F32_DEFAULT`, so a warm directory returns the IEEE binary
    instead of the tf32 one and cuts the first 15-minute build to seconds.
    """
    env = os.environ.copy()
    env["TRITON_F32_DEFAULT"] = "ieee"
    env["TRITON_CACHE_DIR"] = str(Path(tempfile.gettempdir()) / "dormouse-triton-ieee")
    env["PYTHONPATH"] = os.pathsep.join([str(Path(__file__).parent), env.get("PYTHONPATH", "")])
    done = subprocess.run(
        [sys.executable, "-c", _IEEE_PROBE],
        env=env,
        capture_output=True,
        text=True,
        timeout=2400,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-3000:]
    diffs = json.loads(done.stdout.strip().splitlines()[-1])
    assert diffs["fwd"] <= IEEE_REL, diffs
    assert diffs["state"] <= IEEE_REL, diffs
    assert diffs["grad"] <= IEEE_REL, diffs
