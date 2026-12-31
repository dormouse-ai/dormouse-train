"""KDA chunk carry: time state0=None (FLA) vs state0!=None (current train path), and
check FLA chunk_kda autograd through initial_state on this GPU."""

from __future__ import annotations

import statistics

import torch
from dormouse_core.counters import Counters

from dormouse_train.model import kda as kda_mod
from dormouse_train.model.kda import KDA


def run_core(use_state: bool, iters: int = 5, warmup: int = 2) -> dict[str, float]:
    torch.manual_seed(0)
    layer = KDA(1280, 20, 64, n_kv_heads=2, c_lat=64, chunk=64).to("cuda", torch.bfloat16)
    layer.train()
    x = torch.randn(1, 2048, 1280, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    state0 = (
        torch.zeros(1, 20, 64, 64, device="cuda", dtype=torch.float32, requires_grad=True)
        if use_state
        else None
    )
    times: list[float] = []
    grads_seen = False
    for i in range(warmup + iters):
        x.grad = None
        layer.zero_grad(set_to_none=True)
        if state0 is not None:
            state0.grad = None
        counters = Counters()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        start.record()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y, st = layer.run(x, counters, state0)
            y.float().pow(2).mean().backward()
        end.record()
        torch.cuda.synchronize()
        if state0 is not None and state0.grad is not None:
            grads_seen = bool(torch.isfinite(state0.grad).all() and state0.grad.abs().sum() > 0)
        if i >= warmup:
            times.append(start.elapsed_time(end))
    return {
        "state0": use_state,
        "ms_median": round(statistics.median(times), 2),
        "state_grad_nonzero": grads_seen,
        "fla_calls": int(counters.counts.get("kda_fla", 0)),
        "eager_for_state": int(counters.counts.get("kda_eager_for_state", 0)),
        "fla_requested": bool(kda_mod.fla_requested()),
    }


def fla_initial_state_grad() -> dict[str, object]:
    from fla.ops.kda import chunk_kda

    torch.manual_seed(1)
    b, t, h, k, v = 1, 128, 4, 64, 64
    q = torch.randn(b, t, h, k, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    kk = torch.randn(b, t, h, k, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    vv = torch.randn(b, t, h, v, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    g = -torch.rand(b, t, h, k, device="cuda", dtype=torch.float32) * 0.1
    beta = torch.sigmoid(torch.randn(b, t, h, device="cuda", dtype=torch.bfloat16))
    s0 = torch.zeros(b, h, k, v, device="cuda", dtype=torch.float32, requires_grad=True)
    out, final = chunk_kda(
        q, kk, vv, g, beta, scale=1.0, initial_state=s0, output_final_state=True, chunk_size=64
    )
    (out.float().pow(2).mean() + final.float().pow(2).mean()).backward()
    return {
        "out_shape": tuple(out.shape),
        "final_shape": tuple(final.shape),
        "s0_grad": None if s0.grad is None else float(s0.grad.abs().sum()),
        "q_grad": None if q.grad is None else float(q.grad.abs().sum()),
    }


if __name__ == "__main__":
    print(run_core(False))
    print(run_core(True))
    print(fla_initial_state_grad())
