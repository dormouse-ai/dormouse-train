"""Synthetic mini-test of Expert Threshold routing vs top-1 on drifting expert scores."""
from __future__ import annotations

import torch

torch.set_num_threads(1)
torch.manual_seed(0)
N, E, B = 2048, 128, 100
target = 1.0 / E
col = torch.zeros(E)
tau = torch.zeros(E)
ema = 0.05
stats = {"ratio": [], "dead": [], "dropped": [], "multi": [], "zero": [], "top_ratio": []}
for b in range(B):
    col = 0.9 * col + 0.05 * torch.randn(E)
    s = torch.sigmoid(torch.randn(N, E) * 0.5 + col)
    # threshold routing with previous thresholds: token -> every expert with s > tau
    assign = s > tau[None, :]
    hits = assign.sum(0).float()
    mean = float(hits.mean())
    stats["ratio"].append(float(hits.max() / mean))
    stats["dead"].append(int((hits == 0).sum()))
    stats["dropped"].append(int((hits - 512).clamp_min(0).sum()))
    per_tok = assign.sum(1)
    stats["multi"].append(float((per_tok > 1).double().mean()))
    stats["zero"].append(float((per_tok == 0).double().mean()))
    # top-1 with same scores (oracle per-batch best bias impossible without QB)
    top = s.argmax(-1)
    ch = torch.bincount(top, minlength=E).float()
    stats["top_ratio"].append(float(ch.max() / ch.mean()))
    # calibrate threshold by per-expert 1-1/E quantile, EMA
    q = torch.quantile(s, 1.0 - target, dim=0)
    tau = (1.0 - ema) * tau + ema * q
for k in ("ratio", "dead", "dropped", "multi", "zero", "top_ratio"):
    v = stats[k]
    print(f"{k}: mean={sum(v)/len(v):.3f} max={max(v):.3f} last={v[-1]:.3f}")
