#!/usr/bin/env python3
"""Oracle mass-capture checker for sparse-attention experiments (R03 spec).

External anchors (analytic, not golden values from any model run):
  - uniform probs over T tokens: captured mass == |S|/T exactly.
  - one-hot-dominant probs: oracle top-1 distant block captures ~1.0.
Gate (same numbers as research/GQA-SHARP.md): mass>=0.99 AND relerr<=0.01
AND scan<=0.10, per layer, non-oracle selector. Exit 2 on gate failure.
Input npz keys: q[H,d] (single query at end), k[H,T,d], v[H,T,d] fp64/fp32.
"""
import argparse, json, sys
import numpy as np

def softmax(z):
    e = np.exp(z - z.max()); return e / e.sum()

def evaluate(q, k, v, window=256, m=2, B=64, selector="mean"):
    H, d = q.shape; T = k.shape[1]
    bid = np.arange(T) // B; nb = int(bid.max()) + 1
    win = np.zeros(T, bool); win[max(0, T - window):] = True
    rows = []
    for h in range(H):
        logits = k[h] @ q[h] / np.sqrt(d)
        p = softmax(logits)  # query at last position: all T keys are past
        tbm = np.array([p[bid == b].sum() for b in range(nb)])
        if selector == "oracle":
            rank = np.argsort(-tbm)
        elif selector == "mean":
            mk = np.array([k[h][bid == b].mean(0) for b in range(nb)])
            rank = np.argsort(-(mk @ q[h] / np.sqrt(d)))
        else:
            raise ValueError(selector)
        keep = win.copy()
        for b in rank[:m]: keep |= bid == b
        okeep = win.copy()
        for b in np.argsort(-tbm)[:m]: okeep |= bid == b
        ps = np.where(keep, p, 0.0); ps = ps / ps.sum()
        rows.append(dict(head=h, mass=float(p[keep].sum()), oracle_mass=float(p[okeep].sum()),
                         relerr=float(np.linalg.norm(ps @ v[h] - p @ v[h]) / np.linalg.norm(p @ v[h])),
                         scan=float(keep.sum()) / T, oracle_scan=float(okeep.sum()) / T))
    return rows

def selftest():
    rng = np.random.default_rng(0); T, d, H = 512, 16, 2
    v = rng.normal(size=(H, T, d))
    # uniform anchor: q=0 -> p uniform, mass == |S|/T for any selector
    q = np.zeros((H, d)); k = rng.normal(size=(H, T, d))
    r = evaluate(q, k, v, window=64, m=1, selector="oracle")[0]
    exp = r["scan"]  # uniform: mass must equal scan fraction exactly
    assert abs(r["mass"] - exp) < 1e-12 and abs(r["oracle_mass"] - r["oracle_scan"]) < 1e-12, r
    # one-hot anchor: single hot key in block 0
    k2 = np.zeros((H, T, d)); k2[:, 3, 0] = 50.0
    q2 = np.zeros((H, d)); q2[:, 0] = 1.0
    ro = evaluate(q2, k2, v, window=64, m=1, selector="oracle")[0]
    assert ro["mass"] > 0.99, ro
    rm = evaluate(q2, k2, v, window=64, m=1, selector="mean")[0]
    print(json.dumps(dict(uniform=r, onehot_oracle=ro, onehot_mean=rm), indent=1))
    print("SELFTEST_OK anchors: uniform mass==scan; one-hot oracle>0.99")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true"); ap.add_argument("--npz"); ap.add_argument("--out")
    ap.add_argument("--window", type=int, default=256); ap.add_argument("--m", type=int, default=2)
    ap.add_argument("--block", type=int, default=64); ap.add_argument("--selector", default="mean")
    a = ap.parse_args()
    if a.selftest: selftest(); return 0
    if not a.npz: ap.error("need --selftest or --npz")
    z = np.load(a.npz)
    rows = evaluate(z["q"].astype(np.float64), z["k"].astype(np.float64), z["v"].astype(np.float64),
                    a.window, a.m, a.block, a.selector)
    rep = dict(worst_mass=min(r["mass"] for r in rows), worst_relerr=max(r["relerr"] for r in rows),
               worst_scan=max(r["scan"] for r in rows), rows=rows)
    rep["gate_pass"] = bool(rep["worst_mass"] >= 0.99 and rep["worst_relerr"] <= 0.01 and rep["worst_scan"] <= 0.10)
    print(json.dumps(rep, indent=1)[:2000])
    if a.out: json.dump(rep, open(a.out, "w"), indent=1)
    return 0 if rep["gate_pass"] else 2

if __name__ == "__main__":
    sys.exit(main())
