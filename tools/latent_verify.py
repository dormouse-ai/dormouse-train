"""Latent collapse checker: 9 invariants from RESEARCH50-latent-reasoning.md.

Gate, not diagnostic: exit 1 on any FAIL. Accuracy-unread rule: the JSON
archives primary accuracy as null unless every invariant passes; no accuracy
table may be quoted from a checkpoint whose checker JSON is not green.
Checker path for verify/ promotion: tools/latent_verify.py (verify/ at repo
root holds only sparse_mass_oracle.py, not an executable checker home yet).

Usage: .venv/bin/python tools/latent_verify.py --ckpt <path.pt> --arm C \
  --seeds 0,1,2 --out research/latent-verify-C.json
Selftest: --selftest (untrained + degenerate-zero checkpoints must FAIL both).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from latent_z64_proto import D_MODEL, LatentModel, gen_batch, run_forward  # noqa: E402

CHANCE = 1.0 / 64.0


def load_model(ckpt: dict) -> LatentModel:
    m = LatentModel(ckpt["arm"], d=int(ckpt.get("d", D_MODEL)))
    m.load_state_dict(ckpt["state_dict"], strict=True)
    m.eval()
    return m


def _batch(depth, n, seed):
    return gen_batch(random.Random(seed), n, depth)


@torch.no_grad()
def latents_step(model, arm, batch):
    """[B,T,d] step latents: A arg hiddens, B/C thought means, E pause hiddens, D pass states."""
    if arm == "D":
        out = model.forward_loop(batch, passes=8)
        return out["pass_states_ans"]
    out = run_forward(model, batch, arm, stage_k=99)
    lat = out["step_latents"]
    if arm == "A":
        lat = out["thought_tensor"]
    return lat


@torch.no_grad()
def final_hidden(model, arm, batch, ablation=None, perturb_first=False, passes=32):
    if arm == "D":
        out = model.forward_loop(batch, passes=passes)
        return out["pass_states_ans"][:, -1]
    out = run_forward(model, batch, arm, stage_k=99, ablation=ablation,
                      perturb_first=perturb_first, passes=passes)
    return out["ans_hidden"]


def _res(passed, value, band):
    return {"pass": bool(passed), "value": value, "band": band}


# 1 std -----------------------------------------------------------------
def inv1_std(model, arm, n=128):
    vals, ok = {}, True
    for depth in (3, 6):
        lat = latents_step(model, arm, _batch(depth, n, 424_242 + depth))
        flat = lat.reshape(-1, lat.shape[-1]).float()
        std = flat.std(dim=0)
        med, frac = float(std.median()), float((std < 0.05).float().mean())
        vals[f"d{depth}"] = {"median_std": med, "frac_below_0.05": frac}
        ok = ok and med >= 0.50 and frac <= 0.05
    return _res(ok, vals, "median dim std >=0.50 and <=5% dims <0.05 at d3,d6")


# 2 effective rank --------------------------------------------------------
def inv2_rank(model, arm, n=128):
    vals, ok = {}, True
    for depth in (3, 6):
        lat = latents_step(model, arm, _batch(depth, n, 424_242 + depth))
        flat = lat.reshape(-1, lat.shape[-1]).float()
        flat = flat - flat.mean(dim=0, keepdim=True)
        s = torch.linalg.svdvals(flat)
        pr = float((s.sum() ** 2) / (s.pow(2).sum() + 1e-12))
        vals[f"d{depth}"] = pr
        ok = ok and pr >= 16.0
    return _res(ok, vals, "participation ratio >=16 of 64 dims at d3,d6")


# 3 movement --------------------------------------------------------------
def inv3_movement(model, arm, n=128):
    vals, ok = {}, True
    for depth in (3, 6):
        lat = latents_step(model, arm, _batch(depth, n, 424_242 + depth)).float()
        a, b = lat[:, :-1].reshape(-1, lat.shape[-1]), lat[:, 1:].reshape(-1, lat.shape[-1])
        cos = F.cosine_similarity(a, b, dim=-1)
        mv = float((1.0 - cos).mean())
        vals[f"d{depth}"] = mv
        ok = ok and 0.10 <= mv <= 1.50
    return _res(ok, vals, "mean consecutive-step cosine distance in [0.10,1.50] (FAIL <0.05 frozen)")


# 4 input determination -----------------------------------------------------
def inv4_input(model, arm, n=64):
    b1 = _batch(3, n, 424_242 + 3)
    b2 = _batch(3, n, 515_151 + 3)
    h1 = final_hidden(model, arm, b1)
    h2 = final_hidden(model, arm, b2)
    hp = final_hidden(model, arm, b1, perturb_first=True)
    diff = float(torch.linalg.vector_norm(h1 - h2, dim=-1).mean())
    same = float(torch.linalg.vector_norm(h1 - hp, dim=-1).mean())
    rel = (diff - same) / diff if diff > 0 else 0.0
    ok = diff > 1.0 and same < diff and rel >= 0.3
    return _res(ok, {"diff_dist": diff, "same_input_perturbed_dist": same, "relative_diff": rel},
                "diff>1.0 AND same<diff AND relative diff>=0.3")


# 5 grad to first thought ---------------------------------------------------
def _row_norms(g):
    return torch.linalg.vector_norm(g.float().reshape(g.shape[0], -1), dim=-1)


def inv5_grad(model, arm, n=64):
    # grads wrt ANCESTOR tensors only (thought vecs / pass states / full hidden);
    # stacked or sliced siblings of the loss graph are not differentiable wrt loss.
    model.train()
    batch = _batch(3, n, 202_402 + 3)
    tgt = batch["values"][:, -1]
    if arm == "D":
        out = model.forward_loop(batch, passes=8)
        loss = F.cross_entropy(out["ans_logits"], tgt)
        g0, gl = torch.autograd.grad(loss, [out["pass_states_list"][0], out["pass_states_list"][-1]])
        g_first = float(_row_norms(g0).median())
        g_last = float(_row_norms(gl).median())
    elif arm in ("B", "C"):
        out = run_forward(model, batch, arm, stage_k=99, grad_first=True)
        loss = F.cross_entropy(out["ans_logits"], tgt)
        vecs = out["thought_vec_list"]
        g0, gl = torch.autograd.grad(loss, [vecs[0], vecs[-1]])
        g_first = float(_row_norms(g0).median())
        g_last = float(_row_norms(gl).median())
    else:  # A/E: grad wrt first/last latent-proxy INPUT leaves (val-token / pause emb detached)
        out = run_forward(model, batch, arm, stage_k=99, grad_first=True)
        loss = F.cross_entropy(out["ans_logits"], tgt)
        g0, gl = torch.autograd.grad(loss, out["grad_leaves"])
        g_first = float(_row_norms(g0).median())
        g_last = float(_row_norms(gl).median())
    ratio = g_first / g_last if g_last > 0 else 0.0
    model.eval()
    ok = g_first >= 1e-3 and ratio >= 1e-3
    return _res(ok, {"grad_first_median": g_first, "grad_last_median": g_last, "ratio_first_last": ratio},
                "grad_h1>=1e-3 AND pass1/pass_last ratio>=1e-3")


# 6 norm stability ------------------------------------------------------------
def inv6_norm(model, arm, n=64):
    if arm == "D":
        st = latents_step(model, arm, _batch(3, n, 424_242 + 3))
        out = model.forward_loop(_batch(3, n, 424_242 + 3), passes=32)
        st32 = out["pass_states_ans"]
        r = float(torch.linalg.vector_norm(st32[:, -1], dim=-1).mean()
                  / torch.linalg.vector_norm(st[:, 7], dim=-1).mean())
        return _res(r < 3.0, {"P32_over_P8_norm_ratio": r}, "ratio <3.0")
    lat1 = latents_step(model, arm, _batch(1, n, 424_243))
    lat6 = latents_step(model, arm, _batch(6, n, 424_248))
    r = float(torch.linalg.vector_norm(lat6.float(), dim=-1).mean()
              / (torch.linalg.vector_norm(lat1.float(), dim=-1).mean() + 1e-12))
    return _res(r < 3.0, {"latent_norm_d6_over_d1": r}, "ratio <3.0")


# 7 state carriage probe --------------------------------------------------------
def _probe_data(model, arm, depth, n, seed):
    batch = _batch(depth, n, seed)
    lat = latents_step(model, arm, batch)
    if arm == "D":
        x = lat[:, -1]
        y = batch["values"][:, -1]
        return x.float(), y
    x = lat.reshape(-1, lat.shape[-1]).float()
    y = batch["values"][:, 1:].reshape(-1)
    return x, y


def inv7_probe(model, arm):
    torch.manual_seed(0)
    xtr, ytr = _probe_data(model, arm, 3, 256, 555_003)
    probe = nn.Linear(xtr.shape[1], 64)
    opt = torch.optim.Adam(probe.parameters(), lr=0.01)
    for _ in range(300):
        opt.zero_grad()
        F.cross_entropy(probe(xtr), ytr).backward()
        opt.step()
    accs = {}
    with torch.no_grad():
        for depth in (3, 6):
            x, y = _probe_data(model, arm, depth, 250, 777_000 + depth)
            accs[f"d{depth}"] = float((probe(x).argmax(-1) == y).float().mean())
    ok = accs["d3"] >= 0.50 and accs["d6"] >= 3 * CHANCE
    return _res(ok, {**accs, "chance": CHANCE},
                "value probe >=50% d3 AND >=3x chance d6")


# 8 shuffle / zero ablation -------------------------------------------------------
@torch.no_grad()
def _acc_ablation(model, arm, batch, ablation):
    if arm == "D":
        out = model.forward_loop(batch, passes=8, ablation=ablation)
    else:
        out = run_forward(model, batch, arm, stage_k=99, ablation=ablation)
    return float((out["ans_logits"].argmax(-1).cpu() == batch["values"][:, -1]).float().mean())


def inv8_ablation(model, arm, n=128):
    batch = _batch(3, n, 777_003)
    intact = _acc_ablation(model, arm, batch, None)
    shuffled = _acc_ablation(model, arm, batch, "shuffle")
    zeroed = _acc_ablation(model, arm, batch, "zero")
    ok = shuffled <= CHANCE + 0.05 and (intact - zeroed) >= 0.20
    return _res(ok, {"intact": intact, "shuffled": shuffled, "zeroed": zeroed,
                     "chance": CHANCE},
                "shuffled within 5pts of chance AND zeroed drops >=20pts vs intact")


# 9 counters ---------------------------------------------------------------------
def inv9_counters(ckpt):
    c = ckpt.get("counters") or {}
    detail, ok = {}, True
    lf = c.get("latent_forward_passes", 0)
    detail["latent_forward_passes"] = lf
    ok = ok and bool(lf and lf > 0)
    for name in ("teacher", "student", "total"):
        f, l = c.get(f"{name}_loss_first50"), c.get(f"{name}_loss_final50")
        detail[f"{name}"] = {"first50": f, "final50": l}
        ok = ok and f is not None and l is not None and f > 0 and l < f
    if ckpt.get("arm") == "C":
        f, l = c.get("kd_loss_first50"), c.get("kd_loss_final50")
        detail["kd"] = {"first50": f, "final50": l}
        ok = ok and f is not None and l is not None and f > 0 and l < f
    return _res(ok, detail,
                "all counters present/positive, final50<first50 (kd required arm C)")


INVARIANTS = [
    ("std", inv1_std), ("rank", inv2_rank), ("movement", inv3_movement),
    ("input_determination", inv4_input), ("grad_h1", inv5_grad),
    ("norm_ratio", inv6_norm), ("state_carriage_probe", inv7_probe),
    ("shuffle_zero_ablation", inv8_ablation),
]


def verify_checkpoint(ckpt: dict, n: int = 128) -> dict:
    arm = ckpt.get("arm", "C")
    model = load_model(ckpt)
    results = {}
    for name, fn in INVARIANTS:
        try:
            results[name] = fn(model, arm, n=n) if name not in ("state_carriage_probe",) \
                else fn(model, arm)
        except Exception as e:  # failure to measure is a FAIL, never a pass
            results[name] = _res(False, {"error": f"{type(e).__name__}: {e}"}, "measured")
    results["counters"] = inv9_counters(ckpt)
    overall = all(r["pass"] for r in results.values())
    # accuracy-unread rule
    acc = None
    if overall:
        acc = results["shuffle_zero_ablation"]["value"]["intact"]
    return {"arm": arm, "seed": ckpt.get("seed"), "overall_pass": overall,
            "invariants": results,
            "accuracy_intact_d3": acc,
            "note": "accuracy unread (null) unless overall_pass; quote checker path with any table"}


def make_degenerate(kind: str):
    torch.manual_seed(999)
    m = LatentModel("C")
    if kind == "zero":
        with torch.no_grad():
            for p in m.parameters():
                p.zero_()
    return {"arm": "C", "seed": 999, "steps": 0, "d": D_MODEL,
            "state_dict": {k: v.detach().clone() for k, v in m.state_dict().items()},
            "counters": {} if kind == "untrained" else
            {"latent_forward_passes": 0, "teacher_loss_first50": 0.0, "teacher_loss_final50": 0.0,
             "student_loss_first50": 0.0, "student_loss_final50": 0.0,
             "total_loss_first50": 0.0, "total_loss_final50": 0.0,
             "kd_loss_first50": 0.0, "kd_loss_final50": 0.0}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--arm", default="C")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--out", default="")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        outs = {}
        for kind in ("untrained", "zero"):
            rep = verify_checkpoint(make_degenerate(kind), n=64)
            outs[kind] = rep
            print(f"selftest {kind}: overall_pass={rep['overall_pass']} "
                  f"(must be False) fails={[k for k, v in rep['invariants'].items() if not v['pass']]}")
        ok = all(not outs[k]["overall_pass"] for k in outs)
        print("SELFTEST PASS" if ok else "SELFTEST FAIL (degenerate checkpoint passed!)")
        sys.exit(0 if ok else 1)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    if args.arm:
        ckpt.setdefault("arm", args.arm)
    rep = verify_checkpoint(ckpt, n=args.n)
    rep["seeds_arg"] = args.seeds
    for name, r in rep["invariants"].items():
        print(f"{name}: {'PASS' if r['pass'] else 'FAIL'} value={r['value']} band={r['band']}")
    print(f"overall_pass={rep['overall_pass']}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(rep, indent=1, default=str))
    sys.exit(0 if rep["overall_pass"] else 1)


if __name__ == "__main__":
    main()
