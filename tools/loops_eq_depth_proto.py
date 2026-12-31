"""Loops = depth? Equal-applications decisive test (CPU, research-grade).

Question: can a weight-tied looped block, trained correctly, match distinct
layers at equal block applications? Fixes two flaws of old comparisons:
(1) old virtual-deep arm had loop_loss_weight=0 (only final pass trained);
    here every LOOP arm gets per-pass CE at every exit.
(2) old proto token arm (shared block x6) had no injection / no-norm ablation;
    here LOOP-B is the iter3 winner form (residual + injection + no post-LN).

Task/harness copied from tools/step_jepa_proto.py: values in Z_64, ops
add/sub by 1..15 or multiply by 2..5 (mod 64), exact final-value accuracy.
Train chain depth 1..TRAIN_MAX (regime A: 3, regime B: 6), test at depths
2/3/6/8, n=500/depth, eval sets Random(777000+depth). Same block (pre-norm
causal transformer, ALiBi, d=160 unless DEEP-WIDE), same data stream per
seed/step across arms, 4000 steps, batch 64, lr 3e-3 cosine to 0.1x.

Arms (applications = budget B in {8, 16}, FIXED in training, no randomized
pass depth; test uses the same B applications):
  DEEP            B distinct residual blocks, standard pre-LN residual stack,
                  CE final exit only.
  DEEP-WIDE       matched-params DEEP: distinct blocks at shrunk width
                  (B=8: d=56; B=16: d=40; heads 4, d_ff=4d) so total params
                  approx the LOOP arms. This is the equal-params comparison;
                  DEEP vs LOOP at equal applications is equal-FLOPs.
  LOOP-B          1 shared residual block xB, input injection, NO post-LN,
                  per-pass CE, learned zero-init pass embedding added with x.
                  Form: h0=0; h <- Block(h + x + e_p). (Iter3 winner B-none
                  in tools/loop_inject_proto.py, plus pass embedding.)
  LOOP-PURE       1 shared SKIP-FREE block xB, injection, no post-LN,
                  per-pass CE, h0=x. Form: h <- BlockPure(h + x).
  LOOP-PURE-GATE  LOOP-PURE + proto per-token gate blend. PROTO FORM COPIED
                  EXACTLY from tools/step_jepa_proto.py:126-129,160-167:
                  first pass ungated, later passes
                  g = clamp(W_p h + b_p, 0.05, 1.0)  [B,S,1], zero-init,
                  h = h + g * (inner - h). NOTE: the proto docstring says
                  sigmoid (step_jepa_proto.py:9) but the code has NO sigmoid
                  (line 164) and loop_inject_proto.py:67-75 flagged the same;
                  code is copied, not the docstring. Inner here is
                  BlockPure(h + x) (pure+injection), proto inner was
                  Block(h) (residual, no injection).

Copied origins:
  gen_batch / apply_op   tools/step_jepa_proto.py:48-83 (train depth upper
                         bound parameterised: proto hardcodes randint(1,3))
  encode_tokens          tools/step_jepa_proto.py:132-154
  LoopBlock (pure flag)  tools/loop_inject_proto.py:215-251, itself copied
                         from tools/step_jepa_proto.py:90-118
  LOOP-B iteration       tools/loop_inject_proto.py:281-283,539-570
                         (pure=False, h0=0, inject, postnorm none)
  pass embedding         tools/loop_inject_proto.py:504-508 (zero-init table;
                         here size = budget, all rows trained, fixed passes)
  LOOP-PURE iteration    tools/loop_inject_proto.py:349-358 config shape
                         (pure, h0=x, inject, postnorm none)
  proto gates            tools/step_jepa_proto.py:126-129,163-166

Metrics: exact acc per test depth per arm/budget/seed; LOOP pass curve
(accuracy by pass 1..B on depth-6 tasks); two-input contraction distance at
final pass for LOOP arms (two independent depth-6 batches n=256 row-paired,
mean-pooled over real tokens, Random(424242+6) vs Random(515151+6), as in
loop_inject_proto contraction_diff_inputs but depth 6).

Run:
  CUDA_VISIBLE_DEVICES= .venv/bin/python tools/loops_eq_depth_proto.py \
    --steps 4000 --seeds 0,1,2 --batch 64 --lr 3e-3 --eval-n 500 \
    --budgets 8,16 --train-max 3 --threads 4 --out /tmp/.../r3.json
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time

import torch
from torch import nn
from torch.nn import functional as F

P = 64  # values in Z_64
VOCAB = 85  # 0 BOS, 1 ANS, 2..65 values, 66..68 op types, 69..84 args (0..15)
D_BIG = 160
HEADS = 4
DEEPWIDE_D = {8: 56, 16: 40}  # heads=4, d_ff=4d; total params ~ LOOP arm


def apply_op(v: int, typ: int, arg: int) -> int:
    if typ == 0:
        return (v + arg) % P
    if 1 == typ:
        return (v * arg) % P
    return (v - arg) % P


def gen_batch(rng: random.Random, batch: int, depth: int | None, train_max: int = 3) -> dict:
    """One batch of chains; depth=None samples 1..train_max (proto: 1..3)."""
    rows = []
    for _ in range(batch):
        d = depth if depth is not None else rng.randint(1, train_max)
        v = rng.randrange(P)
        values = [v]
        ops_t, ops_a = [], []
        for _ in range(d):
            typ = rng.randrange(3)
            arg = rng.randint(2, 5) if typ == 1 else rng.randint(1, 15)
            ops_t.append(typ)
            ops_a.append(arg)
            v = apply_op(v, typ, arg)
            values.append(v)
        rows.append((d, values, ops_t, ops_a))
    dmax = max(r[0] for r in rows)
    vals = torch.zeros(batch, dmax + 1, dtype=torch.long)
    ot = torch.zeros(batch, dmax, dtype=torch.long)
    oa = torch.zeros(batch, dmax, dtype=torch.long)
    dep = torch.zeros(batch, dtype=torch.long)
    for i, (d, values, ops_t, ops_a) in enumerate(rows):
        vals[i, : d + 1] = torch.tensor(values)
        dep[i] = d
        if d:
            ot[i, :d] = torch.tensor(ops_t)
            oa[i, :d] = torch.tensor(ops_a)
    return {"values": vals, "op_t": ot, "op_a": oa, "depth": dep, "dmax": dmax}


class LoopBlock(nn.Module):
    """Pre-norm causal transformer block with ALiBi bias (copied form).

    pure=True drops both residual adds: mlp(ln2(attn_out)) skip-free inside.
    """

    def __init__(self, d: int = D_BIG, heads: int = HEADS, d_ff: int | None = None,
                 pure: bool = False) -> None:
        super().__init__()
        self.pure = pure
        self.d, self.heads, self.hd = d, heads, d // heads
        d_ff = 4 * d if d_ff is None else d_ff
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.mlp = nn.Sequential(nn.Linear(d, d_ff), nn.GELU(), nn.Linear(d_ff, d))
        slopes = torch.tensor([2.0 ** (-8 * (i + 1) / heads) for i in range(heads)])
        self.register_buffer("slopes", slopes)

    def forward(self, x: torch.Tensor, key_pad: torch.Tensor) -> torch.Tensor:
        b, s, d = x.shape
        q, kk, v = self.qkv(self.ln1(x)).chunk(3, dim=-1)
        q = q.view(b, s, self.heads, self.hd).transpose(1, 2)
        kk = kk.view(b, s, self.heads, self.hd).transpose(1, 2)
        v = v.view(b, s, self.heads, self.hd).transpose(1, 2)
        idx = torch.arange(s, device=x.device)
        dist = (idx[:, None] - idx[None, :]).clamp(min=0).float()
        bias = -self.slopes.view(-1, 1, 1) * dist.unsqueeze(0)
        future = idx[None, :] > idx[:, None]
        bias = bias.masked_fill(future, -1e4).unsqueeze(0)
        bias = bias + key_pad.view(b, 1, 1, s) * -1e4
        att = torch.softmax((q @ kk.transpose(-1, -2)) / math.sqrt(self.hd) + bias, dim=-1)
        out = (att @ v).transpose(1, 2).reshape(b, s, d)
        att_out = self.proj(out)
        if self.pure:
            return self.mlp(self.ln2(att_out))
        x = x + att_out
        return x + self.mlp(self.ln2(x))


def encode_tokens(batch: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """[BOS, v0, op,arg..., ANS] left-padded; returns (ids, key_pad, ans_pos)."""
    b, dmax = batch["op_t"].shape
    length = 2 * dmax + 3
    ids = torch.zeros(b, length, dtype=torch.long)
    ans_pos, real_len = [], []
    maxlen = int(batch["depth"].max()) * 2 + 3
    for i in range(b):
        d = int(batch["depth"][i])
        toks = [0, int(batch["values"][i, 0]) + 2]
        for t in range(d):
            toks += [66 + int(batch["op_t"][i, t]), 69 + int(batch["op_a"][i, t])]
        toks.append(1)
        real_len.append(len(toks))
        off = maxlen - len(toks)
        ids[i, off : off + len(toks)] = torch.tensor(toks)
        ans_pos.append(off + len(toks) - 1)
    width = ids.shape[1]
    key_pad = torch.ones(b, width)
    for i in range(b):
        start = ans_pos[i] - real_len[i] + 1
        key_pad[i, start : ans_pos[i] + 1] = 0.0
    return ids, key_pad, torch.tensor(ans_pos)


class EqDepthModel(nn.Module):
    def __init__(self, arm: str, budget: int, d: int = D_BIG) -> None:
        super().__init__()
        self.arm, self.budget, self.d = arm, budget, d
        self.emb = nn.Embedding(VOCAB, d)
        self.head = nn.Linear(d, P)
        if arm == "deep" or arm == "deepwide":
            self.blocks = nn.ModuleList(
                LoopBlock(d, pure=False) for _ in range(budget))
            self.block = self.blocks[0]
        elif arm in ("loopb", "looppure", "looppuregate"):
            pure = arm != "loopb"
            self.block = LoopBlock(d, pure=pure)
            self.blocks = nn.ModuleList([self.block])
            if arm == "loopb":
                self.pass_emb = nn.Embedding(budget, d)
                nn.init.zeros_(self.pass_emb.weight)
            if arm == "looppuregate":
                # proto form: TOKEN_PASSES-1 gates, zero-init (step_jepa:126-129)
                self.gates = nn.ModuleList(nn.Linear(d, 1) for _ in range(budget - 1))
                for g in self.gates:
                    nn.init.zeros_(g.weight)
                    nn.init.zeros_(g.bias)
        else:
            raise ValueError(arm)

    def run_states(self, batch: dict) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]:
        ids, key_pad, ans_pos = encode_tokens(batch)
        x = self.emb(ids)
        states: list[torch.Tensor] = []
        if self.arm in ("deep", "deepwide"):
            h = x
            for blk in self.blocks:
                h = blk(h, key_pad)
            states = [h]
        elif self.arm == "loopb":
            h = torch.zeros_like(x)
            for p in range(self.budget):
                h = self.block(h + x + self.pass_emb.weight[p], key_pad)
                states.append(h)
        elif self.arm == "looppure":
            h = x
            for _ in range(self.budget):
                h = self.block(h + x, key_pad)
                states.append(h)
        else:  # looppuregate: proto structure, first pass ungated
            h = self.block(x + x, key_pad)
            states.append(h)
            for p in range(self.budget - 1):
                beta = self.gates[p](h).clamp(0.05, 1.0)  # step_jepa:164, no sigmoid
                inner = self.block(h + x, key_pad)
                h = h + beta * (inner - h)
                states.append(h)
        return states, key_pad, ans_pos

    def forward(self, batch: dict, want_all: bool = False):
        states, _kp, ans_pos = self.run_states(batch)
        bidx = torch.arange(states[0].shape[0])
        logits = [self.head(st[bidx, ans_pos]) for st in states]
        return logits if want_all else logits[-1]


def is_loop(arm: str) -> bool:
    return arm.startswith("loop")


def train_one(arm: str, budget: int, seed: int, steps: int, batch_n: int,
              lr: float, train_max: int) -> EqDepthModel:
    torch.manual_seed(seed)
    if arm == "deepwide":
        d = DEEPWIDE_D[budget]
    else:
        d = D_BIG
    model = EqDepthModel(arm, budget, d=d)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
    for step in range(steps):
        rng = random.Random(seed * 1_000_003 + step)  # identical data across arms
        batch = gen_batch(rng, batch_n, None, train_max=train_max)
        logits = model(batch, want_all=True)
        target = batch["values"][torch.arange(batch_n), batch["depth"]]
        if is_loop(arm):
            loss = sum(F.cross_entropy(lg, target) for lg in logits) / len(logits)
        else:
            loss = F.cross_entropy(logits[-1], target)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 1000 == 0 or step == steps - 1:
            print(f"  {arm} B={budget} seed={seed} step {step} loss {float(loss.detach()):.4f}",
                  flush=True)
    return model


@torch.no_grad()
def eval_acc(model: EqDepthModel, depth: int, n: int, train_max: int,
             batch_n: int = 250) -> float:
    model.eval()
    rng = random.Random(777_000 + depth)  # same eval set every arm/seed (proto)
    correct, left = 0, n
    while left:
        b = min(batch_n, left)
        batch = gen_batch(rng, b, depth, train_max=train_max)
        pred = model(batch).argmax(dim=-1)
        correct += int((pred == batch["values"][:, -1]).sum())
        left -= b
    return correct / n


@torch.no_grad()
def eval_pass_curve(model: EqDepthModel, depth: int, n: int, train_max: int,
                    batch_n: int = 250) -> list[float]:
    """Accuracy after each pass/exit 1..budget on the same eval set."""
    model.eval()
    rng = random.Random(777_000 + depth)
    correct = [0] * model.budget
    left = n
    while left:
        b = min(batch_n, left)
        batch = gen_batch(rng, b, depth, train_max=train_max)
        logits = model(batch, want_all=True)
        target = batch["values"][:, -1]
        for p, lg in enumerate(logits):
            correct[p] += int((lg.argmax(dim=-1) == target).sum())
        left -= b
    return [c / n for c in correct]


def masked_mean(h: torch.Tensor, real_mask: torch.Tensor) -> torch.Tensor:
    w = real_mask.unsqueeze(-1)
    return (h * w).sum(dim=1) / w.sum(dim=1).clamp(min=1.0)


@torch.no_grad()
def contraction_diff(model: EqDepthModel, budget: int, train_max: int,
                     depth: int = 6, n: int = 256) -> dict:
    """Two independent batches, row-paired; pooled final-state distance."""
    model.eval()
    b1 = gen_batch(random.Random(424_242 + depth), n, depth, train_max=train_max)
    b2 = gen_batch(random.Random(515_151 + depth), n, depth, train_max=train_max)
    finals, dists_by_pass = [], []
    pooled = []
    for batch in (b1, b2):
        states, key_pad, _ = model.run_states(batch)
        real = (key_pad == 0.0).float()
        pooled.append([masked_mean(st, real) for st in states])
    dists = [float(torch.linalg.vector_norm(a - b, dim=-1).mean())
             for a, b in zip(pooled[0], pooled[1], strict=True)]
    norms = float(torch.linalg.vector_norm(pooled[0][-1], dim=-1).mean())
    return {
        "dist_by_pass": dists,
        "dist_final": dists[-1],
        "state_norm_final": norms,
        "rel_dist_final": dists[-1] / (norms + 1e-12),
        "n": n, "depth": depth,
    }


def count_params(model: EqDepthModel) -> dict:
    total = sum(p.numel() for p in model.parameters())
    one_block = sum(p.numel() for p in model.block.parameters())
    return {
        "params_total": total,
        "params_one_block": one_block,
        "applications": model.budget,
        "flops_proxy_apps_x_blockparams": model.budget * one_block,
        "d": model.d,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--eval-n", type=int, default=500)
    ap.add_argument("--budgets", default="8,16")
    ap.add_argument("--train-max", type=int, default=3)
    ap.add_argument("--arms", default="deep,deepwide,loopb,looppure,looppuregate")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    budgets = [int(s) for s in args.budgets.split(",") if s.strip()]
    arms_list = [a.strip() for a in args.arms.split(",") if a.strip()]
    torch.set_num_threads(args.threads)
    results: dict = {
        "steps": args.steps, "batch": args.batch, "lr": args.lr, "seeds": seeds,
        "eval_n": args.eval_n, "train_max_depth": args.train_max,
        "test_depths": [2, 3, 6, 8], "budgets": budgets, "arms_list": arms_list,
        "threads": torch.get_num_threads(),
        "fixed_passes_no_sampling": True,
        "runs": {},
    }
    print(f"device=cpu threads={torch.get_num_threads()} steps={args.steps} seeds={seeds} "
          f"budgets={budgets} train_max={args.train_max} arms={arms_list}", flush=True)
    wall0 = time.time()
    for budget in budgets:
        for seed in seeds:
            for arm in arms_list:
                t0 = time.time()
                print(f"[{arm} B={budget} seed={seed}] training...", flush=True)
                model = train_one(arm, budget, seed, args.steps, args.batch,
                                  args.lr, args.train_max)
                pc = count_params(model)
                accs = {str(d): eval_acc(model, d, args.eval_n, args.train_max)
                        for d in (2, 3, 6, 8)}
                curve = None
                contr = None
                if is_loop(arm):
                    curve = eval_pass_curve(model, 6, args.eval_n, args.train_max)
                    contr = contraction_diff(model, budget, args.train_max)
                row = {
                    **pc, "accuracy": accs, "pass_curve_d6": curve,
                    "contraction_diff_d6": contr,
                    "seconds": round(time.time() - t0, 1),
                }
                key = f"{arm}|B={budget}|seed={seed}"
                results["runs"][key] = row
                print(f"[{key}] params={pc['params_total']} d={pc['d']} acc={accs} "
                      f"{row['seconds']}s", flush=True)
                if curve is not None:
                    print(f"  pass_curve_d6={[round(c, 3) for c in curve]}", flush=True)
                    print(f"  contr final={contr['dist_final']:.4f} rel={contr['rel_dist_final']:.4f} "
                          f"norm={contr['state_norm_final']:.2f}", flush=True)
                results["wall_seconds_so_far"] = round(time.time() - wall0, 1)
                if args.out:
                    with open(args.out, "w") as fh:
                        json.dump(results, fh, indent=2)
    # means
    means: dict = {}
    for budget in budgets:
        for arm in arms_list:
            rows = [results["runs"][f"{arm}|B={budget}|seed={s}"]
                    for s in seeds if f"{arm}|B={budget}|seed={s}" in results["runs"]]
            if not rows:
                continue
            m = {str(d): round(sum(r["accuracy"][str(d)] for r in rows) / len(rows), 4)
                 for d in (2, 3, 6, 8)}
            entry = {"mean_accuracy": m, "n_seeds": len(rows),
                     "params_total": rows[0]["params_total"], "d": rows[0]["d"],
                     "flops_proxy": rows[0]["flops_proxy_apps_x_blockparams"]}
            if rows[0]["pass_curve_d6"] is not None:
                entry["mean_pass_curve_d6"] = [
                    round(sum(r["pass_curve_d6"][p] for r in rows) / len(rows), 4)
                    for p in range(budget)]
                entry["mean_contraction_final"] = round(
                    sum(r["contraction_diff_d6"]["dist_final"] for r in rows) / len(rows), 4)
                entry["mean_contraction_rel_final"] = round(
                    sum(r["contraction_diff_d6"]["rel_dist_final"] for r in rows) / len(rows), 4)
            means[f"{arm}|B={budget}"] = entry
            print(f"[MEAN {arm} B={budget}] acc={m} params={entry['params_total']} "
                  f"proxy={entry['flops_proxy']}", flush=True)
    results["means"] = means
    results["wall_seconds_total"] = round(time.time() - wall0, 1)
    print("RESULT_JSON " + json.dumps(results), flush=True)
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(results, fh, indent=2)


if __name__ == "__main__":
    main()
