"""Ultra-adaptive loops: model itself decides per-token passes to spend (CPU proto).

Base loop form = B-none from tools/loop_inject_proto.py (iter3 winner), also
LOOP-B-minus-pass-embedding form in tools/loops_eq_depth_proto.py:
residual block + input injection, NO post-LN, h0=0:
    h <- Block(h + x)   repeated, x = token embedding of whole sequence.

Task/harness copied (gen_batch/apply_op/encode_tokens/LoopBlock) from
tools/loops_eq_depth_proto.py: values in Z_64, ops add/sub 1..15, mul 2..5.
Train chain depths 1..3 MIXED per row (rng.randint(1,3), so depth-1 easy
examples are present for adaptivity to exploit), test depths 2/3/6/8, n=500/depth,
eval sets Random(777000+depth). Same block (pre-norm causal, ALiBi, d=160),
same data stream Random(seed*1000003+step), 4000 steps, batch 64, lr 3e-3 cosine
to 0.1x, AdamW wd=0, clip 1.0, seeds 0,1. MAX_PASSES=8 everywhere.

Arms:
  FIXED-8  B-none, train fixed 8 passes, per-pass CE (mean over passes);
           eval at pass 8 + full curve 1..8 (the fixed frontier).
  ADAPT    Same backbone + router head (Linear(d,1) on hidden state, read at the
           ANS token position: the sole supervised/decision token; chain depth is
           a per-example property, so per-sequence halting at ANS is the
           well-posed version here -- other positions have no target and ANS is
           last, so its exit cannot change any other token's state. Router head
           is still a per-token Linear applied to h_t at ANS.)
           Router form (exact): hazard/ACT halting.
             p_t = sigmoid(router(h_t[ANS]))        t=1..8
             alive_1 = 1; alive_t = prod_{s<t}(1-p_s)
             w_t = alive_t * p_t  (t<8);  w_8 = alive_8   (forced exit at max)
             sum_t w_t = 1 exactly.
           Training loss (per example, then batch mean):
             L = sum_t w_t * CE_t  +  lambda * E_passes,
             E_passes = sum_t alive_t          (= sum_t t*w_t)
           lambda is a FIXED external constant from the CLI (never a parameter;
           the model cannot learn it away -- past failure: learned
           self-hyperparameters collapsed to the floor). CE scale: starts ~ln64
           =4.16, per-pass CE gaps early in training are >>0.02 nats, late
           gaps for depth<=3 chains are <0.02, so lambda=0.02 prices one extra
           pass at 0.02 nats of CE -- cheap early, decisive only once a pass
           stops helping. Swept {0.01,0.02,0.03} for the frontier.
           Eval rule (deterministic): exit at first t with p_t >= threshold
           (primary 0.5), else 8. Training computes all 8 passes (weights are
           the differentiable surrogate); eval exits are exact for the ANS token
           by the argument above. FLOPs proxy = mean_passes * params, not wall.
           Router zero-init (weight+bias 0 => p_t=0.5 at init), created LAST so
           backbone init for a given seed is identical to FIXED-8.
  ORACLE   FIXED-8 model evaluated with exit at pass = true chain depth
           (min(depth,8); test depths <=8 so the cap-16 never binds). Upper
           bound on allocation headroom, no extra training.

Metrics per arm: acc by test depth at natural stopping; mean passes overall
(equal mix of depths 2/3/6/8) and per depth; FLOPs proxy; FIXED pass curve;
ADAPT exit histogram, frac exit@1, passes-vs-depth Pearson r (pooled examples
over depths 2/3/6/8), exit-vs-oracle exact-match rate and MAE.

Run:
  CUDA_VISIBLE_DEVICES= .venv/bin/python tools/adaptive_loop_proto.py \
    --steps 4000 --seeds 0,1 --batch 64 --lams 0.01,0.02,0.03 \
    --eval-n 500 --threads 4 --out /tmp/adaptive_loop.json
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
VOCAB = 85  # 0 BOS, 1 ANS, 2..65 values, 66..68 ops, 69..84 args
D = 160
HEADS = 4
MAX_PASSES = 8
TEST_DEPTHS = (2, 3, 6, 8)
THRESHOLDS = (0.3, 0.5, 0.7, 0.9, 0.99)


def apply_op(v: int, typ: int, arg: int) -> int:
    if typ == 0:
        return (v + arg) % P
    if typ == 1:
        return (v * arg) % P
    return (v - arg) % P


def gen_batch(rng: random.Random, batch: int, depth: int | None, train_max: int = 3) -> dict:
    """Copied from loops_eq_depth_proto: depth=None samples 1..train_max per row."""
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
    """Pre-norm causal block, ALiBi (copied). Residual form only (pure=False)."""

    def __init__(self, d: int = D, heads: int = HEADS) -> None:
        super().__init__()
        self.d, self.heads, self.hd = d, heads, d // heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        slopes = torch.tensor([2.0 ** (-8 * (i + 1) / heads) for i in range(heads)])
        self.register_buffer("slopes", slopes)

    def attn_bias(self, key_pad: torch.Tensor) -> torch.Tensor:
        # Identical tensor to the proto's per-pass bias; hoisted out of the pass
        # loop (same for every pass) purely to save redundant construction.
        b, s = key_pad.shape
        idx = torch.arange(s, device=key_pad.device)
        dist = (idx[:, None] - idx[None, :]).clamp(min=0).float()
        bias = -self.slopes.view(-1, 1, 1) * dist.unsqueeze(0)
        future = idx[None, :] > idx[:, None]
        bias = bias.masked_fill(future, -1e4).unsqueeze(0)
        return bias + key_pad.view(b, 1, 1, s) * -1e4

    def forward(self, x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        b, s, d = x.shape
        q, kk, v = self.qkv(self.ln1(x)).chunk(3, dim=-1)
        q = q.view(b, s, self.heads, self.hd).transpose(1, 2)
        kk = kk.view(b, s, self.heads, self.hd).transpose(1, 2)
        v = v.view(b, s, self.heads, self.hd).transpose(1, 2)
        att = torch.softmax((q @ kk.transpose(-1, -2)) / math.sqrt(self.hd) + bias, dim=-1)
        out = (att @ v).transpose(1, 2).reshape(b, s, d)
        x = x + self.proj(out)
        return x + self.mlp(self.ln2(x))


def encode_tokens(batch: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """[BOS, v0, op,arg..., ANS] left-padded; copied from loops_eq_depth_proto."""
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


class BNoneModel(nn.Module):
    """h0=0; h <- Block(h+x) (residual + injection, no post-LN, no pass emb).

    adaptive=True adds router Linear(d,1) created last, zero-init.
    forward returns (logits[T,B,P], halt_p[T,B] or None).
    """

    def __init__(self, adaptive: bool) -> None:
        super().__init__()
        self.adaptive = adaptive
        self.emb = nn.Embedding(VOCAB, D)
        self.block = LoopBlock()
        self.head = nn.Linear(D, P)
        if adaptive:
            self.router = nn.Linear(D, 1)
            nn.init.zeros_(self.router.weight)
            nn.init.zeros_(self.router.bias)

    def forward(self, batch: dict):
        ids, key_pad, ans_pos = encode_tokens(batch)
        x = self.emb(ids)
        bidx = torch.arange(ids.shape[0])
        bias = self.block.attn_bias(key_pad)
        h = torch.zeros_like(x)
        logits, halts = [], []
        for _ in range(MAX_PASSES):
            h = self.block(h + x, bias)
            ans_h = h[bidx, ans_pos]
            logits.append(self.head(ans_h))
            if self.adaptive:
                halts.append(torch.sigmoid(self.router(ans_h)).squeeze(-1))
        return logits, (halts if self.adaptive else None)


def adapt_weights(halts: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """halts[T,B] -> w[T,B] exit weights (sum=1/example), e_passes[B]. Exact hazard rule."""
    ws, alive, e_passes = [], torch.ones_like(halts[0]), torch.zeros_like(halts[0])
    for t, p in enumerate(halts):
        e_passes = e_passes + alive
        if t == len(halts) - 1:
            ws.append(alive)
        else:
            ws.append(alive * p)
            alive = alive * (1.0 - p)
    return torch.stack(ws), e_passes


def train_one(kind: str, lam: float, seed: int, steps: int, batch_n: int, lr: float) -> BNoneModel:
    torch.manual_seed(seed)
    model = BNoneModel(adaptive=(kind == "adapt"))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
    ep_hist: list[float] = []
    for step in range(steps):
        rng = random.Random(seed * 1_000_003 + step)  # identical data stream all arms
        batch = gen_batch(rng, batch_n, None, train_max=3)
        logits, halts = model(batch)
        target = batch["values"][torch.arange(batch_n), batch["depth"]]
        ce = torch.stack([F.cross_entropy(lg, target, reduction="none") for lg in logits])  # [T,B]
        if kind == "fixed":
            loss = ce.mean()
        else:
            w, e_passes = adapt_weights(halts)
            loss = (w * ce).sum(dim=0).mean() + lam * e_passes.mean()
            if step >= steps - 100:
                ep_hist.append(float(e_passes.detach().mean()))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 250 == 0 or step == steps - 1:
            extra = f" lam={lam} Epasses~{ep_hist[-1]:.2f}" if (kind == "adapt" and ep_hist) else ""
            print(f"  {kind} seed={seed} step {step} loss {float(loss.detach()):.4f}{extra}", flush=True)
    if kind == "adapt":
        model.train_e_passes_last100 = sum(ep_hist) / len(ep_hist) if ep_hist else None
    return model


@torch.no_grad()
def pass_data(model: BNoneModel, depth: int, n: int, batch_n: int = 250):
    """Per depth: correct[T] counts, correct matrix [n,T] bool, halt p [n,T] or None."""
    model.eval()
    rng = random.Random(777_000 + depth)  # same eval set every arm/seed (proto)
    corr_mats, halt_mats = [], []
    left = n
    while left:
        b = min(batch_n, left)
        batch = gen_batch(rng, b, depth, train_max=3)
        logits, halts = model(batch)
        target = batch["values"][:, -1]
        corr_mats.append(torch.stack([(lg.argmax(-1) == target) for lg in logits], dim=1))
        if halts is not None:
            halt_mats.append(torch.stack(halts, dim=1))
        left -= b
    correct = torch.cat(corr_mats)  # [n,T]
    haltp = torch.cat(halt_mats) if halt_mats else None  # [n,T]
    return correct, haltp


def exits_at_threshold(haltp: torch.Tensor, thr: float) -> torch.Tensor:
    """First pass (1..8) with p_t>=thr, else 8. Returns [n] long."""
    hit = haltp >= thr
    has = hit.any(dim=1)
    first = hit.float().argmax(dim=1) + 1  # 0-indexed argmax -> pass number; valid only if has
    ex = torch.where(has, first, torch.full_like(first, MAX_PASSES))
    return ex.long()


def pearson(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    vx = sum((a - mx) ** 2 for a in xs)
    vy = sum((b - my) ** 2 for b in ys)
    return cov / math.sqrt(vx * vy) if vx > 0 and vy > 0 else 0.0


def summarize_fixed(data: dict) -> dict:
    """data: depth->correct[n,T]. Returns curve per depth, acc@8, oracle."""
    out = {"curve": {}, "acc_pass8": {}, "oracle": {}}
    for d, correct in data.items():
        out["curve"][str(d)] = [round(float(correct[:, t].float().mean()), 4) for t in range(MAX_PASSES)]
        out["acc_pass8"][str(d)] = out["curve"][str(d)][-1]
        op = min(d, MAX_PASSES)
        out["oracle"][str(d)] = round(float(correct[:, op - 1].float().mean()), 4)
    out["oracle_mean_passes_per_depth"] = {str(d): min(d, MAX_PASSES) for d in data}
    return out


def summarize_adapt(data: dict, thr: float) -> dict:
    """data: depth->(correct[n,T], haltp[n,T]). Natural-stopping summary at thr."""
    acc, meanp, hist_all, xs, ys = {}, {}, [0] * MAX_PASSES, [], []
    exact, mae_sum, tot = 0, 0.0, 0
    for d, (correct, haltp) in data.items():
        ex = exits_at_threshold(haltp, thr)  # [n] 1..8
        picked = correct[torch.arange(len(ex)), ex - 1]
        acc[str(d)] = round(float(picked.float().mean()), 4)
        meanp[str(d)] = round(float(ex.float().mean()), 3)
        for e in ex.tolist():
            hist_all[e - 1] += 1
        xs.extend([d] * len(ex))
        ys.extend(ex.tolist())
        oracle = min(d, MAX_PASSES)
        exact += int((ex == oracle).sum())
        mae_sum += float((ex - oracle).abs().float().sum())
        tot += len(ex)
    overall_mean = round(float(sum(meanp.values()) / len(meanp)), 3)
    # overall mean passes = pooled mean (equal n per depth -> same as mean of per-depth means)
    pooled = sum(ys) / len(ys) if ys else 0.0
    return {
        "threshold": thr,
        "acc": acc,
        "mean_passes_per_depth": meanp,
        "mean_passes_overall": round(pooled, 3),
        "exit_histogram_overall": hist_all,
        "frac_exit_pass1": round(hist_all[0] / tot, 4) if tot else 0.0,
        "passes_vs_depth_pearson_r": round(pearson(xs, ys), 4),
        "exit_eq_oracle_frac": round(exact / tot, 4) if tot else 0.0,
        "exit_mae_vs_oracle": round(mae_sum / tot, 3) if tot else 0.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--eval-n", type=int, default=500)
    ap.add_argument("--lams", default="0.01,0.02,0.03")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    lams = [float(s) for s in args.lams.split(",") if s.strip()]
    torch.set_num_threads(args.threads)
    results: dict = {
        "steps": args.steps, "batch": args.batch, "lr": args.lr, "seeds": seeds,
        "eval_n": args.eval_n, "max_passes": MAX_PASSES, "test_depths": list(TEST_DEPTHS),
        "train_depths": "1..3 mixed per row", "lams": lams, "threads": torch.get_num_threads(),
        "base_form": "B-none: residual block + input injection, no post-LN, h0=0, h<-Block(h+x)",
        "router_form": "hazard ACT: p_t=sigmoid(router(h_t[ANS])); alive_1=1, alive_t=prod_{s<t}(1-p_s); "
                       "w_t=alive_t*p_t (t<8), w_8=alive_8; L=sum_t w_t*CE_t + lam*sum_t alive_t; "
                       "eval exit first p_t>=thr else 8; lam fixed external, never learned",
        "runs": {},
    }
    wall0 = time.time()
    print(f"cpu threads={torch.get_num_threads()} steps={args.steps} seeds={seeds} lams={lams}", flush=True)

    def save() -> None:
        results["wall_seconds_so_far"] = round(time.time() - wall0, 1)
        if args.out:
            with open(args.out, "w") as fh:
                json.dump(results, fh, indent=2)

    for seed in seeds:
        # FIXED-8 (also supplies ORACLE eval)
        t0 = time.time()
        print(f"[fixed8 seed={seed}] training...", flush=True)
        model = train_one("fixed", 0.0, seed, args.steps, args.batch, args.lr)
        npar = sum(p.numel() for p in model.parameters())
        data = {d: pass_data(model, d, args.eval_n)[0] for d in TEST_DEPTHS}
        summ = summarize_fixed(data)
        key = f"fixed8|seed={seed}"
        results["runs"][key] = {"params": npar, "flops_proxy_pass8": npar * MAX_PASSES,
                                **summ, "seconds": round(time.time() - t0, 1)}
        print(f"[{key}] params={npar} acc8={summ['acc_pass8']} oracle={summ['oracle']} "
              f"{results['runs'][key]['seconds']}s", flush=True)
        print(f"  curve_d6={[round(c,3) for c in summ['curve']['6']]}", flush=True)
        save()
        # ADAPT per lambda
        for lam in lams:
            t0 = time.time()
            print(f"[adapt lam={lam} seed={seed}] training...", flush=True)
            amodel = train_one("adapt", lam, seed, args.steps, args.batch, args.lr)
            npar_a = sum(p.numel() for p in amodel.parameters())
            adata = {}
            for d in TEST_DEPTHS:
                correct, haltp = pass_data(amodel, d, args.eval_n)
                adata[d] = (correct, haltp)
            thr_summaries = {str(thr): summarize_adapt(adata, thr) for thr in THRESHOLDS}
            prim = thr_summaries["0.5"]
            key_a = f"adapt|lam={lam}|seed={seed}"
            results["runs"][key_a] = {
                "params": npar_a,
                "lam": lam,
                "train_e_passes_last100": getattr(amodel, "train_e_passes_last100", None),
                "flops_proxy_primary": round(npar_a * prim["mean_passes_overall"], 1),
                "by_threshold": thr_summaries,
                "seconds": round(time.time() - t0, 1),
            }
            print(f"[{key_a}] params={npar_a} thr0.5 acc={prim['acc']} "
                  f"meanpasses={prim['mean_passes_overall']} perdepth={prim['mean_passes_per_depth']} "
                  f"r={prim['passes_vs_depth_pearson_r']} frac1={prim['frac_exit_pass1']} "
                  f"{results['runs'][key_a]['seconds']}s", flush=True)
            save()

    # Seed means for the primary operating points
    means: dict = {}
    frows = [results["runs"][f"fixed8|seed={s}"] for s in seeds if f"fixed8|seed={s}" in results["runs"]]
    if frows:
        means["fixed8"] = {
            "acc_pass8": {str(d): round(sum(r["acc_pass8"][str(d)] for r in frows) / len(frows), 4) for d in TEST_DEPTHS},
            "oracle_acc": {str(d): round(sum(r["oracle"][str(d)] for r in frows) / len(frows), 4) for d in TEST_DEPTHS},
            "curve_d6": [round(sum(r["curve"]["6"][t] for r in frows) / len(frows), 4) for t in range(MAX_PASSES)],
            "curve_d8": [round(sum(r["curve"]["8"][t] for r in frows) / len(frows), 4) for t in range(MAX_PASSES)],
            "params": frows[0]["params"],
        }
    for lam in lams:
        rows = [results["runs"][f"adapt|lam={lam}|seed={s}"] for s in seeds
                if f"adapt|lam={lam}|seed={s}" in results["runs"]]
        if not rows:
            continue
        entry = {"params": rows[0]["params"], "by_threshold": {}}
        for thr in THRESHOLDS:
            rs = [r["by_threshold"][str(thr)] for r in rows]
            entry["by_threshold"][str(thr)] = {
                "acc": {str(d): round(sum(x["acc"][str(d)] for x in rs) / len(rs), 4) for d in TEST_DEPTHS},
                "mean_passes_overall": round(sum(x["mean_passes_overall"] for x in rs) / len(rs), 3),
                "mean_passes_per_depth": {str(d): round(sum(x["mean_passes_per_depth"][str(d)] for x in rs) / len(rs), 3) for d in TEST_DEPTHS},
                "passes_vs_depth_pearson_r": round(sum(x["passes_vs_depth_pearson_r"] for x in rs) / len(rs), 4),
                "frac_exit_pass1": round(sum(x["frac_exit_pass1"] for x in rs) / len(rs), 4),
                "exit_eq_oracle_frac": round(sum(x["exit_eq_oracle_frac"] for x in rs) / len(rs), 4),
                "exit_mae_vs_oracle": round(sum(x["exit_mae_vs_oracle"] for x in rs) / len(rs), 3),
                "exit_histogram_overall_per_seed_avg": [round(sum(x["exit_histogram_overall"][t] for x in rs) / len(rs), 1) for t in range(MAX_PASSES)],
            }
        means[f"adapt|lam={lam}"] = entry
    results["means"] = means
    results["wall_seconds_total"] = round(time.time() - wall0, 1)
    print("MEANS " + json.dumps(means), flush=True)
    print("RESULT_JSON " + json.dumps(results), flush=True)
    save()


if __name__ == "__main__":
    main()
