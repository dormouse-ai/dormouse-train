"""LOOP-H CPU stability prescreen (RESEARCH50-loops-scale.md SS5.1/SS5.2/SS6).

Spec form, exactly: prelude 2 untied blocks -> e; q = RMSNorm(e) (per token, the
reused proto RMSNorm with unit-init gain); s0 = 0; for t=1..R:
zeta_t = Qq(s_{t-1}) + q with Qq h = h - (<h,q>/||q||^2) q (OrthoInj, Lambda=I);
s_t = Core(zeta_t) (4 tied residual pre-norm blocks, applied in order each
recurrence); p = Coda(s_R) (2 untied blocks + head). R ~ capped
log-normal-Poisson per microbatch (mean 3, sigma 0.5, cap 32, min 1).
Loss = CE at final pass only (no per-pass CE calls in the training path).
Backward: TBPTT detach before the last b=2 recurrences (SS6: "Backward through
last 2 recurrences; earlier states detached"); detach does not change forward
values. No post-LN on carried state, no spectral cap, no sandwich norms.

Reuse vs new: backbone/harness imported from tools/loop_inject_proto.py
(LoopBlock residual pre-norm block, RMSNorm, gen_batch/masked_mean data
harness, LoopInjectModel.encode_tokens inherited). New here: LOOP-H topology
(2+4+2 resident = 8 distinct blocks), OrthoInj recurrence, PLN(mean3,cap32)
sampler, final-only CE, and the prescreen probes (state-RMS curve, pass-curve
CE, TBPTT grad-window smoke, OrthoInj dot probe, two-input distance).

Task caps this prescreen at steps<=600, seed 0 only (spec SS5.1 says 4000
steps, seeds 0,1; that longer run is NOT claimed here). Accuracy is not a
gate (SS5.1). "BPB" numbers are synthetic-task CE/ln2 (one target token per
row), labelled bits; this is a stability prescreen, not a real-text BPB run.

Run: .venv/bin/python tools/loop_h_proto.py --steps 600 --seed 0 --threads 8
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import Counter

import torch
from loop_inject_proto import VOCAB, LoopBlock, LoopInjectModel, RMSNorm, gen_batch, masked_mean
from loop_inject_proto import P as VOCAB_P
from torch import nn
from torch.nn import functional as F

SIGMA = 0.5
MEAN_R = 3.0
CAP_R = 32
TBPTT_B = 2
PASS_POINTS = (1, 2, 3, 4, 8, 16, 32)


def sample_pln(rng: random.Random) -> int:
    """Capped log-normal-Poisson: lam=lognormal(mean=3, sigma=0.5), R~Poisson(lam), clamp [1,32]."""
    lam = math.exp(rng.gauss(math.log(MEAN_R) - 0.5 * SIGMA * SIGMA, SIGMA))
    lim = math.exp(-lam)
    prod, k = 1.0, 0
    while k <= 64:
        prod *= rng.random()
        if prod <= lim:
            break
        k += 1
    return min(CAP_R, max(1, k))


class LoopHModel(LoopInjectModel):
    """2+4+2 resident LOOP-H. Inherits encode_tokens (uses only self.emb).

    fern_anchor=False: OrthoInj control (unchanged). True: FERN zero-homogeneous
    anchor replaces the injection: zeta_t = x0 + rms(x0)*W_h*RMSNorm_bare(h_{t-1}),
    x0=e (prelude output), h_0=0 (so zeta_1=x0), W_h zero-init (created last so
    common init order/RNG matches the control).
    """

    def __init__(self, d: int = 160, fern_anchor: bool = False) -> None:
        nn.Module.__init__(self)
        self.d = d
        self.fern_anchor = fern_anchor
        self.emb = nn.Embedding(VOCAB, d)
        self.prelude = nn.ModuleList([LoopBlock(d) for _ in range(2)])
        self.core = nn.ModuleList([LoopBlock(d) for _ in range(4)])
        self.coda = nn.ModuleList([LoopBlock(d) for _ in range(2)])
        self.inj_norm = RMSNorm(d)
        self.head = nn.Linear(d, VOCAB_P)
        if fern_anchor:
            self.fern_wh = nn.Linear(d, d, bias=False)
            nn.init.zeros_(self.fern_wh.weight)
        self.counters: Counter = Counter()
        self.orth_max_rel = 0.0

    def fern_anchor_fn(self, x0: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        rms0 = torch.sqrt((x0 * x0).mean(dim=-1, keepdim=True))
        norm_h = h * torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
        return x0 + rms0 * self.fern_wh(norm_h)

    def run_recurrences(
        self, e: torch.Tensor, key_pad: torch.Tensor, passes: int, tbptt: bool = True
    ) -> list[torch.Tensor]:
        q = self.inj_norm(e)
        s = torch.zeros_like(e)
        denom = (q * q).sum(dim=-1, keepdim=True).clamp(min=1e-12)
        states: list[torch.Tensor] = []
        for t in range(passes):
            if tbptt and passes > TBPTT_B and t == passes - TBPTT_B:
                s = s.detach()
                if self.training:
                    self.counters["tbptt_detach"] += 1
            if self.fern_anchor:
                if self.training:
                    self.counters["anchor_applied"] += 1
                zeta = self.fern_anchor_fn(e, s)
            else:
                coeff = (s * q).sum(dim=-1, keepdim=True) / denom
                orth = s - coeff * q  # Qq s
                with torch.no_grad():
                    rel = (orth.detach() * q).sum(dim=-1).abs() / denom.squeeze(-1)
                    self.orth_max_rel = max(self.orth_max_rel, float(rel.max()))
                zeta = orth + q
            for blk in self.core:
                zeta = blk(zeta, key_pad)
            s = zeta
            states.append(s)
        return states

    def apply_coda_head(self, s: torch.Tensor, key_pad: torch.Tensor, ans_pos: torch.Tensor):
        h = s
        for blk in self.coda:
            h = blk(h, key_pad)
        bidx = torch.arange(h.shape[0], device=h.device)
        return self.head(h[bidx, ans_pos])

    def forward(self, batch, passes: int, tbptt: bool = True):
        ids, key_pad, ans_pos = self.encode_tokens(batch)
        e = self.emb(ids)
        for blk in self.prelude:
            e = blk(e, key_pad)
        states = self.run_recurrences(e, key_pad, passes, tbptt=tbptt)
        return states, key_pad, ans_pos


@torch.no_grad()
def eval_probes(model: LoopHModel, n: int = 256, depth: int = 3) -> dict:
    model.eval()
    model.orth_max_rel = 0.0
    batch = gen_batch(random.Random(777_000 + depth), n, depth)
    ids, key_pad, ans_pos = model.encode_tokens(batch)
    e = model.emb(ids)
    for blk in model.prelude:
        e = blk(e, key_pad)
    states = model.run_recurrences(e, key_pad, 32, tbptt=False)
    real = key_pad == 0.0
    rms_curve = []
    for st in states:
        m = st[real]
        rms_curve.append(float(torch.sqrt((m * m).mean())))
    target = batch["values"][:, -1]
    curve: dict[str, dict] = {}
    for p in PASS_POINTS:
        logits = model.apply_coda_head(states[p - 1], key_pad, ans_pos)
        ce = float(F.cross_entropy(logits, target.to(logits.device)))
        acc = float((logits.argmax(dim=-1) == target.to(logits.device)).float().mean())
        curve[str(p)] = {"ce": ce, "bits": ce / math.log(2.0), "acc": acc}
    # two-input relative distance at P32 (pooled states, row-paired independent batch)
    batch2 = gen_batch(random.Random(888_000 + depth), n, depth)
    ids2, kp2, _ = model.encode_tokens(batch2)
    e2 = model.emb(ids2)
    for blk in model.prelude:
        e2 = blk(e2, kp2)
    states2 = model.run_recurrences(e2, kp2, 32, tbptt=False)
    realf = real.float()
    pa = masked_mean(states[-1], realf)
    pb = masked_mean(states2[-1], (kp2 == 0.0).float())
    dist = float(torch.linalg.vector_norm(pa - pb, dim=-1).mean())
    norm_a = float(torch.linalg.vector_norm(pa, dim=-1).mean())
    out: dict = {
        "rms_by_pass": {str(i + 1): rms_curve[i] for i in range(32)},
        "rms_ratio_32_3": rms_curve[31] / rms_curve[2],
        "rms_ratio_32_8": rms_curve[31] / rms_curve[7],
        "pass_curve": curve,
        "orth_max_rel_dot": model.orth_max_rel,
        "two_input_rel_dist_p32": dist / (norm_a + 1e-12),
        "all_finite": all(bool(torch.isfinite(st).all()) for st in states),
    }
    if getattr(model, "fern_anchor", False):
        h_ref = states[-1].detach()
        base = model.fern_anchor_fn(e, h_ref)
        scale_dev = {}
        for alpha in (0.25, 0.5, 2.0, 4.0):
            dev = (model.fern_anchor_fn(e, alpha * h_ref) - base).abs()
            scale_dev[str(alpha)] = float(dev.max())
        out["anchor_scale_invariance_maxabs"] = scale_dev
    return out


def tbptt_smoke(model: LoopHModel, seed: int = 0) -> dict:
    """R=6, train mode: grad(s4) must be 0/None (before window), grad(s5) nonzero."""
    model.train()
    model.zero_grad(set_to_none=True)
    batch = gen_batch(random.Random(seed * 1_000_003 + 999_999), 32, 3)
    ids, key_pad, ans_pos = model.encode_tokens(batch)
    e = model.emb(ids)
    for blk in model.prelude:
        e = blk(e, key_pad)
    states = model.run_recurrences(e, key_pad, 6, tbptt=True)
    for st in states:
        st.retain_grad()
    logits = model.apply_coda_head(states[-1], key_pad, ans_pos)
    loss = F.cross_entropy(logits, batch["values"][:, -1].to(logits.device))
    loss.backward()
    model.zero_grad(set_to_none=True)

    def gn(i: int) -> float:
        g = states[i].grad
        return 0.0 if g is None else float(g.norm())

    return {
        "grad_norm_s4_before_window": gn(3),
        "grad_norm_s5_in_window": gn(4),
        "pass": bool(gn(3) == 0.0 and gn(4) > 0.0),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--eval-n", type=int, default=256)
    ap.add_argument("--out", default="")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--wall-cap-min", type=float, default=0.0)
    ap.add_argument("--ckpt-dir", default="")
    ap.add_argument("--ckpt-every", type=int, default=500)
    ap.add_argument("--fern-anchor", action="store_true")
    args = ap.parse_args()
    if args.steps > 600 and args.device != "cuda":
        raise SystemExit(
            "prescreen cap: --steps <= 600 on CPU (task gate; spec 4000-step run not claimed)"
        )
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("cuda requested but not available")
    # CPU prescreen: <=8 threads. GPU decisive: <=4 threads (dataload/gen only).
    torch.set_num_threads(max(1, min(4 if device == "cuda" else 8, args.threads)))
    torch.manual_seed(args.seed)
    model = LoopHModel(fern_anchor=args.fern_anchor).to(device)
    npar = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.1)
    hist: Counter = Counter()
    nan_seen = False
    last_loss = float("nan")
    t0 = time.time()
    print(
        f"LOOP-H prescreen seed={args.seed} steps={args.steps} batch={args.batch} "
        f"threads={torch.get_num_threads()} params={npar} resident_blocks=8 (2+4+2)",
        flush=True,
    )
    for step in range(args.steps):
        rng = random.Random(args.seed * 1_000_003 + step)
        batch = gen_batch(rng, args.batch, None)
        passes = sample_pln(random.Random(args.seed * 999_983 + step))
        hist[passes] += 1
        model.train()
        states, key_pad, ans_pos = model(batch, passes=passes, tbptt=True)
        logits = model.apply_coda_head(states[-1], key_pad, ans_pos)
        target = batch["values"][torch.arange(args.batch), batch["depth"]].to(device)
        loss = F.cross_entropy(logits, target)  # final-pass CE only; no per-pass CE calls
        model.counters["final_ce_calls"] += 1
        model.counters["per_pass_ce_calls"] += 0
        last_loss = float(loss.detach())
        if not bool(torch.isfinite(loss)):
            nan_seen = True
            print(f"NONFINITE loss at step {step}: {float(loss.detach())}", flush=True)
            break
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 100 == 0 or step == args.steps - 1:
            print(f"  step {step} R={passes} loss {float(loss.detach()):.4f}", flush=True)
        if args.ckpt_dir and (step + 1) % args.ckpt_every == 0:
            import os

            os.makedirs(args.ckpt_dir, exist_ok=True)
            torch.save(model.state_dict(), f"{args.ckpt_dir}/ckpt_step{step + 1}.pt")
            print(f"  CKPT step {step + 1} wall {time.time() - t0:.1f}s", flush=True)
            over_cap = args.wall_cap_min > 0 and (time.time() - t0) > args.wall_cap_min * 60.0
            if over_cap and step + 1 < args.steps:
                print(f"  WALLCAP at checkpoint step {step + 1}; stopping partial", flush=True)
                break
    wall = time.time() - t0
    reached = sum(hist.values())
    mean_r = sum(k * v for k, v in hist.items()) / max(reached, 1)
    probes = eval_probes(model, n=args.eval_n, depth=3)
    smoke = tbptt_smoke(model, seed=args.seed)
    result = {
        "form": (
            "LOOP-H SS6 + FERN anchor: zeta_t=x0+rms(x0)*W_h*RMSNorm(h_{t-1}), x0=e, W_h zero-init"
            if args.fern_anchor
            else "LOOP-H SS6: 2 prelude + 4 tied core + 2 coda; OrthoInj zeta=Qq(s)+q, "
            "q=RMSNorm(e), s0=0; PLN mean3 sigma0.5 cap32; TBPTT last2; final-only CE"
        ),
        "fern_anchor": bool(args.fern_anchor),
        "steps_cap_label": (
            f"steps={args.steps} device={device} (CPU prescreen <=600 task cap; "
            "spec SS5.1 4000 steps NOT run; GPU decisive is the separate --device cuda run)"
        ),
        "seed": args.seed,
        "batch": args.batch,
        "lr": args.lr,
        "threads": torch.get_num_threads(),
        "device": device,
        "gpu": (torch.cuda.get_device_name(0) if device == "cuda" else None),
        "params": npar,
        "resident_blocks": 8,
        "reached_steps": reached,
        "wall_s": round(wall, 1),
        "sec_per_step_cpu": round(wall / max(reached, 1), 4),
        "nan_seen": nan_seen,
        "sampled_R_mean": round(mean_r, 4),
        "sampled_R_hist": {str(k): hist[k] for k in sorted(hist)},
        "cap32_hits": int(hist.get(32, 0)),
        "counters": {
            "final_ce_calls": int(model.counters["final_ce_calls"]),
            "per_pass_ce_calls": int(model.counters["per_pass_ce_calls"]),
            "tbptt_detach_events": int(model.counters["tbptt_detach"]),
            "anchor_applied": int(model.counters["anchor_applied"]),
        },
        "final_loss": last_loss,
        "tbptt_smoke": smoke,
        "probes": probes,
    }
    print("RESULT_JSON " + json.dumps(result), flush=True)
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(result, fh, indent=2)


if __name__ == "__main__":
    main()
