"""Recurrent Tape Interpreter (RTI) proto (CPU, research-grade).

One pass = one execution step of a learned algorithm over a shared content tape.
State = (h [B,d], tape [B,C,dt], head distribution w [B,C]).
Load phase (construction, no loss): input symbols a_0..a_{n-1} (values mod 64,
harness Z_64 form) are written sequentially to tape cells 0..n-1; cell 0 gets a
learned START marker added, cell n-1 an END marker (NTM-style location features,
stated). Head starts one-hot at cell n-1. During load h is also updated
(h <- Block(h + emb(a_t))) so both arms see identical input-side compute.

Emit phase (n passes, loss at EVERY pass, target = next output symbol):
  content weights  wc = softmax(beta_c * cos(Wq h, tape) / tau),  tau=0.1
                     (loops_beat_proto L2 cosine form; beta_c learned sharpening)
  head update      w <- normalize(lam * shift_conv(w_prev, s) + (1-lam) * wc),
                     lam = sigmoid(Wl h), s = softmax(Ws h) over {-1,0,+1}
                     (mix form; lam->1 relative walk, lam->0 content jump)
  head init        w = one-hot at cell n-1 (END cell)
  Form history (measured, 1000-1200 steps seed0): v1 mix reached token_acc
  first/last ~1.0/0.99 at lengths 16-64 (content locates START/END markers at
  any length) but exact=0 (mid passes wrong; lam->0.07 content bypass). v3
  NTM product w<-shift(norm(w*wc)) probed worse (token acc collapses with
  length: 0.99/0.80 -> 0.47/0.21 at 16->48). Final form below = v1 mix.
  read             r = sum_c w_c * tape_c
  pass update      h <- Block(h + step_emb + Wr r)     (residual + injection, NO post-LN)
  output           logits_t = Out(h);  target_t per task (below)
No damping beta (not needed in smoke; stated). Block = harness LoopBlock MLP
sub-block form (pre-norm residual MLP, d=128, ff=512): sequence length is 1
(single-vector state), so harness attention is degenerate and omitted (stated).

Tasks (values uniform in Z_64, duplicates allowed):
  copy:    targets a_0..a_{n-1}          (head must jump to START marker, then +1 walk)
  reverse: targets a_{n-1}..a_0          (head starts at END cell, -1 walk)
  sort:    targets sorted(a)_0.._{n-1}   (data gen: bubble sort; supervision is the
           final sorted sequence, one symbol per pass; intermediate bubble-sweep
           states are NOT supervised -- deviation from a full trace, stated)

Arms:
  RTI     as above.
  LOOP-B  identical block/passes/injection, no tape/head/read (loop_inject B form:
          h0=0; h <- Block(h + x_inject), no post-LN).
  DEEP    skipped: a distinct-block arm at n up to 96 passes needs up to 96 blocks
          (param blow-up, not "cheap"); LOOP-B is the decisive control. Stated.

Training: n ~ Uniform{4..32} per step (whole batch), passes = n emit passes,
loss = mean CE over emit passes. Test: n in {16,32,48,64,96} (extrapolation in
execution length; input length grows accordingly, tape cells=256).

  CUDA_VISIBLE_DEVICES= .venv/bin/python tools/rti_proto.py --arm rti --task reverse \
      --steps 1500 --seeds 0,1 --threads 4 --out research/rti-results.json
"""

from __future__ import annotations

import argparse
import json
import random
import time

import torch
from torch import nn
from torch.nn import functional as F

P_VAL = 64
CELLS = 256
D = 128
DT = 64
FF = 512
TAU = 0.1  # cosine read temperature (loops_beat L2 form)
TRAIN_LO, TRAIN_HI = 4, 32
EVAL_LENGTHS = (16, 32, 48, 64, 96)
VOCAB_IN = 65  # values 0..63 + BOS=64 marker symbol for tape writes

FORMS = {
    "rti": (
        "state (h,tape,w); load sequential writes + START/END markers; head init one-hot END; "
        "emit: wc=softmax(beta_c*cos(Wq h,tape)/0.1); s=softmax(Ws h) over {-1,0,+1}; "
        "w<-norm(lam*shift(w,s)+(1-lam)*wc), lam=sigmoid(Wl h); r=sum w*tape; gated erase/add write at head; "
        "h<-Block(h+step_emb+Wr r), no post-LN, no damping"
    ),
    "loopb": "identical, no tape/head/read: h<-Block(h+emb(a_t)) load, h<-Block(h+step_emb) emit",
    # Arena Design A/B (RESEARCH50): A=forced (lam==1, content anchor only at init);
    # B=rti arm unchanged (lam-mix content jump every emit step) is the control path.
    "forced": (
        "RESEARCH50 Design A: head init = content-locate via wq(h_load) (START for copy / END for reverse, "
        "learned per-task, no index); emit: w<-norm(shift(w,s)) only, lam==1, no wc term; hard one-hot head at eval"
    ),
}


def gen_row(task: str, n: int, rng: random.Random) -> tuple[list[int], list[int]]:
    vals = [rng.randrange(P_VAL) for _ in range(n)]
    if task == "copy":
        return vals, list(vals)
    if task == "reverse":
        return vals, vals[::-1]
    # sort: bubble sort (trace computed here; supervision = final sorted sequence)
    arr = list(vals)
    for i in range(n):
        for j in range(n - 1 - i):
            if arr[j] > arr[j + 1]:
                arr[j], arr[j + 1] = arr[j + 1], arr[j]
    return vals, arr


class MLPBlock(nn.Module):
    """Pre-norm residual MLP (harness LoopBlock MLP sub-block form, seq len 1)."""

    def __init__(self, d: int = D, ff: int = FF) -> None:
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, ff)
        self.fc2 = nn.Linear(ff, d)
        nn.init.zeros_(self.fc2.weight)  # GPT residual-branch init: block starts ~identity,
        nn.init.zeros_(self.fc2.bias)    # else 2n residual adds explode h (smoke: loss 18)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(F.gelu(self.fc1(self.ln1(x))))


def shift_conv(w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """w [B,C], s [B,3] over {-1,0,+1}: mix of rolled copies (zero-fill, no wrap)."""
    left = F.pad(w[:, 1:], (1, 0))    # content from c+1 moves to c  (head -1: index decreases)
    right = F.pad(w[:, :-1], (0, 1))  # head +1
    return s[:, 0:1] * left + s[:, 1:2] * w + s[:, 2:3] * right


def shift_conv_clamped(w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """v2 forced-only: edge-replicating shift (mass stays at boundary, no zero-fill absorption)."""
    left = torch.cat([w[:, 1:], w[:, -1:]], dim=1)
    right = torch.cat([w[:, 0:1], w[:, :-1]], dim=1)
    return s[:, 0:1] * left + s[:, 1:2] * w + s[:, 2:3] * right


class RTIModel(nn.Module):
    def __init__(self, arm: str) -> None:
        super().__init__()
        self.arm = arm
        self.emb = nn.Embedding(VOCAB_IN, D)            # input-side symbols (both arms)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.block = MLPBlock()
        self.step_emb = nn.Parameter(torch.zeros(D))    # x_inject during emit
        self.out = nn.Linear(D, P_VAL)
        if arm in ("rti", "forced"):
            self.tape_emb = nn.Embedding(VOCAB_IN, DT)
            nn.init.normal_(self.tape_emb.weight, std=0.5)
            self.marker_start = nn.Parameter(torch.zeros(DT))
            self.marker_end = nn.Parameter(torch.zeros(DT))
            if arm == "forced":  # v2 fix: zero markers made anchor cells indistinguishable at init
                nn.init.normal_(self.marker_start, std=0.5); nn.init.normal_(self.marker_end, std=0.5)
            self.shift_temp = 1.0  # v2: annealed 1.0->0.25 by train_arm (forced only)
            self.wq = nn.Linear(D, DT)
            self.wr = nn.Linear(DT, D)
            self.ws = nn.Linear(D, 3)
            if arm == "forced": nn.init.zeros_(self.ws.weight); nn.init.zeros_(self.ws.bias)
            self.wl = nn.Linear(D, 1)
            self.beta_c_raw = nn.Parameter(torch.tensor(0.0))  # beta_c = softplus(..)+0.1 ~0.79
            # emit-phase gated write (NTM erase/add, tape_reverse harness form):
            # tape <- tape*(1 - w*erase) + w*add; add zero-init => tape intact at init
            self.w_add = nn.Linear(D, DT)
            self.w_erase = nn.Linear(D, DT)
            nn.init.zeros_(self.w_add.weight); nn.init.zeros_(self.w_add.bias)
            nn.init.zeros_(self.w_erase.weight); nn.init.constant_(self.w_erase.bias, -2.0)

    def forward(self, vals: torch.Tensor, zero_read: bool = False, hard: bool = False, anchor_idx: int | None = None):
        """vals [B,n] -> (logits list per emit pass, head_stats or None)."""
        b, n = vals.shape
        dev = vals.device
        h = torch.zeros(b, D, device=dev)
        head_stats = {"shift": [], "lam": [], "head_pos": [], "read_norm": []}
        # ---- load phase (construction; no loss) ----
        for t in range(n):
            h = self.block(h + self.emb(vals[:, t]))
        tape = head = None
        if self.arm in ("rti", "forced"):
            # tape width = n (capacity CELLS=256 stated; slicing is exact since
            # cells >= n are never written/read)
            tape = self.tape_emb(vals)  # [B,n,DT] sequential writes by construction
            tape[:, 0, :] = tape[:, 0, :] + self.marker_start
            tape[:, n - 1, :] = tape[:, n - 1, :] + self.marker_end
            head = torch.zeros(b, n, device=dev)
            head[:, n - 1] = 1.0
            if self.arm == "forced":
                # Design A anchor: content-only init via wq(h_load); no index/n input.
                q0 = F.normalize(self.wq(h), dim=-1)
                k0 = F.normalize(tape, dim=-1)
                bc0 = F.softplus(self.beta_c_raw) + 0.1
                wc0 = torch.softmax(bc0 * torch.einsum("bd,bcd->bc", q0, k0) / TAU / self.shift_temp, dim=-1)
                self.last_anchor_loss = F.cross_entropy(wc0.log().clamp(min=-30), torch.full_like(wc0[:, 0], anchor_idx, dtype=torch.long).to(dev)) if anchor_idx is not None else None
                if hard:
                    idx0 = wc0.argmax(dim=-1, keepdim=True)
                    head = torch.zeros_like(wc0).scatter_(-1, idx0, 1.0)
                else:
                    head = wc0
        cell_idx = torch.arange(n, device=dev).float()
        # ---- emit phase: n passes, loss at every pass ----
        logits = []
        for _t in range(n):
            if self.arm == "forced" and not zero_read:
                # v2 Design A step: READ at current head, emit, THEN shift (no off-by-one).
                if hard:
                    idx = head.argmax(dim=-1, keepdim=True)
                    head = torch.zeros_like(head).scatter_(-1, idx, 1.0)
                r = torch.einsum("bc,bcd->bd", head, tape)
                s = torch.softmax(self.ws(h) / self.shift_temp, dim=-1)
                lam = torch.ones(b, 1, device=dev)
                head_stats["shift"].append(s.detach()); head_stats["lam"].append(lam.detach())
                head_stats["head_pos"].append((head * cell_idx).sum(-1).detach())
                head_stats["read_norm"].append(r.detach().norm(dim=-1))
                erase = torch.sigmoid(self.w_erase(h)); add = torch.tanh(self.w_add(h))
                tape = tape * (1.0 - head.unsqueeze(-1) * erase.unsqueeze(1)) + head.unsqueeze(-1) * add.unsqueeze(1)
                h = self.block(h + self.step_emb + self.wr(r))
                logits.append(self.out(h))
                s_next = torch.softmax(self.ws(h) / self.shift_temp, dim=-1)
                head_stats["shift"][-1] = s_next.detach()  # record the move actually applied
                head = shift_conv_clamped(head, s_next)
                head = head / head.sum(dim=-1, keepdim=True).clamp(min=1e-12)
                continue
            if self.arm == "rti" and not zero_read:
                s = torch.softmax(self.ws(h), dim=-1)
                if False:
                    pass
                else:
                    q = F.normalize(self.wq(h), dim=-1)
                    k = F.normalize(tape, dim=-1)
                    beta_c = F.softplus(self.beta_c_raw) + 0.1
                    wc = torch.softmax(beta_c * torch.einsum("bd,bcd->bc", q, k) / TAU, dim=-1)
                    lam = torch.sigmoid(self.wl(h))  # [B,1]
                    head = lam * shift_conv(head, s) + (1.0 - lam) * wc
                head = head / head.sum(dim=-1, keepdim=True).clamp(min=1e-12)
                if hard and self.arm == "forced":
                    idx = head.argmax(dim=-1, keepdim=True)
                    head = torch.zeros_like(head).scatter_(-1, idx, 1.0)
                r = torch.einsum("bc,bcd->bd", head, tape)
                head_stats["shift"].append(s.detach())
                head_stats["lam"].append(lam.detach())
                head_stats["head_pos"].append((head * cell_idx).sum(-1).detach())
                head_stats["read_norm"].append(r.detach().norm(dim=-1))
                # gated emit write (erase/add at head), before block update below
                erase = torch.sigmoid(self.w_erase(h))
                add = torch.tanh(self.w_add(h))
                tape = tape * (1.0 - head.unsqueeze(-1) * erase.unsqueeze(1)) + head.unsqueeze(-1) * add.unsqueeze(1)
                h = self.block(h + self.step_emb + self.wr(r))
            else:
                h = self.block(h + self.step_emb)
            logits.append(self.out(h))
        return logits, (head_stats if self.arm in ("rti", "forced") else None)


def train_arm(arm: str, task: str, seed: int, steps: int, batch_n: int, lr: float) -> RTIModel:
    torch.manual_seed(seed)
    model = RTIModel(arm)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
    for step in range(steps):
        rng = random.Random(seed * 1_000_003 + step)  # identical data stream across arms (harness form)
        n = rng.randint(TRAIN_LO, TRAIN_HI)
        rows = [gen_row(task, n, rng) for _ in range(batch_n)]
        vals = torch.tensor([r[0] for r in rows], dtype=torch.long)
        tgt = torch.tensor([r[1] for r in rows], dtype=torch.long)
        if arm == "forced":  # v2: delayed temp anneal (1.0 first half -> 0.25) prevents premature saturation lock-in
            frac = step / max(1, steps - 1)
            model.shift_temp = 1.0 if frac < 0.5 else 1.0 - 0.75 * ((frac - 0.5) / 0.5)
        anchor = (0 if task == "copy" else n - 1) if arm == "forced" else None
        logits, _ = model(vals, anchor_idx=anchor)
        loss = sum(F.cross_entropy(lg, tgt[:, t]) for t, lg in enumerate(logits)) / len(logits)
        if arm == "forced" and getattr(model, "last_anchor_loss", None) is not None:
            loss = loss + 1.0 * model.last_anchor_loss  # v2: supervised anchor locate (init only)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 250 == 0 or step == steps - 1:
            print(f"  {arm} {task} seed={seed} step {step} n={n} loss {float(loss.detach()):.4f}", flush=True)
    return model


@torch.no_grad()
def evaluate(model: RTIModel, task: str, n_eval: int, zero_read: bool = False, lengths=EVAL_LENGTHS, hard: bool = False) -> dict:
    model.eval()
    out = {}
    for n in lengths:
        rng = random.Random(777_000 + n)  # same eval sets for every arm/seed (harness form)
        rows = [gen_row(task, n, rng) for _ in range(n_eval)]
        vals = torch.tensor([r[0] for r in rows], dtype=torch.long)
        tgt = torch.tensor([r[1] for r in rows], dtype=torch.long)
        correct = 0
        per_pass = [0] * n
        stats = None
        for start in range(0, n_eval, 100):
            lg, st = model(vals[start:start + 100], zero_read=zero_read, hard=hard)
            pred = torch.stack([x.argmax(-1) for x in lg], dim=1)
            hit = (pred == tgt[start:start + 100]).all(dim=1)
            correct += int(hit.sum())
            for t in range(n):
                per_pass[t] += int((pred[:, t] == tgt[start:start + 100, t]).sum())
            stats = st
        row = {"exact": correct / n_eval, "token_acc_first": per_pass[0] / n_eval,
               "token_acc_last": per_pass[-1] / n_eval}
        if stats is not None and stats["shift"]:
            s = torch.stack(stats["shift"])  # [passes,B,3]
            row["head_move_mean"] = [round(float(v), 4) for v in s.mean(dim=(0, 1))]
            row["lam_mean"] = round(float(torch.stack(stats["lam"]).mean()), 4)
            hp = torch.stack(stats["head_pos"]).mean(dim=1)  # per pass
            row["head_pos_first_last"] = [round(float(hp[0]), 2), round(float(hp[-1]), 2)]
            row["read_norm_mean"] = round(float(torch.stack(stats["read_norm"]).mean()), 4)
            if task == "reverse":
                ideal = torch.tensor([float(n - 1 - t) for t in range(n)])
                row["head_pos_err_mean"] = round(float((hp - ideal).abs().mean()), 3)
            elif task == "copy":
                ideal = torch.tensor([float(t) for t in range(n)])
                row["head_pos_err_mean"] = round(float((hp - ideal).abs().mean()), 3)
        out[str(n)] = row
    return out


@torch.no_grad()
def prefix_probe(model: RTIModel) -> dict:
    """RESEARCH50 spec-sheet probe (cheap): same 32-prefix values at n=32 vs n=64, copy walk."""
    model.eval()
    rng = random.Random(4242)
    vals64 = [rng.randrange(P_VAL) for _ in range(64)]
    out = {}
    pos_by_n = {}
    for n in (32, 64):
        v = torch.tensor([vals64[:n]], dtype=torch.long)
        _, st = model(v, hard=True)
        pos = [float(x[0]) for x in st["head_pos"]]
        pos_by_n[n] = pos
        out[f"n{n}_max_step"] = round(max((abs(pos[i + 1] - pos[i]) for i in range(len(pos) - 1)), default=0.0), 4)
        out[f"n{n}_pos_first5"] = [round(p, 2) for p in pos[:5]]
    out["prefix32_pos_equal_steps"] = sum(1 for a, b in zip(pos_by_n[32], pos_by_n[64][:32]) if abs(a - b) < 1e-6)
    out["locality_le1_all"] = bool(out["n32_max_step"] <= 1.0001 and out["n64_max_step"] <= 1.0001)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--eval-n", type=int, default=200)
    ap.add_argument("--arms", default="rti,loopb")
    ap.add_argument("--tasks", default="copy,reverse,sort")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    torch.set_num_threads(args.threads)
    results = {
        "steps": args.steps, "batch": args.batch, "lr": args.lr, "seeds": seeds,
        "eval_n": args.eval_n, "cells": CELLS, "d": D, "dt": DT, "ff": FF, "tau": TAU,
        "train_lengths": [TRAIN_LO, TRAIN_HI], "eval_lengths": list(EVAL_LENGTHS),
        "threads": torch.get_num_threads(), "forms": FORMS, "runs": {},
    }
    print(f"device=cpu threads={torch.get_num_threads()} steps={args.steps} seeds={seeds}", flush=True)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    # task-major, seed-major: partial runs still cover all arms for finished tasks
    for task in tasks:
        for arm in arms:
            results["runs"].setdefault(f"{arm}_{task}", {})
            for seed in seeds:
                t0 = time.time()
                print(f"[{arm} {task} seed={seed}] training...", flush=True)
                model = train_arm(arm, task, seed, args.steps, args.batch, args.lr)
                npar = sum(p.numel() for p in model.parameters())
                ev = evaluate(model, task, args.eval_n, hard=(arm == "forced"))
                row = {"params": npar, "exact": {k: v["exact"] for k, v in ev.items()}, "detail": ev,
                       "seconds": round(time.time() - t0, 1)}
                if arm in ("rti", "forced"):
                    abl = evaluate(model, task, args.eval_n, zero_read=True, lengths=(32, 64), hard=(arm == "forced"))
                    row["ablation_zero_read_exact"] = {k: v["exact"] for k, v in abl.items()}
                    if hasattr(model, "beta_c_raw"):
                        row["beta_c"] = round(float(F.softplus(model.beta_c_raw.detach()) + 0.1), 4)
                if arm == "forced":
                    row["prefix_probe"] = prefix_probe(model)
                    print(f"  prefix_probe={row['prefix_probe']}", flush=True)
                results["runs"][f"{arm}_{task}"][str(seed)] = row
                print(f"[{arm} {task} seed={seed}] params={npar} exact={row['exact']} {row['seconds']}s", flush=True)
                if arm in ("rti", "forced"):
                    print(f"  zero_read={row['ablation_zero_read_exact']} beta_c={row.get('beta_c')}", flush=True)
                    d48 = ev.get("48", ev.get("64", {}))
                    print(f"  len48 head_move(-1,0,+1)={d48.get('head_move_mean')} lam={d48.get('lam_mean')} "
                          f"head_pos_err={d48.get('head_pos_err_mean')}", flush=True)
                if args.out:
                    with open(args.out, "w") as fh:
                        json.dump(results, fh, indent=2)
    print("RESULT_JSON " + json.dumps(results), flush=True)
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(results, fh, indent=2)


if __name__ == "__main__":
    main()
