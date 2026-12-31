"""Elastic looped interpreter: DEQ-style loop (+tape) vs distinct depth (CPU).

Combo under test (all arms share the step_jepa_proto / loop_inject harness:
values in Z_64, chains of add/sub/mul ops, train depths 1..3, test 2/3/6/8,
same pre-norm ALiBi block d=160, same data stream Random(seed*1000003+step),
batch 64, lr 3e-3 cosine to 0.1x, eval n=500 on Random(777000+depth)):

  E0      loop-only DEQ-ish: residual block, input injection, NO post-LN,
          per-token sigmoid damping gate, shared block iterated P times:
            h_0 = 0;  raw_p = Block(h_{p-1} + x)
            g_p = clamp(sigmoid(W_p h_{p-1} + b_p), 0.05, 1)   [B,S,1] per token
            h_p = h_{p-1} + g_p * (raw_p - h_{p-1})
          (step_jepa_proto docstring form: clamp(sigmoid(...)); its code at
          :164 applies clamp to the raw linear with zero-init == 0.05, no
          sigmoid. This proto uses the sigmoid form per spec, zero-init =>
          g=0.5 at init.) Gate table 16, index clamped to 15 for p>=16.
  E1      E0 + tape-coupled passes (loops_beat_depth L2 form, tau=0.1):
            after the damping update, cell_p = W_w pool(h_p) (d->64) is written
            to the shared tape (cell index = pass p, one pooled cell per pass,
            no per-cell parameters);
            at pass p>=1, BEFORE the block, the candidate raw_p reads all
            strictly previous cells by cosine content attention:
              q = W_q pool(raw_p); alpha = softmax(cos(q, c_j)/tau);
              r = sum_j alpha_j c_j;  target_p = raw_p + W_o r  (W_o 64->d,
              zero-init, broadcast over tokens), then damped as in E0.
          Pass 0: no read. At init E1 == E0 exactly (zero-init W_o).
  DEEP8   8 DISTINCT blocks, same shell minus gate/tape: h_l = Block_l(h_{l-1}+x),
          no post-LN, per-layer CE, fixed 8 applications at train and test.
          Equal applications to E* at P=8; cannot extrapolate in passes.

Training (elastic arms): P sampled per step, whole batch locked, from
Random(seed*999983+step) (same sequence for E0/E1 per seed):
  P = clamp(round(exp(U(0, ln 16))), 1, 16)   (log-uniform on {1..16})
Loss: mean CE over passes 1..P at the ANS head (anytime supervision).
DEEP8: fixed P=8, mean CE over layers 1..8.

Eval: accuracy at depths {2,3,6,8} x passes {8,16,32} from one 32-pass forward
(elastic arms; DEEP8 only P=8 exists). State norm by pass (pooled, depth 3),
two-input distance at P=32 (two independent depth-3 batches, row-paired pooled
final states), passes-to-converge per task depth: first p with mean-over-real-
tokens ||h_p - h_{p-1}||_2 < 1e-3 (censored at Pmax+1), median over rows.

Gates (depth 6): E1 > E0 +10pts at P=16 AND E1(P16) >= DEEP8;
acc(P32) > acc(P8) +5pts on depth 6 for E1.

Run:
  CUDA_VISIBLE_DEVICES= .venv/bin/python tools/elastic_loop_proto.py \
    --steps 4000 --seeds 0,1 --batch 64 --eval-n 500 --threads 4 \
    --out research/elastic-loop-results.json
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import time

import torch
from torch import nn
from torch.nn import functional as F

P_VAL = 64
VOCAB = 85
D = 160
TAPE_DIM = 64
TAU = 0.1
GATE_TABLE = 16
TRAIN_PASS_MAX = 16
EVAL_PASSES = (8, 16, 32)

FORMS = {
    "E0": "h0=0; raw=Block(h+x); g=clamp(sigmoid(W_p h+b_p),.05,1); h=h+g*(raw-h); gate idx clamp 15; no postLN; shared block",
    "E1": "E0 + tape: cell_p=W_w pool(h_p) written after damping; pass p>=1 reads previous cells cos-attn tau=0.1, target=raw+W_o r (W_o zero-init), then damped",
    "DEEP8": "h_l=Block_l(h_{l-1}+x), 8 distinct blocks, no postLN/gate/tape, fixed 8 applications",
}


def apply_op(v: int, typ: int, arg: int) -> int:
    if typ == 0:
        return (v + arg) % P_VAL
    if typ == 1:
        return (v * arg) % P_VAL
    return (v - arg) % P_VAL


def gen_batch(rng: random.Random, batch: int, depth: int | None) -> dict[str, torch.Tensor]:
    rows = []
    for _ in range(batch):
        d = depth if depth is not None else rng.randint(1, 3)
        v = rng.randrange(P_VAL)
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
    """Pre-norm causal transformer block with ALiBi bias (loops_beat_depth form)."""

    def __init__(self, d: int = D, heads: int = 4, d_ff: int = 640) -> None:
        super().__init__()
        self.d, self.heads, self.hd = d, heads, d // heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.fc1 = nn.Linear(d, d_ff)
        self.fc2 = nn.Linear(d_ff, d)
        slopes = torch.tensor([2.0 ** (-8 * (i + 1) / heads) for i in range(heads)])
        self.register_buffer("slopes", slopes)
        self._bias_cache: dict[int, torch.Tensor] = {}

    def _bias(self, s: int) -> torch.Tensor:
        if s not in self._bias_cache:
            idx = torch.arange(s)
            dist = (idx[:, None] - idx[None, :]).clamp(min=0).float()
            bias = -self.slopes.view(-1, 1, 1) * dist.unsqueeze(0)
            future = idx[None, :] > idx[:, None]
            bias = bias.masked_fill(future, -1e4).unsqueeze(0)
            self._bias_cache[s] = bias
        return self._bias_cache[s]

    def forward(self, x: torch.Tensor, key_pad: torch.Tensor) -> torch.Tensor:
        b, s, d = x.shape
        q, kk, v = self.qkv(self.ln1(x)).chunk(3, dim=-1)
        q = q.view(b, s, self.heads, self.hd).transpose(1, 2)
        kk = kk.view(b, s, self.heads, self.hd).transpose(1, 2)
        v = v.view(b, s, self.heads, self.hd).transpose(1, 2)
        bias = self._bias(s) + key_pad.view(b, 1, 1, s) * -1e4
        att = torch.softmax((q @ kk.transpose(-1, -2)) / math.sqrt(self.hd) + bias, dim=-1)
        out = (att @ v).transpose(1, 2).reshape(b, s, d)
        x = x + self.proj(out)
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))


def masked_mean(h: torch.Tensor, real: torch.Tensor) -> torch.Tensor:
    w = real.unsqueeze(-1)
    return (h * w).sum(dim=1) / w.sum(dim=1).clamp(min=1.0)


class ElasticModel(nn.Module):
    def __init__(self, arm: str, d: int = D) -> None:
        super().__init__()
        self.arm = arm
        self.has_tape = arm == "E1"
        self.has_gate = arm in ("E0", "E1")
        # Shared params first, identical order for E0/E1 (tape/gates built last):
        self.emb = nn.Embedding(VOCAB, d)
        if arm == "DEEP8":
            self.blocks = nn.ModuleList(LoopBlock(d) for _ in range(8))
        else:
            self.block = LoopBlock(d)
        self.head = nn.Linear(d, P_VAL)
        if self.has_gate:
            self.gates = nn.ModuleList(nn.Linear(d, 1) for _ in range(GATE_TABLE))
            for g in self.gates:
                nn.init.zeros_(g.weight)
                nn.init.zeros_(g.bias)
        if self.has_tape:
            self.tape_write = nn.Linear(d, TAPE_DIM)
            self.tape_query = nn.Linear(d, TAPE_DIM)
            self.tape_out = nn.Linear(TAPE_DIM, d)
            nn.init.zeros_(self.tape_out.weight)
            nn.init.zeros_(self.tape_out.bias)

    def encode_tokens(self, batch):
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

    def run_passes(self, x, key_pad, passes: int) -> list[torch.Tensor]:
        real = (key_pad == 0.0).float()
        states: list[torch.Tensor] = []
        if self.arm == "DEEP8":
            h = torch.zeros_like(x)
            for layer in range(min(passes, 8)):
                h = self.blocks[layer](h + x, key_pad)
                states.append(h)
            return states
        h = torch.zeros_like(x)
        tape: list[torch.Tensor] = []
        for p in range(passes):
            raw = self.block(h + x, key_pad)
            target = raw
            if self.has_tape and p >= 1:
                cells = torch.stack(tape, dim=1)  # [B,p,64] strictly previous cells
                q = F.normalize(self.tape_query(masked_mean(raw, real)), dim=-1)
                keys = F.normalize(cells, dim=-1)
                sim = torch.einsum("bd,bpd->bp", q, keys) / TAU
                alpha = torch.softmax(sim, dim=-1)
                read = (alpha.unsqueeze(-1) * cells).sum(dim=1)
                target = raw + self.tape_out(read).unsqueeze(1)
            g = self.gates[min(p, GATE_TABLE - 1)](h)
            g = torch.sigmoid(g).clamp(0.05, 1.0)  # [B,S,1] per token
            h = h + g * (target - h)
            if self.has_tape:
                tape.append(self.tape_write(masked_mean(h, real)))  # cell p
            states.append(h)
        return states

    def forward(self, batch, passes: int = 32, want_all: bool = False):
        ids, key_pad, ans_pos = self.encode_tokens(batch)
        x = self.emb(ids)
        states = self.run_passes(x, key_pad, passes)
        bidx = torch.arange(ids.shape[0])
        logits = [self.head(st[bidx, ans_pos]) for st in states]
        return logits if want_all else logits[-1]


def sample_passes(rng: random.Random) -> int:
    """Log-uniform on {1..16}: P = clamp(round(exp(U(0, ln16))), 1, 16)."""
    return min(TRAIN_PASS_MAX, max(1, round(math.exp(rng.uniform(0.0, math.log(TRAIN_PASS_MAX))))))


def train_arm(seed: int, arm: str, steps: int, batch_n: int, lr: float) -> ElasticModel:
    torch.manual_seed(seed)
    model = ElasticModel(arm)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
    for step in range(steps):
        rng = random.Random(seed * 1_000_003 + step)  # identical data stream across arms
        batch = gen_batch(rng, batch_n, None)
        if arm == "DEEP8":
            passes = 8
        else:
            passes = sample_passes(random.Random(seed * 999_983 + step))
        logits = model(batch, passes=passes, want_all=True)
        target = batch["values"][torch.arange(batch_n), batch["depth"]]
        loss = sum(F.cross_entropy(lg, target) for lg in logits) / len(logits)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 250 == 0 or step == steps - 1:
            print(f"  arm={arm} seed={seed} step {step} passes {passes} "
                  f"loss {float(loss.detach()):.4f}", flush=True)
    return model


@torch.no_grad()
def eval_matrix(model: ElasticModel, n: int, batch_n: int = 250) -> dict:
    """Accuracy by depth at passes 8/16/32 (DEEP8: 8 only) from one max-pass forward."""
    model.eval()
    maxp = 8 if model.arm == "DEEP8" else max(EVAL_PASSES)
    out: dict[str, dict] = {}
    for depth in (2, 3, 6, 8):
        rng = random.Random(777_000 + depth)
        correct = [0] * maxp
        left = n
        while left:
            b = min(batch_n, left)
            batch = gen_batch(rng, b, depth)
            logits = model(batch, passes=maxp, want_all=True)
            target = batch["values"][:, -1]
            for pi, lg in enumerate(logits):
                correct[pi] += int((lg.argmax(dim=-1) == target).sum())
            left -= b
        row = {str(p): correct[p - 1] / n for p in EVAL_PASSES if p <= maxp}
        out[str(depth)] = row
    return out


@torch.no_grad()
def probes(model: ElasticModel) -> dict:
    """State norm by pass (depth3), two-input distance at P=32, passes-to-converge."""
    model.eval()
    maxp = 8 if model.arm == "DEEP8" else 32
    # state norm by pass + convergence deltas on one depth-3 batch
    batch = gen_batch(random.Random(424_242 + 3), 128, 3)
    ids, key_pad, _ = model.encode_tokens(batch)
    x = model.emb(ids)
    real = (key_pad == 0.0).float()
    states = model.run_passes(x, key_pad, maxp)
    norms = [float(torch.linalg.vector_norm(masked_mean(st, real), dim=-1).mean()) for st in states]
    # two-input distance at maxp (row-paired pooled final states)
    b2 = gen_batch(random.Random(515_151 + 3), 128, 3)
    ids2, kp2, _ = model.encode_tokens(b2)
    real2 = (kp2 == 0.0).float()
    fin1 = masked_mean(states[-1], real)
    fin2 = masked_mean(model.run_passes(model.emb(ids2), kp2, maxp)[-1], real2)
    dist32 = float(torch.linalg.vector_norm(fin1 - fin2, dim=-1).mean())
    # passes-to-converge per task depth: first p (1-indexed) with mean-token
    # ||h_p - h_{p-1}||_2 < 1e-3; censored = maxp+1 when never.
    conv: dict[str, dict] = {}
    for depth in (2, 3, 6, 8):
        rng = random.Random(777_000 + depth)
        conv_pass: list[int] = []
        left = 128
        while left:
            b = min(64, left)
            bb = gen_batch(rng, b, depth)
            ids_b, kp_b, _ = model.encode_tokens(bb)
            real_b = (kp_b == 0.0).float()
            sts = model.run_passes(model.emb(ids_b), kp_b, maxp)
            prev = torch.zeros_like(sts[0])
            # delta_p for p>=2 vs previous state; p=1 delta vs h0=0 state
            deltas = []
            cur_prev = prev
            for st in sts:
                d = torch.linalg.vector_norm(st - cur_prev, dim=-1)  # [B,S]
                deltas.append((d * real_b).sum(dim=1) / real_b.sum(dim=1).clamp(min=1.0))
                cur_prev = st
            dmat = torch.stack(deltas, dim=1)  # [B, maxp]
            hit = (dmat < 1e-3).float().argmax(dim=1) + 1  # first hit pass (1-indexed) if any
            anyhit = (dmat < 1e-3).any(dim=1)
            conv_pass += [int(v) if bool(anyhit[i]) else maxp + 1 for i, v in enumerate(hit)]
            left -= b
        conv[str(depth)] = {
            "median_passes_to_converge": statistics.median(conv_pass),
            "frac_converged_le_max": round(sum(1 for c in conv_pass if c <= maxp) / len(conv_pass), 4),
            "censor_pass": maxp + 1,
        }
    return {"state_norm_by_pass": norms, "two_input_dist_final": dist32,
            "max_passes": maxp, "passes_to_converge": conv}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--eval-n", type=int, default=500)
    ap.add_argument("--arms", default="E0,E1,DEEP8")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    torch.set_num_threads(args.threads)
    results: dict = {
        "steps": args.steps, "batch": args.batch, "lr": args.lr, "seeds": seeds,
        "eval_n": args.eval_n, "eval_passes": list(EVAL_PASSES),
        "train_pass_sampling": "elastic: P=clamp(round(exp(U(0,ln16))),1,16) per step from Random(seed*999983+step), whole-batch locked; DEEP8 fixed 8. Loss mean CE over passes 1..P (anytime).",
        "forms": FORMS, "tape_dim": TAPE_DIM, "tau": TAU, "gate": "clamp(sigmoid(W_p h+b_p),0.05,1), zero-init, table16 clamp idx15",
        "threads": torch.get_num_threads(), "arms": {},
    }
    print(f"device=cpu threads={torch.get_num_threads()} steps={args.steps} seeds={seeds}", flush=True)
    arms_list = [a.strip() for a in args.arms.split(",") if a.strip()]
    for arm in arms_list:
        results["arms"][arm] = {}
    # Seed-major: seed 0 completes for every arm before seed 1 starts.
    for seed in seeds:
        for arm in arms_list:
            t0 = time.time()
            print(f"[{arm} seed={seed}] training...", flush=True)
            model = train_arm(seed, arm, args.steps, args.batch, args.lr)
            npar = sum(p.numel() for p in model.parameters())
            acc = eval_matrix(model, args.eval_n)
            pr = probes(model)
            row = {"params": npar, "accuracy_by_depth_pass": acc, "probes": pr,
                   "seconds": round(time.time() - t0, 1)}
            results["arms"][arm][str(seed)] = row
            print(f"[{arm} seed={seed}] params={npar} acc={acc} {row['seconds']}s", flush=True)
            print(f"  norms@[1,4,8,16,32]={[round(pr['state_norm_by_pass'][i-1],2) for i in (1,4,8,16,32) if i <= len(pr['state_norm_by_pass'])]} dist2in={pr['two_input_dist_final']:.4f}", flush=True)
            print(f"  converge={pr['passes_to_converge']}", flush=True)
    print("RESULT_JSON " + json.dumps(results), flush=True)
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(results, fh, indent=2)


if __name__ == "__main__":
    main()
