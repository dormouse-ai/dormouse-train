"""Can loop additions BEAT distinct depth? L1 adapters / L2 tape / L3 vs DEEP-8 (CPU).

Harness reused from tools/step_jepa_proto.py + tools/loop_inject_proto.py:
values in Z_64, chains of add/sub by 1..15 or mul by 2..5 (mod 64); train chain
depths 1..3, test exact final-value accuracy at depths 2/3/6/8. Same block
(pre-norm causal transformer, ALiBi, d=160), same data stream
(Random(seed*1000003+step)), 4000 steps, batch 64, lr 3e-3 cosine to 0.1x,
eval n=500/depth on Random(777000+depth). Per-pass CE at the ANS head.

Base form (B-none, loop_inject iter3 winner d2 .773/d3 .377/d6 .047/d8 .033):
residual block + input injection + NO post-LN: h0=0; h <- Block(h+x).

Arms (x = token embedding, h_p = state after pass p, P = passes):
  B0     shared block, B-none form, fixed P=8 train / P=8 test (+P=16 curve).
  DEEP8  8 DISTINCT blocks, same B-none shell: h0=0; h <- Block_l(h+x),
         l=1..8 (8 block applications, per-layer CE). Equal applications to
         the P=8 loops; the distinct-depth reference, run in-harness.
  L1     pass-specialized adapters: shared block + per-pass rank-8 adapters on
         the FFN up/down linears (delta = B_p A_p z, B zero-init so start =
         shared block) + zero-init pass embedding e_p (table = train passes).
         inp_p = h_{p-1} + x + e_p. Pass index clamped to last trained (7)
         for passes 9..16 at extrapolation.
  L2     tape-coupled passes: B-none shared block; after pass p (0-indexed)
         the block output is masked-mean pooled over real tokens and WRITTEN
         to tape cell p: c_p = W_w pool_p (d->64). Then (p>=1) pass p+1's
         state first READS all strictly-previous cells c_0..c_{p-1} by cosine
         content attention, tau=0.1:
           q_p = W_q pool_p; alpha = softmax_j(cos(q_p, c_j)/tau);
           r_p = sum_j alpha_j c_j;  h_p = block_out_p + W_o r_p  (broadcast
         over tokens; W_o 64->d zero-init, so start = B0). Pass 0: no read.
  L3     L1 + L2 combined.

Training: loop arms fixed P=8 every step (per-pass CE over all 8), DEEP8 all
8 layers every step. Eval: accuracy at P=8 (DEEP: layer 8) by depth;
extrapolation curve at depth 6 (and 8) by pass count 1..8,16 from one
16-pass forward (loop arms only); DEEP curve is layers 1..8.

Gate: L2 or L3 > DEEP8 at depth 6 AND 8 by >=3 pts, seeds consistent.

Run:
  CUDA_VISIBLE_DEVICES= .venv/bin/python tools/loops_beat_depth_proto.py \
    --steps 4000 --seeds 0,1,2 --eval-n 500 --threads 4 --out research/loops-beat-depth-results.json
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import random
import time

import torch
from torch import nn
from torch.nn import functional as F

P_VAL = 64  # values in Z_64
VOCAB = 85  # 0 BOS, 1 ANS, 2..65 values, 66..68 op types, 69..84 args (0..15)
TRAIN_PASSES = 8
EVAL_PASSES = 16
PASS_TABLE = 8  # trained pass states; index clamped to 7 beyond
RANK = 8
TAPE_DIM = 64
TAU = 0.1  # cosine-attention temperature (L2/L3)
ARMS = ("B0", "L1", "L2", "L3", "DEEP8")

FORMS = {
    "B0": "h0=0; h_p=Block(h_{p-1}+x), no post-LN, shared block, fixed P=8",
    "DEEP8": "h0=0; h_l=Block_l(h_{l-1}+x), 8 distinct blocks, no post-LN, per-layer CE",
    "L1": (
        "B0 + per-pass rank-8 FFN adapters (B zero-init) + zero-init pass emb e_p;"
        " inp_p=h_{p-1}+x+e_p; pass idx clamped to 7 for p>=8"
    ),
    "L2": (
        "B0 + tape: c_p=W_w pool(block_out_p) (d->64) written to cell p;"
        " reads c_0..c_{p-1} by cosine attention tau=0.1, q=W_q pool;"
        " h_p=block_out_p+W_o(sum alpha_j c_j), W_o zero-init; pass0 no read"
    ),
    "L3": "L1+L2 combined",
}


def apply_op(v: int, typ: int, arg: int) -> int:
    if typ == 0:
        return (v + arg) % P_VAL
    if typ == 1:
        return (v * arg) % P_VAL
    return (v - arg) % P_VAL


def gen_batch(rng: random.Random, batch: int, depth: int | None) -> dict[str, torch.Tensor]:
    """One batch of chains; depth=None samples 1..3 per row (training), else fixed."""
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


class Adapter(nn.Module):
    """Rank-R LoRA on FFN up (d->d_ff) and down (d_ff->d); B zero-init."""

    def __init__(self, d: int, d_ff: int, rank: int = RANK) -> None:
        super().__init__()
        self.a_up = nn.Linear(d, rank, bias=False)
        self.b_up = nn.Linear(rank, d_ff, bias=False)
        self.a_down = nn.Linear(d_ff, rank, bias=False)
        self.b_down = nn.Linear(rank, d, bias=False)
        nn.init.zeros_(self.b_up.weight)
        nn.init.zeros_(self.b_down.weight)


class LoopBlock(nn.Module):
    """Pre-norm causal transformer block with ALiBi bias (loop_inject form)."""

    def __init__(self, d: int = 160, heads: int = 4, d_ff: int = 640) -> None:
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

    def forward(
        self, x: torch.Tensor, key_pad: torch.Tensor, adapter: Adapter | None = None
    ) -> torch.Tensor:
        b, s, d = x.shape
        q, kk, v = self.qkv(self.ln1(x)).chunk(3, dim=-1)
        q = q.view(b, s, self.heads, self.hd).transpose(1, 2)
        kk = kk.view(b, s, self.heads, self.hd).transpose(1, 2)
        v = v.view(b, s, self.heads, self.hd).transpose(1, 2)
        bias = self._bias(s) + key_pad.view(b, 1, 1, s) * -1e4
        att = torch.softmax((q @ kk.transpose(-1, -2)) / math.sqrt(self.hd) + bias, dim=-1)
        out = (att @ v).transpose(1, 2).reshape(b, s, d)
        x = x + self.proj(out)
        z = self.ln2(x)
        pre = self.fc1(z)
        if adapter is not None:
            pre = pre + adapter.b_up(adapter.a_up(z))
        u = F.gelu(pre)
        y = self.fc2(u)
        if adapter is not None:
            y = y + adapter.b_down(adapter.a_down(u))
        return x + y


BLOCK_MATMUL = 160 * 480 + 160 * 160 + 160 * 640 + 640 * 160  # qkv+proj+fc1+fc2 weights
ADAPTER_MATMUL = RANK * 160 + 640 * RANK + RANK * 640 + RANK * 160  # per token per pass
TAPE_MATMUL_PER_EXAMPLE = 160 * TAPE_DIM * 2 + TAPE_DIM * 160  # write+query+out, per pass


def flops_proxy_example(depth: int, passes: int, arm: str) -> int:
    """2*MACs per example (seq len 2d+3); attention scores excluded (stated)."""
    seq = 2 * depth + 3
    per_token = BLOCK_MATMUL + (ADAPTER_MATMUL if arm in ("L1", "L3") else 0)
    macs = seq * passes * per_token
    if arm in ("L2", "L3"):
        macs += passes * TAPE_MATMUL_PER_EXAMPLE
    return 2 * macs


class LoopBeatModel(nn.Module):
    def __init__(self, arm: str, d: int = 160) -> None:
        super().__init__()
        self.arm = arm
        self.has_adapter = arm in ("L1", "L3")
        self.has_tape = arm in ("L2", "L3")
        # Shared params first, identical order for every arm (loop_inject style):
        # emb, block(s), head. Extras (pass emb, adapters, tape) built last.
        self.emb = nn.Embedding(VOCAB, d)
        if arm == "DEEP8":
            self.blocks = nn.ModuleList(LoopBlock(d) for _ in range(8))
        else:
            self.block = LoopBlock(d)
        self.head = nn.Linear(d, P_VAL)
        if self.has_adapter:
            self.pass_emb = nn.Embedding(PASS_TABLE, d)
            nn.init.zeros_(self.pass_emb.weight)
            self.adapters = nn.ModuleList(Adapter(d, 640) for _ in range(PASS_TABLE))
        if self.has_tape:
            self.tape_write = nn.Linear(d, TAPE_DIM)
            self.tape_query = nn.Linear(d, TAPE_DIM)
            self.tape_out = nn.Linear(TAPE_DIM, d)
            nn.init.zeros_(self.tape_out.weight)
            nn.init.zeros_(self.tape_out.bias)

    def encode_tokens(
        self, batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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

    def forward(
        self, batch: dict[str, torch.Tensor], passes: int = TRAIN_PASSES, want_all: bool = False
    ):
        ids, key_pad, ans_pos = self.encode_tokens(batch)
        x = self.emb(ids)
        bidx = torch.arange(ids.shape[0])
        states: list[torch.Tensor] = []
        if self.arm == "DEEP8":
            h = torch.zeros_like(x)
            for layer in range(min(passes, 8)):
                h = self.blocks[layer](h + x, key_pad)
                states.append(h)
        else:
            real = (key_pad == 0.0).float()
            h = torch.zeros_like(x)
            tape: list[torch.Tensor] = []
            for p in range(passes):
                inp = h + x
                adapter = None
                if self.has_adapter:
                    pi = min(p, PASS_TABLE - 1)
                    inp = inp + self.pass_emb.weight[pi]
                    adapter = self.adapters[pi]
                block_out = self.block(inp, key_pad, adapter)
                if self.has_tape:
                    w = real.unsqueeze(-1)
                    pooled = (block_out * w).sum(dim=1) / w.sum(dim=1).clamp(min=1.0)
                    tape.append(self.tape_write(pooled))
                    if p >= 1:
                        cells = torch.stack(tape[:-1], dim=1)  # [B,p,64] strictly previous
                        q = F.normalize(self.tape_query(pooled), dim=-1)
                        keys = F.normalize(cells, dim=-1)
                        sim = torch.einsum("bd,bpd->bp", q, keys) / TAU
                        alpha = torch.softmax(sim, dim=-1)
                        read = (alpha.unsqueeze(-1) * cells).sum(dim=1)
                        h = block_out + self.tape_out(read).unsqueeze(1)
                    else:
                        h = block_out
                else:
                    h = block_out
                states.append(h)
        logits = [self.head(st[bidx, ans_pos]) for st in states]
        return logits if want_all else logits[-1]


def train_arm(seed: int, arm: str, steps: int, batch_n: int, lr: float) -> LoopBeatModel:
    torch.manual_seed(seed)
    model = LoopBeatModel(arm)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
    passes = 8 if arm == "DEEP8" else TRAIN_PASSES
    for step in range(steps):
        rng = random.Random(seed * 1_000_003 + step)  # identical data stream across arms
        batch = gen_batch(rng, batch_n, None)
        logits = model(batch, passes=passes, want_all=True)
        target = batch["values"][torch.arange(batch_n), batch["depth"]]
        loss = sum(F.cross_entropy(lg, target) for lg in logits) / len(logits)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 1000 == 0 or step == steps - 1:
            print(
                f"  arm={arm} seed={seed} step {step} loss {float(loss.detach()):.4f}", flush=True
            )
    return model


@torch.no_grad()
def eval_all(model: LoopBeatModel, n: int, batch_n: int = 250) -> dict:
    """Accuracy by depth at pass/layer 8, at pass 16 (loops), pass curves d6/d8."""
    model.eval()
    loop = model.arm != "DEEP8"
    eval_passes = EVAL_PASSES if loop else 8
    acc8: dict[str, float] = {}
    acc16: dict[str, float] = {}
    curves: dict[str, list[float]] = {}
    for depth in (2, 3, 6, 8):
        rng = random.Random(777_000 + depth)  # same eval sets for every arm/seed
        correct = [0] * eval_passes
        left = n
        while left:
            b = min(batch_n, left)
            batch = gen_batch(rng, b, depth)
            logits = model(batch, passes=eval_passes, want_all=True)
            target = batch["values"][:, -1]
            for pi, lg in enumerate(logits):
                correct[pi] += int((lg.argmax(dim=-1) == target).sum())
            left -= b
        acc8[str(depth)] = correct[7] / n
        if loop:
            acc16[str(depth)] = correct[15] / n
        if depth in (6, 8):
            curve = [correct[i] / n for i in range(8)]
            if loop:
                curve.append(correct[15] / n)
            curves[str(depth)] = curve
    out: dict = {"accuracy_pass8": acc8, "pass_curve_d6_p1_8_16": curves["6"]}
    out["pass_curve_d8_p1_8_16"] = curves["8"]
    if loop:
        out["accuracy_pass16"] = acc16
    return out


def selfcheck() -> dict:
    """At init L1/L2/L3 must equal B0 exactly (zero-init branches)."""
    batch = gen_batch(random.Random(123_456), 8, 3)
    ref = None
    diffs: dict[str, float] = {}
    for arm in ARMS:
        torch.manual_seed(0)
        m = LoopBeatModel(arm)
        with torch.no_grad():
            final = m(batch, passes=8)
        if arm == "B0":
            ref = final
        elif arm != "DEEP8":
            diffs[arm] = float((final - ref).abs().max())
    print(f"selfcheck init max|logit diff vs B0|: {diffs}", flush=True)
    return diffs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--eval-n", type=int, default=500)
    ap.add_argument("--arms", default="B0,L1,L2,L3,DEEP8")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    torch.set_num_threads(args.threads)
    with contextlib.suppress(RuntimeError):
        torch.set_num_interop_threads(min(args.threads, 4))
    arms_list = [a.strip() for a in args.arms.split(",") if a.strip()]
    results: dict = {
        "steps": args.steps, "batch": args.batch, "lr": args.lr, "seeds": seeds,
        "eval_n": args.eval_n, "train_passes": TRAIN_PASSES, "eval_passes": EVAL_PASSES,
        "rank": RANK, "tape_dim": TAPE_DIM, "tau": TAU, "pass_table": PASS_TABLE,
        "threads": torch.get_num_threads(), "forms": FORMS, "arms": {},
    }
    print(
        f"device=cpu threads={torch.get_num_threads()} steps={args.steps} seeds={seeds}",
        f"arms={arms_list}", flush=True,
    )
    selfcheck()
    for arm in arms_list:
        results["arms"][arm] = {"params": {}}
    # Seed-major: seed 0 completes for every arm before seed 1 starts.
    for seed in seeds:
        for arm in arms_list:
            t0 = time.time()
            print(f"[{arm} seed={seed}] training...", flush=True)
            model = train_arm(seed, arm, args.steps, args.batch, args.lr)
            npar = sum(p.numel() for p in model.parameters())
            ev = eval_all(model, args.eval_n)
            applications = 8
            row = {
                "params": npar,
                "applications_at8": applications,
                "flops_proxy_d6_p8_per_example": flops_proxy_example(6, 8, arm),
                "flops_proxy_d6_p16_per_example": flops_proxy_example(6, 16, arm)
                if arm != "DEEP8"
                else None,
                **ev,
                "seconds": round(time.time() - t0, 1),
            }
            results["arms"][arm][str(seed)] = row
            results["arms"][arm]["params"][str(seed)] = npar
            print(f"[{arm} seed={seed}] params={npar} acc8={ev['accuracy_pass8']} "
                  f"{row['seconds']}s", flush=True)
            print(f"  curve_d6={[round(c, 3) for c in ev['pass_curve_d6_p1_8_16']]}", flush=True)
            if "accuracy_pass16" in ev:
                print(f"  acc16={ev['accuracy_pass16']}", flush=True)
            if args.out:
                with open(args.out, "w") as fh:
                    json.dump(results, fh, indent=2)
    for arm in arms_list:
        done = [s for s in seeds if str(s) in results["arms"][arm].get("params", {})]
        if done:
            mean_acc = {
                str(d): round(
                    sum(results["arms"][arm][str(s)]["accuracy_pass8"][str(d)] for s in done)
                    / len(done), 4)
                for d in (2, 3, 6, 8)
            }
            results["arms"][arm]["mean_accuracy_pass8"] = mean_acc
            results["arms"][arm]["mean_over_seeds"] = done
            print(f"[{arm}] mean_accuracy_pass8={mean_acc} over seeds={done}", flush=True)
    print("RESULT_JSON " + json.dumps(results), flush=True)
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(results, fh, indent=2)


if __name__ == "__main__":
    main()
