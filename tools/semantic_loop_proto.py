"""Semantic per-pass supervision for token loops (CPU, research-grade).

Hypothesis under test: every previous loop arm supervises the SAME final answer
at every pass (per-pass CE(final)), so the optimal strategy is to converge to
the answer by pass 2 and stay — the measured flat-from-pass-2 pass curves and
input-independent fixed points. No gradient ever asks pass 3 to do different
work than pass 2. Semantic supervision changes the objective: pass k predicts
the intermediate value after k operations, so passes become sequential
computation steps by construction.

Harness reused from tools/step_jepa_proto.py + tools/loop_inject_proto.py +
tools/loops_beat_depth_proto.py: values in Z_64, chains of add/sub by 1..15 or
mul by 2..5 (mod 64); train chain depths 1..3, test exact accuracy at depths
2/3/6/8. Same block (pre-norm causal transformer, ALiBi, d=160), same data
stream (Random(seed*1000003+step)), batch 64, lr 3e-3 cosine to 0.1x, eval
n=500/depth on Random(777000+depth). Base form = B-none (iter3 winner
d2 .773/d3 .377/d6 .047/d8 .033 at 4000 steps fixed-6): h0=0;
h_p = Block(h_{p-1}+x), NO post-LN.

Partial targets: gen_batch already returns every running value
values[:, k] = value after k ops (k=0..depth). The semantic target for pass
k (1-indexed) is values[:, min(k, depth)]; for k > depth it stays the final
answer. Two printed examples at startup show the generation.

Arms (x = token embedding, h_p = state after pass p, P = 8 fixed train):
  S0  B-none control: per-pass CE(final answer) at every pass.
  S1  SEM: per-pass CE(partial after min(k,depth) ops). Eval exit at pass K
      for a depth-K task (semantic read) and also fixed pass-8 read.
  S2  SEM + tape: S1 plus the loops_beat_depth L2 tape form: after pass p
      (0-indexed) block output is masked-mean pooled and written to cell p,
      c_p = W_w pool_p (d->64); pass p+1 reads strictly previous cells by
      cosine content attention tau=0.1 (q = W_q pool_p, W_o zero-init).
  S3  SEM + adapters: S1 plus per-pass rank-8 LoRA adapters on both FFN
      linears (B zero-init, exact L1 Adapter form; pass index clamped to 7
      beyond P=8). No pass embedding (spec-literal: adapters only).

Metrics: accuracy by depth reading at pass = depth (semantic) AND pass 8
(fixed); pass-alignment curve at depth 6 (pass-k head vs k-th partial,
k=1..8; for S0 the same head read vs partial k, plus a frozen-state linear
probe per pass); first-wrong-partial distribution at depth 6; contraction
(two-input pooled distance at passes 8/32, state norm by pass, depth 3).

Gates: semantic claim passes iff S1 or S2/S3 depth-6 semantic-read accuracy
>= 0.50 (vs B-none d6 .047). Partials learned >= 80% per partial but depth-6
final fails -> composition/readout binding (report first-wrong distribution).
Partials not learned -> per-pass loss curves reported.

No production code is touched. Run:
  CUDA_VISIBLE_DEVICES= .venv/bin/python tools/semantic_loop_proto.py \
    --steps 4000 --seeds 0,1 --batch 64 --lr 3e-3 --eval-n 500 --threads 4 \
    --out research/semantic-loop-results.json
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
CONTRACTION_PASSES = 32
RANK = 8
TAPE_DIM = 64
TAU = 0.1  # cosine-attention temperature (S2 tape, L2 form)
ARMS = ("S0", "S1", "S2", "S3")

FORMS = {
    "S0": "B-none control: h0=0; h_p=Block(h_{p-1}+x), no post-LN; per-pass CE(final)",
    "S1": "SEM: B-none; per-pass CE(partial after min(k,depth) ops), k=1..P",
    "S2": "SEM + L2 tape: c_p=W_w pool(block_out_p); reads c_0..c_{p-1} by cosine attn tau=0.1; h=block_out+W_o read, W_o zero-init",
    "S3": "SEM + per-pass rank-8 FFN LoRA adapters (B zero-init), pass idx clamped to 7; no pass emb",
}

OP_NAMES = ("+", "*", "-")


def apply_op(v: int, typ: int, arg: int) -> int:
    if typ == 0:
        return (v + arg) % P_VAL
    if typ == 1:
        return (v * arg) % P_VAL
    return (v - arg) % P_VAL


def gen_batch(rng: random.Random, batch: int, depth: int | None) -> dict[str, torch.Tensor]:
    """One batch of chains; depth=None samples 1..3 per row (training), else fixed.

    values[:, k] is the partial after k ops (values[:, 0] = start value), so
    semantic per-pass targets come straight from this tensor.
    """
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


def partial_targets(batch: dict[str, torch.Tensor], passes: int) -> torch.Tensor:
    """[B, passes] semantic targets: pass k (1-indexed) -> values[:, min(k, depth)]."""
    vals, dep = batch["values"], batch["depth"]
    b = vals.shape[0]
    out = torch.zeros(b, passes, dtype=torch.long)
    for k in range(1, passes + 1):
        idx = torch.clamp(dep, max=k)
        out[:, k - 1] = vals[torch.arange(b), idx]
    return out


def print_target_examples() -> None:
    """Print 2 chains with their per-pass semantic targets (spec: print 2 examples)."""
    rng = random.Random(20261212)
    batch = gen_batch(rng, 2, 6)
    for i in range(2):
        d = int(batch["depth"][i])
        vals = [int(v) for v in batch["values"][i, : d + 1]]
        ops = [
            f"{OP_NAMES[int(batch['op_t'][i, t])]}{int(batch['op_a'][i, t])}"
            for t in range(d)
        ]
        chain = f"v0={vals[0]}"
        for t, op in enumerate(ops):
            chain += f" {op} -> {vals[t + 1]}"
        tgts = [int(v) for v in partial_targets(
            {k: v[i : i + 1] if torch.is_tensor(v) and v.ndim >= 1 else v
             for k, v in batch.items()}, TRAIN_PASSES)[0]]
        print(f"example{i + 1} depth6 chain: {chain}", flush=True)
        print(f"example{i + 1} per-pass semantic targets p1..p8: {tgts} "
              f"(partials={vals[1:]}, final={vals[-1]})", flush=True)
    # one shallow training-depth example for the k>depth clamp
    rng = random.Random(777)
    b3 = gen_batch(rng, 1, 3)
    d = 3
    vals = [int(v) for v in b3["values"][0, : d + 1]]
    ops = [f"{OP_NAMES[int(b3['op_t'][0, t])]}{int(b3['op_a'][0, t])}" for t in range(d)]
    chain = f"v0={vals[0]}"
    for t, op in enumerate(ops):
        chain += f" {op} -> {vals[t + 1]}"
    tgts = [int(v) for v in partial_targets(b3, TRAIN_PASSES)[0]]
    print(f"example3 depth3 chain: {chain}", flush=True)
    print(f"example3 per-pass semantic targets p1..p8: {tgts} "
          f"(k>depth clamped to final={vals[-1]})", flush=True)


class Adapter(nn.Module):
    """Rank-R LoRA on FFN up (d->d_ff) and down (d_ff->d); B zero-init (L1 form)."""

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



class SemanticModel(nn.Module):
    """B-none shared block iterated P times; arm selects loss/extras only."""

    def __init__(self, arm: str, d: int = 160) -> None:
        super().__init__()
        assert arm in ARMS
        self.arm = arm
        self.semantic = arm != "S0"
        self.has_adapter = arm == "S3"
        self.has_tape = arm == "S2"
        # Shared params first, identical order for every arm (init-matched):
        # emb, block, head. Extras (adapters, tape) built last.
        self.emb = nn.Embedding(VOCAB, d)
        self.block = LoopBlock(d)
        self.head = nn.Linear(d, P_VAL)
        if self.has_adapter:
            self.adapters = nn.ModuleList(Adapter(d, 640) for _ in range(TRAIN_PASSES))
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

    def run_states(
        self, x: torch.Tensor, key_pad: torch.Tensor, passes: int
    ) -> list[torch.Tensor]:
        real = (key_pad == 0.0).float()
        h = torch.zeros_like(x)
        tape: list[torch.Tensor] = []
        states: list[torch.Tensor] = []
        for p in range(passes):
            adapter = None
            if self.has_adapter:
                adapter = self.adapters[min(p, TRAIN_PASSES - 1)]
            block_out = self.block(h + x, key_pad, adapter)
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
        return states

    def forward(
        self, batch: dict[str, torch.Tensor], passes: int = TRAIN_PASSES, want_all: bool = False
    ):
        ids, key_pad, ans_pos = self.encode_tokens(batch)
        x = self.emb(ids)
        states = self.run_states(x, key_pad, passes)
        bidx = torch.arange(ids.shape[0])
        logits = [self.head(st[bidx, ans_pos]) for st in states]
        return logits if want_all else logits[-1]

    @torch.no_grad()
    def ans_states(
        self, batch: dict[str, torch.Tensor], passes: int = TRAIN_PASSES
    ) -> list[torch.Tensor]:
        """ANS-position state after each pass (for the S0 linear probe)."""
        self.eval()
        ids, key_pad, ans_pos = self.encode_tokens(batch)
        x = self.emb(ids)
        states = self.run_states(x, key_pad, passes)
        bidx = torch.arange(ids.shape[0])
        return [st[bidx, ans_pos].clone() for st in states]


def train_arm(
    seed: int, arm: str, steps: int, batch_n: int, lr: float
) -> tuple[SemanticModel, list[float]]:
    """Fixed P=8; per-pass CE (final for S0, partial for S1/S2/S3), averaged over passes.

    Returns (model, last-window per-pass CE averaged over the final 100 steps).
    """
    torch.manual_seed(seed)
    model = SemanticModel(arm)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
    window = [0.0] * TRAIN_PASSES
    window_n = 0
    for step in range(steps):
        rng = random.Random(seed * 1_000_003 + step)  # identical data stream across arms
        batch = gen_batch(rng, batch_n, None)
        logits = model(batch, passes=TRAIN_PASSES, want_all=True)
        if model.semantic:
            tgts = partial_targets(batch, TRAIN_PASSES)
        else:
            final = batch["values"][torch.arange(batch_n), batch["depth"]]
            tgts = final.unsqueeze(1).expand(batch_n, TRAIN_PASSES)
        losses = [F.cross_entropy(lg, tgts[:, p]) for p, lg in enumerate(logits)]
        loss = sum(losses) / len(losses)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step >= steps - 100:
            for p, lp in enumerate(losses):
                window[p] += float(lp.detach())
            window_n += 1
        if step % 500 == 0 or step == steps - 1:
            print(
                f"  arm={arm} seed={seed} step {step} loss {float(loss.detach()):.4f} "
                f"per_pass={[round(float(lp.detach()), 3) for lp in losses]}",
                flush=True,
            )
    last_window = [w / max(window_n, 1) for w in window]
    return model, last_window


@torch.no_grad()
def eval_depths(model: SemanticModel, n: int, batch_n: int = 250) -> dict:
    """Per depth: semantic-read acc (pass=depth), fixed pass-8 acc; one 8-pass forward."""
    model.eval()
    out: dict[str, dict[str, float]] = {}
    for depth in (2, 3, 6, 8):
        rng = random.Random(777_000 + depth)  # same eval sets for every arm/seed
        sem_ok = fixed_ok = 0
        left = n
        while left:
            b = min(batch_n, left)
            batch = gen_batch(rng, b, depth)
            logits = model(batch, passes=TRAIN_PASSES, want_all=True)
            target = batch["values"][:, -1]
            sem_ok += int((logits[depth - 1].argmax(dim=-1) == target).sum())
            fixed_ok += int((logits[TRAIN_PASSES - 1].argmax(dim=-1) == target).sum())
            left -= b
        out[str(depth)] = {"semantic_read": sem_ok / n, "pass8_read": fixed_ok / n}
    return out


@torch.no_grad()
def eval_alignment(model: SemanticModel, n: int, batch_n: int = 250) -> dict:
    """Depth-6 pass-alignment: pass-k head vs k-th partial (k=1..8), per-pass CE vs
    partial, and first-wrong-partial distribution (first k<=6 where head != partial_k)."""
    model.eval()
    depth = 6
    rng = random.Random(777_000 + depth)
    correct = [0] * TRAIN_PASSES
    ce_sum = [0.0] * TRAIN_PASSES
    first_wrong: dict[str, int] = {str(k): 0 for k in range(1, depth + 1)}
    first_wrong["none"] = 0
    left = n
    while left:
        b = min(batch_n, left)
        batch = gen_batch(rng, b, depth)
        logits = model(batch, passes=TRAIN_PASSES, want_all=True)
        vals = batch["values"]  # [B, 7]; partial k = vals[:, k]
        preds = torch.stack([lg.argmax(dim=-1) for lg in logits], dim=1)  # [B,8]
        for k in range(1, TRAIN_PASSES + 1):
            tgt_k = vals[:, min(k, depth)]
            correct[k - 1] += int((preds[:, k - 1] == tgt_k).sum())
            ce_sum[k - 1] += float(
                F.cross_entropy(logits[k - 1], tgt_k, reduction="sum")
            )
        # first wrong partial per row, k=1..6 (partials beyond depth not defined)
        wrong = preds[:, :depth] != vals[:, 1 : depth + 1]
        has_wrong = wrong.any(dim=1)
        first_idx = torch.where(
            has_wrong, wrong.float().argmax(dim=1) + 1, torch.tensor(depth + 1)
        )
        for v in first_idx.tolist():
            first_wrong[str(v) if v <= depth else "none"] += 1
        left -= b
    return {
        "depth": depth,
        "alignment_acc_by_pass_vs_partial": [c / n for c in correct],
        "per_pass_ce_vs_partial": [c / n for c in ce_sum],
        "first_wrong_partial_counts": first_wrong,
        "first_wrong_partial_frac": {k: v / n for k, v in first_wrong.items()},
    }


def linear_probe_s0(model: SemanticModel, n: int = 1000) -> dict:
    """Frozen-state linear probe (S0 baseline): per pass, linear 160->64 on ANS state
    trained on half the depth-6 probe set, tested vs partial k on the other half."""
    model.eval()
    depth = 6
    rng = random.Random(888_000 + depth)
    batch = gen_batch(rng, n, depth)
    states = model.ans_states(batch, passes=TRAIN_PASSES)
    vals = batch["values"]
    half = n // 2
    out_by_pass = []
    for k in range(1, TRAIN_PASSES + 1):
        tgt = vals[:, min(k, depth)]
        xtr, ytr = states[k - 1][:half], tgt[:half]
        xte, yte = states[k - 1][half:], tgt[half:]
        probe = nn.Linear(states[k - 1].shape[-1], P_VAL)
        opt = torch.optim.AdamW(probe.parameters(), lr=1e-2, weight_decay=1e-4)
        for _ in range(300):
            loss = F.cross_entropy(probe(xtr), ytr)
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            acc = float((probe(xte).argmax(dim=-1) == yte).float().mean())
            # majority-class baseline on the test split (chance-relative scale)
            maj = float(torch.bincount(yte, minlength=P_VAL).max()) / len(yte)
        out_by_pass.append({"pass": k, "probe_acc_vs_partial": acc, "majority_baseline": maj})
    return {"depth": depth, "n": n, "chance_uniform": 1.0 / P_VAL, "by_pass": out_by_pass}


def _pooled(model: SemanticModel, batch: dict[str, torch.Tensor], passes: int):
    ids, key_pad, _ = model.encode_tokens(batch)
    x = model.emb(ids)
    real = (key_pad == 0.0).float()
    states = model.run_states(x, key_pad, passes)
    w = real.unsqueeze(-1)
    pooled = [(st * w).sum(dim=1) / w.sum(dim=1).clamp(min=1.0) for st in states]
    return pooled


@torch.no_grad()
def contraction(model: SemanticModel, depth: int = 3, n: int = 256) -> dict:
    """Two independent depth-3 batches, row-paired: pooled-state L2 distance per pass
    (1..32) and mean pooled state norm by pass (strand 1)."""
    model.eval()
    b1 = gen_batch(random.Random(424_242 + depth), n, depth)
    b2 = gen_batch(random.Random(515_151 + depth), n, depth)
    p1 = _pooled(model, b1, CONTRACTION_PASSES)
    p2 = _pooled(model, b2, CONTRACTION_PASSES)
    dists = [
        float(torch.linalg.vector_norm(a - b, dim=-1).mean()) for a, b in zip(p1, p2, strict=True)
    ]
    norms = [float(torch.linalg.vector_norm(a, dim=-1).mean()) for a in p1]
    return {
        "dist_by_pass": dists,
        "state_norm_by_pass": norms,
        "dist_pass8": dists[TRAIN_PASSES - 1],
        "dist_pass32": dists[CONTRACTION_PASSES - 1],
        "norm_pass8": norms[TRAIN_PASSES - 1],
        "norm_pass32": norms[CONTRACTION_PASSES - 1],
    }


def selfcheck() -> dict:
    """At init S2/S3 must equal S1 exactly (zero-init tape_out / adapter B)."""
    batch = gen_batch(random.Random(123_456), 8, 3)
    ref = None
    diffs: dict[str, float] = {}
    for arm in ARMS:
        torch.manual_seed(0)
        m = SemanticModel(arm)
        with torch.no_grad():
            final = m(batch, passes=TRAIN_PASSES)
        if arm == "S1":
            ref = final
        elif arm in ("S2", "S3"):
            diffs[arm] = float((final - ref).abs().max())
    print(f"selfcheck init max|logit diff vs S1|: {diffs}", flush=True)
    return diffs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--eval-n", type=int, default=500)
    ap.add_argument("--arms", default="S1,S0,S2,S3")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    assert args.threads <= 4, "CPU budget: threads<=4"
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    torch.set_num_threads(args.threads)
    with contextlib.suppress(RuntimeError):
        torch.set_num_interop_threads(min(args.threads, 4))
    arms_list = [a.strip() for a in args.arms.split(",") if a.strip()]
    results: dict = {
        "steps": args.steps, "batch": args.batch, "lr": args.lr, "seeds": seeds,
        "eval_n": args.eval_n, "train_passes": TRAIN_PASSES,
        "rank": RANK, "tape_dim": TAPE_DIM, "tau": TAU,
        "threads": torch.get_num_threads(), "forms": FORMS, "arms": {},
    }
    print(f"device=cpu threads={torch.get_num_threads()} steps={args.steps} seeds={seeds} "
          f"arms={arms_list}", flush=True)
    print_target_examples()
    selfcheck()
    for arm in arms_list:
        results["arms"][arm] = {}
    # Seed-major: seed 0 completes for every arm before seed 1 starts.
    for seed in seeds:
        for arm in arms_list:
            t0 = time.time()
            print(f"[{arm} seed={seed}] training...", flush=True)
            model, last_window = train_arm(seed, arm, args.steps, args.batch, args.lr)
            npar = sum(p.numel() for p in model.parameters())
            depths = eval_depths(model, args.eval_n)
            align = eval_alignment(model, args.eval_n)
            contr = contraction(model)
            row: dict = {
                "params": npar,
                "accuracy_by_depth": depths,
                "alignment_d6": align,
                "contraction_d3": contr,
                "train_per_pass_ce_last100": last_window,
                "seconds": round(time.time() - t0, 1),
            }
            if arm == "S0":
                row["linear_probe_d6"] = linear_probe_s0(model)
            results["arms"][arm][str(seed)] = row
            print(f"[{arm} seed={seed}] params={npar} depths={depths}", flush=True)
            print(f"  align_d6={[round(c, 3) for c in align['alignment_acc_by_pass_vs_partial']]} "
                  f"first_wrong={align['first_wrong_partial_frac']}", flush=True)
            print(f"  contr dist8={contr['dist_pass8']:.4f} dist32={contr['dist_pass32']:.4f} "
                  f"norm8={contr['norm_pass8']:.3f} norm32={contr['norm_pass32']:.3f}", flush=True)
            del model
            if args.out:
                with open(args.out, "w") as fh:
                    json.dump(results, fh, indent=2)
    for arm in arms_list:
        done = [s for s in seeds if str(s) in results["arms"][arm]]
        if done:
            mean_sem = {
                str(d): round(sum(results["arms"][arm][str(s)]["accuracy_by_depth"][str(d)]["semantic_read"]
                                  for s in done) / len(done), 4)
                for d in (2, 3, 6, 8)
            }
            mean_p8 = {
                str(d): round(sum(results["arms"][arm][str(s)]["accuracy_by_depth"][str(d)]["pass8_read"]
                                  for s in done) / len(done), 4)
                for d in (2, 3, 6, 8)
            }
            results["arms"][arm]["mean_semantic_read"] = mean_sem
            results["arms"][arm]["mean_pass8_read"] = mean_p8
            results["arms"][arm]["mean_over_seeds"] = done
            print(f"[{arm}] mean_semantic_read={mean_sem} mean_pass8={mean_p8} over {done}", flush=True)
    print("RESULT_JSON " + json.dumps(results), flush=True)
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(results, fh, indent=2)


if __name__ == "__main__":
    main()
