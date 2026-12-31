"""StepJEPA vs token-loop on chained arithmetic, depth generalisation (CPU, research-grade).

Task: values in Z_64, ops are add/sub by 1..15 or multiply by 2..5 (mod 64).
Train on chains of depth 1..3, test at depths 6 and 8. Exact final-value accuracy.

Arm A (token-loop, mirrors our production loop, src/dormouse_train/model/loops.py):
one shared transformer block repeated `passes` times over the whole token sequence
[BOS, v0, op, arg, ..., ANS], extra passes gate-blended
h = h + clamp(sigmoid(W_p h), 0.05, 1) * (block(h) - h), per-pass CE loss on the
final value read at ANS. Fixed pass count at train and test. ALiBi bias (no learned
absolute positions, so longer test sequences are not unseen embeddings).

Arm B (step-JEPA, after the StepJEPA recipe in the charge):
step encoder maps the step value v_t to K=2 latent slots of dim 64; predictor is
conditioned on (op, arg), applies one shared draft block M=2 times (inner draft
passes), and predicts the next slots; loss is slot-wise MSE to stop-gradient target
latents (teacher-forced one-step and free rollout) + VICReg variance/covariance
anti-collapse on predicted latents + decoder CE grounding (encoder latents and
rolled-out latents both decode to v_t) + a halt probe (is_last).
Inference rolls the predictor for as many steps as the op list has (supervised
step count). The halt probe is diagnostic only: is_last is not a function of
v_t alone (termination here is exogenous, the op list ending), so a probe on
the step latent cannot represent it; measured, it collapses to always-negative.

No production code is touched. Run:
  CUDA_VISIBLE_DEVICES= .venv/bin/python tools/step_jepa_proto.py --steps 4000 --seeds 0,1,2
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
K_SLOTS = 2
D_LAT = 64
TOKEN_PASSES = 6  # 1 plain traversal + 5 gate-blended extra passes (fixed train/test)
M_DRAFT = 2


def apply_op(v: int, typ: int, arg: int) -> int:
    if typ == 0:
        return (v + arg) % P
    if 1 == typ:
        return (v * arg) % P
    return (v - arg) % P


def gen_batch(rng: random.Random, batch: int, depth: int | None) -> dict[str, torch.Tensor]:
    """One batch of chains; depth=None samples 1..3 per row (training), else fixed."""
    rows = []
    for _ in range(batch):
        d = depth if depth is not None else rng.randint(1, 3)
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


# ---------------------------------------------------------------- arm A: token loop
VOCAB = 85  # 0 BOS, 1 ANS, 2..65 values, 66..68 op types, 69..84 args (0..15)


class LoopBlock(nn.Module):
    """Pre-norm causal transformer block with ALiBi bias."""

    def __init__(self, d: int = 160, heads: int = 4, d_ff: int = 640) -> None:
        super().__init__()
        self.d, self.heads, self.hd = d, heads, d // heads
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
        dist = (idx[:, None] - idx[None, :]).clamp(min=0).float()  # [i,j], j<=i causal
        bias = -self.slopes.view(-1, 1, 1) * dist.unsqueeze(0)
        future = idx[None, :] > idx[:, None]
        bias = bias.masked_fill(future, -1e4).unsqueeze(0)
        bias = bias + key_pad.view(b, 1, 1, s) * -1e4
        att = torch.softmax((q @ kk.transpose(-1, -2)) / math.sqrt(self.hd) + bias, dim=-1)
        out = (att @ v).transpose(1, 2).reshape(b, s, d)
        x = x + self.proj(out)
        return x + self.mlp(self.ln2(x))


class TokenLoop(nn.Module):
    def __init__(self, d: int = 160) -> None:
        super().__init__()
        self.emb = nn.Embedding(VOCAB, d)
        self.block = LoopBlock(d)
        self.gates = nn.ModuleList(nn.Linear(d, 1) for _ in range(TOKEN_PASSES - 1))
        for g in self.gates:
            nn.init.zeros_(g.weight)
            nn.init.zeros_(g.bias)
        self.head = nn.Linear(d, P)

    def encode_tokens(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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

    def forward(self, batch: dict[str, torch.Tensor], want_all: bool = False):
        ids, key_pad, ans_pos = self.encode_tokens(batch)
        h = self.emb(ids)
        states = []
        h = self.block(h, key_pad)
        states.append(h)
        bidx = torch.arange(ids.shape[0])
        for p in range(TOKEN_PASSES - 1):
            beta = self.gates[p](h).clamp(0.05, 1.0)
            inner = self.block(h, key_pad)
            h = h + beta * (inner - h)
            states.append(h)
        logits = [self.head(st[bidx, ans_pos]) for st in states]
        return logits if want_all else logits[-1]


# ------------------------------------------------------------------ arm B: step-JEPA
class StepEncoder(nn.Module):
    def __init__(self, d_enc: int = 128) -> None:
        super().__init__()
        self.emb = nn.Embedding(P, d_enc)
        self.mlp = nn.Sequential(nn.Linear(d_enc, 256), nn.GELU(), nn.Linear(256, K_SLOTS * D_LAT))
        self.slot = nn.Parameter(torch.randn(K_SLOTS, D_LAT) * 0.1)
        self.ln = nn.LayerNorm(D_LAT)

    def forward(self, v: torch.Tensor) -> torch.Tensor:
        z = self.mlp(self.emb(v)).view(*v.shape, K_SLOTS, D_LAT) + self.slot
        return self.ln(z)


class Predictor(nn.Module):
    """Conditioned on (op,arg); M=2 shared draft-block passes; residual delta out."""

    def __init__(self) -> None:
        super().__init__()
        self.op_emb = nn.Embedding(3, 32)
        self.arg_emb = nn.Embedding(16, 32)
        self.cond = nn.Linear(64, 64)
        self.block = nn.Sequential(nn.Linear(K_SLOTS * D_LAT + 64, 384), nn.GELU(), nn.Linear(384, 192))
        self.out = nn.Linear(192, K_SLOTS * D_LAT)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, z: torch.Tensor, op_t: torch.Tensor, op_a: torch.Tensor) -> torch.Tensor:
        cond = self.cond(torch.cat([self.op_emb(op_t), self.arg_emb(op_a)], dim=-1))
        x = torch.cat([z.reshape(*z.shape[:-2], K_SLOTS * D_LAT), cond], dim=-1)
        for _ in range(M_DRAFT):
            x = x + self.block(x)
        return z + self.out(x).view(*z.shape)


class StepJepa(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = StepEncoder()
        self.predictor = Predictor()
        self.decoder = nn.Sequential(nn.Linear(K_SLOTS * D_LAT, 256), nn.GELU(), nn.Linear(256, P))
        self.halt = nn.Linear(K_SLOTS * D_LAT, 1)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z.reshape(*z.shape[:-2], K_SLOTS * D_LAT))

    def rollout(self, batch: dict[str, torch.Tensor], shuffle: bool = False) -> torch.Tensor:
        """Roll predictor for len(ops) steps from the encoded v0; optional latent shuffle."""
        z = self.encoder(batch["values"][:, 0])
        if shuffle and z.shape[0] > 1:
            z = torch.roll(z, shifts=1, dims=0)
        outs = []
        for t in range(batch["op_t"].shape[1]):
            z = self.predictor(z, batch["op_t"][:, t], batch["op_a"][:, t])
            outs.append(z)
        return torch.stack(outs, dim=1)  # [B, D, K, Dlat]


def vicreg(z_flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Variance hinge (target std 1) + off-diagonal covariance, on [N, D] samples."""
    std = z_flat.std(dim=0)
    var = F.relu(1.0 - std).mean()
    centred = z_flat - z_flat.mean(dim=0)
    cov = (centred.T @ centred) / max(z_flat.shape[0] - 1, 1)
    off = cov - torch.diag(torch.diag(cov))
    return var, (off**2).sum() / z_flat.shape[1]


# --------------------------------------------------------------------------- training
def train_token(seed: int, steps: int, batch_n: int, lr: float) -> TokenLoop:
    torch.manual_seed(seed)
    model = TokenLoop()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
    for step in range(steps):
        rng = random.Random(seed * 1_000_003 + step)  # identical data stream across arms
        batch = gen_batch(rng, batch_n, None)
        logits = model(batch, want_all=True)
        # final true value per row is values[depth]; rows are padded, so index by depth
        target = batch["values"][torch.arange(batch_n), batch["depth"]]
        loss = sum(F.cross_entropy(lg, target) for lg in logits) / len(logits)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 1000 == 0 or step == steps - 1:
            print(f"  token seed={seed} step {step} loss {float(loss.detach()):.4f}", flush=True)
    return model


def train_jepa(seed: int, steps: int, batch_n: int, lr: float) -> StepJepa:
    torch.manual_seed(seed)
    model = StepJepa()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
    for step in range(steps):
        rng = random.Random(seed * 1_000_003 + step)  # identical data stream across arms
        batch = gen_batch(rng, batch_n, None)
        vals, dep = batch["values"], batch["depth"]
        dmax = batch["op_t"].shape[1]
        bidx = torch.arange(batch_n)
        enc = model.encoder(vals)  # [B, D+1, K, Dl]
        tgt = enc.detach()
        step_mask = torch.arange(dmax).unsqueeze(0) < dep.unsqueeze(1)  # [B, D] valid transitions
        z_in = enc[:, :-1].reshape(-1, K_SLOTS, D_LAT)
        pred1 = model.predictor(
            z_in, batch["op_t"].reshape(-1), batch["op_a"].reshape(-1)
        ).view(batch_n, dmax, K_SLOTS, D_LAT)
        loss_mse1 = ((pred1 - tgt[:, 1:]) ** 2).mean(dim=(-1, -2))
        loss_mse1 = (loss_mse1 * step_mask).sum() / step_mask.sum().clamp(min=1)
        # free rollout from v0
        z = enc[:, 0]
        roll_preds, roll_losses = [], []
        for t in range(dmax):
            z = model.predictor(z, batch["op_t"][:, t], batch["op_a"][:, t])
            roll_preds.append(z)
        roll = torch.stack(roll_preds, dim=1)
        loss_roll = ((roll - tgt[:, 1:]) ** 2).mean(dim=(-1, -2))
        loss_roll = (loss_roll * step_mask).sum() / step_mask.sum().clamp(min=1)
        dec_enc = F.cross_entropy(model.decode(enc.reshape(-1, K_SLOTS, D_LAT)), vals.reshape(-1))
        sel_roll = roll[step_mask]  # [N, K, Dl]
        dec_roll = F.cross_entropy(model.decode(sel_roll), vals[:, 1:][step_mask])
        var_l, cov_l = vicreg(sel_roll.reshape(sel_roll.shape[0], -1))
        halt_logits = model.halt(enc.reshape(-1, K_SLOTS * D_LAT)).squeeze(-1)
        is_last = (torch.arange(dmax + 1).unsqueeze(0) == dep.unsqueeze(1)).float().reshape(-1)
        # mask padded steps beyond depth in halt loss: only steps 0..depth are real
        real = (torch.arange(dmax + 1).unsqueeze(0) <= dep.unsqueeze(1)).float().reshape(-1)
        halt_loss = (F.binary_cross_entropy_with_logits(halt_logits, is_last, reduction="none") * real).sum() / real.sum().clamp(min=1)
        loss = loss_mse1 + loss_roll + dec_enc + dec_roll + var_l + 0.2 * cov_l + 0.5 * halt_loss
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 1000 == 0 or step == steps - 1:
            print(
                f"  jepa  seed={seed} step {step} loss {float(loss):.4f} mse1 {float(loss_mse1):.4f} "
                f"roll {float(loss_roll):.4f} dec_roll {float(dec_roll):.4f} var {float(var_l):.4f}",
                flush=True,
            )
    return model


# ------------------------------------------------------------------------------- eval
@torch.no_grad()
def eval_token(model: TokenLoop, depth: int, n: int, batch_n: int = 250) -> float:
    model.eval()
    rng = random.Random(777_000 + depth)  # same eval set for every arm/seed
    correct = 0
    left = n
    while left:
        b = min(batch_n, left)
        batch = gen_batch(rng, b, depth)
        pred = model(batch).argmax(dim=-1)
        target = batch["values"][:, -1]
        correct += int((pred == target).sum())
        left -= b
    return correct / n


@torch.no_grad()
def eval_jepa(model: StepJepa, depth: int, n: int, shuffle: bool = False) -> dict:
    model.eval()
    rng = random.Random(777_000 + depth)
    correct = 0
    batch_n = 250
    left = n
    lat_stds, roll_stds = [], []
    while left:
        b = min(batch_n, left)
        batch = gen_batch(rng, b, depth)
        enc = model.encoder(batch["values"])
        lat_stds.append(float(enc.reshape(b * (depth + 1), -1).std(dim=0).mean()))
        roll = model.rollout(batch, shuffle=shuffle)
        roll_stds.append(float(roll.reshape(-1, K_SLOTS * D_LAT).std(dim=0).mean()))
        pred = model.decode(roll[:, -1]).argmax(dim=-1)
        correct += int((pred == batch["values"][:, -1]).sum())
        left -= b
    return {
        "accuracy": correct / n,
        "latent_std_encoder": sum(lat_stds) / len(lat_stds),
        "latent_std_rollout": sum(roll_stds) / len(roll_stds),
    }


@torch.no_grad()
def eval_halt(model: StepJepa, depth: int, n: int = 500) -> float:
    model.eval()
    rng = random.Random(777_000 + depth)
    batch = gen_batch(rng, n, depth)
    enc = model.encoder(batch["values"])
    p = torch.sigmoid(model.halt(enc.reshape(-1, K_SLOTS * D_LAT)).squeeze(-1))
    is_last = (torch.arange(depth + 1).unsqueeze(0) == batch["depth"].unsqueeze(1)).float().reshape(-1)
    return float(((p > 0.5).float() == is_last).float().mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--eval-n", type=int, default=500)
    ap.add_argument("--arms", default="token,jepa")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    torch.set_num_threads(min(10, torch.get_num_threads()))
    results: dict = {
        "steps": args.steps, "batch": args.batch, "lr": args.lr, "seeds": seeds,
        "eval_n": args.eval_n, "token_passes": TOKEN_PASSES, "m_draft": M_DRAFT,
        "arms": {},
    }
    print(f"device=cpu threads={torch.get_num_threads()} steps={args.steps} seeds={seeds}", flush=True)
    for arm in [a.strip() for a in args.arms.split(",") if a.strip()]:
        results["arms"][arm] = {}
        for seed in seeds:
            t0 = time.time()
            print(f"[{arm} seed={seed}] training...", flush=True)
            if arm == "token":
                model = train_token(seed, args.steps, args.batch, args.lr)
                npar = sum(p.numel() for p in model.parameters())
                accs = {d: eval_token(model, d, args.eval_n) for d in (2, 3, 6, 8)}
                row = {"params": npar, "accuracy": accs, "seconds": round(time.time() - t0, 1)}
            else:
                model = train_jepa(seed, args.steps, args.batch, args.lr)
                npar = sum(p.numel() for p in model.parameters())
                accs, stds = {}, {}
                for d in (2, 3, 6, 8):
                    r = eval_jepa(model, d, args.eval_n)
                    accs[d] = r["accuracy"]
                    stds[d] = r
                sh8 = eval_jepa(model, 8, args.eval_n, shuffle=True)
                sh3 = eval_jepa(model, 3, args.eval_n, shuffle=True)
                halt = {d: eval_halt(model, d) for d in (3, 8)}
                row = {
                    "params": npar, "accuracy": accs, "latent": stds,
                    "shuffle_accuracy": {3: sh3["accuracy"], 8: sh8["accuracy"]},
                    "halt_accuracy": halt, "seconds": round(time.time() - t0, 1),
                }
            results["arms"][arm][str(seed)] = row
            print(f"[{arm} seed={seed}] params={row['params']} acc={row['accuracy']} {row['seconds']}s", flush=True)
            if arm == "jepa":
                print(f"  shuffle {row['shuffle_accuracy']} halt {row['halt_accuracy']}", flush=True)
                print(f"  latent d8 {row['latent'][8]}", flush=True)
    print("RESULT_JSON " + json.dumps(results), flush=True)
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(results, fh, indent=2)


if __name__ == "__main__":
    main()
