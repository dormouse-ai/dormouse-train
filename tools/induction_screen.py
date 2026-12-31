#!/usr/bin/env python3
"""EXPONENT HUNT: induction-bias attention screen (AR byte LM).

Reuses blockdiff_screen.py's AR skeleton (25.44M, 8L d=512, byte vocab, 4000
steps, batch 32, AdamW cosine). Adds a hard-wired induction prior to attention
logits in every head:
    score(t, j) += beta_h * 1[j < t and x_{j-1} == x_t]
with a learnable scalar beta_h per head (one per layer x head), initialized at
--beta_init. Causal attention itself stays j <= t (self included); only the
bonus is restricted to j < t. No checkpoints are written.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import blockdiff_screen as bd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB = bd.VOCAB
CTX = bd.CTX
TGT = bd.TGT
WIN = bd.WIN


def induction_indicator(x: torch.Tensor) -> torch.Tensor:
    """x: [B, L] int tokens -> bool [B, L, L] where [b,t,j] is
    (j < t) and (x[b, j-1] == x[b, t]) with j >= 1."""
    _B, L = x.shape
    prev = F.pad(x[:, :-1], (1, 0), value=-1)  # prev[:, j] = x[:, j-1], j>=1
    j = torch.arange(L, device=x.device)
    strict = j[None, :] < j[:, None]  # [L,L]: row t, col j => j < t
    eq = x[:, :, None] == prev[:, None, :]  # [B, L_t, L_j]
    return eq & strict[None]


class InductionLayer(bd.Layer):
    def __init__(self, d: int, heads: int, ff: int, beta_init: float = 1.0):
        super().__init__(d, heads, ff)
        self.beta = nn.Parameter(torch.full((heads,), float(beta_init)))

    def attn(self, x, cos, sin, mask=None, is_causal=False, kv_ext=None, save_kv=False, ind=None):
        B, L, D = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(B, L, 3, self.heads, self.hd)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # 3, B, H, L, hd
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = bd.apply_rope(q, cos, sin)
        k = bd.apply_rope(k, cos, sin)
        if kv_ext is not None:
            ek, ev = kv_ext
            k = torch.cat([ek, k], dim=2)
            v = torch.cat([ev, v], dim=2)
        scale = self.hd**-0.5
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        if ind is not None:
            scores = scores + (
                self.beta.view(1, self.heads, 1, 1).to(scores.dtype)
                * ind.unsqueeze(1).to(scores.dtype)
            )
        if is_causal:
            causal = torch.ones(L, L, device=x.device, dtype=torch.bool).tril()
            scores = scores.masked_fill(~causal[None, None], float("-inf"))
        elif mask is not None:
            scores = scores.masked_fill(~mask[:, None], float("-inf"))
        probs = torch.softmax(scores.float(), dim=-1).to(v.dtype)
        y = torch.matmul(probs, v).transpose(1, 2).reshape(B, L, D)
        return self.proj(y), ((k, v) if save_kv else None)

    def forward(
        self, x, cos, sin, mask=None, is_causal=False, kv_ext=None, save_kv=False, ind=None
    ):
        attn, kv = self.attn(x, cos, sin, mask, is_causal, kv_ext, save_kv, ind)
        x = x + attn
        x = x + self.fc2(F.gelu(self.fc1(self.norm2(x))))
        return x, kv


class InductionLM(bd.BlockLM):
    def __init__(
        self, vocab=VOCAB, d=512, layers=8, heads=8, ff=2048, K=16, max_len=WIN, beta_init=1.0
    ):
        super().__init__(vocab, d, layers, heads, ff, K, max_len)
        self.layers = nn.ModuleList(
            [InductionLayer(d, heads, ff, beta_init) for _ in range(layers)]
        )

    def forward_clean(self, x, block_causal: bool, save_kv: bool = True):
        _B, L = x.shape
        dtype = self.tok_emb.weight.dtype
        h = self._embed(x, 0)
        cos, sin = self._rope(0, L, x.device, dtype)
        mask = None
        ind = None
        if block_causal:
            idx = torch.arange(L, device=x.device) // self.K
            allowed = idx[None, :] <= idx[:, None]
            mask = allowed[None]
        else:
            ind = induction_indicator(x)
        kvs = []
        for layer in self.layers:
            h, kv = layer(
                h,
                cos,
                sin,
                mask=mask,
                is_causal=not block_causal,
                save_kv=save_kv,
                ind=ind,
            )
            if save_kv:
                kvs.append(kv)
        h = self.norm_f(h)
        return self.head(h), kvs


def make_model(arm: str, args, device):
    if arm == "baseline":
        return (
            bd.BlockLM(d=args.d, layers=args.layers, heads=args.heads, ff=args.ff, K=args.K)
            .to(device)
            .to(torch.float32)
        )
    return (
        InductionLM(
            d=args.d,
            layers=args.layers,
            heads=args.heads,
            ff=args.ff,
            K=args.K,
            beta_init=args.beta_init,
        )
        .to(device)
        .to(torch.float32)
    )


def train_arm(arm: str, args, device, data, held):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = make_model(arm, args, device)
    n_params = bd.count_params(model)
    opt = bd.make_opt(model, args.lr, args.wd)
    rng = np.random.default_rng(args.seed)
    print(
        f"[{arm}] params={n_params:,} steps={args.steps} batch={args.batch} "
        f"d={args.d} L={args.layers} seed={args.seed} beta_init={args.beta_init}",
        flush=True,
    )
    t0 = time.time()
    log = []
    for step in range(args.steps):
        lr = bd.lr_at(step, args.steps, args.lr, args.warmup)
        for g in opt.param_groups:
            g["lr"] = lr
        starts = rng.integers(CTX, data.n - TGT, size=args.batch, dtype=np.int64)
        x = data.batch(starts).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = bd.ar_loss(model, x)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % args.log_every == 0 or step == args.steps - 1:
            el = time.time() - t0
            msg = (
                f"step {step + 1}/{args.steps} loss={loss.item():.4f} nats "
                f"bpb={loss.item() / math.log(2):.4f} lr={lr:.2e} gnorm={float(gn):.2f} "
                f"t={el:.1f}s"
            )
            print(msg, flush=True)
            log.append({"step": step + 1, "loss_nats": loss.item(), "lr": lr, "elapsed_s": el})
    train_s = time.time() - t0
    model.eval()
    te0 = time.time()
    heldout_nats = bd.eval_ar(model, held, batch_size=args.eval_batch)
    eval_s = time.time() - te0
    probe = copy_probe(model, args, device)
    betas = None
    if arm == "induction":
        betas = [[float(b) for b in layer.beta.detach().cpu()] for layer in model.layers]
    result = {
        "arm": arm,
        "params": n_params,
        "steps": args.steps,
        "batch": args.batch,
        "d": args.d,
        "layers": args.layers,
        "heads": args.heads,
        "ff": args.ff,
        "lr": args.lr,
        "wd": args.wd,
        "warmup": args.warmup,
        "seed": args.seed,
        "beta_init": args.beta_init if arm == "induction" else None,
        "beta_final": betas,
        "train_s": round(train_s, 2),
        "eval_s": round(eval_s, 2),
        "heldout_nats": heldout_nats,
        "heldout_bpb": heldout_nats / math.log(2),
        "eval_tokens": int(len(bd.heldout_starts(held.n)) * TGT),
        "nfe_per_token": 1.0,
        "probe": probe,
        "train_log": log,
    }
    print("RESULT " + json.dumps({k: v for k, v in result.items() if k != "train_log"}), flush=True)
    return result


@torch.no_grad()
def copy_probe(model, args, device, batch=64):
    """Repeated unique-token sequence probe: seq = W W (K=probe_k unique bytes).
    Score positions i = K..2K-2 (second copy) predicting the next token."""
    rng = np.random.default_rng(args.probe_seed)
    n, k = args.probe_n, args.probe_k
    seqs = np.empty((n, 2 * k), dtype=np.int64)
    for i in range(n):
        w = rng.permutation(VOCAB)[:k]
        seqs[i, :k] = w
        seqs[i, k:] = w
    inputs = torch.from_numpy(seqs[:, :-1])
    targets = torch.from_numpy(seqs[:, 1:])
    correct = 0
    total = 0
    ce_sum = 0.0
    for i in range(0, n, batch):
        inp = inputs[i : i + batch].to(device)
        tgt = targets[i : i + batch].to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = model.forward_clean(inp, block_causal=False, save_kv=False)
        lg = logits[:, k : 2 * k - 1].float()
        t = tgt[:, k : 2 * k - 1]
        ce_sum += float(
            F.cross_entropy(lg.reshape(-1, lg.shape[-1]), t.reshape(-1), reduction="sum").item()
        )
        correct += int((lg.argmax(-1) == t).sum().item())
        total += int(t.numel())
    return {
        "n_seq": n,
        "K": k,
        "positions": total,
        "accuracy": correct / total,
        "ce_nats": ce_sum / total,
        "bpb": ce_sum / total / math.log(2),
        "chance_accuracy": 1.0 / VOCAB,
    }


def selftest():
    # Indicator: strict causal j < t, compares x_{j-1} to x_t.
    x = torch.tensor([[5, 7, 5, 9, 5, 5]])
    ind = induction_indicator(x)
    # t=2 (x=5): j=1 prev=5 -> True; j=0 prev=-1 -> False; j=2 not strict
    assert bool(ind[0, 2, 1]) is True
    assert bool(ind[0, 2, 0]) is False
    assert bool(ind[0, 2, 2]) is False
    # t=4 (x=5): j=1 (prev=5) and j=3 (prev=x2=5) True; j=0 False; j=4 False
    assert ind[0, 4].tolist() == [False, True, False, True, False, False]
    # t=5 (x=5): j=1,3,4 True (prev=x4=5); j=5 excluded
    assert ind[0, 5].tolist() == [False, True, False, True, False, False]

    torch.manual_seed(0)
    model = InductionLM(d=64, layers=2, heads=4, ff=128, K=16, max_len=WIN, beta_init=1.0).eval()
    # causality: perturb future positions doesn't affect earlier logits
    x = torch.randint(0, 256, (2, WIN - 1))
    with torch.no_grad():
        l1, _ = model.forward_clean(x, block_causal=False, save_kv=False)
        x2 = x.clone()
        x2[:, 100:] = torch.randint(0, 256, (2, WIN - 1 - 100))
        l2, _ = model.forward_clean(x2, block_causal=False, save_kv=False)
    err = (l1[:, :100] - l2[:, :100]).abs().max().item()
    assert err < 1e-5, f"induction AR causality leak {err}"
    # beta has gradient and changes logits
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    opt.zero_grad()
    loss = bd.ar_loss(model, torch.randint(0, 256, (2, WIN)))
    loss.backward()
    grads = [layer.beta.grad for layer in model.layers]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    assert any(g.abs().sum().item() > 0 for g in grads), "zero beta grad"
    with torch.no_grad():
        for layer in model.layers:
            layer.beta.zero_()
        _l0, _ = model.forward_clean(x, block_causal=False, save_kv=False)
        l0b, _ = model.forward_clean(x, block_causal=False, save_kv=False)
    # setting equal nonzero beta after perturbation: construct fresh clone
    model2 = InductionLM(d=64, layers=2, heads=4, ff=128, K=16, max_len=WIN, beta_init=1.0).eval()
    with torch.no_grad():
        model2.load_state_dict(model.state_dict())
        for layer in model2.layers:
            layer.beta.fill_(2.0)
        l2b, _ = model2.forward_clean(x, block_causal=False, save_kv=False)
    assert (l2b - l0b).abs().max().item() > 1e-4, "induction bias has no effect"
    print("selftest OK: strict causal indicator, AR causality, beta grad, bias effect")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--selftest", action="store_true")
    p.add_argument("--arms", default="baseline,induction")
    p.add_argument("--data", default="/home/sehaxe/dormouse2/train/data-bytes-v3/train.bytes")
    p.add_argument(
        "--heldout",
        default="/home/sehaxe/dormouse2/train/data-bytes-v3/eval-contract-heldout.bytes",
    )
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--d", type=int, default=512)
    p.add_argument("--layers", type=int, default=8)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--ff", type=int, default=2048)
    p.add_argument("--K", type=int, default=16)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--beta_init", type=float, default=1.0)
    p.add_argument("--probe_n", type=int, default=128)
    p.add_argument("--probe_k", type=int, default=64)
    p.add_argument("--probe_seed", type=int, default=20261222)
    p.add_argument("--log_every", type=int, default=500)
    p.add_argument("--eval_batch", type=int, default=64)
    p.add_argument("--json_out", default="")
    args = p.parse_args()
    if args.selftest:
        selftest()
        return
    device = torch.device("cuda")
    data = bd.ByteWindows(args.data)
    held = bd.ByteWindows(args.heldout)
    results = []
    for arm in [a.strip() for a in args.arms.split(",") if a.strip()]:
        results.append(train_arm(arm, args, device, data, held))
    summary = {
        "task": "induction-bias screen",
        "arms": [{k: v for k, v in r.items() if k != "train_log"} for r in results],
        "args": vars(args),
    }
    if args.json_out:
        os.makedirs(os.path.dirname(args.json_out) or ".", exist_ok=True)
        with open(args.json_out, "w") as f:
            json.dump(summary, f, indent=1)
    # gate summary if both present
    by_arm = {r["arm"]: r for r in results}
    if "baseline" in by_arm and "induction" in by_arm:
        b, ind = by_arm["baseline"], by_arm["induction"]
        d_bpb = ind["heldout_bpb"] - b["heldout_bpb"]
        d_acc = ind["probe"]["accuracy"] - b["probe"]["accuracy"]
        gate = (d_bpb <= -0.02) and (d_acc > 0)
        print(
            "GATE "
            + json.dumps(
                {
                    "baseline_bpb": b["heldout_bpb"],
                    "induction_bpb": ind["heldout_bpb"],
                    "delta_bpb": d_bpb,
                    "baseline_copy_acc": b["probe"]["accuracy"],
                    "induction_copy_acc": ind["probe"]["accuracy"],
                    "delta_copy_acc": d_acc,
                    "bpb_gate": d_bpb <= -0.02,
                    "copy_gate": d_acc > 0,
                    "verdict": "GO" if gate else "KILL",
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
