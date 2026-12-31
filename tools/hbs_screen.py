#!/usr/bin/env python3
"""EXPONENT HUNT: HBS-FFN screen (Hash-Balanced Static Router-Free FFN).

Byte-level AR screen reusing blockdiff_screen.py's skeleton (25.4M dense,
8L d=512, ff=2048, 4000 steps, batch 32, AdamW cosine, eval-contract heldout).

HBS-FFN: replace each layer's dense GELU FFN (fc1/fc2) with E experts of
width ff_e, routed statically by the input token at that position (which is
the previous token of the predicted target):
    expert_id[b, i] = g(x[b, i])
g is a fixed V->{0..E-1} map built once by greedy LPT over train.bytes byte
frequencies. No router parameters, no aux loss. Tokens are grouped per expert
(one sort per forward, reused across layers), each expert runs its own
W1[e], W2[e]; total active FFN FLOPs = 1/rho of dense FFN, params = E*rho
times dense FFN. No checkpoints are written.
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
SEQ_IN = WIN - 1  # 383 input positions for AR


# ----------------------------------------------------------------------------
# Routing maps
# ----------------------------------------------------------------------------
def byte_freqs(path: str, chunk: int = 50_000_000) -> np.ndarray:
    data = np.memmap(path, dtype=np.uint8, mode="r")
    n = len(data)
    cnt = np.zeros(256, dtype=np.int64)
    for i in range(0, n, chunk):
        cnt += np.bincount(data[i : i + chunk], minlength=256)
    return cnt.astype(np.float64) / float(n)


def lpt_map(freqs: np.ndarray, E: int) -> np.ndarray:
    order = np.argsort(-freqs, kind="stable")
    loads = np.zeros(E, dtype=np.float64)
    g = np.empty(256, dtype=np.int64)
    for b in order:
        j = int(np.argmin(loads))
        g[int(b)] = j
        loads[j] += freqs[int(b)]
    return g


def shuffled_map(base: np.ndarray, E: int, seed: int = 0) -> np.ndarray:
    """Same bucket sizes as base, bytes randomly permuted across buckets."""
    rng = np.random.default_rng(seed)
    counts = np.bincount(base, minlength=E)
    buckets = []
    for e in range(E):
        buckets.append(list(np.where(base == e)[0]))
    all_bytes = np.concatenate([np.array(b) for b in buckets])
    rng.shuffle(all_bytes)
    g = np.empty(256, dtype=np.int64)
    pos = 0
    for e in range(E):
        k = int(counts[e])
        g[all_bytes[pos : pos + k]] = e
        pos += k
    return g


def map_load_stats(g: np.ndarray, freqs: np.ndarray, E: int) -> dict:
    loads = np.zeros(E, dtype=np.float64)
    np.add.at(loads, g, freqs)
    return {
        "load_max_ratio": float(loads.max() * E),
        "load_min_ratio": float(loads.min() * E),
        "load_max": float(loads.max()),
        "load_min": float(loads.min()),
        "dead": int((loads == 0).sum()),
        "loads": [round(float(x), 5) for x in loads],
    }


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
class HBSLayer(nn.Module):
    def __init__(self, d: int, heads: int, ff_e: int, E: int):
        super().__init__()
        self.heads = heads
        self.hd = d // heads
        self.E = E
        self.norm1 = bd.RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.norm2 = bd.RMSNorm(d)
        self.W1 = nn.Parameter(torch.empty(E, ff_e, d))
        self.W2 = nn.Parameter(torch.empty(E, d, ff_e))
        b1 = 1.0 / math.sqrt(d)
        b2 = 1.0 / math.sqrt(ff_e)
        with torch.no_grad():
            self.W1.uniform_(-b1, b1)
            self.W2.uniform_(-b2, b2)

    def attn(self, x, cos, sin, mask=None, is_causal=False, kv_ext=None, save_kv=False):
        return bd.Layer.attn(self, x, cos, sin, mask, is_causal, kv_ext, save_kv)

    def forward(self, x, cos, sin, order, inv_idx, offs, idxs):
        attn, _ = self.attn(x, cos, sin, is_causal=True, save_kv=False)
        x = x + attn
        h = self.norm2(x)
        B, L, D = h.shape
        flat = h.reshape(B * L, D)
        if x.is_cuda:
            xs = flat[order].to(torch.bfloat16)
            y = F.grouped_mm(xs, self.W1.transpose(-2, -1).to(torch.bfloat16), offs=offs)
            y = F.gelu(y)
            y = F.grouped_mm(y, self.W2.transpose(-2, -1).to(torch.bfloat16), offs=offs)
            y_flat = y[inv_idx]
        else:
            ys = []
            for e, ix in enumerate(idxs):
                if ix.numel() == 0:
                    continue
                xe = flat[ix]
                ye = F.linear(F.gelu(F.linear(xe, self.W1[e])), self.W2[e])
                ys.append(ye)
            y_flat = torch.cat(ys, dim=0)[inv_idx]
        return x + y_flat.view(B, L, D)


class HBSLM(bd.BlockLM):
    def __init__(
        self,
        vocab=VOCAB,
        d=512,
        layers=8,
        heads=8,
        ff_e=1024,
        E=16,
        gmap: np.ndarray | None = None,
        K=16,
        max_len=WIN,
    ):
        super().__init__(vocab, d, layers, heads, ff_e, K, max_len)
        self.E = E
        self.ff_e = ff_e
        self.layers = nn.ModuleList([HBSLayer(d, heads, ff_e, E) for _ in range(layers)])
        gm = np.zeros(256, dtype=np.int64) if gmap is None else np.asarray(gmap, dtype=np.int64)
        self.register_buffer("gmap", torch.from_numpy(gm), persistent=False)

    def route(self, x: torch.Tensor):
        """x: [B, L] input tokens -> per-expert index lists and inverse perm."""
        ids = self.gmap.cpu().numpy()[x.detach().cpu().numpy()].ravel()
        N = ids.shape[0]
        order = np.argsort(ids, kind="stable")
        counts = np.bincount(ids, minlength=self.E)
        inv = np.empty(N, dtype=np.int64)
        inv[order] = np.arange(N)
        dev = x.device
        order_t = torch.from_numpy(order).to(dev)
        idxs = list(torch.split(order_t, [int(c) for c in counts]))
        inv_t = torch.from_numpy(inv).to(dev)
        offs = torch.from_numpy(np.cumsum(counts).astype(np.int32)).to(dev)
        return order_t, inv_t, offs, idxs, counts

    def forward_clean(self, x, block_causal: bool = False, save_kv: bool = True):
        assert not block_causal, "HBS screen is AR-only"
        _B, L = x.shape
        dtype = self.tok_emb.weight.dtype
        h = self._embed(x, 0)
        cos, sin = self._rope(0, L, x.device, dtype)
        order, inv_idx, offs, idxs, _ = self.route(x)
        for layer in self.layers:
            h = layer(h, cos, sin, order, inv_idx, offs, idxs)
        h = self.norm_f(h)
        return self.head(h), []


# ----------------------------------------------------------------------------
# FLOP accounting (forward FLOPs per input token; MAC = 2 FLOPs)
# ----------------------------------------------------------------------------
def flops_per_token(d: int, layers: int, ff: int, L: int = SEQ_IN) -> dict:
    attn_linear = layers * 8 * d * d  # qkv 3d*d + proj d*d
    attn_scores = layers * 2 * d * (L + 1)  # causal QK^T + PV avg
    ffn = layers * 4 * d * ff  # fc1 + fc2 (GELU MLP)
    head = 2 * d * VOCAB
    total = attn_linear + attn_scores + ffn + head
    return {
        "attn_linear": attn_linear,
        "attn_scores": attn_scores,
        "ffn": ffn,
        "head": head,
        "total": total,
    }


# ----------------------------------------------------------------------------
# Selftest
# ----------------------------------------------------------------------------
def selftest():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    freqs = rng.dirichlet(np.ones(256))
    g = lpt_map(freqs, 4)
    stats = map_load_stats(g, freqs, 4)
    assert stats["dead"] == 0
    assert stats["load_max_ratio"] <= 1.25 + 1e-6
    # shuffled preserves bucket sizes
    gs = shuffled_map(g, 4, seed=0)
    assert np.array_equal(np.bincount(g, minlength=4), np.bincount(gs, minlength=4))
    # model equivalence to manual per-token expert FFN
    m = HBSLM(vocab=VOCAB, d=64, layers=2, heads=4, ff_e=32, E=4, gmap=g, K=16).eval()
    x = torch.randint(0, 256, (2, 40))
    with torch.no_grad():
        logits, _ = m.forward_clean(x, block_causal=False, save_kv=False)
        # manual recompute hidden before head: run layers token-by-token
        h = m._embed(x, 0)
        cos, sin = m._rope(0, 40, x.device, m.tok_emb.weight.dtype)
        for layer in m.layers:
            a, _ = layer.attn(h, cos, sin, is_causal=True)
            h = h + a
            hn = layer.norm2(h)
            out = torch.zeros_like(hn)
            for b in range(2):
                for t in range(40):
                    e = int(g[int(x[b, t])])
                    y = F.linear(F.gelu(F.linear(hn[b, t], layer.W1[e])), layer.W2[e])
                    out[b, t] = y
            h = h + out
        ref = m.head(m.norm_f(h))
    err = (logits - ref).abs().max().item()
    assert err < 1e-4, f"manual equivalence err {err}"
    # causality: perturb positions >= 20, logits[:, :20] unchanged
    x2 = x.clone()
    x2[:, 20:] = torch.randint(0, 256, (2, 20))
    with torch.no_grad():
        l2, _ = m.forward_clean(x2, block_causal=False, save_kv=False)
    cerr = (logits[:, :20] - l2[:, :20]).abs().max().item()
    assert cerr < 1e-5, f"causality leak {cerr}"
    # routing uses current input token
    order, _inv, _offs, _idxs, counts = m.route(x)
    assert int(counts.sum()) == 2 * 40
    flat_ids = g[x.numpy()].ravel()
    assert np.array_equal(flat_ids[order.cpu().numpy()], np.sort(flat_ids))
    # param count ratio check for E=16 ff_e=1024 vs dense ff=2048
    dense = bd.BlockLM(d=512, layers=8, heads=8, ff=2048, K=16).eval()
    hbs = HBSLM(d=512, layers=8, heads=8, ff_e=1024, E=16, gmap=g, K=16).eval()
    pd = sum(p.numel() for p in dense.parameters())
    ph = sum(p.numel() for p in hbs.parameters())
    assert pd == 25445888, pd
    assert ph == 25445888 - 8 * 2 * 512 * 2048 + 8 * 16 * 2 * 512 * 1024, ph
    print(
        f"selftest OK: equiv_err={err:.2e} causal_leak={cerr:.2e} "
        f"dense_params={pd:,} hbs16_params={ph:,}",
        flush=True,
    )


# ----------------------------------------------------------------------------
# Train / run arm
# ----------------------------------------------------------------------------
def build_model(arm: str, args, gmap: np.ndarray | None, device):
    if arm in ("dense", "dense_small"):
        ff = 2048 if arm == "dense" else 1024
        return bd.BlockLM(d=args.d, layers=args.layers, heads=args.heads, ff=ff, K=16).to(
            device
        ).to(torch.float32), ff
    if arm in ("hbs16", "hbs16_shuf", "hbs16_rand"):
        return HBSLM(
            d=args.d,
            layers=args.layers,
            heads=args.heads,
            ff_e=1024,
            E=16,
            gmap=gmap,
            K=16,
        ).to(device).to(torch.float32), 1024
    if arm in ("hbs32",):
        return HBSLM(
            d=args.d,
            layers=args.layers,
            heads=args.heads,
            ff_e=512,
            E=32,
            gmap=gmap,
            K=16,
        ).to(device).to(torch.float32), 512
    raise ValueError(arm)


def run_arm(arm: str, args, gmap: np.ndarray | None, freqs: np.ndarray):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda")
    data = bd.ByteWindows(args.data)
    held = bd.ByteWindows(args.heldout)
    model, ff = build_model(arm, args, gmap, device)
    n_params = sum(p.numel() for p in model.parameters())
    steps = args.steps
    if steps is None:
        base_flops = flops_per_token(args.d, args.layers, 2048)["total"]
        arm_flops = flops_per_token(args.d, args.layers, ff)["total"]
        steps = round(args.base_steps * base_flops / arm_flops)
    opt = bd.make_opt(model, args.lr, args.wd)
    rng = np.random.default_rng(args.seed)
    fl = flops_per_token(args.d, args.layers, ff)
    base_fl = flops_per_token(args.d, args.layers, 2048)
    print(
        f"[{arm}] params={n_params:,} ff={ff} E={getattr(model, 'E', 1)} "
        f"steps={steps} flops/tok={fl['total']:,} "
        f"flops_ratio_vs_dense={base_fl['total'] / fl['total']:.4f} "
        f"total_train_flops={steps * fl['total'] * args.batch * SEQ_IN / 1e15:.4f} PFLOP-passes",
        flush=True,
    )
    t0 = time.time()
    log = []
    for step in range(steps):
        lr = bd.lr_at(step, steps, args.lr, args.warmup)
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
        if step % args.log_every == 0 or step == steps - 1:
            el = time.time() - t0
            msg = (
                f"  step {step + 1}/{steps} loss={loss.item():.4f} nats "
                f"bpb={loss.item() / math.log(2):.4f} lr={lr:.2e} gnorm={float(gn):.2f} "
                f"t={el:.1f}s"
            )
            print(msg, flush=True)
            log.append({"step": step + 1, "loss_nats": loss.item(), "lr": lr, "elapsed_s": el})
    train_s = time.time() - t0
    model.eval()
    te0 = time.time()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        heldout_nats = bd.eval_ar(model, held, batch_size=args.eval_batch)
    eval_s = time.time() - te0
    bpb = heldout_nats / math.log(2)
    result = {
        "arm": arm,
        "params": n_params,
        "E": int(getattr(model, "E", 1)),
        "ff": ff,
        "steps": steps,
        "batch": args.batch,
        "seq_in": SEQ_IN,
        "d": args.d,
        "layers": args.layers,
        "heads": args.heads,
        "lr": args.lr,
        "wd": args.wd,
        "warmup": args.warmup,
        "seed": args.seed,
        "train_s": round(train_s, 2),
        "eval_s": round(eval_s, 2),
        "heldout_nats": heldout_nats,
        "heldout_bpb": bpb,
        "eval_tokens": int(len(bd.heldout_starts(held.n)) * TGT),
        "flops_per_token": fl,
        "flops_ratio_vs_dense": base_fl["total"] / fl["total"],
        "total_train_flops": steps * fl["total"] * args.batch * SEQ_IN,
        "train_log": log,
    }
    if isinstance(model, HBSLM):
        stats = map_load_stats(gmap, freqs, model.E)
        result["route_stats"] = stats
    if args.json_dir:
        os.makedirs(args.json_dir, exist_ok=True)
        p = os.path.join(args.json_dir, f"EXP-HBS-{arm}.json")
        with open(p, "w") as f:
            json.dump(result, f, indent=1)
    print(
        "RESULT "
        + json.dumps({k: v for k, v in result.items() if k not in ("train_log", "route_stats")}),
        flush=True,
    )
    del model, opt
    torch.cuda.empty_cache()
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--selftest", action="store_true")
    p.add_argument("--arms", default="dense")
    p.add_argument("--data", default="/home/sehaxe/dormouse2/train/data-bytes-v3/train.bytes")
    p.add_argument(
        "--heldout",
        default="/home/sehaxe/dormouse2/train/data-bytes-v3/eval-contract-heldout.bytes",
    )
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--base_steps", type=int, default=4000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--d", type=int, default=512)
    p.add_argument("--layers", type=int, default=8)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log_every", type=int, default=500)
    p.add_argument("--eval_batch", type=int, default=64)
    p.add_argument("--json_dir", default="research")
    args = p.parse_args()
    if args.selftest:
        selftest()
        return
    freqs = byte_freqs(args.data)
    g16 = lpt_map(freqs, 16)
    g32 = lpt_map(freqs, 32)
    g16s = shuffled_map(g16, 16, seed=args.seed)
    rng = np.random.default_rng(args.seed)
    g16r = rng.integers(0, 16, size=256)
    print(
        "LPT stats E16 "
        + json.dumps({k: v for k, v in map_load_stats(g16, freqs, 16).items() if k != "loads"}),
        flush=True,
    )
    print(
        "LPT stats E32 "
        + json.dumps({k: v for k, v in map_load_stats(g32, freqs, 32).items() if k != "loads"}),
        flush=True,
    )
    print(
        "SHUF stats E16 "
        + json.dumps({k: v for k, v in map_load_stats(g16s, freqs, 16).items() if k != "loads"}),
        flush=True,
    )
    maps = {
        "hbs16": g16,
        "hbs32": g32,
        "hbs16_shuf": g16s,
        "hbs16_rand": g16r,
    }
    for arm in [a.strip() for a in args.arms.split(",") if a.strip()]:
        run_arm(arm, args, maps.get(arm), freqs)


if __name__ == "__main__":
    main()
