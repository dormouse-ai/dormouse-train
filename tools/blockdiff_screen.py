#!/usr/bin/env python3
"""EXPONENT HUNT L3: Block-diffusion vs AR screen (standalone prototype).

One small causal transformer (byte-level, vocab 256 + MASK) trained two ways:
  ar  : standard next-token CE, causal attention, 1 forward / token.
  bd  : BD3-LM-style block diffusion (K=8/16, T denoising steps).
        Sequence layout: 128-byte clean context + 256-byte target.
        Clean pass: block-causal transformer -> K/V for every clean block.
        Noisy pass: target tokens masked i.i.d. with prob t; each target
        position attends to clean blocks strictly before its block and to the
        noisy tokens of its own block (teacher forcing on clean prefix).
        ELBO loss (Eq. 8 of Arriola et al. 2025, linear schedule alpha_t=1-t):
            L = E_t E_q [ sum_{masked} CE_i / (L_tgt * t) ]
        Sampling: one block at a time, T denoising forwards + 1 KV-cache
        forward per K tokens -> (T+1)/K sequential forwards (NFE) per token.

No checkpoints are written; only a small JSON result.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB = 257
MASK = 256
CTX = 128
TGT = 256
WIN = CTX + TGT


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
def rope_cache(length: int, dim: int, device: torch.device, dtype: torch.dtype):
    half = dim // 2
    inv = 1.0 / (10000.0 ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    t = torch.arange(length, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv)
    cos = torch.cat([freqs.cos(), freqs.cos()], dim=-1)
    sin = torch.cat([freqs.sin(), freqs.sin()], dim=-1)
    return cos.to(dtype), sin.to(dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, L, D], cos/sin: [L, D]
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    rot = torch.cat([-x2, x1], dim=-1)
    return x * cos[None, None] + rot * sin[None, None]


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class Layer(nn.Module):
    def __init__(self, d: int, heads: int, ff: int):
        super().__init__()
        self.heads = heads
        self.hd = d // heads
        self.norm1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.norm2 = RMSNorm(d)
        self.fc1 = nn.Linear(d, ff, bias=False)
        self.fc2 = nn.Linear(ff, d, bias=False)

    def attn(self, x, cos, sin, mask=None, is_causal=False, kv_ext=None, save_kv=False):
        B, L, D = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(B, L, 3, self.heads, self.hd)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # 3, B, H, L, hd
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        if kv_ext is not None:
            ek, ev = kv_ext
            k_all = torch.cat([ek, k], dim=2)
            v_all = torch.cat([ev, v], dim=2)
        else:
            k_all, v_all = k, v
        y = F.scaled_dot_product_attention(
            q, k_all, v_all, attn_mask=mask, is_causal=is_causal and mask is None
        )
        y = y.transpose(1, 2).reshape(B, L, D)
        return self.proj(y), ((k, v) if save_kv else None)

    def forward(self, x, cos, sin, mask=None, is_causal=False, kv_ext=None, save_kv=False):
        attn, kv = self.attn(x, cos, sin, mask, is_causal, kv_ext, save_kv)
        x = x + attn
        x = x + self.fc2(F.gelu(self.fc1(self.norm2(x))))
        return x, kv


class BlockLM(nn.Module):
    def __init__(self, vocab=VOCAB, d=512, layers=8, heads=8, ff=2048, K=16, max_len=WIN):
        super().__init__()
        self.d, self.K, self.max_len = d, K, max_len
        self.tok_emb = nn.Embedding(vocab, d)
        self.bpos_emb = nn.Embedding(K, d)  # boundary-aware: position within block
        self.layers = nn.ModuleList([Layer(d, heads, ff) for _ in range(layers)])
        self.norm_f = RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.register_buffer("cos", torch.empty(max_len, d // heads), persistent=False)
        self.register_buffer("sin", torch.empty(max_len, d // heads), persistent=False)
        cos, sin = rope_cache(max_len, d // heads, torch.device("cpu"), torch.float32)
        self.cos.copy_(cos)
        self.sin.copy_(sin)

    def _embed(self, x, pos_start):
        _B, L = x.shape
        pos = torch.arange(pos_start, pos_start + L, device=x.device)
        bpos = pos % self.K
        return self.tok_emb(x) + self.bpos_emb(bpos)[None]

    def _rope(self, pos_start, L, device, dtype):
        cos = self.cos[pos_start : pos_start + L].to(device=device, dtype=dtype)
        sin = self.sin[pos_start : pos_start + L].to(device=device, dtype=dtype)
        return cos, sin

    def forward_clean(self, x, block_causal: bool, save_kv: bool = True):
        """AR: block_causal=False -> standard causal. BD clean: block-causal."""
        _B, L = x.shape
        dtype = self.tok_emb.weight.dtype
        h = self._embed(x, 0)
        cos, sin = self._rope(0, L, x.device, dtype)
        mask = None
        if block_causal:
            idx = torch.arange(L, device=x.device) // self.K
            allowed = idx[None, :] <= idx[:, None]  # query block >= key block
            mask = allowed[None]  # broadcast [1, L, L]
        kvs = []
        for layer in self.layers:
            h, kv = layer(h, cos, sin, mask=mask, is_causal=not block_causal, save_kv=save_kv)
            if save_kv:
                kvs.append(kv)
        h = self.norm_f(h)
        logits = self.head(h)
        return logits, kvs

    def forward_noisy(self, x_target, clean_kv, target_start=CTX):
        """x_target: [B, TGT] noisy target tokens. Noise blocks attend to clean
        blocks < own block and to noisy own block."""
        _B, L = x_target.shape
        dtype = self.tok_emb.weight.dtype
        h = self._embed(x_target, target_start)
        cos, sin = self._rope(target_start, L, x_target.device, dtype)
        full_L = clean_kv[0][0].shape[2]
        q_block = (torch.arange(L, device=x_target.device) + target_start) // self.K
        clean_idx = torch.arange(full_L, device=x_target.device) // self.K
        noisy_idx = (torch.arange(L, device=x_target.device) + target_start) // self.K
        clean_allowed = clean_idx[None, :] < q_block[:, None]  # [L, full_L]
        noisy_allowed = noisy_idx[None, :] == q_block[:, None]  # [L, L]
        mask = torch.cat([clean_allowed, noisy_allowed], dim=1)[None]  # [1, L, full_L+L]
        for i, layer in enumerate(self.layers):
            h, _ = layer(h, cos, sin, mask=mask, kv_ext=clean_kv[i], save_kv=False)
        h = self.norm_f(h)
        return self.head(h)


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
class ByteWindows:
    def __init__(self, path: str):
        self.data = np.memmap(path, dtype=np.uint8, mode="r")
        self.n = len(self.data)

    def batch(self, starts: np.ndarray, length: int = WIN) -> torch.Tensor:
        idx = (starts[:, None] - CTX) + np.arange(length)[None, :]
        return torch.from_numpy(self.data[idx].astype(np.int64))


def heldout_starts(n_bytes: int):
    # target chunks of TGT bytes starting at CTX, CTX+TGT, ... with CTX preceding bytes
    starts = np.arange(CTX, n_bytes - TGT + 1, TGT)
    return starts


# ----------------------------------------------------------------------------
# Losses / eval
# ----------------------------------------------------------------------------
def ar_loss(model, x, reduction="mean"):
    # x: [B, WIN]. Input first WIN-1 bytes, score targets x[:, CTX:WIN].
    inp = x[:, : WIN - 1]
    logits, _ = model.forward_clean(inp, block_causal=False, save_kv=False)
    logits = logits[:, CTX - 1 : WIN - 1].float()  # positions predicting x[CTX:WIN]
    tgt = x[:, CTX:WIN]
    ce = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), reduction="none"
    ).view(tgt.shape)
    if reduction == "sum":
        return ce.sum(), tgt.numel()
    return ce.mean()


def sample_t(B, nb, K, t_min, t_max, antithetic, device):
    """Per-block mask rates t_b; optional antithetic/Latin-hypercube sampling
    across batch x blocks as in BD3-LM (Arriola et al. 2025, Sec. 5)."""
    if antithetic:
        eps = torch.rand((B, nb), device=device)
        N = B * nb
        offset = (torch.arange(N, device=device, dtype=eps.dtype) / N).view(B, nb)
        u = (eps / N + offset) % 1.0
    else:
        u = torch.rand((B, nb), device=device)
    t = t_min + u * (t_max - t_min)  # [B, nb]
    return t.repeat_interleave(K, dim=1)  # [B, TGT]


def bd_train_loss(model, x, t_tok, K):
    # x: [B, WIN] clean; clean pass full WIN, noisy pass on target TGT.
    _, clean_kv = model.forward_clean(x, block_causal=True, save_kv=True)
    tgt = x[:, CTX:]
    mask = torch.rand(tgt.shape, device=x.device) < t_tok
    x_noisy = torch.where(mask, torch.full_like(tgt, MASK), tgt)
    logits = model.forward_noisy(x_noisy, clean_kv, target_start=CTX).float()
    ce = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), reduction="none"
    ).view(tgt.shape)
    loss = (ce * mask / t_tok).sum() / tgt.numel()
    return loss, mask.float().mean().item()


def gauss_legendre(n: int):
    nodes, weights = np.polynomial.legendre.leggauss(n)
    t = 0.5 * (nodes + 1.0)
    w = 0.5 * weights
    return t, w


@torch.no_grad()
def eval_ar(model, data: ByteWindows, batch_size=64):
    starts = heldout_starts(data.n)
    total_ce, total_tok = 0.0, 0
    for i in range(0, len(starts), batch_size):
        x = data.batch(starts[i : i + batch_size]).cuda()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ce = ar_loss(model, x, reduction="sum")
        total_ce += ce[0].item()
        total_tok += ce[1]
    return total_ce / total_tok


@torch.no_grad()
def eval_bd(model, data: ByteWindows, batch_size=64, nodes=8):
    starts = heldout_starts(data.n)
    ts, ws = gauss_legendre(nodes)
    run_loss = 0.0
    total_tok = 0
    node_sums = np.zeros(nodes)
    for i in range(0, len(starts), batch_size):
        x = data.batch(starts[i : i + batch_size]).cuda()
        B = x.shape[0]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, clean_kv = model.forward_clean(x, block_causal=True, save_kv=True)
            tgt = x[:, CTX:]
            for ni, (t, w) in enumerate(zip(ts, ws, strict=False)):
                mask = torch.rand(tgt.shape, device=x.device) < float(t)
                x_noisy = torch.where(mask, torch.full_like(tgt, MASK), tgt)
                logits = model.forward_noisy(x_noisy, clean_kv, target_start=CTX).float()
                ce = F.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]),
                    tgt.reshape(-1),
                    reduction="none",
                ).view(tgt.shape)
                loss = (ce * mask).sum() / (tgt.numel() * float(t))
                run_loss += float(w) * loss.item() * B * tgt.numel()
                node_sums[ni] += loss.item() * B * tgt.numel()
        total_tok += B * tgt.numel()
    breakdown = [
        {"t": float(t), "weight": float(w), "loss_nats": float(node_sums[i] / total_tok)}
        for i, (t, w) in enumerate(zip(ts, ws, strict=False))
    ]
    return run_loss / total_tok, breakdown


# ----------------------------------------------------------------------------
# Self test: mask/leakage invariants
# ----------------------------------------------------------------------------
def selftest():
    torch.manual_seed(0)
    model = BlockLM(d=64, layers=2, heads=4, ff=128, K=16, max_len=WIN).eval()
    K = 16
    # AR causality
    x = torch.randint(0, 256, (2, WIN - 1))
    with torch.no_grad():
        l1, _ = model.forward_clean(x, block_causal=False, save_kv=False)
        x2 = x.clone()
        x2[:, 100:] = torch.randint(0, 256, (2, WIN - 1 - 100))
        l2, _ = model.forward_clean(x2, block_causal=False, save_kv=False)
    err = (l1[:, :100] - l2[:, :100]).abs().max().item()
    assert err < 1e-5, f"AR causality leak {err}"
    # BD noisy pass: logits in target block b independent of clean blocks >= b,
    # of noisy other blocks; dependent on noisy own block and clean previous.
    xx = torch.randint(0, 256, (1, WIN))
    with torch.no_grad():
        _, kv = model.forward_clean(xx, block_causal=True, save_kv=True)
        xt = xx[:, CTX:]
        xt_noisy = torch.where(torch.rand(xt.shape) < 0.5, torch.full_like(xt, MASK), xt)
        base = model.forward_noisy(xt_noisy, kv, target_start=CTX)
        b = 5  # target block index (global block 8+5)
        lo, hi = b * K, (b + 1) * K
        # perturb clean future/same block (global blocks >= 8+b)
        xx2 = xx.clone()
        xx2[:, CTX + lo :] = torch.randint(0, 256, (1, TGT - lo))
        _, kv2 = model.forward_clean(xx2, block_causal=True, save_kv=True)
        out2 = model.forward_noisy(xt_noisy, kv2, target_start=CTX)
        d_future = (base[:, lo:hi] - out2[:, lo:hi]).abs().max().item()
        assert d_future < 1e-5, f"BD clean-future leak {d_future}"
        # perturb clean previous block
        xx3 = xx.clone()
        xx3[:, CTX + lo - K : CTX + lo] = torch.randint(0, 256, (1, K))
        _, kv3 = model.forward_clean(xx3, block_causal=True, save_kv=True)
        out3 = model.forward_noisy(xt_noisy, kv3, target_start=CTX)
        d_prev = (base[:, lo:hi] - out3[:, lo:hi]).abs().max().item()
        assert d_prev > 1e-4, f"BD clean-prev unused {d_prev}"
        # perturb noisy own block
        xt4 = xt_noisy.clone()
        xt4[:, lo:hi] = torch.randint(0, 256, (1, K))
        out4 = model.forward_noisy(xt4, kv, target_start=CTX)
        d_own = (base[:, lo:hi] - out4[:, lo:hi]).abs().max().item()
        assert d_own > 1e-4, f"BD noisy-own unused {d_own}"
        # perturb noisy future block
        xt5 = xt_noisy.clone()
        xt5[:, hi:] = torch.randint(0, 256, (1, TGT - hi))
        out5 = model.forward_noisy(xt5, kv, target_start=CTX)
        d_nf = (base[:, lo:hi] - out5[:, lo:hi]).abs().max().item()
        assert d_nf < 1e-5, f"BD noisy-future leak {d_nf}"
        # perturb noisy previous target block
        xt6 = xt_noisy.clone()
        xt6[:, :lo] = torch.randint(0, 256, (1, lo))
        out6 = model.forward_noisy(xt6, kv, target_start=CTX)
        d_np = (base[:, lo:hi] - out6[:, lo:hi]).abs().max().item()
        assert d_np < 1e-5, f"BD noisy-prev leak {d_np}"
    # K=1 limit: ELBO E_t is t-independent for masked-token conditional
    model1 = BlockLM(d=64, layers=2, heads=4, ff=128, K=1, max_len=WIN).eval()
    x = torch.randint(0, 256, (2, WIN))
    with torch.no_grad():
        _, kv = model1.forward_clean(x, block_causal=True, save_kv=True)
        tgt = x[:, CTX:]
        xt = torch.where(torch.rand(tgt.shape) < 0.5, torch.full_like(tgt, MASK), tgt)
        logits = model1.forward_noisy(xt, kv, target_start=CTX).float()
        ce = F.cross_entropy(logits.reshape(-1, VOCAB), tgt.reshape(-1), reduction="none").view(
            tgt.shape
        )
        mask = xt == MASK
        v_half = (ce * mask).sum() / (tgt.numel() * 0.5)
        # deterministic equivalent at t=0.25 with same mask layout: re-mask
        print(
            "selftest OK: AR causal, BD clean-prefix/no-leak invariants, K=1 elbo sample",
            float(v_half),
        )


# ----------------------------------------------------------------------------
# Train / bench
# ----------------------------------------------------------------------------
def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def make_opt(model, lr, wd):
    return torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=wd)


def lr_at(step, steps, base_lr, warmup):
    if step < warmup:
        return base_lr * (step + 1) / warmup
    prog = (step - warmup) / max(1, steps - warmup)
    return base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))


def train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda")
    data = ByteWindows(args.data)
    held = ByteWindows(args.heldout)
    model = (
        BlockLM(d=args.d, layers=args.layers, heads=args.heads, ff=args.ff, K=args.K)
        .to(device)
        .to(torch.float32)
    )
    n_params = count_params(model)
    opt = make_opt(model, args.lr, args.wd)
    rng = np.random.default_rng(args.seed)
    print(
        f"[{args.mode}] params={n_params:,} K={args.K} T={args.T} steps={args.steps} "
        f"batch={args.batch} seq={CTX}+{TGT} d={args.d} L={args.layers} seed={args.seed}",
        flush=True,
    )
    t0 = time.time()
    log = []
    for step in range(args.steps):
        lr = lr_at(step, args.steps, args.lr, args.warmup)
        for g in opt.param_groups:
            g["lr"] = lr
        starts = rng.integers(CTX, data.n - TGT, size=args.batch, dtype=np.int64)
        x = data.batch(starts).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if args.mode == "ar":
                loss = ar_loss(model, x)
            else:
                nb = TGT // args.K
                t_tok = sample_t(
                    args.batch,
                    nb,
                    args.K,
                    args.t_min,
                    args.t_max,
                    args.antithetic,
                    x.device,
                )
                loss, _ = bd_train_loss(model, x, t_tok, args.K)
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
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        if args.mode == "ar":
            heldout_nats = eval_ar(model, held, batch_size=args.eval_batch)
            breakdown = None
        else:
            heldout_nats, breakdown = eval_bd(
                model, held, batch_size=args.eval_batch, nodes=args.eval_nodes
            )
    eval_s = time.time() - te0
    bpb = heldout_nats / math.log(2)
    if breakdown is not None:
        for row in breakdown:
            print(
                f"  t={row['t']:.3f} w={row['weight']:.3f} "
                f"loss={row['loss_nats']:.4f} nats bpb={row['loss_nats'] / math.log(2):.4f}",
                flush=True,
            )
    nfe_per_tok = 1.0 if args.mode == "ar" else (args.T + 1.0) / args.K
    result = {
        "mode": args.mode,
        "K": args.K,
        "T": args.T,
        "params": n_params,
        "steps": args.steps,
        "batch": args.batch,
        "seq_context": CTX,
        "seq_target": TGT,
        "d": args.d,
        "layers": args.layers,
        "heads": args.heads,
        "ff": args.ff,
        "lr": args.lr,
        "wd": args.wd,
        "warmup": args.warmup,
        "seed": args.seed,
        "t_min": args.t_min,
        "t_max": args.t_max,
        "antithetic": bool(args.antithetic),
        "train_s": round(train_s, 2),
        "eval_s": round(eval_s, 2),
        "heldout_nats": heldout_nats,
        "heldout_bpb": bpb,
        "eval_breakdown": breakdown,
        "eval_tokens": int(len(heldout_starts(held.n)) * TGT),
        "nfe_per_token": nfe_per_tok,
        "train_log": log,
    }
    if args.json_out:
        os.makedirs(os.path.dirname(args.json_out), exist_ok=True)
        with open(args.json_out, "w") as f:
            json.dump(result, f, indent=1)
    print("RESULT " + json.dumps({k: v for k, v in result.items() if k != "train_log"}), flush=True)


def bench(args):
    torch.manual_seed(0)
    device = torch.device("cuda")
    data = ByteWindows(args.data)
    model = BlockLM(d=args.d, layers=args.layers, heads=args.heads, ff=args.ff, K=args.K).to(device)
    opt = make_opt(model, args.lr, args.wd)
    rng = np.random.default_rng(0)
    for step in range(args.steps):
        starts = rng.integers(CTX, data.n - TGT, size=args.batch, dtype=np.int64)
        x = data.batch(starts).to(device)
        if step == 1:
            torch.cuda.synchronize()
            t0 = time.time()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if args.mode == "ar":
                loss = ar_loss(model, x)
            else:
                t_tok = sample_t(
                    args.batch,
                    TGT // args.K,
                    args.K,
                    args.t_min,
                    args.t_max,
                    args.antithetic,
                    x.device,
                )
                loss, _ = bd_train_loss(model, x, t_tok, args.K)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    torch.cuda.synchronize()
    dt = (time.time() - t0) / max(1, args.steps - 1)
    print(f"bench {args.mode}: {dt * 1000:.1f} ms/step (batch={args.batch})")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--selftest", action="store_true")
    p.add_argument("--bench", action="store_true")
    p.add_argument("--mode", choices=["ar", "bd"], default="ar")
    p.add_argument("--data", default="/home/sehaxe/dormouse2/train/data-bytes-v3/train.bytes")
    p.add_argument(
        "--heldout",
        default="/home/sehaxe/dormouse2/train/data-bytes-v3/eval-contract-heldout.bytes",
    )
    p.add_argument("--K", type=int, default=16)
    p.add_argument("--T", type=int, default=4)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--d", type=int, default=512)
    p.add_argument("--layers", type=int, default=8)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--ff", type=int, default=2048)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--t_min", type=float, default=0.02)
    p.add_argument("--t_max", type=float, default=1.0)
    p.add_argument("--antithetic", action="store_true")
    p.add_argument("--log_every", type=int, default=100)
    p.add_argument("--eval_batch", type=int, default=64)
    p.add_argument("--eval_nodes", type=int, default=8)
    p.add_argument("--json_out", default="")
    args = p.parse_args()
    if args.selftest:
        selftest()
    elif args.bench:
        bench(args)
    else:
        train(args)


if __name__ == "__main__":
    main()
