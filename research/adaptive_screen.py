#!/usr/bin/env python3
"""EXPONENT HUNT: adaptive-compute (per-token halting / early-exit) screen.

Standalone CPU-ready screen on the act_screen.py skeleton: byte vocab 257
(256 bytes + unused MASK slot), L=8 layers, d=512, 8 heads, ff=2048 SwiGLU,
WIN=384 (128 context + 256 target), 4000 steps, batch 32, seed 0, eval on
data-bytes-v3/eval-contract-heldout.bytes (601,600 target bytes). No
checkpoints written; only a JSON summary.

Arms (--arm):
  dense  : plain L-layer AR transformer (SwiGLU), baseline.
  halt   : L SwiGLU layers + a halting head h_k(x) -> 1 (Linear d -> 1) on
           every layer k=1..L-1. Per-token stop distribution:
             sigma_k = sigmoid(h_k(x_k))
             p_k = sigma_k * prod_{j<k} (1 - sigma_j)   (k < L)
             p_L = prod_{j<L} (1 - sigma_j)             (remainder)
           Training computes all layers and every exit head; loss is
             sum_k p_k * CE_k + lambda * sum_k k * p_k
           where CE_k is the per-token cross-entropy of layer k's logits and
           lambda is --ponder (0.01 / 0.02 / 0.05).
  shared : one SwiGLU layer weight-tied over T=L steps (recurrent depth)
           with a learned per-step embedding (std 0.02) and per-step
           halting heads; same ACT loss/eval as halt.

Eval for halt/shared: a token exits at the first layer k where the
cumulative stop probability reaches 1 - eps (standard ACT threshold,
eps=--eps, default 0.01); the reported logits come from that exit layer.
Effective FLOP ratio is reported as mean exit depth / L.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB = 257  # 256 bytes + unused MASK slot, matches act_screen.py skeleton
MASK = 256
CTX = 128
TGT = 256
WIN = CTX + TGT


# ----------------------------------------------------------------------------
# Model pieces (copied from act_screen.py: SwiGLU skeleton)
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


class SwiGLUFFN(nn.Module):
    def __init__(self, d: int, ff: int):
        super().__init__()
        self.gate = nn.Linear(d, ff, bias=False)
        self.up = nn.Linear(d, ff, bias=False)
        self.down = nn.Linear(ff, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Layer(nn.Module):
    def __init__(self, d: int, heads: int, ff: int):
        super().__init__()
        self.heads = heads
        self.hd = d // heads
        self.norm1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.norm2 = RMSNorm(d)
        self.ffn = SwiGLUFFN(d, ff)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        B, L, D = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(B, L, 3, self.heads, self.hd)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # 3, B, H, L, hd
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).reshape(B, L, D)
        x = x + self.proj(y)
        x = x + self.ffn(self.norm2(x))
        return x


class AdaptiveLM(nn.Module):
    def __init__(
        self, arm: str = "dense", vocab: int = VOCAB, d: int = 512,
        layers: int = 8, heads: int = 8, ff: int = 2048, K: int = 16,
        max_len: int = WIN,
    ):
        super().__init__()
        if arm not in ("dense", "halt", "shared"):
            raise ValueError(f"unknown arm {arm}")
        self.arm = arm
        self.d, self.K, self.max_len = d, K, max_len
        self.n_layers = layers
        self.tok_emb = nn.Embedding(vocab, d)
        self.bpos_emb = nn.Embedding(K, d)  # position-within-block, as act_screen
        if arm == "shared":
            self.shared_layer = Layer(d, heads, ff)
            self.step_emb = nn.Embedding(layers, d)
            nn.init.normal_(self.step_emb.weight, std=0.02)
        else:
            self.layers = nn.ModuleList([Layer(d, heads, ff) for _ in range(layers)])
        if arm in ("halt", "shared"):
            self.halt_heads = nn.ModuleList([nn.Linear(d, 1) for _ in range(layers - 1)])
        else:
            self.halt_heads = nn.ModuleList()
        self.norm_f = RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.register_buffer("cos", torch.empty(max_len, d // heads), persistent=False)
        self.register_buffer("sin", torch.empty(max_len, d // heads), persistent=False)
        cos, sin = rope_cache(max_len, d // heads, torch.device("cpu"), torch.float32)
        self.cos.copy_(cos)
        self.sin.copy_(sin)

    def forward_states(self, x: torch.Tensor):
        """Return (states, halt_logits): L hidden states (B,T,D) and L-1
        halting logits (B,T) for halt/shared arms."""
        B, L = x.shape
        pos = torch.arange(L, device=x.device)
        h = self.tok_emb(x) + self.bpos_emb(pos % self.K)[None]
        dtype = self.tok_emb.weight.dtype
        cos = self.cos[:L].to(device=x.device, dtype=dtype)
        sin = self.sin[:L].to(device=x.device, dtype=dtype)
        states, halts = [], []
        for k in range(self.n_layers):
            if self.arm == "shared":
                step = self.step_emb.weight[k]
                h = self.shared_layer(h + step[None, None], cos, sin)
            else:
                h = self.layers[k](h, cos, sin)
            states.append(h)
            if k < self.n_layers - 1 and self.arm in ("halt", "shared"):
                halts.append(self.halt_heads[k](h).squeeze(-1))
        return states, halts

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        states, _ = self.forward_states(x)
        return self.head(self.norm_f(states[-1]))


# ----------------------------------------------------------------------------
# Data / loss / eval
# ----------------------------------------------------------------------------
class ByteWindows:
    def __init__(self, path: str):
        self.data = np.memmap(path, dtype=np.uint8, mode="r")
        self.n = len(self.data)

    def batch(self, starts: np.ndarray, length: int = WIN) -> torch.Tensor:
        idx = (starts[:, None] - CTX) + np.arange(length)[None, :]
        return torch.from_numpy(self.data[idx].astype(np.int64))


def heldout_starts(n_bytes: int):
    return np.arange(CTX, n_bytes - TGT + 1, TGT)


def ar_loss(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    inp = x[:, : WIN - 1]
    logits = model(inp)[:, CTX - 1 : WIN - 1].float()
    tgt = x[:, CTX:WIN]
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1))


def autocast(device: torch.device):
    if device.type == "cuda":
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def halt_probs(halt_logits: list[torch.Tensor], sl: slice) -> torch.Tensor:
    """ACT per-token stop distribution over layers, shape (L, B, T), sums
    over L to 1."""
    probs = []
    survive = None
    for hl in halt_logits:
        sig = torch.sigmoid(hl[:, sl].float())
        if survive is None:
            survive = torch.ones_like(sig)
        probs.append(sig * survive)
        survive = survive * (1.0 - sig)
    probs.append(survive)
    return torch.stack(probs, dim=0)


def adaptive_loss(
    model: AdaptiveLM, x: torch.Tensor, ponder: float,
    ctx: int = CTX, tgt_len: int = TGT,
):
    """ACT weighted CE + ponder * expected depth. Returns (loss, ce, depth)."""
    inp = x[:, : x.shape[1] - 1]
    states, halts = model.forward_states(inp)
    sl = slice(ctx - 1, ctx - 1 + tgt_len)
    targets = x[:, ctx : ctx + tgt_len]
    probs = halt_probs(halts, sl)
    B, T = targets.shape
    flat_t = targets.reshape(-1)
    total_ce = torch.zeros_like(probs[0])
    exp_depth = torch.zeros_like(probs[0])
    for k, h in enumerate(states):
        logits = model.head(model.norm_f(h[:, sl])).float()
        ce = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), flat_t, reduction="none"
        ).reshape(B, T)
        total_ce = total_ce + probs[k] * ce
        exp_depth = exp_depth + (k + 1) * probs[k]
    return total_ce.mean() + ponder * exp_depth.mean(), total_ce.mean(), exp_depth.mean()


@torch.no_grad()
def exit_logits(
    model: AdaptiveLM, inp: torch.Tensor, eps: float = 0.01,
    ctx: int = CTX, tgt_len: int = TGT,
):
    """ACT threshold exit at eval: first layer k with cumsum(p)_k >= 1 - eps,
    else last layer. Returns (selected logits (B,T,V), exit_idx (B,T) zero-
    based, probs (L,B,T))."""
    states, halts = model.forward_states(inp)
    sl = slice(ctx - 1, ctx - 1 + tgt_len)
    probs = halt_probs(halts, sl)
    exit_idx = (probs.cumsum(dim=0) < (1.0 - eps)).sum(dim=0)
    exit_idx = exit_idx.clamp(max=probs.shape[0] - 1)
    B, T = exit_idx.shape
    out = torch.empty(B, T, model.head.out_features, device=inp.device, dtype=torch.float32)
    for k in range(probs.shape[0]):
        mask = exit_idx == k
        if mask.any():
            hk = states[k][:, sl][mask]
            out[mask] = model.head(model.norm_f(hk)).float()
    return out, exit_idx, probs


@torch.no_grad()
def eval_ar(model: nn.Module, data: ByteWindows, device: torch.device, batch_size: int = 64):
    starts = heldout_starts(data.n)
    total_ce, total_tok = 0.0, 0
    for i in range(0, len(starts), batch_size):
        x = data.batch(starts[i : i + batch_size]).to(device)
        with autocast(device):
            inp = x[:, : WIN - 1]
            logits = model(inp)[:, CTX - 1 : WIN - 1].float()
            ce = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                x[:, CTX:WIN].reshape(-1),
                reduction="sum",
            )
        total_ce += ce.item()
        total_tok += x[:, CTX:WIN].numel()
    return total_ce / total_tok


@torch.no_grad()
def eval_adaptive(
    model: AdaptiveLM, data: ByteWindows, device: torch.device,
    eps: float = 0.01, batch_size: int = 64,
):
    starts = heldout_starts(data.n)
    total_ce, total_tok, total_depth = 0.0, 0, 0.0
    for i in range(0, len(starts), batch_size):
        x = data.batch(starts[i : i + batch_size]).to(device)
        with autocast(device):
            logits, exit_idx, _ = exit_logits(model, x[:, : WIN - 1], eps=eps)
            ce = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                x[:, CTX:WIN].reshape(-1),
                reduction="sum",
            )
        total_ce += ce.item()
        total_tok += x[:, CTX:WIN].numel()
        total_depth += (exit_idx.float() + 1.0).sum().item()
    return total_ce / total_tok, total_depth / total_tok


# ----------------------------------------------------------------------------
# Self test (CPU)
# ----------------------------------------------------------------------------
def np_sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def np_halt_probs(halt_logits: np.ndarray) -> np.ndarray:
    sig = np_sigmoid(halt_logits)
    probs = []
    survive = np.ones_like(sig[0])
    for k in range(sig.shape[0]):
        probs.append(sig[k] * survive)
        survive = survive * (1.0 - sig[k])
    probs.append(survive)
    return np.stack(probs, axis=0)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def selftest():
    torch.manual_seed(0)
    np.random.seed(0)

    # 1) halt_probs: shapes, sums to 1, numpy formula reference
    B, T, L = 3, 5, 4
    hl_t = [torch.randn(B, 9) * 3.0 for _ in range(L - 1)]
    hl_t[0][0, 0] = 20.0
    hl_t[-1][1, 1] = -20.0
    probs_t = halt_probs(hl_t, slice(2, 2 + T))
    assert probs_t.shape == (L, B, T), probs_t.shape
    sum_err = float((probs_t.sum(dim=0) - 1.0).abs().max())
    assert sum_err < 1e-6, f"p sum err {sum_err}"
    hl_np = np.stack([h[:, 2 : 2 + T].numpy() for h in hl_t], axis=0)
    p_np = np_halt_probs(hl_np)
    ref_err = float(np.abs(probs_t.detach().numpy() - p_np).max())
    assert ref_err < 1e-6, f"numpy halt prob err {ref_err}"

    # 2) shapes / shared tying / p sums from a real model
    x = torch.randint(0, 32, (2, 63))
    p_counts = {}
    for arm in ["dense", "halt", "shared"]:
        torch.manual_seed(1)
        m = AdaptiveLM(arm=arm, vocab=32, d=32, layers=4, heads=4, ff=64, max_len=64)
        states, halts = m.forward_states(x)
        assert len(states) == 4 and states[0].shape == (2, 63, 32)
        if arm == "dense":
            assert len(halts) == 0
            assert m(x).shape == (2, 63, 32)
        else:
            assert len(halts) == 3 and halts[0].shape == (2, 63)
            p = halt_probs(halts, slice(32, 63))
            assert p.shape == (4, 2, 31)
            assert float((p.detach().sum(dim=0) - 1).abs().max()) < 1e-6
        p_counts[arm] = count_params(m)
    assert p_counts["shared"] < p_counts["dense"] // 2, p_counts

    # 3) causality for all arms (last-layer logits, halt logits, exit logits)
    max_causal = 0.0
    for arm in ["dense", "halt", "shared"]:
        torch.manual_seed(2)
        m = AdaptiveLM(arm=arm, vocab=32, d=32, layers=4, heads=4, ff=64, max_len=64).eval()
        x1 = torch.randint(0, 32, (2, 63))
        x2 = x1.clone()
        x2[:, 40:] = torch.randint(0, 32, (2, 23))
        with torch.no_grad():
            s1, h1 = m.forward_states(x1)
            s2, h2 = m.forward_states(x2)
            l1 = m.head(m.norm_f(s1[-1]))
            l2 = m.head(m.norm_f(s2[-1]))
        leak = float((l1[:, :40] - l2[:, :40]).abs().max())
        max_causal = max(max_causal, leak)
        assert leak < 1e-5, f"{arm} AR causality leak {leak}"
        if arm != "dense":
            hleak = max(float((a[:, :40] - b[:, :40]).abs().max()) for a, b in zip(h1, h2))
            max_causal = max(max_causal, hleak)
            assert hleak < 1e-5, f"{arm} halt logits causality leak {hleak}"
            # exit rule is pointwise on hidden states: target slice 15..38
            e1, _, _ = exit_logits(m, x1[:, :-1], eps=0.01, ctx=16, tgt_len=24)
            e2, _, _ = exit_logits(m, x2[:, :-1], eps=0.01, ctx=16, tgt_len=24)
            eleak = float((e1 - e2).abs().max())
            max_causal = max(max_causal, eleak)
            assert eleak < 1e-5, f"{arm} exit logits causality leak {eleak}"

    # 4) explicit exit threshold check: cumsum p >= 1 - eps
    torch.manual_seed(3)
    m = AdaptiveLM(arm="halt", vocab=16, d=32, layers=4, heads=4, ff=64, max_len=64).eval()
    with torch.no_grad():
        # sigma = 0.8, 0.5, 0.5 -> p = 0.8, 0.1, 0.05, 0.05; cum = .8 .9 .95 1
        for i, bias in enumerate([math.log(4.0), 0.0, 0.0]):
            m.halt_heads[i].weight.zero_()
            m.halt_heads[i].bias.fill_(bias)
        xg = torch.randint(0, 16, (2, 64))
        out, exit_idx, probs = exit_logits(m, xg[:, :-1], eps=0.06, ctx=32, tgt_len=32)
        assert (exit_idx == 2).all(), exit_idx
        states, _ = m.forward_states(xg[:, :-1])
        ref = m.head(m.norm_f(states[2][:, 31:63]))
        sel_err = float((out - ref).abs().max())
        assert sel_err < 1e-5, f"exit-layer logits mismatch {sel_err}"

    # 5) gradients flow through all params (halt + shared, incl. halt heads)
    max_grad_missing = 0
    for arm in ["halt", "shared"]:
        torch.manual_seed(4)
        m = AdaptiveLM(arm=arm, vocab=32, d=32, layers=4, heads=4, ff=64, max_len=64)
        xg = torch.randint(0, 32, (2, 64))
        loss, ce, depth = adaptive_loss(m, xg, ponder=0.02, ctx=32, tgt_len=32)
        loss.backward()
        missing = [
            n for n, p in m.named_parameters()
            if p.grad is None or float(p.grad.abs().sum()) == 0.0
        ]
        max_grad_missing = max(max_grad_missing, len(missing))
        assert not missing, f"{arm} zero/missing grad: {missing[:4]}"

    # 6) lambda -> 0: halting degenerates to dense (all tokens at last layer)
    torch.manual_seed(7)
    L_deg = 4
    m = AdaptiveLM(arm="halt", vocab=16, d=32, layers=L_deg, heads=4, ff=64,
                   K=16, max_len=64)
    seq = torch.zeros(8, 64, dtype=torch.long)
    seq[:, 0] = torch.randint(0, 16, (8,))
    for t in range(1, 64):
        seq[:, t] = (seq[:, t - 1] + t) % 16
    # warm the backbone with last-layer CE so deepest layer is the best one
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    for _ in range(120):
        opt.zero_grad()
        states, _ = m.forward_states(seq[:, :-1])
        logits = m.head(m.norm_f(states[-1][:, 31:63]))
        loss = F.cross_entropy(logits.reshape(-1, 16), seq[:, 32:64].reshape(-1))
        loss.backward()
        opt.step()
    # freeze backbone, train only halting heads with lambda = 0
    for p in m.parameters():
        p.requires_grad_(False)
    for p in m.halt_heads.parameters():
        p.requires_grad_(True)
    opt = torch.optim.Adam(m.halt_heads.parameters(), lr=1e-1)
    for _ in range(500):
        opt.zero_grad()
        loss, ce, depth = adaptive_loss(m, seq, ponder=0.0, ctx=32, tgt_len=32)
        loss.backward()
        opt.step()
    m.eval()
    _, exit_idx, probs = exit_logits(m, seq[:, :-1], eps=0.01, ctx=32, tgt_len=32)
    layers_idx = torch.arange(1, L_deg + 1, dtype=torch.float32).view(-1, 1, 1)
    exp_depth = float((probs.detach() * layers_idx).sum() / (probs.shape[1] * probs.shape[2]))
    last_frac = float((exit_idx == L_deg - 1).float().mean())
    assert exp_depth > 3.85 and last_frac > 0.9, (exp_depth, last_frac)

    print(
        "selftest OK: "
        f"halt_prob_sum_err={sum_err:.2e} halt_prob_np_err={ref_err:.2e} "
        f"causal_leak={max_causal:.2e} exit_threshold_err={sel_err:.2e} "
        f"grad_missing={max_grad_missing} "
        f"lambda0_exp_depth={exp_depth:.3f}/{L_deg} last_layer_frac={last_frac:.3f} "
        f"params dense/halt/shared={p_counts['dense']}/{p_counts['halt']}/{p_counts['shared']}"
    )


# ----------------------------------------------------------------------------
# Train
# ----------------------------------------------------------------------------
def lr_at(step: int, steps: int, base_lr: float, warmup: int) -> float:
    if step < warmup:
        return base_lr * (step + 1) / warmup
    prog = (step - warmup) / max(1, steps - warmup)
    return base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))


def train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    data = ByteWindows(args.data)
    held = ByteWindows(args.heldout)
    model = AdaptiveLM(
        arm=args.arm, d=args.d, layers=args.layers, heads=args.heads, ff=args.ff,
        K=args.K, max_len=WIN,
    ).to(device).to(torch.float32)
    n_params = count_params(model)
    ffn_macs = args.layers * 3 * args.d * args.ff
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95),
                            weight_decay=args.wd)
    rng = np.random.default_rng(args.seed)
    extra = f" ponder={args.ponder} eps={args.eps}" if args.arm != "dense" else ""
    print(
        f"[{args.arm}] params={n_params:,} ffn_macs/tok={ffn_macs:,} "
        f"steps={args.steps} batch={args.batch} seq={CTX}+{TGT} d={args.d} "
        f"L={args.layers} ff={args.ff} seed={args.seed}{extra}",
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
        with autocast(device):
            if args.arm == "dense":
                loss = ar_loss(model, x)
            else:
                loss, ce, depth = adaptive_loss(model, x, args.ponder)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % args.log_every == 0 or step == args.steps - 1:
            el = time.time() - t0
            if args.arm == "dense":
                print(
                    f"step {step+1}/{args.steps} loss={loss.item():.4f} nats "
                    f"bpb={loss.item()/math.log(2):.4f} lr={lr:.2e} "
                    f"gnorm={float(gn):.2f} t={el:.1f}s",
                    flush=True,
                )
                entry = {"step": step + 1, "loss_nats": loss.item(), "lr": lr,
                         "elapsed_s": el}
            else:
                ce_v, depth_v = ce.item(), depth.item()
                print(
                    f"step {step+1}/{args.steps} loss={loss.item():.4f} "
                    f"ce={ce_v:.4f} depth={depth_v:.2f} bpb={ce_v/math.log(2):.4f} "
                    f"lr={lr:.2e} gnorm={float(gn):.2f} t={el:.1f}s",
                    flush=True,
                )
                entry = {"step": step + 1, "loss_nats": loss.item(), "ce_nats": ce_v,
                         "expected_depth": depth_v, "lr": lr, "elapsed_s": el}
            log.append(entry)
    train_s = time.time() - t0
    model.eval()
    te0 = time.time()
    if args.arm == "dense":
        heldout_nats = eval_ar(model, held, device=device, batch_size=args.eval_batch)
        eval_depth = float(args.layers)
    else:
        heldout_nats, eval_depth = eval_adaptive(
            model, held, device=device, eps=args.eps, batch_size=args.eval_batch
        )
    eval_s = time.time() - te0
    bpb = heldout_nats / math.log(2)
    result = {
        "arm": args.arm,
        "params": n_params,
        "ffn_macs_per_token": ffn_macs,
        "layers": args.layers,
        "heads": args.heads,
        "d": args.d,
        "ff": args.ff,
        "steps": args.steps,
        "batch": args.batch,
        "seq_context": CTX,
        "seq_target": TGT,
        "lr": args.lr,
        "wd": args.wd,
        "warmup": args.warmup,
        "ponder": args.ponder if args.arm != "dense" else 0.0,
        "eps": args.eps if args.arm != "dense" else None,
        "seed": args.seed,
        "train_s": round(train_s, 2),
        "eval_s": round(eval_s, 2),
        "heldout_nats": heldout_nats,
        "heldout_bpb": bpb,
        "eval_tokens": int(len(heldout_starts(held.n)) * TGT),
        "eval_mean_depth": eval_depth,
        "eval_flop_ratio": eval_depth / args.layers,
        "train_log": log,
    }
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(result, f, indent=1)
    print(
        "RESULT "
        + json.dumps({k: v for k, v in result.items() if k != "train_log"}),
        flush=True,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--selftest", action="store_true")
    p.add_argument("--arm", choices=["dense", "halt", "shared"], default="dense")
    p.add_argument("--data",
                   default="/home/sehaxe/dormouse2/train/data-bytes-v3/train.bytes")
    p.add_argument("--heldout",
                   default="/home/sehaxe/dormouse2/train/data-bytes-v3/eval-contract-heldout.bytes")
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
    p.add_argument("--ponder", type=float, default=0.02)
    p.add_argument("--eps", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--log_every", type=int, default=200)
    p.add_argument("--eval_batch", type=int, default=64)
    p.add_argument("--out", "--json_out", dest="out", default="")
    args = p.parse_args()
    if args.selftest:
        selftest()
    else:
        train(args)


if __name__ == "__main__":
    main()
