#!/usr/bin/env python3
"""SSB screen: 25.4M byte AR LM with Scope-Stack Attention Bias.

Copied from blockdiff_screen.py AR skeleton (same model, data windows, optimizer,
seed and schedule, so --ssb off reproduces the AR baseline 1.7274).

SSB adds:
  * deterministic causal byte parser -> class cl_t, depth d_t, matched opener m_t,
    parent opener p_t for (), [], {} and " quotes;
  * a shared additive attention bias table b(cl_t, cl_j, clip(d_t-d_j,-4,4),
    [j==m_t], [j==p_t]): 9 x 9 x 9 x 2 x 2 = 2916 parameters;
  * a small pointer read per layer at tokens with m_t: h <- h + sigmoid(w.h+b)
    * V(U^T h_{m_t}) (rank 16, 16.9k params/layer).
No checkpoints are written; only small JSON results.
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
L = WIN - 1  # model input length 383

# parser classes: 0 OTHER; 1..T OPEN_t; T+1..2T CLOSE_t
T = 4  # (), [], {}, "
C = 1 + 2 * T
D = 4

OPEN_BYTE = {40: 0, 91: 1, 123: 2}
CLOSE_BYTE = {41: 0, 93: 1, 125: 2}
QUOTE = 34
# close char for stack matching; quotes symmetric
CLOSE_CHAR = {0: 41, 1: 93, 2: 125}
OPEN_CHAR = {0: 40, 1: 91, 2: 123}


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


def parse_features(arr: np.ndarray):
    """arr [B, L] uint8/int64 bytes -> cl, depth, match, parent [B, L] int32.

    Deterministic causal stack parser per sequence (stack resets per window).
    """
    B, length = arr.shape
    cl = np.zeros((B, length), dtype=np.int32)
    dep = np.zeros((B, length), dtype=np.int32)
    match = np.full((B, length), -1, dtype=np.int32)
    parent = np.full((B, length), -1, dtype=np.int32)
    open_b = OPEN_BYTE
    close_b = CLOSE_BYTE
    for b in range(B):
        row = arr[b]
        stack: list[tuple[int, int]] = []
        for t in range(length):
            v = int(row[t])
            if v in open_b:
                typ = open_b[v]
                par = stack[-1][1] if stack else -1
                stack.append((close_b_adjust(typ), t))
                cl[b, t] = 1 + typ
                parent[b, t] = par
                dep[b, t] = len(stack)
            elif v in close_b:
                typ = close_b[v]
                cl[b, t] = 1 + T + typ
                if stack and stack[-1][0] == v:
                    opener = stack[-1][1]
                    stack.pop()
                    match[b, t] = opener
                parent[b, t] = stack[-1][1] if stack else -1
                dep[b, t] = len(stack)
            elif v == QUOTE:
                if stack and stack[-1][0] == QUOTE:
                    opener = stack[-1][1]
                    stack.pop()
                    cl[b, t] = 1 + T + 3
                    match[b, t] = opener
                    parent[b, t] = stack[-1][1] if stack else -1
                    dep[b, t] = len(stack)
                else:
                    par = stack[-1][1] if stack else -1
                    stack.append((QUOTE, t))
                    cl[b, t] = 1 + 3
                    parent[b, t] = par
                    dep[b, t] = len(stack)
            else:
                cl[b, t] = 0
                parent[b, t] = stack[-1][1] if stack else -1
                dep[b, t] = len(stack)
    return cl, dep, match, parent


def close_b_adjust(typ: int) -> int:
    return CLOSE_CHAR[typ]


def shuffle_pointers(feats, rng: np.random.Generator):
    """Control: replace match/parent targets with random earlier positions."""
    cl, dep, match, parent = feats
    sh_m = match.copy()
    sh_p = parent.copy()
    B, length = match.shape
    for b in range(B):
        for t in range(length):
            if match[b, t] >= 0:
                sh_m[b, t] = int(rng.integers(0, t)) if t > 0 else -1
            if parent[b, t] >= 0:
                sh_p[b, t] = int(rng.integers(0, t)) if t > 0 else -1
    return cl, dep, sh_m, sh_p


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class SSBPointer(nn.Module):
    def __init__(self, d: int, rank: int = 16):
        super().__init__()
        self.U = nn.Parameter(torch.empty(d, rank).normal_(0.0, 0.02))
        self.V = nn.Parameter(torch.zeros(d, rank))
        self.wg = nn.Parameter(torch.zeros(d))
        self.bg = nn.Parameter(torch.tensor(-1.0))

    def forward(self, x: torch.Tensor, ptr_idx: torch.Tensor):
        # x [B,L,D], ptr_idx [B,L] int32 with -1 = no pointer
        Dm = x.shape[-1]
        m = ptr_idx.clamp_min(0).long()
        xm = torch.gather(x, 1, m.unsqueeze(-1).expand(-1, -1, Dm))
        p = (xm @ self.U) @ self.V.t()
        gate = torch.sigmoid((x @ self.wg) + self.bg).unsqueeze(-1)
        valid = (ptr_idx >= 0).unsqueeze(-1).to(x.dtype)
        return x + valid * gate * p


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

    def attn(self, x, cos, sin, mask=None, is_causal=False, attn_bias=None):
        B, Lq, Dm = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(B, Lq, 3, self.heads, self.hd)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        if attn_bias is not None:
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_bias.to(q.dtype), is_causal=False
            )
        else:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=is_causal)
        y = y.transpose(1, 2).reshape(B, Lq, Dm)
        return self.proj(y)

    def forward(self, x, cos, sin, attn_bias=None, ptr=None, ptr_idx=None):
        if ptr is not None:
            x = ptr(x, ptr_idx)
        x = x + self.attn(x, cos, sin, is_causal=True, attn_bias=attn_bias)
        x = x + self.fc2(F.gelu(self.fc1(self.norm2(x))))
        return x


class SSBModel(nn.Module):
    def __init__(
        self,
        vocab=VOCAB,
        d=512,
        layers=8,
        heads=8,
        ff=2048,
        K=16,
        max_len=WIN,
        ssb=False,
        ptr_rank=16,
    ):
        super().__init__()
        self.d, self.K, self.max_len = d, K, max_len
        self.tok_emb = nn.Embedding(vocab, d)
        self.bpos_emb = nn.Embedding(K, d)
        self.layers = nn.ModuleList([Layer(d, heads, ff) for _ in range(layers)])
        self.norm_f = RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.register_buffer("cos", torch.empty(max_len, d // heads), persistent=False)
        self.register_buffer("sin", torch.empty(max_len, d // heads), persistent=False)
        cos, sin = rope_cache(max_len, d // heads, torch.device("cpu"), torch.float32)
        self.cos.copy_(cos)
        self.sin.copy_(sin)
        self.ssb = ssb
        if ssb:
            # created after the baseline backbone so its init RNG is untouched
            self.ssb_table = nn.Parameter(torch.zeros(C, C, 2 * D + 1, 2, 2))
            self.ptrs = nn.ModuleList([SSBPointer(d, ptr_rank) for _ in range(layers)])

    def _embed(self, x):
        _B, Lq = x.shape
        pos = torch.arange(Lq, device=x.device)
        return self.tok_emb(x) + self.bpos_emb(pos % self.K)[None]

    def _rope(self, Lq, device, dtype):
        return self.cos[:Lq].to(device=device, dtype=dtype), self.sin[:Lq].to(
            device=device, dtype=dtype
        )

    def _bias(self, feats, device, length):
        cl, dep, match, parent = [f.to(device) for f in feats]
        cl.shape[0]
        jj = torch.arange(length, device=device)
        ii = torch.arange(length, device=device)
        cl_t = cl[:, :, None].long()
        cl_j = cl[:, None, :].long()
        dd = (dep[:, :, None] - dep[:, None, :]).clamp(-D, D) + D
        m = match[:, :, None]
        p = parent[:, :, None]
        ism = (jj[None, None, :] == m) & (m >= 0)
        isp = (jj[None, None, :] == p) & (p >= 0)
        idx = ((((cl_t * C + cl_j) * (2 * D + 1) + dd.long()) * 2 + ism.long()) * 2) + isp.long()
        bias = self.ssb_table.reshape(-1)[idx]  # [B,L,L]
        allowed = jj[None, :] <= ii[:, None]
        bias = bias.masked_fill(~allowed[None], float("-inf"))
        return bias[:, None, :, :]

    def forward(self, x, feats=None):
        _B, Lq = x.shape
        dtype = self.tok_emb.weight.dtype
        h = self._embed(x)
        cos, sin = self._rope(Lq, x.device, dtype)
        attn_bias = None
        ptr_idx = None
        if self.ssb and feats is not None:
            attn_bias = self._bias(feats, x.device, Lq)
            _cl, _dep, match, parent = feats
            ptr_np = np.where(match >= 0, match, parent).astype(np.int64)
            ptr_idx = torch.from_numpy(ptr_np).to(x.device)
        for i, layer in enumerate(self.layers):
            h = layer(
                h,
                cos,
                sin,
                attn_bias=attn_bias,
                ptr=self.ptrs[i] if attn_bias is not None else None,
                ptr_idx=ptr_idx,
            )
        h = self.norm_f(h)
        return self.head(h)


class ByteWindows:
    def __init__(self, path: str):
        self.data = np.memmap(path, dtype=np.uint8, mode="r")
        self.n = len(self.data)

    def batch(self, starts: np.ndarray, length: int = WIN) -> torch.Tensor:
        idx = (starts[:, None] - CTX) + np.arange(length)[None, :]
        return torch.from_numpy(self.data[idx].astype(np.int64))


def heldout_starts(n_bytes: int):
    return np.arange(CTX, n_bytes - TGT + 1, TGT)


def ar_forward_loss(model, x, feats=None, reduction="mean", return_logits=False):
    inp = x[:, : WIN - 1]
    logits = model(inp, feats=feats)
    logits_t = logits[:, CTX - 1 : WIN - 1].float()
    tgt = x[:, CTX:WIN]
    ce = F.cross_entropy(
        logits_t.reshape(-1, logits_t.shape[-1]), tgt.reshape(-1), reduction="none"
    ).view(tgt.shape)
    if return_logits:
        return ce, logits_t, tgt
    if reduction == "sum":
        return ce.sum(), tgt.numel()
    return ce.mean()


@torch.no_grad()
def eval_model(model, data, ssb_mode, batch_size=64):
    starts = heldout_starts(data.n)
    total_ce, total_tok = 0.0, 0
    closer_total, closer_correct = 0, 0
    quote_total, quote_correct = 0, 0
    for i in range(0, len(starts), batch_size):
        st = starts[i : i + batch_size]
        x = data.batch(st).cuda()
        x.shape[0]
        feats = None
        if ssb_mode != "off":
            arr = x[:, :L].cpu().numpy().astype(np.uint8)
            f = parse_features(arr)
            if ssb_mode == "shuffled":
                rng = np.random.default_rng(12345 + i)
                f = shuffle_pointers(f, rng)
            feats = tuple(torch.from_numpy(a) for a in f)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ce, logits, tgt = ar_forward_loss(model, x, feats=feats, return_logits=True)
        total_ce += float(ce.sum())
        total_tok += tgt.numel()
        pred = logits.argmax(-1)
        tgt_cpu = tgt.cpu().numpy()
        pred_cpu = pred.cpu().numpy()
        cmain = np.isin(tgt_cpu, [41, 93, 125])
        closer_total += int(cmain.sum())
        closer_correct += int((pred_cpu[cmain] == tgt_cpu[cmain]).sum())
        qmask = tgt_cpu == 34
        quote_total += int(qmask.sum())
        quote_correct += int((pred_cpu[qmask] == tgt_cpu[qmask]).sum())
    return {
        "ce_sum": total_ce,
        "tokens": total_tok,
        "bpb": total_ce / (total_tok * math.log(2)),
        "closer_n": closer_total,
        "closer_acc": closer_correct / max(1, closer_total),
        "closer_correct": closer_correct,
        "quote_n": quote_total,
        "quote_acc": quote_correct / max(1, quote_total),
        "quote_correct": quote_correct,
    }


def make_model(args):
    torch.manual_seed(args.seed)
    return (
        SSBModel(
            d=args.d,
            layers=args.layers,
            heads=args.heads,
            ff=args.ff,
            K=args.K,
            ssb=args.ssb_mode != "off",
            ptr_rank=args.ptr_rank,
        )
        .cuda()
        .to(torch.float32)
    )


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def lr_at(step, steps, base_lr, warmup):
    if step < warmup:
        return base_lr * (step + 1) / warmup
    prog = (step - warmup) / max(1, steps - warmup)
    return base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))


def make_feats(x_cpu: torch.Tensor, mode: str, rng: np.random.Generator | None):
    arr = x_cpu[:, :L].numpy().astype(np.uint8)
    f = parse_features(arr)
    if mode == "shuffled":
        f = shuffle_pointers(f, rng)
    return tuple(torch.from_numpy(a) for a in f)


def train(args):
    np.random.seed(args.seed)
    device = torch.device("cuda")
    data = ByteWindows(args.data)
    held = ByteWindows(args.heldout)
    model = make_model(args)
    n_params = count_params(model)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.wd)
    rng = np.random.default_rng(args.seed)
    print(
        f"[ssb={args.ssb_mode}] params={n_params:,} steps={args.steps} batch={args.batch} "
        f"d={args.d} L={args.layers} seed={args.seed}",
        flush=True,
    )
    t0 = time.time()
    log = []
    for step in range(args.steps):
        lr = lr_at(step, args.steps, args.lr, args.warmup)
        for g in opt.param_groups:
            g["lr"] = lr
        starts = rng.integers(CTX, data.n - TGT, size=args.batch)
        x = data.batch(starts)
        feats = None
        if args.ssb_mode != "off":
            frng = np.random.default_rng(args.seed * 1000003 + step)
            feats_cpu = make_feats(x, args.ssb_mode, frng if args.ssb_mode == "shuffled" else None)
            feats = tuple(f.to(device) for f in feats_cpu)
        x = x.to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = ar_forward_loss(model, x, feats=feats)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % args.log_every == 0 or step == args.steps - 1:
            el = time.time() - t0
            msg = (
                f"step {step + 1}/{args.steps} loss={loss.item():.4f} nats "
                f"bpb={loss.item() / math.log(2):.4f} lr={lr:.2e} gnorm={float(gn):.2f} t={el:.1f}s"
            )
            print(msg, flush=True)
            log.append({"step": step + 1, "loss_nats": loss.item(), "elapsed_s": el})
    train_s = time.time() - t0
    model.eval()
    te0 = time.time()
    ev = eval_model(model, held, args.ssb_mode, batch_size=args.eval_batch)
    eval_s = time.time() - te0
    result = {
        "ssb_mode": args.ssb_mode,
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
        "train_s": round(train_s, 2),
        "eval_s": round(eval_s, 2),
        **ev,
        "train_log": log,
    }
    if args.json_out:
        os.makedirs(os.path.dirname(args.json_out), exist_ok=True)
        with open(args.json_out, "w") as f:
            json.dump(result, f, indent=1)
    print("RESULT " + json.dumps({k: v for k, v in result.items() if k != "train_log"}), flush=True)


def selftest():
    torch.manual_seed(0)
    model = SSBModel(d=64, layers=2, heads=4, ff=128, K=16, max_len=WIN, ssb=True).eval()
    x = torch.randint(0, 256, (2, L))
    # include brackets
    x[0, 10] = 40
    x[0, 12] = 41
    arr = x.numpy().astype(np.uint8)
    f = parse_features(arr)
    feats = tuple(torch.from_numpy(a) for a in f)
    with torch.no_grad():
        l1 = model(x, feats=feats)
        x2 = x.clone()
        x2[:, 100:] = torch.randint(0, 256, (_B := 2, L - 100))
        arr2 = x2.numpy().astype(np.uint8)
        f2 = parse_features(arr2)
        feats2 = tuple(torch.from_numpy(a) for a in f2)
        l2 = model(x2, feats=feats2)
    err = (l1[:, :100] - l2[:, :100]).abs().max().item()
    assert err < 1e-5, f"SSB causality leak {err}"
    # check parser stack on a known string
    s = b"a(b[c]d)e"
    _cl, dep, match, _parent = parse_features(np.frombuffer(s, dtype=np.uint8)[None].copy())
    assert match[0, 5] == 3, match[0, 5]  # ']' matches '['
    assert match[0, 7] == 1, match[0, 7]  # ')' matches '('
    assert dep[0, 7] == 0 and dep[0, 4] == 2
    # shuffled causal check
    rng = np.random.default_rng(0)
    fs = shuffle_pointers(f, rng)
    _, _, sm, _sp = fs
    length = sm.shape[1]
    for t in range(length):
        if sm[0, t] >= 0:
            assert sm[0, t] < t
    print("selftest OK: SSB causal, parser stack, shuffled pointers causal")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--selftest", action="store_true")
    p.add_argument("--ssb_mode", choices=["off", "true", "shuffled"], default="true")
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
    p.add_argument("--ptr_rank", type=int, default=16)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log_every", type=int, default=200)
    p.add_argument("--eval_batch", type=int, default=64)
    p.add_argument("--json_out", default="")
    args = p.parse_args()
    if args.selftest:
        selftest()
    else:
        train(args)


if __name__ == "__main__":
    main()
