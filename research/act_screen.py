#!/usr/bin/env python3
"""EXPONENT HUNT: FFN activation screen (SwiGLU / SiTU-GLU / ParGLU / softcap).

Byte-level AR screen reusing blockdiff_screen.py's skeleton:
8L, d=512, 8H, ff=2048, byte vocab 257 (256 bytes + unused MASK slot, same
embedding/head as the 25.4M GELU baseline), WIN=384 (128 context + 256 target),
4000 steps, batch 32, seed 0, eval-contract heldout. No checkpoints written.

Arms (all FFN-param- and FFN-MAC-matched at the default config):
  swiglu  : down(silu(gate) * up), width ff.
  situ    : Kimi K3 eq. 12 (arXiv:2607.24653), beta1=4, beta2=25:
            down([beta1*tanh(g/beta1)*sigmoid(g)] * [beta2*tanh(u/beta2)]).
  parglu  : arXiv:2611.20663 eqs. 1-7, alpha=0.5:
            S = alpha*ff (1024) gated SwiGLU branch, R = 3/2*(1-alpha)*ff
            (1536) squared-ReLU branch, outputs added;
            3*d*S + 2*d*R = 3*d*ff params and MACs per token.
  softcap : SwiGLU with softcap only on up:
            down(silu(g) * beta2*tanh(u/beta2)), beta2=25.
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

VOCAB = 257  # 256 bytes + unused MASK slot, matches blockdiff_screen skeleton
MASK = 256
CTX = 128
TGT = 256
WIN = CTX + TGT


# ----------------------------------------------------------------------------
# FFN arms
# ----------------------------------------------------------------------------
def parglu_widths(ff: int, alpha: float) -> tuple[int, int]:
    """S = alpha*H, R = 3/2*(1-alpha)*H with 3*S + 2*R = 3*H exactly."""
    s0 = int(round(alpha * ff))
    cands = sorted(
        {max(0, s0 - 1), max(0, s0), min(ff, s0 + 1)},
        key=lambda s: abs(s - alpha * ff),
    )
    for s in cands:
        if s > 0 and (ff - s) % 2 == 0:
            r = 3 * (ff - s) // 2
            if r > 0:
                return s, r
    # degenerate alpha (0 or 1): fall back to rounded widths
    s = max(1, s0)
    r = max(1, int(round(1.5 * (1.0 - alpha) * ff)))
    return s, r


class SwiGLUFFN(nn.Module):
    def __init__(self, d: int, ff: int):
        super().__init__()
        self.gate = nn.Linear(d, ff, bias=False)
        self.up = nn.Linear(d, ff, bias=False)
        self.down = nn.Linear(ff, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class SiTUFFN(nn.Module):
    def __init__(self, d: int, ff: int, beta1: float = 4.0, beta2: float = 25.0):
        super().__init__()
        self.beta1, self.beta2 = float(beta1), float(beta2)
        self.gate = nn.Linear(d, ff, bias=False)
        self.up = nn.Linear(d, ff, bias=False)
        self.down = nn.Linear(ff, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = self.gate(x)
        u = self.up(x)
        gate = self.beta1 * torch.tanh(g / self.beta1) * torch.sigmoid(g)
        up = self.beta2 * torch.tanh(u / self.beta2)
        return self.down(gate * up)


class SoftcapFFN(nn.Module):
    def __init__(self, d: int, ff: int, beta2: float = 25.0):
        super().__init__()
        self.beta2 = float(beta2)
        self.gate = nn.Linear(d, ff, bias=False)
        self.up = nn.Linear(d, ff, bias=False)
        self.down = nn.Linear(ff, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = F.silu(self.gate(x))
        up = self.beta2 * torch.tanh(self.up(x) / self.beta2)
        return self.down(gate * up)


class ParGLUFFN(nn.Module):
    def __init__(self, d: int, ff: int, alpha: float = 0.5):
        super().__init__()
        self.S, self.R = parglu_widths(ff, alpha)
        self.alpha = float(alpha)
        self.gate = nn.Linear(d, self.S, bias=False)
        self.up = nn.Linear(d, self.S, bias=False)
        self.down_s = nn.Linear(self.S, d, bias=False)
        self.r_proj = nn.Linear(d, self.R, bias=False)
        self.down_r = nn.Linear(self.R, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h_s = F.silu(self.gate(x)) * self.up(x)
        h_r = F.relu(self.r_proj(x)).square()
        return self.down_s(h_s) + self.down_r(h_r)


def make_ffn(arm: str, d: int, ff: int, beta1: float, beta2: float, alpha: float):
    if arm == "swiglu":
        return SwiGLUFFN(d, ff)
    if arm == "situ":
        return SiTUFFN(d, ff, beta1, beta2)
    if arm == "parglu":
        return ParGLUFFN(d, ff, alpha)
    if arm == "softcap":
        return SoftcapFFN(d, ff, beta2)
    raise ValueError(f"unknown arm {arm}")


# ----------------------------------------------------------------------------
# Model (AR only; attention/RoPE/embedding copied from blockdiff_screen.py)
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


class Layer(nn.Module):
    def __init__(
        self, d: int, heads: int, ff: int, arm: str,
        beta1: float, beta2: float, alpha: float,
    ):
        super().__init__()
        self.heads = heads
        self.hd = d // heads
        self.norm1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.norm2 = RMSNorm(d)
        self.ffn = make_ffn(arm, d, ff, beta1, beta2, alpha)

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


class ActLM(nn.Module):
    def __init__(
        self, arm: str = "swiglu", vocab: int = VOCAB, d: int = 512,
        layers: int = 8, heads: int = 8, ff: int = 2048, K: int = 16,
        max_len: int = WIN, beta1: float = 4.0, beta2: float = 25.0,
        alpha: float = 0.5,
    ):
        super().__init__()
        self.d, self.K, self.max_len = d, K, max_len
        self.tok_emb = nn.Embedding(vocab, d)
        self.bpos_emb = nn.Embedding(K, d)  # boundary-aware position-within-block
        self.layers = nn.ModuleList(
            [Layer(d, heads, ff, arm, beta1, beta2, alpha) for _ in range(layers)]
        )
        self.norm_f = RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.register_buffer("cos", torch.empty(max_len, d // heads), persistent=False)
        self.register_buffer("sin", torch.empty(max_len, d // heads), persistent=False)
        cos, sin = rope_cache(max_len, d // heads, torch.device("cpu"), torch.float32)
        self.cos.copy_(cos)
        self.sin.copy_(sin)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L = x.shape
        pos = torch.arange(L, device=x.device)
        h = self.tok_emb(x) + self.bpos_emb(pos % self.K)[None]
        dtype = self.tok_emb.weight.dtype
        cos = self.cos[:L].to(device=x.device, dtype=dtype)
        sin = self.sin[:L].to(device=x.device, dtype=dtype)
        for layer in self.layers:
            h = layer(h, cos, sin)
        return self.head(self.norm_f(h))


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


# ----------------------------------------------------------------------------
# Self test: numpy formula references, causality, param/FLOP parity
# ----------------------------------------------------------------------------
def np_sigmoid(x: np.ndarray) -> np.ndarray:
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


def np_ffn_ref(arm: str, x: np.ndarray, sd: dict, beta1: float, beta2: float, alpha: float):
    if arm == "swiglu":
        g = x @ sd["gate"].T
        u = x @ sd["up"].T
        h = (g * np_sigmoid(g)) * u
        return h @ sd["down"].T
    if arm == "situ":
        g = x @ sd["gate"].T
        u = x @ sd["up"].T
        gate = beta1 * np.tanh(g / beta1) * np_sigmoid(g)
        up = beta2 * np.tanh(u / beta2)
        return (gate * up) @ sd["down"].T
    if arm == "softcap":
        g = x @ sd["gate"].T
        u = x @ sd["up"].T
        gate = g * np_sigmoid(g)
        up = beta2 * np.tanh(u / beta2)
        return (gate * up) @ sd["down"].T
    if arm == "parglu":
        g = x @ sd["gate"].T
        u = x @ sd["up"].T
        h_s = (g * np_sigmoid(g)) * u
        h_r = np.maximum(x @ sd["r_proj"].T, 0.0) ** 2
        return h_s @ sd["down_s"].T + h_r @ sd["down_r"].T
    raise ValueError(arm)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def ffn_macs_per_token(model: nn.Module) -> int:
    # bias-free linear weight numel == MACs per input token
    total = 0
    for layer in model.layers:
        total += sum(p.numel() for p in layer.ffn.parameters())
    return total


def selftest():
    torch.manual_seed(0)
    np.random.seed(0)
    beta1, beta2, alpha = 4.0, 25.0, 0.5
    arms = ["swiglu", "situ", "parglu", "softcap"]
    max_ref_err = 0.0

    # 1) formulas vs numpy reference (float32 torch vs float32 numpy)
    for arm in arms:
        d, ff = 16, 32
        ffn = make_ffn(arm, d, ff, beta1, beta2, alpha).eval()
        x = torch.randn(2, 5, d)
        with torch.no_grad():
            y_t = ffn(x).numpy()
        sd = {k.removesuffix(".weight"): v.detach().numpy() for k, v in ffn.state_dict().items()}
        y_np = np_ffn_ref(arm, x.numpy(), sd, beta1, beta2, alpha)
        err = float(np.abs(y_t - y_np).max())
        max_ref_err = max(max_ref_err, err)
        assert err < 1e-4, f"{arm} numpy ref err {err}"

    # 2) SiTU bound |act| <= beta1*beta2 = 100 and softcap up bound
    with torch.no_grad():
        ffn = make_ffn("situ", 16, 32, beta1, beta2, alpha).eval()
        xb = torch.randn(4, 7, 16) * 1000.0
        g, u = ffn.gate(xb), ffn.up(xb)
        act = beta1 * torch.tanh(g / beta1) * torch.sigmoid(g) * (
            beta2 * torch.tanh(u / beta2)
        )
        situ_max = float(act.abs().max())
        assert situ_max <= beta1 * beta2 + 1e-4, f"SiTU bound violated {situ_max}"
        assert situ_max > 0.99 * beta1 * beta2, f"SiTU bound not tight {situ_max}"

        ffn_s = make_ffn("softcap", 16, 32, beta1, beta2, alpha).eval()
        xb2 = torch.randn(4, 7, 16) * 1000.0
        up_s = beta2 * torch.tanh(ffn_s.up(xb2) / beta2)
        soft_up_max = float(up_s.abs().max())
        assert soft_up_max <= beta2 + 1e-4, f"softcap up bound violated {soft_up_max}"

    # 3) AR causality + FFN pointwise independence, per arm
    max_causal = 0.0
    max_pw = 0.0
    for arm in arms:
        torch.manual_seed(1)
        model = ActLM(arm=arm, d=64, layers=2, heads=4, ff=128, beta1=beta1,
                      beta2=beta2, alpha=alpha).eval()
        x = torch.randint(0, 256, (2, WIN - 1))
        with torch.no_grad():
            l1 = model(x)
            x2 = x.clone()
            x2[:, 100:] = torch.randint(0, 256, (2, WIN - 1 - 100))
            l2 = model(x2)
        leak = float((l1[:, :100] - l2[:, :100]).abs().max())
        max_causal = max(max_causal, leak)
        assert leak < 1e-5, f"{arm} AR causality leak {leak}"

        ffn = model.layers[0].ffn
        xp = torch.randn(1, 6, 64)
        xp2 = xp.clone()
        xp2[:, 2:] = torch.randn(1, 4, 64)
        with torch.no_grad():
            y1 = ffn(xp)
            y2 = ffn(xp2)
        pw = float((y1[:, :2] - y2[:, :2]).abs().max())
        max_pw = max(max_pw, pw)
        assert pw < 1e-5, f"{arm} FFN not pointwise {pw}"

    # 4) exact param / FFN-MAC parity at default config (ff=2048)
    params, macs = {}, {}
    for arm in arms:
        torch.manual_seed(0)
        model = ActLM(arm=arm, d=512, layers=8, heads=8, ff=2048, beta1=beta1,
                      beta2=beta2, alpha=alpha)
        params[arm] = count_params(model)
        macs[arm] = ffn_macs_per_token(model)
        del model
    assert len(set(params.values())) == 1, f"param mismatch {params}"
    assert len(set(macs.values())) == 1, f"MAC mismatch {macs}"
    # sanity: 25.4M GELU skeleton + one extra d*ff projection per layer
    gelu_params = 25_445_888
    expected = gelu_params + 8 * 512 * 2048
    assert params["swiglu"] == expected, f"params {params['swiglu']} != {expected}"

    # 5) ParGLU width split check (alpha=0.5 -> S=H/2, R=3H/4)
    s, r = parglu_widths(2048, 0.5)
    assert (s, r) == (1024, 1536), (s, r)
    assert 3 * s + 2 * r == 3 * 2048
    s2, r2 = parglu_widths(1365, 0.5)
    assert 3 * s2 + 2 * r2 == 3 * 1365, (s2, r2)

    print(
        "selftest OK: "
        f"numpy_ref_err={max_ref_err:.2e} "
        f"causal_leak={max_causal:.2e} ffn_pointwise_leak={max_pw:.2e} "
        f"situ_bound={situ_max:.2f} softcap_up_bound={soft_up_max:.2f} "
        f"params_ff2048={params['swiglu']} ffn_macs_per_token={macs['swiglu']} "
        f"parglu_S_R={s}x{r} parity=exact"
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
    model = ActLM(
        arm=args.arm, d=args.d, layers=args.layers, heads=args.heads, ff=args.ff,
        beta1=args.beta1, beta2=args.beta2, alpha=args.alpha,
    ).to(device).to(torch.float32)
    n_params = count_params(model)
    ffn_macs = ffn_macs_per_token(model)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95),
                            weight_decay=args.wd)
    rng = np.random.default_rng(args.seed)
    width_note = ""
    if args.arm == "parglu":
        width_note = f" S={model.layers[0].ffn.S} R={model.layers[0].ffn.R} alpha={args.alpha}"
    print(
        f"[{args.arm}] params={n_params:,} ffn_macs/tok={ffn_macs:,}{width_note} "
        f"steps={args.steps} batch={args.batch} seq={CTX}+{TGT} d={args.d} "
        f"L={args.layers} ff={args.ff} seed={args.seed}",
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
            loss = ar_loss(model, x)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % args.log_every == 0 or step == args.steps - 1:
            el = time.time() - t0
            print(
                f"step {step+1}/{args.steps} loss={loss.item():.4f} nats "
                f"bpb={loss.item()/math.log(2):.4f} lr={lr:.2e} gnorm={float(gn):.2f} "
                f"t={el:.1f}s",
                flush=True,
            )
            log.append(
                {"step": step + 1, "loss_nats": loss.item(), "lr": lr, "elapsed_s": el}
            )
    train_s = time.time() - t0
    model.eval()
    te0 = time.time()
    heldout_nats = eval_ar(model, held, device=device, batch_size=args.eval_batch)
    eval_s = time.time() - te0
    bpb = heldout_nats / math.log(2)
    result = {
        "arm": args.arm,
        "params": n_params,
        "ffn_macs_per_token": ffn_macs,
        "steps": args.steps,
        "batch": args.batch,
        "seq_context": CTX,
        "seq_target": TGT,
        "d": args.d,
        "layers": args.layers,
        "heads": args.heads,
        "ff": args.ff,
        "beta1": args.beta1,
        "beta2": args.beta2,
        "alpha": args.alpha,
        "lr": args.lr,
        "wd": args.wd,
        "warmup": args.warmup,
        "seed": args.seed,
        "train_s": round(train_s, 2),
        "eval_s": round(eval_s, 2),
        "heldout_nats": heldout_nats,
        "heldout_bpb": bpb,
        "eval_tokens": int(len(heldout_starts(held.n)) * TGT),
        "train_log": log,
    }
    if args.arm == "parglu":
        result["parglu_S"] = model.layers[0].ffn.S
        result["parglu_R"] = model.layers[0].ffn.R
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
    p.add_argument("--arm", choices=["swiglu", "situ", "parglu", "softcap"],
                   default="swiglu")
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
    p.add_argument("--beta1", type=float, default=4.0)
    p.add_argument("--beta2", type=float, default=25.0)
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--warmup", type=int, default=100)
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
