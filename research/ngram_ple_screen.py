#!/usr/bin/env python3
"""EXPONENT HUNT: N-gram PLE screen (arXiv:2612.13575, Many Sites, Rich Gates).

Standalone byte-level AR screen on the blockdiff_screen.py skeleton
(8L, d=512, 8H, ff=2048, SwiGLU = 33.83M params vs 25.4M GELU skeleton,
WIN=384 = 128 context + 256 target, 4000 steps, batch 32, seed 0,
eval-contract heldout 601,600 tokens). No checkpoints, JSON only.

Arms:
  dense : SwiGLU baseline (same module order as act_screen.py --arm swiglu).
  ple   : every layer adds a hashed n-gram table lookup read through a
          per-channel gate:
              key_t = rolling_hash(tokens[t-n+1 .. t]) % rows  (pads past left)
              g_t   = sigmoid(W_g . LN(h_t))        (d_model)
              h     = h + g_t * table_layer[key_t]  (after each layer)
          One row of d_model per layer per token; table is independent per
          layer (M rows x d each), keys shared across layers.

Controls:
  --ple-frozen-table : random table, requires_grad=False (no training).
  --ple-shuffle-key  : fixed random permutation of the hash buckets.
  --gate none        : no gate (h += table[key]); near-zero extra FLOPs.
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

VOCAB = 257  # 256 bytes + unused MASK slot, matches blockdiff skeleton
MASK = 256
PAD_ID = 256  # MASK slot, never appears in byte data; used to pad n-gram keys
CTX = 128
TGT = 256
WIN = CTX + TGT
HASH_BASE = 1_000_003


# ----------------------------------------------------------------------------
# N-gram hashed keys
# ----------------------------------------------------------------------------
def ngram_keys(
    tokens: torch.Tensor, n: int, rows: int, perm: torch.Tensor | None = None
) -> torch.Tensor:
    """Causal hashed n-gram key per position: tokens[t-n+1 .. t], left-padded."""
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    if rows < 1:
        raise ValueError(f"rows must be >= 1, got {rows}")
    B, L = tokens.shape
    padded = F.pad(tokens.to(torch.int64), (n - 1, 0), value=PAD_ID)
    h = torch.zeros((B, L), dtype=torch.int64, device=tokens.device)
    for i in range(n):
        tok = padded[:, i : i + L]
        h = (h * HASH_BASE + tok) % rows
    if perm is not None:
        h = perm[h]
    return h


# ----------------------------------------------------------------------------
# Model (AR only; attention/RoPE/embedding copied from act_screen.py)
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


class PLE(nn.Module):
    """Per-layer n-gram table read-out: x + gate(x) * table[key]."""

    def __init__(
        self,
        d: int,
        rows: int,
        gate_mode: str = "sigmoid",
        table_train: bool = True,
        init_std: float = 0.02,
    ):
        super().__init__()
        if gate_mode not in ("sigmoid", "none"):
            raise ValueError(f"unknown gate {gate_mode}")
        self.gate_mode = gate_mode
        self.rows = rows
        table = torch.randn(rows, d) * float(init_std)
        self.table = nn.Parameter(table, requires_grad=bool(table_train))
        if gate_mode == "sigmoid":
            self.norm = nn.LayerNorm(d)
            self.gate = nn.Linear(d, d, bias=False)
        else:
            self.norm = None
            self.gate = None

    def forward(self, x: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
        emb = F.embedding(keys, self.table)
        if self.gate is not None:
            g = torch.sigmoid(self.gate(self.norm(x)))
            return x + g * emb
        return x + emb


class Layer(nn.Module):
    def __init__(
        self,
        d: int,
        heads: int,
        ff: int,
        ple_cfg: dict | None = None,
    ):
        super().__init__()
        self.heads = heads
        self.hd = d // heads
        self.norm1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.norm2 = RMSNorm(d)
        self.ffn = SwiGLUFFN(d, ff)
        # built after ffn so dense-arm RNG stream matches act_screen.py exactly
        self.ple = PLE(d, **ple_cfg) if ple_cfg is not None else None

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        keys: torch.Tensor | None = None,
    ) -> torch.Tensor:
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
        if self.ple is not None:
            assert keys is not None, "PLE layer requires keys"
            x = self.ple(x, keys)
        return x


class NgramPleLM(nn.Module):
    def __init__(
        self,
        arm: str = "dense",
        vocab: int = VOCAB,
        d: int = 512,
        layers: int = 8,
        heads: int = 8,
        ff: int = 2048,
        K: int = 16,
        max_len: int = WIN,
        ple_rows: int = 65536,
        n: int = 4,
        gate_mode: str = "sigmoid",
        frozen_table: bool = False,
        shuffle_key: bool = False,
        init_std: float = 0.02,
    ):
        super().__init__()
        if arm not in ("dense", "ple"):
            raise ValueError(f"unknown arm {arm}")
        if n < 1:
            raise ValueError(f"n must be >= 1, got {n}")
        self.arm = arm
        self.d, self.K, self.max_len = d, K, max_len
        self.n, self.ple_rows = n, ple_rows
        self.tok_emb = nn.Embedding(vocab, d)
        self.bpos_emb = nn.Embedding(K, d)  # boundary-aware position-within-block
        ple_cfg = None
        if arm == "ple":
            ple_cfg = dict(
                rows=ple_rows,
                gate_mode=gate_mode,
                table_train=not frozen_table,
                init_std=init_std,
            )
        self.layers = nn.ModuleList(
            [Layer(d, heads, ff, ple_cfg) for _ in range(layers)]
        )
        self.norm_f = RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.register_buffer("cos", torch.empty(max_len, d // heads), persistent=False)
        self.register_buffer("sin", torch.empty(max_len, d // heads), persistent=False)
        cos, sin = rope_cache(max_len, d // heads, torch.device("cpu"), torch.float32)
        self.cos.copy_(cos)
        self.sin.copy_(sin)
        if arm == "ple" and shuffle_key:
            gen = torch.Generator().manual_seed(20261222)
            self.register_buffer(
                "key_perm", torch.randperm(ple_rows, generator=gen), persistent=False
            )
        else:
            self.key_perm = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L = x.shape
        pos = torch.arange(L, device=x.device)
        h = self.tok_emb(x) + self.bpos_emb(pos % self.K)[None]
        dtype = self.tok_emb.weight.dtype
        cos = self.cos[:L].to(device=x.device, dtype=dtype)
        sin = self.sin[:L].to(device=x.device, dtype=dtype)
        keys = None
        if self.arm == "ple":
            keys = ngram_keys(x, self.n, self.ple_rows, self.key_perm)
        for layer in self.layers:
            h = layer(h, cos, sin, keys)
        return self.head(self.norm_f(h))


# ----------------------------------------------------------------------------
# Data / loss / eval (identical to act_screen.py)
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
# Parameter / FLOP accounting
# ----------------------------------------------------------------------------
def make_optimizer(model: nn.Module, lr: float, wd: float, table_lr_mult: float):
    other, table = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.endswith(".ple.table"):
            table.append(p)
        else:
            other.append(p)
    groups = [{"params": other, "weight_decay": wd, "lr_mult": 1.0}]
    if table:
        groups.append(
            {"params": table, "weight_decay": 0.0, "lr_mult": float(table_lr_mult)}
        )
    opt = torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), weight_decay=wd)
    for g in opt.param_groups:
        g["lr"] = lr * g["lr_mult"]
    return opt


def param_counts(model: nn.Module) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    table = sum(
        p.numel() for n, p in model.named_parameters() if n.endswith(".ple.table")
    )
    gate = sum(
        p.numel()
        for n, p in model.named_parameters()
        if ".ple.gate." in n or ".ple.norm." in n
    )
    return {
        "params": total,
        "params_total": total,
        "params_trainable": trainable,
        "params_static": total - trainable,
        "params_table": table,
        "params_gate": gate,
        "params_backbone": total - table - gate,
    }


def macs_per_token(model: NgramPleLM) -> dict:
    backbone = 0
    gate = 0
    for layer in model.layers:
        backbone += layer.qkv.weight.numel() + layer.proj.weight.numel()
        backbone += sum(p.numel() for p in layer.ffn.parameters())
        if layer.ple is not None and layer.ple.gate is not None:
            gate += layer.ple.gate.weight.numel()
    active = backbone + gate
    n_layers = len(model.layers)
    table_bytes = (
        n_layers * model.d * 4 if model.arm == "ple" else 0  # one fp32 row/layer/token
    )
    return {
        "backbone_macs_per_token": backbone,
        "ple_gate_macs_per_token": gate,
        "active_macs_per_token": active,
        "active_flops_per_token_est": 2 * active,
        "table_read_bytes_per_token_fp32": table_bytes,
    }


# ----------------------------------------------------------------------------
# Self test: keys, PLE math, causality, gradients, param/FLOP parity
# ----------------------------------------------------------------------------
def np_sigmoid(x: np.ndarray) -> np.ndarray:
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


def py_ngram_keys(seq: list[int], n: int, rows: int) -> list[int]:
    out = []
    for t in range(len(seq)):
        h = 0
        for j in range(n):
            idx = t - n + 1 + j
            tok = seq[idx] if idx >= 0 else PAD_ID
            h = (h * HASH_BASE + tok) % rows
        out.append(h)
    return out


def selftest():
    torch.manual_seed(0)
    np.random.seed(0)

    # 1) hashed n-gram keys vs python reference (boundary padding, windows)
    max_key_err = 0
    for n in (3, 4, 5):
        for rows in (37, 65536):
            seq = torch.randint(0, 256, (2, 23))
            k_t = ngram_keys(seq, n, rows)
            for b in range(2):
                ref = py_ngram_keys(seq[b].tolist(), n, rows)
                assert k_t[b].tolist() == ref, f"key mismatch n={n} rows={rows}"
                max_key_err = max(
                    max_key_err, int(np.abs(k_t[b].numpy() - np.array(ref)).max())
                )
            assert int(k_t.min()) >= 0 and int(k_t.max()) < rows
            # key at t depends only on the last n tokens ending at t
            seq2 = seq.clone()
            seq2[:, 10] = (seq2[:, 10] + 1) % 256
            k2 = ngram_keys(seq2, n, rows)
            changed = (k_t != k2).any(0).nonzero().flatten().tolist()
            assert all(10 <= t <= 10 + n - 1 for t in changed), (n, changed)
            assert len(changed) > 0
    # shuffle permutation is applied after hash
    seq = torch.randint(0, 256, (1, 12))
    rows = 64
    k0 = ngram_keys(seq, 4, rows)
    perm = torch.randperm(rows, generator=torch.Generator().manual_seed(7))
    kp = ngram_keys(seq, 4, rows, perm)
    assert torch.equal(kp, perm[k0])

    # 2) PLE forward math vs numpy reference, sigmoid gate + gate=none
    max_ple_err = 0.0
    gate_min, gate_max, gate_std = 1.0, 0.0, 0.0
    for gate_mode in ("sigmoid", "none"):
        torch.manual_seed(2)
        d, rows, n = 16, 32, 3
        ple = PLE(d, rows, gate_mode=gate_mode, init_std=0.5).eval()
        x = torch.randn(2, 5, d)
        keys = ngram_keys(torch.randint(0, 256, (2, 5)), n, rows)
        with torch.no_grad():
            y_t = ple(x, keys).numpy()
        w = ple.table.detach().numpy()
        e = w[keys.numpy()]
        xnp = x.numpy()
        if gate_mode == "sigmoid":
            gamma = ple.norm.weight.detach().numpy()
            beta = ple.norm.bias.detach().numpy()
            mu = xnp.mean(-1, keepdims=True)
            var = xnp.var(-1, keepdims=True)
            ln = (xnp - mu) / np.sqrt(var + 1e-5) * gamma + beta
            wg = ple.gate.weight.detach().numpy()
            g = np_sigmoid(ln @ wg.T)
            gate_min = min(gate_min, float(g.min()))
            gate_max = max(gate_max, float(g.max()))
            gate_std = max(gate_std, float(g.std()))
            y_np = xnp + g * e
        else:
            y_np = xnp + e
        err = float(np.abs(y_t - y_np).max())
        max_ple_err = max(max_ple_err, err)
        assert err < 1e-4, f"PLE ref err {gate_mode} {err}"
    assert 0.0 < gate_min and gate_max < 1.0, (gate_min, gate_max)
    assert gate_std > 1e-3, f"gate not per-channel varying: std {gate_std}"

    # 3) causality for both arms (suffix tokens cannot change earlier logits)
    max_causal = 0.0
    for arm in ("dense", "ple"):
        for gate_mode in (("sigmoid", "none") if arm == "ple" else ("sigmoid",)):
            torch.manual_seed(1)
            model = NgramPleLM(
                arm=arm, d=32, layers=2, heads=4, ff=64,
                ple_rows=64, n=3, gate_mode=gate_mode, init_std=0.2,
            ).eval()
            x = torch.randint(0, 256, (2, WIN - 1))
            with torch.no_grad():
                l1 = model(x)
                x2 = x.clone()
                x2[:, 100:] = torch.randint(0, 256, (2, WIN - 1 - 100))
                l2 = model(x2)
            leak = float((l1[:, :100] - l2[:, :100]).abs().max())
            max_causal = max(max_causal, leak)
            assert leak < 1e-5, f"{arm}/{gate_mode} causality leak {leak}"

    # 4) gradients: trainable PLE gets grads, frozen table gets none
    for frozen in (False, True):
        torch.manual_seed(3)
        model = NgramPleLM(
            arm="ple", d=32, layers=2, heads=4, ff=64, ple_rows=64, n=3,
            gate_mode="sigmoid", frozen_table=frozen, init_std=0.5,
        ).train()
        opt = make_optimizer(model, 1e-3, 0.05, 5.0)
        x = torch.randint(0, 256, (2, 16))
        out = model(x)
        loss = out.pow(2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        table_p = model.layers[0].ple.table
        if frozen:
            assert not table_p.requires_grad
            assert table_p.grad is None
            assert all(
                table_p is not g for grp in opt.param_groups for g in grp["params"]
            )
        else:
            assert table_p.requires_grad
            assert table_p.grad is not None
            row_nz = table_p.grad.abs().sum(1) > 0
            assert bool(row_nz.any()) and not bool(row_nz.all())
            # table group excluded from weight decay, 5x lr multiplier present
            grp = [g for g in opt.param_groups if any(p is table_p for p in g["params"])]
            assert len(grp) == 1 and grp[0]["weight_decay"] == 0.0
            assert grp[0]["lr_mult"] == 5.0
        missing = []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.grad is None or not bool(p.grad.abs().sum() > 0):
                missing.append(name)
        assert not missing, f"frozen_table={frozen} missing grads: {missing}"

    # 5) exact param / active-MAC accounting at defaults (d=512, L=8, ff=2048)
    torch.manual_seed(0)
    dense = NgramPleLM(arm="dense")
    torch.manual_seed(0)
    ple = NgramPleLM(arm="ple", ple_rows=65536, n=4, gate_mode="sigmoid")
    with torch.no_grad():
        ple_frozen = NgramPleLM(
            arm="ple", ple_rows=65536, n=4, gate_mode="sigmoid", frozen_table=True
        )
        ple_nogate = NgramPleLM(arm="ple", ple_rows=65536, n=4, gate_mode="none")
    pc_dense = param_counts(dense)
    pc_ple = param_counts(ple)
    pc_frozen = param_counts(ple_frozen)
    pc_nogate = param_counts(ple_nogate)
    mc_dense = macs_per_token(dense)
    mc_ple = macs_per_token(ple)
    mc_nogate = macs_per_token(ple_nogate)
    assert pc_dense["params"] == 33_834_496, pc_dense
    assert pc_dense["params_trainable"] == 33_834_496
    exp_table = 8 * 65536 * 512
    exp_gate = 8 * (512 * 512 + 2 * 512)
    assert pc_ple["params_table"] == exp_table, pc_ple
    assert pc_ple["params_gate"] == exp_gate, pc_ple
    assert pc_ple["params_total"] == 33_834_496 + exp_table + exp_gate, pc_ple
    assert pc_ple["params_trainable"] == pc_ple["params_total"]
    assert pc_ple["params_static"] == 0
    assert pc_frozen["params_total"] == pc_ple["params_total"]
    assert pc_frozen["params_static"] == exp_table
    assert pc_frozen["params_trainable"] == 33_834_496 + exp_gate
    assert pc_nogate["params_total"] == 33_834_496 + exp_table
    assert mc_dense["active_macs_per_token"] == 8 * (4 * 512 * 512 + 3 * 512 * 2048)
    assert mc_dense["active_macs_per_token"] == 33_554_432
    assert mc_ple["ple_gate_macs_per_token"] == 8 * 512 * 512 == 2_097_152
    assert mc_ple["active_macs_per_token"] == 33_554_432 + 2_097_152
    assert mc_ple["active_flops_per_token_est"] == 2 * (33_554_432 + 2_097_152)
    assert mc_nogate["ple_gate_macs_per_token"] == 0
    assert mc_nogate["active_macs_per_token"] == 33_554_432
    assert mc_dense["table_read_bytes_per_token_fp32"] == 0
    assert mc_ple["table_read_bytes_per_token_fp32"] == 8 * 512 * 4 == 16_384

    print(
        "selftest OK: "
        f"ngram_key_err={max_key_err} ple_ref_err={max_ple_err:.2e} "
        f"causal_leak={max_causal:.2e} gate_range=({gate_min:.3f},{gate_max:.3f}) "
        f"gate_std={gate_std:.3f} grads=all_trainable_nonzero "
        f"frozen_table_grad=none "
        f"params_dense={pc_dense['params']} params_ple={pc_ple['params']} "
        f"params_ple_frozen_static={pc_frozen['params_static']} "
        f"params_ple_nogate={pc_nogate['params']} "
        f"active_macs_dense={mc_dense['active_macs_per_token']} "
        f"active_macs_ple={mc_ple['active_macs_per_token']} "
        f"table_bytes_per_tok={mc_ple['table_read_bytes_per_token_fp32']}"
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
    if args.n < 1:
        raise SystemExit("--n must be >= 1")
    if args.ple_rows < 1:
        raise SystemExit("--ple-rows must be >= 1")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    data = ByteWindows(args.data)
    held = ByteWindows(args.heldout)
    model = NgramPleLM(
        arm=args.arm,
        d=args.d,
        layers=args.layers,
        heads=args.heads,
        ff=args.ff,
        ple_rows=args.ple_rows,
        n=args.n,
        gate_mode=args.gate,
        frozen_table=args.ple_frozen_table,
        shuffle_key=args.ple_shuffle_key,
        init_std=args.ple_init_std,
    ).to(device).to(torch.float32)
    pc = param_counts(model)
    mc = macs_per_token(model)
    opt = make_optimizer(model, args.lr, args.wd, args.ple_table_lr_mult)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    rng = np.random.default_rng(args.seed)
    ple_note = ""
    if args.arm == "ple":
        ple_note = (
            f" n={args.n} rows={args.ple_rows} gate={args.gate} "
            f"frozen_table={args.ple_frozen_table} shuffle_key={args.ple_shuffle_key} "
            f"init_std={args.ple_init_std} table_lr_mult={args.ple_table_lr_mult}"
        )
    print(
        f"[{args.arm}] params={pc['params']:,} "
        f"trainable={pc['params_trainable']:,} static={pc['params_static']:,} "
        f"table={pc['params_table']:,} gate={pc['params_gate']:,} "
        f"active_macs/tok={mc['active_macs_per_token']:,} "
        f"flops/tok~{mc['active_flops_per_token_est']:,} "
        f"table_bytes/tok={mc['table_read_bytes_per_token_fp32']} "
        f"steps={args.steps} batch={args.batch} seq={CTX}+{TGT} d={args.d} "
        f"L={args.layers} ff={args.ff} seed={args.seed}{ple_note}",
        flush=True,
    )
    t0 = time.time()
    log = []
    for step in range(args.steps):
        lr = lr_at(step, args.steps, args.lr, args.warmup)
        for g in opt.param_groups:
            g["lr"] = lr * g["lr_mult"]
        starts = rng.integers(CTX, data.n - TGT, size=args.batch, dtype=np.int64)
        x = data.batch(starts).to(device, non_blocking=True)
        with autocast(device):
            loss = ar_loss(model, x)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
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
        **pc,
        **mc,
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
        "train_s": round(train_s, 2),
        "eval_s": round(eval_s, 2),
        "heldout_nats": heldout_nats,
        "heldout_bpb": bpb,
        "eval_tokens": int(len(heldout_starts(held.n)) * TGT),
        "train_log": log,
    }
    if args.arm == "ple":
        result.update(
            {
                "ple_n": args.n,
                "ple_rows": args.ple_rows,
                "ple_gate": args.gate,
                "ple_frozen_table": args.ple_frozen_table,
                "ple_shuffle_key": args.ple_shuffle_key,
                "ple_init_std": args.ple_init_std,
                "ple_table_lr_mult": args.ple_table_lr_mult,
            }
        )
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
    p.add_argument("--arm", choices=["dense", "ple"], default="dense")
    p.add_argument("--ple-rows", type=int, default=65536)
    p.add_argument("--n", type=int, default=4)
    p.add_argument("--gate", choices=["sigmoid", "none"], default="sigmoid")
    p.add_argument(
        "--ple-frozen-table", "--ple-static-table",
        dest="ple_frozen_table", action="store_true",
        help="freeze the n-gram tables at random init (no table training)",
    )
    p.add_argument(
        "--ple-shuffle-key", action="store_true",
        help="apply a fixed random permutation to the hash buckets",
    )
    p.add_argument("--ple-table-lr-mult", type=float, default=5.0)
    p.add_argument("--ple-init-std", type=float, default=0.02)
    p.add_argument(
        "--data", default="/home/sehaxe/dormouse2/train/data-bytes-v3/train.bytes"
    )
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
