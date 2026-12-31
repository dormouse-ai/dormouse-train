#!/usr/bin/env python3
"""PAL oracle: rank-8 LoRA on first 512 tokens of each eval-contract window,
paired BPB on the remaining 1536 tokens vs base, plus wrong-window control.

Engine: wt-phase0-snap 650M AttnRes checkpoint, converted to dense effective
weights (same arithmetic as the nvfp4 GPU read, as in EXP-RATE-DISTORTION).
No checkpoints are written; only a small JSON result.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, "/home/sehaxe/dormouse2/wt-phase0-snap/src")
sys.path.insert(0, "/home/sehaxe/dormouse2/core/src")

CKPT = "/home/sehaxe/dormouse2/wt-phase0-snap/runs/lr2e5/attnres_2e5n/ckpt.pt"
CONFIG = "/home/sehaxe/dormouse2/wt-phase0-snap/configs/lr2e5/attnres_2e5n.toml"
HELDOUT = "/home/sehaxe/dormouse2/train/data-eval-contract/heldout.bin"
BPT_SCORED = 4.589630127
LN2 = math.log(2)
E2M1_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
BOUNDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
FLOOR = 0.001953125


def fp4_dequant(x: torch.Tensor) -> torch.Tensor:
    xf = x.reshape(-1, x.shape[-1]).float()
    amax = xf.abs().amax(dim=1)
    step = (amax / 6.0).clamp_min(1e-8).clamp_max(448.0)
    sf = step.to(torch.float8_e4m3fn).to(torch.float32).clamp_min(FLOOR)
    q = xf / sf.unsqueeze(1)
    idx = torch.bucketize(q.abs(), torch.tensor(BOUNDS, dtype=torch.float32, device=x.device))
    levels = torch.tensor(E2M1_LEVELS, dtype=torch.float32, device=x.device)
    out = torch.sign(xf) * levels[idx] * sf.unsqueeze(1)
    return out.reshape(x.shape)


class FrozenDense(nn.Module):
    def __init__(self, weight: torch.Tensor, bias: torch.Tensor | None, emu_act: bool):
        super().__init__()
        self.register_buffer("weight", weight.contiguous())
        if bias is not None:
            self.register_buffer("bias", bias.contiguous())
        else:
            self.bias = None
        self.emu_act = emu_act

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.emu_act:
            x = fp4_dequant(x)
        return F.linear(x, self.weight, self.bias)


class LoRALinear(nn.Module):
    def __init__(self, base: FrozenDense, rank: int, in_features: int, out_features: int):
        super().__init__()
        self.base = base
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.A = nn.Parameter(torch.empty(in_features, rank))
        self.B = nn.Parameter(torch.zeros(out_features, rank))
        nn.init.normal_(self.A, std=1.0 / math.sqrt(in_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        return y + ((x @ self.A) @ self.B.t())


def _eligible_ternary(mod) -> bool:
    k = mod.weight.shape[1]
    n = mod.weight.shape[0]
    return (
        mod.bias is None
        and k % 16 == 0
        and n % 16 == 0
        and not (n < 128 and n % 64)
        and k % 64 == 0
    )


def load_dense_model(rank: int):
    from dormouse_train.config_load import load_config
    from dormouse_train.model import lowbit, quant
    from dormouse_train.model.lowbit import NativeInt4Linear
    from dormouse_train.model.model import DormouseModel

    cfg = load_config(CONFIG)
    model = DormouseModel(cfg.model)
    ck = torch.load(CKPT, map_location="cpu", weights_only=True)
    model.load_state_dict(ck["model"])
    del ck
    model.eval()
    ternary = quant.NativeTernaryLinear
    int4 = NativeInt4Linear
    targets = []
    for name, mod in list(model.named_modules()):
        if isinstance(mod, (ternary, int4)):
            targets.append((name, mod))
    n_lora = 0
    n_wrap = 0
    with torch.no_grad():
        for name, mod in targets:
            parent_name, _, child = name.rpartition(".")
            parent = model.get_submodule(parent_name)
            out_f, in_f = mod.weight.shape
            if isinstance(mod, ternary):
                code = quant.ternary_codes(mod.weight).float()
                emu = _eligible_ternary(mod)
                if emu:
                    ws = (
                        mod.scale.float()
                        .clamp_min(FLOOR)
                        .to(torch.float8_e4m3fn)
                        .to(torch.float32)
                    )
                else:
                    ws = mod.scale.float()
                w = (code * ws).contiguous()
            else:
                w = lowbit.int4_quantized(mod.weight, mod.levels).float().contiguous()
                emu = False
            bias = None if mod.bias is None else mod.bias.detach().float().clone()
            base = FrozenDense(w, bias, emu)
            if min(out_f, in_f) >= 64:
                newmod = LoRALinear(base, rank, in_f, out_f)
                n_lora += 1
            else:
                newmod = base
                n_wrap += 1
            setattr(parent, child, newmod)
    del targets
    # freeze everything, unfreeze LoRA A/B only
    for p in model.parameters():
        p.requires_grad_(False)
    lora_mods = []
    for name, mod in model.named_modules():
        if isinstance(mod, LoRALinear):
            mod.A.requires_grad_(True)
            mod.B.requires_grad_(True)
            lora_mods.append(mod)
    n_lora_params = sum(m.A.numel() + m.B.numel() for m in lora_mods)
    return cfg, model, lora_mods, n_lora, n_wrap, n_lora_params


def reset_lora(lora_mods, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    with torch.no_grad():
        for m in lora_mods:
            m.A.normal_(0.0, 1.0 / math.sqrt(m.in_features), generator=g)
            m.B.zero_()


@torch.no_grad()
def eval_window(model, tokens: np.ndarray, first_target: int = 512):
    """Return per-target CE [2048] float32 tensor for one 2049-token window."""
    x = torch.from_numpy(tokens[:2048].astype(np.int64))[None].cuda()
    y = torch.from_numpy(tokens[1:2049].astype(np.int64))[None].cuda()
    hidden = model._hidden(x).reshape(-1, model.config.d_model)
    yf = y.reshape(-1)
    ce = torch.empty(2048, dtype=torch.float32, device="cuda")
    for st in range(0, 2048, 256):
        en = min(2048, st + 256)
        logits = model.head(hidden[st:en].float()).float()
        ce[st:en] = F.cross_entropy(logits, yf[st:en], reduction="none")
    return ce[first_target:]


def train_prefix(model, lora_mods, x_tr, y_tr, lr: float, steps: int):
    from dormouse_train.model.loss import chunked_loss

    opt = torch.optim.Adam(
        [p for m in lora_mods for p in (m.A, m.B)], lr=lr, betas=(0.9, 0.95)
    )
    last = 0.0
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        hidden = model._hidden(x_tr)
        loss = chunked_loss(
            model.head, hidden.reshape(-1, model.config.d_model), y_tr.reshape(-1), chunk=512
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for m in lora_mods for p in (m.A, m.B)], 1.0)
        opt.step()
        last = float(loss.detach())
    return last


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", type=int, default=64)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--out", default="/home/sehaxe/dormouse2/wt-v3/research/EXP-SSB-PAL-pal-oracle.json")
    args = ap.parse_args()

    t0 = time.time()
    raw = np.fromfile(HELDOUT, dtype=np.uint16)
    win_tokens = [raw[j * 2049 : (j + 1) * 2049] for j in range(args.windows)]
    print(f"loaded {args.windows} windows; building dense model...", flush=True)
    cfg, model, lora_mods, n_lora, n_wrap, n_lora_params = load_dense_model(args.rank)
    print(
        f"dense model built in {time.time()-t0:.1f}s: lora modules={n_lora} "
        f"frozen-only={n_wrap} lora_params={n_lora_params:,}",
        flush=True,
    )
    # Dense effective-weight path without fp4 activation quantisation (faster; paired
    # deltas are within the dense-emulation deviation ~0.03 BPB of the journal).
    for mod in model.modules():
        if isinstance(mod, FrozenDense):
            mod.emu_act = False
    model.cuda()
    model.eval()
    torch.cuda.empty_cache()
    print(f"on GPU, peak {torch.cuda.max_memory_allocated()/2**30:.2f} GiB", flush=True)

    # base suffix CE per window (LoRA B=0 -> identity)
    reset_lora(lora_mods, 123)
    base_ce = []
    tb = time.time()
    for wi, tok in enumerate(win_tokens):
        ce = eval_window(model, tok)
        base_ce.append(float(ce.mean()))
        if (wi + 1) % 16 == 0:
            print(f"base eval {wi+1}/{len(win_tokens)} {time.time()-tb:.1f}s", flush=True)
    base_bpb = [c / (LN2 * BPT_SCORED) for c in base_ce]

    deltas = []
    ctrl_deltas = []
    train_losses = []
    per_window = []
    tt = time.time()
    for wi, tok in enumerate(win_tokens):
        reset_lora(lora_mods, 1000 + wi)
        x_tr = torch.from_numpy(tok[:512].astype(np.int64))[None].cuda()
        y_tr = torch.from_numpy(tok[1:513].astype(np.int64))[None].cuda()
        last_loss = train_prefix(model, lora_mods, x_tr, y_tr, args.lr, args.steps)
        ce_adapt = eval_window(model, tok)
        adapt_mean = float(ce_adapt.mean())
        d_bpb = (adapt_mean - base_ce[wi]) / (LN2 * BPT_SCORED)
        # wrong-window control: same LoRA on next window's suffix
        j = (wi + 1) % len(win_tokens)
        ce_ctrl = eval_window(model, win_tokens[j])
        ctrl_mean = float(ce_ctrl.mean())
        dc_bpb = (ctrl_mean - base_ce[j]) / (LN2 * BPT_SCORED)
        deltas.append(d_bpb)
        ctrl_deltas.append(dc_bpb)
        train_losses.append(last_loss)
        per_window.append(
            {
                "window": wi,
                "base_bpb": base_bpb[wi],
                "delta_bpb": d_bpb,
                "control_delta_bpb": dc_bpb,
                "train_loss": last_loss,
            }
        )
        if (wi + 1) % 4 == 0 or wi == len(win_tokens) - 1:
            print(
                f"win {wi+1}/{len(win_tokens)} train={last_loss:.4f} "
                f"dBPB={d_bpb:+.4f} ctrl_dBPB={dc_bpb:+.4f} "
                f"mean={np.mean(deltas):+.4f} t={time.time()-tt:.1f}s",
                flush=True,
            )

    da = np.array(deltas, dtype=np.float64)
    dc = np.array(ctrl_deltas, dtype=np.float64)
    mean_d = float(da.mean())
    se_d = float(da.std(ddof=1) / math.sqrt(len(da))) if len(da) > 1 else float("nan")
    mean_c = float(dc.mean())
    # paired bootstrap CI (10k resamples, fixed seed)
    rng = np.random.default_rng(0)
    boot = rng.choice(da, size=(10000, len(da)), replace=True).mean(axis=1)
    ci = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]

    model_flops_per_tok = 5.49032e9  # 650M measured anchor in ideas doc
    adapt_tok_equiv = args.steps * 512 * 3
    suffix_tok = 1536
    full_tok = 2048
    adapt_mult_suffix = adapt_tok_equiv / suffix_tok
    adapt_mult_full = adapt_tok_equiv / full_tok

    # token multiplier from beta=0.28, E=0.7 (same accounting as ideas doc)
    def token_mult(delta_abs, base_b, e=0.7, beta=0.28):
        reducible = base_b - e
        if reducible <= 0:
            return float("nan")
        frac = min(max(delta_abs / reducible, 0.0), 0.9999)
        return float((1.0 - frac) ** (-1.0 / beta))

    base_bpb_mean = float(np.mean(base_bpb))
    m_suffix = token_mult(-mean_d if mean_d < 0 else 0.0, base_bpb_mean)
    gain_flop_oracle = m_suffix / adapt_mult_suffix
    gain_flop_amortized = m_suffix / (512 / suffix_tok + 1.0)

    result = {
        "windows": len(win_tokens),
        "rank": args.rank,
        "steps": args.steps,
        "lr": args.lr,
        "lora_modules": n_lora,
        "lora_params": n_lora_params,
        "base_bpb_mean": base_bpb_mean,
        "adapt_ce_mean_delta_nats": float(mean_d * LN2 * BPT_SCORED),
        "delta_bpb_mean": mean_d,
        "delta_bpb_se": se_d,
        "delta_bpb_bootstrap_ci95": ci,
        "control_delta_bpb_mean": mean_c,
        "control_delta_bpb_se": float(dc.std(ddof=1) / math.sqrt(len(dc))) if len(dc) > 1 else float("nan"),
        "train_loss_mean": float(np.mean(train_losses)),
        "train_loss_last": float(train_losses[-1]) if train_losses else None,
        "adapt_tok_equiv": adapt_tok_equiv,
        "adapt_flop_mult_suffix": adapt_mult_suffix,
        "adapt_flop_mult_full": adapt_mult_full,
        "flops_per_tok": model_flops_per_tok,
        "equiv_token_mult_beta028_E07": m_suffix,
        "gain_per_flop_oracle": gain_flop_oracle,
        "gain_per_flop_amortized_prefix_forward": gain_flop_amortized,
        "per_window": per_window,
        "elapsed_s": round(time.time() - t0, 1),
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1)
    print(
        "RESULT "
        + json.dumps({k: v for k, v in result.items() if k != "per_window"}),
        flush=True,
    )


if __name__ == "__main__":
    main()
