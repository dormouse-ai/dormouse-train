"""Offline quantization-error analysis for block rotations (RotQuant / IsoQuant / QuaRot).

Loads the 650M v6 checkpoint, runs one held-out window, captures real activations,
KDA states, GQA KV, weights, embeddings, optimizer state and grads, then measures
quantization MSE/relative error with and without block rotations.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from dormouse_train.config import ModelConfig  # noqa: E402
from dormouse_train.data.bin import TokenBin  # noqa: E402
from dormouse_train.model.model import DormouseModel  # noqa: E402
from dormouse_train.model import gqa as gqa_mod  # noqa: E402
from dormouse_train.model import moe as moe_mod  # noqa: E402
from dormouse_train.model import quant as quant_mod  # noqa: E402

CKPT = "/home/sehaxe/dormouse2/train/runs/pretrain_v6_moe_latent/ckpt.pt"
HELDOUT = "/home/sehaxe/dormouse2/train/data-eval-contract/heldout.bin"
OUT = Path(__file__).resolve().parent / "offline_results.json"
DEV = torch.device("cpu")

E2M1_LEVELS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
E2M1_BOUNDS = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])


def hadamard(n: int) -> torch.Tensor:
    h = torch.tensor([[1.0]])
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / math.sqrt(n)


def block_blocks(dim: int, kind: str, b: int, seed: int = 0) -> torch.Tensor | None:
    """[nb, b, b] orthogonal row-convention block matrices, or None if b !| dim."""
    if kind == "id":
        return None
    if dim % b:
        return None
    nb = dim // b
    if kind in ("hadamard", "had2", "had16", "had32", "had64"):
        base = hadamard(b)
        return base.expand(nb, b, b).contiguous()
    g = torch.Generator().manual_seed(seed + 1000 * b + len(kind))
    if kind == "givens2":
        assert b == 2
        ang = torch.rand(nb, generator=g) * 2 * math.pi
        c, s = torch.cos(ang), torch.sin(ang)
        mats = torch.zeros(nb, 2, 2)
        mats[:, 0, 0] = c
        mats[:, 0, 1] = -s
        mats[:, 1, 0] = s
        mats[:, 1, 1] = c
        return mats
    if kind == "randorth":
        a = torch.randn(nb, b, b, generator=g)
        q, r = torch.linalg.qr(a)
        d = torch.sign(torch.diagonal(r, dim1=-2, dim2=-1))
        q = q * d.unsqueeze(-2)
        return q
    raise ValueError(kind)


# fix quat4 carefully: rebuild 4x4 from unit quaternion with proper 4th col/row
def quat_blocks(dim: int, b: int = 4, seed: int = 0) -> torch.Tensor | None:
    """4x4 blocks from left multiplication by a random unit quaternion (orthogonal)."""
    if dim % b:
        return None
    nb = dim // b
    g = torch.Generator().manual_seed(seed + 1000 * b)
    q = torch.randn(nb, 4, generator=g)
    q = q / q.norm(dim=1, keepdim=True)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    m = torch.zeros(nb, 4, 4)
    m[:, 0, 0] = w
    m[:, 0, 1] = -x
    m[:, 0, 2] = -y
    m[:, 0, 3] = -z
    m[:, 1, 0] = x
    m[:, 1, 1] = w
    m[:, 1, 2] = -z
    m[:, 1, 3] = y
    m[:, 2, 0] = y
    m[:, 2, 1] = z
    m[:, 2, 2] = w
    m[:, 2, 3] = -x
    m[:, 3, 0] = z
    m[:, 3, 1] = -y
    m[:, 3, 2] = x
    m[:, 3, 3] = w
    return m


_BLOCK_CACHE: dict[tuple[int, str, int, int], torch.Tensor | None] = {}


def get_blocks(dim: int, kind: str, b: int, seed: int = 0) -> torch.Tensor | None:
    if kind == "id":
        return None
    key = (dim, kind, b, seed)
    if key not in _BLOCK_CACHE:
        if kind == "quat4":
            blk = quat_blocks(dim, b, seed)
        else:
            blk = block_blocks(dim, kind, b, seed)
        _BLOCK_CACHE[key] = None if blk is None else blk.to(DEV)
    return _BLOCK_CACHE[key]


def apply_blocks(x: torch.Tensor, blocks: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    """x [..., dim] -> x @ blockdiag(blocks), shape ... unchanged."""
    b = blocks.shape[-1]
    nb = blocks.shape[0]
    xb = x.reshape(*x.shape[:-1], nb, b)
    m = blocks.transpose(-1, -2) if inverse else blocks
    out = torch.einsum("...nb,nbc->...nc", xb, m.to(x.device, torch.float32))
    return out.reshape(*x.shape)


def rot_specs(dim: int):
    specs = [("id", 0)]
    for name, b in (("hadamard", 16), ("hadamard", 32), ("hadamard", 64)):
        if dim % b == 0:
            specs.append((name, b))
    if dim % 2 == 0:
        specs.append(("givens2", 2))
    if dim % 4 == 0:
        specs.append(("quat4", 4))
    if dim % 16 == 0 and dim <= 1280:
        specs.append(("randorth", min(dim, 512)))
    return specs


def spec_name(kind: str, b: int) -> str:
    return f"{kind}{b}" if b else kind


# ---------------- quantizers ----------------
def nvfp4_roundtrip(x: torch.Tensor) -> torch.Tensor:
    """x [M, K] fp32 -> dequantised per-16 E4M3/E2M1 (K % 16 == 0)."""
    m, k = x.shape
    xb = x.reshape(m, k // 16, 16)
    amax = xb.abs().amax(dim=-1)
    step = (amax / 6.0).clamp_min(1e-8).clamp_max(448.0)
    sf = step.to(torch.float8_e4m3fn).to(torch.float32).clamp_min(1e-9)
    q = xb / sf.unsqueeze(-1)
    a = q.abs()
    idx = torch.zeros_like(a, dtype=torch.long)
    for bound in E2M1_BOUNDS.to(x.device):
        idx += (a > bound).long()
    levels = E2M1_LEVELS.to(x.device)[idx]
    levels = torch.sign(q) * levels
    return (levels * sf.unsqueeze(-1)).reshape(m, k)


def uniform_roundtrip(x: torch.Tensor, bits: int, block: int = 64) -> torch.Tensor:
    """Symmetric uniform per-block absmax quantizer for last-dim blocks."""
    shape = x.shape
    k = shape[-1]
    bs = block if k % block == 0 else max(1, k // max(1, k // block))
    qmax = (1 << (bits - 1)) - 1
    xb = x.reshape(*shape[:-1], k // bs, bs)
    amax = xb.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    step = amax / qmax
    code = (xb / step).round().clamp(-qmax, qmax)
    return (code * step).reshape(shape)


def fp8_roundtrip(x: torch.Tensor, block: int = 16) -> torch.Tensor:
    """Per-block E4M3 with absmax scale (448 ceiling)."""
    shape = x.shape
    k = shape[-1]
    xb = x.reshape(*shape[:-1], k // block, block)
    amax = xb.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    scale = (amax / 448.0).clamp_min(1e-8)
    q = (xb / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).to(torch.float32)
    return (q * scale).reshape(shape)


def ternary_roundtrip(w: torch.Tensor, dims=()) -> torch.Tensor:
    """Current absmean ternary with RMS-preserving scalar scale (quant.scale_for_rms)."""
    wf = w.float()
    red = dims if dims else tuple(range(w.ndim))
    thresh = wf.abs().mean(dim=red, keepdim=True).clamp_min(1e-8)
    code = (wf / thresh).round().clamp(-1.0, 1.0)
    code_rms = code.square().mean(dim=red, keepdim=True).sqrt().clamp_min(1e-8)
    rms = wf.square().mean(dim=red, keepdim=True).sqrt()
    scale = rms / code_rms
    return scale * code


def lloyd_max_gaussian(bits: int = 3) -> torch.Tensor:
    """1D Lloyd-Max codebook for N(0,1), symmetric."""
    n = 1 << bits
    z = torch.randn(400_000, generator=torch.Generator().manual_seed(123))
    # init centers by quantiles
    q = torch.linspace(0.5 / n, 1 - 0.5 / n, n)
    centers = torch.quantile(z, q)
    for _ in range(40):
        bounds = (centers[1:] + centers[:-1]) / 2
        idx = torch.bucketize(z, bounds)
        for i in range(n):
            m = idx == i
            if m.any():
                centers[i] = z[m].mean()
    return centers.sort().values


def lloyd_roundtrip(x: torch.Tensor, centers: torch.Tensor, block: int = 16) -> torch.Tensor:
    """Per-block RMS scale, Lloyd-Max codebook (unit variance codebook scaled by rms)."""
    shape = x.shape
    k = shape[-1]
    bs = block if k % block == 0 else block
    xb = x.reshape(*shape[:-1], k // bs, bs)
    rms = xb.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
    zn = xb / rms
    bounds = (centers[1:] + centers[:-1]) / 2
    idx = torch.bucketize(zn, bounds.to(x.device))
    return (centers.to(x.device)[idx] * rms).reshape(shape)


def metrics(x: torch.Tensor, xhat: torch.Tensor) -> dict:
    d = (x.float() - xhat.float())
    mse = float(d.square().mean())
    rel = float(d.square().sum() / x.float().square().sum().clamp_min(1e-12))
    return {"mse": mse, "rel_mse": rel, "rel_pct": 100.0 * math.sqrt(max(rel, 0.0))}


def kurtosis(x: torch.Tensor) -> float:
    z = x.float().reshape(-1)
    z = z - z.mean()
    v = z.square().mean().clamp_min(1e-12)
    return float((z.pow(4).mean() / v.square()) - 3.0)


# ---------------- capture helpers ----------------
def capture_model(model: DormouseModel, tokens: torch.Tensor):
    acts: dict[str, torch.Tensor] = {}
    stacked_acts: dict[int, torch.Tensor] = {}
    kda_states: list[torch.Tensor] = []
    kv_caps: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]] = []

    def hook_factory(name: str):
        def hook(mod, args):
            x = args[0].detach()
            flat = x.reshape(-1, x.shape[-1]).float()
            step = max(1, flat.shape[0] // 256)
            acts[name] = flat[::step][:256].cpu()
        return hook

    handles = []
    for name, mod in model.named_modules():
        if isinstance(mod, quant_mod.NativeTernaryLinear):
            handles.append(mod.register_forward_pre_hook(hook_factory(name)))

    orig_run = gqa_mod.GQA.forward
    orig_kda_run = __import__("dormouse_train.model.kda", fromlist=["KDA"]).KDA.run

    def kda_wrap(self, x, counters=None, state0=None):
        y, st = orig_kda_run(self, x, counters, state0)
        if len(kda_states) < 32 and st is not None:
            kda_states.append(st.detach().float().cpu())
        return y, st

    __import__("dormouse_train.model.kda", fromlist=["KDA"]).KDA.run = kda_wrap

    def fla_wrap(q, k, v, *, scale):
        out = orig_fla(q, k, v, scale=scale)
        if len(kv_caps) < 8:
            # q,k,v [b, s, h, d] (bshd)
            kv_caps.append(
                (
                    q.detach().float().cpu(),
                    k.detach().float().cpu(),
                    v.detach().float().cpu(),
                    "bshd",
                )
            )
        return out

    orig_fla = gqa_mod._fla_attn_bshd
    gqa_mod._fla_attn_bshd = fla_wrap

    orig_causal = gqa_mod._causal_attention

    def causal_wrap(q, k, v, *, scale, enable_gqa):
        out = orig_causal(q, k, v, scale=scale, enable_gqa=enable_gqa)
        if len(kv_caps) < 8:
            # q [b,h,s,d] -> store bhsd standard, quantizer expects last dim d
            kv_caps.append(
                (
                    q.detach().float().cpu(),
                    k.detach().float().cpu(),
                    v.detach().float().cpu(),
                    "bhsd",
                )
            )
        return out

    gqa_mod._causal_attention = causal_wrap

    # stacked expert activations: capture x passed to grouped forward ternary
    orig_gft = moe_mod._grouped_forward_ternary

    def gft_wrap(x, shadow, thresh, scale, offsets, tile_offsets, max_tiles):
        k = x.shape[-1]
        if k not in stacked_acts:
            flat = x.detach().float()
            step = max(1, flat.shape[0] // 512)
            stacked_acts[k] = flat[::step][:512].cpu()
        return orig_gft(x, shadow, thresh, scale, offsets, tile_offsets, max_tiles)

    moe_mod._grouped_forward_ternary = gft_wrap

    # also capture expert activation in the bmm (non-direct) path if used
    orig_bmm = moe_mod.MoEFFN._stacked_experts

    def bmm_wrap(self, routed_in, counters):
        k = routed_in.shape[-1]
        if k not in stacked_acts:
            flat = routed_in.detach().float().reshape(-1, k)
            step = max(1, flat.shape[0] // 512)
            stacked_acts[k] = flat[::step][:512].cpu()
        return orig_bmm(self, routed_in, counters)

    moe_mod.MoEFFN._stacked_experts = bmm_wrap

    try:
        with torch.no_grad():
            out = model.loss(tokens[:, :-1], tokens[:, 1:], fp32_ce=True)
            loss = float(out)
    finally:
        for h in handles:
            h.remove()
        gqa_mod._fla_attn_bshd = orig_fla
        gqa_mod._causal_attention = orig_causal
        moe_mod._grouped_forward_ternary = orig_gft
        moe_mod.MoEFFN._stacked_experts = orig_bmm
        __import__("dormouse_train.model.kda", fromlist=["KDA"]).KDA.run = orig_kda_run
    return loss, acts, stacked_acts, kda_states, kv_caps


def analyze_activations(acts: dict[str, torch.Tensor], stacked_acts: dict[int, torch.Tensor]):
    out = {}
    # group modules by category (strip layer number) and input dim
    groups: dict[str, list[str]] = {}
    for name in acts:
        parts = name.split(".")
        # blocks.N.<rest>
        cat = ".".join(parts[2:]) if len(parts) > 2 else name
        groups.setdefault(cat, []).append(name)
    for cat, names in sorted(groups.items()):
        # average per-module metrics over representative modules (all layers)
        dim = acts[names[0]].shape[-1]
        specs = rot_specs(dim)
        agg = {spec_name(k, b): [] for k, b in specs}
        agg_kurt = {spec_name(k, b): [] for k, b in specs}
        for name in names:
            x = acts[name].to(DEV).float()
            agg_kurt["id"].append(kurtosis(x))
            for kind, b in specs:
                sn = spec_name(kind, b)
                if kind == "id":
                    xr = x
                else:
                    blocks = get_blocks(dim, kind, b)
                    if blocks is None:
                        continue
                    blocks = blocks.to(DEV)
                    xr = apply_blocks(x, blocks)
                xh = nvfp4_roundtrip(xr)
                if kind != "id":
                    xh = apply_blocks(xh, blocks, inverse=True)
                agg[sn].append(metrics(x, xh))
                if kind != "id":
                    agg_kurt[sn].append(kurtosis(xr))
        summary = {}
        for sn, vals in agg.items():
            if not vals:
                continue
            summary[sn] = {
                "mse": sum(v["mse"] for v in vals) / len(vals),
                "rel_pct": sum(v["rel_pct"] for v in vals) / len(vals),
                "kurt_excess": (
                    sum(agg_kurt[sn]) / len(agg_kurt[sn])
                    if agg_kurt.get(sn)
                    else None
                ),
            }
        out[cat] = {"dim": dim, "n_modules": len(names), "methods": summary}
    # routed expert activations by input dim
    for dim, x_cpu in stacked_acts.items():
        x = x_cpu.to(DEV).float()
        summary = {}
        base_err = None
        for kind, b in rot_specs(dim):
            sn = spec_name(kind, b)
            if kind == "id":
                xr = x
            else:
                blocks = get_blocks(dim, kind, b)
                if blocks is None:
                    continue
                blocks = blocks.to(DEV)
                xr = apply_blocks(x, blocks)
            xh = nvfp4_roundtrip(xr)
            if kind != "id":
                xh = apply_blocks(xh, blocks, inverse=True)
            m = metrics(x, xh)
            if sn == "id":
                base_err = m["mse"]
            summary[sn] = {**m, "kurt_excess": kurtosis(xr)}
        out[f"stacked_expert_dim{dim}"] = {
            "dim": dim,
            "n_modules": 1,
            "methods": summary,
        }
    return out


def analyze_weights(model: DormouseModel):
    """Ternary error on real weights: all NativeTernaryLinear + sampled stacked experts."""
    out = {}
    # aggregate by class of module: use representative matrices weighted equally
    cats: dict[str, list[torch.Tensor]] = {}
    for name, mod in model.named_modules():
        if isinstance(mod, quant_mod.NativeTernaryLinear):
            cat = name.split(".")[0] + "." + ".".join(name.split(".")[2:])
            cats.setdefault(cat, []).append(mod.weight.detach().float().cpu())
    # stacked experts: sample all experts of first and middle layer? take up to 8 experts
    for name, mod in model.named_modules():
        if isinstance(mod, moe_mod._StackedExperts):
            layer = name.split(".")[1]
            if layer not in ("0", "7", "14"):
                continue
            for wname in ("gate_weight", "up_weight", "down_weight"):
                w = getattr(mod, wname).detach().float().cpu()
                e = min(w.shape[0], 8)
                for i in range(e):
                    cats.setdefault(f"stacked.{wname}", []).append(w[i].clone())
    for cat, ws in sorted(cats.items()):
        dim = ws[0].shape[-1]
        specs = rot_specs(dim)
        per = {spec_name(k, b): [] for k, b in specs}
        kurt = {spec_name(k, b): [] for k, b in specs}
        for w_cpu in ws:
            w = w_cpu.to(DEV)
            kurt["id"].append(kurtosis(w))
            for kind, b in specs:
                sn = spec_name(kind, b)
                if kind == "id":
                    wr = w
                else:
                    blocks = get_blocks(dim, kind, b)
                    if blocks is None:
                        continue
                    blocks = blocks.to(DEV)
                    wr = apply_blocks(w, blocks)
                wh = ternary_roundtrip(wr)
                if kind != "id":
                    wh = apply_blocks(wh, blocks, inverse=True)
                per[sn].append(metrics(w, wh))
                if kind != "id":
                    kurt[sn].append(kurtosis(wr))
        summary = {}
        for sn, vals in per.items():
            if not vals:
                continue
            summary[sn] = {
                "mse": sum(v["mse"] for v in vals) / len(vals),
                "rel_pct": sum(v["rel_pct"] for v in vals) / len(vals),
                "kurt_excess": (
                    sum(kurt[sn]) / len(kurt[sn]) if kurt.get(sn) else None
                ),
            }
        out[cat] = {"in_dim": dim, "n": len(ws), "methods": summary}
    return out


def analyze_kda(states_cpu: list[torch.Tensor]):
    """Each KDA state [B,H,dk,dv] fp32 -> fp4 per-16 along dv rows (and both dims)."""
    if not states_cpu:
        return {}
    # concatenate all layers on head axis: [B, totalH, dk, dv]
    states = [s.to(DEV) for s in states_cpu]
    s0 = states[0]
    dk, dv = s0.shape[-2], s0.shape[-1]
    out = {"shape_per_layer": list(s0.shape), "n_layers": len(states)}
    specs_dv = rot_specs(dv)
    specs_dk = [sp for sp in rot_specs(dk) if sp[0] != "randorth"]
    # dedupe and cap methods
    def key(sp):
        return spec_name(*sp)

    # per-layer, per-method: identity; rotate dv only; rotate dk+dv (same kind)
    res: dict[str, list[dict]] = {}
    for st in states:
        x = st  # [B,H,dk,dv]
        flat = x.reshape(-1, dv)  # rows of dv
        def eval_fp4(xx, unrot_dv=None, unrot_dk=None):
            sh = xx.shape
            flat = xx.reshape(-1, dv)
            xh = nvfp4_roundtrip(flat)
            return xh.reshape(sh)

        # identity
        xh = eval_fp4(x)
        res.setdefault("fp4_id", []).append(metrics(x, xh))
        # fp8 id
        xh = fp8_roundtrip(x, block=16)
        res.setdefault("fp8_id", []).append(metrics(x, xh))
        for kind, b in specs_dv:
            if kind == "id":
                continue
            blk_v = get_blocks(dv, kind, b)
            if blk_v is None:
                continue
            blk_v = blk_v.to(DEV)
            # dv only
            xr = apply_blocks(x, blk_v)
            xh = eval_fp4(xr)
            xh = apply_blocks(xh, blk_v, inverse=True)
            res.setdefault(f"fp4_dv_{key((kind,b))}", []).append(metrics(x, xh))
        for kind, b in specs_dk:
            if kind == "id":
                continue
            blk_k = get_blocks(dk, kind, b)
            blk_v = get_blocks(dv, kind, b)
            if blk_k is None or blk_v is None:
                continue
            blk_k = blk_k.to(DEV)
            blk_v = blk_v.to(DEV)
            # rotate dk: transpose last two dims, apply along new last (dk)
            xr = apply_blocks(x.transpose(-2, -1), blk_k).transpose(-2, -1)
            xr = apply_blocks(xr, blk_v)
            xh = eval_fp4(xr)
            xh = apply_blocks(xh, blk_v, inverse=True)
            xh = apply_blocks(xh.transpose(-2, -1), blk_k, inverse=True).transpose(-2, -1)
            res.setdefault(f"fp4_both_{key((kind,b))}", []).append(metrics(x, xh))
        # fp8 with dv had blocks
        for kind, b in specs_dv:
            if kind == "id" or kind == "randorth":
                continue
            blk_v = get_blocks(dv, kind, b)
            if blk_v is None:
                continue
            blk_v = blk_v.to(DEV)
            xr = apply_blocks(x, blk_v)
            xh = fp8_roundtrip(xr.reshape(-1, dv)).reshape(x.shape)
            xh = apply_blocks(xh, blk_v, inverse=True)
            res.setdefault(f"fp8_dv_{key((kind,b))}", []).append(metrics(x, xh))
    out["methods"] = {
        k: {
            "mse": sum(v["mse"] for v in vals) / len(vals),
            "rel_pct": sum(v["rel_pct"] for v in vals) / len(vals),
        }
        for k, vals in res.items()
    }
    out["kurt_excess_id"] = sum(kurtosis(s) for s in states) / len(states)
    return out


def analyze_kv(kv_caps):
    """GQA KV: 3-bit Lloyd-Max per-16 RMS + rotation along head_dim; + attention proxy."""
    if not kv_caps:
        return {}
    centers = lloyd_max_gaussian(3).to(DEV)
    out = {"n_layers": len(kv_caps), "methods": {}}
    # kv_caps shapes: fla path [b,s,h,d]; causal path [b,h,s,d]. Detect h==2 dim.
    def to_last_d(t):
        # move the head axis (size 2) to before seq and put d last; flatten batch*head*seq rows
        if t.shape[-1] != 64 and t.shape[1] == 2:
            t = t.transpose(1, 2)  # bhsd -> bshd
        # if bshd, t.shape[-1] is d already? bshd last is d yes
        return t.reshape(-1, t.shape[-1])

    all_k, all_v = [], []
    for q, k, v, layout in kv_caps:
        kf = to_last_d(k).to(DEV)
        vf = to_last_d(v).to(DEV)
        all_k.append(kf)
        all_v.append(vf)
    kcat = torch.cat(all_k, 0)
    vcat = torch.cat(all_v, 0)
    d = kcat.shape[-1]
    out["shape_rows_x_d"] = list(kcat.shape)
    out["kurt_k_id"] = kurtosis(kcat)
    out["kurt_v_id"] = kurtosis(vcat)

    def eval_kv(x, kind, b, quant="lloyd16"):
        if kind == "id":
            xr = x
        else:
            blk = get_blocks(d, kind, b)
            if blk is None:
                return None
            blk = blk.to(DEV)
            xr = apply_blocks(x, blk)
        if quant == "lloyd16":
            xh = lloyd_roundtrip(xr, centers, block=16)
        elif quant == "lloyd64":
            xh = lloyd_roundtrip(xr, centers, block=64)
        else:
            raise ValueError
        if kind != "id":
            xh = apply_blocks(xh, blk, inverse=True)
        return metrics(x, xh)

    specs = [("id", 0)] + [
        sp for sp in rot_specs(d) if sp[0] in ("hadamard", "givens2", "quat4")
    ]
    for quant in ("lloyd16", "lloyd64"):
        for kind, b in specs:
            sn = f"{quant}_{spec_name(kind, b)}"
            mk = eval_kv(kcat, kind, b, quant)
            mv = eval_kv(vcat, kind, b, quant)
            if mk is None:
                continue
            out["methods"][sn] = {
                "k_mse": mk["mse"],
                "k_rel_pct": mk["rel_pct"],
                "v_mse": mv["mse"],
                "v_rel_pct": mv["rel_pct"],
            }
    # Attention-output proxy on first captured GQA layer (bhsd format)
    try:
        q, k, v, layout = kv_caps[0]
        if layout == "bshd":
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)
        q = q.to(DEV)
        k = k.to(DEV)
        v = v.to(DEV)
        h = q.shape[1]
        hkv = k.shape[1]
        # causal attention for one batch
        def attn_out(kk, vv):
            if hkv != h:
                kk = kk.repeat_interleave(h // hkv, dim=1)
                vv = vv.repeat_interleave(h // hkv, dim=1)
            return torch.nn.functional.scaled_dot_product_attention(
                q, kk, vv, is_causal=True, scale=1.0 / math.sqrt(q.shape[-1])
            )
        with torch.no_grad():
            ref = attn_out(k, v)
            best = {}
            for kind, b in specs:
                blk = None if kind == "id" else get_blocks(d, kind, b)
                if kind != "id" and blk is None:
                    continue
                if blk is not None:
                    blk = blk.to(DEV)
                    kr = apply_blocks(k, blk)
                    vr = apply_blocks(v, blk)
                else:
                    kr, vr = k, v
                kh = lloyd_roundtrip(kr, centers, block=16)
                vh = lloyd_roundtrip(vr, centers, block=16)
                if blk is not None:
                    kh = apply_blocks(kh, blk, inverse=True)
                    vh = apply_blocks(vh, blk, inverse=True)
                got = attn_out(kh, vh)
                rel = float((got - ref).pow(2).sum() / ref.pow(2).sum().clamp_min(1e-12))
                best[spec_name(kind, b)] = {"attn_rel_mse": rel, "attn_rel_pct": 100 * math.sqrt(rel)}
            out["attn_proxy_lloyd16"] = best
    except Exception as e:
        out["attn_proxy_error"] = repr(e)
    return out


def analyze_optimizer(ckpt_opt, param_names, shape_map):
    """Optimizer m/v stored 8-bit blockwise: test 4-bit quant with/without rotation."""
    state = ckpt_opt["state"]
    pick = [
        "blocks.0.attn.q_lat.weight",
        "blocks.0.attn.gate.weight",
        "blocks.5.attn.proj.weight",
        "blocks.5.mlp.down_proj.weight",
        "blocks.10.mlp.up_proj.weight",
        "blocks.10.mlp.shared.gate.weight",
        "blocks.0.mlp.experts_list.gate_weight",
        "blocks.0.mlp.experts_list.down_weight",
    ]
    out = {"methods": {}}
    entries = []
    for name in pick:
        if name not in param_names:
            continue
        i = param_names.index(name)
        st = state.get(i)
        if st is None:
            continue
        shape = shape_map.get(name)
        block = 2048
        codes_m = st["m"].float()
        codes_v = st["v"].float()
        sm = st["m_scale"].float().repeat_interleave(block)[: codes_m.numel()]
        sv = st["v_scale"].float().repeat_interleave(block)[: codes_v.numel()]
        m = (codes_m * sm).reshape(shape) if shape and math.prod(shape) == codes_m.numel() else codes_m
        v = (codes_v * sv).reshape(shape) if shape and math.prod(shape) == codes_v.numel() else codes_v
        entries.append((name, m, v))
    for name, m, v in entries:
        if m.ndim < 2:
            continue
        dim = m.shape[-1]
        for label, t in (("m", m), ("v", v)):
            t = t.to(DEV).float()
            for kind, b in rot_specs(dim):
                if kind == "randorth":
                    continue
                sn = spec_name(kind, b)
                if kind == "id":
                    tr = t
                else:
                    blk = get_blocks(dim, kind, b)
                    if blk is None:
                        continue
                    blk = blk.to(DEV)
                    tr = apply_blocks(t, blk)
                # flatten leading dims, quantize 4-bit per-64 block along last dim
                xh = uniform_roundtrip(tr.reshape(-1, dim), 4, block=64).reshape(t.shape)
                if kind != "id":
                    xh = apply_blocks(xh, blk, inverse=True)
                out["methods"].setdefault(sn, []).append(metrics(t, xh))
    out["methods"] = {
        k: {
            "mse": sum(x["mse"] for x in vals) / len(vals),
            "rel_pct": sum(x["rel_pct"] for x in vals) / len(vals),
        }
        for k, vals in out["methods"].items()
    }
    out["n_tensors"] = len(entries) * 2
    return out


def analyze_embed(model: DormouseModel, tokens: torch.Tensor):
    out = {}
    if not hasattr(model.embed, "a"):
        return out
    a = model.embed.a.detach().float()
    b = model.embed.b.detach().float()
    ids = torch.unique(tokens[:, :-1].reshape(-1)).cpu()
    # sample up to 4096 rows of a (unique token rows + uniform sample)
    sample = ids[:: max(1, len(ids) // 2048)][:2048]
    a_sample = a[sample].to(DEV)
    rank = a.shape[-1]
    out["a_shape"] = list(a.shape)
    out["b_shape"] = list(b.shape)
    out["kurt_a_sample_id"] = kurtosis(a_sample)
    out["kurt_a_full_id"] = kurtosis(a.to(DEV))
    out["kurt_b_id"] = kurtosis(b.to(DEV))
    methods = {}
    for kind, blk in rot_specs(rank):
        sn = spec_name(kind, blk)
        if kind == "id":
            ar = a_sample
            br = b
        else:
            blocks = get_blocks(rank, kind, blk)
            if blocks is None:
                continue
            blocks = blocks.to(DEV)
            ar = apply_blocks(a_sample, blocks)
            # b [rank, d_model]: rotate rank axis rows: b' = blocks^T? must satisfy
            # a' = a M (rows), b' = M^T b -> row lookup a'b' = a M M^T b = a b.
            # apply_blocks on b.T [d_model, rank] rotates rows by M, transpose back = M^T b
            br = apply_blocks(b.to(DEV).t(), blocks).t()
        ah = nvfp4_roundtrip(ar)
        # b [rank, d_model]: quantise along its output/rank rows -> transpose to [d_model, rank]
        br_rows = br.t().contiguous()
        bh_rows = nvfp4_roundtrip(br_rows)
        if kind != "id":
            ah = apply_blocks(ah, blocks, inverse=True)
            bh_rows = apply_blocks(bh_rows, blocks, inverse=True)
        bh = bh_rows.t()
        methods[sn] = {
            "a": {**metrics(a_sample, ah), "kurt_excess": kurtosis(ar)},
            "b": {**metrics(b.to(DEV), bh), "kurt_excess": kurtosis(br)},
            "kurt_a_full": kurtosis(
                apply_blocks(a.to(DEV), blocks) if kind != "id" else a.to(DEV)
            ),
        }
    out["methods"] = methods
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-grads", action="store_true")
    ap.add_argument("--skip-big", action="store_true")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--tokens", type=int, default=512)
    ap.add_argument("--grad-tokens", type=int, default=256)
    args = ap.parse_args()
    global DEV
    DEV = torch.device(args.device)
    if DEV.type == "cpu":
        torch.set_num_threads(min(32, os.cpu_count() or 1))

    ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
    mc = ModelConfig(**ckpt["config"]["model"])
    model = DormouseModel(mc)
    missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
    print("load missing/unexpected", missing[:3], unexpected[:3], flush=True)
    if DEV.type == "cuda":
        model = model.to(DEV).to(torch.bfloat16)
    else:
        model = model.to(DEV).float()
    model.eval()

    toks = TokenBin(HELDOUT, "uint16")
    x, _ = toks.eval_batch(0, 1, args.tokens + 1)
    x = x.to(DEV)
    loss, acts, stacked_acts, kda_states, kv_caps = capture_model(model, x)
    print(f"heldout loss one batch: {loss:.6f}  n_act_modules={len(acts)} kda={len(kda_states)} kv={len(kv_caps)}", flush=True)

    res = {"heldout_loss": loss}
    print("analyzing activations...")
    res["activations"] = analyze_activations(acts, stacked_acts)
    print("analyzing weights...")
    res["weights"] = analyze_weights(model)
    print("analyzing kda...")
    res["kda"] = analyze_kda(kda_states)
    print("analyzing kv...")
    res["kv"] = analyze_kv(kv_caps)
    print("analyzing embed...")
    res["embed"] = analyze_embed(model, x.cpu())

    if not args.skip_grads:
        print("analyzing optimizer...")
        shape_map = {n: tuple(p.shape) for n, p in model.named_parameters()}
        res["optimizer"] = analyze_optimizer(ckpt["optimizer"], ckpt["param_names"], shape_map)

        print("analyzing gradients (short window 512, backward)...")
        # free captured objects
        acts.clear()
        stacked_acts.clear()
        kda_states.clear()
        kv_caps.clear()
        torch.cuda.empty_cache()
        model.zero_grad(set_to_none=True)
        gx, gy = toks.eval_batch(0, 1, args.grad_tokens + 1)
        gx, gy = gx[:, :-1].to(DEV), gy[:, :-1].to(DEV)
        loss_g = model.loss(gx, gy, fp32_ce=True)
        loss_g.backward()
        # compare grads on representative params
        grad_cats = {}
        for name, p in model.named_parameters():
            if p.grad is None or p.grad.ndim < 2:
                continue
            if name in (
                "blocks.0.attn.q_lat.weight",
                "blocks.0.attn.gate.weight",
                "blocks.5.attn.proj.weight",
                "blocks.5.mlp.down_proj.weight",
                "blocks.0.mlp.up_proj.weight",
                "blocks.0.mlp.experts_list.gate_weight",
                "blocks.0.mlp.experts_list.down_weight",
            ):
                grad_cats[name] = p.grad.detach().float()
        gout = {}
        for name, g in grad_cats.items():
            dim = g.shape[-1]
            per = {}
            for kind, b in rot_specs(dim):
                if kind == "randorth":
                    continue
                sn = spec_name(kind, b)
                if kind == "id":
                    gr = g
                else:
                    blk = get_blocks(dim, kind, b)
                    if blk is None:
                        continue
                    blk = blk.to(DEV)
                    gr = apply_blocks(g, blk)
                for qname, qfn in (
                    ("fp4", nvfp4_roundtrip),
                    ("fp8", fp8_roundtrip),
                ):
                    size = gr.shape[-1]
                    if qname == "fp4" and size % 16:
                        continue
                    if qname == "fp8" and size % 16:
                        continue
                    gh = qfn(gr.reshape(-1, size)).reshape(gr.shape)
                    if kind != "id":
                        gh = apply_blocks(gh, blk, inverse=True)
                    per[f"{qname}_{sn}"] = metrics(g, gh)
            gout[name] = per
        res["grads"] = gout
        del model
        torch.cuda.empty_cache()

    OUT.write_text(json.dumps(res, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
