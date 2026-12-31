"""Rate-distortion harness for the 650M AttnRes checkpoint on CPU (snapshot engine).

Loads the snapshot engine via PYTHONPATH, swaps quantised linears to RDLinear with cached
effective weights, and evaluates variants on the agentic-special heldout (16 x 2048 tokens).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch
from torch import nn

CKPT = Path("/home/sehaxe/dormouse2/wt-phase0-snap/runs/lr2e5/attnres_2e5n/ckpt.pt")
CONFIG = Path("/home/sehaxe/dormouse2/wt-phase0-snap/configs/lr2e5/attnres_2e5n.toml")

E2M1_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
BOUNDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
FLOOR = 0.001953125


def fp4_dequant(x: torch.Tensor) -> torch.Tensor:
    """Emulate CUDA per-row E2M1 + e4m3-scale activation quantise/dequantise."""
    xf = x.reshape(-1, x.shape[-1]).float()
    amax = xf.abs().amax(dim=1)
    step = (amax / 6.0).clamp_min(1e-8).clamp_max(448.0)
    sf = step.to(torch.float8_e4m3fn).to(torch.float32).clamp_min(FLOOR)
    q = xf / sf.unsqueeze(1)
    idx = torch.bucketize(q.abs(), torch.tensor(BOUNDS, dtype=torch.float32, device=x.device))
    levels = torch.tensor(E2M1_LEVELS, dtype=torch.float32, device=x.device)
    out = torch.sign(xf) * levels[idx] * sf.unsqueeze(1)
    return out.reshape(x.shape)


class RDLinear(nn.Linear):
    """Quantised linear with a cached effective weight matrix (bf16)."""

    kind: str
    emu_act: bool
    weff: torch.Tensor

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.emu_act:
            xd = fp4_dequant(x)
            return torch.matmul(xd, self.weff.t()).to(x.dtype)
        w = self.weff if self.weff.dtype == x.dtype else self.weff.to(x.dtype)
        return nn.functional.linear(x, w, self.bias)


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


class Runner:
    def __init__(self) -> None:
        from dormouse_train.config_load import load_config
        from dormouse_train.data.bin import TokenBin
        from dormouse_train.model.lowbit import NativeInt4Linear
        from dormouse_train.model.model import DormouseModel
        from dormouse_train.model.quant import NativeTernaryLinear

        self.cfg = load_config(CONFIG)
        model = DormouseModel(self.cfg.model)
        ck = torch.load(CKPT, map_location="cpu", weights_only=True)
        model.load_state_dict(ck["model"])
        del ck
        model.eval()
        self.model = model
        self.tb = TokenBin(self.cfg.data.heldout, self.cfg.data.dtype)
        self.ternary: dict[str, RDLinear] = {}
        self.int4: dict[str, RDLinear] = {}
        for name, mod in model.named_modules():
            if isinstance(mod, NativeTernaryLinear):
                mod.__class__ = RDLinear
                mod.kind = "ternary"
                mod.emu_act = _eligible_ternary(mod)
                mod.weight = mod.weight  # keep Parameter
                mod._base_weight = mod.weight.detach().clone()
                self.ternary[name] = mod
            elif isinstance(mod, NativeInt4Linear):
                mod.__class__ = RDLinear
                mod.kind = "int4"
                mod.emu_act = False
                mod._base_weight = mod.weight.detach().clone()
                self.int4[name] = mod
        self.refresh_all()
        self.base_weff = {
            name: mod.weff.detach().clone()
            for name, mod in [*self.ternary.items(), *self.int4.items()]
        }

    # ---- effective weight computation (mirrors snapshot engine's forward) ----
    def _weff_of(self, mod: RDLinear) -> torch.Tensor:
        from dormouse_train.model import lowbit, quant

        if mod.kind == "ternary":
            code = quant.ternary_codes(mod.weight)
            if mod.emu_act:
                ws = (
                    mod.scale.float()
                    .clamp_min(FLOOR)
                    .to(torch.float8_e4m3fn)
                    .to(torch.float32)
                )
                return (code.float() * ws).to(torch.float32)
            return (mod.scale * code).float()
        return lowbit.int4_quantized(mod.weight, mod.levels).float()

    def refresh_all(self) -> None:
        with torch.no_grad():
            for mod in [*self.ternary.values(), *self.int4.values()]:
                mod.weff = self._weff_of(mod)

    # ---- variant setup ----
    def restore_shadows(self) -> None:
        for mod in [*self.ternary.values(), *self.int4.values()]:
            mod.weight.data.copy_(mod._base_weight)

    def restore_base_weff(self) -> None:
        for name, mod in [*self.ternary.items(), *self.int4.items()]:
            mod.weff = self.base_weff[name].clone()

    def apply_shadow(self, fn) -> None:
        """fn(name, base_weight_bf16) -> quantised shadow bf16."""
        self.restore_shadows()
        for name, mod in self.ternary.items():
            mod.weight.data.copy_(fn(name, mod._base_weight))
        self.refresh_all()

    def apply_effective(self, fn) -> None:
        """fn(name, base_weff_bf16) -> quantised effective weight bf16."""
        self.restore_base_weff()
        for name, mod in self.ternary.items():
            mod.weff = fn(name, self.base_weff[name])

    # ---- evaluation ----
    def eval_bpb(self, batches: int = 16) -> tuple[float, float]:
        from dormouse_train.eval.bpb import bpb, heldout_bytes_per_token

        bp = heldout_bytes_per_token(self.cfg.data.heldout, self.cfg.train.bytes_per_token)
        tot = 0.0
        seen = 0
        with torch.no_grad():
            for i in range(batches):
                x, y = self.tb.eval_batch(i, self.cfg.train.batch, self.cfg.model.seq_len)
                loss = float(self.model.loss(x, y))
                tot += loss * x.numel()
                seen += x.numel()
        loss = tot / seen
        return loss, bpb(loss, bp)


# ---------------- quantisers on a weight matrix ----------------
def _group_rows(w: torch.Tensor, group: int):
    """Return float32 blocks (G, group) over the last dim (in_features)."""
    wf = w.float()
    if group == 0:  # per tensor
        return wf.reshape(1, -1), wf.shape
    if group == -1:  # per row (output channel)
        return wf.reshape(wf.shape[0], -1), wf.shape
    cols = wf.shape[-1]
    rows = wf.shape[0]
    return wf.reshape(rows, cols // group, group).reshape(-1, group), wf.shape


def _ungroup(g: torch.Tensor, shape) -> torch.Tensor:
    return g.reshape(shape)


def q_ternary_absmean(w: torch.Tensor, group: int) -> torch.Tensor:
    g, shape = _group_rows(w, group)
    s = g.abs().mean(dim=1, keepdim=True).clamp_min(1e-8)
    q = (g / s).round().clamp(-1, 1) * s
    return _ungroup(q, shape)


def q_ternary_opt(w: torch.Tensor, group: int) -> torch.Tensor:
    g, shape = _group_rows(w, group)
    sigma = g.square().mean(dim=1, keepdim=True).sqrt().clamp_min(1e-8)
    t = 0.612 * sigma
    s = 1.2247 * sigma
    q = torch.where(g > t, s, torch.where(g < -t, -s, torch.zeros_like(g)))
    return _ungroup(q, shape)


def q_binary_absmean(w: torch.Tensor, group: int) -> torch.Tensor:
    g, shape = _group_rows(w, group)
    s = g.abs().mean(dim=1, keepdim=True).clamp_min(1e-8)
    sign = torch.where(g >= 0, torch.ones_like(g), -torch.ones_like(g))
    return _ungroup(sign * s, shape)


def q_int4_absmax(w: torch.Tensor, group: int) -> torch.Tensor:
    g, shape = _group_rows(w, group)
    amax = g.abs().amax(dim=1, keepdim=True).clamp_min(1e-8)
    step = amax / 7.0
    q = (g / step).round().clamp(-7, 7) * step
    return _ungroup(q, shape)


def q_int2_sym_absmax(w: torch.Tensor, group: int) -> torch.Tensor:
    g, shape = _group_rows(w, group)
    amax = g.abs().amax(dim=1, keepdim=True).clamp_min(1e-8)
    q = (g / amax).round().clamp(-1, 1) * amax
    return _ungroup(q, shape)


def _level4_const() -> float:
    """Optimal step/ sigma for 4-level symmetric offset grid {+-0.5, +-1.5}*d."""
    # grid search precomputed at import
    return _L4


def _compute_l4() -> float:
    x = torch.linspace(-6, 6, 40001)
    pdf = torch.exp(-0.5 * x * x)
    best_a, best_mse = 1.0, 1e9
    for a in torch.linspace(0.4, 4.0, 181):
        a = float(a)
        d = a
        # levels +-0.5d, +-1.5d ; nearest: |x|<d -> 0.5d else 1.5d, clip 1.5d
        mag = torch.where(x.abs() < d, 0.5 * d, 1.5 * d)
        q = torch.sign(x) * mag
        mse = float(((x - q) ** 2 * pdf).sum() / pdf.sum())
        if mse < best_mse:
            best_mse, best_a = mse, a
    return best_a


L4 = 0.0


def q_int2_level4(w: torch.Tensor, group: int) -> torch.Tensor:
    global L4
    if L4 == 0.0:
        L4 = _compute_l4()
    g, shape = _group_rows(w, group)
    sigma = g.square().mean(dim=1, keepdim=True).sqrt().clamp_min(1e-8)
    d = L4 * sigma
    mag = torch.where(g.abs() < d, 0.5 * d, 1.5 * d)
    q = torch.where(g >= 0, mag, -mag)
    return _ungroup(q, shape)


# ---------------- VQ on tiles ----------------
def _tiles(w: torch.Tensor, tile: str) -> torch.Tensor:
    """[N, T] float32 tiles. tile in {'1x8','4x4'}."""
    wf = w.float()
    if tile == "1x8":
        r, c = wf.shape
        assert c % 8 == 0
        return wf.reshape(r, c // 8, 8).reshape(-1, 8)
    if tile == "4x4":
        r, c = wf.shape
        assert r % 4 == 0 and c % 4 == 0
        return wf.reshape(r // 4, 4, c // 4, 4).permute(0, 2, 1, 3).reshape(-1, 16)
    raise ValueError(tile)


def _untiles(t: torch.Tensor, shape, tile: str) -> torch.Tensor:
    r, c = shape
    if tile == "1x8":
        return t.reshape(r, c // 8, 8).reshape(r, c)
    return t.reshape(r // 4, c // 4, 4, 4).permute(0, 2, 1, 3).reshape(r, c)


def kmeans(data: torch.Tensor, centers: int, iters: int = 12, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    n, t = data.shape
    if centers >= n:
        return data[:centers].clone()
    idx = torch.randperm(n, generator=g)[:centers]
    c = data[idx].clone()
    c2 = c.square().sum(dim=1)
    for _ in range(iters):
        assign = torch.empty(n, dtype=torch.long)
        for s in range(0, n, 16384):
            chunk = data[s : s + 16384]
            dist = chunk.square().sum(dim=1, keepdim=True) + c2.unsqueeze(0) - 2 * chunk @ c.t()
            assign[s : s + 16384] = dist.argmin(dim=1)
        counts = torch.bincount(assign, minlength=centers).float()
        new = torch.zeros_like(c)
        new.index_add_(0, assign, data)
        nonempty = counts > 0
        new[nonempty] /= counts[nonempty].unsqueeze(1)
        if not bool(nonempty.all()):
            rnd = torch.randint(0, n, (int((~nonempty).sum()),), generator=g)
            new[~nonempty] = data[rnd]
        c = new
        c2 = c.square().sum(dim=1)
    return c


def assign_tiles(t: torch.Tensor, centers: torch.Tensor, chunk: int = 32768) -> torch.Tensor:
    c2 = centers.square().sum(dim=1)
    out = torch.empty(t.shape[0], dtype=torch.long)
    for s in range(0, t.shape[0], chunk):
        ch = t[s : s + chunk]
        dist = (ch.square().sum(dim=1, keepdim=True) + c2.unsqueeze(0) - 2 * ch @ centers.t())
        out[s : s + chunk] = dist.argmin(dim=1)
    return out


def tile_norm(w: torch.Tensor, how: str) -> tuple[float, float]:
    if how == "rms":
        s = float(w.float().square().mean().sqrt().clamp_min(1e-8))
    elif how == "max":
        s = float(w.float().abs().max().clamp_min(1e-8))
    else:
        raise ValueError(how)
    return s, 1.0 / s


def sample_tiles(
    weights: dict[str, torch.Tensor],
    tile: str,
    per_matrix: int,
    seed: int = 0,
    norm: str = "rms",
) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    out = []
    for name, w in weights.items():
        r, c = w.shape
        if tile == "4x4" and (r % 4 or c % 4):
            continue
        s = tile_norm(w, norm)[0]
        wf = w.float() / s
        if tile == "4x4" and (r // 4) * (c // 4) * 16 < per_matrix:
            pass
        tt = _tiles(wf, tile)
        take = min(per_matrix, tt.shape[0])
        idx = torch.randperm(tt.shape[0], generator=g)[:take]
        out.append(tt[idx])
    return torch.cat(out, dim=0)
