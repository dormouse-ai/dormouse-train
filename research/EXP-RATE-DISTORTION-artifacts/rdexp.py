"""CPU rate-distortion harness for the 650M AttnRes checkpoint (engine: wt-phase0-snap)."""

from __future__ import annotations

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
    """Emulate the engine's per-row E2M1 + e4m3 scale quantise/dequantise in fp32."""
    xf = x.reshape(-1, x.shape[-1]).float()
    amax = xf.abs().amax(dim=1)
    step = (amax / 6.0).clamp_min(1e-8).clamp_max(448.0)
    sf = step.to(torch.float8_e4m3fn).to(torch.float32).clamp_min(FLOOR)
    q = xf / sf.unsqueeze(1)
    idx = torch.bucketize(
        q.abs(), torch.tensor(BOUNDS, dtype=torch.float32, device=x.device)
    )
    levels = torch.tensor(E2M1_LEVELS, dtype=torch.float32, device=x.device)
    mag = levels[idx]
    out = torch.sign(xf) * mag * sf.unsqueeze(1)
    return out.reshape(x.shape)


class EmuTernaryLinear(nn.Linear):
    """NativeTernaryLinear whose forward emulates the CUDA nvfp4 lowbit path."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from dormouse_train.model import quant

        w = self.weight
        k = x.shape[-1]
        n = w.shape[0]
        ok = (
            self.bias is None
            and k % 16 == 0
            and n % 16 == 0
            and not (n < 128 and n % 64)
            and k % 64 == 0
            and x.is_floating_point()
        )
        if not ok:
            return nn.functional.linear(x, self._read_weight(x), None if self.bias is None else self.bias)
        code = quant.ternary_codes(w).float()
        ws = self.scale.float().clamp_min(FLOOR).to(torch.float8_e4m3fn).to(torch.float32)
        xd = fp4_dequant(x)
        out = torch.matmul(xd, (code * ws).t())
        return out.to(x.dtype)

    def _read_weight(self, x: torch.Tensor) -> torch.Tensor:
        from dormouse_train.model import quant

        code = quant.ternary_codes(self.weight).to(torch.float32)
        w = self.scale.float().reshape(-1, 1) * code
        return w.to(x.dtype)


def load_model(emu: bool = True):
    from dormouse_train.config_load import load_config
    from dormouse_train.data.bin import TokenBin
    from dormouse_train.model.model import DormouseModel

    cfg = load_config(CONFIG)
    model = DormouseModel(cfg.model)
    ck = torch.load(CKPT, map_location="cpu", weights_only=True)
    model.load_state_dict(ck["model"])
    del ck
    model.eval()
    if emu:
        from dormouse_train.model.quant import NativeTernaryLinear

        for module in model.modules():
            if isinstance(module, NativeTernaryLinear):
                module.__class__ = EmuTernaryLinear
    tb = TokenBin(cfg.data.heldout, cfg.data.dtype)
    return cfg, model, tb


def eval_bpb(model, tb, cfg, batches: int = 16) -> tuple[float, float]:
    from dormouse_train.eval.bpb import heldout_bytes_per_token, bpb

    bp = heldout_bytes_per_token(cfg.data.heldout, cfg.train.bytes_per_token)
    tot = 0.0
    seen = 0
    with torch.no_grad():
        for i in range(batches):
            x, y = tb.eval_batch(i, cfg.train.batch, cfg.model.seq_len)
            loss = float(model.loss(x, y))
            tot += loss * x.numel()
            seen += x.numel()
    loss = tot / seen
    return loss, bpb(loss, bp)


if __name__ == "__main__":
    import sys

    emu = len(sys.argv) < 2 or sys.argv[1] != "dense"
    batches = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    t0 = time.time()
    cfg, model, tb = load_model(emu=emu)
    print(f"loaded emu={emu} in {time.time()-t0:.1f}s", flush=True)
    t1 = time.time()
    loss, b = eval_bpb(model, tb, cfg, batches)
    print(f"emu={emu} batches={batches} loss={loss:.6f} bpb={b:.6f} time={time.time()-t1:.1f}s")
