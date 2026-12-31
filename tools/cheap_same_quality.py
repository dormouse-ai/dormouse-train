"""Quality-vs-cost frontier: fake-quant export variants of one checkpoint, scored
on the trainer's gate_base held-out protocol (TokenBin base heldout,
eval.bpb.heldout_loss, autocast off), CPU only.

Variants act on the BLOCK Linear weights only (attn + mlp projections, blocks
0-11). Embed.a/b, norms, biases and conv weights are never touched. `native`
is the untouched ternary_native forward (scale * ternary_codes(shadow)).
Every other variant bypasses the ternary read (NativeTernaryLinear -> plain
nn.Linear holding the fake-quantised EFFECTIVE weight scale*code, or the
plain weight for block 0), so int8/int4/bf16 rows measure post-hoc export
requantisation of the shipped function. The bf16 shadow itself is NOT a
function (measured loss 41.8 vs native 2.62, cheap-shadow-diag row): STE
shadows are not exportable dense weights, which is the QAT-world fact this
script exists to price.

    uv run --no-sync python tools/cheap_same_quality.py --batches 8 --threads 12
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn

from dormouse_train.config_load import load_config
from dormouse_train.data.bin import TokenBin
from dormouse_train.eval.bpb import bpb, heldout_bytes_per_token, heldout_loss
from dormouse_train.model.bits import buckets_of, file_size_mb
from dormouse_train.model.model import DormouseModel
from dormouse_train.model.quant import NativeTernaryLinear, ternary_codes

ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / "runs/sft_posttrain_full_r2/ckpt.pt"
CONFIG = ROOT / "configs/sft_posttrain_full.toml"
BASE_HELDOUT = "/mnt/e43497ab-0ff2-45b4-b45f-28de3339a53e/data-token-hard15/heldout.bin"


def q_bf16(w: torch.Tensor) -> tuple[torch.Tensor, int]:
    return w.to(torch.bfloat16).float(), 0


def q_int8_per_row(w: torch.Tensor) -> tuple[torch.Tensor, int]:
    scale = (w.abs().amax(dim=1, keepdim=True) / 127).clamp_min(1e-12)
    return (w / scale).round().clamp(-127, 127) * scale, w.shape[0] * 2  # fp16 scales


def _int4(w: torch.Tensor, group: int) -> tuple[torch.Tensor, int]:
    rows, cols = w.shape
    pad = (-cols) % group
    wp = torch.nn.functional.pad(w, (0, pad))
    g = wp.reshape(rows, -1, group)
    scale = (g.abs().amax(dim=2, keepdim=True) / 7).clamp_min(1e-12)
    q = (g / scale).round().clamp(-7, 7) * scale
    return q.reshape(rows, -1)[:, :cols], rows * (wp.shape[1] // group) * 2


def q_int4_g64(w: torch.Tensor) -> tuple[torch.Tensor, int]:
    return _int4(w, 64)


def q_int4_g128(w: torch.Tensor) -> tuple[torch.Tensor, int]:
    return _int4(w, 128)


def q_ternary_row(w: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Per-row absmean threshold, RMS-matched level (native scale rule, per row)."""
    thr = w.abs().mean(dim=1, keepdim=True).clamp_min(1e-12)
    t = (w / thr).round().clamp(-1, 1)
    rms_w = w.square().mean(dim=1, keepdim=True).sqrt()
    rms_t = t.square().mean(dim=1, keepdim=True).sqrt().clamp_min(1e-12)
    return t * (rms_w / rms_t), w.shape[0] * 2


VARIANTS = {
    "native": None,
    "bf16_eff": q_bf16,
    "int8_per_row": q_int8_per_row,
    "int4_g128": q_int4_g128,
    "int4_g64": q_int4_g64,
    "ternary_row": q_ternary_row,
}
BITS = {
    "bf16_eff": 16,
    "int8_per_row": 8,
    "int4_g128": 4,
    "int4_g64": 4,
    "int4_g64_hi": 4,
    "ternary_row": 2,
    "ternary_row_hi": 2,
}


def build(sd: dict, model_cfg) -> DormouseModel:
    model = DormouseModel(model_cfg)
    model.load_state_dict(sd)
    model.eval()
    return model


def block_linear_params(model: DormouseModel) -> tuple[int, int, int]:
    """(all block Linear weights, blocks>=1 subset, scale bytes at fp16/row)."""
    total = hi = rows = 0
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and name.startswith("blocks."):
            total += module.weight.numel()
            rows += module.weight.shape[0] if module.weight.dim() == 2 else 0
            if not name.startswith("blocks.0."):
                hi += module.weight.numel()
    return total, hi, rows


def apply_variant(model: DormouseModel, fn, hi_only: bool = False) -> dict:
    sig = err = 0.0
    q_params = scale_bytes = 0
    if fn is None:
        q_params, _, _ = block_linear_params(model)
        return {"q_params": q_params, "scale_bytes": 0, "sqnr_db": None}
    with torch.no_grad():
        for name, module in model.named_modules():
            if not (isinstance(module, nn.Linear) and name.startswith("blocks.")):
                continue
            if hi_only and name.startswith("blocks.0."):
                continue
            if module.weight.dim() != 2:
                continue
            if isinstance(module, NativeTernaryLinear):
                w = (module.scale.detach() * ternary_codes(module.weight.detach())).float()
            else:
                w = module.weight.data.float()
            q, sb = fn(w)
            sig += float(w.square().sum())
            err += float((w - q).square().sum())
            q_params += w.numel()
            scale_bytes += sb
            module.weight.data.copy_(q)
            if isinstance(module, NativeTernaryLinear):
                module.__class__ = nn.Linear
                delattr(module, "scale")
                module.__dict__.pop("_codes", None)
                module.__dict__.pop("_code_slots", None)
    import math

    return {
        "q_params": q_params,
        "scale_bytes": scale_bytes,
        "sqnr_db": round(10 * math.log10(sig / max(err, 1e-30)), 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", type=int, default=8)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    ap.add_argument("--out", type=Path, default=ROOT / "research/cheap-same-quality.jsonl")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)

    config = load_config(CONFIG)
    ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
    sd = ckpt["model"]
    total_params = sum(t.numel() for t in sd.values())
    print(
        f"ckpt step={ckpt['step']} params={total_params:,} device=cpu threads={args.threads}",
        flush=True,
    )

    tokens = TokenBin(Path(BASE_HELDOUT), config.data.dtype)
    bpt = heldout_bytes_per_token(Path(BASE_HELDOUT), float(config.train.bytes_per_token))
    print(f"gate heldout bytes_per_token={bpt}", flush=True)

    repo_mb = None
    with args.out.open("a") as fh:
        for name in args.variants:
            t0 = time.time()
            model = build(sd, config.model)
            if name == "native":
                _, hi, _ = block_linear_params(model)
                repo_mb = round(
                    file_size_mb(
                        buckets_of(model),
                        weight_bits=2,
                        factor_bits=config.model.factor_bits,
                        embed_bits=4,
                    ),
                    2,
                )
            base = name[:-3] if name.endswith("_hi") else name
            info = apply_variant(model, VARIANTS[base], hi_only=name.endswith("_hi"))
            loss = heldout_loss(
                model,
                tokens,
                batches=args.batches,
                batch=args.batch,
                seq_len=config.model.seq_len,
                seed=config.train.seed,
                device="cpu",
            )
            wall = round(time.time() - t0, 1)
            q = info["q_params"]
            if name == "native":
                _, hi, _ = block_linear_params(model)
                export_b = hi * 2 // 8 + (total_params - hi) * 2
            else:
                export_b = q * BITS[name] // 8 + info["scale_bytes"] + (total_params - q) * 2
            row = {
                "variant": name,
                "loss": round(loss, 6),
                "bpb": round(bpb(loss, bpt), 6),
                "batches": args.batches,
                "batch": args.batch,
                "seq_len": config.model.seq_len,
                "wall_s": wall,
                "device": "cpu",
                "threads": args.threads,
                "q_params": q,
                "export_mb_arith": round(export_b / 1e6, 2),
                "repo_policy_mb": repo_mb if name == "native" else None,
                "sqnr_db": info["sqnr_db"],
            }
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            print(json.dumps(row), flush=True)
            del model


if __name__ == "__main__":
    main()
