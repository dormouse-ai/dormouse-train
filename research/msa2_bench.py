#!/usr/bin/env python3
"""MSA2-lite vs dense GQA fwd/bwd benchmark (bf16, d_model 768).

    flock /tmp/opencode/gpu_opt.lock bash -c \\
      'PYTHONPATH=src:../core/src:../dormouse-kernels/src .venv/bin/python \\
       research/msa2_bench.py --out research/EXP-MSA2-bench-fwdbwd.json'

Reports eval no-grad forward, training forward, backward, and total (fwd+bwd)
separately for each sequence length. FLOPs use the same per-token convention as
`research/msa2_screen.py:_layer_flops` (forward only).
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

import torch

from dormouse_train.model.gqa import GQA
from dormouse_train.model.msa2 import MSA2Attention


def _layer_flops(d_model: int, seq: int, top_k: int) -> dict[str, float]:
    """Per-token forward FLOPs/token for one layer (2*M*N*K convention)."""
    hq = d_model // 256
    dh, dv = 256, 192
    hi, di, block, pool = 8, 64, 64, 4
    gqa_proj = 2 * (d_model * d_model * 2 + 2 * d_model * 128)
    gqa_attn = 4 * 12 * 64 * seq
    msa_proj = 2 * (
        d_model * d_model + d_model * dh + hq * dv * d_model + d_model * hi * di + d_model * di
    )
    t = min(top_k * block, seq)
    msa_main = 2 * hq * dh * t + 2 * hq * dv * t
    msa_index = 2 * hi * di * (seq // pool)
    return {
        "gqa_proj": float(gqa_proj),
        "gqa_attn": float(gqa_attn),
        "gqa_total": float(gqa_proj + gqa_attn),
        "msa_proj": float(msa_proj),
        "msa_main": float(msa_main),
        "msa_index": float(msa_index),
        "msa_total": float(msa_proj + msa_main + msa_index),
    }


def _eval_fwd_ms(module: Any, x: torch.Tensor, warm: int, reps: int) -> float:
    with torch.no_grad():
        for _ in range(warm):
            module(x)
        torch.cuda.synchronize()
        times: list[float] = []
        for _ in range(reps):
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            module(x)
            e.record()
            torch.cuda.synchronize()
            times.append(s.elapsed_time(e))
    return statistics.median(times)


def _train_ms(module: Any, x: torch.Tensor, warm: int, reps: int) -> tuple[float, float]:
    fwd: list[float] = []
    bwd: list[float] = []
    for i in range(warm + reps):
        x.grad = None
        module.zero_grad(set_to_none=True)
        s = torch.cuda.Event(enable_timing=True)
        ef = torch.cuda.Event(enable_timing=True)
        sb = torch.cuda.Event(enable_timing=True)
        eb = torch.cuda.Event(enable_timing=True)
        s.record()
        y = module(x)
        ef.record()
        loss = y.float().pow(2).mean()
        sb.record()
        loss.backward()
        eb.record()
        torch.cuda.synchronize()
        if i >= warm:
            fwd.append(s.elapsed_time(ef))
            bwd.append(sb.elapsed_time(eb))
    return statistics.median(fwd), statistics.median(bwd)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seqs", default="2048,8192,32768")
    parser.add_argument("--top-k", type=int, default=16)
    parser.add_argument("--reps", default="10,3,1")
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    seqs = [int(v) for v in args.seqs.split(",") if v.strip()]
    reps_list = [int(v) for v in args.reps.split(",") if v.strip()]
    if len(reps_list) != len(seqs):
        raise SystemExit("--reps must match --seqs length")
    device = torch.device("cuda")
    d_model = 768
    max_seq = max(seqs)
    torch.manual_seed(0)
    gqa = GQA(d_model, 12, 2, 64, max_seq=max_seq, rope=True, write_std=0.02)
    msa = MSA2Attention(
        d_model,
        head_dim=256,
        d_rope=64,
        dv=192,
        n_index_heads=8,
        d_index=64,
        block_size=64,
        top_k=args.top_k,
        pool_window=4,
        max_seq=max_seq,
        kl_coeff=0.0,
    )
    gqa = gqa.to(device=device, dtype=torch.bfloat16)
    msa = msa.to(device=device, dtype=torch.bfloat16)
    rows: list[dict[str, Any]] = []
    for seq, reps in zip(seqs, reps_list, strict=True):
        warm = 1 if seq >= 32768 else 2
        x = torch.randn(1, seq, d_model, device=device, dtype=torch.bfloat16, requires_grad=True)
        gqa.eval()
        msa.eval()
        gqa_eval = _eval_fwd_ms(gqa, x, warm, reps)
        msa_eval = _eval_fwd_ms(msa, x, warm, reps)
        gqa.train()
        msa.train()
        gqa_fwd, gqa_bwd = _train_ms(gqa, x, warm, reps)
        msa_fwd, msa_bwd = _train_ms(msa, x, warm, reps)
        gqa_total = gqa_fwd + gqa_bwd
        msa_total = msa_fwd + msa_bwd
        rows.append(
            {
                "seq": seq,
                "reps": reps,
                "gqa_fwd_ms": round(gqa_eval, 3),
                "msa2_fwd_ms": round(msa_eval, 3),
                "fwd_speedup": round(gqa_eval / max(msa_eval, 1e-9), 2),
                "gqa_train_fwd_ms": round(gqa_fwd, 3),
                "gqa_bwd_ms": round(gqa_bwd, 3),
                "gqa_total_ms": round(gqa_total, 3),
                "msa2_train_fwd_ms": round(msa_fwd, 3),
                "msa2_bwd_ms": round(msa_bwd, 3),
                "msa2_total_ms": round(msa_total, 3),
                "train_fwd_speedup": round(gqa_fwd / max(msa_fwd, 1e-9), 2),
                "bwd_speedup": round(gqa_bwd / max(msa_bwd, 1e-9), 2),
                "total_speedup": round(gqa_total / max(msa_total, 1e-9), 2),
                "flops": _layer_flops(d_model, seq, args.top_k),
            }
        )
        del x
        torch.cuda.empty_cache()
    out = {"kind": "bench_fwdbwd", "top_k": args.top_k, "rows": rows}
    text = json.dumps(out, indent=1)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print("BENCH " + text, flush=True)


if __name__ == "__main__":
    main()
