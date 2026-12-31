#!/usr/bin/env python3
"""Profile MSA2-lite train-step pieces vs dense GQA (2048/8192).

Standalone layer: eval fwd, train fwd+bwd, per-stage forward events, isolated
forward/backward pieces, checkpoint overhead. Full 12L KDAMixModel eager step
(no CUDA graph, no optimizer) for control vs gqa_msa2 at kl=0.1/0.

Run against the frozen snapshot under the shared GPU lock:

  flock -w 14400 /tmp/opencode/gpu_opt.lock bash -c \
    'PYTHONPATH=/tmp/opencode/msa2_opt/snap_src:../core/src:../dormouse-kernels/src \
     .venv/bin/python research/msa2_profile.py --out /tmp/opencode/msa2_opt/profile.json'
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kda_mix_screen as km

from dormouse_train.model import lowbit_mm, quant
from dormouse_train.model.msa2 import (
    MSA2Attention,
    _CatLinearFn,
    _IndexNormPoolFn,
    _rms_norm,
    _rotate_inplace,
)


def _median(xs: list[float]) -> float:
    return round(statistics.median(xs), 4) if xs else 0.0


def _ev(reps: int, fn: Any) -> float:
    torch.cuda.synchronize()
    ts: list[float] = []
    for _ in range(reps):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        out = fn()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
        del out
    return _median(ts)


def _kl(
    attn: MSA2Attention,
    q_i: torch.Tensor,
    k_pool: torch.Tensor,
    win: torch.Tensor,
    selected: torch.Tensor,
) -> torch.Tensor:
    if hasattr(attn, "_kl_loss_fused") and attn._kl_fast_ok(q_i, k_pool, win, selected):
        return attn._kl_loss_fused(q_i, k_pool, win, selected)
    return attn._kl_loss_fast(q_i, k_pool, win.detach(), selected)


def _make_attn(seq: int, top_k: int, kl_coeff: float, quantized: bool) -> MSA2Attention:
    torch.manual_seed(0)
    attn = MSA2Attention(
        768,
        head_dim=256,
        d_rope=64,
        dv=192,
        n_index_heads=8,
        d_index=64,
        block_size=64,
        top_k=top_k,
        pool_window=4,
        max_seq=max(seq, 2048),
        kl_coeff=kl_coeff,
        layer_index=2,
    )
    if quantized:
        quant.native_ternarize(attn)
    return attn.cuda().to(torch.bfloat16)


def _zero(module: torch.nn.Module) -> None:
    module.zero_grad(set_to_none=True)


def _fwb_split(module: torch.nn.Module, build: Any, reps: int) -> dict[str, float]:
    """`build()` returns a scalar loss with its graph; time fwd and bwd separately."""
    for _ in range(1):
        _zero(module)
        loss = build()
        loss.backward()
        del loss
    torch.cuda.synchronize()
    fw: list[float] = []
    bw: list[float] = []
    for _ in range(reps):
        _zero(module)
        torch.cuda.synchronize()
        s = torch.cuda.Event(enable_timing=True)
        m = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        loss = build()
        m.record()
        loss.backward()
        e.record()
        torch.cuda.synchronize()
        fw.append(s.elapsed_time(m))
        bw.append(m.elapsed_time(e))
        del loss
    return {
        "fwd_ms": _median(fw),
        "bwd_ms": _median(bw),
        "total_ms": round(_median(fw) + _median(bw), 4),
    }


def _layer_benchmark(seq: int, top_k: int, kl: float, quantized: bool, reps: int) -> dict[str, Any]:
    attn = _make_attn(seq, top_k, kl, quantized)
    x0 = torch.randn(1, seq, 768, device="cuda", dtype=torch.bfloat16)
    out: dict[str, Any] = {
        "seq": seq,
        "top_k": top_k,
        "kl_coeff": kl,
        "quantized": quantized,
    }
    attn.eval()
    out["eval_fwd_ms"] = _ev(reps, lambda: attn(x0))
    attn.train()

    def build_main() -> torch.Tensor:
        x = x0.detach().clone().requires_grad_(True)
        y = attn(x)
        loss = y.float().pow(2).mean()
        if attn.last_aux is not None:
            loss = loss + 0.1 * attn.last_aux[0]
        return loss

    out["train_fwb"] = _fwb_split(attn, build_main, reps)

    from torch.utils.checkpoint import checkpoint

    def build_ckpt() -> torch.Tensor:
        x = x0.detach().clone().requires_grad_(True)
        y = checkpoint(attn, x, use_reentrant=False)
        loss = y.float().pow(2).mean()
        if attn.last_aux is not None:
            loss = loss + 0.1 * attn.last_aux[0]
        return loss

    out["train_fwb_ckpt"] = _fwb_split(attn, build_ckpt, reps)

    # per-stage forward events on the exact _forward_fast KL path
    _zero(attn)
    x = x0.detach().clone().requires_grad_(True)
    hq = attn.n_heads
    evs = [torch.cuda.Event(enable_timing=True) for _ in range(7)]
    torch.cuda.synchronize()
    evs[0].record()
    if type(attn.q_proj) is torch.nn.Linear and type(attn.c_proj) is torch.nn.Linear:
        wcat = attn._cat_weight("main", attn.q_proj, attn.c_proj)
        qc = _CatLinearFn.apply(x, attn.q_proj.weight, attn.c_proj.weight, wcat)
        qc = qc.view(1, seq, hq + 1, attn.head_dim)
    else:
        q = attn.q_proj(x).view(1, seq, hq, attn.head_dim)
        c = attn.c_proj(x).view(1, seq, 1, attn.head_dim)
        qc = torch.cat((q, c), dim=2)
    cos, sin = attn._tables("main", qc.dtype, qc.device)
    qc = _rotate_inplace(qc, cos, sin, seq, hq + 1)
    evs[1].record()
    idx_in = attn._index_input(x)
    if hasattr(attn, "_idx_fast_ok") and attn._idx_fast_ok(idx_in):
        q_i, k_pool = attn._pooled_index_keys_fused(idx_in)
    else:
        q_i, k_pool = attn._pooled_index_keys(idx_in)
    evs[2].record()
    scores = attn._block_scores_fast(q_i.detach(), k_pool.detach(), causal=True)
    selected = torch.topk(scores, attn.top_k, dim=-1).indices
    evs[3].record()
    s_out, win = attn._sparse_main(qc, selected, write_win=True)
    evs[4].record()
    _y = attn.o_proj(s_out)
    evs[5].record()
    kl_t = _kl(attn, q_i, k_pool, win, selected)
    evs[6].record()
    torch.cuda.synchronize()
    names = ["proj_main", "indexer_fwd", "scores_topk", "sparse_fwd_win", "o_proj", "kl_fwd"]
    out["stages_fwd_ms"] = {
        names[i]: round(evs[i].elapsed_time(evs[i + 1]), 4) for i in range(len(names))
    }
    out["kl_value"] = float(kl_t.detach())

    # isolated pieces (fwd+bwd split)
    def build_kl() -> torch.Tensor:
        qv = q_i.detach().clone().requires_grad_(True)
        kv = k_pool.detach().clone().requires_grad_(True)
        return _kl(attn, qv, kv, win.detach(), selected)

    out["kl_only"] = _fwb_split(attn, build_kl, reps)

    idx_in = attn._index_input(x0).detach().clone()

    def build_idx() -> torch.Tensor:
        if hasattr(attn, "_idx_fast_ok") and attn._idx_fast_ok(idx_in):
            xin = idx_in.detach().clone()
            xi = _rms_norm(xin)
            qr = attn.q_i_proj(xi).view(1, seq, attn.n_index_heads, attn.d_index)
            kr = attn.k_i_proj(xi)
            cos_i, sin_i = attn._tables("idx", qr.dtype, qr.device)
            qi, kp = _IndexNormPoolFn.apply(
                qr,
                kr,
                cos_i,
                sin_i,
                attn.pool_w,
                attn.index_scale,
                seq,
                attn.n_index_heads,
                attn.pool_window,
            )
        else:
            xin = idx_in.clone().requires_grad_(True)
            qi, kp = attn._pooled_index_keys(xin)
        return qi.float().pow(2).sum() + kp.float().pow(2).sum()

    out["indexer_only"] = _fwb_split(attn, build_idx, reps)

    def build_proj() -> torch.Tensor:
        xin = x0.detach().clone().requires_grad_(True)
        q = attn.q_proj(xin).view(1, seq, hq, attn.head_dim)
        c = attn.c_proj(xin).view(1, seq, 1, attn.head_dim)
        qc2 = torch.cat((q, c), dim=2)
        cos2, sin2 = attn._tables("main", qc2.dtype, qc2.device)
        qc2 = _rotate_inplace(qc2, cos2, sin2, seq, hq + 1)
        return qc2.float().pow(2).mean()

    out["proj_only"] = _fwb_split(attn, build_proj, reps)

    def build_sparse(win_flag: bool) -> Any:
        def _b() -> torch.Tensor:
            xin = x0.detach().clone().requires_grad_(True)
            q = attn.q_proj(xin).view(1, seq, hq, attn.head_dim)
            c = attn.c_proj(xin).view(1, seq, 1, attn.head_dim)
            qc2 = torch.cat((q, c), dim=2)
            cos2, sin2 = attn._tables("main", qc2.dtype, qc2.device)
            qc2 = _rotate_inplace(qc2, cos2, sin2, seq, hq + 1)
            o2 = attn._sparse_main(qc2, selected, write_win=win_flag)
            o = o2[0]
            return o.float().pow(2).mean()

        return _b

    out["sparse_nowin_proj"] = _fwb_split(attn, build_sparse(False), reps)
    out["sparse_win_proj"] = _fwb_split(attn, build_sparse(True), reps)

    torch.cuda.empty_cache()
    return out


def _model_step(arm: str, seq: int, kl: float, reps: int, unckpt: str = "") -> dict[str, Any]:
    km.SCREEN_OPTS.update(
        arm=arm,
        layers=km.ARM_LAYERS[arm],
        top_k=16,
        kl_coeff=kl,
        unckpt_attn=unckpt,
    )
    lowbit_mm.set_mode("nvfp4")
    lowbit_mm.set_backward("off")
    lowbit_mm.set_stats(True)
    quant.set_width(2)
    from dormouse_train.model.quant import set_code_cache

    set_code_cache(False)
    cfg = km.make_config(arm, 0, 4000, seq, 16, "/tmp/opencode/msa2_opt/runs/prof")
    torch.manual_seed(0)
    model = km.KDAMixModel(
        cfg.model, grad_checkpoint=True, init_seed=0, paired_init=cfg.train.paired_init
    ).cuda()
    model = model.to(torch.bfloat16)
    model.train()
    x = torch.randint(0, 32000, (1, seq), device="cuda")
    y = torch.randint(0, 32000, (1, seq), device="cuda")
    torch.cuda.reset_peak_memory_stats()

    def build() -> torch.Tensor:
        return model.loss(x, y)

    res = _fwb_split(model, build, reps)
    peak = torch.cuda.max_memory_allocated() / (1024**3)
    torch.cuda.empty_cache()
    return {
        "arm": arm,
        "seq": seq,
        "kl_coeff": kl,
        **res,
        "peak_gib": round(peak, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/opencode/msa2_opt/profile.json")
    ap.add_argument("--skip-model", action="store_true")
    ap.add_argument("--unckpt", default="")
    args = ap.parse_args()
    result: dict[str, Any] = {"layers": [], "models": []}
    lowbit_mm.set_mode("nvfp4")
    lowbit_mm.set_backward("off")
    lowbit_mm.set_stats(True)
    quant.set_width(2)
    from dormouse_train.model.quant import set_code_cache

    set_code_cache(False)
    for seq, reps in ((2048, 10), (8192, 3)):
        for top_k in (16, 8):
            for q in (False, True):
                row = _layer_benchmark(seq, top_k, 0.1, q, reps)
                result["layers"].append(row)
                print("LAYER " + json.dumps(row), flush=True)
                row0 = _layer_benchmark(seq, top_k, 0.0, q, reps)
                result["layers"].append(row0)
                print("LAYER " + json.dumps(row0), flush=True)
    if not args.skip_model:
        for seq, reps in ((2048, 3), (8192, 2)):
            for arm, kl in (("control", 0.0), ("gqa_msa2", 0.1), ("gqa_msa2", 0.0)):
                row = _model_step(arm, seq, kl, reps, args.unckpt)
                result["models"].append(row)
                print("MODEL " + json.dumps(row), flush=True)
    Path(args.out).write_text(json.dumps(result, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
