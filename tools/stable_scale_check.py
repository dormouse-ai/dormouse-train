"""Stability-at-scale checks for research/STABLE-SCALE.md. CPU/meta only, no training.

Sections:
  init-variance  residual-stream RMS per block at init, real CPU tiny builds
                 (depth 12/24/48 at fixed width; width 256/512/768 at L=12)
  kda-state      KDA state RMS over carried chunks + decay half-life arithmetic
  moe-router     router gradient at experts=1/top-1 vs experts=8/top-2, capacity drops
  muon-route     route() verdict per parameter class of a tiny KDA block
  scale-init     ternary scale sign/range at init (the positivity question)
  accounting     meta-device parameter counts for the scale ladder + width sweep,
                 RoPE table bytes at train windows and at 4M, KDA alpha floors

Run:  .venv/bin/python tools/stable_scale_check.py            (everything, ~1-2 min CPU)
      .venv/bin/python tools/stable_scale_check.py --quick    (init-variance + kda only)
"""

from __future__ import annotations

import argparse
import math
import time

import torch

from dormouse_train.config import ModelConfig
from dormouse_train.model.kda import (
    GAMMA_WINDOW,
    KDA,
    backward_alpha_floor,
    representable_alpha_floor,
)
from dormouse_train.model.model import DormouseModel
from dormouse_train.model.moe import MoEFFN
from dormouse_train.optim.muon import route


def cfg(
    *,
    layers: int,
    d_model: int,
    d_ffn: int,
    vocab: int = 2048,
    seq_len: int = 2048,
    n_kv_heads: int = 1,
    head_dim: int = 64,
    weight_qat: str = "none",
    attn_pattern: tuple[str, ...] = (),
    c_lat: int = 0,
    moe_experts: int = 0,
    moe_topk: int = 2,
    moe_shared: int = 1,
    moe_dispatch: str = "eager",
    embed_rank: int = 0,
    hi_precision_blocks: int = 0,
) -> ModelConfig:
    return ModelConfig(
        layers=layers,
        d_model=d_model,
        n_heads=max(1, d_model // head_dim),
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        d_ffn=d_ffn,
        vocab=vocab,
        seq_len=seq_len,
        weight_qat=weight_qat,
        attn_pattern=attn_pattern,
        c_lat=c_lat,
        moe_experts=moe_experts,
        moe_topk=moe_topk,
        moe_shared=moe_shared,
        moe_dispatch=moe_dispatch,
        embed_rank=embed_rank,
        hi_precision_blocks=hi_precision_blocks,
    )


def rms(t: torch.Tensor) -> float:
    return float(t.float().square().mean().sqrt())


def init_variance_one(c: ModelConfig, *, seq: int = 64, seed: int = 0) -> dict[str, float | list[float]]:
    torch.manual_seed(seed)
    model = DormouseModel(c)
    model.eval()
    with torch.no_grad():
        ids = torch.randint(0, c.vocab, (1, seq))
        h = model.embed(ids)  # type: ignore[operator]
        emb = rms(h)
        block_rms: list[float] = []
        deltas: list[float] = []
        for block in model.blocks:
            nxt = block(h)
            deltas.append(rms(nxt - h))
            block_rms.append(rms(nxt))
            h = nxt
    del model
    return {"emb": emb, "blocks": block_rms, "deltas": deltas, "final": block_rms[-1],
            "delta_mean": sum(deltas) / len(deltas), "delta_last": deltas[-1]}


def section_init_variance(quick: bool) -> None:
    print("== init-variance: residual RMS per block at init (CPU, dense unless noted) ==")
    for layers in (12, 24, 48):
        got = init_variance_one(cfg(layers=layers, d_model=256, d_ffn=1024))
        assert isinstance(got["blocks"], list)
        print(f"L={layers} d=256 emb_rms={got['emb']:.4f} final_rms={got['final']:.4f} "
              f"final/emb={float(got['final']) / float(got['emb']):.3f} "
              f"delta_mean={got['delta_mean']:.4f} delta_last={got['delta_last']:.4f}")
        print("  block_rms:", " ".join(f"{v:.3f}" for v in got["blocks"]))
        print("  delta_rms:", " ".join(f"{v:.4f}" for v in got["deltas"]))  # type: ignore[arg-type]
    if quick:
        return
    for d in (512, 768):
        got = init_variance_one(cfg(layers=12, d_model=d, d_ffn=4 * d))
        print(f"L=12 d={d} emb_rms={got['emb']:.4f} final_rms={got['final']:.4f} "
              f"final/emb={float(got['final']) / float(got['emb']):.3f} "
              f"delta_mean={got['delta_mean']:.4f} delta_last={got['delta_last']:.4f}")
    got = init_variance_one(cfg(layers=12, d_model=256, d_ffn=1024, weight_qat="ternary_native"))
    print(f"L=12 d=256 TERNARY emb_rms={got['emb']:.4f} final_rms={got['final']:.4f} "
          f"final/emb={float(got['final']) / float(got['emb']):.3f} delta_mean={got['delta_mean']:.4f}")
    got = init_variance_one(cfg(layers=12, d_model=256, d_ffn=1024, attn_pattern=("kda", "kda", "gqa")))
    print(f"L=12 d=256 KDA-PATTERN emb_rms={got['emb']:.4f} final_rms={got['final']:.4f} "
          f"final/emb={float(got['final']) / float(got['emb']):.3f} delta_mean={got['delta_mean']:.4f}")



def section_kda_state() -> None:
    print("== kda-state: carried chunks, state RMS growth (CPU, seq=32*64) ==")
    torch.manual_seed(0)
    kda = KDA(256, 4, 64, n_kv_heads=1, chunk=64)
    kda.eval()
    alpha_init = math.exp(-math.log1p(math.exp(-4.0)))  # exp(-softplus(-4)) = 0.982
    print(f"alpha at bias init (a_bias=-4): {alpha_init:.6f} "
          f"half_life={math.log(0.5) / math.log(alpha_init):.1f} tokens")
    print(f"alpha needed for half_life=4096: {1 - math.log(2) / 4096:.8f}; "
          f"half_life=4M: {1 - math.log(2) / 4_000_000:.10f}")
    print(f"alpha_floor(chunk=64)={representable_alpha_floor(64):.3e} "
          f"backward_alpha_floor(gamma={GAMMA_WINDOW})={backward_alpha_floor(GAMMA_WINDOW):.3e}")
    state: torch.Tensor | None = None
    shown = {0, 1, 2, 4, 8, 16, 31}
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for chunk_i in range(32):
            x = torch.randn(1, 64, 256, generator=g)
            y, state = kda.run(x, state0=state)
            if chunk_i in shown:
                print(f"chunk {chunk_i:2d} state_rms={rms(state):.4f} state_absmax={float(state.abs().max()):.3f} "
                      f"out_rms={rms(y):.4f}")


def section_moe_router() -> None:
    print("== moe-router: router grad norm, capacity drops (CPU) ==")
    for experts, topk in ((1, 1), (8, 2)):
        torch.manual_seed(0)
        moe = MoEFFN(256, 512, experts=experts, top_k=topk, shared=1, write_std=0.02)
        moe.train()
        x = torch.randn(64, 256)
        moe(x).sum().backward()
        g = moe.router.weight.grad
        print(f"experts={experts} topk={topk} router_grad_norm="
              f"{0.0 if g is None else float(g.norm()):.6f} grad_is_none={g is None}")
    torch.manual_seed(0)
    moe = MoEFFN(256, 512, experts=8, top_k=2, shared=1, write_std=0.02,
                 dispatch="capacity", capacity=4)
    moe.train()
    with torch.no_grad():
        moe(torch.randn(64, 256))
    print(f"capacity=4 slots, 64 tokens, E=8 k=2: dropped={int(moe.dropped)} "
          f"of {64 * 2} assignments (mean load 16/expert)")


def section_muon_route() -> None:
    print("== muon-route: route() per parameter of a tiny KDA block ==")
    torch.manual_seed(0)
    kda = KDA(256, 4, 64, n_kv_heads=1, chunk=64)
    verdicts: dict[str, int] = {}
    refused: list[str] = []
    for name, p in kda.named_parameters():
        try:
            v = route(f"blocks.0.attn.{name}", p)
        except Exception as exc:  # LoudError by design
            refused.append(f"{name} {tuple(p.shape)}: {type(exc).__name__}")
            continue
        verdicts[v] = verdicts.get(v, 0) + 1
        if "a_bias" in name or "beta" in name:
            print(f"  {v:6s} {name} {tuple(p.shape)}")
    print(f"route counts over KDA params: {verdicts}")
    for line in refused:
        print(f"  REFUSED {line}")
    print(f"  adamw  embed.weight {(32768, 768)} -> {route('embed.weight', torch.zeros(32768, 768))}")
    print(f"  adamw  head.weight  -> {route('head.weight', torch.zeros(32768, 768))}")


def section_scale_init() -> None:
    print("== scale-init: ternary .scale sign/range at init (L=2 CPU) ==")
    torch.manual_seed(0)
    m = DormouseModel(cfg(layers=2, d_model=256, d_ffn=1024, weight_qat="ternary_native"))
    scales = [p for n, p in m.named_parameters() if n.endswith(".scale") or n.endswith("_scale")]
    vals = torch.cat([s.reshape(-1).float().detach() for s in scales])
    print(f"n_scale_params={len(scales)} n_values={vals.numel()} min={float(vals.min()):.6f} "
          f"max={float(vals.max()):.6f} any_nonpositive={bool((vals <= 0).any())}")
    del m


def meta_params(c: ModelConfig) -> tuple[int, int]:
    """(total, non-embedding) parameter count on the meta device."""
    with torch.device("meta"):
        m = DormouseModel(c)
    total = sum(p.numel() for p in m.parameters())
    non_embed = sum(p.numel() for n, p in m.named_parameters()
                    if not n.startswith(("embed.", "head.")))
    del m
    return total, non_embed


def section_accounting() -> None:
    print("== accounting: meta builds (params; FLOPs/tok fwd approx = 2*active + attn) ==")
    shapes: list[tuple[str, ModelConfig, float]] = [
        # name, config, active fraction of non-embed params touched per token
        ("anchor-191M (train138m.toml)",
         cfg(layers=12, d_model=768, d_ffn=3072, vocab=32768, n_kv_heads=2,
             weight_qat="ternary_native", attn_pattern=("kda", "kda", "gqa"), c_lat=64,
             moe_experts=1, moe_topk=1, moe_dispatch="capacity", embed_rank=128,
             hi_precision_blocks=1), 1.0),
        ("600M-candidate L18 d1536 (proposal)",
         cfg(layers=18, d_model=1536, d_ffn=6144, vocab=32768, n_kv_heads=2,
             weight_qat="ternary_native", attn_pattern=("kda", "kda", "gqa"), c_lat=64,
             embed_rank=128), 1.0),
        ("3B-candidate L48 d2048 (proposal)",
         cfg(layers=48, d_model=2048, d_ffn=8192, vocab=32768, n_kv_heads=2,
             weight_qat="ternary_native", attn_pattern=("kda", "kda", "gqa"), c_lat=64,
             embed_rank=128), 1.0),
        ("35B/3B-active (SPARSE-35B geometry)",
         cfg(layers=33, d_model=1536, d_ffn=6144, vocab=65536, n_kv_heads=2,
             weight_qat="ternary_native", attn_pattern=("kda", "kda", "gqa"), c_lat=64,
             moe_experts=36, moe_topk=2, moe_dispatch="capacity", embed_rank=128), 3.0 / 37.0),
    ]
    for name, c, frac in shapes:
        t0 = time.perf_counter()
        total, non_embed = meta_params(c)
        active = non_embed * frac if "35B" in name else total
        if "35B" in name:
            active = non_embed * frac + (total - non_embed)
        print(f"{name}: total={total:,} non_embed={non_embed:,} active~={active:,.0f} "
              f"fwd_GFLOP/tok~{2 * active / 1e9:.2f} (meta {time.perf_counter() - t0:.1f}s)")
    print("== width sweep (muP gate design): L=12 dense, head_dim=64, kv=2, d_ffn=4d, vocab 32768 ==")
    for d in (768, 1024, 1536, 2048):
        c = cfg(layers=12, d_model=d, d_ffn=4 * d, vocab=32768, n_kv_heads=2,
                weight_qat="ternary_native", attn_pattern=("kda", "kda", "gqa"), c_lat=64,
                embed_rank=128)
        total, non_embed = meta_params(c)
        print(f"d={d}: total={total:,} fwd_GFLOP/tok~{2 * total / 1e9:.2f} "
              f"train_GFLOP/tok~{6 * total / 1e9:.2f}")
    print("== rope table bytes per GQA layer (fp32 cos+sin, head_dim=64) ==")
    for seq in (2048, 4096, 1_000_000, 4_000_000):
        nbytes = 2 * seq * 32 * 4
        print(f"seq={seq:>8,}: {nbytes / 1e6:.2f} MB/layer")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="init-variance (depths) + kda-state only")
    args = ap.parse_args()
    t0 = time.perf_counter()
    section_init_variance(args.quick)
    section_kda_state()
    if not args.quick:
        section_moe_router()
        section_muon_route()
        section_scale_init()
        section_accounting()
    print(f"total {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
