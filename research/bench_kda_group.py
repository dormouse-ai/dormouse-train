"""Microbench: 650M-shape KDA layer fwd+bwd, per-channel control vs group-16.

Uses the production DormouseModel KDA block (ternary_native + nvfp4 wrappers,
bf16 shadow) with grad-checkpoint recompute, shape d_model 1280, 20 heads /
2 kv, head_dim 64, c_lat 64, chunk 64, batch 4 (pack_docs) x seq 2048.
Reports both eager event time and CUDA-graph replay median (the trainer runs
cuda_graph=true, so graph replay is the production metric).

  flock /tmp/opencode/gpu_opt.lock bash -c \
    'PYTHONPATH=src:../core/src:../dormouse-kernels/src .venv/bin/python \
     research/bench_kda_group.py --out /tmp/opencode/kda_group_bench.json'
"""

from __future__ import annotations

import argparse
import json
import statistics

import torch
from torch.utils.checkpoint import checkpoint

from dormouse_train.config import ModelConfig
from dormouse_train.model import lowbit_mm, quant
from dormouse_train.model.model import DormouseModel


def make_model(groups: int) -> DormouseModel:
    cfg = ModelConfig(
        layers=2,
        d_model=1280,
        n_heads=20,
        n_kv_heads=2,
        head_dim=64,
        d_ffn=64,
        vocab=512,
        seq_len=2048,
        attn_pattern=("kda", "kda"),
        c_lat=64,
        kda_chunk=64,
        kda_decay_groups=groups,
        weight_qat="ternary_native",
        lowbit_mode="nvfp4",
        hi_precision_blocks=0,
        factor_bits=2,
        moe_experts=0,
        loop_passes=1,
        loop_start_frac=0.0,
        loop_end_frac=1.0,
        activation_store="bf16",
    )
    torch.manual_seed(0)
    return DormouseModel(cfg, grad_checkpoint=True).to(torch.bfloat16).cuda()


def _step(attn: torch.nn.Module, x: torch.Tensor, model: DormouseModel) -> torch.Tensor:
    lowbit_mm.prepare(model)
    quant.prepare(model)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y = checkpoint(lambda t: attn(t), x, use_reentrant=False)
        return y.float().square().mean()


def _median_ms(fn, reps: int, warmup: int) -> float:
    times: list[float] = []
    for step in range(warmup + reps):
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        if step >= warmup:
            times.append(begin.elapsed_time(end))
    return round(statistics.median(times), 3)


def bench(groups: int, batch: int, seq: int, reps: int, warmup: int) -> dict[str, float]:
    lowbit_mm.set_mode("nvfp4")
    lowbit_mm.set_backward("off")
    lowbit_mm.set_stats(lowbit_mm.enabled())
    quant.set_width(2)
    quant.set_code_cache(False)
    model = make_model(groups)
    attn = model.blocks[1].attn
    x = torch.randn(batch, seq, 1280, device="cuda", dtype=torch.bfloat16)

    def eager() -> None:
        for p in attn.parameters():
            p.grad = None
        _step(attn, x, model).backward()

    for _ in range(3):
        eager()
    eager_ms = _median_ms(eager, reps, warmup)

    # CUDA graph replay mirrors the trainer's cuda_graph=true step body.
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            for p in attn.parameters():
                p.grad = None
            y = _step(attn, x, model)
            y.backward()
    del y
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=side):
        y = _step(attn, x, model)
        y.backward()
    del y
    graph_ms = _median_ms(graph.replay, reps, 5)
    return {
        "groups": groups,
        "decay_groups": getattr(attn, "decay_groups", None),
        "eager_ms": eager_ms,
        "graph_ms": graph_ms,
        "reps": reps,
        "params": sum(p.numel() for p in attn.parameters()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--seq", type=int, default=2048)
    parser.add_argument("--reps", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    results = [bench(g, args.batch, args.seq, args.reps, args.warmup) for g in (0, 4)]
    base_eager = results[0]["eager_ms"]
    base_graph = results[0]["graph_ms"]
    for row in results:
        row["speedup_eager"] = round(base_eager / row["eager_ms"], 3)
        row["speedup_graph"] = round(base_graph / row["graph_ms"], 3)
    payload = {"shape": {"batch": args.batch, "seq": args.seq}, "results": results}
    print(json.dumps(payload, indent=2))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)


if __name__ == "__main__":
    main()
