"""Isolate GQA forward+backward cost at seq 2048 (batch 4) vs 8192 (batch 1).

Both shapes carry 8192 tokens (one 650M MoE-latent step). Plain GQA executes the
same projection FLOPs per token; any delta is the attention kernel's seq scaling.

    flock /tmp/opencode/gpu_opt.lock bash -c \
      'CUDA_VISIBLE_DEVICES=0 .venv/bin/python research/longctx/bench_gqa_seq.py'
"""

from __future__ import annotations

import argparse
import statistics

import torch

from dormouse_train.model.gqa import GQA


def bench(seq: int, batch: int, iters: int, warmup: int) -> dict[str, float]:
    torch.manual_seed(0)
    gqa = GQA(1280, 20, 2, 64, max_seq=8192, rope=True).to("cuda", torch.bfloat16)
    gqa.train()
    x = torch.randn(batch, seq, 1280, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    times: list[float] = []
    for i in range(warmup + iters):
        x.grad = None
        gqa.zero_grad(set_to_none=True)
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        start.record()
        out = gqa(x)
        out.float().pow(2).mean().backward()
        end.record()
        torch.cuda.synchronize()
        if i >= warmup:
            times.append(start.elapsed_time(end))
    torch.cuda.reset_peak_memory_stats()
    x.grad = None
    gqa.zero_grad(set_to_none=True)
    out = gqa(x)
    out.float().pow(2).mean().backward()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() / 2**30
    del gqa, x, out
    torch.cuda.empty_cache()
    return {
        "batch": batch,
        "seq": seq,
        "ms_median": round(statistics.median(times), 3),
        "ms_min": round(min(times), 3),
        "peak_alloc_gib": round(peak, 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=3)
    args = parser.parse_args()
    rows = [
        bench(2048, 4, args.iters, args.warmup),
        bench(8192, 1, args.iters, args.warmup),
    ]
    for row in rows:
        print(row)
    ratio = rows[1]["ms_median"] / rows[0]["ms_median"]
    print(f"seq8192/seq2048 fwd+bwd ratio = {ratio:.2f}x")


if __name__ == "__main__":
    main()
