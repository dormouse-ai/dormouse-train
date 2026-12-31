"""2-GPU DDP prototype bench for the 191M skeleton (configs/train138m.toml).

Replicates Trainer.build + the eager train_step shape (step.py) with two bench-only
changes, no src edits:
  * the loss is called through a wrapper module's forward, so DDP's reducer hooks
    fire (model.loss alone bypasses nn.Module.__call__ and nothing would sync);
  * ternary scale grads, assigned by quant.scale_grads AFTER backward (quant.py:464),
    are all-reduced by hand -- DDP never sees them (deferred STE returns None).

Run single:  CUDA_VISIBLE_DEVICES=0 python research/ddp_bench.py --steps 200
Run dual:    torchrun --nproc_per_node=2 --master_port=29517 research/ddp_bench.py --steps 200
Unequal:     ... --rank-docs 4,2   (docs of 2048 tokens per rank; loss pre-scaled
             by 2*n_rank/(n0+n1) so the token-mean gradient survives DDP's /world)
Env: DORMOUSE_ALLOW_SHARED=1 (bench bypasses the one-card gpulock claim).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn

ROOT = Path(__file__).resolve().parent.parent


class LossWrapper(nn.Module):
    """forward(x, y) -> loss scalar; the only reason DDP sees the step."""

    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return self.inner.loss(x, y)  # type: ignore[attr-defined]


def scale_params(model: nn.Module) -> list[torch.nn.Parameter]:
    """Every ternary scale parameter scale_grads writes a grad for (quant.py:437)."""
    out: list[torch.nn.Parameter] = []
    seen: set[int] = set()
    for module in model.modules():
        for _shadow, scale in getattr(module, "_code_slots", {}).values():
            if id(scale) not in seen:
                seen.add(id(scale))
                out.append(scale)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/train138m.toml"))
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--rank-docs", default=None, help="e.g. 4,2 per rank")
    args = ap.parse_args()

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    docs = [int(v) for v in args.rank_docs.split(",")] if args.rank_docs else None
    my_docs = docs[rank] if docs else 4
    device = torch.device(f"cuda:{local if world > 1 else 0}")

    if world > 1:
        dist.init_process_group("nccl", rank=rank, world_size=world)
        torch.cuda.set_device(local)

    import sys

    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT.parent / "core" / "src"))
    from dormouse_train.config_load import load_config
    from dormouse_train.data.bin import TokenBin
    from dormouse_train.eval.bpb import heldout_loss
    from dormouse_train.model import lowbit_mm, quant
    from dormouse_train.train.schedule import lr_at
    from dormouse_train.train.trainer import Trainer

    config = load_config(args.config)
    # Eager bench: cuda_graph off (GraphStep capture + DDP collectives is audit item, not benched).
    object.__setattr__(config.train, "cuda_graph", False)
    object.__setattr__(config.train, "out", Path("/tmp/opencode/ddp_bench_out"))

    trainer = Trainer(config, device=device, steps=args.steps + args.warmup)
    model, optimizer, clip, _average, _engine = trainer.build(args.steps + args.warmup)
    scales = scale_params(model)

    fwd_model: nn.Module = LossWrapper(model)
    if world > 1:
        fwd_model = dist.DistributedDataParallel(
            fwd_model,
            device_ids=[local],
            find_unused_parameters=True,  # experts==1 shortcut leaves router.weight unused
            broadcast_buffers=False,  # stateful buffers must not be rank0-overwritten
        )

    train_bin = TokenBin(config.data.train, config.data.dtype)
    span = config.model.seq_len * my_docs
    tokens_per_step_rank = span  # batch=1 row
    weight = 1.0
    if docs is not None and world > 1:
        weight = world * tokens_per_step_rank / sum(d * config.model.seq_len for d in docs)

    total = args.steps + args.warmup
    torch.cuda.reset_peak_memory_stats(device)
    if world > 1:
        dist.barrier()
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    losses: list[float] = []
    for step in range(total):
        fraction = lr_at(
            step, total, 1.0,
            schedule=config.train.schedule, warmup=config.train.warmup,
            min_lr_ratio=config.train.min_lr_ratio, warmup_start=config.train.warmup_start,
        )
        for group in optimizer.param_groups:
            group["lr"] = group.get("peak_lr", config.train.lr) * fraction
        model.set_loop_progress(step / total)
        window = step * world + rank  # disjoint windows per rank, same seed
        pre = getattr(train_bin, "prefetch", None)
        if pre is not None:
            pre(window, 1, span, config.train.seed)
        x, y = train_bin.batch(window, 1, span, config.train.seed)
        x, y = x.to(device), y.to(device)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        quant.prepare(model)
        lowbit_mm.prepare(model)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            loss = fwd_model(x, y)
        with quant.deferred_scale():
            (loss * weight).backward()
            quant.scale_grads(model)
        if world > 1 and scales:
            # DDP never averaged these (assigned after backward); do it by hand.
            flat = torch.cat([p.grad.reshape(-1) if p.grad is not None else torch.zeros(p.numel(), device=device) for p in scales])
            dist.all_reduce(flat, op=dist.ReduceOp.SUM)
            flat /= world
            off = 0
            for p in scales:
                p.grad = flat[off : off + p.numel()].view_as(p)
                off += p.numel()
        if clip is not None:
            clip()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        finite = bool(torch.isfinite(loss.detach()))
        if finite and grads:
            finite = bool(torch.stack([torch.isfinite(g).all() for g in grads]).all())
        if world > 1:
            flag = torch.tensor([1.0 if finite else 0.0], device=device)
            dist.all_reduce(flag, op=dist.ReduceOp.MIN)
            finite = bool(flag.item() > 0.5)
        if finite:
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.train.grad_clip)
            optimizer.step()
            losses.append(float(loss.detach()))
        else:
            optimizer.zero_grad(set_to_none=False)
            losses.append(float("nan"))
        if step == args.warmup - 1 and rank == 0:
            t0 = time.perf_counter()  # timing starts after warmup regardless of barrier drift
        if step == args.warmup - 1 and world > 1:
            dist.barrier()
            torch.cuda.synchronize(device)
            if rank == 0:
                t0 = time.perf_counter()
    torch.cuda.synchronize(device)
    wall = time.perf_counter() - t0
    agg_tokens = args.steps * sum(d * config.model.seq_len for d in docs) if docs else args.steps * tokens_per_step_rank * world
    timed = losses[args.warmup :]
    last10 = timed[-10:]

    # Held-out eval on the local replica (weights are synced replicas under DDP).
    held = TokenBin(config.data.heldout, config.data.dtype)
    eval_loss = heldout_loss(
        model, held, batches=config.train.eval_batches, batch=1,
        seq_len=config.model.seq_len, seed=config.train.seed, device=device,
    )
    peak_gib = torch.cuda.max_memory_allocated(device) / 2**30
    out = {
        "world": world, "rank": rank, "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device),
        "docs_per_rank": my_docs, "steps": args.steps,
        "wall_s_timed": round(wall, 3),
        "tok_s_aggregate": round(agg_tokens / wall, 1),
        "tok_s_per_rank": round(args.steps * tokens_per_step_rank / wall, 1),
        "peak_gib": round(peak_gib, 3),
        "loss_last10_mean": round(sum(last10) / len(last10), 6),
        "loss_first_timed": round(timed[0], 6),
        "eval_loss": round(float(eval_loss), 6),
        "n_scales_synced": len(scales),
    }
    print("BENCHJSON " + json.dumps(out), flush=True)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
