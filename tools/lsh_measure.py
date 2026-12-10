"""Measure one LSH-memory arm: packed budget, held-out/train BPB, address usage,
gate quartiles, measured FFN FLOPs and a controlled throughput pass.

    python tools/lsh_measure.py --config configs/archive/lsh_m.toml \\
        --checkpoint runs/lsh_memory/arm_m/ckpt.pt \\
        --out runs/lsh_memory/probe_m.json

`--mode budget` needs no checkpoint. Everything is read from the executed model:
the address fraction from the model's own hit buffers after held-out batches, the
FLOPs from `FlopCounterMode` on the activation each block actually received.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

import torch

from dormouse_train.config_load import load_config
from dormouse_train.data.bin import TokenBin
from dormouse_train.eval.bpb import bpb, heldout_bytes_per_token
from dormouse_train.model.bits import buckets_of, file_size_mb
from dormouse_train.model.block import Block
from dormouse_train.model.hybrid_ffn import HybridFFN, gate_stats
from dormouse_train.model.memory_ffn import MemoryFFN, usage_stats
from dormouse_train.model.model import DormouseModel
from dormouse_train.model.moe import MoEFFN
from dormouse_train.optim import build_optimizer
from dormouse_train.train.checkpoint import load
from dormouse_train.train.step import train_step


def _build(config: Any, device: torch.device, checkpoint: Path | None) -> DormouseModel:
    """Build the arm exactly as the trainer does and load its weights if asked."""
    model = DormouseModel(config.model).to(device)
    if checkpoint is not None:
        model.load_state_dict(load(checkpoint).model)
    return model


def _memory_modules(model: DormouseModel) -> list[MemoryFFN]:
    """Every addressed reader in the stack, behind a gate or bare."""
    found: list[MemoryFFN] = []
    for block in model.blocks:
        if not isinstance(block, Block):
            continue
        if isinstance(block.mlp, MemoryFFN):
            found.append(block.mlp)
        elif isinstance(block.mlp, HybridFFN):
            found.append(block.mlp.memory)
    return found


def _gate_modules(model: DormouseModel) -> list[HybridFFN]:
    """Every gate that mixes a read with a computed path."""
    return [
        block.mlp
        for block in model.blocks
        if isinstance(block, Block) and isinstance(block.mlp, HybridFFN)
    ]


def _moe_modules(model: DormouseModel) -> list[MoEFFN]:
    """Every routed expert block."""
    found: list[MoEFFN] = []
    for block in model.blocks:
        if not isinstance(block, Block):
            continue
        if isinstance(block.mlp, MoEFFN):
            found.append(block.mlp)
        elif isinstance(block.mlp, HybridFFN) and isinstance(block.mlp.base, MoEFFN):
            found.append(block.mlp.base)
    return found


def _reset(model: DormouseModel) -> None:
    """Clear every hit counter and gate histogram before a probe."""
    for module in _memory_modules(model):
        module.reset_usage()
    for gate in _gate_modules(model):
        gate.reset_gate()
    for moe in _moe_modules(model):
        moe.reset_usage()


def budget(config: Any) -> dict[str, Any]:
    """Parameter counts and the 2-bit packed artifact size for one arm."""
    model = DormouseModel(config.model)
    parameters = sum(p.numel() for p in model.parameters())
    ffn = sum(
        p.numel()
        for name, p in model.named_parameters()
        if name.startswith("blocks.") and ".mlp." in name
    )
    table = sum(p.numel() for module in _memory_modules(model) for p in module.values)
    experts = sum(p.numel() for moe in _moe_modules(model) for p in moe.experts_list.parameters())
    packed = file_size_mb(buckets_of(model), weight_bits=2, embed_bits=4)
    return {
        "parameters": parameters,
        "ffn_parameters": ffn,
        "table_parameters": table,
        "expert_parameters": experts,
        "packed_mb_2bit": round(packed, 3),
    }


def _read(
    model: DormouseModel, tokens: TokenBin, config: Any, batches: int, device: torch.device
) -> float:
    """Mean token cross-entropy over `batches` deterministic windows."""
    total = 0.0
    seen = 0
    with torch.no_grad():
        for index in range(batches):
            x, y = tokens.eval_batch(index, config.train.batch, config.model.seq_len)
            total += float(model.loss(x.to(device), y.to(device))) * x.numel()
            seen += x.numel()
    return total / seen


def _usage(model: DormouseModel, config: Any) -> dict[str, Any]:
    """Stored-row and key-table fractions after the held-out probe."""
    modules = _memory_modules(model)
    if not modules:
        return {}
    tables = [module.usage for module in modules]
    all_tables = [module.usage_all for module in modules]
    keys_a = [module.key_usage_a for module in modules]
    keys_b = [module.key_usage_b for module in modules]
    pooled = sum(tables[1:], tables[0])
    stats = usage_stats(pooled)
    stats["rows"] = int(modules[0].rows)
    stats["rows_touched_fraction"] = stats["used"] / stats["rows"]
    stats["all_candidates"] = usage_stats(sum(all_tables[1:], all_tables[0]))
    for name, key_tables in (("key_a", keys_a), ("key_b", keys_b)):
        key = sum(key_tables[1:], key_tables[0])
        key_stats = usage_stats(key)
        stats[name] = {
            "touched_fraction": key_stats["used"] / key.numel(),
            "normalized_entropy": key_stats["normalized"],
            "effective": key_stats["effective"],
            "max_share": key_stats["max_share"],
        }
    return stats


def _gates(model: DormouseModel) -> dict[str, Any]:
    """Quantiles of the per-channel gate and of the per-token mean gate."""
    gates = _gate_modules(model)
    if not gates:
        return {}
    hist = sum((gate.gate_hist for gate in gates[1:]), gates[0].gate_hist)
    per_token = sum((gate.gate_token_hist for gate in gates[1:]), gates[0].gate_token_hist)
    return {
        "channels": gate_stats(hist, sum(gate.gate_count for gate in gates)),
        "tokens": gate_stats(per_token, sum(gate.gate_token_count for gate in gates)),
    }


def _experts(model: DormouseModel) -> dict[str, Any]:
    """Load shares over the routed experts, pooled across blocks."""
    moes = _moe_modules(model)
    if not moes:
        return {}
    hits = sum((moe.expert_hits for moe in moes[1:]), moes[0].expert_hits)
    probability = hits / hits.sum().clamp_min(1)
    entropy = float(-(probability[probability > 0] * probability[probability > 0].log()).sum())
    return {
        "loads": [round(float(value), 4) for value in probability],
        "normalized_entropy": entropy / float(torch.log(torch.tensor(float(len(hits))))),
        "max_share": round(float(probability.max()), 4),
    }


def probe(config: Any, checkpoint: Path, device: torch.device, batches: int) -> dict[str, Any]:
    """Held-out and train BPB, row/key fractions and gate quartiles from one checkpoint."""
    model = _build(config, device, checkpoint).eval()
    _reset(model)
    held_tokens = TokenBin(config.data.heldout, config.data.dtype)
    held_loss = _read(model, held_tokens, config, batches, device)
    usage = _usage(model, config)
    gates = _gates(model)
    experts = _experts(model)
    train_tokens = TokenBin(config.data.train, config.data.dtype)
    train_loss = _read(model, train_tokens, config, batches, device)
    held_bytes = heldout_bytes_per_token(config.data.heldout, config.train.bytes_per_token)
    train_bytes = heldout_bytes_per_token(config.data.train, config.train.bytes_per_token)
    return {
        "heldout_loss": round(held_loss, 6),
        "heldout_bpb": round(bpb(held_loss, held_bytes), 6),
        "train_loss": round(train_loss, 6),
        "train_bpb": round(bpb(train_loss, train_bytes), 6),
        "gap_bpb": round(bpb(held_loss, held_bytes) - bpb(train_loss, train_bytes), 6),
        "usage": usage,
        "gates": gates,
        "experts": experts,
        "batches": batches,
    }


def flops(config: Any, device: torch.device) -> dict[str, Any]:
    """Forward FLOPs per token: whole model, FFN, and the read versus its base."""
    from torch.utils.flop_counter import FlopCounterMode

    model = _build(config, device, None).eval()
    tokens = TokenBin(config.data.heldout, config.data.dtype)
    x, y = tokens.eval_batch(0, config.train.batch, config.model.seq_len)
    x, y = x.to(device), y.to(device)
    captured: list[tuple[torch.nn.Module, torch.Tensor]] = []
    handles = [
        block.mlp.register_forward_hook(
            lambda module, args, _out: captured.append((module, args[0].detach()))
        )
        for block in model.blocks
    ]
    with torch.no_grad(), FlopCounterMode(display=False) as counter:
        model.loss(x, y)
    total = float(counter.get_total_flops())
    for handle in handles:
        handle.remove()

    ffn = read = base = 0.0
    for module, activation in captured:
        with torch.no_grad(), FlopCounterMode(display=False) as counter:
            module(activation)
        ffn += float(counter.get_total_flops())
        if isinstance(module, HybridFFN):
            with torch.no_grad(), FlopCounterMode(display=False) as counter:
                module.memory(activation)
            read += float(counter.get_total_flops())
            with torch.no_grad(), FlopCounterMode(display=False) as counter:
                module.base(activation)
            base += float(counter.get_total_flops())
    count = x.numel()
    return {
        "total_forward_flops_per_token": total / count,
        "ffn_forward_flops_per_token": ffn / count,
        "memory_read_flops_per_token": read / count,
        "base_flops_per_token": base / count,
        "ffn_calls": len(captured),
    }


def bench(config: Any, checkpoint: Path, device: torch.device, steps: int) -> dict[str, Any]:
    """Median step time on fresh AdamW and the peak allocated during the pass."""
    torch.manual_seed(config.train.seed)
    model = _build(config, device, checkpoint).train()
    torch.cuda.reset_peak_memory_stats(device) if device.type == "cuda" else None
    optimizer = build_optimizer(model, config, steps)
    tokens = TokenBin(config.data.train, config.data.dtype)
    x, y = tokens.batch(0, config.train.batch, config.model.seq_len, config.train.seed)
    x, y = x.to(device), y.to(device)
    for _ in range(2):
        train_step(model, optimizer, x, y, clip=config.train.grad_clip)
    torch.cuda.synchronize(device) if device.type == "cuda" else None
    times = []
    for _ in range(steps):
        start = time.perf_counter()
        train_step(model, optimizer, x, y, clip=config.train.grad_clip)
        torch.cuda.synchronize(device) if device.type == "cuda" else None
        times.append(time.perf_counter() - start)
    per_step = statistics.median(times)
    return {
        "steps": steps,
        "median_step_ms": round(per_step * 1e3, 3),
        "tok_s": round(x.numel() / per_step, 1),
        "peak_gib": (
            round(torch.cuda.max_memory_allocated(device) / 2**30, 3)
            if device.type == "cuda"
            else None
        ),
    }


def main() -> int:
    """Run the requested measurements and write one JSON record."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--mode", choices=("budget", "probe", "flops", "bench", "all"), default="all"
    )
    parser.add_argument("--batches", type=int, default=32)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    config = load_config(args.config)
    device = torch.device(args.device)
    result: dict[str, Any] = {"config": str(args.config), "device": str(device)}
    if args.mode in ("budget", "all"):
        result["budget"] = budget(config)
    if args.mode != "budget":
        if args.checkpoint is None:
            parser.error(f"mode {args.mode} needs --checkpoint")
        if args.mode in ("probe", "all"):
            result["probe"] = probe(config, args.checkpoint, device, args.batches)
        if args.mode in ("flops", "all"):
            result["flops"] = flops(config, device)
        if args.mode in ("bench", "all"):
            result["bench"] = bench(config, args.checkpoint, device, args.steps)
    text = json.dumps(result, indent=2)
    print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
