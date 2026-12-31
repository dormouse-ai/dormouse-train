"""Measure the addressed-FFN arms from the built model: FLOPs and row-usage entropy.

Both numbers come from the executed graph, not from a formula:

* `flops` runs one real held-out window under `FlopCounterMode`, then runs each block's
  FFN module again on the activation it actually received. The second pass isolates the
  FFN read, including the query, the two key products and the down projection.
* `usage` loads a checkpoint, runs held-out batches and turns the per-block hit buffers
  into entropy. Entropy near zero is a collapsed address space, not a routing choice.

    python tools/memory_ffn_measure.py flops --config configs/archive/mem_arm_m.toml
    python tools/memory_ffn_measure.py usage --config configs/archive/mem_arm_m.toml \
        --checkpoint runs/memory_ffn/arm_m/ckpt.pt

`PYTHONPATH=src:../core/src:../dormouse-kernels/src` is required, as for the trainer.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

# The addressed FFN moved to the sandbox package at the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "sandbox"))

from dormouse_sandbox.memory_ffn import usage_stats

from dormouse_train.config_load import load_config
from dormouse_train.data.bin import TokenBin
from dormouse_train.model.model import DormouseModel
from dormouse_train.train.checkpoint import load


def _model(config: Any, device: torch.device) -> DormouseModel:
    """Build the arm exactly as the trainer does, without its optimizer."""
    return DormouseModel(config.model).to(device)


def _batch(config: Any, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """One deterministic held-out window: the same shape the run was trained on."""
    tokens = TokenBin(config.data.heldout, config.data.dtype)
    x, y = tokens.eval_batch(0, config.train.batch, config.model.seq_len)
    return x.to(device), y.to(device)


def _flops(config: Any, device: torch.device) -> dict[str, float]:
    """Total forward, FFN forward and forward+backward FLOPs per token."""
    from torch.utils.flop_counter import FlopCounterMode

    x, y = _batch(config, device)
    tokens = x.numel()

    model = _model(config, device).eval()
    captured: list[tuple[torch.nn.Module, torch.Tensor]] = []

    def capture(module: torch.nn.Module, args: tuple[Any, ...], _out: Any) -> None:
        captured.append((module, args[0].detach()))

    handles = [block.mlp.register_forward_hook(capture) for block in model.blocks]
    with torch.no_grad(), FlopCounterMode(display=False) as counter:
        model.loss(x, y)
    total_forward = float(counter.get_total_flops())
    for handle in handles:
        handle.remove()

    ffn_forward = 0.0
    for module, activation in captured:
        with torch.no_grad(), FlopCounterMode(display=False) as counter:
            module(activation)
        ffn_forward += float(counter.get_total_flops())

    train_model = _model(config, device).train()
    autocast = torch.autocast(
        device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
    )
    with autocast, FlopCounterMode(display=False) as counter:
        loss = train_model.loss(x, y)
        loss.backward()
    total_train = float(counter.get_total_flops())

    table_parameters = sum(
        parameter.numel()
        for block in model.blocks
        if hasattr(block.mlp, "values")
        for parameter in block.mlp.values
    )
    return {
        "tokens": float(tokens),
        "total_forward_flops_per_token": total_forward / tokens,
        "ffn_forward_flops_per_token": ffn_forward / tokens,
        "total_train_flops_per_token": total_train / tokens,
        "ffn_calls": float(len(captured)),
        "table_parameters": float(table_parameters),
        "model_parameters": float(sum(p.numel() for p in model.parameters())),
    }


def _usage(config: Any, checkpoint: Path, device: torch.device, batches: int) -> dict[str, Any]:
    """Per-block row entropy after loading one checkpoint and reading the held-out set."""
    model = _model(config, device).eval()
    model.load_state_dict(load(checkpoint).model)
    for block in model.blocks:
        if hasattr(block.mlp, "reset_usage"):
            block.mlp.reset_usage()
    tokens = TokenBin(config.data.heldout, config.data.dtype)
    with torch.no_grad():
        for index in range(batches):
            x, y = tokens.eval_batch(index, config.train.batch, config.model.seq_len)
            model.loss(x.to(device), y.to(device))
    per_block: list[dict[str, float]] = []
    tables = [block.mlp.usage for block in model.blocks if hasattr(block.mlp, "usage")]
    for table in tables:
        per_block.append(usage_stats(table))
    pooled = sum(tables[1:], tables[0]) if tables else torch.zeros(1)
    all_tables = [block.mlp.usage_all for block in model.blocks if hasattr(block.mlp, "usage_all")]
    pooled_all = sum(all_tables[1:], all_tables[0]) if all_tables else torch.zeros(1)
    return {
        "batches": float(batches),
        "blocks": float(len(tables)),
        "per_block": per_block,
        "pooled": usage_stats(pooled),
        "pooled_all_candidates": usage_stats(pooled_all),
    }


def main() -> int:
    """Parse one mode and write its JSON beside the run or at `--out`."""
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("flops", "usage"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--batches", type=int, default=32)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    config = load_config(args.config)
    device = torch.device(args.device)
    if args.mode == "flops":
        result = _flops(config, device)
    else:
        if args.checkpoint is None:
            parser.error("usage mode needs --checkpoint")
        result = _usage(config, args.checkpoint, device, args.batches)
    result["config"] = str(args.config)
    result["device"] = str(device)
    text = json.dumps(result, indent=2)
    print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
