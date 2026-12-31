"""One short dense-control run: final eval, 112-window eval breakdown, weight hashes.

Used by the short-screen noise investigation. Does not save checkpoints (same skip as
`latentmoe_run_audit.py`) and writes one JSON summary per run.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import torch

from dormouse_train.config_load import load_config
from dormouse_train.data.bin import TokenBin
from dormouse_train.eval.bpb import heldout_bytes_per_token
from dormouse_train.model.model import DormouseModel
from dormouse_train.train import trainer as trainer_module
from dormouse_train.train.trainer import Trainer


def _skip_save(*args: Any, **kwargs: Any) -> None:
    return None


def _digest(model: DormouseModel) -> dict[str, Any]:
    """SHA-256 of every parameter (name + float32 bytes) and selected single tensors."""
    whole = hashlib.sha256()
    per: dict[str, str] = {}
    for name, param in model.named_parameters():
        tensor = param.detach().to(torch.float32).cpu().contiguous()
        payload = tensor.numpy().tobytes()
        whole.update(name.encode())
        whole.update(payload)
        if name in {
            "embed.a",
            "embed.b",
            "blocks.0.mlp.gate.weight",
            "blocks.0.mlp.up.weight",
            "blocks.0.mlp.down.weight",
            "blocks.6.attn.q_proj.weight",
            "blocks.11.mlp.gate.weight",
        }:
            per[name] = hashlib.sha256(payload).hexdigest()[:16]
    return {"all": whole.hexdigest(), "selected": per}


def _last_eval(out: Path) -> dict[str, Any]:
    path = out / "run.jsonl"
    last: dict[str, Any] = {}
    steps = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if record.get("kind") == "step":
            steps += 1
        if record.get("kind") == "eval":
            last = record
    return {
        "steps": steps,
        "step": last.get("step"),
        "loss": last.get("loss"),
        "bpb": last.get("bpb"),
    }


def _window_losses(
    model: DormouseModel,
    tokens: TokenBin,
    *,
    batch: int,
    seq_len: int,
    windows: int,
    device: torch.device,
) -> list[float]:
    """Per-`eval_batch(index)` mean CE nats; same windows the trainer scores."""
    was_training = model.training
    model.eval()
    losses: list[float] = []
    try:
        with torch.no_grad():
            for index in range(windows):
                x, y = tokens.eval_batch(index, batch, seq_len)
                x, y = x.to(device), y.to(device)
                losses.append(float(model.loss(x, y)))
    finally:
        model.train(was_training)
    return losses


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--d-ffn", type=int, default=None)
    parser.add_argument("--eval-windows", type=int, default=112)
    parser.add_argument("--paired-init", action="store_true")
    parser.add_argument("--eval-ffn-dense", action="store_true")
    parser.add_argument("--save-state", type=Path, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    train = dataclasses.replace(config.train, out=args.out)
    if args.seed is not None:
        train = dataclasses.replace(train, seed=args.seed)
    if args.paired_init and hasattr(train, "paired_init"):
        train = dataclasses.replace(train, paired_init=True)
    model_cfg = config.model
    if args.d_ffn is not None:
        model_cfg = dataclasses.replace(model_cfg, d_ffn=args.d_ffn)
    config = dataclasses.replace(config, model=model_cfg, train=train)
    args.out.mkdir(parents=True, exist_ok=True)

    trainer_module.save = _skip_save
    device = torch.device(args.device)
    began = time.perf_counter()
    trainer = Trainer(config, device=args.device, steps=args.steps)
    trainer.run()
    wall = time.perf_counter() - began
    model = trainer.model
    assert isinstance(model, DormouseModel)

    eval_info = _last_eval(args.out)
    tokens = TokenBin(config.data.heldout, config.data.dtype)
    batch = config.train.batch
    seq_len = config.model.seq_len
    need = (seq_len + 1) * batch
    max_windows = len(tokens) // need
    windows = min(args.eval_windows, max_windows)
    eval_began = time.perf_counter()
    losses = _window_losses(
        model, tokens, batch=batch, seq_len=seq_len, windows=windows, device=device
    )
    eval_s = time.perf_counter() - eval_began
    eval_bytes = heldout_bytes_per_token(config.data.heldout, config.train.bytes_per_token)
    ln2 = math.log(2.0)

    def _mean_bpb(values: list[float]) -> float:
        return sum(values) / len(values) / ln2 / eval_bytes

    def _mean(values: list[float]) -> float:
        return sum(values) / len(values)

    ffn_dense_fields: dict[str, Any] = {}
    if args.eval_ffn_dense:
        from dormouse_train.model import lowbit_mm
        from dormouse_train.model.quant import NativeTernaryLinear

        ffn_ids = {
            id(module)
            for name, module in model.named_modules()
            if ".mlp." in name and isinstance(module, NativeTernaryLinear)
        }
        original = lowbit_mm.ternary_linear

        def _dense_ffn(*call_args: Any, **call_kwargs: Any) -> torch.Tensor | None:
            module = call_args[0] if call_args else call_kwargs.get("module")
            if id(module) in ffn_ids:
                return None
            return original(*call_args, **call_kwargs)

        lowbit_mm.ternary_linear = _dense_ffn
        try:
            alt_losses = _window_losses(
                model, tokens, batch=batch, seq_len=seq_len, windows=min(16, windows), device=device
            )
        finally:
            lowbit_mm.ternary_linear = original
        diffs = [(a - b) / ln2 / eval_bytes for a, b in zip(alt_losses, losses, strict=False)]
        diff_mean = sum(diffs) / len(diffs)
        diff_sd = float(torch.tensor(diffs).std(unbiased=True)) if len(diffs) > 1 else 0.0
        ffn_dense_fields = {
            "ffn_dense_bpb_16": round(_mean_bpb(alt_losses), 6),
            "ffn_dense_diff_bpb_16": round(diff_mean, 6),
            "ffn_dense_diff_se": round(diff_sd / math.sqrt(len(diffs)), 6),
        }

    payload: dict[str, Any] = {
        "config": str(args.config),
        "out": str(args.out),
        "seed": config.train.seed,
        "d_ffn": config.model.d_ffn,
        "paired_init": bool(getattr(config.train, "paired_init", False)),
        "steps": args.steps,
        "wall_s": round(wall, 2),
        "bytes_per_token": eval_bytes,
        "eval_bytes_fallback": config.train.bytes_per_token,
        "journal_eval": eval_info,
        "windows": windows,
        "max_windows": max_windows,
        "eval_windows_s": round(eval_s, 2),
        "window_losses": losses,
        "window_bpb_16": round(_mean_bpb(losses[:16]), 6) if len(losses) >= 16 else None,
        "journal_matches_16": (
            abs(_mean_bpb(losses[:16]) - float(eval_info["bpb"])) < 5e-6
            if eval_info.get("bpb") is not None and len(losses) >= 16
            else None
        ),
        "mean_bpb_by_n": {
            str(n): round(_mean_bpb(losses[:n]), 6)
            for n in (16, 32, 64, 96, 112)
            if len(losses) >= n
        },
        "sd_window_loss": round(float(torch.tensor(losses).std(unbiased=True)), 6)
        if len(losses) > 1
        else None,
        "hash": _digest(model),
        **ffn_dense_fields,
    }
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    if args.save_state is not None:
        args.save_state.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {name: value.detach().cpu() for name, value in model.state_dict().items()},
            args.save_state,
        )
    print(json.dumps({k: v for k, v in payload.items() if k != "window_losses"}, indent=2))


if __name__ == "__main__":
    main()
