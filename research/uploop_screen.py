#!/usr/bin/env python3
"""UpLoop post-training upcycle screen on the 650M MoE-latent checkpoint.

Implements the UpLoop recipe (arXiv:2610.25004): layer-wise local recurrence
of each selected physical layer R times, hidden-wise sigmoid gates on the
attention and MLP residual writes of loops r >= 2 (logit scale 8, gate init
0.3), first local loop unchanged (R=1 is the pretrained model exactly). The
pretrained weights are loaded as a copy and never re-initialised; the only new
parameters are the gate vectors in `uploop.theta`.

Screen: continue-training from `pretrain_v6_moe_latent/ckpt.pt` at low lr,
R=1 control vs R=2 vs R=3 upcycled, heldout BPB on data-eval-contract and
ms/step. The mechanism lives in `model/loops.py` (`UpLoop`) and `model.py`
(`_hidden_attnres` / `_attnres_block`), controlled by env vars so the default
build (R=1) is unchanged:

    DORMOUSE_UPLOOP_R=1|2|3
    DORMOUSE_UPLOOP_LAYERS=middle|all|lastN|comma-list   (default middle = skip first/last 3)
    DORMOUSE_UPLOOP_GATE_INIT=0.3

Run under the GPU lock:
  flock /tmp/opencode/gpu_opt.lock bash -c \
    'PYTHONPATH=/tmp/opencode/uploop/snap/src:../core/src:../dormouse-kernels/src \
     /home/sehaxe/dormouse2/wt-v3/.venv/bin/python research/uploop_screen.py \
     --r 2 --seed 0 --steps 1000'
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch
from dormouse_core.errors import LoudError

from dormouse_train.config import Config
from dormouse_train.config_load import load_config
from dormouse_train.config_validate import validate
from dormouse_train.data.bin import TokenBin
from dormouse_train.eval.bpb import bpb, heldout_bytes_per_token, heldout_loss
from dormouse_train.model.model import DormouseModel
from dormouse_train.train import trainer as trainer_module
from dormouse_train.train.trainer import Trainer

BASE_CONFIG = "/home/sehaxe/dormouse2/train/configs/pretrain_v6_moe_latent.toml"
CKPT = "/home/sehaxe/dormouse2/train/runs/pretrain_v6_moe_latent/ckpt.pt"
TRAIN_BIN = "/home/sehaxe/dormouse2/train/data-corpus-v3/train.interleaved.bin"
HELDOUT_BIN = "/home/sehaxe/dormouse2/train/data-eval-contract/heldout.bin"
TOKENIZER = "/home/sehaxe/dormouse2/train/tokenizer32k_special.json"


def _skip_save(*args: Any, **kwargs: Any) -> Path | None:
    return None


def _warm_start_allow_uploop(model: Any, state: dict[str, Any]) -> None:
    """Load the base checkpoint, allowing only the new `uploop.*` gate keys."""
    result = model.load_state_dict(state, strict=False)
    missing = [
        key
        for key in result.missing_keys
        if not key.startswith("head.") and not key.startswith("uploop.")
    ]
    if missing:
        raise LoudError(
            f"warm start is missing {len(missing)} parameter(s): {', '.join(missing[:5])}",
            "the checkpoint is for a different shape; only head.*/uploop.* may be absent",
        )
    if result.unexpected_keys:
        raise LoudError(
            f"warm start has {len(result.unexpected_keys)} unexpected parameter(s): "
            f"{', '.join(result.unexpected_keys[:5])}",
            "the checkpoint holds parameters this model does not; it is another shape",
        )


def _parse_journal(out_dir: Path) -> tuple[list[dict[str, Any]], list[float], float, bool, bool]:
    evals: list[dict[str, Any]] = []
    steps: list[float] = []
    peak = 0.0
    ended = False
    stopped = False
    path = out_dir / "run.jsonl"
    if not path.exists():
        return evals, steps, peak, ended, stopped
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        kind = rec.get("kind")
        if kind == "eval":
            evals.append({"step": rec.get("step"), "bpb": rec.get("bpb"), "loss": rec.get("loss")})
            peak = max(peak, float(rec.get("peak_gib") or 0.0))
        elif kind == "step" and rec.get("step_s") is not None:
            steps.append(float(rec["step_s"]))
        elif kind == "end":
            ended = True
        elif kind == "stop":
            stopped = True
    return evals, steps, peak, ended, stopped


def _effective_blocks(layers: int, selected: tuple[int, ...], repeats: int) -> float:
    return (layers - len(selected) + len(selected) * repeats) / float(layers)


def make_config(args: argparse.Namespace, out_dir: Path) -> Config:
    cfg = load_config(BASE_CONFIG)
    t = replace(
        cfg.train,
        tokens=args.steps * 8192,
        batch=1,
        pack_docs=4,
        accum=1,
        lr=args.lr,
        warmup=0.02,
        warmup_start=0.0,
        schedule="constant",
        min_lr_ratio=0.1,
        seed=100 + args.seed,
        paired_init=True,
        out=out_dir,
        eval_batches=args.eval_batches,
        eval_every=args.eval_every,
        ckpt_every=10**9,
        grad_clip=1.0,
        param_clip=4.0,
        param_clip_decay=0.99,
        weight_average=0.0,
        weight_average_start=0.5,
        grad_checkpoint=True,
        cuda_graph=False,
        shadow_dtype="bf16",
        optimizer="adamw8bit",
        max_file_mb=0.0,
        gate_every=0,
        init_from=None,
    )
    d = replace(
        cfg.data,
        train=Path(TRAIN_BIN),
        heldout=Path(HELDOUT_BIN),
        tokenizer=Path(TOKENIZER),
        dtype="uint16",
    )
    config = Config(model=cfg.model, data=d, train=t)
    validate(config)
    return config


def _gate_stats(model: DormouseModel) -> dict[str, Any] | None:
    loop = model.uploop  # type: ignore[attr-defined]
    if loop is None:
        return None
    with torch.no_grad():
        g = torch.sigmoid(loop.theta.float() * loop.logit_scale)  # [L, R-1, 2, d]
        return {
            "layers": list(loop.selected),
            "repeats": loop.repeats,
            "theta_mean": round(float(loop.theta.float().mean()), 6),
            "gate_mean_all": round(float(g.mean()), 4),
            "gate_mean_attn": round(float(g[:, :, 0, :].mean()), 4),
            "gate_mean_mlp": round(float(g[:, :, 1, :].mean()), 4),
            "gate_mean_by_round": [
                {
                    "round": idx + 2,
                    "attn": round(float(g[:, idx, 0, :].mean()), 4),
                    "mlp": round(float(g[:, idx, 1, :].mean()), 4),
                }
                for idx in range(loop.repeats - 1)
            ],
            "gate_min": round(float(g.min()), 4),
            "gate_max": round(float(g.max()), 4),
        }


def init_eval(args: argparse.Namespace) -> None:
    """Measure the upcycled model at step 0 (no training) from the checkpoint."""
    out_dir = Path(f"/tmp/opencode/uploop/runs/init_r{args.r}_s{args.seed}")
    out_dir.mkdir(parents=True, exist_ok=True)
    config = make_config(args, out_dir)
    os.environ["DORMOUSE_UPLOOP_R"] = str(args.r)
    os.environ["DORMOUSE_UPLOOP_LAYERS"] = args.layers
    os.environ["DORMOUSE_UPLOOP_GATE_INIT"] = str(args.gate_init)
    orig_warm = trainer_module.warm_start
    trainer_module.warm_start = _warm_start_allow_uploop  # type: ignore[assignment]
    try:
        trainer = Trainer(
            config, device="cuda", init_from=args.ckpt, allow_code_drift=True
        )
        total = trainer.step_budget()
        model, _opt, _clip, _avg, _engine = trainer.build(total)
        tokens = TokenBin(config.data.heldout, config.data.dtype)
        bytes_per_token = heldout_bytes_per_token(config.data.heldout, config.train.bytes_per_token)
        model.eval()
        loss = heldout_loss(
            model,
            tokens,
            batches=args.final_eval_batches,
            batch=1,
            seq_len=config.model.seq_len,
            seed=args.seed,
            device="cuda",
        )
        result = {
            "kind": "uploop_init_eval",
            "r": args.r,
            "seed": args.seed,
            "layers": args.layers,
            "gate_init": args.gate_init,
            "steps": 0,
            "final_eval_batches": args.final_eval_batches,
            "final_loss": round(float(loss), 6),
            "final_bpb": round(float(bpb(loss, bytes_per_token)), 6),
            "bytes_per_token": bytes_per_token,
            "gate_stats": _gate_stats(model),
            "params_total": sum(p.numel() for p in model.parameters()),
            "params_uploop": sum(
                p.numel() for n, p in model.named_parameters() if n.startswith("uploop.")
            ),
        }
        print("RESULT " + json.dumps(result), flush=True)
    finally:
        trainer_module.warm_start = orig_warm


def run(args: argparse.Namespace) -> None:
    if args.init_eval_only:
        init_eval(args)
        return
    out_dir = Path(
        args.out_dir or f"/tmp/opencode/uploop/runs/r{args.r}_mid_s{args.seed}"
    )
    if out_dir.exists() and not args.keep_out:
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    config = make_config(args, out_dir)
    os.environ["DORMOUSE_UPLOOP_R"] = str(args.r)
    os.environ["DORMOUSE_UPLOOP_LAYERS"] = args.layers
    os.environ["DORMOUSE_UPLOOP_GATE_INIT"] = str(args.gate_init)

    orig_model = trainer_module.DormouseModel
    orig_warm = trainer_module.warm_start
    orig_save = trainer_module.save
    trainer_module.warm_start = _warm_start_allow_uploop  # type: ignore[assignment]
    trainer_module.save = _skip_save  # type: ignore[assignment]
    began = time.time()
    try:
        trainer = Trainer(
            config, device="cuda", init_from=args.ckpt, allow_code_drift=True
        )
        trainer.run()
    finally:
        trainer_module.DormouseModel = orig_model
        trainer_module.warm_start = orig_warm
        trainer_module.save = orig_save
    wall_s = time.time() - began
    model = trainer.model
    assert model is not None

    evals, step_times, peak_gib, ended, stopped = _parse_journal(out_dir)
    if stopped or not ended or len(step_times) < args.steps:
        raise RuntimeError(
            f"run stopped early: stop={stopped} end={ended} "
            f"steps={len(step_times)}/{args.steps}"
        )

    tokens = TokenBin(config.data.heldout, config.data.dtype)
    bytes_per_token = heldout_bytes_per_token(config.data.heldout, config.train.bytes_per_token)
    model.eval()
    final_loss = heldout_loss(
        model,
        tokens,
        batches=args.final_eval_batches,
        batch=1,
        seq_len=config.model.seq_len,
        seed=args.seed,
        device="cuda",
    )
    final_bpb = bpb(final_loss, bytes_per_token)
    tail = step_times[-200:] if len(step_times) >= 200 else step_times
    median_step_s = statistics.median(tail) if tail else None
    mean_step_s = (sum(tail) / len(tail)) if tail else None
    loop = model.uploop  # type: ignore[attr-defined]
    selected = tuple(loop.selected) if loop is not None else ()
    repeats = loop.repeats if loop is not None else 1
    result: dict[str, Any] = {
        "kind": "uploop_screen",
        "r": args.r,
        "seed": args.seed,
        "layers": args.layers,
        "selected_layers": list(selected),
        "gate_init": args.gate_init,
        "checkpoint": args.ckpt,
        "steps": args.steps,
        "tokens": args.steps * 8192,
        "lr": args.lr,
        "schedule": "constant",
        "warmup": 0.02,
        "data_seed": config.train.seed,
        "train_bin": str(config.data.train),
        "heldout": str(config.data.heldout),
        "bytes_per_token": bytes_per_token,
        "final_eval_batches": args.final_eval_batches,
        "final_eval_tokens": args.final_eval_batches * config.model.seq_len,
        "final_loss": round(float(final_loss), 6),
        "final_bpb": round(float(final_bpb), 6),
        "evals_16": evals,
        "median_step_ms_last200": round(median_step_s * 1000.0, 2) if median_step_s else None,
        "mean_step_ms_last200": round(mean_step_s * 1000.0, 2) if mean_step_s else None,
        "wall_s": round(wall_s, 2),
        "peak_gib": round(peak_gib, 3),
        "cuda_graph": bool(config.train.cuda_graph),
        "grad_checkpoint": bool(config.train.grad_checkpoint),
        "params_total": sum(p.numel() for p in model.parameters()),
        "params_uploop": sum(
            p.numel() for n, p in model.named_parameters() if n.startswith("uploop.")
        ),
        "block_compute_ratio": round(_effective_blocks(15, selected, repeats), 3),
        "gate_stats": _gate_stats(model),
        "code": {
            "trainer_head": os.popen(
                "git -C /home/sehaxe/dormouse2/wt-v3 rev-parse HEAD"
            ).read().strip()
        },
    }
    suffix = f"_{args.tag}" if args.tag else ""
    json_dir = Path(args.json_dir)
    json_dir.mkdir(parents=True, exist_ok=True)
    out_json = json_dir / f"EXP-UPLOOP-R{args.r}-s{args.seed}{suffix}.json"
    out_json.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print("RESULT " + json.dumps(result), flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--r", type=int, choices=(1, 2, 3), required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--layers", default="middle")
    p.add_argument("--gate-init", type=float, default=0.3)
    p.add_argument("--eval-batches", type=int, default=16)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--final-eval-batches", type=int, default=64)
    p.add_argument("--ckpt", default=CKPT)
    p.add_argument("--out-dir", default="")
    p.add_argument("--json-dir", default="/tmp/opencode/uploop/results")
    p.add_argument("--tag", default="")
    p.add_argument("--keep-out", action="store_true")
    p.add_argument("--init-eval-only", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())
