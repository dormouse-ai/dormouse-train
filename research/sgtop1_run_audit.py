"""Train one SG-Top1 config with the CLI Trainer path, no checkpoint, then audit liveness.

`cuda_graph` Trainers save `ckpt.pt` at the final step; this run needs the final
controller state (`balance_bias` is fp32) for the audit and the card has no room for a
multi-GB checkpoint, so the trainer's `save` call is skipped and the in-memory model is
audited immediately before exit. The journal is the normal `run.jsonl`.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch
from sgtop1_audit import audit_model

from dormouse_train.config_load import load_config
from dormouse_train.model.model import DormouseModel
from dormouse_train.train import trainer as trainer_module
from dormouse_train.train.trainer import Trainer


def _skip_save(*args: Any, **kwargs: Any) -> None:
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--batches", type=int, default=4)
    parser.add_argument("--window", type=int, default=512)
    args = parser.parse_args()

    config = load_config(args.config)
    trainer_module.save = _skip_save
    trainer = Trainer(config, device=args.device, steps=args.steps)
    total = trainer.step_budget()
    trainer.run()
    model = trainer.model
    assert isinstance(model, DormouseModel)
    moes = [block.mlp for block in model.blocks]
    controller_fp32 = all(
        moe.balance_bias.dtype == torch.float32
        and moe.pending_hits.dtype == torch.float32
        and moe.expert_hits.dtype == torch.float32
        for moe in moes
    )
    model_dtype_before = str(next(model.parameters()).dtype)
    dropped_before_audit = sum(int(moe.dropped) for moe in moes)
    training_load: dict[str, Any] = {}
    if any(float(moe.expert_hits.sum()) > 0 for moe in moes):
        train_dead_zero = []
        train_dead_frac = []
        train_load_ratio = []
        train_entropy = []
        for moe in moes:
            hits = moe.expert_hits.double()
            hits_total = float(hits.sum())
            mean = hits_total / moe.experts
            train_dead_zero.append(int((hits == 0).sum()))
            train_dead_frac.append(float((hits < 0.2 * mean).sum()) / moe.experts)
            train_load_ratio.append(float(hits.max()) / mean if mean else 0.0)
            prob = hits.clamp_min(1.0) / hits_total
            train_entropy.append(float(-(prob * prob.log()).sum() / math.log(moe.experts)))
        training_load = {
            "train_hits_total_min": int(min(float(moe.expert_hits.sum()) for moe in moes)),
            "train_dead_zero_max": max(train_dead_zero),
            "train_dead_frac_max": round(max(train_dead_frac), 4),
            "train_load_max_ratio_max": round(max(train_load_ratio), 4),
            "train_entropy_norm_min": round(min(train_entropy), 4),
        }
    for moe in moes:
        moe.dropped.zero_()
    device = next(model.parameters()).device
    report = audit_model(
        model,
        config,
        device=device,
        batches=args.batches,
        window=args.window,
        step=total,
    )
    report["controller_fp32_after_bf16_train"] = controller_fp32
    report["model_dtype_after_train"] = model_dtype_before
    report["dropped_before_audit"] = dropped_before_audit
    report.update(training_load)
    out = Path(config.train.out)
    (out / "liveness.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
