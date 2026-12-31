"""Train one LatentMoE (or its dense_small control) config, no checkpoint, audit liveness.

Adapted from `sgtop1_run_audit.py`: the Trainer path is identical, save is skipped so
the 16 GB disk does not take multi-GB checkpoints, and the in-memory model is audited
before exit. LatentMoE uses the same SG-Top1/QB controller, so `sgtop1_audit.audit_model`
measures it unchanged. A dense_small config (`moe_experts=0`, single SwiGLU) skips the
MoE liveness audit and records its final journal eval instead.

Set the controller env for parity with SG-Top1 full S2:
  DORMOUSE_SG_CTRL=sign DORMOUSE_SIGN_ETA=0.05 DORMOUSE_ROUTER_MEAN_BETA=0.2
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


def _params_total_active(model: DormouseModel, top_k: int) -> tuple[int, int]:
    """Total parameters and active ones (one top-k routed expert per layer counted)."""
    total = sum(p.numel() for p in model.parameters())
    per_layer: dict[str, dict[int, int]] = {}
    #: Read the state_dict so stacked experts (`_StackedExperts`) expose the same
    #: per-expert key layout as the eager list; named_parameters exposes packed rows.
    for name, parameter in model.state_dict().items():
        if ".mlp.experts_list." not in name:
            continue
        layer, tail = name.split(".mlp.experts_list.", 1)
        expert = int(tail.split(".", 1)[0])
        per_layer.setdefault(layer, {}).setdefault(expert, 0)
        per_layer[layer][expert] += parameter.numel()
    inactive = 0
    for experts in per_layer.values():
        sizes = sorted(experts.items())
        for _, size in sizes[top_k:]:
            inactive += size
    return total, total - inactive


def _last_eval(out: Path) -> dict[str, Any]:
    """Final `eval` record from the run journal, if the run wrote one."""
    path = out / "run.jsonl"
    if not path.exists():
        return {}
    last: dict[str, Any] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if record.get("kind") == "eval":
            last = record
    keys = ("step", "loss", "bpb", "bpb_avg")
    report = {key: last.get(key) for key in keys}
    counters = last.get("counters")
    if isinstance(counters, dict):
        report["lowbit_flops"] = counters.get("lowbit_flops")
        report["graph_replay"] = counters.get("graph_replay")
        report["moe_route"] = counters.get("moe_route")
    return report


def _design(model: DormouseModel, config: Any, steps: int) -> dict[str, Any]:
    total, active = _params_total_active(model, config.model.moe_topk)
    per_step = (
        config.train.batch * config.model.seq_len * config.train.pack_docs * config.train.accum
    )
    tokens = steps * per_step
    return {
        "params_total": total,
        "params_active": active,
        "active_fraction": round(active / total, 4) if total else 0.0,
        "active_flops_per_token_nominal": 6 * active,
        "tokens_trained": tokens,
        "nominal_train_flops": 6 * active * tokens,
        "latent": config.model.moe_latent,
        "experts": config.model.moe_experts,
        "expert_ffn": config.model.moe_expert_ffn,
        "shared_ffn": config.model.d_ffn,
    }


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
    out = Path(config.train.out)
    design = _design(model, config, total)
    moes = [block.mlp for block in model.blocks]
    has_moe = bool(moes) and hasattr(moes[0], "expert_hits")
    if not has_moe:
        report: dict[str, Any] = {"kind": "dense_control", "step": total}
        report.update(design)
        report.update(_last_eval(out))
        (out / "liveness.json").write_text(
            json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
        )
        print(json.dumps(report, indent=2, sort_keys=True))
        return

    controller_fp32 = all(
        moe.balance_bias.dtype == torch.float32
        and moe.pending_hits.dtype == torch.float32
        and moe.expert_hits.dtype == torch.float32
        and moe.router_mean.dtype == torch.float32
        and moe.pending_router_mean.dtype == torch.float32
        and moe.router_mean_ready.dtype == torch.float32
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
    report.update(design)
    report.update(_last_eval(out))
    (out / "liveness.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
