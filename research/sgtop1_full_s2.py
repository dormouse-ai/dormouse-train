"""Full SG-Top1 S2 run with periodic read-only liveness probes (no checkpoints)."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch
from sgtop1_audit import _device_context, audit_model

from dormouse_train.config_load import load_config
from dormouse_train.data.bin import TokenBin
from dormouse_train.model.model import DormouseModel
from dormouse_train.train import trainer as trainer_module
from dormouse_train.train.graph import GraphStep
from dormouse_train.train.trainer import Trainer


def _skip_save(*args: Any, **kwargs: Any) -> None:
    return None


def _probe(
    model: DormouseModel, config: Any, held: TokenBin, device: torch.device, step: int
) -> dict[str, Any]:
    moes = [block.mlp for block in model.blocks]
    saved_hits = [moe.expert_hits.detach().clone() for moe in moes]
    saved_dropped = [moe.dropped.detach().clone() for moe in moes]
    saved_ckpt = model.grad_checkpoint
    for moe in moes:
        moe.reset_usage()
        moe.dropped.zero_()
    model.eval()
    model.grad_checkpoint = False
    stats = [
        {"count": 0.0, "sum": 0.0, "sumsq": 0.0, "min": 1.0, "max": 0.0, "in_range": 0.0}
        for _ in moes
    ]

    def hook(index: int):
        def fn(module: torch.nn.Module, inputs: tuple[torch.Tensor, ...], output: Any) -> None:
            with torch.no_grad():
                x = inputs[0]
                raw = module._router_logits(x)  # type: ignore[attr-defined]
                bias = module.balance_bias  # type: ignore[attr-defined]
                chosen = (raw + bias).argmax(dim=-1, keepdim=True)
                gate = torch.sigmoid(raw).gather(1, chosen).reshape(-1).double()
                row = stats[index]
                row["count"] += float(gate.numel())
                row["sum"] += float(gate.sum())
                row["sumsq"] += float((gate * gate).sum())
                row["min"] = min(row["min"], float(gate.min()))
                row["max"] = max(row["max"], float(gate.max()))
                row["in_range"] += float(((gate >= 0.05) & (gate <= 0.95)).sum())

        return fn

    handles = [moe.register_forward_hook(hook(i)) for i, moe in enumerate(moes)]
    tokens = 0
    with torch.no_grad(), _device_context(device):
        for index in range(4):
            x, y = held.batch(index, 1, 512, config.train.seed)
            model.loss(x.to(device), y.to(device))
            tokens += int(x.numel())
    for handle in handles:
        handle.remove()

    gate_std = [
        math.sqrt(max(row["sumsq"] / row["count"] - (row["sum"] / row["count"]) ** 2, 0.0))
        for row in stats
    ]
    gate_in_range = [row["in_range"] / row["count"] for row in stats]
    dead_zero, dead_frac, ratio, entropy = [], [], [], []
    dropped = sum(int(moe.dropped) for moe in moes)
    hits_sum_ok = True
    for moe in moes:
        hits = moe.expert_hits.double()
        total = float(hits.sum())
        if int(hits.sum()) != tokens * moe.top_k:
            hits_sum_ok = False
        mean = total / moe.experts
        dead_zero.append(int((hits == 0).sum()))
        dead_frac.append(float((hits < 0.2 * mean).sum()) / moe.experts)
        ratio.append(float(hits.max()) / mean if mean else 0.0)
        prob = hits.clamp_min(1.0) / total
        entropy.append(float(-(prob * prob.log()).sum() / math.log(moe.experts)))
    bias_abs = max(float(moe.balance_bias.double().abs().max()) for moe in moes)
    bias_sat = max(float((moe.balance_bias.abs() >= 1.0).double().mean()) for moe in moes)

    #: Forward-only probe: an eager probe backward mutates fp4_bwd's captured
    #: `_fp4_shift` calibration state (512-row windows vs the graph's 8192) and
    #: corrupts subsequent graph replays; router-grad liveness is measured elsewhere.
    pos = 0
    with torch.no_grad():
        for moe, hits, dr in zip(moes, saved_hits, saved_dropped, strict=True):
            moe.expert_hits.copy_(hits)
            moe.dropped.copy_(dr)
    model.grad_checkpoint = saved_ckpt
    model.train()
    report = {
        "step": step,
        "dead_zero_max": max(dead_zero),
        "dead_frac_max": round(max(dead_frac), 4),
        "load_max_ratio_max": round(max(ratio), 4),
        "entropy_norm_min": round(min(entropy), 4),
        "dropped_total_probe": dropped,
        "dropped_before_audit": sum(int(v) for v in saved_dropped),
        "bias_abs_max": round(bias_abs, 6),
        "bias_sat_frac_max": round(bias_sat, 4),
        "gate_std_min": round(min(gate_std), 6),
        "gate_std_mean": round(sum(gate_std) / len(gate_std), 6),
        "gate_in_range_min_frac": round(min(gate_in_range), 4),
        "router_grad_layers_pos": f"skipped:{pos}/{len(moes)}",
        "router_row_cov_min": None,
        "router_row_cov_mean": None,
        "router_grad_nnz_min": None,
        "router_grad_norm_min": None,
        "hits_sum_ok": hits_sum_ok,
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--every", type=int, default=500)
    args = parser.parse_args()
    config = load_config(args.config)
    device = torch.device(args.device)
    held = TokenBin(config.data.heldout, config.data.dtype)
    out = Path(config.train.out)
    out.mkdir(parents=True, exist_ok=True)
    curve: list[dict[str, Any]] = []
    orig = GraphStep.step
    state = {"n": 0}

    def wrapped(self: Any, x: torch.Tensor, y: torch.Tensor, *, lr: float) -> Any:
        res = orig(self, x, y, lr=lr)
        state["n"] += 1
        n = state["n"]
        if n % args.every == 0:
            record = _probe(self.model, config, held, device, n)
            curve.append(record)
            (out / "liveness_curve.json").write_text(
                json.dumps(curve, indent=2, sort_keys=True), encoding="utf-8"
            )
            print("LIVENESS", json.dumps(record, ensure_ascii=False), flush=True)
        return res

    GraphStep.step = wrapped  # type: ignore[method-assign]
    trainer_module.save = _skip_save
    trainer = Trainer(config, device=args.device)
    total = trainer.step_budget()
    trainer.run()
    model = trainer.model
    assert isinstance(model, DormouseModel)
    moes = [block.mlp for block in model.blocks]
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
        train_dead_zero, train_dead_frac, train_load_ratio, train_entropy = [], [], [], []
        for moe in moes:
            hits = moe.expert_hits.double()
            total_h = float(hits.sum())
            mean = total_h / moe.experts
            train_dead_zero.append(int((hits == 0).sum()))
            train_dead_frac.append(float((hits < 0.2 * mean).sum()) / moe.experts)
            train_load_ratio.append(float(hits.max()) / mean if mean else 0.0)
            prob = hits.clamp_min(1.0) / total_h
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
    report = audit_model(
        model,
        config,
        device=device,
        batches=4,
        window=512,
        step=total,
    )
    report["controller_fp32_after_bf16_train"] = controller_fp32
    report["model_dtype_after_train"] = model_dtype_before
    report["dropped_before_audit"] = dropped_before_audit
    report.update(training_load)
    (out / "liveness.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
