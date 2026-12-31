"""Read-only liveness audit for an SG-Top1 model or checkpoint (FUND-extreme-moe L2-L7)."""

from __future__ import annotations

import argparse
import json
import math
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch

from dormouse_train.config import Config
from dormouse_train.config_load import load_config
from dormouse_train.data.bin import TokenBin
from dormouse_train.model.model import DormouseModel
from dormouse_train.model.moe import BALANCE_STEP
from dormouse_train.train.checkpoint import load


def _device_context(device: torch.device):
    return (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else nullcontext()
    )


def audit_model(
    model: DormouseModel,
    config: Config,
    *,
    device: torch.device,
    batches: int = 4,
    window: int = 512,
    step: int = 0,
) -> dict[str, Any]:
    """Measure router/gate/load/bias liveness on `model` without changing its state."""
    model.eval()
    model.grad_checkpoint = False
    data = TokenBin(config.data.heldout, config.data.dtype)
    moes = [block.mlp for block in model.blocks]
    for moe in moes:
        moe.reset_usage()

    stats: list[dict[str, float]] = [
        {"count": 0.0, "sum": 0.0, "sumsq": 0.0, "min": 1.0, "max": 0.0, "in_range": 0.0}
        for _ in moes
    ]

    def hook(index: int):
        def fn(module: torch.nn.Module, inputs: tuple[torch.Tensor, ...], output: Any) -> None:
            with torch.no_grad():
                x = inputs[0]
                flat = x.reshape(-1, x.shape[-1])
                raw = (
                    module._router_logits(x)  # type: ignore[attr-defined]
                    if getattr(module, "sg_top1", False)
                    else module.router(flat)  # type: ignore[operator]
                )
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
    audit_tokens = 0
    probe_x: torch.Tensor | None = None
    probe_y: torch.Tensor | None = None
    with torch.no_grad(), _device_context(device):
        for index in range(batches):
            x, y = data.batch(index, 1, window, config.train.seed)
            if index == 0:
                probe_x, probe_y = x.to(device), y.to(device)
            loss = model.loss(x.to(device), y.to(device))
            assert torch.isfinite(loss)
            audit_tokens += int(x.numel())
    for handle in handles:
        handle.remove()

    gate_std = [
        math.sqrt(max(row["sumsq"] / row["count"] - (row["sum"] / row["count"]) ** 2, 0.0))
        for row in stats
    ]
    gate_mean = [row["sum"] / row["count"] for row in stats]
    gate_in_range = [row["in_range"] / row["count"] for row in stats]

    dead_zero = []
    dead_frac = []
    max_load_ratio = []
    entropy_norm = []
    hits_sum_ok = True
    dropped_total = sum(int(moe.dropped) for moe in moes)
    for moe in moes:
        hits = moe.expert_hits.double()
        total = float(hits.sum())
        if int(hits.sum()) != audit_tokens * moe.top_k:
            hits_sum_ok = False
        mean = total / moe.experts
        dead_zero.append(int((hits == 0).sum()))
        dead_frac.append(float((hits < 0.2 * mean).sum()) / moe.experts)
        max_load_ratio.append(float(hits.max()) / mean if mean else 0.0)
        prob = hits.clamp_min(1.0) / total
        ent = -(prob * prob.log()).sum() / math.log(moe.experts)
        entropy_norm.append(float(ent))

    bias_l2 = [float(moe.balance_bias.double().norm()) for moe in moes]
    bias_sat = [float((moe.balance_bias.abs() >= 1.0).double().mean()) for moe in moes]
    bias_range = [float(moe.balance_bias.abs().max()) for moe in moes]

    # Router gradient liveness on a short backward pass (accumulated batches).
    model.train()
    model.zero_grad(set_to_none=True)
    grad_batches = 2
    with _device_context(device):
        for index in range(grad_batches):
            x, y = data.batch(batches + index, 1, window, config.train.seed)
            model.loss(x.to(device), y.to(device)).backward()
    grad_nnz = []
    grad_cov = []
    grad_norm = []
    grad_layers_pos = 0
    for moe in moes:
        grad = moe.router.weight.grad
        if grad is None:
            grad_nnz.append(0)
            grad_cov.append(0.0)
            grad_norm.append(0.0)
            continue
        finite = bool(torch.isfinite(grad).all())
        nnz = int(torch.count_nonzero(grad))
        row_cov = float((grad.abs().sum(dim=1) > 0).double().mean())
        norm = float(grad.double().norm())
        grad_nnz.append(nnz)
        grad_cov.append(row_cov)
        grad_norm.append(norm)
        if finite and nnz > 0:
            grad_layers_pos += 1

    # Controlled one-forward bias probe: pending_hits zero -> forward fills hits ->
    # second forward's _update_balances consumes them. Restores every bias afterwards.
    assert probe_x is not None and probe_y is not None
    saved_bias = [moe.balance_bias.detach().clone() for moe in moes]
    saved_means = [moe.router_mean.detach().clone() for moe in moes]
    saved_ready = [moe.router_mean_ready.detach().clone() for moe in moes]
    for moe in moes:
        moe.clear_pending_balance()
    model.train()
    with torch.no_grad(), _device_context(device):
        model.loss(probe_x, probe_y)
        before = [moe.balance_bias.detach().clone() for moe in moes]
        model.loss(probe_x, probe_y)
        deltas = [moe.balance_bias - previous for moe, previous in zip(moes, before, strict=True)]
    step_nonzero = [delta[delta.abs() > 0] for delta in deltas]
    nonzero_vals = torch.cat(step_nonzero) if step_nonzero else torch.zeros(0)
    nonzero_abs = nonzero_vals.abs()
    sg_qb = (
        bool(getattr(moes[0], "sg_top1", False))
        and getattr(moes[0], "_sg_controller", "qb") != "sign"
    )
    expected_eta = (
        float(getattr(moes[0], "_sign_eta", 0.01))
        if getattr(moes[0], "sg_top1", False)
        else BALANCE_STEP
    )
    step_error = (
        None
        if sg_qb
        else (float((nonzero_abs - expected_eta).abs().max()) if nonzero_vals.numel() else 0.0)
    )
    step_abs_min = float(nonzero_abs.min()) if nonzero_vals.numel() else 0.0
    step_abs_max = float(nonzero_abs.max()) if nonzero_vals.numel() else 0.0
    with torch.no_grad():
        for moe, saved, saved_mean, saved_r in zip(
            moes, saved_bias, saved_means, saved_ready, strict=True
        ):
            moe.balance_bias.copy_(saved)
            moe.router_mean.copy_(saved_mean)
            moe.router_mean_ready.copy_(saved_r)
            moe.clear_pending_balance()

    report: dict[str, Any] = {
        "checkpoint_step": step,
        "layers": len(moes),
        "experts": moes[0].experts,
        "audit_tokens": audit_tokens,
        "router_grad_layers_pos": f"{grad_layers_pos}/{len(moes)}",
        "router_grad_nnz_min": min(grad_nnz),
        "router_row_cov_min": round(min(grad_cov), 4),
        "router_row_cov_mean": round(sum(grad_cov) / len(grad_cov), 4),
        "router_grad_norm_min": round(min(grad_norm), 6),
        "gate_mean_min": round(min(gate_mean), 6),
        "gate_mean_max": round(max(gate_mean), 6),
        "gate_std_min": round(min(gate_std), 6),
        "gate_std_mean": round(sum(gate_std) / len(gate_std), 6),
        "gate_in_range_min_frac": round(min(gate_in_range), 4),
        "gate_range_min": round(min(row["min"] for row in stats), 6),
        "gate_range_max": round(max(row["max"] for row in stats), 6),
        "dead_zero_max": max(dead_zero),
        "dead_frac_max": round(max(dead_frac), 4),
        "load_max_ratio_max": round(max(max_load_ratio), 4),
        "entropy_norm_min": round(min(entropy_norm), 4),
        "hits_sum_ok": hits_sum_ok,
        "dropped_total": dropped_total,
        "bias_l2_min": round(min(bias_l2), 6),
        "bias_l2_max": round(max(bias_l2), 6),
        "bias_sat_frac_max": round(max(bias_sat), 4),
        "bias_abs_max": round(max(bias_range), 6),
        "bias_layers_moved": sum(1 for value in bias_l2 if value > 0.0),
        "bias_step_layers_moved": sum(1 for delta in deltas if bool((delta != 0).any())),
        "bias_step_nonzero_entries": int(nonzero_vals.numel()),
        "bias_step_abs_min": round(step_abs_min, 6),
        "bias_step_abs_max": round(step_abs_max, 6),
        "bias_controller": "quantile" if sg_qb else "sign",
        "bias_step_err_vs_eta_max": None if step_error is None else round(step_error, 9),
        "bias_mean_abs_max": round(
            max(abs(float(moe.balance_bias.double().mean())) for moe in moes), 8
        ),
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--batches", type=int, default=4)
    parser.add_argument("--window", type=int, default=512)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    torch.set_num_threads(4)
    device = torch.device(args.device)
    config = load_config(args.config)
    model = DormouseModel(config.model)
    payload = load(args.checkpoint, allow_code_drift=True)
    model.load_state_dict(payload.model, strict=True)
    model.to(device)
    report = audit_model(
        model,
        config,
        device=device,
        batches=args.batches,
        window=args.window,
        step=payload.step,
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
