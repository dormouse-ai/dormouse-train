"""Meta-build 650M MoE configs: params active/total, FLOPs/token, step estimates.

CPU only (meta tensors, no CUDA). Run from wt-v3:
    CUDA_VISIBLE_DEVICES="" .venv/bin/python research/speed/measure_650m_moe.py
"""

from __future__ import annotations

from pathlib import Path

import torch

from dormouse_train.config import Config, ModelConfig
from dormouse_train.config_load import load_config
from dormouse_train.config_validate import validate
from dormouse_train.model.model import DormouseModel

SPEED = Path(__file__).resolve().parent
TOKENS = 8192


def _meta(config: ModelConfig) -> DormouseModel:
    with torch.device("meta"):
        return DormouseModel(config)


def _count(model: DormouseModel, config: ModelConfig) -> tuple[int, int, int]:
    """(total, active_nominal, routed_expert_params) for top_k selection."""
    total = sum(p.numel() for p in model.parameters())
    routed = 0
    for name, p in model.named_parameters():
        if ".mlp.experts_list." in name:
            routed += p.numel()
    active = total - routed * (config.moe_experts - config.moe_topk) // config.moe_experts
    return total, active, routed


def _flops_per_token(model: DormouseModel, config: ModelConfig) -> dict[str, float]:
    """Forward FLOPs/token: active linear + padded routed expert + fixed non-linear."""
    m = config
    d = m.d_model
    slots = m.moe_capacity or max(
        int((TOKENS / m.moe_experts) + 6 * (TOKENS / m.moe_experts) ** 0.5),
        int(2 * TOKENS / m.moe_experts),
    )
    mean = TOKENS * m.moe_topk / m.moe_experts
    pad = slots / mean
    layers = m.layers
    # Per-layer routed experts: 3 GEMMs (gate/up/down) x 2 FLOP/MAC.
    expert_in = m.moe_latent or d
    expert_ffn = m.moe_expert_ffn or m.d_ffn
    routed_active = layers * m.moe_topk * 3 * 2 * expert_in * expert_ffn
    routed_exec = layers * m.moe_experts * slots * 3 * 2 * expert_in * expert_ffn / TOKENS
    # Non-expert linear params from the model (projections + shared + latent maps).
    non_expert_linear = sum(
        p.numel()
        for name, p in model.named_parameters()
        if "experts_list" not in name and p.ndim == 2 and "embed" not in name and "head" not in name
    )
    non_linear = 42.6e6  # dense 650M KDA/GQA cores + head/embed + norms, FLOPs/token fwd
    active_linear = 2 * non_expert_linear + routed_active
    executed = 2 * non_expert_linear + routed_exec + non_linear
    return {
        "slots": float(slots),
        "pad": pad,
        "active_linear": active_linear,
        "routed_active": routed_active,
        "routed_exec": routed_exec,
        "non_linear": non_linear,
        "executed_fwd": executed,
    }


def _report(label: str, path: Path) -> None:
    config: Config = load_config(path)
    validate(config)
    model = _meta(config.model)
    total, active, routed = _count(model, config.model)
    f = _flops_per_token(model, config.model)
    step_tflop = 4 * f["executed_fwd"] * TOKENS / 1e12
    eff = 41.0e12  # dense 650M observed: 44.97 TFLOP / 1.093 s
    step_s = step_tflop * 1e12 / eff
    # fp4 fwd+bwd at 50% of fp4 peak (41 TF/s = 8.5% => peak 482 TF/s), non-linear at eff.
    peak50 = 41.0e12 / 0.085 * 0.5
    linear_step = 4 * (f["executed_fwd"] - f["non_linear"]) * TOKENS
    nonlin_step = 4 * f["non_linear"] * TOKENS
    floor_s = linear_step / peak50 + nonlin_step / eff
    print(
        f"{label}: total={total:,} active={active:,} ({100 * active / total:.2f}%) "
        f"routed={routed:,} | slots={int(f['slots'])} pad={f['pad']:.2f}x "
        f"fwd/token={f['executed_fwd'] / 1e6:.2f}M active_lin={f['active_linear'] / 1e6:.2f}M "
        f"| step={step_tflop:.2f} TFLOP est={step_s:.3f}s floor50%={floor_s:.3f}s "
        f"tok/s={TOKENS / step_s:.0f}"
    )


if __name__ == "__main__":
    for label, name in (
        ("650m_moe", "650m_moe.toml"),
        ("650m_moe_latent", "650m_moe_latent.toml"),
    ):
        _report(label, SPEED / name)
