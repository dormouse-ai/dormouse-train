"""Print a model's parameter bill, packed file budget and per-step shape without allocating it.

    python tools/plan_model.py --config configs/archive/model19b.toml

The model is built on the `meta` device: shapes and module classes are real, storage is
not. That is what lets a 19B config be planned on a 16 GB card. Active parameters are the
stored total minus the routed experts top-k never reads. The packed budget is 2 bits per
ternary weight, 4 bits plus a 0.5-bit group scale for the `hi_precision_blocks` prefix,
4 bits for a factored table, and 16 bits for norms and gates.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

#: Run from the checkout without an install: the Makefile exports this too.
_ROOT = Path(__file__).resolve().parents[1]
for _path in (_ROOT / "src", _ROOT.parent / "core" / "src"):
    if _path.is_dir():
        sys.path.insert(0, str(_path))

import torch  # noqa: E402

from dormouse_train.config_load import load_config  # noqa: E402
from dormouse_train.model.bits import buckets_of, file_size_mb  # noqa: E402
from dormouse_train.model.model import DormouseModel  # noqa: E402
from dormouse_train.model.moe import MoEFFN  # noqa: E402

GB = 1e9


def _mem_available_gb() -> float:
    """Linux MemAvailable, or 0 when /proc is unreadable."""
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024**2
    except OSError:
        pass
    return 0.0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--json", action="store_true", help="emit one object")
    args = parser.parse_args()

    config = load_config(args.config)
    model_cfg = config.model
    with torch.device("meta"):
        model = DormouseModel(model_cfg)

    total = sum(p.numel() for p in model.parameters())
    inactive = 0
    routed = 0
    for module in model.modules():
        if isinstance(module, MoEFFN):
            per = sum(p.numel() for p in module.experts_list[0].parameters())
            inactive += (module.experts - module.top_k) * per
            routed += module.experts - module.top_k
    active = total - inactive
    design = buckets_of(model)

    prefixes = tuple(f"blocks.{index}." for index in range(model_cfg.hi_precision_blocks))
    wide = sum(
        p.numel()
        for name, p in model.named_parameters()
        if name.startswith(prefixes) and p.dim() == 2
    )
    ternary = design.ternary - wide
    #: One fp16 scale per 32 int4 weights, one fp16 scale per ternary matrix.
    int4_scale_bits = math.ceil(wide / 32) * 16
    matrix_scales = (
        sum(
            1
            for name, p in model.named_parameters()
            if p.dim() == 2 and not name.startswith(prefixes)
        )
        * 16
    )
    packed_bits = (
        ternary * 2
        + wide * 4
        + int4_scale_bits
        + matrix_scales
        + design.embedding_factored * 4
        + design.embedding * 4
        + design.low_rank * model_cfg.factor_bits
        + design.other * 16
    )
    packed_bytes = packed_bits / 8

    per_step = config.train.batch * model_cfg.seq_len * config.train.pack_docs * config.train.accum
    steps = config.train.tokens // per_step
    need_tok_s = config.train.tokens / (3 * 24 * 3600)

    #: fp32 weights + fp32 grads + AdamW m/v + the weight average. The per-parameter
    #: clip holds one scalar each, which rounds to zero at this scale.
    train_bytes = total * 20
    host_available = _mem_available_gb() * GB
    gpu_free = 0.0
    try:
        if torch.cuda.is_available():
            gpu_free = torch.cuda.mem_get_info()[0]
            torch.cuda.empty_cache()
    except RuntimeError:
        #: The card can be so full that even a context cannot be retained.
        gpu_free = 0.0

    report = {
        "config": str(args.config),
        "layers": model_cfg.layers,
        "d_model": model_cfg.d_model,
        "d_ffn": model_cfg.d_ffn,
        "experts": model_cfg.moe_experts,
        "topk": model_cfg.moe_topk,
        "shared": model_cfg.moe_shared,
        "loop_passes": model_cfg.loop_passes,
        "total_params": total,
        "active_params": active,
        "sparsity": total / active,
        "routed_experts_unread": routed,
        "packed_bytes": round(packed_bytes),
        "packed_gb": round(packed_bytes / GB, 4),
        "raw_2bit_gb": round(total * 2 / 8 / GB, 4),
        "bits_py_mb": round(file_size_mb(design), 1),
        "bits_py_wide_mb": round(
            file_size_mb(design, wide_bits=4, wide_share=wide / max(design.ternary, 1)), 1
        ),
        "batch": config.train.batch,
        "pack_docs": config.train.pack_docs,
        "per_step_tokens": per_step,
        "steps_for_budget": steps,
        "tok_s_for_three_days": round(need_tok_s, 1),
        "train_bytes_lower": round(train_bytes),
        "train_gb_lower": round(train_bytes / GB, 1),
        "host_available_gb": round(host_available / GB, 1),
        "gpu_free_gb": round(gpu_free / GB, 1),
        "fit": train_bytes <= host_available + gpu_free,
    }
    if args.json:
        print(json.dumps(report, indent=2))
        return 0

    print(
        f"{model_cfg.layers}L d={model_cfg.d_model} ffn={model_cfg.d_ffn} "
        f"heads={model_cfg.n_heads}/{model_cfg.n_kv_heads}x{model_cfg.head_dim} "
        f"seq={model_cfg.seq_len} loops={model_cfg.loop_passes}"
    )
    print(
        f"moe: {model_cfg.moe_experts} experts, top-{model_cfg.moe_topk}, "
        f"shared={model_cfg.moe_shared} -> {total / active:.2f}x sparsity"
    )
    print(f"total params:  {total:,}  ({total / GB:.4f}B)")
    print(f"active params: {active:,}  ({active / 1e6:.2f}M)")
    print(
        f"per-step tokens: {per_step:,} "
        f"(batch {config.train.batch} x seq {model_cfg.seq_len} x pack_docs "
        f"{config.train.pack_docs} x accum {config.train.accum})"
    )
    print(f"steps for {config.train.tokens:,} tokens: {steps:,}")
    print(f"3-day rate needed: {need_tok_s:,.0f} tok/s")
    print(
        f"packed budget: {packed_bytes / GB:.3f} GB "
        f"(raw 2-bit body {total * 2 / 8 / GB:.3f} GB; "
        f"bits.py {file_size_mb(design):.0f} MB, wide {report['bits_py_wide_mb']:.0f} MB)"
    )
    print(
        f"training floor: {train_bytes / GB:.1f} GB "
        f"(fp32 weights+grads+AdamW+EMA) | host free {host_available / GB:.1f} GB | "
        f"gpu free {gpu_free / GB:.1f} GB | fit={report['fit']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
