"""S0 CPU evidence for SG-Top1 (FUND-extreme-moe.md): meta shapes + 30-step dry-runs."""

from __future__ import annotations

import dataclasses
import json
import statistics
import tempfile
from pathlib import Path

import torch

from dormouse_train.config import Config, DataConfig, ModelConfig, TrainConfig
from dormouse_train.config_validate import validate
from dormouse_train.model.model import DormouseModel
from dormouse_train.train.trainer import Trainer

WT = Path(__file__).resolve().parents[1]


def _meta_model(config: ModelConfig) -> DormouseModel:
    with torch.device("meta"):
        return DormouseModel(config)


def _active_params(model: DormouseModel, top_k: int) -> int:
    """All params minus routed experts that are not among the top-k."""
    total = sum(p.numel() for p in model.parameters())
    inactive = 0
    per_layer: dict[str, dict[int, int]] = {}
    for name, parameter in model.named_parameters():
        if ".mlp.experts_list." not in name:
            continue
        layer, tail = name.split(".mlp.experts_list.", 1)
        expert = int(tail.split(".", 1)[0])
        per_layer.setdefault(layer, {})
        per_layer[layer][expert] = per_layer[layer].get(expert, 0) + parameter.numel()
    for experts in per_layer.values():
        sizes = sorted(experts.items())
        for _, size in sizes[top_k:]:
            inactive += size
    return total - inactive


def _shapes_650() -> list[tuple[str, ModelConfig]]:
    base = ModelConfig(
        layers=15,
        d_model=1280,
        n_heads=20,
        n_kv_heads=2,
        head_dim=64,
        d_ffn=5120,
        vocab=32773,
        seq_len=2048,
        attn_pattern=("kda", "kda", "gqa"),
        c_lat=64,
        kda_chunk=64,
        weight_qat="ternary_native",
        lowbit_mode="nvfp4",
        hi_precision_blocks=1,
        factor_bits=2,
        embed_rank=128,
        ffn_tsct_rank=0,
        moe_experts=1,
        moe_topk=1,
        moe_shared=1,
        moe_dispatch="capacity",
        loop_passes=1,
        loop_start_frac=0.0,
        loop_end_frac=1.0,
        activation_store="bf16",
    )
    out = [("dense", base)]
    for name, experts, shared, routed in (
        ("A-E64", 64, 256, 156),
        ("B-E128", 128, 256, 78),
        ("C-E256", 256, 256, 39),
    ):
        cfg = dataclasses.replace(
            base,
            d_ffn=shared,
            moe_experts=experts,
            moe_topk=1,
            moe_shared=1,
            moe_expert_ffn=routed,
            moe_sg_top1=True,
        )
        out.append((name, cfg))
    return out


def _shapes_191() -> list[tuple[str, ModelConfig]]:
    base = ModelConfig(
        layers=12,
        d_model=768,
        n_heads=12,
        n_kv_heads=2,
        head_dim=64,
        d_ffn=3072,
        vocab=32773,
        seq_len=2048,
        attn_pattern=("kda", "kda", "gqa"),
        c_lat=64,
        kda_chunk=64,
        weight_qat="ternary_native",
        lowbit_mode="nvfp4",
        hi_precision_blocks=1,
        factor_bits=2,
        embed_rank=128,
        ffn_tsct_rank=0,
        moe_experts=1,
        moe_topk=1,
        moe_shared=1,
        moe_dispatch="capacity",
        loop_passes=1,
        loop_start_frac=0.0,
        loop_end_frac=1.0,
        activation_store="bf16",
    )
    out = [("dense", base)]
    for name, experts, routed in (("E64", 64, 92), ("E128", 128, 46), ("E256", 256, 23)):
        cfg = dataclasses.replace(
            base,
            d_ffn=256,
            moe_experts=experts,
            moe_topk=1,
            moe_shared=1,
            moe_expert_ffn=routed,
            moe_sg_top1=True,
        )
        out.append((name, cfg))
    return out


def _dry_run_config(experts: int, data_dir: Path) -> Config:
    data_path = data_dir / "train.bin"
    if not data_path.exists():
        generator = torch.Generator().manual_seed(5)
        tokens = torch.randint(0, 257, (8192,), generator=generator, dtype=torch.int16)
        data_path.write_bytes(tokens.numpy().tobytes())
    tokenizer = data_dir / "tokenizer.json"
    tokenizer.write_text("{}", encoding="utf-8")
    model = ModelConfig(
        layers=2,
        d_model=64,
        n_heads=4,
        n_kv_heads=1,
        head_dim=16,
        d_ffn=32,
        vocab=257,
        seq_len=16,
        attn_pattern=("gqa", "gqa"),
        weight_qat="ternary_native",
        lowbit_mode="off",
        activation_store="bf16",
        embed_rank=8,
        loop_passes=1,
        moe_experts=experts,
        moe_dispatch="capacity",
        moe_topk=1,
        moe_shared=1,
        moe_expert_ffn=8,
        moe_sg_top1=True,
    )
    train = TrainConfig(
        tokens=30 * 16,
        batch=1,
        lr=1e-3,
        warmup=0.1,
        schedule="wsd",
        min_lr_ratio=0.1,
        seed=7,
        out=data_dir / f"run_e{experts}",
        eval_batches=2,
        eval_every=30,
        ckpt_every=30,
        grad_clip=1.0,
        bytes_per_token=4.0,
        grad_checkpoint=False,
        cuda_graph=False,
        optimizer="adamw",
        weight_average=0.0,
        param_clip=4.0,
        max_file_mb=0.0,
    )
    return Config(
        model=model,
        data=DataConfig(train=data_path, heldout=data_path, tokenizer=tokenizer),
        train=train,
    )


def _audit(model: DormouseModel) -> dict[str, object]:
    model.eval()
    blocks = [block.mlp for block in model.blocks]
    for mlp in blocks:
        mlp.reset_usage()
    gate_samples: list[list[float]] = [[] for _ in blocks]

    def hook(index: int):
        def fn(module, inputs, output):
            with torch.no_grad():
                x = inputs[0]
                flat = x.reshape(-1, x.shape[-1])
                raw = module.router(flat)
                chosen = (raw + module.balance_bias).argmax(dim=-1, keepdim=True)
                gate = torch.sigmoid(raw).gather(1, chosen).reshape(-1)
                gate_samples[index].extend(gate.tolist())

        return fn

    handles = [mlp.register_forward_hook(hook(i)) for i, mlp in enumerate(blocks)]
    x = torch.randint(0, 257, (2, 16), generator=torch.Generator().manual_seed(3))
    y = torch.randint(0, 257, (2, 16), generator=torch.Generator().manual_seed(4))
    try:
        with torch.no_grad():
            model.loss(x, y)
    finally:
        for handle in handles:
            handle.remove()
    gates = [torch.tensor(values) for values in gate_samples]
    dead = [int((mlp.expert_hits == 0).sum()) for mlp in blocks]
    tokens = int(x.numel())
    hits_sum_ok = all(int(mlp.expert_hits.sum()) == tokens * mlp.top_k for mlp in blocks)
    model.zero_grad(set_to_none=True)
    model.train()
    loss = model.loss(x, y)
    loss.backward()
    router_grad_layers = 0
    router_nnz = []
    for block in model.blocks:
        grad = block.mlp.router.weight.grad
        if grad is not None and torch.isfinite(grad).all() and torch.count_nonzero(grad) > 0:
            router_grad_layers += 1
        router_nnz.append(int(torch.count_nonzero(grad)) if grad is not None else 0)
    bias_norms = [float(mlp.balance_bias.norm()) for mlp in blocks]
    return {
        "router_grad_layers": f"{router_grad_layers}/{len(blocks)}",
        "router_grad_nnz_min": min(router_nnz),
        "gate_std_min": round(min(float(g.std()) for g in gates), 6),
        "gate_mean": round(statistics.mean(float(g.mean()) for g in gates), 6),
        "dead_max": max(dead),
        "hits_sum_ok": hits_sum_ok,
        "bias_norm_min": round(min(bias_norms), 6),
        "bias_norm_max": round(max(bias_norms), 6),
        "final_loss": round(float(loss.detach()), 4),
    }


def main() -> None:
    result: dict[str, object] = {}
    print("== 650M meta shapes ==")
    meta_650: dict[str, dict[str, int]] = {}
    for name, cfg in _shapes_650():
        model = _meta_model(cfg)
        total = sum(p.numel() for p in model.parameters())
        active = _active_params(model, cfg.moe_topk)
        meta_650[name] = {"total": total, "active": active}
        print(f"650M {name}: total={total} active={active}")
    result["meta_650"] = meta_650

    print("== 191M meta shapes ==")
    meta_191: dict[str, dict[str, object]] = {}
    dense = _meta_model(_shapes_191()[0][1])
    dense_active = _active_params(dense, 1)
    for name, cfg in _shapes_191():
        model = _meta_model(cfg)
        total = sum(p.numel() for p in model.parameters())
        active = _active_params(model, 1)
        steps = round(800 * dense_active / active)
        meta_191[name] = {"total": total, "active": active, "isoflop_steps_6n": steps}
        print(f"191M {name}: total={total} active={active} steps_for_dense800={steps}")
    result["meta_191"] = meta_191

    print("== 30-step CPU dry-runs E=64/128/256 ==")
    dry: dict[str, object] = {}
    with tempfile.TemporaryDirectory(dir="/tmp/opencode", prefix="sgtop1-s0-") as tmp:
        data_dir = Path(tmp)
        for experts in (64, 128, 256):
            config = _dry_run_config(experts, data_dir)
            validate(config)
            trainer = Trainer(config, steps=30, device="cpu")
            trainer.run()
            events = [
                json.loads(line)
                for line in (config.train.out / "run.jsonl").read_text().splitlines()
            ]
            steps = [event for event in events if event.get("kind") == "step"]
            evals = [event for event in events if event.get("kind") == "eval"]
            model = trainer.model
            assert model is not None
            row: dict[str, object] = {
                "steps": len(steps),
                "median_step_s": round(statistics.median(float(s["step_s"]) for s in steps), 4),
                "eval_loss": evals[-1]["loss"] if evals else None,
                "eval_bpb": evals[-1]["bpb"] if evals else None,
            }
            row.update(_audit(model))
            dry[f"E{experts}"] = row
            print(json.dumps({"E": experts, **row}, sort_keys=True))
    result["dry_run"] = dry
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
