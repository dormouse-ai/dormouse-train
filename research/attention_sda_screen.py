"""191M-class attention screen: KDA per-channel control vs SDA group-16 decay.

Geometry follows research/ATTENTION-OWN-PLAN.md candidate C: 12 layers,
d_model 768, 12 heads / 2 kv, head_dim 64, d_ffn 3072, KDA/KDA/GQA x4,
vocab 32773, seq_len 2048, pack_docs 4 => 8192 tokens/step, ternary_native +
nvfp4, AttnRes P1, lr 1e-5 WSD, grad_checkpoint + cuda_graph, paired_init.
Train 4000 steps, eval 16 batches every 500 steps, final 64-window eval on the
eval-contract heldout. No checkpoints.

  flock /tmp/opencode/gpu_opt.lock bash -c \
    'PYTHONPATH=src:../core/src:../dormouse-kernels/src .venv/bin/python \
     research/attention_sda_screen.py --arm group16 --seed 0'
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path
from typing import Any

import torch

from dormouse_train.config import Config
from dormouse_train.config_load import load_config
from dormouse_train.config_validate import validate
from dormouse_train.data.bin import TokenBin
from dormouse_train.eval.bpb import bpb, heldout_bytes_per_token, heldout_loss
from dormouse_train.train import trainer as trainer_module
from dormouse_train.train.trainer import Trainer

BASE_CFG = "/home/sehaxe/dormouse2/wt-v3/research/sgtop1/dense.toml"
TRAIN_BIN = "/home/sehaxe/dormouse2/train/data-pretrain-bound/train.bin"
HELDOUT_BIN = "/home/sehaxe/dormouse2/train/data-eval-contract/heldout.bin"
TOKENIZER = "/home/sehaxe/dormouse2/wt-v3/tokenizer32k_special.json"


def _skip_save(*args: Any, **kwargs: Any) -> None:
    return None


def make_config(arm: str, seed: int, steps: int, out_dir: str) -> Config:
    if arm not in ("control", "group16"):
        raise ValueError(f"unknown arm {arm}")
    cfg = load_config(BASE_CFG)
    m = dataclasses.replace(
        cfg.model,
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
        kda_decay_groups=4 if arm == "group16" else 0,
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
        attnres=True,
        activation_store="bf16",
    )
    d = dataclasses.replace(
        cfg.data,
        train=Path(TRAIN_BIN),
        heldout=Path(HELDOUT_BIN),
        tokenizer=Path(TOKENIZER),
        dtype="uint16",
    )
    t = dataclasses.replace(
        cfg.train,
        tokens=steps * 8192,
        batch=1,
        pack_docs=4,
        lr=1e-5,
        warmup=0.02,
        schedule="wsd",
        min_lr_ratio=0.1,
        seed=seed,
        out=Path(out_dir),
        eval_batches=16,
        eval_every=500,
        ckpt_every=10**9,
        grad_clip=1.0,
        param_clip=0.0,
        param_clip_decay=0.99,
        weight_average=0.0,
        bytes_per_token=4.5897693997071745,
        grad_checkpoint=True,
        cuda_graph=True,
        shadow_dtype="bf16",
        optimizer="adamw8bit",
        max_file_mb=0.0,
        paired_init=True,
    )
    new = Config(model=m, data=d, train=t)
    validate(new)
    return new


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    return ordered[len(ordered) // 2] if ordered else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=("control", "group16"), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--final-eval-batches", type=int, default=64)
    parser.add_argument("--json-dir", default="research")
    parser.add_argument("--out-dir", default="")
    parser.add_argument("--tag", default="")
    args = parser.parse_args()

    out_dir = args.out_dir or f"/tmp/opencode/attn_sda_screen/runs/{args.arm}_s{args.seed}"
    config = make_config(args.arm, args.seed, args.steps, out_dir)
    torch.manual_seed(args.seed)
    trainer_module.save = _skip_save  # type: ignore[assignment]

    began = time.time()
    trainer = Trainer(config, device="cuda")
    trainer.run()
    wall_s = time.time() - began
    model = trainer.model
    assert model is not None

    held = TokenBin(config.data.heldout, config.data.dtype)
    bytes_per_token = heldout_bytes_per_token(config.data.heldout, config.train.bytes_per_token)
    final_loss = heldout_loss(
        model,
        held,
        batches=args.final_eval_batches,
        batch=1,
        seq_len=2048,
        seed=args.seed,
        device="cuda",
    )
    final_bpb = bpb(final_loss, bytes_per_token)

    journal = Path(out_dir) / "run.jsonl"
    evals: list[dict[str, Any]] = []
    step_times: list[float] = []
    peak_gib = 0.0
    counters_last: dict[str, Any] = {}
    for line in journal.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        kind = rec.get("kind")
        if kind == "eval":
            peak_gib = max(peak_gib, float(rec.get("peak_gib") or 0.0))
            counters_last = rec.get("counters") or {}
            evals.append(
                {
                    "step": rec.get("step"),
                    "bpb": rec.get("bpb"),
                    "loss": rec.get("loss"),
                    "alpha_clamped": counters_last.get("alpha_clamped"),
                    "kda_fla": counters_last.get("kda_fla"),
                }
            )
        elif kind == "step" and rec.get("step_s") is not None:
            step_times.append(float(rec["step_s"]))

    tail = step_times[-200:] if len(step_times) >= 200 else step_times
    result = {
        "arm": args.arm,
        "seed": args.seed,
        "steps": args.steps,
        "tokens": args.steps * 8192,
        "params": sum(p.numel() for p in model.parameters()),
        "kda_decay_groups": config.model.kda_decay_groups,
        "attnres": config.model.attnres,
        "heldout": HELDOUT_BIN,
        "bytes_per_token": bytes_per_token,
        "final_eval_batches": args.final_eval_batches,
        "final_eval_tokens": args.final_eval_batches * 2048,
        "final_bpb": round(final_bpb, 6),
        "final_loss": round(final_loss, 6),
        "evals": evals,
        "median_step_s_last200": round(_median(tail), 4) if tail else None,
        "mean_step_s_last200": round(sum(tail) / len(tail), 4) if tail else None,
        "wall_s": round(wall_s, 2),
        "peak_gib": peak_gib,
        "counters_last": {
            key: counters_last.get(key)
            for key in ("kda_fla", "kda_fwd", "kda_bwd", "alpha_clamped", "graph_replay")
        },
    }
    suffix = f"_{args.tag}" if args.tag else ""
    out_json = Path(args.json_dir) / f"EXP-ATTENTION-SDA-{args.arm}-s{args.seed}{suffix}.json"
    out_json.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print("RESULT " + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
