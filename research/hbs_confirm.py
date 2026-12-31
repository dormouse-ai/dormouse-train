#!/usr/bin/env python3
"""HBS-FFN token-level confirm runner (191M-class, BPE vocab 32773).

Builds the LPT / shuffled current-token maps over data-pretrain-bound/train.bin,
builds the real DormouseModel through Trainer with a runner-injected static map,
and trains one arm without checkpoints (trainer.save patched to no-op).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from dormouse_train.config import Config, DataConfig, ModelConfig, TrainConfig
from dormouse_train.config_load import load_config
from dormouse_train.config_validate import validate
from dormouse_train.train import trainer as trainer_module
from dormouse_train.train.trainer import Trainer

TRAIN_BIN = "/home/sehaxe/dormouse2/train/data-pretrain-bound/train.bin"
HELDOUT_BIN = "/home/sehaxe/dormouse2/train/data-eval-contract/heldout.bin"
TOKENIZER = "/home/sehaxe/dormouse2/wt-v3/tokenizer32k_special.json"
BASE_CFG = "/home/sehaxe/dormouse2/wt-v3/research/sgtop1/dense.toml"
MAP_CACHE = Path("/tmp/opencode/hbs_maps.npz")


def token_freqs() -> np.ndarray:
    cached = Path("/tmp/opencode/token_freqs.npy")
    if cached.exists():
        return np.load(cached)
    data = np.memmap(TRAIN_BIN, dtype=np.uint16, mode="r")
    cnt = np.zeros(32773, dtype=np.int64)
    for i in range(0, len(data), 20_000_000):
        cnt += np.bincount(data[i : i + 20_000_000], minlength=32773)
    f = cnt.astype(np.float64) / float(len(data))
    np.save(cached, f)
    return f


def lpt_map(freqs: np.ndarray, E: int) -> np.ndarray:
    order = np.argsort(-freqs, kind="stable")
    loads = np.zeros(E, dtype=np.float64)
    g = np.empty(len(freqs), dtype=np.int64)
    for b in order:
        j = int(np.argmin(loads))
        g[int(b)] = j
        loads[j] += freqs[int(b)]
    return g


def shuffled_map(base: np.ndarray, E: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    counts = np.bincount(base, minlength=E)
    allb = np.concatenate([np.where(base == e)[0] for e in range(E)])
    rng.shuffle(allb)
    g = np.empty(len(base), dtype=np.int64)
    pos = 0
    for e in range(E):
        k = int(counts[e])
        g[allb[pos : pos + k]] = e
        pos += k
    return g


def get_maps() -> dict[str, np.ndarray]:
    f = token_freqs()
    if MAP_CACHE.exists():
        z = np.load(MAP_CACHE)
        maps = {k: z[k] for k in z.files}
    else:
        maps = {}
    if "lpt16" not in maps:
        maps["lpt16"] = lpt_map(f, 16)
    if "lpt32" not in maps:
        maps["lpt32"] = lpt_map(f, 32)
    if "shuf16" not in maps:
        maps["shuf16"] = shuffled_map(maps["lpt16"], 16, seed=0)
    if "shuf32" not in maps:
        maps["shuf32"] = shuffled_map(maps["lpt32"], 32, seed=0)
        np.savez(MAP_CACHE, **maps)
    if "lpt64" not in maps:
        maps["lpt64"] = lpt_map(f, 64)
        maps["shuf64"] = shuffled_map(maps["lpt64"], 64, seed=0)
        np.savez(MAP_CACHE, **maps)
    return maps


def map_stats(g: np.ndarray, f: np.ndarray, E: int) -> dict:
    loads = np.zeros(E, dtype=np.float64)
    np.add.at(loads, g, f)
    return {
        "load_max_ratio": float(loads.max() * E),
        "load_min_ratio": float(loads.min() * E),
        "dead": int((loads == 0).sum()),
    }


def make_config(arm: str, seed: int, steps: int, eval_batches: int, shuf_eager: bool):
    cfg = load_config(BASE_CFG)
    m = cfg.model
    t = cfg.train
    d = cfg.data
    if arm == "dense":
        m = dataclasses.replace(
            m,
            moe_experts=1,
            moe_topk=1,
            moe_shared=1,
            moe_expert_ffn=0,
            moe_hbs=False,
            moe_dispatch="capacity",
            moe_capacity=8192,
        )
        graph = True
    elif arm in ("dense_small", "dense_small16", "dense_small32", "dense_small64"):
        ff = {"dense_small": 3072, "dense_small16": 3072, "dense_small32": 1536,
              "dense_small64": 768}[arm]
        m = dataclasses.replace(
            m,
            moe_experts=0,
            moe_hbs=False,
            moe_dispatch="eager",
            moe_capacity=0,
            d_ffn=ff,
        )
        graph = True
    elif arm == "hbs16":
        # Local unigram skew (one random 8k window reached 847/512 on an LPT bucket)
        # overflows any capacity slot count that keeps FLOP savings; eager dispatch
        # processes exact rows, no drops and no padding, same as the byte-screen
        # grouped gather.
        m = dataclasses.replace(
            m,
            moe_experts=16,
            moe_topk=1,
            moe_shared=0,
            moe_expert_ffn=3072,
            moe_hbs=True,
            moe_dispatch="eager",
            moe_capacity=0,
        )
        graph = False
    elif arm == "hbs32":
        m = dataclasses.replace(
            m,
            moe_experts=32,
            moe_topk=1,
            moe_shared=0,
            moe_expert_ffn=1536,
            moe_hbs=True,
            moe_dispatch="eager",
            moe_capacity=0,
        )
        graph = False
    elif arm == "hbs32_shuf":
        m = dataclasses.replace(
            m,
            moe_experts=32,
            moe_topk=1,
            moe_shared=0,
            moe_expert_ffn=1536,
            moe_hbs=True,
            moe_dispatch="eager",
            moe_capacity=0,
        )
        graph = False
    elif arm in ("hbs64", "hbs64_shuf"):
        m = dataclasses.replace(
            m,
            moe_experts=64,
            moe_topk=1,
            moe_shared=0,
            moe_expert_ffn=768,
            moe_hbs=True,
            moe_dispatch="eager",
            moe_capacity=0,
        )
        graph = False
    elif arm == "hbs16_shuf":
        m = dataclasses.replace(
            m,
            moe_experts=16,
            moe_topk=1,
            moe_shared=0,
            moe_expert_ffn=3072,
            moe_hbs=True,
            moe_dispatch="eager",
            moe_capacity=0,
        )
        graph = False
    elif arm == "hbs16_shuf_cap":
        m = dataclasses.replace(
            m,
            moe_experts=16,
            moe_topk=1,
            moe_shared=0,
            moe_expert_ffn=3072,
            moe_hbs=True,
            moe_dispatch="capacity",
            moe_capacity=912,
        )
        graph = True
    else:
        raise ValueError(arm)
    d = dataclasses.replace(
        d, train=Path(TRAIN_BIN), heldout=Path(HELDOUT_BIN), tokenizer=Path(TOKENIZER)
    )
    out = Path(f"/tmp/opencode/hbs_confirm/runs/{arm}_s{seed}")
    t = dataclasses.replace(
        t,
        tokens=steps * 8192,
        seed=seed,
        out=out,
        eval_batches=eval_batches,
        eval_every=steps,
        ckpt_every=steps,
        weight_average=0.0,
        param_clip=0.0,
        cuda_graph=graph,
        max_file_mb=0.0,
    )
    new = Config(model=m, data=d, train=t)
    validate(new)
    return new


class HBSTrainer(Trainer):
    def __init__(self, *args, hbs_map: torch.Tensor | None = None, **kwargs):
        self._hbs_map = hbs_map
        super().__init__(*args, **kwargs)

    def build(self, total):
        model, optimizer, clip, average, engine = super().build(total)
        if self._hbs_map is not None:
            model.hbs_map.copy_(self._hbs_map.to(model.hbs_map.device))
        return model, optimizer, clip, average, engine


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--arm", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--eval_batches", type=int, default=64)
    p.add_argument("--shuf_eager", action="store_true")
    p.add_argument("--no_graph", action="store_true")
    p.add_argument("--no_ckpt", action="store_true")
    p.add_argument("--lowbit_off", action="store_true")
    p.add_argument("--json_dir", default="/home/sehaxe/dormouse2/wt-v3/research")
    p.add_argument("--tag", default="")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    freqs = token_freqs()
    maps = get_maps()
    if args.arm in ("hbs16", "hbs16_shuf", "hbs16_shuf_cap"):
        g = maps["shuf16"] if "shuf" in args.arm else maps["lpt16"]
        E = 16
    elif args.arm in ("hbs32", "hbs32_shuf"):
        g = maps["shuf32"] if "shuf" in args.arm else maps["lpt32"]
        E = 32
    elif args.arm in ("hbs64", "hbs64_shuf"):
        g = maps["shuf64"] if "shuf" in args.arm else maps["lpt64"]
        E = 64
    else:
        g = None
        E = 1
    config = make_config(args.arm, args.seed, args.steps, args.eval_batches, args.shuf_eager)
    if args.no_graph or args.no_ckpt or args.lowbit_off:
        train_changes = {}
        model_changes = {}
        if args.no_graph:
            train_changes["cuda_graph"] = False
        if args.no_ckpt:
            train_changes["grad_checkpoint"] = False
        if args.lowbit_off:
            model_changes["lowbit_mode"] = "off"
        config = Config(
            model=dataclasses.replace(config.model, **model_changes),
            data=config.data,
            train=dataclasses.replace(config.train, **train_changes),
        )
        validate(config)
    hbs_map = torch.from_numpy(g).to(torch.long) if g is not None else None
    trainer_module.save = lambda *a, **k: None  # type: ignore[assignment]

    t0 = time.time()
    trainer = HBSTrainer(config, device="cuda", hbs_map=hbs_map)
    trainer.run()
    wall_s = time.time() - t0
    model = trainer.model
    assert model is not None
    n_params = sum(p.numel() for p in model.parameters())
    moes = [b.mlp for b in model.blocks]
    dropped = int(sum(int(m.dropped) for m in moes if hasattr(m, "dropped")))
    hits = [m.expert_hits.detach().double() for m in moes if hasattr(m, "expert_hits")]
    hit_ratios = []
    dead = []
    for h in hits:
        tot = float(h.sum())
        if tot > 0:
            mean = tot / h.numel()
            hit_ratios.append(float(h.max()) / mean if mean else 0.0)
            dead.append(int((h == 0).sum()))
    # last eval record from journal
    journal = Path(config.train.out) / "run.jsonl"
    evals = []
    last_step = {}
    for line in journal.read_text().splitlines():
        rec = json.loads(line)
        if rec.get("kind") == "eval":
            evals.append(rec)
        if rec.get("kind") == "step" and rec.get("step") is not None:
            last_step = rec
    ev = evals[-1] if evals else {}
    peak_gib = max([float(e.get("peak_gib", 0.0)) for e in evals] or [0.0])
    lowbit_flops = int(ev.get("counters", {}).get("lowbit_flops", 0))
    tokens_seen = args.steps * 8192
    result = {
        "arm": args.arm,
        "seed": args.seed,
        "steps": args.steps,
        "tokens": tokens_seen,
        "params": n_params,
        "eval_batches": args.eval_batches,
        "eval_tokens": args.eval_batches * 2048,
        "heldout": HELDOUT_BIN,
        "heldout_bpb": ev.get("bpb"),
        "heldout_loss": ev.get("loss"),
        "last_train_loss": last_step.get("loss"),
        "wall_s": round(wall_s, 2),
        "peak_gib": peak_gib,
        "dropped": dropped,
        "expert_hit_load_max_ratio": max(hit_ratios) if hit_ratios else None,
        "expert_dead_zero_max": max(dead) if dead else None,
        "lowbit_flops": lowbit_flops,
        "lowbit_flops_per_token": lowbit_flops / tokens_seen if tokens_seen else None,
        "route_stats": map_stats(g, freqs, E) if g is not None else None,
        "config": {
            "moe_experts": config.model.moe_experts,
            "moe_shared": config.model.moe_shared,
            "moe_expert_ffn": config.model.moe_expert_ffn,
            "moe_capacity": config.model.moe_capacity,
            "moe_dispatch": config.model.moe_dispatch,
            "moe_hbs": config.model.moe_hbs,
            "cuda_graph": config.train.cuda_graph,
            "lr": config.train.lr,
            "warmup": config.train.warmup,
            "schedule": config.train.schedule,
            "min_lr_ratio": config.train.min_lr_ratio,
            "grad_checkpoint": config.train.grad_checkpoint,
            "optimizer": config.train.optimizer,
            "shadow_dtype": config.train.shadow_dtype,
        },
    }
    Path(args.json_dir).mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.tag}" if args.tag else ""
    out_json = Path(args.json_dir) / f"EXP-HBS-confirm-{args.arm}-s{args.seed}{suffix}.json"
    out_json.write_text(json.dumps(result, indent=1))
    print("RESULT " + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
