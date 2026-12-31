#!/usr/bin/env python3
"""191M-class screen: KDA vs MSA2-lite mixes on the 12-layer e64_l192 base.

Base: research/latentmoe/e64_l192_sign_retest.toml (12L, d_model 768,
attn_pattern kda,kda,gqa x4 = 8 KDA + 4 GQA, latent MoE E64 ell192,
ternary_native + nvfp4, paired_init).

The 650M recipe has 15 layers (10 KDA + 5 GQA); this 191M proxy has 12 layers
(8 KDA + 4 GQA). Arms replace selected attention slots with MSA2-lite while
keeping every other parameter and the paired init identical:

  control  : 8 KDA + 4 GQA (base, no MSA2)
  gqa_msa2 : 8 KDA + 4 MSA2              (GQA slots 2,5,8,11 -> MSA2)
  mix_half : 4 KDA + 4 MSA2 + 4 GQA      (KDA slots 1,4,7,10 -> MSA2)
  kda_msa2 : 0 KDA + 8 MSA2 + 4 GQA      (all 8 KDA slots -> MSA2)
  all_msa2 : 0 KDA + 0 GQA + 12 MSA2     (all slots -> MSA2)

MSA2-lite geometry scaled to d_model 768: shared-KV MQA Hq=3, head_dim=256,
d_rope=64, dv=192, indexer H_I=8, d_I=64, block 64, pool 4, top_k 16,
2-layer stopgrad lookahead residual, KL coefficient 0.1.

Run on one GPU under the shared lock:

  flock /tmp/opencode/gpu_opt.lock bash -c \
    'PYTHONPATH=src:../core/src:../dormouse-kernels/src \\
     .venv/bin/python research/kda_mix_screen.py --arm control --seed 0 --seq 2048 --steps 4000'

JSON lands in research/EXP-KDA-MIX-<arm>-s<seed>-seq<seq>.json.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import statistics
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import torch
from dormouse_core.counters import Counters

from dormouse_train.config import Config, ModelConfig
from dormouse_train.config_load import load_config
from dormouse_train.config_validate import validate
from dormouse_train.data.bin import TokenBin
from dormouse_train.eval.bpb import bpb, heldout_bytes_per_token, heldout_loss
from dormouse_train.model import fused, lowbit, quant, tsct
from dormouse_train.model.block import Block
from dormouse_train.model.gqa import GQA
from dormouse_train.model.kda import KDA
from dormouse_train.model.model import DormouseModel
from dormouse_train.model.msa2 import MSA2Attention
from dormouse_train.model.name_seed import seeded_init
from dormouse_train.train import trainer as trainer_module
from dormouse_train.train.graph import GraphStep
from dormouse_train.train.trainer import Trainer

BASE_CFG = "/home/sehaxe/dormouse2/wt-v3/research/latentmoe/e64_l192_sign_retest.toml"
TRAIN_BIN = "/home/sehaxe/dormouse2/train/data-pretrain-bound/train.bin"
HELDOUT_BIN = "/home/sehaxe/dormouse2/train/data-eval-contract/heldout.bin"
TOKENIZER = "/home/sehaxe/dormouse2/wt-v3/tokenizer32k_special.json"

#: GQA slots in the 12-layer kda,kda,gqa x4 pattern.
GQA_SLOTS = (2, 5, 8, 11)
#: KDA slots in the same pattern.
KDA_SLOTS = (0, 1, 3, 4, 6, 7, 9, 10)
#: Half of the KDA slots (second KDA in each triplet).
HALF_KDA_SLOTS = (1, 4, 7, 10)
ALL_SLOTS = tuple(range(12))

ARM_LAYERS: dict[str, tuple[int, ...]] = {
    "control": (),
    "gqa_msa2": GQA_SLOTS,
    "mix_half": HALF_KDA_SLOTS,
    "kda_msa2": KDA_SLOTS,
    "all_msa2": ALL_SLOTS,
}
ARM_COUNTS: dict[str, dict[str, int]] = {}
for _arm, _msa in ARM_LAYERS.items():
    _msa_set = set(_msa)
    ARM_COUNTS[_arm] = {
        "kda": sum(i not in _msa_set for i in KDA_SLOTS),
        "gqa": sum(i not in _msa_set for i in GQA_SLOTS),
        "msa2": len(_msa),
    }

SCREEN_OPTS: dict[str, Any] = {
    "arm": "control",
    "layers": (),
    "top_k": 16,
    "kl_coeff": 0.0,
    "unckpt_attn": "all",
    "unckpt_mlp": "msa2",
}

INIT_STD = 0.02


def _skip_save(*args: Any, **kwargs: Any) -> None:
    return None


def _patch_block_residual(block: Block, index: int, residuals: list[torch.Tensor | None]) -> None:
    """Record pre-MoE residual `x + attn` for the 2-layer indexer lookahead."""

    def parts(
        x: torch.Tensor,
        counters: Counters | None,
        state0: torch.Tensor | None,
        attn_in: torch.Tensor | None,
        mlp_in: torch.Tensor | None,
        positions: torch.Tensor | None,
        carry: bool = False,
        attn_mask: torch.Tensor | None = None,
        n_visual: int = 0,
    ) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        attn_src = x if attn_in is None else attn_in
        attn_out, state = block._branch(
            block.norm1(attn_src, counters),
            counters,
            state0,
            positions,
            carry,
            attn_mask,
            n_visual,
        )
        residual: torch.Tensor | None = None
        if mlp_in is None:
            residual, normed = fused.residual_norm(
                x, attn_out, block.norm2.weight, block.norm2.eps, counters
            )
        else:
            normed = block.norm2(mlp_in, counters)
        pre_moe = residual if residual is not None else x + attn_out.to(x.dtype)
        residuals[index] = pre_moe.detach()
        mlp_out = cast(torch.Tensor, block.mlp(normed, counters))
        return residual, attn_out, mlp_out, state

    block._parts = parts  # type: ignore[method-assign]


class KDAMixModel(DormouseModel):
    """DormouseModel whose MSA2 slots replace KDA and/or GQA attention blocks."""

    def __init__(
        self,
        config: ModelConfig,
        *,
        grad_checkpoint: bool = False,
        init_seed: int = 0,
        paired_init: bool = False,
    ) -> None:
        super().__init__(
            config,
            grad_checkpoint=grad_checkpoint,
            init_seed=init_seed,
            paired_init=paired_init,
        )
        layers = tuple(SCREEN_OPTS.get("layers", ()))
        self._msa2_layers = layers
        self.multi_head_attn_dummy: Any = None
        if not layers:
            return
        if (
            config.attnres
            or int(config.loop_passes) != 1
            or int(config.sleep_chunks) > 1
            or config.loop_scan
            or int(config.gqa_window) != 0
        ):
            raise ValueError(
                "KDA mix screen requires attnres=false, loop_passes=1, "
                "sleep_chunks<=1, loop_scan=false, gqa_window=0"
            )
        residuals: list[torch.Tensor | None] = [None] * config.layers
        self._msa2_residuals = residuals
        write_std = INIT_STD / (2.0 * config.layers) ** 0.5
        top_k = int(SCREEN_OPTS.get("top_k", 16))
        kl_coeff = float(SCREEN_OPTS.get("kl_coeff", 0.0))
        for index in layers:
            block = self.blocks[index]
            if not isinstance(block.attn, (KDA, GQA)):
                raise ValueError(f"MSA2 slot {index} is neither KDA nor GQA: {type(block.attn)}")
            block_cfg = (
                replace(config, weight_qat=config.hi_precision_qat)
                if index < config.hi_precision_blocks
                else config
            )
            with seeded_init(init_seed, f"blocks.{index}.attn", enabled=paired_init):
                attn = MSA2Attention(
                    config.d_model,
                    head_dim=256,
                    d_rope=64,
                    dv=192,
                    n_index_heads=8,
                    d_index=64,
                    block_size=64,
                    top_k=top_k,
                    pool_window=4,
                    max_seq=config.seq_len,
                    write_std=write_std,
                    kl_coeff=kl_coeff,
                    layer_index=index,
                )
                if block_cfg.weight_qat == "ternary_native":
                    quant.native_ternarize(attn)
                elif block_cfg.weight_qat == "int4_native":
                    lowbit.native_int4ize(attn)
                elif block_cfg.weight_qat == "nvfp4":
                    lowbit.native_nvfp4ize(attn)
                elif block_cfg.weight_qat != "none":
                    raise ValueError(f"unsupported weight_qat={block_cfg.weight_qat!r}")
                tsct.native_ternarize(attn, bits=block_cfg.factor_bits)
            attn._set_residuals(residuals)
            block.attn = attn
        for index, block in enumerate(self.blocks):
            block._layer_index = index
            block._residual_tap = residuals
            _patch_block_residual(block, index, residuals)


def _kda_layer_flops(
    d_model: int, n_heads: int, head_dim: int, n_kv_heads: int
) -> dict[str, float]:
    """Per-token forward FLOPs for one KDA layer (projection GEMMs + delta core)."""
    d_kv = n_heads * head_dim
    d_kv_kv = n_kv_heads * head_dim
    c_lat = 64
    # LatentProjections: q_lat, q_up, kv_lat, kv_up (c_lat=64 < d_model=768).
    proj_params = (
        d_model * c_lat
        + c_lat * d_kv
        + d_model * c_lat
        + c_lat * 2 * d_kv_kv
        + d_model * d_kv  # gate
        + d_model * n_heads  # beta
        + d_model * head_dim  # a_down
        + head_dim * d_kv  # a_up
        + d_kv * d_model  # output proj
        + (d_kv + 2 * d_kv_kv) * 4  # depthwise short conv
    )
    proj_flops = 2.0 * proj_params
    # Delta-rule state read/update: 4 * H * d_k * d_v per token (O(1) in seq).
    core_flops = 4.0 * n_heads * head_dim * head_dim
    return {
        "kda_proj": proj_flops,
        "kda_core": core_flops,
        "kda_total": proj_flops + core_flops,
    }


def _layer_flops(d_model: int, seq: int, top_k: int, arm: str) -> dict[str, float]:
    """Per-token forward FLOPs by mechanism and arm (forward only)."""
    hq = d_model // 256
    dh, dv = 256, 192
    hi, di, block, pool = 8, 64, 64, 4
    kda = _kda_layer_flops(d_model, d_model // 64, 64, 2)
    gqa_proj = 2.0 * (d_model * d_model * 2 + 2 * d_model * 2 * 64)
    gqa_attn = 4.0 * 12 * 64 * seq
    gqa_total = gqa_proj + gqa_attn
    msa_proj = 2.0 * (
        d_model * d_model + d_model * dh + hq * dv * d_model + d_model * hi * di + d_model * di
    )
    t = min(top_k * block, seq)
    msa_main = 2.0 * hq * dh * t + 2.0 * hq * dv * t
    msa_index = 2.0 * hi * di * (seq // pool)
    msa_total = msa_proj + msa_main + msa_index
    counts = ARM_COUNTS[arm]
    return {
        "kda_total_layer": kda["kda_total"],
        "gqa_total_layer": gqa_total,
        "msa_total_layer": msa_total,
        "gqa_proj": gqa_proj,
        "gqa_attn": gqa_attn,
        "msa_proj": msa_proj,
        "msa_main": msa_main,
        "msa_index": msa_index,
        "arm_kda": kda["kda_total"] * counts["kda"],
        "arm_gqa": gqa_total * counts["gqa"],
        "arm_msa2": msa_total * counts["msa2"],
        "arm_total": (
            kda["kda_total"] * counts["kda"]
            + gqa_total * counts["gqa"]
            + msa_total * counts["msa2"]
        ),
    }


def _state_bytes(d_model: int, seq: int, arm: str) -> dict[str, Any]:
    """Decode KV/state bytes for one arm (bf16 KV, fp32 KDA S, bf16 conv carry)."""
    n_heads = d_model // 64
    n_kv_heads = 2
    head_dim = 64
    d_kv = n_heads * head_dim
    d_kv_kv = n_kv_heads * head_dim
    counts = ARM_COUNTS[arm]
    kda_layer = (
        n_heads * head_dim * head_dim * 4  # S fp32 [H, d, d]
        + 3 * (d_kv + 2 * d_kv_kv) * 2  # conv carry width-1, bf16
    )
    gqa_kv_per_tok_layer = n_kv_heads * 2 * head_dim * 2  # K,V bf16
    msa2_kv_per_tok_layer = (256 + 64 // 4) * 2  # shared c 256 + pooled index key 16, bf16
    kv_per_tok = counts["gqa"] * gqa_kv_per_tok_layer + counts["msa2"] * msa2_kv_per_tok_layer
    total_seq = counts["kda"] * kda_layer + seq * kv_per_tok
    return {
        "counts": counts,
        "kda_state_bytes_per_layer": float(kda_layer),
        "kda_state_bytes_total": float(counts["kda"] * kda_layer),
        "kv_bytes_per_token_seq": float(kv_per_tok),
        "kv_state_bytes_at_seq": float(total_seq),
        "kv_state_mib_at_seq": round(total_seq / (1024 * 1024), 3),
    }


def make_config(arm: str, seed: int, steps: int, seq: int, top_k: int, out_dir: str) -> Config:
    if arm not in ARM_LAYERS:
        raise ValueError(f"unknown arm {arm!r}")
    cfg = load_config(BASE_CFG)
    if seq % 64:
        raise ValueError("seq must be a multiple of 64")
    pack_docs = 8192 // seq
    if pack_docs < 1 or pack_docs * seq != 8192:
        raise ValueError("seq must divide 8192 (2048 or 8192 screen windows)")
    unckpt_mlp = str(SCREEN_OPTS.get("unckpt_mlp", ""))
    if unckpt_mlp == "msa2":
        unckpt_mlp = ",".join(str(i) for i in SCREEN_OPTS.get("layers", ()))
    m = replace(
        cfg.model,
        seq_len=seq,
        unckpt_attn=SCREEN_OPTS.get("unckpt_attn", ""),
        unckpt_mlp=unckpt_mlp,
    )
    d = replace(
        cfg.data,
        train=Path(TRAIN_BIN),
        heldout=Path(HELDOUT_BIN),
        tokenizer=Path(TOKENIZER),
        dtype="uint16",
    )
    t = replace(
        cfg.train,
        tokens=steps * 8192,
        batch=1,
        pack_docs=pack_docs,
        lr=1e-5,
        warmup=0.02,
        schedule="wsd",
        min_lr_ratio=0.1,
        seed=seed,
        paired_init=True,
        out=Path(out_dir),
        eval_batches=16,
        eval_every=500,
        ckpt_every=10**9,
        grad_clip=1.0,
        param_clip=4.0,
        param_clip_decay=0.99,
        weight_average=0.0,
        bytes_per_token=4.5897693997071745,
        grad_checkpoint=True,
        cuda_graph=True,
        shadow_dtype="bf16",
        optimizer="adamw8bit",
        max_file_mb=0.0,
    )
    config = Config(model=m, data=d, train=t)
    validate(config)
    _ = top_k
    return config


def _parse_journal(out_dir: Path) -> tuple[list[dict[str, Any]], list[float], float]:
    evals: list[dict[str, Any]] = []
    steps: list[float] = []
    peak = 0.0
    path = out_dir / "run.jsonl"
    if not path.exists():
        return evals, steps, peak
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        kind = rec.get("kind")
        if kind == "eval":
            evals.append(
                {
                    "step": rec.get("step"),
                    "bpb": rec.get("bpb"),
                    "loss": rec.get("loss"),
                    "counters": rec.get("counters"),
                }
            )
            peak = max(peak, float(rec.get("peak_gib") or 0.0))
        elif kind == "step" and rec.get("step_s") is not None:
            steps.append(float(rec["step_s"]))
    return evals, steps, peak


def run(args: argparse.Namespace) -> None:
    layers = ARM_LAYERS[args.arm]
    top_k = args.top_k or (8 if args.seq <= 4096 else 16)
    SCREEN_OPTS.update(
        arm=args.arm,
        layers=layers,
        top_k=top_k,
        kl_coeff=args.kl_coeff,
        unckpt_attn=args.unckpt_attn,
        unckpt_mlp=args.unckpt_mlp,
    )
    args.top_k = top_k
    out_dir = Path(
        args.out_dir or f"/tmp/opencode/kda_mix_screen/runs/{args.arm}_s{args.seed}_seq{args.seq}"
    )
    if out_dir.exists() and not args.keep_out:
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    config = make_config(args.arm, args.seed, args.steps, args.seq, args.top_k, str(out_dir))

    for _sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(_sig, signal.SIG_IGN)
    from dormouse_train.train import stopflag as _stopflag

    _stopflag.armed = lambda flag: None  # type: ignore[assignment]

    orig_model = trainer_module.DormouseModel
    orig_save = trainer_module.save
    orig_wire = trainer_module.wire
    orig_report = GraphStep._report_replay

    def wire_wrap(cfg: Config, model: DormouseModel, **kw: Any) -> Counters:
        counters = orig_wire(cfg, model, **kw)
        if layers:
            counters.enable(
                "msa2",
                counter="msa2_fwd",
                why="every MSA2 layer must report its per-forward application",
            )
        return counters

    def report_wrap(self: GraphStep, counters: Counters) -> None:
        orig_report(self, counters)
        n = sum(isinstance(b.attn, MSA2Attention) for b in self.model.blocks)
        if n:
            counters.count("msa2_fwd", n * self.tokens)

    trainer_module.DormouseModel = lambda cfg, **kw: KDAMixModel(cfg, **kw)  # type: ignore[assignment]
    trainer_module.save = _skip_save  # type: ignore[assignment]
    trainer_module.wire = wire_wrap  # type: ignore[assignment]
    GraphStep._report_replay = report_wrap  # type: ignore[method-assign]
    began = time.time()
    try:
        trainer = Trainer(config, device="cuda")
        trainer.run()
    finally:
        trainer_module.DormouseModel = orig_model
        trainer_module.save = orig_save
        trainer_module.wire = orig_wire
        GraphStep._report_replay = orig_report
    wall_s = time.time() - began
    model = trainer.model
    assert model is not None

    records = [
        json.loads(line)
        for line in (out_dir / "run.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    stopped = any(rec.get("kind") == "stop" for rec in records)
    ended = any(rec.get("kind") == "end" for rec in records)
    evals_raw, step_times, peak_gib = _parse_journal(out_dir)
    if stopped or not ended or len(step_times) < args.steps:
        raise RuntimeError(
            f"run stopped early: stop={stopped} end={ended} steps={len(step_times)}/{args.steps}"
        )

    held = TokenBin(config.data.heldout, config.data.dtype)
    bytes_per_token = heldout_bytes_per_token(config.data.heldout, config.train.bytes_per_token)
    max_batches = len(held) // (config.model.seq_len + 1)
    final_batches = min(args.final_eval_batches, max_batches)
    final_loss = heldout_loss(
        model,
        held,
        batches=final_batches,
        batch=1,
        seq_len=config.model.seq_len,
        seed=args.seed,
        device="cuda",
    )
    final_bpb = bpb(final_loss, bytes_per_token)

    total_params = sum(p.numel() for p in model.parameters())
    block_params = sum(p.numel() for n, p in model.named_parameters() if n.startswith("blocks."))
    attn_params = sum(
        p.numel() for n, p in model.named_parameters() if n.startswith("blocks.") and ".attn." in n
    )
    n_msa2 = sum(isinstance(b.attn, MSA2Attention) for b in model.blocks)
    n_kda = sum(isinstance(b.attn, KDA) for b in model.blocks)
    n_gqa = sum(isinstance(b.attn, GQA) for b in model.blocks)
    evals = [{"step": e["step"], "bpb": e["bpb"], "loss": e["loss"]} for e in evals_raw]
    tail = step_times[-200:] if len(step_times) >= 200 else step_times
    last_counters = (evals_raw[-1].get("counters") or {}) if evals_raw else {}
    msa2_counter = last_counters.get("msa2_fwd")
    result: dict[str, Any] = {
        "arm": args.arm,
        "seed": args.seed,
        "seq": args.seq,
        "steps": args.steps,
        "tokens": args.steps * 8192,
        "top_k": args.top_k,
        "kl_coeff": args.kl_coeff,
        "msa2_layers": list(layers),
        "layers_kda": n_kda,
        "layers_gqa": n_gqa,
        "layers_msa2": n_msa2,
        "params_total": total_params,
        "params_blocks": block_params,
        "params_attention": attn_params,
        "flops": _layer_flops(config.model.d_model, args.seq, args.top_k, args.arm),
        "state": _state_bytes(config.model.d_model, args.seq, args.arm),
        "heldout": HELDOUT_BIN,
        "bytes_per_token": bytes_per_token,
        "final_eval_batches": final_batches,
        "final_eval_tokens": final_batches * config.model.seq_len,
        "final_loss": round(float(final_loss), 6),
        "final_bpb": round(float(final_bpb), 6),
        "evals_16": evals,
        "median_step_s_last200": round(statistics.median(tail), 4) if tail else None,
        "mean_step_s_last200": round(sum(tail) / len(tail), 4) if tail else None,
        "ms_per_step_last200": round(statistics.median(tail) * 1000.0, 2) if tail else None,
        "wall_s": round(wall_s, 2),
        "peak_gib": peak_gib,
        "cuda_graph": bool(config.train.cuda_graph),
        "grad_checkpoint": bool(config.train.grad_checkpoint),
        "counter_msa2_last_eval": msa2_counter,
        "counters_last_eval_mix": {
            k: v
            for k, v in last_counters.items()
            if k in ("msa2_fwd", "kda_fwd", "kda_bwd", "graph_replay", "fwd", "bwd")
        },
        "code": {
            "trainer_head": os.popen("git -C /home/sehaxe/dormouse2/wt-v3 rev-parse HEAD")
            .read()
            .strip(),
        },
    }
    suffix = f"_{args.tag}" if args.tag else ""
    out_json = (
        Path(args.json_dir) / f"EXP-KDA-MIX-{args.arm}-s{args.seed}-seq{args.seq}{suffix}.json"
    )
    out_json.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print("RESULT " + json.dumps(result), flush=True)


def selftest() -> None:
    assert sum(len(v) for v in ARM_LAYERS.values()) > 0
    for arm, layers in ARM_LAYERS.items():
        assert len(set(layers)) == len(layers), arm
        assert all(0 <= i < 12 for i in layers), arm
        counts = ARM_COUNTS[arm]
        assert counts["kda"] + counts["gqa"] + counts["msa2"] == 12, arm
    assert ARM_COUNTS["control"] == {"kda": 8, "gqa": 4, "msa2": 0}
    assert ARM_COUNTS["gqa_msa2"] == {"kda": 8, "gqa": 0, "msa2": 4}
    assert ARM_COUNTS["mix_half"] == {"kda": 4, "gqa": 4, "msa2": 4}
    assert ARM_COUNTS["kda_msa2"] == {"kda": 0, "gqa": 4, "msa2": 8}
    assert ARM_COUNTS["all_msa2"] == {"kda": 0, "gqa": 0, "msa2": 12}

    torch.manual_seed(0)
    d_model, seq = 256, 192
    attn = MSA2Attention(
        d_model,
        head_dim=256,
        d_rope=64,
        dv=192,
        n_index_heads=8,
        d_index=64,
        block_size=64,
        top_k=2,
        pool_window=4,
        max_seq=256,
        kl_coeff=0.1,
        layer_index=2,
    )
    x = torch.randn(2, seq, d_model)
    attn.train()
    y = attn(x, window=0, attn_mask=None)
    assert y.shape == x.shape and attn.last_aux is not None
    for kwargs, needle in (
        ({"window": 256}, "window"),
        ({"attn_mask": torch.zeros(1)}, "mask"),
        ({"positions": torch.arange(seq)[None, :]}, "positions"),
    ):
        try:
            attn(x, **kwargs)
        except Exception as exc:
            assert needle in str(exc), exc
        else:
            raise AssertionError(f"expected refusal for {kwargs}")
    print("selftest OK", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=tuple(ARM_LAYERS), default="control")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--seq", type=int, default=2048)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--kl-coeff", type=float, default=0.0)
    parser.add_argument("--unckpt-attn", default="all", help="comma 0-based layer indices or all")
    parser.add_argument(
        "--unckpt-mlp", default="msa2", help="comma 0-based layer indices, all, or msa2"
    )
    parser.add_argument("--final-eval-batches", type=int, default=64)
    parser.add_argument("--out-dir", default="")
    parser.add_argument("--json-dir", default="research")
    parser.add_argument("--tag", default="")
    parser.add_argument("--keep-out", action="store_true")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        selftest()
        return
    run(args)


if __name__ == "__main__":
    main()
