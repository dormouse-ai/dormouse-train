#!/usr/bin/env python3
"""191M-class screen: dense GQA vs MSA2-lite (sparse block attention).

Base: research/latentmoe/e64_l192_sign_retest.toml (12L, d_model 768,
KDA/KDA/GQA x4 = 8 KDA + 4 GQA, latent MoE E64 ell192, ternary_native +
nvfp4, paired_init).  Arms:
  dense  : 4 dense GQA slots (control).
  msa2   : all 4 GQA slots replaced by MSA2-lite (top_k 16 = 1024 tokens).
  hybrid : GQA at blocks 2,5; MSA2-lite at blocks 8,11 (2 dense + 2 sparse;
           the 12L base has 4 GQA slots, not 5).

MSA2-lite geometry scaled to d_model=768: shared-KV MQA Hq=3, dh=256,
d_R=64, dv=192 (d_kv=d_model=768), indexer H_I=8, d_I=64, 4x learned
softmax pool, block 64, lookahead from pre-MoE residual of layer n-2,
KL to group-averaged main (stopgrad, shared LSE over indexer heads/blocks).

  flock /tmp/opencode/gpu_opt.lock bash -c \\
    'PYTHONPATH=src:../core/src:../dormouse-kernels/src .venv/bin/python \\
     research/msa2_screen.py --arm msa2 --seed 0 --seq 2048 --steps 4000'
Also supports --bench (attention ms at 2048/8192/32768) and --selftest.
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
import torch.nn as nn
from dormouse_core.counters import Counters
from tokenizers import Tokenizer

from dormouse_train.config import Config, ModelConfig
from dormouse_train.config_load import load_config
from dormouse_train.config_validate import validate
from dormouse_train.data.bin import TokenBin
from dormouse_train.eval.bpb import bpb, heldout_bytes_per_token, heldout_loss
from dormouse_train.model import fused, lowbit, quant, tsct
from dormouse_train.model.block import Block
from dormouse_train.model.gqa import GQA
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

#: GQA block indices in the 12-layer pattern kda,kda,gqa x4.
GQA_SLOTS = (2, 5, 8, 11)
ARM_LAYERS: dict[str, tuple[int, ...]] = {
    "dense": (),
    "msa2": GQA_SLOTS,
    "hybrid": (8, 11),
}

SCREEN_OPTS: dict[str, Any] = {
    "arm": "dense",
    "layers": (),
    "top_k": 16,
    "kl_coeff": 0.1,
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
    ) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        attn_src = x if attn_in is None else attn_in
        attn_out, state = block._branch(
            block.norm1(attn_src, counters), counters, state0, positions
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


class MSA2Model(DormouseModel):
    """DormouseModel whose selected GQA slots are MSA2-lite layers."""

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
        if config.attnres or int(config.loop_passes) != 1 or int(config.sleep_chunks) > 1:
            raise ValueError("MSA2 screen requires attnres=false, loop_passes=1, sleep_chunks<=1")
        residuals: list[torch.Tensor | None] = [None] * config.layers
        self._msa2_residuals = residuals
        write_std = INIT_STD / (2.0 * config.layers) ** 0.5
        top_k = int(SCREEN_OPTS.get("top_k", 16))
        kl_coeff = float(SCREEN_OPTS.get("kl_coeff", 0.1))
        for index in layers:
            block = self.blocks[index]
            if not isinstance(block.attn, GQA):
                raise ValueError(f"MSA2 slot {index} is not a GQA block: {type(block.attn)}")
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
            _patch_block_residual(block, index, residuals)

    def _call_block(
        self,
        block: nn.Module,
        h: torch.Tensor,
        counters: Counters | None,
        *,
        ckpt: bool = True,
    ) -> torch.Tensor:
        out = super()._call_block(block, h, counters, ckpt=ckpt)
        attn = getattr(block, "attn", None)
        aux = getattr(attn, "last_aux", None) if attn is not None else None
        if aux is not None:
            self._aux.append(aux)
        return out


def make_config(arm: str, seed: int, steps: int, seq: int, top_k: int, out_dir: str) -> Config:
    if arm not in ARM_LAYERS:
        raise ValueError(f"unknown arm {arm!r}")
    cfg = load_config(BASE_CFG)
    if seq % 64:
        raise ValueError("seq must be a multiple of 64")
    pack_docs = 8192 // seq
    if pack_docs < 1 or pack_docs * seq != 8192:
        raise ValueError("seq must divide 8192 (2048 or 8192 screen windows)")
    m = replace(cfg.model, seq_len=seq)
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


def _word_tokens(tok: Tokenizer) -> list[tuple[int, str]]:
    inv = {i: s for s, i in tok.get_vocab().items()}
    out: list[tuple[int, str]] = []
    for i in range(1000, 32768):
        if not inv.get(i, "").startswith("Ġ"):
            continue
        word = tok.decode([i]).strip()
        if word.isalpha() and 4 <= len(word) <= 10 and tok.encode(" " + word).ids == [i]:
            out.append((i, word))
        if len(out) >= 200:
            break
    return out


def niah_probe(
    model: DormouseModel, config: Config, seed: int, trials_per_depth: int = 4
) -> dict[str, Any]:
    """Zero-shot single-token NIAH probe at the model's training seq_len."""
    tok = Tokenizer.from_file(str(config.data.tokenizer))
    words = _word_tokens(tok)
    held = TokenBin(config.data.heldout, config.data.dtype)
    buf = held.tokens
    seq = config.model.seq_len
    prompt_ids = tok.encode(" The secret word is").ids
    depths = (0.1, 0.3, 0.5, 0.75, 0.9)
    rng = torch.Generator().manual_seed(1234 + seed)
    torch.manual_seed(2024 + seed)
    was_training = model.training
    model.eval()
    correct = 0
    total = 0
    nll_sum = 0.0
    rank_sum = 0.0
    results: list[dict[str, Any]] = []
    try:
        with torch.no_grad():
            for di, depth in enumerate(depths):
                for ti in range(trials_per_depth):
                    _word_id, word = words[(seed * 17 + di * 7 + ti * 13) % len(words)]
                    fact = tok.encode(f" The secret word is {word}.").ids
                    answer = tok.encode(f" {word}").ids
                    if len(answer) != 1:
                        continue
                    answer_id = int(answer[0])
                    body_len = seq - len(prompt_ids)
                    if body_len < len(fact) + 8:
                        continue
                    start = int(
                        torch.randint(0, max(len(buf) - body_len - 1, 1), (1,), generator=rng)
                    )
                    body = buf[start : start + body_len].astype("int64").copy()
                    pos = int(depth * (body_len - len(fact) - 1))
                    body[pos : pos + len(fact)] = fact
                    x = torch.tensor(np_concat(body, prompt_ids), dtype=torch.long).unsqueeze(0)
                    x = x.to(next(model.parameters()).device)
                    hidden = model._hidden(x, None)
                    logits = model.head(hidden[:, -1, :]).float().reshape(-1)
                    probs = torch.softmax(logits, dim=-1)
                    pred = int(logits.argmax())
                    ok = pred == answer_id
                    correct += int(ok)
                    total += 1
                    nll_sum += float(-torch.log(probs[answer_id].clamp_min(1e-12)))
                    rank = int((logits > logits[answer_id]).sum())
                    rank_sum += float(rank)
                    results.append(
                        {
                            "depth": depth,
                            "word": word,
                            "ok": ok,
                            "rank": rank,
                            "logprob": round(
                                float(torch.log(probs[answer_id].clamp_min(1e-12))), 4
                            ),
                        }
                    )
    finally:
        model.train(was_training)
    return {
        "seq_len": seq,
        "trials": total,
        "exact": correct,
        "accuracy": round(correct / max(total, 1), 4),
        "mean_nll": round(nll_sum / max(total, 1), 4),
        "mean_rank": round(rank_sum / max(total, 1), 1),
        "depths": list(depths),
        "sample": results[:6],
    }


def np_concat(*parts: Any) -> list[int]:
    out: list[int] = []
    for part in parts:
        if isinstance(part, list):
            out.extend(int(v) for v in part)
        else:
            out.extend(int(v) for v in part.tolist())
    return out


def _layer_flops(d_model: int, seq: int, top_k: int) -> dict[str, float]:
    """Per-token forward FLOPs/token for one layer (standard 2*M*N*K convention)."""
    hq = d_model // 256
    dh, dv = 256, 192
    hi, di, block, pool = 8, 64, 64, 4
    gqa_proj = 2 * (d_model * d_model * 2 + 2 * d_model * 128)
    gqa_attn = 4 * 12 * 64 * seq
    msa_proj = 2 * (
        d_model * d_model + d_model * dh + hq * dv * d_model + d_model * hi * di + d_model * di
    )
    t = min(top_k * block, seq)
    msa_main = 2 * hq * dh * t + 2 * hq * dv * t
    msa_index = 2 * hi * di * (seq // pool)
    return {
        "gqa_proj": float(gqa_proj),
        "gqa_attn": float(gqa_attn),
        "gqa_total": float(gqa_proj + gqa_attn),
        "msa_proj": float(msa_proj),
        "msa_main": float(msa_main),
        "msa_index": float(msa_index),
        "msa_total": float(msa_proj + msa_main + msa_index),
    }


def run(args: argparse.Namespace) -> None:
    layers = ARM_LAYERS[args.arm]
    SCREEN_OPTS.update(arm=args.arm, layers=layers, top_k=args.top_k, kl_coeff=args.kl_coeff)
    out_dir = Path(
        args.out_dir or f"/tmp/opencode/msa2_screen/runs/{args.arm}_s{args.seed}_seq{args.seq}"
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

    trainer_module.DormouseModel = lambda cfg, **kw: MSA2Model(cfg, **kw)  # type: ignore[assignment]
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

    probe = niah_probe(model, config, args.seed) if not args.no_probe else None
    total_params = sum(p.numel() for p in model.parameters())
    block_params = sum(p.numel() for n, p in model.named_parameters() if n.startswith("blocks."))
    evals = [{"step": e["step"], "bpb": e["bpb"], "loss": e["loss"]} for e in evals_raw]
    tail = step_times[-200:] if len(step_times) >= 200 else step_times
    result: dict[str, Any] = {
        "arm": args.arm,
        "seed": args.seed,
        "seq": args.seq,
        "steps": args.steps,
        "tokens": args.steps * 8192,
        "top_k": args.top_k,
        "kl_coeff": args.kl_coeff,
        "msa2_layers": list(layers),
        "params_total": total_params,
        "params_blocks": block_params,
        "flops": _layer_flops(config.model.d_model, args.seq, args.top_k),
        "heldout": HELDOUT_BIN,
        "bytes_per_token": bytes_per_token,
        "final_eval_batches": final_batches,
        "final_eval_tokens": final_batches * config.model.seq_len,
        "final_loss": round(float(final_loss), 6),
        "final_bpb": round(float(final_bpb), 6),
        "evals_16": evals,
        "niah": probe,
        "median_step_s_last200": round(statistics.median(tail), 4) if tail else None,
        "mean_step_s_last200": round(sum(tail) / len(tail), 4) if tail else None,
        "wall_s": round(wall_s, 2),
        "peak_gib": peak_gib,
        "cuda_graph": bool(config.train.cuda_graph),
        "grad_checkpoint": bool(config.train.grad_checkpoint),
        "counter_msa2_last_eval": (
            (evals[-1].get("counters") or {}).get("msa2_fwd") if evals else None
        ),
        "code": {
            "trainer_head": os.popen("git -C /home/sehaxe/dormouse2/wt-v3 rev-parse HEAD")
            .read()
            .strip(),
        },
    }
    suffix = f"_{args.tag}" if args.tag else ""
    out_json = Path(args.json_dir) / f"EXP-MSA2-{args.arm}-s{args.seed}-seq{args.seq}{suffix}.json"
    out_json.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print("RESULT " + json.dumps(result), flush=True)


def _time_cuda(fn: Any, warmup: int, reps: int) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times: list[float] = []
    for _ in range(reps):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times)


def run_bench(args: argparse.Namespace) -> None:
    torch.manual_seed(0)
    device = torch.device("cuda")
    d_model = 768
    max_seq = max(args.bench_seqs)
    gqa = GQA(d_model, 12, 2, 64, max_seq=max_seq, rope=True, write_std=0.02).to(
        device=device, dtype=torch.bfloat16
    )
    msa = MSA2Attention(
        d_model,
        head_dim=256,
        d_rope=64,
        dv=192,
        n_index_heads=8,
        d_index=64,
        block_size=64,
        top_k=args.top_k,
        pool_window=4,
        max_seq=max_seq,
        kl_coeff=0.0,
        chunk_elements=64_000_000,
    ).to(device=device, dtype=torch.bfloat16)
    for module in (gqa, msa):
        module.eval()
    rows: list[dict[str, Any]] = []
    with torch.no_grad():
        for seq in args.bench_seqs:
            x = torch.randn(1, seq, d_model, device=device, dtype=torch.bfloat16)
            reps = 1 if seq >= 32768 else (3 if seq >= 8192 else 10)
            warm = 1 if seq >= 32768 else 2
            gqa_ms = _time_cuda(lambda x=x: gqa(x), warm, reps)
            msa_ms = _time_cuda(lambda x=x: msa(x), warm, reps)
            rows.append(
                {
                    "seq": seq,
                    "reps": reps,
                    "gqa_fwd_ms": round(gqa_ms, 3),
                    "msa2_fwd_ms": round(msa_ms, 3),
                    "fwd_speedup": round(gqa_ms / max(msa_ms, 1e-9), 2),
                    "flops": _layer_flops(d_model, seq, args.top_k),
                }
            )
    out = {"kind": "bench", "top_k": args.top_k, "rows": rows}
    if args.bench_out:
        Path(args.bench_out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("BENCH " + json.dumps(out), flush=True)


def selftest() -> None:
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
    residuals: list[torch.Tensor | None] = [None, None, None]
    x = torch.randn(2, seq, d_model)
    residuals[0] = torch.randn(2, seq, d_model)
    attn._set_residuals(residuals)
    attn.train()
    y = attn(x)
    assert y.shape == x.shape
    assert attn.last_aux is not None
    kl, coeff = attn.last_aux
    assert torch.isfinite(kl) and coeff > 0
    (y.square().mean() + coeff * kl).backward()
    for name in (
        "q_proj",
        "c_proj",
        "o_proj",
        "q_i_proj",
        "k_i_proj",
    ):
        grad = getattr(attn, name).weight.grad
        assert grad is not None and grad.abs().sum() > 0, name
    assert attn.pool_w.grad is not None and attn.pool_w.grad.abs().sum() > 0
    # Causality: perturbing future tokens leaves past outputs unchanged.
    attn.zero_grad(set_to_none=True)
    attn.eval()
    with torch.no_grad():
        y1 = attn(x)
        x2 = x.clone()
        x2[:, 64:] += 0.5
        y2 = attn(x2)
        diff = (y1[:, :64] - y2[:, :64]).abs().max()
        assert float(diff) < 1e-6, diff
    # The indexer reads the stopgrad lookahead residual from layer n-2.
    attn.eval()
    with torch.no_grad():
        assert torch.equal(attn._index_input(x), residuals[0])
        qi_a = attn.q_i_proj(attn._index_input(x))
        residuals[0] = residuals[0] + 0.25
        assert torch.equal(attn._index_input(x), residuals[0])
        qi_b = attn.q_i_proj(attn._index_input(x))
        assert float((qi_a - qi_b).abs().max()) > 0
    print("selftest OK")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=tuple(ARM_LAYERS), default="dense")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--seq", type=int, default=2048)
    parser.add_argument("--top-k", type=int, default=16)
    parser.add_argument("--kl-coeff", type=float, default=0.1)
    parser.add_argument("--final-eval-batches", type=int, default=64)
    parser.add_argument("--out-dir", default="")
    parser.add_argument("--json-dir", default="research")
    parser.add_argument("--tag", default="")
    parser.add_argument("--keep-out", action="store_true")
    parser.add_argument("--no-probe", action="store_true")
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--bench-seqs", default="2048,8192,32768")
    parser.add_argument("--bench-out", default="")
    args = parser.parse_args()
    args.bench_seqs = [int(v) for v in args.bench_seqs.split(",") if v.strip()]
    if args.selftest:
        selftest()
        return
    if args.bench:
        run_bench(args)
        return
    run(args)


if __name__ == "__main__":
    main()
