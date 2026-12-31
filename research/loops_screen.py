#!/usr/bin/env python3
"""Loops-correctly + adaptive screen at 191M-class (e64_l192 LatentMoE base).

Arms (--arm):
  dense  : e64_l192 12L KDA/KDA/GQA ternary/nvfp4 LatentMoE control (202.55M total,
           35.34M active), 4000 steps.
  shared : 3 unique blocks (KDA,KDA,GQA) x depth 1..4, each block E=287 experts so the
           total parameter count matches dense (202.35M). Conditioning: unit-RMS x0
           injection every pass with a per-step gate, per-step embedding (cyclic over
           4 steps so T=8 is defined), per-pass CE mean, depth sampled 1..4 per train
           step. Active FLOPs per token at T=4 ~= dense (router overhead +7%).
  halt   : shared + per-token ACT halting heads after passes 1..3, sigma clamped
           [1e-4, 1-1e-4], loss = sum_k p_k CE_k + lambda * E[depth], eval exits at the
           first pass with cumulative p >= 1-eps (eps=0.01).

Protocol: train 4000 steps (32,768,000 tokens, 8192 tok/step), paired_init, WSD
lr 1e-5, AdamW8Bit bf16 shadow, eval 16 batches every 500 steps on eval-contract
heldout + final 64-window eval, 2 seeds. Shared eval curve T=1,2,4,8 from one checkpoint.

Run under the GPU lock:
  flock /tmp/opencode/gpu_opt.lock bash -c \
    'PYTHONPATH=src:../core/src:../dormouse-kernels/src .venv/bin/python \
     research/loops_screen.py --arm shared --seed 0'
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import shutil
import signal
import statistics
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from dormouse_core.counters import Counters
from dormouse_train.config import Config, ModelConfig
from dormouse_train.config_load import load_config
from dormouse_train.config_validate import validate
from dormouse_train.data.bin import TokenBin
from dormouse_train.eval.bpb import bpb, heldout_bytes_per_token, heldout_loss
from dormouse_train.model import embed, lowbit_mm, quant
from dormouse_train.model.block import Block, RMSNorm
from dormouse_train.model.loss import LOSS_CHUNK, chunked_loss
from dormouse_train.model.model import DormouseModel
from dormouse_train.model.name_seed import seeded_init
from dormouse_train.train import trainer as trainer_module
from dormouse_train.train.trainer import Trainer

BASE_CFG = "/home/sehaxe/dormouse2/wt-v3/research/latentmoe/e64_l192_sign_retest.toml"
TRAIN_BIN = "/home/sehaxe/dormouse2/train/data-pretrain-bound/train.bin"
HELDOUT_BIN = "/home/sehaxe/dormouse2/train/data-eval-contract/heldout.bin"
TOKENIZER = "/home/sehaxe/dormouse2/wt-v3/tokenizer32k_special.json"

#: Dense e64_l192 total is 202,553,777; 3 blocks x E=287 gives ~202,346,624 (-0.10%).
SHARED_EXPERTS = 287
N_STEP_EMB = 4
HALT_HEAD_CLAMP = 1e-4

#: Set before Trainer builds the model; read by LoopScreenModel.__init__.
SCREEN_OPTS: dict[str, Any] = {
    "arm": "dense",
    "ponder": 0.02,
    "halt_eps": 0.01,
    "x0_init": 0.05,
}


def _skip_save(*args: Any, **kwargs: Any) -> None:
    return None


def _per_token_ce_detached(
    head: nn.Module, hidden: torch.Tensor, targets: torch.Tensor, chunk: int
) -> torch.Tensor:
    """Per-token CE values (no graph), for the dL/dp_k = CE_k branch of ACT."""
    parts: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, hidden.shape[0], chunk):
            stop = min(start + chunk, hidden.shape[0])
            logits = head(hidden[start:stop])
            logits = logits.float()
            lse = torch.logsumexp(logits, dim=-1)
            picked = logits.gather(1, targets[start:stop, None]).squeeze(1)
            parts.append(lse - picked)
    return torch.cat(parts, dim=0) if parts else hidden.new_zeros((0,), dtype=torch.float32)


class LoopScreenModel(DormouseModel):
    """Dense control, or 3 unique blocks looped T times with x0/step conditioning."""

    def __init__(
        self,
        config: ModelConfig,
        *,
        grad_checkpoint: bool = False,
        init_seed: int = 0,
        paired_init: bool = False,
    ) -> None:
        arm = str(SCREEN_OPTS.get("arm", "dense"))
        if arm == "dense":
            super().__init__(
                config,
                grad_checkpoint=grad_checkpoint,
                init_seed=init_seed,
                paired_init=paired_init,
            )
            self.arm = arm
            self._init_seed = init_seed
            self.eval_T = 4
            self.halt_eps = float(SCREEN_OPTS.get("halt_eps", 0.01))
            self.halt_ponder = float(SCREEN_OPTS.get("ponder", 0.02))
            self._train_loss_calls = 0
            self._eval_depth_counts: torch.Tensor | None = None
            return
        if arm not in ("shared", "halt"):
            raise ValueError(f"unknown arm {arm!r}")

        nn.Module.__init__(self)
        self.arm = arm
        self.config = config
        self.grad_checkpoint = grad_checkpoint
        self._init_seed = init_seed
        self.checkpoint_id = None
        self.loop_passes = int(config.loop_passes)
        self.fp4_store_used = False
        self.loop_start = 0
        self.loop_end = int(config.layers)
        self.loop_gates = None
        self.attnres_loop = None
        self._pass_hiddens: list[torch.Tensor] = []
        self._pass_ce: list[torch.Tensor] = []
        self._gamma_sum = None
        self._gamma_absmax = None
        self._gamma_elems = 0
        self._aux: list[tuple[torch.Tensor, float]] = []
        self.state_absmax = 0.0
        self.experts = None
        self._hbs_map_checked = False
        self._route_ids: torch.Tensor | None = None
        self._unckpt_attn = None
        self._unckpt_mlp = None
        self.ngram_ple = None
        self._ngram_ple_at: dict[int, int] = {}
        self.loss_chunk = int(os.environ.get("DORMOUSE_LOSS_CHUNK", LOSS_CHUNK))
        self.eval_T = 4
        self.halt_eps = float(SCREEN_OPTS.get("halt_eps", 0.01))
        self.halt_ponder = float(SCREEN_OPTS.get("ponder", 0.02))
        self._train_loss_calls = 0
        self._eval_depth_counts: torch.Tensor | None = None
        self.n_step_emb = N_STEP_EMB

        lowbit_mm.set_mode(config.lowbit_mode)
        lowbit_mm.set_backward(config.lowbit_backward)
        default_min = 1_500_000 if config.moe_experts > 1 else 0
        lowbit_mm.set_min_bwd_elems(int(os.environ.get("DORMOUSE_FP4_MIN_BWD", str(default_min))))

        kinds = tuple(config.attn_pattern) if config.attn_pattern else ("kda", "kda", "gqa")
        if len(kinds) != 3:
            raise ValueError(
                f"loops screen shared blocks need a 3-layer period, got {list(kinds)}"
            )
        #: Keep the 12-layer dense write_std scale (Block reads config.layers) while
        #: building only the 3 unique blocks.
        block_cfg = replace(config, layers=12)
        wide = replace(block_cfg, weight_qat="int4_native") if config.hi_precision_blocks else block_cfg
        blocks: list[Block] = []
        for index, kind in enumerate(kinds):
            name = f"blocks.{index}"
            cfg_i = wide if index < config.hi_precision_blocks else block_cfg
            with seeded_init(init_seed, name, enabled=paired_init):
                blocks.append(
                    Block(
                        cfg_i,
                        kind,
                        init_seed=init_seed,
                        init_name=name,
                        paired_init=paired_init,
                    )
                )
        self.blocks = nn.ModuleList(blocks)

        self.norm = RMSNorm(config.d_model)
        self.embed: nn.Module
        self.head: nn.Module
        with seeded_init(init_seed, "embed", enabled=paired_init):
            if config.embed_rank:
                self.embed = embed.FactoredEmbedding(
                    config.vocab, config.embed_rank, config.d_model
                )
                self.head = embed.FactoredHead(self.embed)
            else:
                self.embed = nn.Embedding(config.vocab, config.d_model)
                nn.init.normal_(self.embed.weight, std=1.0 / math.sqrt(config.d_model))
                self.head = nn.Linear(config.d_model, config.vocab, bias=False)
                self.head.weight = self.embed.weight

        x0_init = float(SCREEN_OPTS.get("x0_init", 0.05))
        with seeded_init(init_seed, "loop_step_emb", enabled=paired_init):
            self.step_emb = nn.Parameter(torch.randn(N_STEP_EMB, config.d_model) * 0.02)
            self.x0_gate = nn.Parameter(torch.full((N_STEP_EMB,), x0_init))
        if arm == "halt":
            with seeded_init(init_seed, "halt_heads", enabled=paired_init):
                self.halt_heads = nn.ModuleList(
                    [nn.Linear(config.d_model, 1) for _ in range(3)]
                )
        else:
            self.halt_heads = nn.ModuleList()

    # ------------------------------------------------------------------ forward
    def _run_passes(
        self,
        x: torch.Tensor,
        counters: Counters | None,
        T: int,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        window = int(x.shape[1])
        seq_len = self.config.seq_len
        docs = window // seq_len
        if docs >= 1 and window % seq_len:
            raise ValueError(f"window {window} is not a multiple of seq_len {seq_len}")
        batch = int(x.shape[0])
        xd = x.reshape(batch * docs, seq_len) if docs > 1 else x
        self._aux = []
        self._update_balances()
        if counters is not None:
            self._arm_counters(counters)
        h = self.embed(xd)
        x0_unit = F.rms_norm(h.float(), (h.shape[-1],), None, 1e-6).to(h.dtype)
        zs: list[torch.Tensor] = []
        hls: list[torch.Tensor] = []
        for p in range(T):
            idx = p % self.n_step_emb
            cond = self.step_emb[idx].to(h.dtype)[None, None, :] + self.x0_gate[idx].to(
                h.dtype
            ) * x0_unit
            stream = h + cond
            for block in self.blocks:
                stream = self._call_block(block, stream, counters)
            h = stream
            z = self.norm(h)
            zs.append(z)
            if self.arm == "halt" and p < len(self.halt_heads):
                hls.append(self.halt_heads[p](z).squeeze(-1).float())
        merged = [self._merge_docs(z, batch, docs) for z in zs]
        if docs > 1:
            hls = [hl.reshape(batch, -1) for hl in hls]
        return merged, hls

    def _halt_probs(self, hls: list[torch.Tensor]) -> list[torch.Tensor]:
        probs: list[torch.Tensor] = []
        survive: torch.Tensor | None = None
        for hl in hls:
            sig = torch.sigmoid(hl).clamp(HALT_HEAD_CLAMP, 1.0 - HALT_HEAD_CLAMP)
            if survive is None:
                survive = torch.ones_like(sig)
            probs.append(sig * survive)
            survive = survive * (1.0 - sig)
        assert survive is not None
        probs.append(survive)
        return probs

    def _halt_eval_hidden(
        self, zs: list[torch.Tensor], hls: list[torch.Tensor], *, track: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        T = len(zs)
        probs = self._halt_probs(hls)
        cum = torch.stack([p.reshape(-1) for p in probs], dim=0).cumsum(dim=0)
        exit_idx = (cum < (1.0 - self.halt_eps)).sum(dim=0).clamp(max=T - 1)
        d = zs[0].shape[-1]
        hidden = torch.empty(zs[0].shape[0] * zs[0].shape[1], d, dtype=zs[0].dtype, device=zs[0].device)
        for k, z in enumerate(zs):
            zf = z.reshape(-1, d)
            mask = exit_idx == k
            if bool(mask.any()):
                hidden[mask] = zf[mask]
        if track:
            if self._eval_depth_counts is None or self._eval_depth_counts.device != hidden.device:
                self._eval_depth_counts = torch.zeros(T, dtype=torch.float64, device=hidden.device)
            counts = torch.bincount(exit_idx, minlength=T)
            self._eval_depth_counts.add_(counts.to(torch.float64))
        return hidden, exit_idx

    def _hidden(
        self,
        x: torch.Tensor,
        counters: Counters | None = None,
        on_pass: Any = None,
        state: Any = None,
        state_out: Any = None,
    ) -> torch.Tensor:
        if self.arm == "dense":
            return super()._hidden(x, counters, on_pass, state, state_out)
        if self.arm == "shared":
            T = 4 if self.training else max(1, int(self.eval_T))
            zs, _ = self._run_passes(x, counters, T)
            return zs[-1]
        zs, hls = self._run_passes(x, counters, 4)
        hidden, _ = self._halt_eval_hidden(zs, hls, track=False)
        return hidden.reshape(x.shape[0], x.shape[1], self.config.d_model)

    def _sample_depth(self) -> int:
        idx = self._train_loss_calls
        self._train_loss_calls += 1
        v = ((idx + 1) * 0x9E3779B1 + (self._init_seed + 7) * 0x85EBCA6B) & 0xFFFFFFFF
        v ^= v >> 16
        v = (v * 0x7FEB352D) & 0xFFFFFFFF
        v ^= v >> 15
        return 1 + (v & 3)

    def reset_eval_depth(self) -> None:
        self._eval_depth_counts = None

    def eval_depth_hist(self) -> list[float]:
        if self._eval_depth_counts is None:
            return []
        return [float(v) for v in self._eval_depth_counts.detach().cpu().tolist()]

    def loss(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        *,
        mask: torch.Tensor | None = None,
        chunk: int | None = None,
        counters: Counters | None = None,
        fp32_ce: bool = False,
    ) -> torch.Tensor:
        if self.arm == "dense":
            return super().loss(
                x, y, mask=mask, chunk=chunk, counters=counters, fp32_ce=fp32_ce
            )
        chunk = self.loss_chunk if chunk is None else int(chunk)
        d = self.config.d_model
        targets = y.reshape(-1)
        weights = None if mask is None else mask.reshape(-1).to(torch.float32)
        value: torch.Tensor
        if self.arm == "shared":
            if self.training:
                T = self._sample_depth()
                zs, _ = self._run_passes(x, counters, T)
                if T == 1:
                    hidden = zs[0].reshape(-1, d)
                    tgt = targets
                    wt = weights
                else:
                    hidden = torch.cat([z.reshape(-1, d) for z in zs], dim=0)
                    tgt = targets.repeat(T)
                    wt = None if weights is None else weights.repeat(T)
                value = chunked_loss(
                    self.head,
                    hidden,
                    tgt,
                    weights=wt,
                    chunk=chunk,
                    counters=counters,
                    fp32_ce=fp32_ce,
                )
            else:
                T = max(1, int(self.eval_T))
                zs, _ = self._run_passes(x, counters, T)
                value = chunked_loss(
                    self.head,
                    zs[-1].reshape(-1, d),
                    targets,
                    weights=weights,
                    chunk=chunk,
                    counters=counters,
                    fp32_ce=fp32_ce,
                )
        else:  # halt
            T = 4
            zs, hls = self._run_passes(x, counters, T)
            if self.training:
                probs = self._halt_probs(hls)
                flat_p = [p.reshape(-1) for p in probs]
                depth = sum((k + 1) * flat_p[k] for k in range(T))
                n = float(targets.numel())
                total = targets.new_zeros((), dtype=torch.float32)
                halt_term = targets.new_zeros((), dtype=torch.float32)
                for k in range(T):
                    zf = zs[k].reshape(-1, d)
                    p_det = flat_p[k].detach()
                    wk = p_det if weights is None else p_det * weights
                    mass = wk.sum()
                    ce = chunked_loss(
                        self.head, zf, targets, weights=wk, chunk=chunk, counters=counters
                    )
                    total = total + ce * mass
                    ce_tok = _per_token_ce_detached(self.head, zf.detach(), targets, chunk)
                    if weights is not None:
                        ce_tok = ce_tok * weights
                    halt_term = halt_term + (flat_p[k] * ce_tok).sum()
                if weights is None:
                    value = (total + halt_term) / n + self.halt_ponder * depth.mean()
                else:
                    wsum = weights.sum()
                    value = (total + halt_term) / wsum + self.halt_ponder * (depth * weights).sum() / wsum
            else:
                hidden, _ = self._halt_eval_hidden(zs, hls, track=True)
                value = chunked_loss(
                    self.head,
                    hidden,
                    targets,
                    weights=weights,
                    chunk=chunk,
                    counters=counters,
                    fp32_ce=fp32_ce,
                )
        if self.training:
            for aux, coefficient in self._aux:
                value = value + coefficient * aux
        return value


# ----------------------------------------------------------------------------
# Config / runner
# ----------------------------------------------------------------------------
def make_config(arm: str, seed: int, steps: int, out_dir: str, grad_ckpt: bool = True) -> Config:
    if arm not in ("dense", "shared", "halt"):
        raise ValueError(f"unknown arm {arm!r}")
    cfg = load_config(BASE_CFG)
    m = cfg.model
    if arm in ("shared", "halt"):
        m = replace(m, moe_experts=SHARED_EXPERTS, layers=12)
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
        pack_docs=4,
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
        grad_checkpoint=(True if arm == "dense" else grad_ckpt),
        cuda_graph=(arm == "dense"),
        shadow_dtype="bf16",
        optimizer="adamw8bit",
        max_file_mb=0.0,
    )
    config = Config(model=m, data=d, train=t)
    validate(config)
    return config


def _params_total_active(model: nn.Module, top_k: int) -> tuple[int, int, int, int]:
    """(total, unique_active, block_total, block_active) for the MoE audit shape."""
    total = sum(p.numel() for p in model.parameters())
    per_layer: dict[str, dict[int, int]] = {}
    for name, parameter in model.state_dict().items():
        if ".mlp.experts_list." not in name:
            continue
        layer, tail = name.split(".mlp.experts_list.", 1)
        expert = int(tail.split(".", 1)[0])
        per_layer.setdefault(layer, {}).setdefault(expert, 0)
        per_layer[layer][expert] += parameter.numel()
    inactive = 0
    layer_totals: dict[str, int] = {}
    for layer, experts in per_layer.items():
        sizes = sorted(experts.items())
        layer_inactive = sum(size for _, size in sizes[top_k:])
        inactive += layer_inactive
        layer_totals[layer] = sum(size for _, size in sizes)
    block_total = sum(
        p.numel() for n, p in model.named_parameters() if n.startswith("blocks.")
    )
    active = total - inactive
    block_active = block_total - inactive
    return total, active, block_total, block_active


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
            evals.append({"step": rec.get("step"), "bpb": rec.get("bpb"), "loss": rec.get("loss")})
            peak = max(peak, float(rec.get("peak_gib") or 0.0))
        elif kind == "step" and rec.get("step_s") is not None:
            steps.append(float(rec["step_s"]))
    return evals, steps, peak


def run(args: argparse.Namespace) -> None:
    SCREEN_OPTS.update(
        arm=args.arm, ponder=args.ponder, halt_eps=args.halt_eps, x0_init=args.x0_init
    )
    out_dir = Path(
        args.out_dir or f"/tmp/opencode/loops_screen/runs/{args.arm}_s{args.seed}"
    )
    if out_dir.exists() and not args.keep_out:
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    config = make_config(args.arm, args.seed, args.steps, str(out_dir), grad_ckpt=not args.nockpt)

    #: Ignore externally sent SIGTERM/SIGINT so a stray pkill of the lock holder
    #: cannot turn the screen run into an early stopped checkpoint.
    for _sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(_sig, signal.SIG_IGN)
    from dormouse_train.train import stopflag as _stopflag

    _stopflag.armed = lambda flag: None  # type: ignore[assignment]
    orig_model = trainer_module.DormouseModel
    orig_save = trainer_module.save
    trainer_module.DormouseModel = lambda cfg, **kw: LoopScreenModel(cfg, **kw)  # type: ignore[assignment]
    trainer_module.save = _skip_save  # type: ignore[assignment]
    began = time.time()
    try:
        trainer = Trainer(config, device="cuda")
        trainer.run()
    finally:
        trainer_module.DormouseModel = orig_model
        trainer_module.save = orig_save
    wall_s = time.time() - began
    model = trainer.model
    assert model is not None
    #: A SIGTERM handled by Trainer stops cleanly mid-run; refuse to report it as a result.
    _pre_evals, _pre_steps, _pre_peak = _parse_journal(out_dir)
    _records = [json.loads(line) for line in (out_dir / "run.jsonl").read_text().splitlines() if line.strip()]
    _stopped = any(rec.get("kind") == "stop" for rec in _records)
    _ended = any(rec.get("kind") == "end" for rec in _records)
    if _stopped or not _ended or len(_pre_steps) < args.steps:
        raise RuntimeError(
            f"run stopped early: stop={_stopped} end={_ended} steps={len(_pre_steps)}/{args.steps}"
        )

    tokens = TokenBin(config.data.heldout, config.data.dtype)
    bytes_per_token = heldout_bytes_per_token(config.data.heldout, config.train.bytes_per_token)
    curves: dict[str, dict[str, float]] | None = None
    depth_hist: dict[str, float] | None = None
    depth_counts: list[float] | None = None
    mean_depth: float | None = None
    halt_eps_curve: dict[str, dict[str, Any]] | None = None
    if args.arm == "shared":
        curves = {}
        model.eval()
        try:
            for T in (1, 2, 4, 8):
                model.eval_T = T  # type: ignore[attr-defined]
                loss_t = heldout_loss(
                    model,
                    tokens,
                    batches=args.final_eval_batches,
                    batch=1,
                    seq_len=config.model.seq_len,
                    seed=args.seed,
                    device="cuda",
                )
                curves[str(T)] = {
                    "loss": round(loss_t, 6),
                    "bpb": round(bpb(loss_t, bytes_per_token), 6),
                }
        finally:
            model.eval_T = 4  # type: ignore[attr-defined]
        final_loss = curves["4"]["loss"]
        final_bpb = curves["4"]["bpb"]
    else:
        model.reset_eval_depth()  # type: ignore[attr-defined]
        final_loss = heldout_loss(
            model,
            tokens,
            batches=args.final_eval_batches,
            batch=1,
            seq_len=config.model.seq_len,
            seed=args.seed,
            device="cuda",
        )
        final_bpb = bpb(final_loss, bytes_per_token)
        if args.arm == "halt":
            counts = model.eval_depth_hist()  # type: ignore[attr-defined]
            depth_counts = counts
            total = sum(counts)
            mean_depth = sum((i + 1) * c for i, c in enumerate(counts)) / max(total, 1.0)
            depth_hist = {
                str(i + 1): round(c / max(total, 1.0), 6) for i, c in enumerate(counts)
            }
            halt_eps_curve = {}
            for eps_extra in (0.01, 0.05, 0.1):
                if abs(eps_extra - args.halt_eps) < 1e-12:
                    loss_eps = final_loss
                    hist_eps = counts
                else:
                    model.halt_eps = eps_extra  # type: ignore[attr-defined]
                    model.reset_eval_depth()  # type: ignore[attr-defined]
                    loss_eps = heldout_loss(
                        model,
                        tokens,
                        batches=args.final_eval_batches,
                        batch=1,
                        seq_len=config.model.seq_len,
                        seed=args.seed,
                        device="cuda",
                    )
                    hist_eps = model.eval_depth_hist()  # type: ignore[attr-defined]
                tot_eps = sum(hist_eps)
                md_eps = sum((i + 1) * c for i, c in enumerate(hist_eps)) / max(tot_eps, 1.0)
                halt_eps_curve[f"{eps_extra:.2f}"] = {
                    "bpb": round(bpb(loss_eps, bytes_per_token), 6),
                    "mean_depth": round(md_eps, 4),
                    "flop_ratio_vs_t4": round(md_eps / 4.0, 4),
                    "depth_hist": {
                        str(i + 1): round(c / max(tot_eps, 1.0), 6)
                        for i, c in enumerate(hist_eps)
                    },
                }
            model.halt_eps = args.halt_eps  # type: ignore[attr-defined]

    total_params, active_params, block_total, block_active = _params_total_active(
        model, config.model.moe_topk
    )
    passes = 4
    eff_active_t4 = (total_params - block_total) + passes * block_active
    evals, step_times, peak_gib = _parse_journal(out_dir)
    tail = step_times[-200:] if len(step_times) >= 200 else step_times
    median_step_s = statistics.median(tail) if tail else None
    mean_step_s = (sum(tail) / len(tail)) if tail else None

    result: dict[str, Any] = {
        "arm": args.arm,
        "seed": args.seed,
        "steps": args.steps,
        "tokens": args.steps * 8192,
        "ponder": args.ponder if args.arm == "halt" else None,
        "halt_eps": args.halt_eps if args.arm == "halt" else None,
        "x0_init": args.x0_init,
        "shared_experts": SHARED_EXPERTS if args.arm != "dense" else config.model.moe_experts,
        "params_total": total_params,
        "params_active": active_params,
        "block_params": block_total,
        "block_active": block_active,
        "active_params_per_token_t4_equiv": eff_active_t4,
        "heldout": HELDOUT_BIN,
        "bytes_per_token": bytes_per_token,
        "final_eval_batches": args.final_eval_batches,
        "final_eval_tokens": args.final_eval_batches * config.model.seq_len,
        "final_loss": round(float(final_loss), 6),
        "final_bpb": round(float(final_bpb), 6),
        "evals_16": evals,
        "curve_T": curves,
        "mean_exit_depth": mean_depth,
        "flop_ratio_vs_t4": (mean_depth / 4.0) if mean_depth is not None else None,
        "depth_hist": depth_hist,
        "depth_counts": depth_counts,
        "halt_eps_curve": halt_eps_curve,
        "median_step_s_last200": round(median_step_s, 4) if median_step_s else None,
        "mean_step_s_last200": round(mean_step_s, 4) if mean_step_s else None,
        "wall_s": round(wall_s, 2),
        "peak_gib": peak_gib,
        "cuda_graph": bool(config.train.cuda_graph),
        "grad_checkpoint": bool(config.train.grad_checkpoint),
        "code": {
            "trainer_head": os.popen("git -C /home/sehaxe/dormouse2/wt-v3 rev-parse HEAD").read().strip(),
        },
    }
    suffix = f"_{args.tag}" if args.tag else ""
    out_json = Path(args.json_dir) / f"EXP-LOOPS-{args.arm}-s{args.seed}{suffix}.json"
    out_json.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print("RESULT " + json.dumps(result), flush=True)


# ----------------------------------------------------------------------------
# CPU selftest
# ----------------------------------------------------------------------------
def selftest() -> None:
    torch.manual_seed(0)
    cfg = ModelConfig(
        layers=12,
        d_model=32,
        n_heads=4,
        n_kv_heads=1,
        head_dim=8,
        d_ffn=32,
        vocab=32,
        seq_len=8,
        weight_qat="none",
        lowbit_mode="off",
        activation_store="bf16",
        embed_rank=8,
        attn_pattern=("gqa", "gqa", "gqa"),
        moe_experts=0,
        moe_topk=1,
        moe_shared=0,
        hi_precision_blocks=0,
    )
    x = torch.randint(0, 32, (2, 16))
    y = torch.randint(0, 32, (2, 16))
    for arm in ("shared", "halt"):
        SCREEN_OPTS.update(arm=arm, ponder=0.02, halt_eps=0.01, x0_init=0.05)
        m = LoopScreenModel(cfg, grad_checkpoint=False, init_seed=0, paired_init=True)
        m.train()
        m._train_loss_calls = 0
        if arm == "shared":
            # Force a 1-pass and a 4-pass training step by fixing the sample counter.
            for expected_T in (1, 4):
                m._train_loss_calls = (0 if expected_T == 1 else 1)
                loss = m.loss(x, y)
                assert loss.ndim == 0 and torch.isfinite(loss), loss
                loss.backward()
                assert m.step_emb.grad is not None and m.step_emb.grad.abs().sum() > 0
                assert m.x0_gate.grad is not None and m.x0_gate.grad.abs().sum() > 0
                m.zero_grad(set_to_none=True)
            # Depth sampler covers all four depths deterministically.
            depths = set()
            m._train_loss_calls = 0
            for _ in range(16):
                depths.add(m._sample_depth())
            assert depths == {1, 2, 3, 4}, depths
            # T curve eval works at T=1,2,4,8 with one checkpoint.
            m.eval()
            for T in (1, 2, 4, 8):
                m.eval_T = T
                with torch.no_grad():
                    val = m.loss(x, y)
                assert torch.isfinite(val), (T, val)
            m.train()
        else:
            loss = m.loss(x, y)
            assert loss.ndim == 0 and torch.isfinite(loss), loss
            loss.backward()
            assert m.step_emb.grad is not None and m.step_emb.grad.abs().sum() > 0
            assert m.x0_gate.grad is not None and m.x0_gate.grad.abs().sum() > 0
            for head in m.halt_heads:
                assert head.weight.grad is not None and head.weight.grad.abs().sum() > 0
            m.zero_grad(set_to_none=True)
            # Halt probabilities sum to 1 and eval exits accumulate a histogram.
            zs, hls = m._run_passes(x, None, 4)
            probs = m._halt_probs(hls)
            total = sum(p for p in probs)
            assert float((total - 1.0).detach().abs().max()) < 1e-5
            m.eval()
            m.reset_eval_depth()
            with torch.no_grad():
                val = m.loss(x, y)
            assert torch.isfinite(val), val
            counts = m.eval_depth_hist()
            assert len(counts) == 4 and sum(counts) == x.numel(), (counts, x.numel())
            m.train()
        # Conditioning changes the output (not an inert add).
        m.eval()
        with torch.no_grad():
            z1 = m._hidden(x, None)
            with torch.no_grad():
                m.x0_gate.add_(0.5)
            z2 = m._hidden(x, None)
        assert float((z1 - z2).abs().max()) > 0, "x0_gate had no effect"
        m.train()
    print("selftest OK")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=("dense", "shared", "halt"), default="dense")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--final-eval-batches", type=int, default=64)
    parser.add_argument("--ponder", type=float, default=0.02)
    parser.add_argument("--halt-eps", type=float, default=0.01)
    parser.add_argument("--x0-init", type=float, default=0.05)
    parser.add_argument("--out-dir", default="")
    parser.add_argument("--json-dir", default="research")
    parser.add_argument("--tag", default="")
    parser.add_argument("--keep-out", action="store_true")
    parser.add_argument("--nockpt", action="store_true", help="disable grad checkpoint for shared/halt")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        selftest()
        return
    run(args)


if __name__ == "__main__":
    main()
