#!/usr/bin/env python3
"""Short BPB/timing check for a shipped config (650M GQA vs MSA2-lite).

  flock /tmp/opencode/gpu_opt.lock bash -c \
    'PYTHONPATH=src:../core/src:../dormouse-kernels/src .venv/bin/python \
     research/msa2_650m_check.py --config configs/train600m_msa2.toml \
     --steps 200 --tag msa2_200 --final-eval-batches 64'
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import shutil
import signal
import statistics
import time
from pathlib import Path
from typing import Any

from dormouse_core.counters import Counters

from dormouse_train.config import Config
from dormouse_train.config_load import load_config
from dormouse_train.data.bin import TokenBin
from dormouse_train.eval.bpb import bpb, heldout_bytes_per_token, heldout_loss
from dormouse_train.model.msa2 import MSA2Attention
from dormouse_train.train import trainer as trainer_module
from dormouse_train.train.graph import GraphStep
from dormouse_train.train.trainer import Trainer


def _skip_save(*args: Any, **kwargs: Any) -> None:
    return None


def _parse_journal(out_dir: Path) -> tuple[list[float], float, dict[str, Any]]:
    steps: list[float] = []
    peak = 0.0
    last_counters: dict[str, Any] = {}
    path = out_dir / "run.jsonl"
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("kind") == "eval":
            peak = max(peak, float(rec.get("peak_gib") or 0.0))
            last_counters = rec.get("counters") or {}
        elif rec.get("kind") == "step" and rec.get("step_s") is not None:
            steps.append(float(rec["step_s"]))
    return steps, peak, last_counters


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--final-eval-batches", type=int, default=64)
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--json-dir", default="research")
    args = ap.parse_args()
    cfg = load_config(args.config)
    out_dir = Path(
        args.out_dir or f"/tmp/opencode/msa2_opt/650m/{Path(args.config).stem}_{args.tag}"
    )
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    config = dataclasses.replace(
        cfg,
        train=dataclasses.replace(
            cfg.train,
            out=out_dir,
            eval_every=10**9,
            ckpt_every=10**9,
        ),
    )
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, signal.SIG_IGN)
    from dormouse_train.train import stopflag as _stopflag

    _stopflag.armed = lambda flag: None  # type: ignore[assignment]
    orig_save = trainer_module.save
    orig_wire = trainer_module.wire
    orig_report = GraphStep._report_replay

    def wire_wrap(c: Config, model: Any, **kw: Any) -> Counters:
        counters = orig_wire(c, model, **kw)
        if any(isinstance(b.attn, MSA2Attention) for b in model.blocks):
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

    trainer_module.save = _skip_save  # type: ignore[assignment]
    trainer_module.wire = wire_wrap  # type: ignore[assignment]
    GraphStep._report_replay = report_wrap  # type: ignore[method-assign]
    began = time.time()
    try:
        trainer = Trainer(config, device="cuda", steps=args.steps)
        trainer.run()
    finally:
        trainer_module.save = orig_save
        trainer_module.wire = orig_wire
        GraphStep._report_replay = orig_report
    wall_s = time.time() - began
    model = trainer.model
    assert model is not None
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
        seed=config.train.seed,
        device="cuda",
    )
    final_bpb = bpb(final_loss, bytes_per_token)
    step_times, peak, last_counters = _parse_journal(out_dir)
    tail = step_times[-200:] if len(step_times) >= 200 else step_times
    result = {
        "config": args.config,
        "tag": args.tag,
        "steps": args.steps,
        "attn_pattern": list(config.model.attn_pattern),
        "layers_msa2": sum(isinstance(b.attn, MSA2Attention) for b in model.blocks),
        "params_total": sum(p.numel() for p in model.parameters()),
        "final_loss": round(float(final_loss), 6),
        "final_bpb": round(float(final_bpb), 6),
        "final_eval_batches": final_batches,
        "median_step_s_last": round(statistics.median(tail), 4) if tail else None,
        "ms_per_step": round(statistics.median(tail) * 1000.0, 2) if tail else None,
        "mean_step_s": round(sum(tail) / len(tail), 4) if tail else None,
        "wall_s": round(wall_s, 2),
        "peak_gib": peak,
        "cuda_graph": bool(config.train.cuda_graph),
        "grad_checkpoint": bool(config.train.grad_checkpoint),
        "counters_last_eval": {
            k: v
            for k, v in last_counters.items()
            if k in ("fwd", "bwd", "graph_replay", "ckpt_blocks", "msa2_fwd")
        },
        "code": {
            "trainer_head": os.popen("git -C /home/sehaxe/dormouse2/wt-v3 rev-parse HEAD")
            .read()
            .strip(),
        },
    }
    suffix = f"_{args.tag}" if args.tag else ""
    out_json = Path(args.json_dir) / f"EXP-MSA2-650M-{Path(args.config).stem}{suffix}.json"
    out_json.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print("RESULT " + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
