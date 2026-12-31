"""650M 50-step speed and 200-step BPB check: baseline vs RotQuant Had64 fused.

Monkeypatches like research/rotquant/rotquant_screen.py (weights folded offline at
init, activation x -> had64(x) via the Triton fwd+bwd kernel). No model edits.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import shutil
import signal
import statistics
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "research/rotquant"))

import torch  # noqa: E402

from dormouse_train.config_load import load_config  # noqa: E402
from dormouse_train.data.bin import TokenBin  # noqa: E402
from dormouse_train.eval.bpb import bpb, heldout_bytes_per_token, heldout_loss  # noqa: E402
from dormouse_train.model import rotquant as rq  # noqa: E402
from dormouse_train.train import trainer as trainer_module  # noqa: E402
from dormouse_train.train.trainer import Trainer  # noqa: E402


def _skip_save(*args: Any, **kwargs: Any) -> None:
    return None


def install_rotquant(mode: str) -> None:
    if mode == "off":
        return
    import rotquant_screen as rqs

    if mode == "fused":
        orig_rotate = rqs._rotate

        def rotate_fast(x: torch.Tensor, kind: str) -> torch.Tensor:
            if x.shape[-1] % 64:
                return orig_rotate(x, kind)
            return rq.had64(x)

        rqs._rotate = rotate_fast  # type: ignore[assignment]
    rqs.install("had64", rotate_router=False, global_rot=False)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "research/speed/650m_moe_latent.toml"))
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--rotquant", choices=("off", "fused", "eager"), default="off")
    ap.add_argument("--tag", default="")
    ap.add_argument("--final-eval-batches", type=int, default=16)
    ap.add_argument("--out-dir", default="")
    args = ap.parse_args()
    install_rotquant(args.rotquant)
    cfg = load_config(args.config)
    out_dir = Path(
        args.out_dir
        or f"/tmp/opencode/rotquant_bench/650m_{Path(args.config).stem}_{args.tag}_{args.steps}"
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
            weight_average=0.0,
            cuda_graph=True,
        ),
    )
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, signal.SIG_IGN)
    from dormouse_train.train import stopflag as _stopflag

    _stopflag.armed = lambda flag: None  # type: ignore[assignment]
    orig_save = trainer_module.save
    trainer_module.save = _skip_save  # type: ignore[assignment]
    began = time.time()
    try:
        trainer = Trainer(config, device="cuda", steps=args.steps)
        trainer.run()
    finally:
        trainer_module.save = orig_save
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
    step_times: list[float] = []
    path = out_dir / "run.jsonl"
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("kind") == "step" and rec.get("step_s") is not None:
            step_times.append(float(rec["step_s"]))
    tail = step_times[-50:] if len(step_times) >= 50 else step_times
    result = {
        "config": args.config,
        "tag": args.tag,
        "rotquant": args.rotquant,
        "steps": args.steps,
        "final_loss": round(float(final_loss), 6),
        "final_bpb": round(float(final_bpb), 6),
        "final_eval_batches": final_batches,
        "median_step_ms": round(statistics.median(tail) * 1000.0, 2) if tail else None,
        "mean_step_ms": round(sum(tail) / len(tail) * 1000.0, 2) if tail else None,
        "timed_steps": len(tail),
        "wall_s": round(wall_s, 2),
        "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
        "params": sum(p.numel() for p in model.parameters()),
    }
    suffix = f"_{args.tag}" if args.tag else ""
    out_json = Path("/tmp/opencode/rotquant_bench") / (
        f"rotquant_650m_{args.rotquant}_{args.steps}{suffix}.json"
    )
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, indent=1))
    print("RESULT " + json.dumps(result), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
