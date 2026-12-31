"""Evaluate a 128k-trained checkpoint on the 2048- and 32768-window eval tilings.

Loads `ckpt.pt`, rebuilds the same weights with `sleep_chunks=0` (or 16 for
32768 so the carry path is used, matching the training eval) and scores the
32k/2k held-out tiles so the 128k model's BPB can be compared to the 2048/32k
runs on the exact same eval windows.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

import torch

from dormouse_train.config_load import load_config
from dormouse_train.data.bin import TokenBin
from dormouse_train.eval.bpb import bpb, heldout_bytes_per_token, heldout_loss
from dormouse_train.model import lowbit_mm, quant
from dormouse_train.model.model import DormouseModel
from dormouse_train.train.checkpoint import load

CFG = "research/longctx/650m_moe_latent_seq128k.toml"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--config", default=CFG)
    ap.add_argument("--seqs", default="2048,32768")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    lowbit_mm.set_mode(cfg.model.lowbit_mode)
    lowbit_mm.set_backward(cfg.model.lowbit_backward)
    lowbit_mm.set_stats(False)
    quant.set_width(2)
    if cfg.train.grad_checkpoint:
        quant.set_code_cache(False)
    ckpt = load(args.ckpt, allow_code_drift=True)
    held = TokenBin(cfg.data.heldout, cfg.data.dtype)
    bytes_per_token = heldout_bytes_per_token(cfg.data.heldout, cfg.train.bytes_per_token)
    device = torch.device("cuda")
    results: dict[str, dict[str, float]] = {}
    for seq in [int(v) for v in args.seqs.split(",") if v.strip()]:
        chunks = 0 if seq <= 2048 else seq // 2048
        model_cfg = dataclasses.replace(
            cfg.model,
            seq_len=seq,
            sleep_chunks=chunks,
            sleep_detach=chunks > 1,
        )
        model = DormouseModel(model_cfg, grad_checkpoint=False).to(device)
        if cfg.train.shadow_dtype == "bf16":
            model = model.to(torch.bfloat16)
        model.load_state_dict(ckpt.model)
        model.eval()
        batches = len(held) // (seq + 1)
        loss = heldout_loss(
            model,
            held,
            batches=batches,
            batch=1,
            seq_len=seq,
            seed=cfg.train.seed,
            device=device,
        )
        results[str(seq)] = {
            "loss": round(float(loss), 6),
            "bpb": round(float(bpb(loss, bytes_per_token)), 6),
            "eval_batches": batches,
        }
        print(f"seq={seq} batches={batches} loss={loss:.6f} bpb={bpb(loss, bytes_per_token):.6f}")
        del model
        torch.cuda.empty_cache()
    Path(args.out).write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
