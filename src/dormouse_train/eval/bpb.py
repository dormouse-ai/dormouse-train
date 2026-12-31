# Held-out bits per byte: `loss / ln 2 / bytes_per_token` (manifest denominator).
# BPB anchor: uniform 256-vocab at 1 byte/token -> ln256/ln2/1 = 8 bits (test pins it).
# SFT streams use `sft_heldout_loss` (assistant-target mean, different denominator).

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch
from dormouse_core.errors import LoudError

from ..data.bin import TokenBin
from ..data.bytes import ByteBin
from ..data.sft import SFTBin
from ..model.model import DormouseModel
from .sft import sft_heldout_loss

__all__ = [
    "bpb",
    "byte_heldout_loss",
    "heldout_bytes_per_token",
    "heldout_loss",
    "heldout_pass_curve",
]

#: Natural log of 2, so a nats-per-token loss becomes bits.
LN2 = math.log(2.0)


def heldout_bytes_per_token(path: Path, fallback: float) -> float:
    manifest = path.with_suffix(path.suffix + ".json")
    if not manifest.exists():
        return fallback
    value = json.loads(manifest.read_text()).get("bytes_per_token")
    if not isinstance(value, (int, float)) or value <= 0:
        raise LoudError(
            f"{manifest} has no usable bytes_per_token (got {value!r})",
            "rebuild the split manifest or pass the measured value",
        )
    return float(value)


def bpb(loss_nats_per_token: float, bytes_per_token: float) -> float:
    if not math.isfinite(loss_nats_per_token):
        raise LoudError(
            f"loss is {loss_nats_per_token}, not a finite number",
            "the run diverged; check the last step's gradient norm",
        )
    if loss_nats_per_token < 0.0:
        raise LoudError(
            f"loss is {loss_nats_per_token}, but cross-entropy cannot be negative",
            "the number is not a cross-entropy; check what was passed in",
        )
    if not math.isfinite(bytes_per_token) or bytes_per_token <= 0.0:
        raise LoudError(
            f"bytes_per_token={bytes_per_token} cannot carry any bytes",
            "read the measured value from the data manifest",
        )
    return loss_nats_per_token / LN2 / bytes_per_token


def heldout_loss(
    model: DormouseModel,
    tokens: TokenBin | SFTBin,
    *,
    batches: int,
    batch: int,
    seq_len: int,
    seed: int,
    device: torch.device | str = "cpu",
) -> float:
    if batches < 1:
        raise LoudError(
            f"batches={batches} evaluates nothing",
            "evaluate at least one batch; BPB over zero tokens is not a measurement",
        )
    target = torch.device(device)
    # A measurement is the artifact's arithmetic, never the caller's: autocast off keeps
    # the input fp32 so the low-bit GEMM cannot score a different function.
    with torch.autocast(device_type=target.type, enabled=False):
        if isinstance(tokens, SFTBin):
            return sft_heldout_loss(
                model,
                tokens,
                batches=batches,
                batch=batch,
                seq_len=seq_len,
                seed=seed,
                device=device,
            )
        was_training = model.training
        model.eval()
        total = 0.0
        seen = 0
        try:
            with torch.no_grad():
                for index in range(batches):
                    x, y = tokens.eval_batch(index, batch, seq_len)
                    x, y = x.to(target), y.to(target)
                    total += float(model.loss(x, y)) * x.numel()
                    seen += x.numel()
        finally:
            model.train(was_training)  # may be called mid-run: report the caller's mode back
        return total / seen


def byte_heldout_loss(
    model: DormouseModel,
    tokens: ByteBin,
    *,
    batches: int,
    batch: int,
    window_bytes: int,
    target_T: float,
    device: torch.device | str = "cpu",
) -> tuple[float, int, dict[str, Any]]:
    """Byte BPB numerator: sum of real-byte CE nats and the exact scored denominator."""
    if batches < 1:
        raise LoudError(
            f"batches={batches} evaluates nothing",
            "evaluate at least one batch; BPB over zero bytes is not a measurement",
        )
    target = torch.device(device)
    was_training = model.training
    model.eval()
    nats = 0.0
    scored_total = 0
    patches = 0
    bytes_total = 0
    min_len = 0
    max_len = 0
    hist: dict[str, int] = {}
    try:
        with torch.no_grad(), torch.autocast(device_type=target.type, enabled=False):
            for index in range(batches):
                x, _ = tokens.eval_batch(index, batch, window_bytes)
                nats_t, scored_t, stats = model.byte_eval_batch(x.to(target), target_T=target_T)
                nats += float(nats_t)
                scored_total += int(scored_t)
                patches += int(stats["patches"])
                bytes_total += int(stats["bytes"])
                low = int(stats["min_len"])
                min_len = low if min_len == 0 else min(min_len, low)
                max_len = max(max_len, int(stats["max_len"]))
                raw_hist = stats["histogram"]
                assert isinstance(raw_hist, dict)
                for key, value in raw_hist.items():
                    hist[str(key)] = hist.get(str(key), 0) + int(value)
    finally:
        model.train(was_training)
    if scored_total <= 0:
        raise LoudError(
            "held-out byte pass scored zero bytes",
            "check the byte window and the held-out file",
        )
    stats_out: dict[str, Any] = {
        "target_T": round(float(target_T), 4),
        "mean_T": round(bytes_total / max(1, patches), 4),
        "patches": patches,
        "bytes": bytes_total,
        "min_len": min_len,
        "max_len": max_len,
        "histogram": hist,
        "window_bytes": window_bytes,
        "bytes_scored": scored_total,
    }
    return nats / scored_total, scored_total, stats_out


def heldout_pass_curve(
    model: DormouseModel,
    tokens: TokenBin | SFTBin,
    *,
    passes: tuple[int, ...],
    batches: int,
    batch: int,
    seq_len: int,
    seed: int,
    device: torch.device | str = "cpu",
) -> dict[int, float]:
    was = int(model.loop_passes)
    curve: dict[int, float] = {}
    try:
        for count in passes:
            if count < 1:
                raise LoudError(
                    f"a pass curve cannot contain {count} passes",
                    "start at one pass: zero passes scores the head on embeddings",
                )
            model.loop_passes = int(count)
            curve[int(count)] = heldout_loss(
                model,
                tokens,
                batches=batches,
                batch=batch,
                seq_len=seq_len,
                seed=seed,
                device=device,
            )
    finally:
        model.loop_passes = was
    return curve
