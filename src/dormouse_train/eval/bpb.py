# Held-out bits per byte: `loss / ln 2 / bytes_per_token` (manifest denominator).
# BPB anchor: uniform 256-vocab at 1 byte/token -> ln256/ln2/1 = 8 bits (test pins it).
# SFT streams use `sft_heldout_loss` (assistant-target mean, different denominator).

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from dormouse_core.errors import LoudError

from ..data.bin import TokenBin
from ..data.sft import SFTBin
from ..model.model import DormouseModel
from .sft import sft_heldout_loss

__all__ = ["bpb", "heldout_bytes_per_token", "heldout_loss", "heldout_pass_curve"]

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
    #: A measurement is the artifact's arithmetic, never the caller's. Called from inside
    #: a training step's autocast, the low-bit GEMM would fire on bf16 inputs and score a
    #: different function: the 100M demo journal read 6.197 where the same checkpoint read
    #: 10.181 dense, 3.42 nats. Autocast off keeps the input fp32, and the low-bit path
    #: refuses fp32, so both devices read the dense ternary artifact.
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
            # `heldout_loss` may be called mid-run; report the caller's mode back to it.
            model.train(was_training)
        return total / seen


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
