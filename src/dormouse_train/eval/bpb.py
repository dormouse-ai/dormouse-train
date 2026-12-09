"""Held-out bits per byte: `loss / ln 2 / bytes_per_token`.

A token model's cross-entropy is nats per token. Dividing by `ln 2` gives bits per
token, and by the stream's measured bytes per token gives bits per UTF-8 byte — the
one number comparable across tokenizers. The denominator comes from the data
manifest (`bytes_per_token`), never from a tokenizer average: a general-corpus
average is a constant that is simply wrong for code or non-ASCII text.

`loss / ln 2 / bytes_per_token` is exact for a uniform 256-token vocabulary at one
byte per token: `ln(256) / ln(2) / 1 = 8` bits, which is the anchor the test pins.

An SFT stream is scored by `sft_heldout_loss`: the mean is over assistant targets, not
over prompts, so the two data kinds are not reported on the same denominator.
"""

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
    """Return the held-out stream's own bytes per token, from its manifest.

    The held-out split is a different sample of text than the training stream, so its
    bytes per token differ (4.3818 against 4.5291 on the 100M mix, a 3.3% difference in
    every reported BPB). The manifest is the measurement; `fallback` is what a split
    without one has to use.
    """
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
    """Convert mean nats per token into bits per byte."""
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
    """Mean token-level cross-entropy over `batches` deterministic held-out windows.

    The windows do not overlap: batch `i` takes windows `i * batch .. (i + 1) * batch` of
    the pass that tiles the stream with stride `seq_len + 1`. `seed` is kept because every
    caller passes it, but it no longer takes part in window selection.
    """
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
    """Held-out loss at each loop budget, with the model's own budget restored.

    The scan reads `model.loop_passes` too, so one attribute moves both paths: the loop
    runs that many traversals of the window and the scan cuts it into that many slices.
    The budget is restored even when an evaluation raises.
    """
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
