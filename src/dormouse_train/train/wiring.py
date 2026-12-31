"""The counters that prove each enabled mechanism ran.

A flag is not evidence: every enabled path gets a named counter and the first step
raises `MissingReport` if it never fires. The loop only calls `counters.check()` at
boundaries.
"""

from __future__ import annotations

import torch
from dormouse_core.counters import Counters

from ..config import Config
from ..model import fused, lowbit_mm
from ..model.model import DormouseModel
from .gradclip import PerParamClip

__all__ = ["wire"]


def wire(
    config: Config,
    model: DormouseModel,
    *,
    engine: str,
    clip: PerParamClip | None,
    device: torch.device,
) -> Counters:
    """Enable the counter every configured mechanism must report on."""
    counters = Counters()
    #: Enabled on every path: the guard is the only thing that keeps one bad batch
    #: from poisoning the moments, and a silent guard is no better than none.
    counters.enable(
        "nan_guard",
        counter="nan_check",
        why="the finite-loss check must run on every step; nan_guard itself only "
        "fires on a bad batch",
    )
    if config.model.hbit_bits:
        counters.enable(
            "hbit",
            counter="hbit_act",
            why="the rotated INT4 activation path must run in every block",
        )
    if config.model.weight_qat in ("ternary_native", "int4_native"):
        counters.enable(
            config.model.weight_qat,
            counter="ternary_ste_bwd",
            why="the quantised read must train through its straight-through estimator",
        )
    if config.train.grad_checkpoint:
        counters.enable(
            "grad_checkpoint",
            counter="ckpt_blocks",
            why="each block is recomputed in the backward",
        )
    if clip is not None:
        counters.enable(
            "param_clip",
            counter="param_clip",
            why="every step caps each parameter against its own recent maximum",
        )
    if lowbit_mm.enabled() and config.model.weight_qat in ("ternary_native", "int4_native"):
        counters.enable(
            "lowbit",
            counter="lowbit_calls",
            why="the config names nvfp4 for the ternary projections' forward GEMM",
        )
    #: The cache is on exactly where it can be: a captured step turns it on, and a
    #: non-checkpointed step never turns it off. A checkpointed eager step (the SFT path)
    #: disables it because the recompute would reuse a code tensor the first graph built,
    #: so requiring builds there would demand the one thing the path cannot do. The
    #: body-only graph of the 8-bit engine steps like checkpointed eager: no cache.
    caches_codes = (
        config.train.cuda_graph and config.train.optimizer != "adamw8bit"
    ) or not config.train.grad_checkpoint
    #: Only the ternary read builds codes; the four-bit arm is `lowbit.NativeInt4Linear`,
    #: which `quant.prepare` never visits, so arming this for it is a counter that stays
    #: zero and a first step that raises `MissingReport`.
    if config.model.weight_qat == "ternary_native" and caches_codes:
        counters.enable(
            "code_cache",
            counter="code_builds",
            why="one code build per weight per step, not one per projection call",
        )
    if (
        config.model.activation_store != "bf16"
        and config.train.grad_checkpoint
        and config.model.loop_passes > 1
    ):
        counters.enable(
            "activation_store",
            counter="fp4_act_store",
            why="the checkpointed loop segment stores four-bit activations",
        )
    if config.model.sleep_chunks > 1:
        counters.enable(
            "sleep",
            counter="sleep_fwd",
            why="every chunk of the window must run the stack and carry the state",
        )
    if config.model.loop_scan and config.model.loop_passes > 1:
        counters.enable(
            "scan",
            counter="loop_scan",
            why="every pass must read its own slice of the window",
        )
        counters.enable(
            "scan_carry",
            counter="scan_carry",
            why="a scan whose carry never crosses a seam is a short-window model with extra steps",
        )
    if config.model.byte_patcher:
        patcher_counters = (
            ("patcher_enc_fwd", "patcher_enc_fwd", "the local byte encoder must run"),
            ("patcher_enc_bwd", "patcher_enc_bwd", "the encoder must train"),
            (
                "patcher_boundary_fwd",
                "patcher_boundary_fwd",
                "the boundary head must run",
            ),
            (
                "patcher_boundary_bwd",
                "patcher_boundary_bwd",
                "the boundary head must train",
            ),
            ("patcher_decoder_fwd", "patcher_decoder_fwd", "the local decoder must run"),
            ("patcher_decoder_bwd", "patcher_decoder_bwd", "the decoder must train"),
            ("patcher_trunk_fwd", "patcher_trunk_fwd", "the trunk must run on patches"),
            ("patcher_trunk_bwd", "patcher_trunk_bwd", "the trunk must train"),
            ("patcher_bytes", "patched_bytes", "patched bytes must be counted"),
            ("patcher_mean_T", "mean_T", "mean patch length must be calibrated"),
        )
        for mechanism, counter, why in patcher_counters:
            counters.enable(mechanism, counter=counter, why=why)
    if engine == "AdamW8Bit":
        # The torch 8-bit engine reports its own step; `optim_steps` is every
        # optimizer's count and cannot prove this one ran. bitsandbytes owns its
        # step and is journaled through `optimizer_engine` instead.
        counters.enable(
            "adamw8bit",
            counter="eightbit_steps",
            why="the moments are quantised every step instead of kept in fp32",
        )
    if device.type == "cuda" and fused.available():
        counters.enable(
            "fused",
            counter=fused.kernel_counter() or "fused_norm_bwd",
            why="the Triton path is on; zero would mean the kernel never ran",
        )
    return counters
