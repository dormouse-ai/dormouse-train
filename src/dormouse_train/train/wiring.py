"""The counters that prove each enabled mechanism ran, and the steering hook.

Four times this project shipped a mechanism that was parsed and inert, so a flag is not
evidence. Every enabled path gets a named counter and the first step raises `MissingReport`
if it never fires. The wiring is one function over the built model, apart from the loop
that steps it; the loop only calls `counters.check()`.
"""

from __future__ import annotations

import torch
from dormouse_core.counters import Counters
from dormouse_core.errors import LoudError

from ..config import Config
from ..model import fused, lowbit_mm
from ..model.model import DormouseModel
from .gradclip import PerParamClip
from .steering import HallucinationSteering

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
    if config.model.keystore_bits:
        counters.enable(
            "keystore_write",
            counter="keystore_write",
            why="every training window must write its causal 4-gram cells",
        )
        counters.enable(
            "keystore_read",
            counter="keystore_read",
            why="every position before the final block must read the store; zero would "
            "mean the mechanism was built and never joined the stream",
        )
        if config.model.keystore_search == "ivf":
            counters.enable(
                "keystore_ivf_scanned",
                counter="keystore_ivf_scanned",
                why="an ivf read must rescore the probed leaves exactly; zero scanned "
                "would mean the index was built but never searched",
            )
            counters.enable(
                "keystore_ivf_probes",
                counter="keystore_ivf_probes",
                why="an ivf read must probe centroids per query; zero probes would mean "
                "the flag stayed inert and the run silently trained the exact scan",
            )
    if config.model.slot_bits:
        counters.enable(
            "slot_read",
            counter="slot_read",
            why="a forward with slots must read one per position",
        )
        if config.model.slot_corpus_write:
            counters.enable(
                "slot_write",
                counter="slot_written",
                why="arm C refreshes a slice of the table from every batch",
            )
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
    if config.model.mtp_tokens > 0:
        counters.enable(
            "mtp",
            counter="mtp_steps",
            why="every training step must score each extra horizon with the shared head",
        )
    if config.model.tape_cells and config.model.tape_address_mode == "content":
        counters.enable(
            "tape_content_reads",
            counter="tape_content_reads",
            why="content addressing must report its causal reads; zero would mean "
            "the flag stayed set and the per-position tape trained instead",
        )
    if config.model.step_jepa_weight > 0.0:
        counters.enable(
            "step_jepa",
            counter="step_jepa_loss",
            why="next-turn predictions must be scored from the first step; zero "
            "pairs would mean the mask runs never became segments",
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
    if config.model.self_cost >= 0.0:
        counters.enable(
            "self_cost",
            counter="selfcost_gate",
            why="every gated block and extra pass must report the decision it made",
        )
    if engine == "AdamW8Bit":
        # The torch 8-bit engine reports its own step; `optim_steps` is every
        # optimizer's count and cannot prove this one ran.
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
    steering: HallucinationSteering | None = None
    if config.antihalluc.hallucination_steering:
        calibration = config.antihalluc.calibration
        if calibration is None:
            raise LoudError(
                "hallucination_steering is on but calibration is missing",
                "config validation should have refused this; fix the config loader",
            )
        steering = HallucinationSteering.from_npz(
            calibration,
            strength=config.antihalluc.steering_strength,
            counters=counters,
        )
        steering.attach(model, layer=config.antihalluc.steering_layer)
        counters.enable(
            "hallucination_steering",
            counter=HallucinationSteering.COUNTER,
            why="the hook must fire on every forward it steers",
        )
    return counters
