"""Resume: refuse a directory that would be overwritten, then restore its state.

A fresh run must not replace a finished one's journal, and a resume must not continue
a checkpoint written for a different token stream or config: both silently change the
run under one journal. `restore` returns the next step and the journal, reopened to
drop the steps a crash journaled after its checkpoint.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import torch
from dormouse_core.errors import LoudError
from dormouse_core.journal import Journal

from ..config import Config
from ..model.model import DormouseModel
from ..optim.rowlr import restore as restore_rows
from .checkpoint import (
    FILENAME,
    corpus_stamp,
    load,
    realign_optimizer,
    restore_rng,
    truncate_journal,
)
from .ema import WeightAverage
from .gradclip import PerParamClip

__all__ = ["preflight", "restore"]

#: Keys a resume must not change: they move the optimizer or the data windows.
_RESUME_KEYS = (
    ("train", "lr"),
    ("train", "optimizer"),
    ("train", "adamw_state_bits"),
    ("train", "adamw_v_factored"),
    ("train", "tokens"),
    ("train", "batch"),
    ("train", "accum"),
    #: The windows come from `default_rng([seed, step])`, so a different seed is a different
    #: run: a resume that accepted one would continue from checkpoint C on data the run never
    #: saw, with no error. Reproduced: seed 7 -> 99 was accepted and carried on.
    ("train", "seed"),
    ("train", "schedule"),
    #: The packed window changes how many tokens a step reads; resuming across it would
    #: restart the budget with a different denominator.
    ("train", "pack_docs"),
    ("train", "warmup"),
    ("train", "min_lr_ratio"),
    ("train", "grad_clip"),
    ("model", "seq_len"),
    #: The vocabulary and the correction head decide the tied table's shape. A 32768
    #: config resumed a 32773 checkpoint past this check and died later inside a raw
    #: `load_state_dict`, and two checkpoints differing only in the head's width were
    #: accepted and failed only at the head.
    ("model", "vocab"),
    ("model", "format_rank"),
    ("model", "format_vocab"),
    #: The stack's shape. A resume rebuilds the model from this config, so a different
    #: layer count, width, head split or attention pattern would silently load a
    #: checkpoint into a differently shaped tree. The self-modification loop changes
    #: exactly these fields, so the shape has to be part of the identity.
    ("model", "layers"),
    ("model", "d_model"),
    ("model", "n_heads"),
    ("model", "n_kv_heads"),
    ("model", "head_dim"),
    ("model", "d_ffn"),
    ("model", "attn_pattern"),
    ("model", "c_lat"),
    ("model", "ffn_tsct_rank"),
    ("model", "embed_rank"),
    #: The loop's window and gate curriculum. Changing one alters what the repeated
    #: passes compute; a resume that ignored one would train a different mechanism
    #: under the same journal.
    ("model", "loop_start_frac"),
    ("model", "loop_end_frac"),
    ("model", "loop_bias_start"),
    ("model", "loop_bias_end"),
    #: Pretraining and SFT read different files with different masks; resuming one as the other
    #: is a silent change of objective.
    ("data", "kind"),
    ("data", "dtype"),
    ("data", "train"),
    ("data", "heldout"),
    ("data", "tokenizer"),
    #: The objective switches: a resume may not turn the scan on or change the pass count.
    ("model", "loop_scan"),
    ("model", "loop_passes"),
    ("model", "weight_qat"),
    ("model", "hi_precision_blocks"),
    ("model", "hi_precision_qat"),
    #: The arithmetic and the activation store change the function and the memory, not
    #: only the speed; resuming across them would mix two runs under one journal.
    ("model", "lowbit_mode"),
    ("model", "lowbit_backward"),
    ("model", "activation_store"),
    ("train", "param_clip"),
    ("train", "param_clip_decay"),
    ("train", "weight_average"),
    ("train", "weight_average_start"),
    #: The routed experts change the FFN's shape and what a resume would train; a
    #: checkpoint may not silently reload into a different FFN.
    ("model", "moe_experts"),
    ("model", "moe_topk"),
    ("model", "moe_shared"),
    ("model", "moe_sg_top1"),
    ("model", "moe_aux_alpha"),
    ("model", "moe_hbs"),
    ("model", "moe_latent"),
    #: SG-Top1/QB controller settings formerly read from the environment: a resume
    #: with different controller behaviour must not continue under the same journal.
    ("model", "moe_router_mean_beta"),
    ("model", "moe_sg_controller"),
    ("model", "moe_sinkhorn_t"),
    ("model", "moe_sinkhorn_iters"),
    ("model", "moe_sg_cosine"),
    ("model", "moe_sg_no_ln"),
    ("model", "moe_sg_temp"),
    ("model", "moe_qb_ema"),
    ("model", "moe_qb_every"),
    ("model", "moe_sign_eta"),
    ("model", "moe_sign_eta_min"),
    ("model", "moe_eta_decay_steps"),
    ("model", "moe_eta_sqrt_scale"),
    ("model", "moe_bias_soft"),
    ("model", "moe_bias_decay"),
    ("model", "moe_floor_alpha"),
    ("model", "moe_floor_kick"),
    ("model", "moe_floor_ema"),
    ("train", "freeze_router"),
    #: The collapsed wide FFN changes the FFN's shape and state-dict keys.
    ("model", "ffn_wide_swiglu"),
    #: PLE adds per-layer table/gate parameters and changes the hidden stream.
    ("model", "ngram_ple"),
    ("model", "ngram_ple_rows"),
    ("model", "ngram_ple_dim"),
    ("model", "ngram_ple_n"),
    ("model", "ngram_ple_layers"),
    ("model", "ngram_ple_frozen"),
    ("model", "ngram_ple_init_std"),
    #: The vision encoder adds a state-dict prefix and changes the sequence length;
    #: resuming across a change would load a differently shaped or silent text-only run.
    ("model", "vision"),
    ("model", "vision_dim"),
    ("model", "vision_patch"),
    ("model", "vision_image_size"),
    ("model", "vision_layers"),
)


def _changed_config(saved: dict[str, Any], config: Config) -> list[str]:
    """Name every resume-critical key whose checkpoint value differs from `config`."""
    now = dataclasses.asdict(config)
    changes: list[str] = []
    for section, key in _RESUME_KEYS:
        table = saved.get(section)
        old = table.get(key) if isinstance(table, dict) else None
        new = now[section][key]
        if isinstance(new, Path):
            old, new = None if old is None else str(old), str(new)
        #: A checkpoint stores the tuple as an array; the live config keeps a tuple.
        #: Comparing the two containers directly would refuse every resume.
        if isinstance(old, list):
            old = tuple(old)
        if isinstance(new, list):
            new = tuple(new)
        if old != new:
            changes.append(f"{section}.{key}: checkpoint={old!r}, config={new!r}")
    return changes


def _draws_randomly(config: Config) -> bool:
    """True when a step reads the process RNG, not only `(seed, step)`."""
    return config.train.optimizer == "adamw8bit" and config.train.shadow_dtype == "bf16"


def preflight(out: Path, *, resume: bool, init_from: str | Path | None) -> None:
    """Refuse a run directory whose journal or checkpoint the run would overwrite."""
    checkpoint_path = out / FILENAME
    #: A fresh start over a finished run's journal silently replaces its weights; a
    #: benchmark that pointed at a live run directory destroyed 5 hours of training
    #: this way. Only an explicit `resume` continues, and anything else is refused
    #: while the directory holds a checkpoint.
    journal_path = out / "run.jsonl"
    if not resume and journal_path.exists() and not checkpoint_path.exists():
        raise LoudError(
            f"{journal_path} already holds steps but there is no checkpoint",
            "a crashed run before its first save cannot be resumed; move the run "
            "directory aside or start a new one",
        )
    if not resume and checkpoint_path.exists():
        raise LoudError(
            f"{checkpoint_path} already exists and this is a fresh run",
            "pass --resume to continue it, or point train.out at a new directory",
        )
    if resume and init_from is not None:
        raise LoudError(
            "--init-from and --resume are exclusive",
            "resume continues the checkpoint's weights; a warm start is a fresh run",
        )


def restore(
    checkpoint_path: Path,
    journal_path: Path,
    *,
    model: DormouseModel,
    optimizer: torch.optim.Optimizer,
    average: WeightAverage | None,
    clip: PerParamClip | None,
    config: Config,
    journal: Journal,
    device: torch.device,
    reset_optimizer: bool,
    allow_code_drift: bool = False,
    allow_row_cap_drift: bool = False,
) -> tuple[int, Journal]:
    """Load the checkpoint into `model` and `optimizer`; return the next step and journal."""
    checkpoint = load(checkpoint_path, allow_code_drift=allow_code_drift)
    #: The path is not an identity: a rebuild in place changes every window that
    #: `default_rng([seed, step])` picks, with no other signal. Compare the stream.
    stamp = corpus_stamp(config.data.train)
    if checkpoint.corpus is not None and checkpoint.corpus != stamp:
        raise LoudError(
            "resume would read a different token stream",
            f"the checkpoint holds {checkpoint.corpus}, the file is now {stamp}",
        )
    changes = _changed_config(checkpoint.config, config)
    if changes:
        raise LoudError(
            "resume would mix two configs:\n  " + "\n  ".join(changes),
            "resume with the config that wrote the checkpoint, or start a "
            "new run in another directory",
        )
    if checkpoint.rng is None:
        if _draws_randomly(config):
            #: The step draws pass counts or rounding decisions from the process
            #: generator. A file written before the state was recorded resumes on a
            #: restarted stream, which is a different trajectory from the first step.
            raise LoudError(
                f"checkpoint {checkpoint_path} holds no RNG state",
                "resuming would restart the draws; start a new run: the state cannot be "
                "reconstructed from the weights",
            )
    else:
        restore_rng(checkpoint.rng)
    model.load_state_dict(checkpoint.model)
    if average is not None and checkpoint.model_avg is not None:
        average.load_state(checkpoint.model_avg)
    if clip is not None:
        if checkpoint.param_clip is not None:
            clip.load_state(checkpoint.param_clip)
        elif not reset_optimizer:
            #: Re-seeding takes the first resumed step's own peak as the reference and
            #: clips nothing on that step, which is a different cap than the interrupted
            #: run would have applied. Refuse rather than silently restart the ceilings.
            raise LoudError(
                f"checkpoint {checkpoint_path} holds no gradient-clip state",
                "resuming would restart every ceiling at this step; start a new run, "
                "or pass --reset-optimizer to accept the discontinuity",
            )
        else:
            print("checkpoint: clip ceilings reset on request")
    if reset_optimizer:
        #: Escape hatch for a checkpoint whose moment order cannot be trusted:
        #: AdamW's second moment re-converges within about 1000 steps.
        print("checkpoint: moments reset on request")
        moved = 0
        skip_load = True
    else:
        skip_load = False
        moved = realign_optimizer(checkpoint, model, optimizer)
    if moved:
        print(f"checkpoint: realigned {moved} optimizer slots by parameter name")
    if not skip_load:
        optimizer.load_state_dict(checkpoint.optimizer)
    if config.train.cuda_graph:
        #: `load_state_dict` restores a float rate from a checkpoint written by
        #: the eager path, and capturable AdamW divides by a device tensor; the
        #: graph arm rebuilds that tensor here instead of refusing the resume.
        rate = torch.tensor(float(optimizer.param_groups[0]["lr"]), device=device)
        for group in optimizer.param_groups:
            group["lr"] = rate
    #: `configure` measured the row cap before the checkpoint's weights were loaded.
    #: Keep the stored clamp; a median that moved over 1% refuses unless allowed.
    row = restore_rows(optimizer, model, allow_drift=allow_row_cap_drift)
    if row is not None and row["saved"] != row["recomputed"]:
        print(
            f"checkpoint: row cap kept at {row['saved']:.6g} (recomputed {row['recomputed']:.6g})"
        )
    start = checkpoint.step
    if start > 0:
        # A crash can journal a step after its checkpoint; the resumed run
        # writes that step again. Drop what this run is about to repeat.
        truncate_journal(journal_path, start)
        journal = Journal.open(journal_path)
    return start, journal
