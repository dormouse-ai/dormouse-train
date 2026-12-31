from __future__ import annotations

import json
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

from dormouse_core.errors import LoudError

from .config import (
    CHAT_VOCAB,
    DEFAULT_VOCAB,
    FFN_ACTS,
    Config,
    expand_pattern,
)
from .train.schedule import parse_bits_schedule

#: Mechanisms that read a pass as a repeat over the same tokens. A scan pass is a
#: different slice of the document, so these read the wrong rows or no rows at all. The
#: table *is* the refusal, per mechanism: only the enabled names are refused, so the scan
#: runs with everything else. `loop_scan_incompatible` may narrow it by name once a
#: mechanism is moved onto the shared path.
SCAN_INCOMPATIBLE: dict[str, Callable[[Any, Any], bool]] = {
    "loop_self_distill": lambda m, t: m.loop_self_distill > 0.0,
    "loop_halt_head": lambda m, t: bool(m.loop_halt_head),
    "tape_cells": lambda m, t: m.tape_cells > 0,
    "pass_attention": lambda m, t: bool(m.pass_attention),
    "loop_depth_sampling": lambda m, t: bool(m.loop_depth_sampling),
    "loop_depth_cascade": lambda m, t: m.loop_depth_cascade > 0,
    "cascade_entropy_threshold": lambda m, t: m.cascade_entropy_threshold > 0.0,
    "loop_stagger": lambda m, t: bool(m.loop_stagger),
    "mor": lambda m, t: bool(m.mor),
    "mod": lambda m, t: bool(m.mod),
    "self_cost": lambda m, t: m.self_cost >= 0.0,
    "sleep_chunks": lambda m, t: m.sleep_chunks > 0,
    "activation_store": lambda m, t: t.grad_checkpoint and m.activation_store != "bf16",
}


def _tokenizer_size(path: Path) -> int:
    """Read a tokenizer's vocabulary size from its JSON, or 0 when it is not a file.

    The size comes from the file rather than from a constant so the check follows the
    tokenizer that will actually load, including one with added special ids. A byte level
    model stores its vocabulary as a token table and its special ids as a separate list;
    either can be the widest.
    """
    try:
        payload = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return 0
    size = 0
    model = payload.get("model")
    if isinstance(model, dict):
        table = model.get("vocab")
        if isinstance(table, int):
            size = table
        elif isinstance(table, dict) and table:
            size = max(int(index) for index in table.values()) + 1
    added = payload.get("added_tokens")
    if isinstance(added, list) and added:
        highest = max(int(item.get("id", 0)) for item in added if isinstance(item, dict))
        size = max(size, highest + 1)
    return size


def validate(config: Config) -> None:
    """Refuse values that were wrong before the first step ran."""
    model = config.model
    data = config.data
    train = config.train
    if model.seq_len <= 0:
        raise ValueError(f"model.seq_len must be > 0, got {model.seq_len}")
    conflict = model.mtp_conflict()
    if conflict is not None:
        raise LoudError(
            conflict,
            "set mtp_tokens = 0, or drop the mechanism the message names",
        )
    if train.batch <= 0:
        raise ValueError(f"train.batch must be > 0, got {train.batch}")
    if train.accum <= 0:
        raise ValueError(f"train.accum must be > 0, got {train.accum}")
    if model.lowbit_mode not in ("off", "nvfp4", "fp4", "int8", "fp8"):
        raise ValueError(
            f"model.lowbit_mode={model.lowbit_mode!r} is not off/nvfp4/int8/fp8: a mode "
            "with no kernel would run the dense read under a low-bit name"
        )
    #: Derived from the freeze module, not copied: a list duplicated here drifts the
    #: moment a pattern is added, and the failure is a valid slice being rejected.
    from .train.freeze import PATTERNS as _FREEZE_PATTERNS

    if train.trainable not in _FREEZE_PATTERNS:
        raise ValueError(
            f"train.trainable={train.trainable!r} is not a known slice: an unknown name "
            "would freeze everything and the run would learn nothing"
        )
    if model.lowbit_backward not in ("off", "dx", "dw", "both"):
        raise ValueError(
            f"model.lowbit_backward={model.lowbit_backward!r} is not off/dx/dw/both: a "
            "backward with no kernel would run the dense product under a four-bit name"
        )
    if train.cuda_graph and model.lowbit_backward in ("dx", "both"):
        raise LoudError(
            f"cuda_graph cannot capture lowbit_backward={model.lowbit_backward!r}: the fp4 "
            "dx backward segfaults cuGraphLaunch on replay at production shapes (12 layers, "
            ">=3584 tokens/step, grad checkpointing on); dw-only and dense backward capture "
            "clean. The crash moves with pool layout changes and no kernel fault reproduces "
            "under compute-sanitizer, so it is refused rather than captured",
            "set lowbit_backward='dw' or 'off' with cuda_graph, or run dx/both eager "
            "(cuda_graph=false)",
        )
    if model.activation_store not in ("bf16", "fp8", "fp4"):
        raise ValueError(f"model.activation_store={model.activation_store!r} is not bf16/fp8/fp4")
    if train.param_clip < 0.0:
        raise ValueError(f"train.param_clip must be >= 0, got {train.param_clip}")
    if not 0.0 <= train.param_clip_decay < 1.0:
        raise ValueError(
            f"train.param_clip_decay={train.param_clip_decay} is not in [0, 1): the "
            "average would either never move or chase the spike it is meant to survive"
        )
    if not 0.0 <= train.weight_average < 1.0:
        raise ValueError(
            f"train.weight_average={train.weight_average} is not in [0, 1): 0 disables "
            "the average, a value close to one keeps a long tail"
        )
    if not 0.0 <= train.weight_average_start <= 1.0:
        raise ValueError(
            f"train.weight_average_start={train.weight_average_start} is not in [0, 1]"
        )
    if train.weight_average and train.weight_average_start >= 1.0:
        raise ValueError(
            "train.weight_average is on but weight_average_start=1.0 starts after the "
            "last step: no averaged checkpoint would ever exist"
        )
    if model.activation_store != "bf16" and not train.grad_checkpoint:
        raise ValueError(
            f"model.activation_store={model.activation_store!r} needs "
            "train.grad_checkpoint=true: there is no checkpointed segment to store"
        )
    if model.activation_store == "fp4" and train.param_clip == 0.0:
        #: Measured: the four-bit store puts a 1.36e33 gradient on `beta.scale`, and the
        #: global norm cannot separate it from the other parameters. The cap is what makes
        #: the store finite; without it the run is a silent countdown to a NaN.
        raise ValueError(
            "model.activation_store='fp4' needs train.param_clip > 0: without the "
            "per-parameter cap the KDA beta scale spikes six orders above every other "
            "gradient; set param_clip = 4.0, or use activation_store = 'bf16'"
        )
    if train.pack_docs < 1:
        raise ValueError(f"train.pack_docs must be >= 1, got {train.pack_docs}")
    if train.pack_docs > 1:
        #: Packing maps each document onto the batch axis inside `_hidden`, so every
        #: mechanism that keeps its own per-window bookkeeping has to see the flat window
        #: instead. Those are refused rather than silently reinterpreted.
        refused = [
            name
            for name, on in (
                ("sleep_chunks", model.sleep_chunks > 0),
                ("patch_size > 1", model.patch_size > 1),
                ("vision", model.vision),
            )
            if on
        ]
        if refused:
            raise ValueError(
                f"train.pack_docs={train.pack_docs} does not run {', '.join(refused)}: "
                "they number the tokens of one window, and a packed window holds several; "
                "drop the mechanism or set pack_docs = 1"
            )
        if data.kind == "sft":
            raise ValueError(
                "train.pack_docs and data.kind=sft do not combine: the assistant mask is "
                "built per window, not per document"
            )
    if model.tape_cells and model.loop_passes < 2:
        raise ValueError(
            f"model.tape_cells={model.tape_cells} needs loop_passes >= 2: the tape runs between "
            "passes, so with one pass the parameters would be built and never used"
        )
    if model.tape_read_mode not in ("add", "unit", "learned", "clip"):
        raise ValueError(
            f"model.tape_read_mode={model.tape_read_mode!r} is not one of add, unit, learned, clip"
        )
    if model.tape_address_mode not in ("shift", "content"):
        raise ValueError(
            f"model.tape_address_mode={model.tape_address_mode!r} is not one of "
            "shift, content: a typo here would silently train the stock per-position tape"
        )
    if model.tape_address_mode == "content" and not model.tape_cells:
        raise ValueError(
            "model.tape_address_mode='content' needs model.tape_cells > 0: with no "
            "tape there is no shared bank to address, so the flag would be inert"
        )
    if model.tape_address_mode == "content" and model.tape_cells < model.seq_len:
        raise ValueError(
            f"model.tape_cells={model.tape_cells} < model.seq_len={model.seq_len} with "
            "tape_address_mode='content': positions past the last cell would clamp "
            "into it and be readable by earlier queries, so the content read would "
            "see the future; set tape_cells >= seq_len"
        )
    if model.scratch_cells:
        if model.scratch_cells < 2:
            raise ValueError(
                f"model.scratch_cells={model.scratch_cells} cannot hold pass t and t-1: "
                "the lag-one read needs at least two cells"
            )
        if model.loop_passes < 2:
            raise ValueError(
                f"model.scratch_cells={model.scratch_cells} needs loop_passes >= 2: there is "
                "no previous pass to read with one pass"
            )
        refused = [
            name
            for name, active in (
                ("loop_scan", model.loop_scan),
                ("loop_streams > 1", model.loop_streams > 1),
                ("mor", model.mor),
                ("loop_depth_cascade", model.loop_depth_cascade > 0),
                ("tape_cells", model.tape_cells > 0),
            )
            if active
        ]
        if refused:
            raise ValueError(
                f"model.scratch_cells does not run {', '.join(refused)}: the scratchpad "
                "addresses one write and one lag-one read per pass, and those forms "
                "schedule passes differently; run one of them"
            )
    if model.loop_scan:
        #: The scan's per-pass objective now scores each pass on its own slice, and the
        #: block traversal, the tail and the counters are the loop's own code. What is
        #: left is the set of mechanisms whose definition is "the same tokens again";
        #: they are refused by name and only when enabled, so scan runs with the rest.
        declared = model.loop_scan_incompatible or tuple(SCAN_INCOMPATIBLE)
        unknown = [name for name in declared if name not in SCAN_INCOMPATIBLE]
        if unknown:
            raise ValueError(
                f"model.loop_scan_incompatible names {unknown[0]!r}, which is not a scan "
                f"refusal; known names: {', '.join(SCAN_INCOMPATIBLE)}"
            )
        refused = [name for name in declared if SCAN_INCOMPATIBLE[name](model, train)]
        if refused:
            raise ValueError(
                f"loop_scan does not run {', '.join(refused)}: a pass reads a different "
                "slice of the document, and these mechanisms are defined over repeated "
                "passes of the same tokens. Drop the named mechanism, or set "
                "loop_scan = false."
            )
        if model.seq_len % model.loop_passes:
            #: `scan` keeps `width * passes` tokens and appends the remainder to the
            #: merged stream without running a block on it. That is a silent hole in the
            #: window, so the config must tile exactly.
            raise ValueError(
                f"loop_scan needs seq_len to tile loop_passes exactly: {model.seq_len} % "
                f"{model.loop_passes} = {model.seq_len % model.loop_passes} trailing tokens "
                "would bypass every block"
            )
        if model.loop_scan_halo and model.loop_scan_halo % model.kda_chunk:
            raise ValueError(
                f"loop_scan_halo={model.loop_scan_halo} is not a multiple of "
                f"kda_chunk={model.kda_chunk}: the scan rounds a positive halo to a whole "
                "chunk, so the configured number is not the halo that runs"
            )
        slice_width = model.seq_len // max(model.loop_passes, 1)
        if slice_width < 1 or slice_width % model.kda_chunk:
            raise ValueError(
                f"loop_scan needs seq_len / loop_passes to be a multiple of kda_chunk: "
                f"{model.seq_len} / {model.loop_passes} = {slice_width}, chunk {model.kda_chunk}. "
                "Pick passes that divide seq_len into chunk-sized slices (2048 with chunk 64 "
                "allows 2, 4, 8, 16 or 32 passes)."
            )
    if model.patch_size < 1:
        raise ValueError(f"model.patch_size must be >= 1, got {model.patch_size}")
    if model.keystore_bits and model.keystore_bits not in (2, 4, 8):
        raise ValueError(
            f"model.keystore_bits={model.keystore_bits} is not 0, 2, 4 or 8: the store "
            "is measured at those widths, not at a width no experiment reads"
        )
    if model.keystore_search not in ("exact", "ivf"):
        raise ValueError(
            f"model.keystore_search={model.keystore_search!r} is not 'exact' or 'ivf': "
            "the store reads by full scan or by k-means IVF, nothing else is wired"
        )
    if model.keystore_search == "ivf":
        if not model.keystore_bits:
            raise ValueError(
                "model.keystore_search='ivf' needs model.keystore_bits > 0: there is "
                "no store to search, so the flag would silently train the exact scan"
            )
        if model.keystore_ivf_clusters < 1:
            raise ValueError(
                f"model.keystore_ivf_clusters={model.keystore_ivf_clusters} builds no "
                "centroid to probe; ivf needs at least one cluster"
            )
        if model.keystore_ivf_probes < 1:
            raise ValueError(
                f"model.keystore_ivf_probes={model.keystore_ivf_probes} probes no "
                "centroid; ivf needs at least one probe"
            )
        if model.keystore_ivf_probes > model.keystore_ivf_clusters:
            raise ValueError(
                f"model.keystore_ivf_probes={model.keystore_ivf_probes} exceeds "
                f"model.keystore_ivf_clusters={model.keystore_ivf_clusters}: a probe "
                "budget larger than the centroid count probes every cell, which is "
                "the exact scan at IVF cost; lower the probes or raise the clusters"
            )
        if train.cuda_graph:
            raise ValueError(
                "model.keystore_search='ivf' does not run train.cuda_graph: the index "
                "is built lazily from the written keys inside the read, and a captured "
                "replay cannot build it; use the exact search or eager steps"
            )
    if model.keystore_bits:
        refused = [
            name
            for name, on in (
                ("loop_passes > 1", model.loop_passes > 1),
                ("loop_scan", model.loop_scan),
                ("vision", model.vision),
                ("patch_size > 1", model.patch_size > 1),
                ("token_merge_ratio > 0", model.token_merge_ratio > 0.0),
                ("sleep_chunks > 1", model.sleep_chunks > 1),
                ("mod", model.mod),
                ("mor", model.mor),
            )
            if on
        ]
        if refused:
            raise ValueError(
                f"model.keystore_bits does not run {', '.join(refused)}: the store is "
                "one causal read before the final block of a one-pass stack; those "
                "mechanisms rerun or rewrite the stream it addresses"
            )
    if model.self_cost < -1.0:
        raise ValueError(
            f"model.self_cost={model.self_cost} is not a penalty; -1 disables the gates, "
            "0 is the no-penalty control and a positive value is the nats per unit share"
        )
    if model.self_cost_form not in ("log", "linear"):
        raise ValueError(f"model.self_cost_form={model.self_cost_form!r} is not log or linear")
    if model.self_cost_form == "linear" and (
        model.self_cost_param_weight < 0.0 or model.self_cost_loop_weight < 0.0
    ):
        raise ValueError(
            "model.self_cost_param_weight and model.self_cost_loop_weight must be >= 0: "
            "a negative weight would reward permanent parameters or passes"
        )
    if model.self_cost >= 0.0:
        #: The gated path is the plain loop: one window, one stream, no per-pass state.
        #: Every other router or per-pass bookkeeper would either double-count the depth
        #: or read a pass index that a skipped pass no longer matches.
        if model.loop_passes < 2:
            raise ValueError("model.self_cost needs loop_passes >= 2: there is no pass to skip")
        if train.accum != 1:
            raise ValueError(
                "model.self_cost needs train.accum = 1: each micro-batch runs its own "
                "forward and would overwrite the gates the previous one charged"
            )
        if model.activation_store != "bf16":
            raise ValueError(
                "model.self_cost needs model.activation_store = 'bf16': the fp4/fp8 "
                "store replays the loop as one checkpointed segment and never sees the gates"
            )
        refused = [
            name
            for name, on in (
                ("mod", model.mod),
                ("mor", model.mor),
                ("loop_streams > 1", model.loop_streams > 1),
                ("sleep_chunks", model.sleep_chunks > 0),
                ("patch_size > 1", model.patch_size > 1),
                ("vision", model.vision),
                ("tape_cells", model.tape_cells > 0),
                ("loop_depth_cascade", model.loop_depth_cascade > 0),
                ("cascade_entropy_threshold", model.cascade_entropy_threshold > 0),
                ("loop_depth_sampling", model.loop_depth_sampling),
                ("loop_loss_weight", model.loop_loss_weight > 0),
                ("loop_self_distill", model.loop_self_distill > 0),
                ("loop_log_pass_loss", model.loop_log_pass_loss),
                ("loop_stagger", model.loop_stagger),
                ("pass_attention", model.pass_attention),
                ("loop_pass_mix", model.loop_pass_mix),
            )
            if on
        ]
        if refused:
            raise ValueError(
                f"model.self_cost does not run {', '.join(refused)}: the execution gate "
                "replaces the per-pass bookkeeping those mechanisms read"
            )
    if model.patch_size > 1:
        if model.seq_len % model.patch_size:
            raise ValueError(
                f"model.seq_len {model.seq_len} is not a multiple of patch_size "
                f"{model.patch_size}: the trailing bytes would be silently dropped"
            )
        if model.patch_width % 4:
            raise ValueError(
                f"model.patch_width {model.patch_width} must be a multiple of 4: the local "
                "encoder and decoder run four heads"
            )
        if model.loop_loss_weight or model.loop_self_distill or model.loop_halt_head:
            raise ValueError(
                "patch_size > 1 with loop_loss_weight, loop_self_distill or loop_halt_head "
                "would discard that loss: patch mode supervises the decoder only"
            )
    #: A byte model runs on 256 values plus an end marker; a token model on the shared
    #: vocabulary. Anything else means two vocabularies compete for the same answer.
    #: The corpus and the model must share one index space. A corpus encoded with the
    #: special ids and a model built on the base table dies on the first embedding lookup,
    #: and a mask built from the wrong tokenizer finds no turns at all and reports a clean
    #: zero rather than an error.
    _vocabularies = {DEFAULT_VOCAB, CHAT_VOCAB, 257}
    if config.data.tokenizer.name == "tokenizer32k_special.json":
        _vocabularies.add(CHAT_VOCAB)
    if model.vocab not in _vocabularies:
        raise ValueError(
            f"model.vocab must be {DEFAULT_VOCAB}, {CHAT_VOCAB} or 257, got {model.vocab}"
        )
    #: A byte model keeps a tokenizer path for the chat format but encodes its corpus as
    #: raw bytes plus an end marker, so the comparison does not apply to it.
    _tokenizer_vocab = 0 if model.vocab == 257 else _tokenizer_size(config.data.tokenizer)
    if _tokenizer_vocab and model.vocab < _tokenizer_vocab:
        raise ValueError(
            f"model.vocab={model.vocab} cannot index {config.data.tokenizer.name}, which "
            f"emits ids up to {_tokenizer_vocab - 1}: the corpus would embed out of range"
        )
    if train.tokens <= 0:
        raise ValueError(f"train.tokens must be > 0, got {train.tokens}")
    if train.eval_batches <= 0:
        raise ValueError(f"train.eval_batches must be > 0, got {train.eval_batches}")
    if train.eval_every <= 0:
        raise ValueError(f"train.eval_every must be > 0, got {train.eval_every}")
    if train.max_file_mb < 0:
        raise ValueError(f"train.max_file_mb must be >= 0, got {train.max_file_mb}")
    if train.ckpt_every <= 0:
        raise ValueError(f"train.ckpt_every must be > 0, got {train.ckpt_every}")
    if train.grad_clip <= 0:
        raise ValueError(f"train.grad_clip must be > 0, got {train.grad_clip}")
    if train.bytes_per_token <= 0:
        raise ValueError(f"train.bytes_per_token must be > 0, got {train.bytes_per_token}")
    if not 0.0 <= train.warmup < 1.0:
        raise ValueError(f"train.warmup must be in [0, 1), got {train.warmup}")
    if not 0.0 <= train.warmup_start <= 1.0:
        raise ValueError(f"train.warmup_start must be in [0, 1], got {train.warmup_start}")
    if not 0.0 <= train.min_lr_ratio <= 1.0:
        raise ValueError(f"train.min_lr_ratio must be in [0, 1], got {train.min_lr_ratio}")
    if train.schedule not in ("wsd", "cosine", "constant"):
        raise ValueError(
            f"train.schedule must be one of wsd, cosine, constant, got {train.schedule!r}"
        )
    if data.kind not in ("pretrain", "sft"):
        raise ValueError(f"data.kind must be pretrain or sft, got {data.kind!r}")
    #: Replay is a fraction of every SFT window; a path with no fraction (or a fraction
    #: with no path) would look configured and replay nothing.
    if not 0.0 <= data.replay_fraction < 1.0:
        raise ValueError(
            f"data.replay_fraction={data.replay_fraction} is not in [0, 1): a negative "
            "fraction is not a share, and 1.0 would train on no SFT tokens at all"
        )
    if data.replay_fraction > 0.0:
        if data.replay is None:
            raise ValueError(
                "data.replay_fraction > 0 needs data.replay: there is no pretraining "
                "stream to sample, and a replay share with no source is a silent no-op"
            )
        if data.kind != "sft":
            raise ValueError(
                f"data.replay_fraction={data.replay_fraction} is an SFT mix: set "
                "data.kind = 'sft', or leave the fraction at 0 for a pretrain stream"
            )
    elif data.replay is not None:
        raise ValueError(
            "data.replay is set but data.replay_fraction is 0: no window would ever "
            "draw from it; set the fraction or remove the path"
        )
    if train.gate_every < 0:
        raise ValueError(f"train.gate_every must be >= 0, got {train.gate_every}")
    if train.gate_every > 0 and data.base_heldout is None:
        raise LoudError(
            "train.gate_every > 0 needs data.base_heldout",
            "the gate measures the pretraining held-out split, not the SFT held-out: "
            "point data.base_heldout at the base run's held-out bin",
        )
    if train.optimizer not in ("adamw", "adana", "muon", "adamw8bit", "flip"):
        raise ValueError(
            "train.optimizer must be adamw, adana, muon, adamw8bit or flip, got "
            f"{train.optimizer!r}"
        )
    if train.shadow_dtype not in ("fp32", "bf16"):
        raise ValueError(
            f"train.shadow_dtype={train.shadow_dtype!r} is not fp32 or bf16: a name with "
            "no storage path would run fp32 under a bf16 label"
        )
    if train.shadow_dtype == "bf16" and train.optimizer != "adamw8bit":
        raise ValueError(
            "train.shadow_dtype='bf16' needs optimizer='adamw8bit': the in-place AdamW "
            "step rounds a 1e-5 update to zero in bf16, while the 8-bit engine's "
            "stochastic rounding is what keeps the shadow moving"
        )
    if model.moe_dispatch not in ("eager", "capacity"):
        raise ValueError(f"model.moe_dispatch={model.moe_dispatch!r} is not eager or capacity")
    if model.moe_dispatch == "capacity" and not model.moe_experts:
        raise ValueError(
            "model.moe_dispatch='capacity' needs moe_experts > 0: there is no routed "
            "dispatch to make fixed-shape"
        )
    if model.moe_capacity < 0:
        raise ValueError(f"model.moe_capacity must be >= 0, got {model.moe_capacity}")
    if train.cuda_graph and model.moe_experts and model.moe_dispatch != "capacity":
        raise LoudError(
            f"cuda_graph needs moe_dispatch='capacity', got {model.moe_dispatch!r} with "
            f"moe_experts={model.moe_experts}",
            "the eager MoE gathers each expert's exact rows with nonzero, so a captured "
            "graph freezes one routing shape; use capacity dispatch or turn the graph off",
        )
    if not 0.0 <= train.flip_gamma < 1.0:
        raise ValueError(
            f"train.flip_gamma={train.flip_gamma} is not in [0, 1): at 1 the evidence "
            "never takes a new gradient and no flip can happen"
        )
    if train.flip_tau <= 0.0:
        raise ValueError(
            f"train.flip_tau={train.flip_tau} must be > 0: the threshold is in units of "
            "the first step's mean |gradient|, and zero flips every element at once"
        )
    if train.flip_budget < 0:
        raise ValueError(f"train.flip_budget={train.flip_budget} must be >= 0")
    if train.lr_muon <= 0:
        raise ValueError(f"train.lr_muon must be > 0, got {train.lr_muon}")
    if train.lr_adamw <= 0:
        raise ValueError(f"train.lr_adamw must be > 0, got {train.lr_adamw}")
    if train.omega < 0:
        raise ValueError(f"train.omega must be >= 0, got {train.omega}")
    if not (0.0 <= model.loop_self_distill <= 1.0):
        raise ValueError(
            f"model.loop_self_distill must be in [0, 1], got {model.loop_self_distill}"
        )
    if not (0.0 <= model.loop_loss_weight <= 1.0):
        raise ValueError(f"model.loop_loss_weight must be in [0, 1], got {model.loop_loss_weight}")
    if model.loop_passes > 1 and model.loop_loss_weight == 0.0:
        #: The loop unrolls every pass, but only the last state reaches the loss. Earlier
        #: passes then get gradient only through the state they hand on, which is free to
        #: compress it; a depth arm trained this way measures the drift, not the depth.
        warnings.warn(
            f"model.loop_passes={model.loop_passes} with loop_loss_weight=0.0: only the "
            "final pass is supervised, earlier passes are unsupervised. Set "
            "loop_loss_weight > 0 to train every pass, or pass 1 for a single pass.",
            stacklevel=2,
        )
    if model.loop_lipschitz_every < 1:
        raise ValueError(
            f"model.loop_lipschitz_every must be >= 1, got {model.loop_lipschitz_every}: it is a "
            "modulus divisor and zero would crash the first calibration"
        )
    if not (0.0 < model.loop_agree_stop <= 1.0):
        raise ValueError(
            f"model.loop_agree_stop must be in (0, 1], got {model.loop_agree_stop}: a smaller "
            "value exits on the first pass and a larger one disables the rule silently"
        )
    if model.loop_residual_stop < 0:
        raise ValueError(f"model.loop_residual_stop must be >= 0, got {model.loop_residual_stop}")
    if model.loop_no_skip and model.loop_form != "pure":
        raise ValueError(
            "model.loop_no_skip needs loop_form = 'pure': the extra passes are the loop, and a "
            "residual pass keeps the identity term that makes the map non-contractive"
        )
    if model.loop_form not in ("residual", "pure", "krylov"):
        raise ValueError(f"model.loop_form must be residual, pure or krylov, got {model.loop_form}")
    if model.loop_pass_signal not in ("off", "embed", "film", "adapter"):
        raise ValueError(
            "model.loop_pass_signal must be off, embed, film or adapter, got "
            f"{model.loop_pass_signal!r}"
        )
    if model.loop_pass_signal != "off":
        if model.loop_passes < 2:
            raise ValueError(
                "model.loop_pass_signal needs loop_passes >= 2: with one pass there is no "
                "second pass to distinguish"
            )
        if model.activation_store != "bf16":
            raise ValueError(
                "model.loop_pass_signal needs model.activation_store = 'bf16': the fp4/fp8 "
                "store replays the loop as one segment and the first pass never reads the "
                "signal"
            )
        refused = [
            name
            for name, on in (
                ("loop_streams > 1", model.loop_streams > 1),
                ("mor", model.mor),
                ("loop_scan", model.loop_scan),
                ("loop_depth_cascade", model.loop_depth_cascade > 0),
                ("cascade_entropy_threshold", model.cascade_entropy_threshold > 0),
            )
            if on
        ]
        if refused:
            raise ValueError(
                "model.loop_pass_signal is wired on the plain run_loop path; turn off "
                f"{', '.join(refused)} so every pass reads the same signal"
            )
    if not (0.0 <= model.loop_spectral <= 1.0):
        raise ValueError(f"model.loop_spectral must be in [0, 1], got {model.loop_spectral}")
    if not (0.0 <= model.loop_anchor <= 1.0):
        raise ValueError(f"model.loop_anchor must be in [0, 1], got {model.loop_anchor}")
    if model.loop_omega < 0.0:
        raise ValueError(f"model.loop_omega must be >= 0, got {model.loop_omega}")
    if model.loop_omega > 0.0:
        if model.loop_form != "pure":
            raise ValueError(
                "model.loop_omega is the pure loop's over-relaxation: the residual pass "
                "already adds its branch, and a Krylov step has its own rule"
            )
        if model.loop_passes < 2:
            raise ValueError(
                "model.loop_omega needs loop_passes >= 2: with one pass there is no extra "
                "pass to relax"
            )
        if model.loop_pure_norm:
            raise ValueError(
                "model.loop_omega and model.loop_pure_norm are two answers to the same "
                "collapse; normalising the relaxed state would hide whether the map moved"
            )
        if model.loop_anchor > 0.0:
            raise ValueError(
                "model.loop_omega and model.loop_anchor both rewrite the pure pass: run one "
                "so the reported curve has one mechanism in it"
            )
        if (
            model.loop_streams > 1
            or model.mor
            or model.loop_scan
            or model.loop_depth_cascade
            or model.cascade_entropy_threshold
        ):
            raise ValueError(
                "model.loop_omega is implemented on the plain run_loop path; turn off "
                "loop_streams, mor, loop_scan and the cascade"
            )
    if model.loop_anchor and model.loop_passes < 2:
        raise ValueError(
            "model.loop_anchor needs loop_passes >= 2: with one pass there is no extra pass to damp"
        )
    if model.loop_anchor and (
        model.loop_streams > 1
        or model.mor
        or model.loop_scan
        or model.loop_depth_cascade
        or model.cascade_entropy_threshold
    ):
        raise ValueError(
            "model.loop_anchor is implemented on the plain run_loop path; "
            "turn off loop_streams, mor, loop_scan and the cascade"
        )
    if not (0.0 < model.loop_contract <= 1.0):
        raise ValueError(f"model.loop_contract must be in (0, 1], got {model.loop_contract}")
    if model.hbit_bits not in (0, 4):
        raise ValueError(f"model.hbit_bits must be 0 or 4, got {model.hbit_bits}")
    if model.weight_qat not in ("ternary_native", "int4_native") and not (
        model.weight_qat == "none" and train.research
    ):
        raise LoudError(
            f"model.weight_qat={model.weight_qat!r} is not a product mode",
            "the product builds ternary_native (2-bit) or int4_native (4-bit) weights; "
            "the dense arm is a research control only: set train.research=true, which "
            "the run journal records, and never report its numbers as a product result",
        )
    if model.weight_qat == "int4_native":
        #: The four-bit body swaps to `lowbit.NativeInt4Linear`; the ternary knobs wire a
        #: path it never calls, so one is a silent no-op and the other arms a counter with
        #: no build. Refuse the combination instead of training a config that lies.
        if model.lowbit_mode != "off":
            raise LoudError(
                f"model.lowbit_mode={model.lowbit_mode!r} drives the ternary codes' GEMM, "
                "which a four-bit body never calls",
                "set lowbit_mode=off, or train the ternary arm with weight_qat=ternary_native",
            )
        if model.hi_precision_blocks:
            raise LoudError(
                f"model.hi_precision_blocks={model.hi_precision_blocks} widens blocks "
                "beside ternary ones; every block is already four-bit",
                "set hi_precision_blocks=0",
            )
        if model.factor_bits != 4:
            #: The factor pair is a `FactorLinear`, which `native_int4ize` does not reach;
            #: the int4 arm reads it at four bits by construction. A two-bit declaration
            #: would train a width the four-bit file anchor never charges (and, at
            #: `ffn_tsct_rank=0`, declares a width nothing reads), so the keys have to
            #: agree. `hi_precision_blocks` is exempt: it widens only the first blocks
            #: beside a ternary body whose `factor_bits` still prices the rest.
            raise LoudError(
                f"model.factor_bits={model.factor_bits} with weight_qat=int4_native",
                "the four-bit body reads its FFN factor pair at four bits; set "
                "factor_bits=4, or train with weight_qat=ternary_native",
            )
    if model.weight_bits_schedule:
        #: Parse first: every grammar refusal (a width that rises, a tail under 5%, a last
        #: width above ternary) is the schedule's own, and its message names the entry.
        parse_bits_schedule(model.weight_bits_schedule)
        if model.weight_qat != "ternary_native":
            raise ValueError(
                f"model.weight_bits_schedule needs weight_qat=ternary_native, got "
                f"{model.weight_qat!r}: only the ternarised projections carry a width to anneal"
            )
        if model.ffn_tsct_rank:
            raise LoudError(
                f"model.weight_bits_schedule does not reach the ffn_tsct_rank="
                f"{model.ffn_tsct_rank} factor pair",
                "the factor width is set by factor_bits and the schedule moves only the "
                "dense projections; run the anneal with ffn_tsct_rank=0",
            )
        if train.cuda_graph:
            raise LoudError(
                "cuda_graph cannot capture a weight_bits_schedule",
                "one capture bakes one width into every replay, so the tail would train at "
                "the width of the first step; run the anneal eager",
            )
    if model.ffn_tsct_rank < 0:
        raise ValueError(f"model.ffn_tsct_rank must be >= 0, got {model.ffn_tsct_rank}")
    if model.factor_bits not in (2, 4):
        raise ValueError(f"model.factor_bits must be 2 or 4, got {model.factor_bits}")
    if model.embed_rank < 0:
        raise ValueError(f"model.embed_rank must be >= 0, got {model.embed_rank}")
    if model.embed_rank and model.embed_rank >= model.d_model:
        raise ValueError(f"model.embed_rank={model.embed_rank} must be < d_model={model.d_model}")
    if model.format_rank < 0:
        raise ValueError(f"model.format_rank must be >= 0, got {model.format_rank}")
    if model.format_rank:
        #: Only the paths that call `model.head` can carry the residual. Patch mode
        #: scores the local decoder's own logits through an identity head, and a
        #: separate MTP arm builds untied per-horizon heads, so either would build the
        #: correction and never apply it (or apply it to one horizon only).
        refused = [
            name
            for name, on in (
                ("patch_size > 1", model.patch_size > 1),
                (
                    "mtp_mode = 'separate' with mtp_tokens > 0",
                    model.mtp_tokens > 0 and model.mtp_mode == "separate",
                ),
            )
            if on
        ]
        if refused:
            raise LoudError(
                f"model.format_rank={model.format_rank} does not run {', '.join(refused)}: "
                "the correction is added at the one shared output head, and those paths "
                "read logits from a different head the format head cannot reach",
                "patch mode supervises the local decoder, and separate MTP heads score "
                "every horizon with its own matrix; run the format head on the tied head",
            )
    if model.ffn_act not in FFN_ACTS:
        raise ValueError(
            f"model.ffn_act must be one of {', '.join(FFN_ACTS)}, got {model.ffn_act!r}"
        )
    if model.memory_ffn_rows < 0:
        raise ValueError(f"model.memory_ffn_rows must be >= 0, got {model.memory_ffn_rows}")
    if model.memory_ffn_rows and model.memory_ffn_shards < 1:
        raise ValueError(
            f"model.memory_ffn_shards={model.memory_ffn_shards} places no row on a shard"
        )
    if model.memory_ffn_rows % max(model.memory_ffn_shards, 1):
        raise ValueError(
            f"model.memory_ffn_rows={model.memory_ffn_rows} is not a multiple of "
            f"memory_ffn_shards={model.memory_ffn_shards}; a short shard would be a "
            "different-shaped parameter and break the route-by-index contract"
        )
    if model.memory_ffn_rows and model.memory_ffn_rows < model.memory_ffn_shards:
        raise ValueError(f"model.memory_ffn_rows={model.memory_ffn_rows} leaves a shard empty")
    if model.memory_ffn_hybrid and not model.memory_ffn_rows:
        raise ValueError(
            "model.memory_ffn_hybrid=True needs memory_ffn_rows > 0; there is nothing to gate"
        )
    if model.moe_experts < 0:
        raise ValueError(f"model.moe_experts must be >= 0, got {model.moe_experts}")
    if model.moe_experts and not 1 <= model.moe_topk <= model.moe_experts:
        raise ValueError(
            f"model.moe_topk={model.moe_topk} is outside [1, moe_experts={model.moe_experts}]"
        )
    if model.moe_shared not in (0, 1):
        raise ValueError(f"model.moe_shared must be 0 or 1, got {model.moe_shared}")
    short = min(model.d_model, model.d_ffn)
    if model.ffn_tsct_rank > short:
        raise ValueError(
            f"model.ffn_tsct_rank={model.ffn_tsct_rank} exceeds min(d_model, d_ffn)={short}"
        )
    if not 1 <= model.loop_passes <= 1024:
        #: 1024 is 1M tokens at the 1,024-token slice the scan uses; the cap is a
        #: guard against a typo, not a property of the recurrence.
        raise ValueError(f"model.loop_passes must be in [1, 1024], got {model.loop_passes}")
    if model.loop_streams not in (1, 2):
        raise ValueError(
            f"model.loop_streams must be 1 or 2, got {model.loop_streams}: two states is "
            "the dual-stream loop; more would only lengthen the combine and the exchange"
        )
    if model.loop_streams > 1:
        #: Each stream gets `loop_passes // loop_streams` passes, and the exchange sits at
        #: the half of that run, so a stream needs at least two passes for the exchange to
        #: have a before and an after.
        if model.loop_passes % model.loop_streams or model.loop_passes < 4:
            raise ValueError(
                f"model.loop_streams={model.loop_streams} needs an even loop_passes >= 4, "
                f"got {model.loop_passes}: every stream must run at least two passes"
            )
        if model.loop_form not in ("residual", "pure"):
            raise ValueError(
                f"model.loop_streams={model.loop_streams} is wired for loop_form residual "
                f"or pure, got {model.loop_form!r}"
            )
        refused = [
            name
            for name, on in (
                ("loop_scan", model.loop_scan),
                ("mor", model.mor),
                ("mod", model.mod),
                ("tape_cells", model.tape_cells > 0),
                ("pass_attention", model.pass_attention),
                ("loop_pass_mix", model.loop_pass_mix),
                ("loop_depth_cascade", model.loop_depth_cascade > 0),
                ("cascade_entropy_threshold", model.cascade_entropy_threshold > 0.0),
                ("loop_stagger", model.loop_stagger),
                ("loop_halt_head", model.loop_halt_head),
                ("adaptive_loop", model.adaptive_loop),
                ("loop_depth_sampling", model.loop_depth_sampling),
                ("sleep_chunks", model.sleep_chunks > 0),
            )
            if on
        ]
        if refused:
            raise ValueError(
                f"model.loop_streams={model.loop_streams} is not composed with "
                f"{', '.join(refused)}: those mechanisms own the extra passes or read "
                "one stream's exit decision, and `run_dual` replaces both"
            )
        if config.train.cuda_graph:
            raise ValueError(
                "model.loop_streams=2 and train.cuda_graph do not combine yet: the "
                "captured step reports `loop_passes - 1` loop calls, not streams * "
                "passes; run the graph off"
            )
    if not 0.0 <= model.loop_start_frac < model.loop_end_frac <= 1.0:
        raise ValueError(
            "model.loop_start_frac must be < loop_end_frac, both in [0, 1], got "
            f"[{model.loop_start_frac}, {model.loop_end_frac}]"
        )
    if model.adaptive_loop and not 0.0 < model.adaptive_threshold < 1.0:
        raise ValueError(
            "model.adaptive_threshold must be in (0, 1) when adaptive_loop is true, got "
            f"{model.adaptive_threshold}"
        )
    if not 0.0 <= model.token_merge_ratio <= 0.5:
        raise ValueError(
            f"model.token_merge_ratio must be in [0, 0.5], got {model.token_merge_ratio}: "
            "only the odd half of a window can be merged into the even half"
        )
    if model.token_merge_ratio:
        if model.token_merge_window < 4 or model.token_merge_window % 2:
            raise ValueError(
                f"model.token_merge_window must be even and >= 4, got {model.token_merge_window}"
            )
        if model.token_merge_window > model.seq_len:
            raise ValueError(
                f"model.token_merge_window={model.token_merge_window} is longer than "
                f"seq_len={model.seq_len}: no window would ever match"
            )
        if model.patch_size > 1 or model.loop_scan or model.sleep_chunks:
            raise ValueError(
                "token_merge does not run with patch_size > 1, loop_scan or sleep_chunks: "
                "those paths hand vectors or chunks to the blocks and bypass the merge"
            )
        if model.loop_passes > 1 or model.mod or model.mor:
            raise ValueError(
                "token_merge needs the plain single-pass dense stack: the loop, MoD and "
                "MoR call the blocks themselves and would drop the original positions"
            )
        if model.attn_parallax:
            raise ValueError(
                "token_merge does not thread original positions through the Parallax "
                "forward; run plain GQA"
            )
    if not 0.0 < model.mod_capacity <= 1.0:
        raise ValueError(f"model.mod_capacity must be in (0, 1], got {model.mod_capacity}")
    if model.mod_every < 1:
        raise ValueError(f"model.mod_every must be >= 1, got {model.mod_every}")
    if model.mod_aux_coef < 0.0:
        raise ValueError(f"model.mod_aux_coef must be >= 0, got {model.mod_aux_coef}")
    if model.mor_aux_coef < 0.0:
        raise ValueError(f"model.mor_aux_coef must be >= 0, got {model.mor_aux_coef}")
    if model.loop_depth_sampling and config.train.cuda_graph:
        raise ValueError(
            "model.loop_depth_sampling and train.cuda_graph do not combine: the graph "
            "captures one fixed pass count; run the graph off"
        )
    if model.loop_depth_cascade and config.train.cuda_graph:
        raise ValueError(
            "model.loop_depth_cascade and train.cuda_graph do not combine: the cascade "
            "gathers each row's hard tokens into a shorter window, so every step's shape "
            "is a device value; run the graph off"
        )
    if model.cascade_entropy_threshold and config.train.cuda_graph:
        raise ValueError(
            "model.cascade_entropy_threshold and train.cuda_graph do not combine: the "
            "window cascade reads its mean entropy on the host and picks the pass count "
            "from it, which a replay cannot do; run the graph off"
        )
    if model.loop_depth_cascade:
        if model.loop_passes < 2 or model.loop_depth_cascade >= model.loop_passes:
            raise ValueError(
                f"model.loop_depth_cascade={model.loop_depth_cascade} must be in [1, "
                f"loop_passes={model.loop_passes}): the guaranteed passes come before the "
                "entropy gate, and at least one extra pass must remain to save"
            )
        if not 0.0 <= model.cascade_easy_frac < 1.0:
            raise ValueError(
                f"model.cascade_easy_frac must be in [0, 1), got {model.cascade_easy_frac}: "
                "a fraction of one stops every token and trains no extra pass"
            )
        if model.loop_form != "residual" or model.loop_no_skip:
            raise ValueError(
                "model.loop_depth_cascade is wired into the residual loop only: the "
                "gathered subset has no meaning for the pure or Krylov map"
            )
        refused = [
            name
            for name, on in (
                ("loop_scan", model.loop_scan),
                ("mor", model.mor),
                ("mod", model.mod),
                ("pass_attention", model.pass_attention),
                ("loop_pass_mix", model.loop_pass_mix),
                ("loop_pass_film", model.loop_pass_film),
                ("tape_cells", model.tape_cells > 0),
                ("loop_depth_sampling", model.loop_depth_sampling),
            )
            if on
        ]
        if refused:
            raise ValueError(
                f"model.loop_depth_cascade is not composed with {', '.join(refused)}: the "
                "cascade gathers the hard-token subsequence and those mechanisms read the "
                "full window. Run the cascade arm without them."
            )
    if model.cascade_entropy_threshold < 0.0:
        raise ValueError(
            f"model.cascade_entropy_threshold must be >= 0, got "
            f"{model.cascade_entropy_threshold}: entropy is positive, so a negative "
            "threshold is always off and is almost certainly a typo"
        )
    if model.cascade_entropy_threshold:
        if model.loop_passes < 3:
            raise ValueError(
                f"model.cascade_entropy_threshold needs loop_passes >= 3, got "
                f"{model.loop_passes}: the easy branch finishes at two passes, so a "
                "shorter loop saves nothing"
            )
        if model.loop_depth_cascade:
            raise ValueError(
                "model.loop_depth_cascade and model.cascade_entropy_threshold are two "
                "different cascades; run one arm at a time"
            )
        refused = [
            name
            for name, on in (
                ("loop_scan", model.loop_scan),
                ("mor", model.mor),
            )
            if on
        ]
        if refused:
            raise ValueError(
                f"model.cascade_entropy_threshold is not composed with {', '.join(refused)}: "
                "those paths replace `run_loop` and would read the threshold as a no-op"
            )
    if model.cascade_entropy_threshold and config.train.cuda_graph:
        raise ValueError(
            "model.cascade_entropy_threshold and train.cuda_graph do not combine: the "
            "number of passes is data-dependent, and a captured step fixes it. Run the "
            "graph off"
        )
    if model.loop_depth_cascade and config.train.cuda_graph:
        raise ValueError(
            "model.loop_depth_cascade and train.cuda_graph do not combine: the hard-token "
            "count is data-dependent, and a captured step fixes every shape. Run the "
            "graph off"
        )
    if model.mor and model.loop_passes < 2:
        raise ValueError(
            f"model.mor needs at least one extra pass, got loop_passes={model.loop_passes}"
        )
    if model.mod and model.loop_passes > 1:
        raise ValueError(
            "model.mod and loop_passes > 1 are not composed in this build; "
            "run MoD or the loop as separate A/B arms"
        )
    if model.mod and model.mor:
        raise ValueError("model.mod and model.mor are separate arms, not composed")
    anti = config.antihalluc
    if anti.steering_strength < 0.0:
        raise ValueError(f"antihalluc.steering_strength must be >= 0, got {anti.steering_strength}")
    if not -model.layers <= anti.steering_layer < model.layers:
        raise ValueError(
            f"antihalluc.steering_layer must be in [-{model.layers}, {model.layers}), "
            f"got {anti.steering_layer}"
        )
    if anti.eval and anti.eval_set is None:
        raise ValueError("antihalluc.eval is true but antihalluc.eval_set is missing")
    if anti.eval_set is not None and not anti.eval_set.exists():
        raise ValueError(f"antihalluc.eval_set does not exist: {anti.eval_set}")
    # Parsed-but-unused switches are worse than absent ones: the run's report would
    # claim the pipeline ran. Refuse at load instead of pretending to wire them later.
    for name, enabled in (
        ("eval", anti.eval),
        ("sft_grounding", anti.sft_grounding),
        ("verifier", anti.verifier),
    ):
        if enabled:
            raise LoudError(
                f"antihalluc.{name} is true but it is not wired into the trainer",
                "nothing consumes this switch yet; set it false rather than trusting a "
                "report it never produced",
            )
    if anti.hallucination_steering:
        if anti.steering_strength <= 0.0:
            raise ValueError("antihalluc.hallucination_steering needs a positive strength")
        if anti.calibration is None:
            raise ValueError("antihalluc.hallucination_steering needs antihalluc.calibration")
        if not anti.calibration.exists():
            raise ValueError(f"antihalluc.calibration does not exist: {anti.calibration}")
        if train.torch_compile or train.cuda_graph:
            raise ValueError(
                "antihalluc.hallucination_steering is a forward hook and cannot run "
                "inside torch_compile or cuda_graph"
            )
    if model.vision:
        if not 1 <= model.vision_tokens < model.seq_len:
            raise ValueError(
                f"model.vision_tokens must be in [1, seq_len), got {model.vision_tokens}"
            )
    elif model.vision_tokens != 0:
        raise ValueError(
            f"model.vision_tokens={model.vision_tokens} with vision=false; set vision=true or 0"
        )
    if model.vision_encoder:
        if model.vision or model.vision_tokens:
            raise ValueError(
                "model.vision_encoder cannot run with the placeholder projector; "
                "run one vision interface"
            )
        if not 0 <= model.vision_marker < model.vocab:
            raise ValueError(
                f"model.vision_marker must be in [0, vocab), got {model.vision_marker}; "
                "the production 64k plan reserves 65526"
            )
        if model.vision_patch <= 0 or model.vision_image_size % model.vision_patch:
            raise ValueError(
                f"model.vision_patch {model.vision_patch} does not tile "
                f"model.vision_image_size {model.vision_image_size}"
            )
    elif model.vision_marker != -1:
        raise ValueError(
            f"model.vision_marker={model.vision_marker} with vision_encoder=false; "
            "set vision_encoder=true or vision_marker=-1"
        )
    if model.slot_bits:
        if model.slot_bits < 2 or model.slot_bits % 2:
            raise ValueError(
                f"model.slot_bits={model.slot_bits} cannot be split into two half keys; "
                "use an even value >= 2, or 0 to turn slots off"
            )
        if model.slot_bits > 24:
            raise ValueError(
                f"model.slot_bits={model.slot_bits} allocates 2**24 rows; the table is "
                "the index cost this design exists to avoid, cap it at 24"
            )
        if model.slot_key_dim < 1:
            raise ValueError(f"model.slot_key_dim must be > 0, got {model.slot_key_dim}")
        if model.slot_dim < 0 or model.slot_dim > 4 * model.d_model:
            raise ValueError(f"model.slot_dim={model.slot_dim} is outside [0, 4*d_model]")
        if model.slot_copy_weight < 0.0:
            raise ValueError(
                f"model.slot_copy_weight={model.slot_copy_weight} would push the read "
                "map away from the stored token"
            )
    elif model.slot_dim or model.slot_corpus_write or model.slot_copy_weight:
        raise ValueError(
            "slot_dim/slot_corpus_write/slot_copy_weight are set while slot_bits=0; "
            "turn the slot memory on or clear them"
        )
    kinds = expand_pattern(model.attn_pattern, model.layers)
    if model.c_lat < 0 or model.c_lat > model.d_model:
        raise ValueError(f"model.c_lat must be in [0, d_model], got {model.c_lat}")
    if model.kda_chunk < 1:
        raise ValueError(f"model.kda_chunk must be > 0, got {model.kda_chunk}")
    if model.step_jepa_weight < 0.0:
        raise ValueError(
            f"model.step_jepa_weight={model.step_jepa_weight} would reward a bad "
            "next-segment prediction; use 0.0 to turn the objective off"
        )
    if (
        model.step_jepa_var_weight < 0.0
        or model.step_jepa_cov_weight < 0.0
        or model.step_jepa_contrast_weight < 0.0
    ):
        raise ValueError(
            "model.step_jepa_var_weight/step_jepa_cov_weight/step_jepa_contrast_weight "
            "must be >= 0: a negative anti-collapse/contrastive weight rewards "
            "collapsing latents or repelling the true next segment"
        )
    if model.step_jepa_weight > 0.0 and model.patch_size > 1:
        raise ValueError(
            "model.step_jepa_weight > 0 with patch_size > 1: the patcher hands "
            "vectors, not token rows, so there are no turn segments to encode"
        )
    if model.step_jepa_weight > 0.0:
        #: Mirrors the loss gate in `model_loss.loss`: the JEPA piece only fires
        #: with an SFT mask (`mask is not None`), outside `cuda_graph` capture
        #: (`segment_loss` synchronises to the host per row), and with no scan
        #: pass slicing (`pass_width is None`). Configured on without those, the
        #: head would be built and the counter never fire: refuse at load.
        refused = [
            name
            for name, on in (
                ("data.kind != 'sft' (no SFT mask)", data.kind != "sft"),
                ("train.cuda_graph", train.cuda_graph),
                ("model.loop_scan", model.loop_scan),
            )
            if on
        ]
        if refused:
            raise ValueError(
                f"model.step_jepa_weight={model.step_jepa_weight} > 0 does not run "
                f"with {', '.join(refused)}: the JEPA loss needs an SFT mask, no "
                "cuda_graph capture and no scan pass slices, so it could never "
                "fire; set step_jepa_weight = 0 or drop the named setting"
            )
    if model.step_jepa_weight > 0.0 and model.sleep_chunks > 1:
        raise ValueError(
            "model.step_jepa_weight > 0 with sleep_chunks > 1: the sleep path "
            "scores chunk by chunk and never holds the whole turn hidden stream"
        )
    if "kda" in kinds and model.seq_len % model.kda_chunk:
        raise ValueError(
            f"model.seq_len={model.seq_len} does not tile model.kda_chunk="
            f"{model.kda_chunk}; {model.seq_len % model.kda_chunk} tokens are left over"
        )
    if model.sleep_chunks < 0:
        raise ValueError(f"model.sleep_chunks must be >= 0, got {model.sleep_chunks}")
    if model.sleep_chunks:
        if "kda" not in kinds:
            raise ValueError(f"sleep_chunks needs a kda layer to carry S, got {model.sleep_chunks}")
        if model.seq_len % model.sleep_chunks:
            raise ValueError(
                f"model.sleep_chunks={model.sleep_chunks} does not tile seq_len="
                f"{model.seq_len}; {model.seq_len % model.sleep_chunks} tokens are left over"
            )
        sleep_chunk = model.seq_len // model.sleep_chunks
        if sleep_chunk % model.kda_chunk:
            raise ValueError(
                f"sleep chunk {sleep_chunk} does not tile kda_chunk={model.kda_chunk}; "
                f"{sleep_chunk % model.kda_chunk} tokens are left over"
            )
    if model.attn_parallax < 0:
        raise ValueError(f"model.attn_parallax must be >= 0, got {model.attn_parallax}")
    if model.attn_parallax > kinds.count("gqa"):
        raise ValueError(
            f"model.attn_parallax={model.attn_parallax} needs that many gqa layers, "
            f"the pattern has {kinds.count('gqa')}"
        )
    for label, path in (
        ("data.train", data.train),
        ("data.heldout", data.heldout),
        ("data.tokenizer", data.tokenizer),
    ):
        if not path.exists():
            raise ValueError(f"{label} does not exist: {path}")
