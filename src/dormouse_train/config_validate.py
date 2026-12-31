from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from dormouse_core.errors import LoudError

from .config import (
    CHAT_VOCAB,
    DEFAULT_VOCAB,
    FFN_ACTS,
    Config,
    TrainConfig,
    expand_pattern,
)
from .train.schedule import parse_bits_schedule

#: Mechanism -> predicate: a scan pass reads a different slice of the document, so these
#: mechanisms (defined over repeated passes of the same tokens) are refused with loop_scan.
SCAN_INCOMPATIBLE: dict[str, Callable[[Any, Any], bool]] = {
    "sleep_chunks": lambda m, t: m.sleep_chunks > 0,
    "activation_store": lambda m, t: t.grad_checkpoint and m.activation_store != "bf16",
}


def _tokenizer_size(path: Path) -> int:
    """Vocabulary size a tokenizer JSON can emit, or 0 when it is not a readable file."""
    try:
        payload = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return 0
    model = payload.get("model")
    table = model.get("vocab") if isinstance(model, dict) else None
    size = 0
    if isinstance(table, int):
        size = table
    elif isinstance(table, dict) and table:
        size = max(int(index) for index in table.values()) + 1
    added = payload.get("added_tokens")
    if isinstance(added, list) and added:
        size = max(
            size, max(int(item.get("id", 0)) for item in added if isinstance(item, dict)) + 1
        )
    return size


def _need(ok: bool, message: str) -> None:
    """Refuse one value unless its predicate holds."""
    if not ok:
        raise ValueError(message)


def validate(config: Config) -> None:
    """Refuse values that were wrong before the first step ran."""
    m, d, t = config.model, config.data, config.train
    _need(m.seq_len > 0, f"model.seq_len must be > 0, got {m.seq_len}")
    _need(t.batch > 0, f"train.batch must be > 0, got {t.batch}")
    _need(t.accum > 0, f"train.accum must be > 0, got {t.accum}")
    _need(
        m.lowbit_mode in ("off", "nvfp4", "fp4", "int8", "fp8"),
        f"lowbit_mode={m.lowbit_mode!r} invalid",
    )
    from .train.freeze import PATTERNS as _FREEZE_PATTERNS

    _need(t.trainable in _FREEZE_PATTERNS, f"train.trainable={t.trainable!r} unknown")
    _need(
        m.lowbit_backward in ("off", "dx", "dw", "both"),
        f"lowbit_backward={m.lowbit_backward!r} invalid",
    )
    # The fp4 dx backward segfaults cuGraphLaunch on replay at production shapes; dw-only
    # and dense capture clean, and no kernel fault reproduces under compute-sanitizer.
    if t.cuda_graph and m.lowbit_backward in ("dx", "both"):
        raise LoudError(
            f"cuda_graph cannot capture lowbit_backward={m.lowbit_backward!r}",
            "set lowbit_backward='dw' or 'off' with cuda_graph, or run dx/both eager",
        )
    _need(
        m.activation_store in ("bf16", "fp8", "fp4"),
        f"activation_store={m.activation_store!r} invalid",
    )
    _need(t.param_clip >= 0.0, f"train.param_clip must be >= 0, got {t.param_clip}")
    _need(0.0 <= t.param_clip_decay < 1.0, f"param_clip_decay={t.param_clip_decay} not in [0, 1)")
    _need(0.0 <= t.weight_average < 1.0, f"weight_average={t.weight_average} not in [0, 1)")
    _need(
        0.0 <= t.weight_average_start <= 1.0,
        f"weight_average_start={t.weight_average_start} not in [0, 1]",
    )
    _need(
        not (t.weight_average and t.weight_average_start >= 1.0),
        "weight_average_start=1.0 starts after the last step: no average would exist",
    )
    _need(
        m.activation_store == "bf16" or t.grad_checkpoint,
        f"activation_store={m.activation_store!r} needs grad_checkpoint",
    )
    _need(
        not (m.activation_store == "fp4" and t.param_clip == 0.0),
        "activation_store='fp4' needs train.param_clip > 0",
    )
    _need(t.pack_docs >= 1, f"train.pack_docs must be >= 1, got {t.pack_docs}")
    if t.pack_docs > 1:
        if m.sleep_chunks > 0:
            raise ValueError(f"train.pack_docs={t.pack_docs} does not run sleep_chunks: one window")
        _need(
            d.kind != "sft",
            "train.pack_docs and data.kind=sft do not combine: the mask is per window",
        )
    if m.loop_scan:
        declared = m.loop_scan_incompatible or tuple(SCAN_INCOMPATIBLE)
        unknown = [name for name in declared if name not in SCAN_INCOMPATIBLE]
        if unknown:
            raise ValueError(f"loop_scan_incompatible names {unknown[0]!r}, not a scan refusal")
        refused = [name for name in declared if SCAN_INCOMPATIBLE[name](m, t)]
        if refused:
            raise ValueError(
                f"loop_scan does not run {', '.join(refused)}: a pass reads a different slice"
            )
        _need(
            m.seq_len % m.loop_passes == 0,
            f"loop_scan needs seq_len to tile loop_passes exactly: {m.seq_len} % {m.loop_passes}",
        )
        _need(
            not m.loop_scan_halo or m.loop_scan_halo % m.kda_chunk == 0,
            f"loop_scan_halo={m.loop_scan_halo} is not a multiple of kda_chunk={m.kda_chunk}",
        )
        slice_width = m.seq_len // m.loop_passes
        _need(
            slice_width >= 1 and slice_width % m.kda_chunk == 0,
            f"loop_scan needs seq_len/loop_passes % kda_chunk: {slice_width} vs {m.kda_chunk}",
        )
    _need(
        m.vocab in {DEFAULT_VOCAB, CHAT_VOCAB, 257},
        f"model.vocab must be {DEFAULT_VOCAB}, {CHAT_VOCAB} or 257, got {m.vocab}",
    )
    tokenizer_vocab = 0 if m.vocab == 257 else _tokenizer_size(d.tokenizer)
    _need(
        not (tokenizer_vocab and m.vocab < tokenizer_vocab),
        f"model.vocab={m.vocab} cannot index {d.tokenizer.name} ({tokenizer_vocab} ids)",
    )
    _need(t.tokens > 0, f"train.tokens must be > 0, got {t.tokens}")
    _need(t.eval_batches > 0, f"train.eval_batches must be > 0, got {t.eval_batches}")
    _need(t.eval_every > 0, f"train.eval_every must be > 0, got {t.eval_every}")
    _need(t.max_file_mb >= 0, f"train.max_file_mb must be >= 0, got {t.max_file_mb}")
    _need(t.ckpt_every > 0, f"train.ckpt_every must be > 0, got {t.ckpt_every}")
    _need(t.grad_clip > 0, f"train.grad_clip must be > 0, got {t.grad_clip}")
    _need(t.bytes_per_token > 0, f"train.bytes_per_token must be > 0, got {t.bytes_per_token}")
    _need(0.0 <= t.warmup < 1.0, f"train.warmup must be in [0, 1), got {t.warmup}")
    _need(
        0.0 <= t.warmup_start <= 1.0, f"train.warmup_start must be in [0, 1], got {t.warmup_start}"
    )
    _need(
        0.0 <= t.min_lr_ratio <= 1.0, f"train.min_lr_ratio must be in [0, 1], got {t.min_lr_ratio}"
    )
    _need(
        t.schedule in ("wsd", "cosine", "constant"),
        f"train.schedule must be one of wsd, cosine, constant, got {t.schedule!r}",
    )
    _need(d.kind in ("pretrain", "sft"), f"data.kind must be pretrain or sft, got {d.kind!r}")
    # A negative fraction is not a share, and 1.0 would train on no SFT tokens at all.
    _need(
        0.0 <= d.replay_fraction < 1.0, f"data.replay_fraction={d.replay_fraction} is not in [0, 1)"
    )
    if d.replay_fraction > 0.0:
        _need(d.replay is not None, "data.replay_fraction > 0 needs data.replay")
        _need(
            d.kind == "sft",
            f"data.replay_fraction={d.replay_fraction} is an SFT mix: set data.kind='sft'",
        )
    elif d.replay is not None:
        raise ValueError("data.replay is set but data.replay_fraction is 0")
    _need(t.gate_every >= 0, f"train.gate_every must be >= 0, got {t.gate_every}")
    if t.gate_every > 0 and d.base_heldout is None:
        raise LoudError(
            "train.gate_every > 0 needs data.base_heldout",
            "the gate measures the pretraining held-out split",
        )
    # The adana and flip arms were removed; refuse their names here instead of an
    # AttributeError when the optimizer is built.
    if t.optimizer in ("adana", "flip"):
        raise LoudError(f"optimizer {t.optimizer!r} was removed", "use adamw8bit or muon")
    # The flip knobs went with that optimizer: a stray one must name the removal.
    for name in ("flip_gamma", "flip_tau", "flip_budget", "flip_cautious"):
        if getattr(t, name) != TrainConfig.__dataclass_fields__[name].default:
            raise LoudError(f"train.{name} is a removed flip knob", "use adamw8bit or muon")
    _need(
        t.optimizer in ("adamw", "muon", "adamw8bit"),
        f"train.optimizer must be adamw, muon or adamw8bit, got {t.optimizer!r}",
    )
    # A name with no storage path would run fp32 under a bf16 label.
    _need(
        t.shadow_dtype in ("fp32", "bf16"),
        f"train.shadow_dtype={t.shadow_dtype!r} is not fp32 or bf16",
    )
    # The in-place AdamW step rounds a 1e-5 update to zero in bf16; the 8-bit engine's
    # stochastic rounding is what keeps the shadow moving.
    _need(
        not (t.shadow_dtype == "bf16" and t.optimizer != "adamw8bit"),
        "shadow_dtype='bf16' needs optimizer='adamw8bit'",
    )
    _need(
        m.moe_dispatch in ("eager", "capacity"),
        f"moe_dispatch={m.moe_dispatch!r} is not eager or capacity",
    )
    # There is no routed dispatch to make fixed-shape.
    _need(
        not (m.moe_dispatch == "capacity" and not m.moe_experts),
        "moe_dispatch='capacity' needs moe_experts > 0",
    )
    _need(m.moe_capacity >= 0, f"model.moe_capacity must be >= 0, got {m.moe_capacity}")
    # The eager MoE gathers exact rows with nonzero shapes; a captured graph freezes one.
    if t.cuda_graph and m.moe_experts and m.moe_dispatch != "capacity":
        raise LoudError(
            f"cuda_graph needs moe_dispatch='capacity', got {m.moe_dispatch!r}",
            "the eager MoE gathers each expert's exact rows with nonzero, so a captured "
            "graph freezes one routing shape; use capacity dispatch or turn the graph off",
        )
    # At 1 the evidence never takes a new gradient and no flip can happen.
    _need(0.0 <= t.flip_gamma < 1.0, f"train.flip_gamma={t.flip_gamma} is not in [0, 1)")
    # The threshold is in units of the first step's mean |gradient|; zero flips everything.
    _need(
        t.flip_tau > 0.0 and t.flip_tau < float("inf"),
        f"train.flip_tau={t.flip_tau} must be finite and > 0",
    )
    _need(t.flip_budget >= 0, f"train.flip_budget={t.flip_budget} must be >= 0")
    _need(t.lr_muon > 0, f"train.lr_muon must be > 0, got {t.lr_muon}")
    _need(t.lr_adamw > 0, f"train.lr_adamw must be > 0, got {t.lr_adamw}")
    _need(t.omega >= 0, f"train.omega must be >= 0, got {t.omega}")
    _need(m.hbit_bits in (0, 4), f"model.hbit_bits must be 0 or 4, got {m.hbit_bits}")
    if m.weight_qat not in ("ternary_native", "int4_native"):
        raise LoudError(
            f"model.weight_qat={m.weight_qat!r} is not a product mode",
            "the product builds ternary_native (2-bit) or int4_native (4-bit) weights",
        )
    if m.weight_qat == "int4_native":
        # lowbit_mode drives the ternary codes' GEMM, which a four-bit body never calls.
        if m.lowbit_mode != "off":
            raise LoudError(
                f"lowbit_mode={m.lowbit_mode!r} drives the ternary codes' GEMM",
                "set lowbit_mode=off, or train the ternary arm with weight_qat=ternary_native",
            )
        if m.hi_precision_blocks:
            raise LoudError(
                f"model.hi_precision_blocks={m.hi_precision_blocks} widens blocks "
                "beside ternary ones; every block is already four-bit",
                "set hi_precision_blocks=0",
            )
        # The four-bit body reads its FFN factor pair at four bits.
        if m.ffn_tsct_rank and m.factor_bits != 4:
            raise LoudError(
                f"factor_bits={m.factor_bits}, int4_native, ffn_tsct_rank={m.ffn_tsct_rank}",
                "set factor_bits=4, or train the pair with weight_qat=ternary_native",
            )
    if m.weight_bits_schedule:
        parse_bits_schedule(m.weight_bits_schedule)
        # Only the ternarised projections carry a width to anneal.
        _need(
            m.weight_qat == "ternary_native",
            f"weight_bits_schedule needs weight_qat=ternary_native, got {m.weight_qat!r}",
        )
        # The factor width is set by factor_bits; the schedule moves dense projections.
        if m.ffn_tsct_rank:
            raise LoudError(
                f"weight_bits_schedule misses ffn_tsct_rank={m.ffn_tsct_rank} factor pair",
                "the schedule moves only the dense projections; run it with ffn_tsct_rank=0",
            )
        # One capture bakes one width into every replay; the tail would train at the first.
        if t.cuda_graph:
            raise LoudError(
                "cuda_graph cannot capture a weight_bits_schedule",
                "one capture bakes one width into every replay; run the anneal eager",
            )
    _need(m.ffn_tsct_rank >= 0, f"ffn_tsct_rank must be >= 0, got {m.ffn_tsct_rank}")
    _need(m.factor_bits in (2, 4), f"factor_bits must be 2 or 4, got {m.factor_bits}")
    _need(m.embed_rank >= 0, f"embed_rank must be >= 0, got {m.embed_rank}")
    _need(
        not (m.embed_rank and m.embed_rank >= m.d_model),
        f"embed_rank={m.embed_rank} must be < d_model={m.d_model}",
    )
    _need(m.format_rank >= 0, f"format_rank must be >= 0, got {m.format_rank}")
    _need(m.ffn_act in FFN_ACTS, f"ffn_act must be one of {', '.join(FFN_ACTS)}, got {m.ffn_act!r}")
    _need(m.moe_experts >= 0, f"model.moe_experts must be >= 0, got {m.moe_experts}")
    _need(
        not (m.moe_experts and not 1 <= m.moe_topk <= m.moe_experts),
        f"moe_topk={m.moe_topk} is outside [1, moe_experts={m.moe_experts}]",
    )
    _need(m.moe_shared in (0, 1), f"moe_shared must be 0 or 1, got {m.moe_shared}")
    _need(m.moe_expert_ffn >= 0, f"moe_expert_ffn must be >= 0, got {m.moe_expert_ffn}")
    # Without routed experts the dense FFN at d_ffn would silently ignore the split width.
    if m.moe_expert_ffn and not m.moe_experts:
        raise LoudError(
            f"moe_expert_ffn={m.moe_expert_ffn} needs moe_experts > 0",
            "set moe_experts > 0 for a fine-grained MoE, or moe_expert_ffn=0",
        )
    short = min(m.d_model, m.d_ffn)
    _need(
        m.ffn_tsct_rank <= short,
        f"ffn_tsct_rank={m.ffn_tsct_rank} exceeds min(d_model, d_ffn)={short}",
    )
    _need(1 <= m.loop_passes <= 1024, f"loop_passes must be in [1, 1024], got {m.loop_passes}")
    _need(
        not (m.attnres and m.loop_scan),
        "attnres refuses loop_scan: a scan pass reads a different slice, the loop "
        "arms re-read the same tokens from the prelude output",
    )
    _need(
        not (m.loop_anchor and not m.attnres),
        "loop_anchor frames the AttnRes cross-loop message; it needs attnres=true",
    )
    _need(
        not (m.attnres and m.sleep_chunks > 0),
        "attnres refuses sleep_chunks: per-pass KDA state resets are the design",
    )
    if m.loop_pass_ce_weights:
        try:
            parsed_weights = [float(weight) for weight in m.loop_pass_ce_weights]
        except (TypeError, ValueError):
            raise ValueError(
                f"loop_pass_ce_weights={m.loop_pass_ce_weights}: entries must be floats"
            ) from None
        _need(
            len(parsed_weights) == m.loop_passes,
            f"loop_pass_ce_weights has {len(parsed_weights)} entries for "
            f"loop_passes={m.loop_passes}",
        )
        _need(
            all(weight >= 0.0 for weight in parsed_weights) and parsed_weights[-1] > 0.0,
            f"loop_pass_ce_weights={m.loop_pass_ce_weights}: weights >= 0, last > 0",
        )
    _need(
        0.0 <= m.loop_start_frac < m.loop_end_frac <= 1.0,
        f"loop_start_frac must be < loop_end_frac, got [{m.loop_start_frac}, {m.loop_end_frac}]",
    )
    kinds = expand_pattern(m.attn_pattern, m.layers)
    _need(0 <= m.c_lat <= m.d_model, f"c_lat must be in [0, d_model], got {m.c_lat}")
    _need(m.kda_chunk >= 1, f"kda_chunk must be > 0, got {m.kda_chunk}")
    _need(
        not ("kda" in kinds and m.seq_len % m.kda_chunk),
        f"seq_len={m.seq_len} not a multiple of kda_chunk={m.kda_chunk}",
    )
    _need(m.sleep_chunks >= 0, f"model.sleep_chunks must be >= 0, got {m.sleep_chunks}")
    _need(
        m.patcher_target_T > 1.0,
        f"patcher_target_T={m.patcher_target_T} must be > 1 byte per patch",
    )
    _need(
        m.patcher_start_T > 1.0,
        f"patcher_start_T={m.patcher_start_T} must be > 1 byte per patch",
    )
    _need(
        m.patcher_max_patch_len >= 2,
        f"patcher_max_patch_len={m.patcher_max_patch_len} must be >= 2",
    )
    _need(
        m.patcher_window_margin > 0.0,
        f"patcher_window_margin={m.patcher_window_margin} must be > 0",
    )
    _need(
        not m.patcher_first_byte_only or m.byte_patcher,
        "patcher_first_byte_only needs byte_patcher=true",
    )
    if m.byte_patcher:
        _need(m.vocab == 257, f"byte_patcher needs model.vocab=257, got {m.vocab}")
        _need(d.kind == "pretrain", "byte_patcher refuses data.kind=sft")
        _need(d.dtype == "uint8", f"byte_patcher needs data.dtype='uint8', got {d.dtype!r}")
        _need(
            not t.cuda_graph,
            "byte_patcher refuses cuda_graph: patch counts and cut thresholds vary per step",
        )
        _need(
            m.sleep_chunks == 0,
            "byte_patcher refuses sleep_chunks: patches already cross the window",
        )
        _need(not m.loop_scan, "byte_patcher refuses loop_scan")
        _need(not m.format_rank, "byte_patcher refuses format_rank")
        _need(
            not m.embed_rank,
            "byte_patcher replaces the token table; set embed_rank=0",
        )
    if m.sleep_chunks:
        _need("kda" in kinds, f"sleep_chunks needs a kda layer to carry S, got {m.sleep_chunks}")
        _need(
            m.seq_len % m.sleep_chunks == 0,
            f"sleep_chunks={m.sleep_chunks} does not tile seq_len={m.seq_len}",
        )
        sleep_chunk = m.seq_len // m.sleep_chunks
        _need(
            sleep_chunk % m.kda_chunk == 0,
            f"sleep chunk {sleep_chunk} does not tile kda_chunk={m.kda_chunk}",
        )
    for label, path in (
        ("data.train", d.train),
        ("data.heldout", d.heldout),
        ("data.tokenizer", d.tokenizer),
    ):
        _need(path.exists(), f"{label} does not exist: {path}")


#: Fields the sandbox move removed from the schema, by mechanism family. An archive
#: config that still names one gets the family's refusal instead of a bare unknown key.
_MOVED_MODEL: dict[str, str] = {
    "the adaptive exit": "adaptive_loop adaptive_threshold",
    "Parallax": "attn_parallax",
    "the depth cascade": "cascade_easy_frac cascade_entropy_threshold loop_depth_cascade",
    "the keystore": "keystore_bits keystore_ivf_clusters keystore_ivf_probes keystore_search",
    "the agreement exit": "loop_agree_stop",
    "the loop contraction": "loop_contract",
    "the loop extras": "loop_depth_min loop_lipschitz loop_lipschitz_every",
    "depth sampling": "loop_depth_sampling",
    "the loop form": "loop_form",
    "the GQA pass skip": "loop_gqa_every",
    "the halt head": "loop_halt_head loop_halt_threshold loop_halt_weight",
    "the Krylov step": "loop_krylov_step",
    "per-pass logging": "loop_log_pass_loss",
    "per-pass weighting": "loop_loss_late_boost loop_loss_norm loop_loss_passes loop_loss_weight",
    "the skip-free loop": "loop_no_skip",
    "loop omega": "loop_omega",
    "pass FiLM": "loop_pass_film",
    "pass mixing": "loop_pass_mix",
    "pass signals": "loop_pass_signal",
    "the pure loop norm": "loop_pure_norm",
    "the residual exit": "loop_residual_stop",
    "self-distillation": "loop_self_distill",
    "the spectral bound": "loop_spectral",
    "the stagger horizon": "loop_stagger loop_stagger_ramp",
    "dual streams": "loop_streams",
    "the memory FFN": "memory_ffn_act_before memory_ffn_hybrid memory_ffn_rows memory_ffn_shards",
    "MoD": "mod mod_aux_coef mod_capacity mod_every",
    "MoR": "mor mor_aux_coef",
    "multi-token prediction": "mtp_mode mtp_tokens",
    "pass attention": "pass_attention",
    "byte patching": "patch_size patch_width",
    "the scratchpad": "scratch_cells",
    "the self-cost gate": "self_cost self_cost_form self_cost_loop_weight self_cost_param_weight",
    "slot memory": (
        "slot_attr_base slot_bits slot_copy_sample slot_copy_weight slot_corpus_write "
        "slot_dim slot_key_dim slot_marker slot_n_attr slot_scheme"
    ),
    "the tape": "tape_address_mode tape_cells tape_read_alpha tape_read_mode",
    "token merging": "token_merge_ratio token_merge_window",
    "the vision interface": (
        "vision vision_encoder vision_encoder_dim vision_encoder_layers "
        "vision_image_size vision_marker vision_patch vision_tokens"
    ),
}
MOVED_TO_SANDBOX: dict[tuple[str, str], str] = {
    ("model", key): family for family, keys in _MOVED_MODEL.items() for key in keys.split()
}

#: Whole TOML tables the sandbox move removed.
MOVED_TABLES: dict[str, str] = {"antihalluc": "the antihalluc switches"}


def refuse_moved(section: str, keys: list[str]) -> None:
    """Refuse a key whose mechanism moved to the sandbox, naming the mechanism."""
    for key in keys:
        family = MOVED_TO_SANDBOX.get((section, key))
        if family is not None:
            raise LoudError(
                f"{section}.{key}: {family} was moved to sandbox; the engine no longer ships it",
                "the implementation and its tests live in sandbox/",
            )
