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
    selector_cases: tuple[tuple[str, str, tuple[str, ...]], ...] = (
        ("unckpt_mlp", m.unckpt_mlp, ("kda", "gqa", "msa2")),
        ("unckpt_attn", m.unckpt_attn, ("kda", "gqa", "msa2")),
    )
    for field_name, value, allowed_kinds in selector_cases:
        spec = value.strip().lower()
        if spec and spec not in ("all", "none", "off"):
            tokens = [part.strip() for part in spec.split(",") if part.strip()]
            _need(
                bool(tokens) and all(token.isdigit() or token in allowed_kinds for token in tokens),
                f"model.{field_name}={value!r} must be all or comma layer indices/kinds",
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
    _need(
        t.adamw_state_bits in (4, 8),
        f"train.adamw_state_bits must be 4 or 8, got {t.adamw_state_bits}",
    )
    if t.adamw_state_bits == 4:
        _need(
            t.optimizer == "adamw8bit",
            "train.adamw_state_bits=4 needs optimizer='adamw8bit'",
        )
    if t.adamw_v_factored:
        _need(
            t.optimizer == "adamw8bit",
            "train.adamw_v_factored needs optimizer='adamw8bit'",
        )
        _need(
            t.adamw_state_bits == 8,
            "train.adamw_v_factored stores 8-bit m; set adamw_state_bits=8",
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
        m.moe_dispatch in ("eager", "capacity", "stacked", "overflow"),
        f"moe_dispatch={m.moe_dispatch!r} is not eager, capacity, stacked or overflow",
    )
    # There is no routed dispatch to make fixed-shape.
    _need(
        not (m.moe_dispatch in ("capacity", "stacked", "overflow") and not m.moe_experts),
        f"moe_dispatch={m.moe_dispatch!r} needs moe_experts > 0",
    )
    _need(m.moe_capacity >= 0, f"model.moe_capacity must be >= 0, got {m.moe_capacity}")
    if m.moe_dispatch in ("stacked", "overflow") and m.weight_bits_schedule:
        raise LoudError(
            "moe_dispatch='stacked' bakes its ternary expert read",
            "use capacity/eager dispatch for weight_bits_schedule, or drop the schedule",
        )
    # The eager MoE gathers exact rows with nonzero shapes; a captured graph freezes one.
    if (
        t.cuda_graph
        and m.moe_experts
        and not m.ffn_wide_swiglu
        and m.moe_dispatch not in ("capacity", "stacked", "overflow")
    ):
        raise LoudError(
            f"cuda_graph needs moe_dispatch='capacity', 'stacked' or 'overflow', got "
            f"{m.moe_dispatch!r}",
            "the eager MoE gathers each expert's exact rows with nonzero, so a captured "
            "graph freezes one routing shape; use capacity/stacked dispatch or turn the "
            "graph off",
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
    if m.weight_qat not in ("ternary_native", "int4_native", "nvfp4"):
        raise LoudError(
            f"model.weight_qat={m.weight_qat!r} is not a product mode",
            "the product builds ternary_native (2-bit), int4_native (4-bit) or "
            "nvfp4 (4-bit per-16 E4M3) weights",
        )
    if m.hi_precision_qat not in ("int4_native", "nvfp4"):
        raise LoudError(
            f"model.hi_precision_qat={m.hi_precision_qat!r} is not a four-bit format",
            "use int4_native (group-32 bf16 scale) or nvfp4 (per-16 E4M3 scale)",
        )
    if m.weight_qat in ("int4_native", "nvfp4"):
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
                f"factor_bits={m.factor_bits}, {m.weight_qat}, ffn_tsct_rank={m.ffn_tsct_rank}",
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
    if m.moe_latent:
        _need(
            m.moe_latent > 0,
            f"moe_latent must be > 0 when set (0 disables it), got {m.moe_latent}",
        )
        _need(
            m.moe_latent <= m.d_model,
            f"moe_latent={m.moe_latent} cannot exceed d_model={m.d_model}",
        )
        _need(m.moe_experts > 0, "moe_latent needs moe_experts > 0")
        _need(m.moe_sg_top1, "moe_latent needs moe_sg_top1=true for the QB controller")
        _need(m.moe_topk == 1, f"moe_latent is top-1: set moe_topk=1, got {m.moe_topk}")
        _need(
            m.moe_shared == 1,
            f"moe_latent needs the always-on shared expert: set moe_shared=1, got {m.moe_shared}",
        )
        _need(
            m.moe_expert_ffn > 0,
            f"moe_latent needs moe_expert_ffn > 0 (routed width in latent space), "
            f"got {m.moe_expert_ffn}",
        )
        _need(not m.moe_hbs, "moe_latent cannot use static HBS routing")
    _need(
        0.0 <= m.moe_aux_alpha < float("inf"),
        f"moe_aux_alpha must be finite and >= 0, got {m.moe_aux_alpha}",
    )
    _need(
        m.moe_aux_alpha == 0.0 or m.moe_sg_top1,
        "moe_aux_alpha needs moe_sg_top1=true for the SG-Top1 auxiliary loss",
    )
    if m.moe_hbs:
        _need(m.moe_experts > 0, "moe_hbs needs moe_experts > 0")
        _need(m.moe_topk == 1, f"moe_hbs is top-1: set moe_topk=1, got {m.moe_topk}")
        _need(
            m.moe_shared == 0, f"moe_hbs has no shared expert: set moe_shared=0, got {m.moe_shared}"
        )
        _need(
            (m.moe_expert_ffn or m.d_ffn) > 0,
            f"moe_hbs needs F_e > 0, got {m.moe_expert_ffn}",
        )
        _need(not m.moe_sg_top1, "moe_hbs is static routing, not SG-Top1")
        _need(m.moe_aux_alpha == 0.0, "moe_hbs has no aux loss; set moe_aux_alpha=0")
    if m.moe_sg_top1:
        _need(
            m.moe_experts >= 64,
            f"moe_sg_top1 needs moe_experts >= 64, got {m.moe_experts}",
        )
        _need(
            m.moe_topk in (1, 2),
            f"moe_sg_top1 supports top-1 or top-2: set moe_topk=1 or 2, got {m.moe_topk}",
        )
        _need(
            m.moe_shared == 1,
            f"moe_sg_top1 needs the always-on shared expert: set moe_shared=1, got {m.moe_shared}",
        )
        _need(m.d_ffn > 0, f"moe_sg_top1 needs F_s=d_ffn > 0, got {m.d_ffn}")
        _need(
            (m.moe_expert_ffn or m.d_ffn) > 0,
            f"moe_sg_top1 needs F_e > 0, got {m.moe_expert_ffn}",
        )
    # Without routed experts the dense FFN at d_ffn would silently ignore the split width.
    if m.moe_expert_ffn and not m.moe_experts:
        raise LoudError(
            f"moe_expert_ffn={m.moe_expert_ffn} needs moe_experts > 0",
            "set moe_experts > 0 for a fine-grained MoE, or moe_expert_ffn=0",
        )
    if m.ffn_wide_swiglu:
        _need(
            m.moe_experts == 1 and m.moe_topk == 1 and m.moe_shared == 1,
            "ffn_wide_swiglu collapses the shared + one routed SwiGLU pair: needs "
            f"moe_experts=1, moe_topk=1, moe_shared=1, got "
            f"{m.moe_experts}/{m.moe_topk}/{m.moe_shared}",
        )
        _need(
            not m.ffn_tsct_rank,
            f"ffn_wide_swiglu needs ffn_tsct_rank=0, got {m.ffn_tsct_rank}: "
            "a factor pair at doubled width does not keep the two-SwiGLU parameter count",
        )
    short = min(m.d_model, m.d_ffn)
    _need(
        m.ffn_tsct_rank <= short,
        f"ffn_tsct_rank={m.ffn_tsct_rank} exceeds min(d_model, d_ffn)={short}",
    )
    _need(1 <= m.loop_passes <= 1024, f"loop_passes must be in [1, 1024], got {m.loop_passes}")
    _need(
        not (m.moe_sg_top1 and m.loop_passes > 1),
        f"moe_sg_top1 with loop_passes={m.loop_passes} is not supported: pending router "
        "mean/margins keep only the last pass; set loop_passes=1",
    )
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
        not (m.attnres and m.sleep_chunks > 0 and m.loop_passes > 1),
        "attnres with loop_passes>1 refuses sleep_chunks: per-pass KDA state resets "
        "are the design; use loop_passes=1 for carried attnres chunks",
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
    if "msa2" in kinds:
        _need(
            m.d_model % 256 == 0,
            f"msa2 needs d_model divisible by head_dim=256, got {m.d_model}",
        )
        _need(
            m.seq_len % 64 == 0,
            f"msa2 needs seq_len divisible by block_size=64, got {m.seq_len}",
        )
        _msa2_top_k = m.msa2_top_k or (8 if m.seq_len <= 4096 else 16)
        _need(
            m.msa2_top_k >= 0,
            f"msa2_top_k must be >= 0 (0 = auto), got {m.msa2_top_k}",
        )
        _need(
            1 <= _msa2_top_k <= m.seq_len // 64,
            f"msa2_top_k={_msa2_top_k} must be in [1, {m.seq_len // 64}] at seq_len={m.seq_len}",
        )
        _need(
            m.msa2_kl_coeff >= 0.0 and m.msa2_kl_coeff < float("inf"),
            f"msa2_kl_coeff={m.msa2_kl_coeff} must be finite and >= 0",
        )
        _need(
            not m.loop_scan and int(m.loop_passes) == 1,
            "msa2 slots need loop_scan=false and loop_passes=1",
        )
        _need(m.gqa_window == 0, "msa2 slots do not support a sliding window (gqa_window=0)")
        _need(not m.vision, "msa2 slots do not support a vision prefix/mask")
        _need(not m.hbit_bits, "msa2 slots do not support hbit_bits")
    _need(0 <= m.c_lat <= m.d_model, f"c_lat must be in [0, d_model], got {m.c_lat}")
    _need(m.kda_chunk >= 1, f"kda_chunk must be > 0, got {m.kda_chunk}")
    _need(
        m.kda_decay_groups >= 0,
        f"kda_decay_groups must be >= 0, got {m.kda_decay_groups}",
    )
    _need(
        not m.kda_decay_groups or m.head_dim % m.kda_decay_groups == 0,
        f"kda_decay_groups={m.kda_decay_groups} does not divide head_dim={m.head_dim}",
    )
    _need(
        not ("kda" in kinds and m.seq_len % m.kda_chunk),
        f"seq_len={m.seq_len} not a multiple of kda_chunk={m.kda_chunk}",
    )
    _need(m.sleep_chunks >= 0, f"model.sleep_chunks must be >= 0, got {m.sleep_chunks}")
    _need(m.gqa_window >= 0, f"model.gqa_window must be >= 0, got {m.gqa_window}")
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
        if "msa2" in kinds:
            _need(
                sleep_chunk % 64 == 0,
                f"msa2 sleep chunk {sleep_chunk} does not tile block_size=64",
            )
            _need(
                m.sleep_detach,
                "msa2 sleep_chunks>1 carries the past KV cache outside the chunk graph; "
                "set model.sleep_detach=true (truncated BPTT across chunks)",
            )
            _need(
                t.grad_checkpoint,
                "msa2 sleep_chunks>1 needs train.grad_checkpoint=true so chunk activations "
                "are recomputed instead of held for all windows",
            )
    _need(m.ngram_ple_rows >= 1, f"ngram_ple_rows must be >= 1, got {m.ngram_ple_rows}")
    _need(m.ngram_ple_dim >= 0, f"ngram_ple_dim must be >= 0, got {m.ngram_ple_dim}")
    _need(m.ngram_ple_n >= 1, f"ngram_ple_n must be >= 1, got {m.ngram_ple_n}")
    _need(
        m.ngram_ple_init_std > 0.0 and m.ngram_ple_init_std < float("inf"),
        f"ngram_ple_init_std={m.ngram_ple_init_std} must be finite and > 0",
    )
    if m.ngram_ple:
        from .model.ngram_ple import selected_layers

        try:
            ple_layers = selected_layers(m.ngram_ple_layers, m.layers)
        except ValueError as error:
            raise ValueError(str(error)) from None
        _need(bool(ple_layers), f"ngram_ple_layers={m.ngram_ple_layers!r} selects no layer")
        _need(
            not m.loop_scan,
            "ngram_ple refuses loop_scan: the scan re-slices a window, so keys would "
            "follow a slice rather than the document",
        )
        _need(
            not m.sleep_chunks,
            "ngram_ple refuses sleep_chunks: the chunked carry path does not pass token ids",
        )
        _need(
            m.attnres or m.loop_passes == 1,
            f"ngram_ple is not wired through run_loop (loop_passes={m.loop_passes}); "
            "use loop_passes=1 or attnres=true",
        )
    _need(m.vision_dim > 0, f"model.vision_dim must be > 0, got {m.vision_dim}")
    _need(m.vision_patch > 0, f"model.vision_patch must be > 0, got {m.vision_patch}")
    _need(
        m.vision_image_size > 0, f"model.vision_image_size must be > 0, got {m.vision_image_size}"
    )
    _need(
        m.vision_image_size % m.vision_patch == 0,
        f"vision_image_size={m.vision_image_size} is not a multiple of "
        f"vision_patch={m.vision_patch}",
    )
    _need(m.vision_layers >= 0, f"model.vision_layers must be >= 0, got {m.vision_layers}")
    if m.vision:
        _need(
            "gqa" in kinds,
            "vision needs at least one gqa layer: visual patches mix bidirectionally only "
            "in a full-attention block (kda is text-only)",
        )
        _need(
            not m.attnres,
            "vision is not wired through attnres: the depth readers bypass the block mask",
        )
        _need(
            not m.loop_scan,
            "vision refuses loop_scan: a scan pass reads a different slice, the image "
            "prefix is one sequence",
        )
        _need(
            m.loop_passes == 1,
            f"vision is not wired through loop_passes={m.loop_passes}; use loop_passes=1",
        )
        _need(
            not m.sleep_chunks,
            "vision refuses sleep_chunks: the image prefix cannot be split across chunks",
        )
        _need(
            not m.ngram_ple,
            "vision refuses ngram_ple: the n-gram keys are built from text ids only, "
            "one key per visual token is undefined",
        )
        _need(
            not m.moe_hbs,
            "vision refuses moe_hbs: the static map is indexed by text token ids, "
            "visual positions have no vocab row",
        )


def check_data_paths(config: Config) -> None:
    """Refuse missing data or tokenizer files; schema validation stays file-free."""
    d = config.data
    for label, path in (
        ("data.train", d.train),
        ("data.heldout", d.heldout),
        ("data.tokenizer", d.tokenizer),
        ("data.replay", d.replay),
        ("data.base_heldout", d.base_heldout),
    ):
        if path is None:
            continue
        _need(path.is_file(), f"{label} does not exist: {path}")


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
    "the placeholder vision interface": (
        "vision_encoder vision_encoder_dim vision_encoder_layers vision_marker vision_tokens"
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
