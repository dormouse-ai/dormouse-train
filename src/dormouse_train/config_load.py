"""Read one TOML file into the config dataclasses, refusing what cannot run.

The schema lives in `config.py`; this module is the parser. It is separate so the
schema stays one screen and the validation order stays one function.
"""

from __future__ import annotations

import dataclasses
import tomllib
from pathlib import Path
from typing import Any

from dormouse_core.errors import LoudError

from .config import (
    DEFAULT_VOCAB,
    FFN_ACTS,
    AntiHallucConfig,
    Config,
    DataConfig,
    ModelConfig,
    TrainConfig,
    expand_pattern,
)

__all__ = ["load_config"]


def _table(raw: dict[str, object], name: str) -> dict[str, object]:
    """Return one TOML table, naming the table when it is missing."""
    value = raw.get(name)
    if not isinstance(value, dict):
        raise ValueError(f"config: missing [{name}] table")
    return value


def _field(table: dict[str, object], section: str, key: str) -> object:
    """Return one required key, naming the path when it is missing."""
    if key not in table:
        raise ValueError(f"config: missing {section}.{key}")
    return table[key]


def _int(table: dict[str, object], section: str, key: str) -> int:
    value = _field(table, section, key)
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"config: {section}.{key} must be an integer, got {value!r}")
    return value


def _float(table: dict[str, object], section: str, key: str) -> float:
    value = _field(table, section, key)
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"config: {section}.{key} must be a number, got {value!r}")
    return float(value)


def _str(table: dict[str, object], section: str, key: str) -> str:
    value = _field(table, section, key)
    if not isinstance(value, str):
        raise ValueError(f"config: {section}.{key} must be a string, got {value!r}")
    return value


def _bool(table: dict[str, object], section: str, key: str) -> bool:
    value = _field(table, section, key)
    if not isinstance(value, bool):
        raise ValueError(f"config: {section}.{key} must be true or false, got {value!r}")
    return value


def _flag(table: dict[str, object], key: str, default: bool) -> bool:
    """Read an optional switch; an absent key leaves the mechanism off."""
    return _bool(table, "antihalluc", key) if key in table else default


def _str_list(table: dict[str, object], section: str, key: str) -> tuple[str, ...]:
    """Return one TOML array of strings as a tuple."""
    value = _field(table, section, key)
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"config: {section}.{key} must be an array of strings, got {value!r}")
    return tuple(value)


def _path(table: dict[str, object], section: str, key: str) -> Path:
    return Path(_str(table, section, key))


def _optional_path(table: dict[str, object], section: str, key: str) -> Path | None:
    """Return a path when the key is present, None when it is absent."""
    value = table.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"config: {section}.{key} must be a string, got {value!r}")
    return Path(value)


def _validate(config: Config) -> None:
    """Refuse values that were wrong before the first step ran."""
    model = config.model
    data = config.data
    train = config.train
    if model.seq_len <= 0:
        raise ValueError(f"model.seq_len must be > 0, got {model.seq_len}")
    if train.batch <= 0:
        raise ValueError(f"train.batch must be > 0, got {train.batch}")
    if train.accum <= 0:
        raise ValueError(f"train.accum must be > 0, got {train.accum}")
    if model.tape_cells and model.loop_passes < 2:
        raise ValueError(
            f"model.tape_cells={model.tape_cells} needs loop_passes >= 2: the tape runs between "
            "passes, so with one pass the parameters would be built and never used"
        )
    if model.loop_scan:
        #: The per-pass objective under a scan scores either the wrong rows or a mismatched
        #: shape depending on the other switches, so it is refused until that path is rewritten.
        #: A silent wrong objective is worse than a missing one.
        refused = ["loop_loss_weight"] if model.loop_loss_weight > 0.0 else []
        refused += [
            name
            for name, on in (
                ("loop_self_distill", model.loop_self_distill > 0.0),
                ("loop_log_pass_loss", model.loop_log_pass_loss),
                ("loop_halt_head", model.loop_halt_head),
                ("tape_cells", model.tape_cells > 0),
                ("pass_attention", model.pass_attention),
                ("loop_depth_sampling", model.loop_depth_sampling),
                ("mor", model.mor),
                ("mod", model.mod),
            )
            if on
        ]
        if refused:
            raise ValueError(
                f"loop_scan does not run {', '.join(refused)}: the scan replaces run_loop, and "
                "those mechanisms live there. Set loop_scan = false, or drop the mechanisms."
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
    if model.vocab not in (DEFAULT_VOCAB, 257):
        raise ValueError(f"model.vocab must be {DEFAULT_VOCAB} or 257, got {model.vocab}")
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
    if train.optimizer not in ("adamw", "adana", "muon", "adamw8bit"):
        raise ValueError(
            f"train.optimizer must be adamw, adana, muon or adamw8bit, got {train.optimizer!r}"
        )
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
    if not (0.0 <= model.loop_spectral <= 1.0):
        raise ValueError(f"model.loop_spectral must be in [0, 1], got {model.loop_spectral}")
    if not (0.0 < model.loop_contract <= 1.0):
        raise ValueError(f"model.loop_contract must be in (0, 1], got {model.loop_contract}")
    if model.hbit_bits not in (0, 4):
        raise ValueError(f"model.hbit_bits must be 0 or 4, got {model.hbit_bits}")
    if model.weight_qat not in ("none", "ternary_native", "int4_native"):
        raise ValueError(
            f"model.weight_qat must be none or ternary_native, got {model.weight_qat!r}"
        )
    if model.ffn_tsct_rank < 0:
        raise ValueError(f"model.ffn_tsct_rank must be >= 0, got {model.ffn_tsct_rank}")
    if model.factor_bits not in (2, 4):
        raise ValueError(f"model.factor_bits must be 2 or 4, got {model.factor_bits}")
    if model.embed_rank < 0:
        raise ValueError(f"model.embed_rank must be >= 0, got {model.embed_rank}")
    if model.embed_rank and model.embed_rank >= model.d_model:
        raise ValueError(f"model.embed_rank={model.embed_rank} must be < d_model={model.d_model}")
    if model.ffn_act not in FFN_ACTS:
        raise ValueError(
            f"model.ffn_act must be one of {', '.join(FFN_ACTS)}, got {model.ffn_act!r}"
        )
    short = min(model.d_model, model.d_ffn)
    if model.ffn_tsct_rank > short:
        raise ValueError(
            f"model.ffn_tsct_rank={model.ffn_tsct_rank} exceeds min(d_model, d_ffn)={short}"
        )
    if not 1 <= model.loop_passes <= 64:
        raise ValueError(f"model.loop_passes must be in [1, 64], got {model.loop_passes}")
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
            raise ValueError(
                f"model.slot_dim={model.slot_dim} is outside [0, 4*d_model]"
            )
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


def _refuse_unknown(raw: dict[str, object]) -> None:
    """Refuse a key no table declares: a typo must not become a silent no-op."""
    tables: dict[str, type[Any]] = {
        "model": ModelConfig,
        "data": DataConfig,
        "train": TrainConfig,
        "antihalluc": AntiHallucConfig,
    }
    unknown_tables = sorted(set(raw) - set(tables))
    if unknown_tables:
        raise LoudError(
            f"config: unknown table(s) {', '.join(unknown_tables)}",
            f"the file declares {', '.join(tables)}",
        )
    declared = {
        name: {field.name for field in dataclasses.fields(cls)} for name, cls in tables.items()
    }
    for name, allowed in declared.items():
        table = raw.get(name)
        if not isinstance(table, dict):
            continue
        extra = sorted(set(table) - allowed)
        if extra:
            owners = [
                other for other, keys in declared.items() if other != name and set(extra) & keys
            ]
            if owners:
                escape = f"{', '.join(extra)} is declared under [{owners[0]}], not [{name}]"
            else:
                escape = f"[{name}] declares: {', '.join(sorted(allowed))}"
            raise LoudError(f"config: unknown key(s) in [{name}]: {', '.join(extra)}", escape)


def load_config(path: str | Path) -> Config:
    """Read one TOML file and refuse anything the trainer cannot use."""
    source = Path(path)
    if not source.exists():
        raise ValueError(f"config does not exist: {source}")
    raw = tomllib.loads(source.read_text(encoding="utf-8"))
    _refuse_unknown(raw)
    model = _table(raw, "model")
    data = _table(raw, "data")
    train = _table(raw, "train")
    anti_value = raw.get("antihalluc", {})
    if not isinstance(anti_value, dict):
        raise ValueError("config: [antihalluc] must be a table")
    anti = anti_value
    config = Config(
        model=ModelConfig(
            layers=_int(model, "model", "layers"),
            d_model=_int(model, "model", "d_model"),
            n_heads=_int(model, "model", "n_heads"),
            n_kv_heads=_int(model, "model", "n_kv_heads"),
            head_dim=_int(model, "model", "head_dim"),
            d_ffn=_int(model, "model", "d_ffn"),
            vocab=_int(model, "model", "vocab"),
            seq_len=_int(model, "model", "seq_len"),
            weight_qat=(_str(model, "model", "weight_qat") if "weight_qat" in model else "none"),
            hbit_bits=(_int(model, "model", "hbit_bits") if "hbit_bits" in model else 0),
            ffn_tsct_rank=(
                _int(model, "model", "ffn_tsct_rank") if "ffn_tsct_rank" in model else 0
            ),
            factor_bits=(_int(model, "model", "factor_bits") if "factor_bits" in model else 2),
            embed_rank=(_int(model, "model", "embed_rank") if "embed_rank" in model else 0),
            rope=_bool(model, "model", "rope") if "rope" in model else True,
            ffn_act=_str(model, "model", "ffn_act") if "ffn_act" in model else "swiglu",
            loop_passes=(_int(model, "model", "loop_passes") if "loop_passes" in model else 1),
            loop_no_skip=(
                _bool(model, "model", "loop_no_skip") if "loop_no_skip" in model else False
            ),
            loop_form=(_str(model, "model", "loop_form") if "loop_form" in model else "residual"),
            loop_loss_weight=(
                _float(model, "model", "loop_loss_weight") if "loop_loss_weight" in model else 0.0
            ),
            loop_self_distill=(
                _float(model, "model", "loop_self_distill") if "loop_self_distill" in model else 0.0
            ),
            loop_spectral=(
                _float(model, "model", "loop_spectral") if "loop_spectral" in model else 1.0
            ),
            loop_start_frac=(
                _float(model, "model", "loop_start_frac") if "loop_start_frac" in model else 0.25
            ),
            loop_end_frac=(
                _float(model, "model", "loop_end_frac") if "loop_end_frac" in model else 0.75
            ),
            adaptive_loop=(
                _bool(model, "model", "adaptive_loop") if "adaptive_loop" in model else False
            ),
            adaptive_threshold=(
                _float(model, "model", "adaptive_threshold")
                if "adaptive_threshold" in model
                else 0.5
            ),
            loop_bias_start=(
                _float(model, "model", "loop_bias_start") if "loop_bias_start" in model else -2.2
            ),
            loop_bias_end=(
                _float(model, "model", "loop_bias_end") if "loop_bias_end" in model else 2.2
            ),
            loop_log_pass_loss=(
                _bool(model, "model", "loop_log_pass_loss")
                if "loop_log_pass_loss" in model
                else False
            ),
            attn_pattern=(
                _str_list(model, "model", "attn_pattern") if "attn_pattern" in model else ()
            ),
            attn_parallax=(
                _int(model, "model", "attn_parallax") if "attn_parallax" in model else 0
            ),
            c_lat=_int(model, "model", "c_lat") if "c_lat" in model else 0,
            kda_chunk=_int(model, "model", "kda_chunk") if "kda_chunk" in model else 64,
            kda_gamma=_int(model, "model", "kda_gamma") if "kda_gamma" in model else 0,
            sleep_chunks=(_int(model, "model", "sleep_chunks") if "sleep_chunks" in model else 0),
            mod=_bool(model, "model", "mod") if "mod" in model else False,
            mod_capacity=(
                _float(model, "model", "mod_capacity") if "mod_capacity" in model else 0.5
            ),
            mod_every=_int(model, "model", "mod_every") if "mod_every" in model else 2,
            mod_aux_coef=(
                _float(model, "model", "mod_aux_coef") if "mod_aux_coef" in model else 0.01
            ),
            mor=_bool(model, "model", "mor") if "mor" in model else False,
            mor_aux_coef=(
                _float(model, "model", "mor_aux_coef") if "mor_aux_coef" in model else 0.01
            ),
            vision=_bool(model, "model", "vision") if "vision" in model else False,
            vision_tokens=(
                _int(model, "model", "vision_tokens") if "vision_tokens" in model else 0
            ),
            slot_bits=_int(model, "model", "slot_bits") if "slot_bits" in model else 0,
            slot_dim=_int(model, "model", "slot_dim") if "slot_dim" in model else 0,
            slot_key_dim=(
                _int(model, "model", "slot_key_dim") if "slot_key_dim" in model else 64
            ),
            slot_corpus_write=(
                _bool(model, "model", "slot_corpus_write")
                if "slot_corpus_write" in model
                else False
            ),
            slot_copy_weight=(
                _float(model, "model", "slot_copy_weight")
                if "slot_copy_weight" in model
                else 0.0
            ),
            slot_copy_sample=(
                _int(model, "model", "slot_copy_sample")
                if "slot_copy_sample" in model
                else 64
            ),
            loop_halt_head=(
                _bool(model, "model", "loop_halt_head") if "loop_halt_head" in model else False
            ),
            loop_halt_weight=_float(model, "model", "loop_halt_weight")
            if "loop_halt_weight" in model
            else 0.1,
            loop_halt_threshold=_float(model, "model", "loop_halt_threshold")
            if "loop_halt_threshold" in model
            else 0.0,
            hi_precision_blocks=(
                _int(model, "model", "hi_precision_blocks") if "hi_precision_blocks" in model else 0
            ),
            loop_loss_passes=(
                _int(model, "model", "loop_loss_passes") if "loop_loss_passes" in model else 0
            ),
            loop_depth_min=(
                _int(model, "model", "loop_depth_min") if "loop_depth_min" in model else 2
            ),
            loop_loss_norm=_bool(model, "model", "loop_loss_norm")
            if "loop_loss_norm" in model
            else True,
            loop_scan_halo=(
                _int(model, "model", "loop_scan_halo") if "loop_scan_halo" in model else 0
            ),
            loop_gqa_every=(
                _int(model, "model", "loop_gqa_every") if "loop_gqa_every" in model else 1
            ),
            loop_scan=_bool(model, "model", "loop_scan") if "loop_scan" in model else False,
            loop_krylov_step=(
                _float(model, "model", "loop_krylov_step") if "loop_krylov_step" in model else 0.5
            ),
            loop_pure_norm=_bool(model, "model", "loop_pure_norm")
            if "loop_pure_norm" in model
            else True,
            loop_stagger=_bool(model, "model", "loop_stagger")
            if "loop_stagger" in model
            else False,
            loop_loss_late_boost=(
                _float(model, "model", "loop_loss_late_boost")
                if "loop_loss_late_boost" in model
                else 0.0
            ),
            loop_stagger_ramp=(
                _float(model, "model", "loop_stagger_ramp") if "loop_stagger_ramp" in model else 0.0
            ),
            loop_agree_stop=(
                _float(model, "model", "loop_agree_stop") if "loop_agree_stop" in model else 1.0
            ),
            loop_contract=(
                _float(model, "model", "loop_contract") if "loop_contract" in model else 1.0
            ),
            loop_residual_stop=(
                _float(model, "model", "loop_residual_stop")
                if "loop_residual_stop" in model
                else 0.0
            ),
            loop_lipschitz=(
                _float(model, "model", "loop_lipschitz") if "loop_lipschitz" in model else 0.0
            ),
            loop_lipschitz_every=(
                _int(model, "model", "loop_lipschitz_every")
                if "loop_lipschitz_every" in model
                else 200
            ),
            tape_cells=_int(model, "model", "tape_cells") if "tape_cells" in model else 0,
            patch_width=(_int(model, "model", "patch_width") if "patch_width" in model else 128),
            patch_size=(_int(model, "model", "patch_size") if "patch_size" in model else 1),
            loop_pass_mix=(
                _bool(model, "model", "loop_pass_mix") if "loop_pass_mix" in model else False
            ),
            loop_pass_film=(
                _bool(model, "model", "loop_pass_film") if "loop_pass_film" in model else False
            ),
            pass_attention=(
                _bool(model, "model", "pass_attention") if "pass_attention" in model else False
            ),
            loop_depth_sampling=(
                _bool(model, "model", "loop_depth_sampling")
                if "loop_depth_sampling" in model
                else False
            ),
            delta_experts=(
                _int(model, "model", "delta_experts") if "delta_experts" in model else 0
            ),
            delta_rank=(_int(model, "model", "delta_rank") if "delta_rank" in model else 32),
            delta_topk=(_int(model, "model", "delta_topk") if "delta_topk" in model else 1),
            delta_balance=(
                _float(model, "model", "delta_balance") if "delta_balance" in model else 0.01
            ),
        ),
        data=DataConfig(
            train=_path(data, "data", "train"),
            heldout=_path(data, "data", "heldout"),
            tokenizer=_path(data, "data", "tokenizer"),
            dtype=_str(data, "data", "dtype"),
            kind=_str(data, "data", "kind") if "kind" in data else "pretrain",
        ),
        train=TrainConfig(
            tokens=_int(train, "train", "tokens"),
            batch=_int(train, "train", "batch"),
            lr=_float(train, "train", "lr"),
            warmup=_float(train, "train", "warmup"),
            schedule=_str(train, "train", "schedule"),
            seed=_int(train, "train", "seed"),
            out=Path(_str(train, "train", "out")),
            eval_batches=_int(train, "train", "eval_batches"),
            eval_every=_int(train, "train", "eval_every"),
            ckpt_every=_int(train, "train", "ckpt_every"),
            max_file_mb=(_float(train, "train", "max_file_mb") if "max_file_mb" in train else 0.0),
            grad_clip=_float(train, "train", "grad_clip"),
            bytes_per_token=_float(train, "train", "bytes_per_token"),
            grad_checkpoint=_bool(train, "train", "grad_checkpoint"),
            accum=_int(train, "train", "accum") if "accum" in train else 1,
            warmup_start=(
                _float(train, "train", "warmup_start") if "warmup_start" in train else 0.0
            ),
            min_lr_ratio=(
                _float(train, "train", "min_lr_ratio") if "min_lr_ratio" in train else 0.0
            ),
            init_from=_optional_path(train, "train", "init_from"),
            optimizer=_str(train, "train", "optimizer") if "optimizer" in train else "adamw",
            lr_muon=_float(train, "train", "lr_muon") if "lr_muon" in train else 2.5e-4,
            lr_adamw=_float(train, "train", "lr_adamw") if "lr_adamw" in train else 2e-4,
            omega=_float(train, "train", "omega") if "omega" in train else 4.0,
            torch_compile=(
                _bool(train, "train", "torch_compile") if "torch_compile" in train else False
            ),
            cuda_graph=_bool(train, "train", "cuda_graph") if "cuda_graph" in train else False,
        ),
        antihalluc=AntiHallucConfig(
            eval=_flag(anti, "eval", False),
            eval_set=_optional_path(anti, "antihalluc", "eval_set"),
            sft_grounding=_flag(anti, "sft_grounding", False),
            verifier=_flag(anti, "verifier", False),
            hallucination_steering=_flag(anti, "hallucination_steering", False),
            steering_strength=(
                _float(anti, "antihalluc", "steering_strength")
                if "steering_strength" in anti
                else 1.0
            ),
            steering_layer=(
                _int(anti, "antihalluc", "steering_layer") if "steering_layer" in anti else -1
            ),
            calibration=_optional_path(anti, "antihalluc", "calibration"),
        ),
    )
    _validate(config)
    return config
