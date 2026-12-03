"""Read one TOML file into the config dataclasses, refusing what cannot run.

The schema lives in `config.py`; this module is the parser. It is separate so the
schema stays one screen and the validation order stays one function.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

from .config import (
    DEFAULT_VOCAB,
    FFN_ACTS,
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
    if model.vocab != DEFAULT_VOCAB:
        raise ValueError(f"model.vocab must be {DEFAULT_VOCAB}, got {model.vocab}")
    if train.tokens <= 0:
        raise ValueError(f"train.tokens must be > 0, got {train.tokens}")
    if train.eval_batches <= 0:
        raise ValueError(f"train.eval_batches must be > 0, got {train.eval_batches}")
    if train.eval_every <= 0:
        raise ValueError(f"train.eval_every must be > 0, got {train.eval_every}")
    if train.ckpt_every <= 0:
        raise ValueError(f"train.ckpt_every must be > 0, got {train.ckpt_every}")
    if train.grad_clip <= 0:
        raise ValueError(f"train.grad_clip must be > 0, got {train.grad_clip}")
    if train.bytes_per_token <= 0:
        raise ValueError(f"train.bytes_per_token must be > 0, got {train.bytes_per_token}")
    if not 0.0 <= train.warmup < 1.0:
        raise ValueError(f"train.warmup must be in [0, 1), got {train.warmup}")
    if train.schedule not in ("wsd", "constant"):
        raise ValueError(f"train.schedule must be one of wsd, constant, got {train.schedule!r}")
    if data.kind not in ("pretrain", "sft"):
        raise ValueError(f"data.kind must be pretrain or sft, got {data.kind!r}")
    if train.optimizer not in ("adamw", "muon", "adamw8bit"):
        raise ValueError(
            f"train.optimizer must be adamw, muon or adamw8bit, got {train.optimizer!r}"
        )
    if train.lr_muon <= 0:
        raise ValueError(f"train.lr_muon must be > 0, got {train.lr_muon}")
    if train.lr_adamw <= 0:
        raise ValueError(f"train.lr_adamw must be > 0, got {train.lr_adamw}")
    if model.weight_qat not in ("none", "ternary_native"):
        raise ValueError(
            f"model.weight_qat must be none or ternary_native, got {model.weight_qat!r}"
        )
    if model.ffn_tsct_rank < 0:
        raise ValueError(f"model.ffn_tsct_rank must be >= 0, got {model.ffn_tsct_rank}")
    if model.ffn_act not in FFN_ACTS:
        raise ValueError(
            f"model.ffn_act must be one of {', '.join(FFN_ACTS)}, got {model.ffn_act!r}"
        )
    short = min(model.d_model, model.d_ffn)
    if model.ffn_tsct_rank > short:
        raise ValueError(
            f"model.ffn_tsct_rank={model.ffn_tsct_rank} exceeds min(d_model, d_ffn)={short}"
        )
    if not 1 <= model.loop_passes <= 8:
        raise ValueError(f"model.loop_passes must be in [1, 8], got {model.loop_passes}")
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
    for label, path in (
        ("data.train", data.train),
        ("data.heldout", data.heldout),
        ("data.tokenizer", data.tokenizer),
    ):
        if not path.exists():
            raise ValueError(f"{label} does not exist: {path}")


def load_config(path: str | Path) -> Config:
    """Read one TOML file and refuse anything the trainer cannot use."""
    source = Path(path)
    if not source.exists():
        raise ValueError(f"config does not exist: {source}")
    raw = tomllib.loads(source.read_text(encoding="utf-8"))
    model = _table(raw, "model")
    data = _table(raw, "data")
    train = _table(raw, "train")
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
            ffn_tsct_rank=(
                _int(model, "model", "ffn_tsct_rank") if "ffn_tsct_rank" in model else 0
            ),
            rope=_bool(model, "model", "rope") if "rope" in model else True,
            ffn_act=_str(model, "model", "ffn_act") if "ffn_act" in model else "swiglu",
            loop_passes=(_int(model, "model", "loop_passes") if "loop_passes" in model else 1),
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
            c_lat=_int(model, "model", "c_lat") if "c_lat" in model else 0,
            kda_chunk=_int(model, "model", "kda_chunk") if "kda_chunk" in model else 64,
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
            grad_clip=_float(train, "train", "grad_clip"),
            bytes_per_token=_float(train, "train", "bytes_per_token"),
            grad_checkpoint=_bool(train, "train", "grad_checkpoint"),
            init_from=_optional_path(train, "train", "init_from"),
            optimizer=_str(train, "train", "optimizer") if "optimizer" in train else "adamw",
            lr_muon=_float(train, "train", "lr_muon") if "lr_muon" in train else 2.5e-4,
            lr_adamw=_float(train, "train", "lr_adamw") if "lr_adamw" in train else 2e-4,
            torch_compile=(
                _bool(train, "train", "torch_compile") if "torch_compile" in train else False
            ),
            cuda_graph=_bool(train, "train", "cuda_graph") if "cuda_graph" in train else False,
        ),
    )
    _validate(config)
    return config
