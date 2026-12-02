"""Config schema: one TOML file, validated once at load.

Every field lives here and nowhere else. A literal `32768` under `model/` would be a
second answer to the same question; `DEFAULT_VOCAB` is the only one.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "DEFAULT_VOCAB",
    "Config",
    "DataConfig",
    "ModelConfig",
    "TrainConfig",
    "load_config",
]

#: The only vocabulary size S1 accepts; the tokenizer was trained to it.
DEFAULT_VOCAB = 32_768

#: Four sections of one file, declared as concepts because `config.py` holds four.
__concepts__ = ("ModelConfig", "DataConfig", "TrainConfig", "Config")


@dataclass(frozen=True)
class ModelConfig:
    """The stack the trainer builds."""

    layers: int
    d_model: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    d_ffn: int
    vocab: int
    seq_len: int


@dataclass(frozen=True)
class DataConfig:
    """Where the tokens and the tokenizer live."""

    train: Path
    heldout: Path
    tokenizer: Path
    dtype: str = "uint16"


@dataclass(frozen=True)
class TrainConfig:
    """How long and how loudly the run trains."""

    tokens: int
    batch: int
    lr: float
    warmup: float
    schedule: str
    seed: int
    out: Path
    eval_batches: int
    eval_every: int
    ckpt_every: int
    grad_clip: float
    bytes_per_token: float
    grad_checkpoint: bool


@dataclass(frozen=True)
class Config:
    """The whole file."""

    model: ModelConfig
    data: DataConfig
    train: TrainConfig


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


def _path(table: dict[str, object], section: str, key: str) -> Path:
    return Path(_str(table, section, key))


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
        ),
        data=DataConfig(
            train=_path(data, "data", "train"),
            heldout=_path(data, "data", "heldout"),
            tokenizer=_path(data, "data", "tokenizer"),
            dtype=_str(data, "data", "dtype"),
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
        ),
    )
    _validate(config)
    return config
