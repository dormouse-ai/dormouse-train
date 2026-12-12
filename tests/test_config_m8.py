"""M8 pins: every declared field round-trips, omitted-key defaults match the old
loader, refusals stay loud, and every mechanism field has a proven consumer.

Consumer proof is a name mention in `src/` outside the config/load/validate/cli/
preflight files. Two absent groups are pinned explicitly instead of silently
passing: fields only the validator reads (refusal, not a silent no-op), and the
Phase1 fields whose model-side consumers land with the dirty-tree model code
that is not in this checkout yet.
"""

from __future__ import annotations

import dataclasses
import re
from pathlib import Path

import pytest
from dormouse_core.errors import LoudError

from dormouse_train.config import (
    AntiHallucConfig,
    Config,
    DataConfig,
    ModelConfig,
    TrainConfig,
)
from dormouse_train.config_load import load_config
from dormouse_train.config_validate import validate

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "dormouse_train"
CLASSES = {
    "model": ModelConfig,
    "data": DataConfig,
    "train": TrainConfig,
    "antihalluc": AntiHallucConfig,
}

#: Read only by `config_validate` (a refusal gate), by design.
VALIDATOR_ONLY = {
    "model.loop_scan_incompatible",
    "train.research",
    "antihalluc.eval_set",
    "antihalluc.sft_grounding",
}

#: Phase1 fields (dirty main tree): parsed and validated here, no consumer in
#: this checkout's model/train code yet. Remove a name when its consumer lands.
CONSUMER_ABSENT = {
    "model.tape_address_mode",
    "model.vision_encoder",
    "model.vision_marker",
    "model.vision_image_size",
    "model.vision_patch",
    "model.vision_encoder_dim",
    "model.vision_encoder_layers",
    "model.keystore_search",
    "model.keystore_ivf_clusters",
    "model.keystore_ivf_probes",
    "model.step_jepa_weight",
    "model.step_jepa_var_weight",
    "model.step_jepa_cov_weight",
    "model.step_jepa_contrast_weight",
}


def _toml(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml(item) for item in value) + "]"
    if isinstance(value, Path):
        return f'"{value}"'
    return repr(value) if isinstance(value, str) else str(value)


def _sentinel(section: str, fld: dataclasses.Field, tmp_path: Path) -> object:
    if (section, fld.name) == ("train", "shadow_dtype"):
        return "bf16"
    if fld.type == "bool":
        return not fld.default
    if fld.type == "int":
        return 12345
    if fld.type == "float":
        return 0.125
    if fld.type == "str":
        return f"sentinel-{fld.name}"
    if fld.type == "tuple[str, ...]":
        return ["sentinel"]
    if fld.type in ("Path", "Path | None"):
        return tmp_path / "sentinel.bin"
    raise AssertionError(f"{section}.{fld.name}: add a sentinel for type {fld.type!r}")


def _base(tmp_path: Path) -> dict[str, dict[str, object]]:
    """A minimal file with every loader-required key; optionals omitted."""
    data = tmp_path / "c.bin"
    data.write_bytes(b"\0\0" * 64)
    return {
        "model": {
            "layers": 1,
            "d_model": 64,
            "n_heads": 2,
            "n_kv_heads": 1,
            "head_dim": 32,
            "d_ffn": 128,
            "vocab": 257,
            "seq_len": 64,
        },
        "data": {
            "train": data,
            "heldout": data,
            "tokenizer": data,
            "dtype": "uint16",
        },
        "train": {
            "tokens": 10,
            "batch": 1,
            "lr": 0.001,
            "warmup": 0.1,
            "schedule": "wsd",
            "seed": 1,
            "out": tmp_path / "run",
            "eval_batches": 1,
            "eval_every": 1,
            "ckpt_every": 1,
            "grad_clip": 1.0,
            "bytes_per_token": 1.0,
            "grad_checkpoint": False,
        },
        "antihalluc": {},
    }


def _write(tmp_path: Path, sections: dict[str, dict[str, object]], name: str = "c.toml") -> Path:
    text = ""
    for section, table in sections.items():
        text += f"[{section}]\n" + "".join(f"{k} = {_toml(v)}\n" for k, v in table.items())
    path = tmp_path / name
    path.write_text(text)
    return path


def _all_fields() -> list[tuple[str, dataclasses.Field]]:
    return [(section, fld) for section, cls in CLASSES.items() for fld in dataclasses.fields(cls)]


@pytest.mark.parametrize(
    "section,fld",
    _all_fields(),
    ids=[f"{s}.{f.name}" for s, f in _all_fields()],
)
def test_every_field_round_trips_through_toml(
    tmp_path: Path,
    section: str,
    fld: dataclasses.Field,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Write each field's sentinel value, load, read the same value back with its type."""
    monkeypatch.setattr("dormouse_train.config_load.validate", lambda config: None)
    sections = _base(tmp_path)
    wanted = _sentinel(section, fld, tmp_path)
    sections[section][fld.name] = wanted
    got = getattr(getattr(load_config(_write(tmp_path, sections)), section), fld.name)
    expected = (
        tuple(wanted)
        if isinstance(wanted, list)
        else Path(wanted)
        if isinstance(wanted, Path)
        else wanted
    )
    assert got == expected, f"{section}.{fld.name}"
    assert type(got) is type(expected), f"{section}.{fld.name}: parsed as {type(got).__name__}"


def test_omitted_keys_keep_the_old_loader_defaults(tmp_path: Path, monkeypatch) -> None:
    """The five divergences the legacy file shape depends on, pinned by name."""
    monkeypatch.setattr("dormouse_train.config_load.validate", lambda config: None)
    # Base tables omit every optional key, including the divergent five.
    config = load_config(_write(tmp_path, _base(tmp_path)))
    assert config.model.weight_qat == "ternary_native"
    assert config.model.activation_store == "bf16"
    assert config.model.loop_spectral == 1.0
    assert config.train.cuda_graph is False
    assert config.train.pack_docs == 1
    assert config.train.shadow_dtype == "fp32"
    assert config.data.replay is None
    assert config.data.base_heldout is None
    assert config.train.gate_every == 0
    assert config.model.tape_address_mode == "shift"
    assert config.model.keystore_search == "exact"
    assert config.model.step_jepa_weight == 0.0
    assert config.model.vision_encoder is False


def test_explicit_fp32_shadow_dtype_is_refused(tmp_path: Path) -> None:
    sections = _base(tmp_path)
    sections["train"]["shadow_dtype"] = "fp32"
    with pytest.raises(LoudError, match="shadow_dtype='fp32' is not a product mode"):
        load_config(_write(tmp_path, sections))


def test_unknown_key_and_table_are_refused(tmp_path: Path) -> None:
    sections = _base(tmp_path)
    sections["model"]["nope_key"] = 1
    with pytest.raises(LoudError, match=r"unknown key\(s\) in \[model\]: nope_key"):
        load_config(_write(tmp_path, sections))
    sections = _base(tmp_path)
    sections["bogus"] = {"x": 1}
    with pytest.raises(LoudError, match=r"unknown table\(s\) bogus"):
        load_config(_write(tmp_path, sections))


def _valid_config(tmp_path: Path) -> Config:
    data = tmp_path / "c.bin"
    data.write_bytes(b"\0\0" * 64)
    return Config(
        model=ModelConfig(
            layers=1,
            d_model=64,
            n_heads=2,
            n_kv_heads=1,
            head_dim=32,
            d_ffn=128,
            vocab=257,
            seq_len=64,
            activation_store="bf16",
            weight_qat="ternary_native",
        ),
        data=DataConfig(train=data, heldout=data, tokenizer=data),
        train=TrainConfig(
            tokens=10,
            batch=1,
            lr=0.001,
            warmup=0.1,
            schedule="wsd",
            seed=1,
            out=tmp_path / "run",
            eval_batches=1,
            eval_every=1,
            ckpt_every=1,
            grad_clip=1.0,
            bytes_per_token=1.0,
            grad_checkpoint=False,
        ),
    )


def test_gate_replay_and_phase1_refusals(tmp_path: Path) -> None:
    base = _valid_config(tmp_path)
    validate(base)  # the fixture itself is valid
    with pytest.raises(LoudError, match="gate_every > 0 needs data"):
        validate(dataclasses.replace(base, train=dataclasses.replace(base.train, gate_every=5)))
    with pytest.raises(ValueError, match="replay is set but"):
        validate(
            dataclasses.replace(base, data=dataclasses.replace(base.data, replay=base.data.train))
        )
    with pytest.raises(ValueError, match="tape_address_mode='content' needs"):
        validate(
            dataclasses.replace(
                base, model=dataclasses.replace(base.model, tape_address_mode="content")
            )
        )
    with pytest.raises(ValueError, match="keystore_search='ivf' needs"):
        validate(
            dataclasses.replace(base, model=dataclasses.replace(base.model, keystore_search="ivf"))
        )
    with pytest.raises(ValueError, match="vision_marker=5 with vision_encoder=false"):
        validate(dataclasses.replace(base, model=dataclasses.replace(base.model, vision_marker=5)))


def test_every_field_has_a_consumer_or_is_pinned_absent() -> None:
    """No field may be load-only without being named here (the silent-drop class)."""
    targets = {"config.py", "config_load.py", "config_validate.py", "cli.py", "preflight.py"}
    corpus = "".join(
        p.read_text(errors="replace") + "\n" for p in SRC.rglob("*.py") if p.name not in targets
    )
    absent = {
        f"{section}.{fld.name}"
        for section, fld in _all_fields()
        if not re.search(rf"\b{re.escape(fld.name)}\b", corpus)
    }
    assert absent == VALIDATOR_ONLY | CONSUMER_ABSENT, (
        f"unpinned consumer-absent fields: {sorted(absent - VALIDATOR_ONLY - CONSUMER_ABSENT)}; "
        f"pinned names no longer absent: {sorted((VALIDATOR_ONLY | CONSUMER_ABSENT) - absent)}"
    )


def test_allow_code_drift_is_a_cli_flag_not_a_config_field() -> None:
    """PR1 verified: no config section declares it; train/eval accept the flag."""
    for cls in CLASSES.values():
        assert "allow_code_drift" not in {f.name for f in dataclasses.fields(cls)}
    from dormouse_train.cli import _parser

    parser = _parser()
    train_args = parser.parse_args(["train", "--config", "x.toml", "--allow-code-drift"])
    assert train_args.allow_code_drift is True
    eval_args = parser.parse_args(["eval", "--config", "x.toml"])
    assert eval_args.allow_code_drift is False
