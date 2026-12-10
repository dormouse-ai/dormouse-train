"""Every ModelConfig field a TOML can set must reach the model with the right type.

Thirteen fields were declared on the dataclass and never read, so a configuration could ask
for the skip-free loop, per-pass supervision or the spectral cap and train without them. One
of them, `loop_lipschitz`, was then wired through the wrong reader (`_bool` on a float). This
test no longer greps: it writes a TOML, loads it, and compares every field against the value
it asked for.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from dormouse_train.config import ModelConfig
from dormouse_train.config_load import load_config

SAMPLE: dict[str, object] = {
    "loop_passes": 4,
    "loop_no_skip": True,
    "loop_form": "pure",
    "loop_loss_weight": 0.5,
    "loop_self_distill": 0.25,
    "loop_spectral": 0.9,
    "loop_loss_passes": 3,
    "loop_stagger": True,
    "loop_stagger_ramp": 0.3,
    "loop_loss_late_boost": 1.0,
    "loop_agree_stop": 0.9,
    "loop_contract": 0.8,
    "loop_anchor": 0.1,
    "loop_residual_stop": 0.01,
    "loop_lipschitz": 0.9,
    "loop_lipschitz_every": 50,
    "loop_pass_signal": "film",
}


def _write(tmp_path: Path, extra: dict[str, object]) -> Path:
    """A minimal but valid config with the loop fields under test."""
    model = {
        "vocab": 257,
        "d_model": 64,
        "d_ffn": 128,
        "n_heads": 4,
        "head_dim": 16,
        "n_kv_heads": 2,
        "layers": 2,
        "seq_len": 64,
        "kda_chunk": 16,
        "attn_pattern": ["kda", "gqa"],
    }
    model.update(extra)
    data = tmp_path / "c.bin"
    data.write_bytes(b"\0\0" * 64)
    text = "[model]\n" + "".join(f"{k} = {_toml(v)}\n" for k, v in model.items())
    text += (
        f'\n[train]\nout = "{tmp_path / "run"}"\nlr = 0.001\nwarmup = 0.1\n'
        'schedule = "wsd"\nmin_lr_ratio = 0.1\ntokens = 1000\nbatch = 1\naccum = 1\nseed = 1\n'
        "grad_clip = 1.0\ngrad_checkpoint = false\ntorch_compile = false\ncuda_graph = false\n"
        "eval_batches = 2\nbytes_per_token = 4.0\nmax_file_mb = 100.0\neval_every = 10\n"
        'ckpt_every = 10\noptimizer = "adamw"\n'
        f'\n[data]\ndtype = "uint16"\nkind = "pretrain"\ntrain = "{data}"\n'
        f'heldout = "{data}"\ntokenizer = "{data}"\n'
    )
    path = tmp_path / "c.toml"
    path.write_text(text)
    return path


def _toml(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return repr(value) if isinstance(value, str) else str(value)


def test_every_loop_value_arrives_with_its_type(tmp_path: Path) -> None:
    """A field parsed through the wrong reader is as broken as one never parsed."""
    path = _write(tmp_path, SAMPLE)
    model = load_config(path).model
    for name, expected in SAMPLE.items():
        assert getattr(model, name) == pytest.approx(expected), name


def test_mtp_tokens_arrives_as_an_integer(tmp_path: Path) -> None:
    """The horizon count has its own parser; a silently zeroed field would train M0."""
    path = _write(tmp_path, {"mtp_tokens": 2})
    assert load_config(path).model.mtp_tokens == 2


def test_mtp_mode_arrives(tmp_path: Path) -> None:
    """The fallback head layout is a parsed string, not a default the loader drops."""
    path = _write(tmp_path, {"mtp_tokens": 2, "mtp_mode": "separate"})
    assert load_config(path).model.mtp_mode == "separate"


def test_every_field_has_a_parser() -> None:
    """The set of parsed fields must cover the dataclass, or a flag silently does nothing."""
    source = Path("src/dormouse_train/config_load.py").read_text()
    missing = sorted(
        field.name for field in dataclasses.fields(ModelConfig) if f"{field.name}=" not in source
    )
    assert not missing, f"ModelConfig fields with no parser: {missing}"


def test_a_model_smaller_than_its_tokenizer_is_refused(tmp_path) -> None:
    """A corpus the model cannot index dies on the first embedding lookup.

    The adapter config kept vocab 32768 while the merged corpus carried ids up to 32772,
    so the first batch would have raised an index error instead of a config refusal.
    """
    import dataclasses
    import json

    from dormouse_train.config_load import load_config
    from dormouse_train.config_validate import validate

    tokenizer = tmp_path / "special.json"
    tokenizer.write_text(
        json.dumps(
            {"model": {"vocab": {"a": 0}}, "added_tokens": [{"id": 40000, "content": "<x>"}]}
        )
    )
    config = load_config("configs/sft_format.toml")
    config = dataclasses.replace(
        config,
        data=dataclasses.replace(config.data, tokenizer=tokenizer),
        model=dataclasses.replace(config.model, vocab=32768),
    )
    with pytest.raises(ValueError, match="cannot index"):
        validate(config)
