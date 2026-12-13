"""Wave1b M8 follow-up LOWs: type-hint leak, optional-dep handler, empty --device."""

from __future__ import annotations

import os
import subprocess
import sys
import typing
from pathlib import Path

import numpy as np
import pytest
import torch
from dormouse_core.errors import LoudError

from dormouse_train import cli
from dormouse_train.config import Config, DataConfig, ModelConfig, TrainConfig

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "src"


def _env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC) + os.pathsep + env.get("PYTHONPATH", "")
    env["OMP_NUM_THREADS"] = "2"
    return env


def _run_fresh(script: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO,
        env=_env(),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def test_get_type_hints_never_nameerrors_fresh_interpreter() -> None:
    """Cold cli: every function resolves hints, and torch is still not loaded."""
    script = (
        "import inspect, sys, typing\n"
        "from dormouse_train import cli\n"
        "broken = []\n"
        "for name, fn in vars(cli).items():\n"
        "    if inspect.isfunction(fn):\n"
        "        try:\n"
        "            typing.get_type_hints(fn)\n"
        "        except Exception as exc:\n"
        "            broken.append((name, type(exc).__name__, str(exc)))\n"
        "print('broken:', broken)\n"
        "print('torch_loaded:', 'torch' in sys.modules)\n"
    )
    result = _run_fresh(script)
    assert result.returncode == 0, result.stderr
    assert "broken: []" in result.stdout
    assert "torch_loaded: False" in result.stdout


def test_get_type_hints_on_the_formerly_broken_pair() -> None:
    typing.get_type_hints(cli.heldout_loader)
    typing.get_type_hints(cli._evaluate)


@pytest.mark.parametrize(
    ("missing", "root"),
    [("torch", "torch"), ("torch.cuda", "torch"), ("fla", "fla"), ("triton", "triton")],
)
def test_handler_missing_optional_becomes_loud(monkeypatch, missing: str, root: str) -> None:
    def raiser(_config):
        raise ModuleNotFoundError(f"No module named {missing!r}", name=missing)

    monkeypatch.setattr(cli, "_doctor", raiser)
    with pytest.raises(LoudError, match=rf"optional dependency {root} is required") as caught:
        cli.main(["doctor", "--config", "configs/train_100m_gqa.toml"])
    assert isinstance(caught.value.__cause__, ModuleNotFoundError)


def test_handler_missing_non_optional_passes_through(monkeypatch) -> None:
    def raiser(_config):
        raise ModuleNotFoundError("No module named 'os'", name="os")

    monkeypatch.setattr(cli, "_doctor", raiser)
    with pytest.raises(ModuleNotFoundError, match="No module named 'os'"):
        cli.main(["doctor", "--config", "configs/train_100m_gqa.toml"])


def test_blocked_torch_eval_is_loud_not_raw() -> None:
    """Fresh interpreter, torch blocked: eval dispatch surfaces LoudError."""
    script = (
        "import sys\n"
        "sys.modules['torch'] = None\n"
        "from dormouse_core.errors import LoudError\n"
        "from dormouse_train import cli\n"
        "try:\n"
        "    cli.main(['eval', '--config', 'configs/train_100m_gqa.toml'])\n"
        "except LoudError as exc:\n"
        "    print('LOUD:', exc.message())\n"
        "except ModuleNotFoundError as exc:\n"
        "    print('RAW:', exc)\n"
        "    sys.exit(3)\n"
    )
    result = _run_fresh(script)
    assert result.returncode == 0, result.stderr
    assert "LOUD: optional dependency torch is required" in result.stdout
    assert "RAW:" not in result.stdout


@pytest.mark.parametrize("command", ["train", "eval"])
def test_empty_device_flag_normalizes_to_none(command: str) -> None:
    args = cli._parser().parse_args([command, "--config", "x.toml", "--device", ""])
    assert args.device is None


@pytest.mark.parametrize("command", ["train", "eval"])
def test_device_flag_keeps_explicit_and_omitted(command: str) -> None:
    parser = cli._parser()
    assert parser.parse_args([command, "--config", "x.toml", "--device", "cpu"]).device == "cpu"
    assert parser.parse_args([command, "--config", "x.toml"]).device is None


def test_trainer_empty_device_means_pick_one(tmp_path: Path) -> None:
    from dormouse_train.train.trainer import Trainer

    model = ModelConfig(
        layers=1,
        d_model=16,
        n_heads=2,
        n_kv_heads=1,
        head_dim=8,
        d_ffn=32,
        vocab=64,
        seq_len=8,
    )
    data = tmp_path / "data"
    data.mkdir()
    (np.arange(1024, dtype=np.uint16) % model.vocab).tofile(data / "train.bin")
    (np.arange(256, dtype=np.uint16) % model.vocab).tofile(data / "heldout.bin")
    config = Config(
        model=model,
        data=DataConfig(
            train=data / "train.bin",
            heldout=data / "heldout.bin",
            tokenizer=data / "tokenizer.json",
            dtype="uint16",
        ),
        train=TrainConfig(
            tokens=64,
            batch=1,
            lr=1e-3,
            warmup=0.0,
            schedule="constant",
            seed=1,
            out=tmp_path / "run",
            eval_batches=1,
            eval_every=10,
            ckpt_every=10,
            grad_clip=1.0,
            bytes_per_token=4.0,
            grad_checkpoint=False,
            cuda_graph=False,
            pack_docs=1,
        ),
    )
    trainer = Trainer(config, steps=1, device="")
    expected = "cuda" if torch.cuda.is_available() else "cpu"
    assert trainer.device == torch.device(expected)
