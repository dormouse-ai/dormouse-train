"""The pre-flight block is the last gate before a run spends a night.

Six failures shared one shape: a mechanism was measured in an experiment and absent
from the run. These tests pin the refusal, the two answers to the prompt, `--yes`, and
the parameter diff against the number on the deck.
"""

from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from dormouse_train import preflight as preflight_module
from dormouse_train.preflight import preflight

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER = ROOT / "tokenizer32k.json"
#: The real probe captured at import, before any test can leave `shutil.disk_usage` patched.
_REAL_DISK_USAGE = preflight_module.shutil.disk_usage


@pytest.fixture(autouse=True)
def _roomy_disk(monkeypatch):
    """The runner's /tmp is small; only the disk test is about disk."""

    def big(path: object) -> object:
        info = _REAL_DISK_USAGE(path)
        return type(info)(info.total, info.used, 100_000_000_000)

    monkeypatch.setattr(preflight_module.shutil, "disk_usage", big)


BASE = """
[model]
layers = 1
d_model = 64
n_heads = 2
n_kv_heads = 1
head_dim = 32
d_ffn = 128
vocab = 32768
seq_len = 64
{keystore}
[data]
train = "{train}"
heldout = "{heldout}"
tokenizer = "{tokenizer}"
dtype = "uint16"
[train]
tokens = 1024
batch = 1
lr = 1e-4
warmup = 0.01
schedule = "wsd"
seed = 1
out = "{out}"
eval_batches = 1
eval_every = 10
ckpt_every = 10
grad_clip = 1.0
bytes_per_token = 1.0
grad_checkpoint = false
"""


def _config(
    repo: Path,
    *,
    name: str = "base",
    comment: str = "",
    keystore_bits: int = 0,
) -> Path:
    """Write one tiny config and its data beside it; return the config path."""
    data = repo / "data"
    data.mkdir(parents=True, exist_ok=True)
    for split in ("train", "heldout"):
        (data / f"{split}.bin").write_bytes(np.zeros(8, dtype=np.uint16).tobytes())
    configs = repo / "configs"
    configs.mkdir(parents=True, exist_ok=True)
    keystore = f"keystore_bits = {keystore_bits}"
    if comment:
        keystore = f"{comment}\n{keystore}"
    text = BASE.format(
        keystore=keystore,
        train=data / "train.bin",
        heldout=data / "heldout.bin",
        tokenizer=TOKENIZER,
        out=repo / "runs" / name,
    )
    path = configs / f"{name}.toml"
    path.write_text(text, encoding="utf-8")
    return path


def _metrics(repo: Path, value: int) -> None:
    """Write the site's metrics.json in the place preflight reads it."""
    path = repo.parent / "wt" / "site" / "data" / "metrics.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "entries": [
            {
                "id": "parameters",
                "label": "parameters in the base",
                "value": value,
                "status": "measured",
                "source": "x: load_config('configs/base.toml')",
            }
        ]
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_a_mechanism_claimed_in_a_comment_but_off_refuses(tmp_path: Path) -> None:
    repo = tmp_path / "train"
    config = _config(
        repo,
        comment="# keystore_bits = 4 measured: the store must stay on.",
        keystore_bits=0,
    )
    out = io.StringIO()
    code = preflight(config, yes=True, root=repo, stream=out)
    assert code == 2, out.getvalue()
    assert "keystore_bits" in out.getvalue()
    assert "refus" in out.getvalue().lower()


def test_y_proceeds(tmp_path: Path, monkeypatch) -> None:
    repo = tmp_path / "train"
    config = _config(repo)
    monkeypatch.setattr(sys, "stdin", io.StringIO("y\n"))
    out = io.StringIO()
    assert preflight(config, yes=False, root=repo, stream=out) == 0
    assert "Proceed? [y/N]" in out.getvalue()


def test_a_newline_aborts(tmp_path: Path, monkeypatch) -> None:
    repo = tmp_path / "train"
    config = _config(repo)
    monkeypatch.setattr(sys, "stdin", io.StringIO("\n"))
    out = io.StringIO()
    assert preflight(config, yes=False, root=repo, stream=out) == 2
    assert "aborted" in out.getvalue().lower()


def test_yes_prints_the_block_and_journals_it(tmp_path: Path) -> None:
    repo = tmp_path / "train"
    config = _config(repo)
    out = io.StringIO()
    code = preflight(config, yes=True, root=repo, stream=out)
    text = out.getvalue()
    assert code == 0, text
    assert "parameters:" in text
    assert "mechanisms ON" in text and "mechanisms OFF" in text
    assert "Proceed?" not in text
    journal = repo / "runs" / "base" / "run.jsonl"
    record = json.loads(journal.read_text(encoding="utf-8").splitlines()[0])
    assert record["kind"] == "preflight"


def test_the_parameter_diff_catches_a_wrong_declared_count(tmp_path: Path) -> None:
    repo = tmp_path / "train"
    config = _config(repo)
    _metrics(repo, value=123)
    out = io.StringIO()
    code = preflight(config, yes=True, root=repo, stream=out)
    assert code == 2, out.getvalue()
    assert "metrics.json" in out.getvalue()


def test_a_dirty_tree_refuses(tmp_path: Path) -> None:
    repo = tmp_path / "train"
    config = _config(repo)
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    out = io.StringIO()
    code = preflight(config, yes=True, root=repo, stream=out)
    assert code == 2, out.getvalue()
    assert "dirty" in out.getvalue().lower()


def test_allow_dirty_proceeds_and_journals_the_list(tmp_path: Path) -> None:
    repo = tmp_path / "train"
    config = _config(repo)
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    out = io.StringIO()
    code = preflight(config, yes=True, allow_dirty=True, root=repo, stream=out)
    assert code == 0, out.getvalue()
    record = json.loads(
        (repo / "runs" / "base" / "run.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )
    assert record["kind"] == "preflight"
    assert record["dirty"], "the dirty paths must reach the journal, not just stdout"


def test_less_than_twenty_gigabytes_refuses(tmp_path: Path, monkeypatch) -> None:
    repo = tmp_path / "train"
    config = _config(repo)

    def small(path: object) -> object:
        info = _REAL_DISK_USAGE(path)
        return type(info)(info.total, info.used, 1)

    monkeypatch.setattr(preflight_module.shutil, "disk_usage", small)
    out = io.StringIO()
    code = preflight(config, yes=True, root=repo, stream=out)
    assert code == 2, out.getvalue()
    assert preflight_module.MIN_FREE_GB == 20.0
    assert "under 20 GB" in out.getvalue()
