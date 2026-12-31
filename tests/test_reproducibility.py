"""Two identical runs and a resumed run must be bit-identical, step for step.

The journal rounds to six decimals, so these tests capture `StepResult.loss` at full
precision from the step itself and compare the checkpoint's tensors with `torch.equal`.
The window digest proves a resume reads the token ids the uninterrupted run read, not
only that the losses happen to agree.
"""

from __future__ import annotations

import hashlib
from contextlib import suppress
from pathlib import Path

import numpy as np
import pytest
import torch
from dormouse_core.errors import LoudError

from dormouse_train.config import Config, DataConfig, ModelConfig, TrainConfig
from dormouse_train.train import trainer as trainer_mod
from dormouse_train.train.trainer import Trainer

#: Three layers, 128 wide, 128-token windows, batch 2: the lab's tiny CPU shape.
MODEL = ModelConfig(
    layers=3,
    d_model=128,
    n_heads=4,
    n_kv_heads=2,
    head_dim=32,
    d_ffn=256,
    vocab=512,
    seq_len=128,
)


class Crash(Exception):
    """Stands in for an OOM or a kill at a checkpoint boundary."""


class Harness:
    """Runs trainers while recording each step's exact loss and batch digest."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.rows: list[dict[str, object]] = []
        self.crash_at: int | None = None
        self.original_step = trainer_mod.train_step
        self.original_save = trainer_mod.save
        monkeypatch.setattr(trainer_mod, "train_step", self._step)
        monkeypatch.setattr(trainer_mod, "save", self._save)

    def _step(self, model, optimizer, x, y, **kwargs):  # type: ignore[no-untyped-def]
        result = self.original_step(model, optimizer, x, y, **kwargs)
        self.rows.append(
            {
                "loss": float(result.loss),  # harness boundary read, full precision
                "batch": hashlib.sha256(x.cpu().numpy().tobytes()).hexdigest(),
                "passes": model.loop_passes,
            }
        )
        return result

    def _save(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        path = self.original_save(*args, **kwargs)
        if self.crash_at is not None and kwargs["step"] == self.crash_at:
            self.crash_at = None
            raise Crash
        return path

    def run(
        self, config: Config, *, steps: int, resume: bool = False, crash_at: int | None = None
    ) -> list[dict[str, object]]:
        self.rows = []
        self.crash_at = crash_at
        with suppress(Crash):
            Trainer(config, steps=steps, device="cpu", resume=resume).run()
        return list(self.rows)


def make_config(
    tmp_path: Path,
    name: str,
    *,
    steps: int,
    ckpt_every: int,
    sampling: bool = False,
    passes: int = 1,
) -> Config:
    """The same tiny CPU run in a fresh output directory."""
    data = tmp_path / "data"
    data.mkdir(exist_ok=True)
    train = data / "train.bin"
    (np.arange(200_000, dtype=np.uint16) % MODEL.vocab).tofile(train)
    heldout = data / "heldout.bin"
    (np.arange(8_192, dtype=np.uint16) % MODEL.vocab).tofile(heldout)
    return Config(
        model=ModelConfig(
            layers=MODEL.layers,
            d_model=MODEL.d_model,
            n_heads=MODEL.n_heads,
            n_kv_heads=MODEL.n_kv_heads,
            head_dim=MODEL.head_dim,
            d_ffn=MODEL.d_ffn,
            vocab=MODEL.vocab,
            seq_len=MODEL.seq_len,
            loop_passes=passes,
            loop_depth_sampling=sampling,
        ),
        data=DataConfig(
            train=train,
            heldout=heldout,
            tokenizer=data / "tokenizer.json",
            dtype="uint16",
        ),
        train=TrainConfig(
            tokens=steps * 2 * MODEL.seq_len,
            batch=2,
            lr=1e-3,
            warmup=0.0,
            schedule="wsd",
            seed=7,
            out=tmp_path / name,
            eval_batches=1,
            eval_every=steps,
            ckpt_every=ckpt_every,
            grad_clip=1.0,
            bytes_per_token=4.0,
            grad_checkpoint=False,
            cuda_graph=False,
            pack_docs=1,
            param_clip=4.0,
            weight_average=0.0,
        ),
    )


def weights(config: Config) -> dict[str, torch.Tensor]:
    payload = torch.load(config.train.out / "ckpt.pt", map_location="cpu", weights_only=True)
    return dict(payload["model"])


def assert_same_weights(left: Config, right: Config) -> None:
    a, b = weights(left), weights(right)
    assert a.keys() == b.keys()
    wrong = [name for name in a if not torch.equal(a[name], b[name])]
    assert wrong == [], f"{len(wrong)} tensors differ: {wrong[:4]}"


def test_two_identical_runs_lose_the_same_at_every_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Same config, seed, data and device: the loss must match bit for bit, not closely."""
    harness = Harness(monkeypatch)
    first = make_config(tmp_path, "first", steps=4, ckpt_every=1000)
    second = make_config(tmp_path, "second", steps=4, ckpt_every=1000)

    left = harness.run(first, steps=4)
    right = harness.run(second, steps=4)

    assert [row["loss"] for row in left] == [row["loss"] for row in right]
    assert [row["batch"] for row in left] == [row["batch"] for row in right]
    assert_same_weights(first, second)


def test_a_resume_is_bit_identical_to_an_uninterrupted_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stop after step 2, resume, and land on the uninterrupted run's step 3 and 4."""
    harness = Harness(monkeypatch)
    full = make_config(tmp_path, "full", steps=4, ckpt_every=2)
    split = make_config(tmp_path, "split", steps=4, ckpt_every=2)

    whole = harness.run(full, steps=4)
    head = harness.run(split, steps=4, crash_at=2)
    tail = harness.run(split, steps=4, resume=True)

    assert len(head) == 2, "the crash must happen after the second step's checkpoint"
    assert len(tail) == 2
    assert [row["loss"] for row in whole] == [row["loss"] for row in head + tail]
    #: The same windows, not only the same arithmetic on some windows.
    assert [row["batch"] for row in whole] == [row["batch"] for row in head + tail]
    assert_same_weights(full, split)


def test_a_resume_restores_the_generator_that_loop_depth_sampling_draws(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The pass count is a global-RNG draw; a resume that restarts it picks another depth."""
    harness = Harness(monkeypatch)
    full = make_config(tmp_path, "full", steps=6, ckpt_every=3, sampling=True, passes=3)
    split = make_config(tmp_path, "split", steps=6, ckpt_every=3, sampling=True, passes=3)

    whole = harness.run(full, steps=6)
    head = harness.run(split, steps=6, crash_at=3)
    tail = harness.run(split, steps=6, resume=True)

    assert [row["passes"] for row in whole] == [row["passes"] for row in head + tail]
    assert [row["loss"] for row in whole] == [row["loss"] for row in head + tail]
    assert_same_weights(full, split)


def test_a_checkpoint_without_rng_state_is_refused_when_a_step_draws(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An older file cannot resume a random mechanism on a restarted stream."""
    harness = Harness(monkeypatch)
    config = make_config(tmp_path, "old", steps=2, ckpt_every=1000, sampling=True, passes=3)
    harness.run(config, steps=2)

    path = config.train.out / "ckpt.pt"
    payload = torch.load(path, map_location="cpu", weights_only=True)
    payload.pop("rng")
    torch.save(payload, path)

    with pytest.raises(LoudError, match="holds no RNG state"):
        Trainer(config, steps=4, device="cpu", resume=True).run()
