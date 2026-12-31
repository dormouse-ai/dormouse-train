"""The loop on a tiny CPU model: step events, eval BPB, checkpoint, resume."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from dormouse_core.errors import LoudError
from tokenizers import Tokenizer as HFTokenizer
from tokenizers import models

from dormouse_train.config import Config, DataConfig, ModelConfig, TrainConfig
from dormouse_train.data.sft import SFTBin
from dormouse_train.eval.bpb import bpb, heldout_bytes_per_token
from dormouse_train.model.model import DormouseModel
from dormouse_train.optim import ADAMW_BETAS, build_optimizer
from dormouse_train.train import trainer
from dormouse_train.train.checkpoint import load, save
from dormouse_train.train.gate import BaseGate
from dormouse_train.train.trainer import Trainer, _graph_optimizer

MODEL = ModelConfig(
    layers=2,
    d_model=32,
    n_heads=4,
    n_kv_heads=2,
    head_dim=8,
    d_ffn=64,
    vocab=256,
    seq_len=16,
)


def tiny_config(
    tmp_path: Path,
    *,
    name: str = "run",
    steps: int = 4,
    kind: str = "pretrain",
    init_from: Path | None = None,
    lr: float = 1e-3,
    optimizer: str = "adamw",
) -> Config:
    """A four-step config over deterministic tokens written next to the run."""
    data = tmp_path / "data"
    data.mkdir(exist_ok=True)
    train = data / "train.bin"
    (np.arange(4096, dtype=np.uint16) % MODEL.vocab).tofile(train)
    heldout = data / "heldout.bin"
    (np.arange(1024, dtype=np.uint16) % MODEL.vocab).tofile(heldout)
    return Config(
        model=MODEL,
        data=DataConfig(
            train=train,
            heldout=heldout,
            tokenizer=data / "tokenizer.json",
            dtype="uint16",
            kind=kind,
        ),
        train=TrainConfig(
            tokens=steps * 2 * MODEL.seq_len,
            batch=2,
            lr=lr,
            warmup=0.0,
            schedule="wsd",
            seed=7,
            out=tmp_path / name,
            eval_batches=1,
            eval_every=1,
            ckpt_every=1,
            grad_clip=1.0,
            bytes_per_token=4.0,
            grad_checkpoint=True,
            cuda_graph=False,
            pack_docs=1,
            init_from=init_from,
            optimizer=optimizer,
        ),
    )


def records(config: Config) -> list[dict[str, object]]:
    """Read the journal of one run, following a resume's chain of segments."""
    from dormouse_core.journal import Journal

    return Journal.open(config.train.out / "run.jsonl").records


def step_losses(config: Config) -> list[float]:
    """The loss of every `step` event, in order."""
    return [float(r["loss"]) for r in records(config) if r["kind"] == "step"]


def test_two_steps_write_journal_checkpoint_and_bpb(tmp_path: Path) -> None:
    config = tiny_config(tmp_path)
    Trainer(config, steps=2, device="cpu").run()

    assert load(config.train.out / "ckpt.pt").step == 2
    steps = [r for r in records(config) if r["kind"] == "step"]
    assert [r["step"] for r in steps] == [0, 1]
    for record in steps:
        assert float(record["step_s"]) >= 0.0
        assert float(record["tok_s"]) > 0.0
        assert int(record["tokens"]) == config.train.batch * MODEL.seq_len

    evals = [r for r in records(config) if r["kind"] == "eval"]
    assert evals and evals[-1]["step"] == 1
    assert 0.0 < float(evals[-1]["bpb"]) < 16.0


def test_mtp_journal_reports_the_horizons_the_model_built(tmp_path: Path) -> None:
    """The start record reads the model, and every step records each horizon's loss."""
    config = tiny_config(tmp_path, name="mtp", steps=1)
    config = dataclasses.replace(config, model=dataclasses.replace(MODEL, mtp_tokens=2))
    Trainer(config, steps=1, device="cpu").run()

    start = next(r for r in records(config) if r["kind"] == "start")
    assert start["mtp_tokens"] == 2
    assert start["mtp_weights"] == pytest.approx([1 / 3, 1 / 3, 1 / 3])
    steps = [r for r in records(config) if r["kind"] == "step"]
    assert len(steps[-1]["mtp_losses"]) == 3  # type: ignore[arg-type]


def test_mtp_trains_through_the_assistant_mask(tmp_path: Path) -> None:
    """The masked SFT path re-indexes its mask by the same shift as the target."""
    config = sft_config(tmp_path, name="sft_mtp")
    config = dataclasses.replace(config, model=dataclasses.replace(MODEL, mtp_tokens=2))
    Trainer(config, steps=2, device="cpu").run()
    assert load(config.train.out / "ckpt.pt").step == 2


def test_adamw8bit_step_reports_the_engine_that_ran(tmp_path: Path) -> None:
    """The run only completes if `AdamW8Bit.step` itself counted the quantised moments."""
    config = tiny_config(tmp_path, name="8bit", optimizer="adamw8bit")
    Trainer(config, steps=2, device="cpu").run()
    start = next(r for r in records(config) if r["kind"] == "start")
    assert start["optimizer_engine"] == "AdamW8Bit"
    assert load(config.train.out / "ckpt.pt").step == 2


def test_a_signalled_stop_saves_and_journals_the_signal(tmp_path: Path) -> None:
    """SIGTERM must end at a checkpoint with a `stop` line, not a traceback.

    The stop is checked before a step runs, so a signal already set saves at step 0:
    zero completed steps, nothing to replay, no eval boundary involved.
    """
    import signal

    config = tiny_config(tmp_path, steps=5)
    config = dataclasses.replace(
        config,
        train=dataclasses.replace(config.train, ckpt_every=1000, eval_every=1000),
    )
    trainer = Trainer(config, steps=5, device="cpu")
    trainer.stop.request(signal.SIGTERM)
    trainer.run()

    assert load(config.train.out / "ckpt.pt").step == 0
    stop = next(r for r in records(config) if r["kind"] == "stop")
    assert stop["signal"] == "SIGTERM"
    assert stop["saved"] is True
    assert [r for r in records(config) if r["kind"] == "step"] == []


def test_a_stop_is_honoured_off_the_eval_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stop must not wait for an eval or checkpoint boundary.

    The signal arrives at step 2, between boundaries (eval_every is far above the run),
    and the next step's first check must save and return instead of completing step 3.
    """
    import signal

    from dormouse_core.journal import Journal

    config = tiny_config(tmp_path, steps=10)
    config = dataclasses.replace(
        config,
        train=dataclasses.replace(config.train, ckpt_every=1000, eval_every=1000),
    )
    trainer = Trainer(config, steps=10, device="cpu")
    original = Journal.write

    def write(self: Journal, kind: str, **fields: object) -> dict[str, object]:
        record = original(self, kind, **fields)
        if kind == "step" and fields.get("step") == 2:
            trainer.stop.request(signal.SIGTERM)
        return record

    monkeypatch.setattr(Journal, "write", write)
    trainer.run()

    assert load(config.train.out / "ckpt.pt").step == 3
    stop = next(r for r in records(config) if r["kind"] == "stop")
    assert stop["step"] == 3
    assert [r for r in records(config) if r["kind"] == "eval"] == []
    assert [r["step"] for r in records(config) if r["kind"] == "step"] == [0, 1, 2]


def test_resume_continues_the_same_trajectory(tmp_path: Path) -> None:
    full_config = tiny_config(tmp_path, name="full")
    split_config = tiny_config(tmp_path, name="split")

    Trainer(full_config, steps=4, device="cpu").run()
    Trainer(split_config, steps=2, device="cpu").run()
    resumed = Trainer(split_config, steps=4, device="cpu", resume=True)
    assert resumed.resume
    resumed.run()

    assert step_losses(split_config) == pytest.approx(step_losses(full_config), abs=1e-6)
    assert [r["step"] for r in records(split_config) if r["kind"] == "step"] == [0, 1, 2, 3]
    assert load(split_config.train.out / "ckpt.pt").step == 4


def test_resume_refuses_a_changed_config(tmp_path: Path) -> None:
    """A resume that changed lr would mix two trajectories under one checkpoint."""
    import dataclasses

    config = tiny_config(tmp_path, steps=2)
    Trainer(config, steps=2, device="cpu").run()
    changed = dataclasses.replace(config, train=dataclasses.replace(config.train, lr=2e-3))
    with pytest.raises(LoudError, match=r"train\.lr: checkpoint=0\.001, config=0\.002"):
        Trainer(changed, steps=4, device="cpu", resume=True).run()


def test_resume_drops_steps_the_journal_already_recorded(tmp_path: Path) -> None:
    """A crash after a step was journaled but before its checkpoint repeats it."""
    config = tiny_config(tmp_path, steps=2)
    Trainer(config, steps=2, device="cpu").run()

    journal = config.train.out / "run.jsonl"
    with journal.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"kind": "step", "step": 2, "loss": 0.0}) + "\n")

    Trainer(config, steps=4, device="cpu", resume=True).run()

    assert [r["step"] for r in records(config) if r["kind"] == "step"] == [0, 1, 2, 3]


def test_a_resume_restores_the_gradient_clip(tmp_path: Path) -> None:
    """The cap's decaying reference is state: a resume that dropped it is a different run.

    With a cap this tight every step after the first is clipped, so a resume that
    re-seeds the reference from its own peak makes the third step unclipped and the
    trajectories diverge immediately.
    """
    full = tiny_config(tmp_path, name="full")
    split = tiny_config(tmp_path, name="split")
    tight = 1e-6
    full = dataclasses.replace(full, train=dataclasses.replace(full.train, param_clip=tight))
    split = dataclasses.replace(split, train=dataclasses.replace(split.train, param_clip=tight))

    Trainer(full, steps=4, device="cpu").run()
    Trainer(split, steps=2, device="cpu").run()
    Trainer(split, steps=4, device="cpu", resume=True).run()

    assert step_losses(split) == pytest.approx(step_losses(full), abs=1e-6)


def test_eval_journal_reports_the_clip_window(tmp_path: Path) -> None:
    """Eval (and end) rows carry the per-row clip window; step rows stay sync-free."""
    config = tiny_config(tmp_path, steps=2)
    config = dataclasses.replace(config, train=dataclasses.replace(config.train, param_clip=1e-6))
    Trainer(config, steps=2, device="cpu").run()

    evals = [r for r in records(config) if r["kind"] == "eval"]
    assert evals and evals[-1]["param_clip_window_steps"] == 1
    last = evals[-1]
    assert 0.0 < float(last["param_clip_frac"]) <= 1.0  # type: ignore[arg-type]
    assert last["param_clip_top8"]  # every row clipped on the tight second step
    groups = last["param_clip_groups"]
    assert isinstance(groups, dict)
    assert sum(groups.values()) >= sum(row[2] for row in last["param_clip_top8"])  # type: ignore[union-attr]
    end = next(r for r in records(config) if r["kind"] == "end")
    assert end["param_clip_top8"] == last["param_clip_top8"]
    assert end["param_clip_groups"] == last["param_clip_groups"]


def test_a_resume_refuses_a_checkpoint_without_clip_state(tmp_path: Path) -> None:
    """An older checkpoint has no ceilings; resuming it silently restarts the cap."""
    config = tiny_config(tmp_path, steps=2)
    Trainer(config, steps=2, device="cpu").run()

    path = config.train.out / "ckpt.pt"
    payload = torch.load(path, map_location="cpu", weights_only=True)
    payload.pop("param_clip", None)
    torch.save(payload, path)

    with pytest.raises(LoudError, match="holds no gradient-clip state"):
        Trainer(config, steps=4, device="cpu", resume=True).run()


def test_the_graph_arm_uses_the_eager_adamw_betas(tmp_path: Path) -> None:
    """The captured optimizer must be the eager rule, not a second set of betas."""
    torch.manual_seed(3)
    eager_model = DormouseModel(MODEL)
    eager = build_optimizer(eager_model, tiny_config(tmp_path))

    torch.manual_seed(3)
    graph_model = DormouseModel(MODEL)
    graph = _graph_optimizer(graph_model, lr=1e-3, device=torch.device("cpu"))

    assert graph.param_groups[0]["betas"] == eager.param_groups[0]["betas"]
    assert graph.param_groups[0]["betas"] == ADAMW_BETAS == (0.9, 0.999)


def write_sft_tokenizer(path: Path) -> Path:
    """A minimal vocabulary that names the two role ids the SFT stream uses."""
    inner = HFTokenizer(
        models.WordLevel(
            {
                "[UNK]": 0,
                "a": 6,
                "b": 30,
                "c": 40,
                "d": 41,
                "<|end|>": 4,
                "<|assistant|>": 7,
            },
            unk_token="[UNK]",
        )
    )
    path.write_text(inner.to_str(), encoding="utf-8")
    return path


def sft_config(
    tmp_path: Path, *, name: str = "sft", init_from: Path | None = None, lr: float = 1e-3
) -> Config:
    """A two-step SFT config over alternating user/assistant turns."""
    data = tmp_path / "data"
    data.mkdir(exist_ok=True)
    pattern = np.asarray([6, 30, 7, 40, 41, 4], dtype=np.uint16)
    np.tile(pattern, 100).tofile(data / "train.bin")
    np.tile(pattern, 20).tofile(data / "heldout.bin")
    return Config(
        model=MODEL,
        data=DataConfig(
            train=data / "train.bin",
            heldout=data / "heldout.bin",
            tokenizer=write_sft_tokenizer(data / "tokenizer.json"),
            dtype="uint16",
            kind="sft",
        ),
        train=TrainConfig(
            tokens=2 * 2 * MODEL.seq_len,
            batch=2,
            lr=lr,
            warmup=0.0,
            schedule="wsd",
            seed=7,
            out=tmp_path / name,
            eval_batches=1,
            eval_every=1,
            ckpt_every=1,
            grad_clip=1.0,
            bytes_per_token=4.0,
            grad_checkpoint=True,
            cuda_graph=False,
            pack_docs=1,
            init_from=init_from,
        ),
    )


def test_sft_run_masks_assistant_tokens_and_warm_starts(tmp_path: Path) -> None:
    """`data.kind=sft` trains on assistant turns and `init_from` copies the weights."""
    base_config = sft_config(tmp_path, name="base")
    torch.manual_seed(11)
    base = DormouseModel(MODEL)
    base_optimizer = torch.optim.AdamW(base.parameters())
    initial = save(
        tmp_path / "base.pt",
        model=base,
        optimizer=base_optimizer,
        step=0,
        config=base_config,
    )

    config = sft_config(tmp_path, name="sft", init_from=initial, lr=1e-12)
    Trainer(config, steps=2, device="cpu").run()

    start = next(r for r in records(config) if r["kind"] == "start")
    assert start["init_from"] == str(initial)
    losses = step_losses(config)
    assert len(losses) == 2
    assert all(0.0 < loss < 16.0 for loss in losses)
    trained = load(config.train.out / "ckpt.pt")
    assert torch.allclose(
        trained.model["embed.weight"], base.state_dict()["embed.weight"], atol=1e-5
    )


def test_an_sft_journal_bpb_divides_by_supervised_bytes(tmp_path: Path) -> None:
    """The loss is per assistant token; the BPB must use assistant bytes, not stream bytes."""
    config = sft_config(tmp_path, lr=1e-12)
    Trainer(config, steps=1, device="cpu").run()
    evaluated = next(row for row in records(config) if row["kind"] == "eval")
    heldout = SFTBin.from_tokenizer(config.data.heldout, config.data.tokenizer, config.data.dtype)
    supervised = heldout.eval_bytes_per_token(
        batches=config.train.eval_batches,
        batch=config.train.batch,
        seq_len=config.model.seq_len,
    )
    stream = heldout_bytes_per_token(config.data.heldout, config.train.bytes_per_token)
    assert supervised != pytest.approx(stream)
    assert evaluated["bpb"] == round(bpb(evaluated["loss"], supervised), 6)
    assert evaluated["bpb"] != round(bpb(evaluated["loss"], stream), 6)


def test_a_run_with_npz_steering_changes_the_loss_and_completes(tmp_path: Path) -> None:
    """The hook fires (a silent hook fails `counters.check`) and moves the first loss."""
    import dataclasses

    from dormouse_train.config import AntiHallucConfig

    honest = np.tile(np.array([[1.0] + [0.0] * 31], dtype=np.float32), (2, 1))
    hallucinated = np.zeros((2, 32), dtype=np.float32)
    calibration = tmp_path / "calibration.npz"
    np.savez(calibration, honest=honest, hallucinated=hallucinated)

    plain = tiny_config(tmp_path, name="plain", steps=1)
    steered = dataclasses.replace(
        tiny_config(tmp_path, name="steered", steps=1),
        antihalluc=AntiHallucConfig(
            hallucination_steering=True,
            calibration=calibration,
            steering_strength=0.5,
        ),
    )
    Trainer(plain, steps=1, device="cpu").run()
    Trainer(steered, steps=1, device="cpu").run()

    assert load(steered.train.out / "ckpt.pt").step == 1
    assert step_losses(steered)[0] != pytest.approx(step_losses(plain)[0], abs=1e-7)


def test_a_fresh_run_refuses_to_overwrite_a_checkpoint(tmp_path: Path) -> None:
    """Pointing a benchmark at a live run directory must not replace its weights."""
    config = tiny_config(tmp_path, name="live")
    out = Path(config.train.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "ckpt.pt").write_bytes(b"not a checkpoint")
    with pytest.raises(LoudError, match="already exists and this is a fresh run"):
        Trainer(config, resume=False).run()


def test_a_resume_may_not_change_the_seed(tmp_path: Path) -> None:
    """The windows come from `default_rng([seed, step])`, so a new seed is a new run.

    Before this guard the resume was accepted and the run continued from checkpoint C on
    data it had never seen, which is how a long run silently becomes a different one.
    """
    config = tiny_config(tmp_path)
    Trainer(config, steps=2, device="cpu").run()
    other = dataclasses.replace(config.train, seed=99)
    changed = dataclasses.replace(config, train=other)
    with pytest.raises(LoudError, match="resume would mix two configs"):
        Trainer(changed, steps=3, device="cpu", resume=True).run()


def test_a_resume_may_not_switch_the_objective(tmp_path: Path) -> None:
    """Turning the pass loss or the scan on at a resume changes what is optimised."""
    config = tiny_config(tmp_path)
    Trainer(config, steps=2, device="cpu").run()
    other = dataclasses.replace(config.model, loop_loss_weight=0.5)
    changed = dataclasses.replace(config, model=other)
    with pytest.raises(LoudError, match="resume would mix two configs"):
        Trainer(changed, steps=3, device="cpu", resume=True).run()


def test_a_resume_refuses_a_rebuilt_corpus(tmp_path: Path) -> None:
    """A rebuild in place keeps the path and changes every window.

    `default_rng([seed, step])` picks starts from the file length, so the same seed on a longer
    file reads different tokens. Without the stamp the run continues on data it never saw.
    """
    config = tiny_config(tmp_path)
    Trainer(config, steps=2, device="cpu").run()
    before = config.data.train.stat().st_size
    with config.data.train.open("ab") as handle:
        handle.write(b"\x07\x00")
    assert config.data.train.stat().st_size == before + 2
    with pytest.raises(LoudError, match="resume would read a different token stream"):
        Trainer(config, steps=3, device="cpu", resume=True).run()


def test_a_depth_sampled_step_gates_at_the_full_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The gate scores the same depth eval does, not the step's random draw.

    The gate block ran before eval reset `loop_passes`, so a step that drew one pass
    measured the base at one pass while the eval reported the full budget. Two
    different functions under one `gate_every`.
    """
    config = tiny_config(tmp_path, steps=2)
    config = dataclasses.replace(
        config,
        model=dataclasses.replace(
            config.model, loop_passes=2, loop_depth_sampling=True, loop_depth_min=1
        ),
        data=dataclasses.replace(config.data, base_heldout=config.data.heldout),
        train=dataclasses.replace(config.train, gate_every=1),
    )
    depths: list[int] = []

    class RecordingGate(BaseGate):
        """A real gate shape whose measurement records the pass count it saw."""

        def measure(self) -> float:
            return 1.0

        def check(self, step: int, journal: object) -> float:
            depths.append(int(self.model.loop_passes))
            return 1.0

    #: Force every draw to one pass: the buggy order only shows on a non-maximum draw.
    monkeypatch.setattr(torch, "randint", lambda *args, **kwargs: torch.tensor([1]))
    monkeypatch.setattr(trainer, "BaseGate", RecordingGate)
    Trainer(config, steps=2, device="cpu").run()

    assert depths == [2, 2]
