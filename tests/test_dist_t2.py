"""T2: the distributed arm of the step, rank0-only writes, per-card gpulock.

Fake collectives only (CPU CI contract): no process group is ever initialised
here. The rank tests drive the real `Trainer` loop on CPU with a mocked launch
shape, so the write routing is the production code and the collective is the
only fake.
"""

from __future__ import annotations

import dataclasses
import math
import statistics
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from dormouse_core.errors import LoudError

from dormouse_train.config import Config, DataConfig, ModelConfig, TrainConfig
from dormouse_train.model.model import DormouseModel
from dormouse_train.train import gpulock
from dormouse_train.train import trainer as trainer_module
from dormouse_train.train.dist import GradSync, Topology
from dormouse_train.train.step import train_step
from dormouse_train.train.trainer import Trainer

MODEL = ModelConfig(
    layers=2,
    d_model=32,
    n_heads=4,
    n_kv_heads=2,
    head_dim=8,
    d_ffn=64,
    vocab=256,
    seq_len=16,
    attn_pattern=("gqa",),
)


class Peer:
    """One peer rank for the flat SUM, the presence SUM and the MIN flag."""

    def __init__(
        self,
        flat: torch.Tensor | None = None,
        present: torch.Tensor | None = None,
        ok: bool = True,
    ) -> None:
        self.flat, self.present, self.ok = flat, present, ok
        self.calls: list[str] = []
        self.sums = 0

    def __call__(self, tensor: torch.Tensor, op: str) -> None:
        self.calls.append(op)
        if op == "MIN":
            if not self.ok:
                tensor.zero_()
            return
        #: `GradSync.sync_` sends presence first, then the flat grads.
        self.sums += 1
        if self.sums == 1:
            assert self.present is not None
            tensor.add_(self.present)
        elif self.flat is not None:
            tensor.add_(self.flat.to(tensor.dtype))


def _model() -> DormouseModel:
    torch.manual_seed(5)
    return DormouseModel(MODEL, grad_checkpoint=False)


def _batch() -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(11)
    x = torch.randint(0, MODEL.vocab, (1, MODEL.seq_len), generator=generator)
    y = torch.randint(0, MODEL.vocab, (1, MODEL.seq_len), generator=generator)
    return x, y


def _sync(model: DormouseModel, peer: Peer) -> GradSync:
    if peer.present is None:
        peer.present = torch.ones(
            sum(1 for p in model.parameters() if p.requires_grad), dtype=torch.int64
        )
    return GradSync(
        list(model.parameters()),
        enabled=True,
        world=2,
        device=torch.device("cpu"),
        all_reduce=peer,
    )


def _step(
    model: DormouseModel,
    *,
    dist: GradSync | None = None,
    sync_checks: bool = False,
) -> Any:
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0)  # grads survive the step
    x, y = _batch()
    return train_step(model, optimizer, x, y, clip=math.inf, dist=dist, sync_checks=sync_checks)


# --- world=1 equivalence -------------------------------------------------------


def test_world1_step_is_bit_identical_with_a_disabled_gradsync() -> None:
    """The trainer passes dist=None at world=1; a disabled GradSync must not move it."""
    plain = _model()
    synced = _model()
    synced.load_state_dict(plain.state_dict())
    disabled = GradSync(
        list(synced.parameters()), enabled=False, world=1, device=torch.device("cpu")
    )
    a = _step(plain)
    b = _step(synced, dist=disabled)
    assert torch.equal(a.loss, b.loss)
    assert torch.equal(a.grad_norm, b.grad_norm)
    assert torch.equal(a.bad_steps, b.bad_steps)
    for pa, pb in zip(plain.parameters(), synced.parameters(), strict=True):
        assert (pa.grad is None) == (pb.grad is None)
        if pa.grad is not None:
            assert torch.equal(pa.grad, pb.grad)
        assert torch.equal(pa.detach(), pb.detach())


# --- bf16 communication precision --------------------------------------------


class FlatPeer:
    """Adds a fixed peer flat; presence is int64 and gets one vote per rank."""

    def __init__(self, flat: torch.Tensor) -> None:
        self.flat = flat

    def __call__(self, tensor: torch.Tensor, op: str) -> None:
        if op == "MIN":
            return
        if tensor.dtype == torch.int64:
            tensor.add_(1)
        else:
            tensor.add_(self.flat.to(tensor.dtype))


def test_bf16_flat_sync_precision_against_fp64_reference() -> None:
    """Two ranks, random grads: the bf16 mean stays within two bf16 ulps of fp64."""
    torch.manual_seed(0)
    n = 4096
    local = torch.randn(n) * 10.0
    peer = torch.randn(n) * 10.0
    abs_err, rel_err, scale_max = _bf16_mean_error(local, peer)
    print(f"fp32 inputs: max abs err {abs_err:.6g}, max rel err vs operand scale {rel_err:.6g}")
    #: fp32 inputs pay two cast roundings plus the sum rounding: 2 bf16 ulp worst case.
    assert rel_err <= 2**-7
    assert abs_err <= 2**-7 * scale_max
    #: Production grads are already bf16, so only the sum rounds: one bf16 ulp.
    local_bf = local.to(torch.bfloat16).float()
    peer_bf = peer.to(torch.bfloat16).float()
    abs_err, rel_err, scale_max = _bf16_mean_error(local_bf, peer_bf)
    print(f"bf16 inputs: max abs err {abs_err:.6g}, max rel err vs operand scale {rel_err:.6g}")
    assert rel_err <= 2**-8
    assert abs_err <= 2**-8 * scale_max


def _bf16_mean_error(local: torch.Tensor, peer: torch.Tensor) -> tuple[float, float, float]:
    parameter = torch.nn.Parameter(torch.zeros(local.numel()))
    parameter.grad = local.clone()
    sync = GradSync(
        [parameter],
        enabled=True,
        world=2,
        device=torch.device("cpu"),
        all_reduce=FlatPeer(peer),
    )
    sync.sync_()
    reference = (local.double() + peer.double()) / 2.0
    got = parameter.grad.double()
    #: Relative to the magnitudes that were summed, not to the mean: the mean of
    #: two cancelling values is near zero and its relative error is unbounded.
    scale = (local.double().abs() + peer.double().abs()) / 2.0
    return (
        (got - reference).abs().max().item(),
        ((got - reference).abs() / scale).max().item(),
        scale.max().item(),
    )


# --- 200 steps: fp32 buffer vs bf16 buffer -------------------------------------


class MirrorPeer:
    """The peer holds the same flat: SUM doubles and the mean halves back to identity."""

    def __call__(self, tensor: torch.Tensor, op: str) -> None:
        if op == "MIN":
            return
        if tensor.dtype == torch.int64:
            tensor.add_(1)
        else:
            tensor.mul_(2.0)


class Fp32Sync:
    """The pre-change fp32 flat sync, kept test-local as the comparison arm."""

    enabled = True
    world = 2

    def __init__(self, params: Any) -> None:
        self.params = [p for p in params if p.requires_grad]
        self.flat = torch.zeros(sum(p.numel() for p in self.params), dtype=torch.float32)

    def sync_(self) -> None:
        offset = 0
        for p in self.params:
            n = p.numel()
            if p.grad is not None:
                self.flat[offset : offset + n].copy_(p.grad.reshape(-1))
            offset += n
        offset = 0
        for p in self.params:
            n = p.numel()
            if p.grad is not None:
                p.grad.copy_(self.flat[offset : offset + n].view_as(p.grad))
            offset += n

    def sync_min_flag(self, local_ok: torch.Tensor) -> torch.Tensor:
        return local_ok


def _run_200(sync_factory: Any) -> list[float]:
    model = _model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    sync = sync_factory(model)
    generator = torch.Generator().manual_seed(23)
    losses: list[float] = []
    for _ in range(200):
        x = torch.randint(0, MODEL.vocab, (1, MODEL.seq_len), generator=generator)
        y = torch.randint(0, MODEL.vocab, (1, MODEL.seq_len), generator=generator)
        result = train_step(model, optimizer, x, y, clip=1.0, dist=sync)
        losses.append(float(result.loss))
    return losses


def test_200_steps_fp32_vs_bf16_buffer_loss_delta() -> None:
    """200 identical-seed steps: the bf16 buffer moves the loss by far less than 0.02."""
    fp32 = _run_200(lambda model: Fp32Sync(model.parameters()))
    bf16 = _run_200(
        lambda model: GradSync(
            list(model.parameters()),
            enabled=True,
            world=2,
            device=torch.device("cpu"),
            all_reduce=MirrorPeer(),
        )
    )
    last10_fp32, last10_bf16 = statistics.mean(fp32[-10:]), statistics.mean(bf16[-10:])
    delta = abs(last10_fp32 - last10_bf16)
    print(f"200 steps: fp32 last-10 {last10_fp32:.6f}, bf16 {last10_bf16:.6f}, delta {delta:.6f}")
    assert delta <= 0.02


# --- MIN mask and presence across fake ranks ----------------------------------


def test_world2_grads_are_the_hand_mean_of_the_ranks() -> None:
    model = _model()
    _step(model)  # world=1 run: the local grads the peer will mirror
    local = torch.cat(
        [p.grad.reshape(-1).clone() for p in model.parameters() if p.grad is not None]
    )
    peer = Peer(
        flat=3.0 * local,
        present=torch.ones(
            sum(1 for p in model.parameters() if p.requires_grad), dtype=torch.int64
        ),
    )
    result = _step(model, dist=_sync(model, peer))
    assert int(result.bad_steps) == 0
    #: Mirror the communication dtype exactly: bf16 cast, bf16 sum, bf16 mean.
    expected_all = ((local.to(torch.bfloat16) + (3.0 * local).to(torch.bfloat16)) / 2.0).float()
    offset = 0
    for parameter in model.parameters():
        if parameter.grad is None:
            continue
        n = parameter.numel()
        assert torch.equal(parameter.grad.reshape(-1), expected_all[offset : offset + n])
        offset += n


def test_peer_bad_verdict_zeroes_the_step_on_every_rank() -> None:
    """MIN is the rank-uniform decision: one bad rank zeroes everybody's step."""
    model = _model()
    result = _step(model, dist=_sync(model, Peer(ok=False)))
    assert int(result.bad_steps) == 1
    for parameter in model.parameters():
        if parameter.grad is not None:
            assert torch.equal(parameter.grad, torch.zeros_like(parameter.grad))


def test_both_ranks_ok_keeps_the_step() -> None:
    model = _model()
    result = _step(model, dist=_sync(model, Peer(ok=True)))
    assert int(result.bad_steps) == 0
    assert any(parameter.grad is not None for parameter in model.parameters())


def test_non_finite_loss_is_min_reduced_through_the_step() -> None:
    model = _model()
    original = model.loss
    model.loss = lambda *a, **k: original(*a, **k) * float("nan")
    try:
        result = _step(model, dist=_sync(model, Peer(ok=True)))
    finally:
        model.loss = original
    assert int(result.bad_steps) == 1
    for parameter in model.parameters():
        if parameter.grad is not None:
            assert torch.equal(parameter.grad, torch.zeros_like(parameter.grad))


def test_presence_asymmetry_refuses_through_the_step() -> None:
    model = _model()
    present = torch.ones(sum(1 for p in model.parameters() if p.requires_grad), dtype=torch.int64)
    present[0] = 0  # the peer lacks one grad this rank has
    with pytest.raises(LoudError, match="presence differs"):
        _step(model, dist=_sync(model, Peer(present=present)))


def test_sync_checks_refused_when_synced() -> None:
    """The bench's host-read arm must never run distributed; refuse before any collective."""
    model = _model()
    peer = Peer()
    with pytest.raises(LoudError, match="sync_checks"):
        _step(model, dist=_sync(model, peer), sync_checks=True)
    assert peer.calls == []


# --- graph refusal ------------------------------------------------------------


def test_graph_refuses_distributed_before_capture() -> None:
    from dormouse_train.train.graph import _refuse

    model = _model()
    _refuse(model)  # a plain model passes every other arm
    with pytest.raises(LoudError, match="captured replay"):
        _refuse(model, distributed=True)


# --- per-card gpulock ---------------------------------------------------------


@pytest.fixture()
def claim_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "holder"
    monkeypatch.setattr(gpulock, "CLAIM", path)
    monkeypatch.delenv("DORMOUSE_ALLOW_SHARED", raising=False)
    yield path
    gpulock.release()


def test_per_device_claim_files_are_separate(claim_path: Path) -> None:
    gpulock.claim("runs/a", device_key="u0")
    assert (claim_path.parent / "holder.u0").exists()
    gpulock.claim("runs/a", device_key="u0")  # already ours: silent
    with pytest.raises(LoudError, match="already holds"):
        gpulock.claim("runs/a", device_key="u1")  # one process owns one card
    gpulock.release()
    gpulock.claim("runs/a", device_key="u1")
    assert (claim_path.parent / "holder.u1").exists()


def test_no_key_keeps_the_base_file(claim_path: Path) -> None:
    """World=1, tests and tools pass no key: the file preflight reads is unchanged."""
    gpulock.claim("runs/x")
    assert claim_path.exists()
    assert not list(claim_path.parent.glob("holder.*"))


# --- rank0-only journal and checkpoint writes ---------------------------------


def tiny_config(tmp_path: Path, *, name: str = "run") -> Config:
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
        ),
        train=TrainConfig(
            tokens=8 * 2 * MODEL.seq_len,
            batch=2,
            lr=1e-3,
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
            optimizer="adamw",
        ),
    )


class _FakeGradSync:
    """Only the write routing is under test; the collective is a no-op."""

    def __init__(self, _params: Sequence[torch.nn.Parameter], *, world: int, **_k: Any) -> None:
        self.enabled = True
        self.world = world

    def sync_(self) -> None:
        pass

    def sync_min_flag(self, local_ok: torch.Tensor) -> torch.Tensor:
        return local_ok


def _fake_launch(monkeypatch: pytest.MonkeyPatch, rank: int) -> Topology:
    topology = Topology(2, rank, rank, torch.device("cpu"), "none", device_key=f"test-{rank}")
    monkeypatch.setattr(trainer_module, "resolve_topology", lambda: topology)
    monkeypatch.setattr(trainer_module, "probe_topology", lambda topo: topo)
    monkeypatch.setattr(trainer_module, "GradSync", _FakeGradSync)
    return topology


def test_rank1_never_writes_the_canonical_journal_or_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = tiny_config(tmp_path)
    _fake_launch(monkeypatch, 0)
    Trainer(config, steps=2).run()
    journal = config.train.out / "run.jsonl"
    checkpoint = config.train.out / "ckpt.pt"
    journal_before = journal.read_bytes()
    checkpoint_before = checkpoint.stat().st_mtime_ns

    monkeypatch.undo()
    _fake_launch(monkeypatch, 1)
    Trainer(config, steps=4, resume=True, allow_code_drift=True).run()

    assert journal.read_bytes() == journal_before  # no resume marker, no step records
    assert checkpoint.stat().st_mtime_ns == checkpoint_before  # no second writer
    assert not (config.train.out / ".rank1.jsonl").exists()  # the dummy path stayed empty


def test_rank0_still_writes_journal_and_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = tiny_config(tmp_path)
    _fake_launch(monkeypatch, 0)
    Trainer(config, steps=2).run()
    assert (config.train.out / "run.jsonl").exists()
    assert (config.train.out / "ckpt.pt").exists()


def test_trainer_refuses_cuda_graph_at_world2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = tiny_config(tmp_path)
    config = dataclasses.replace(config, train=dataclasses.replace(config.train, cuda_graph=True))
    _fake_launch(monkeypatch, 0)
    with pytest.raises(LoudError, match="captured replay"):
        Trainer(config, steps=1).run()
    assert not (config.train.out / "run.jsonl").exists()
