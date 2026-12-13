"""T1 greenfield tests for `train/dist.py`: pure probe helpers + fake collectives only.

No real process group is ever initialised here (CPU CI contract): the fake
below plays one peer rank for the flat SUM, the presence SUM and the MIN flag.
"""

from __future__ import annotations

import itertools
import json

import pytest
import torch
from dormouse_core.errors import LoudError

from dormouse_train.train.dist import (
    PROBE_SIZES,
    DeviceFact,
    GradSync,
    Topology,
    allreduce_bw_gbps,
    bw_verdict,
    check_homogeneous,
    device_inventory,
    init_group,
    latency_verdict,
    peer_access,
    probe_allreduce_bw,
    probe_pingpong,
    probe_topology,
    refuse_graph_distributed,
    resolve_topology,
)

FULL_ENV = {"WORLD_SIZE": "2", "RANK": "1", "LOCAL_RANK": "1"}


class FakeCollective:
    """One peer rank: SUM adds its flat (and presence) values, MIN applies its ok flag."""

    def __init__(
        self,
        peer_flat: torch.Tensor | None = None,
        peer_present: torch.Tensor | None = None,
        peer_ok: bool = True,
    ) -> None:
        self.peer_flat = peer_flat
        self.peer_present = peer_present
        self.peer_ok = peer_ok
        self.calls: list[str] = []

    def __call__(self, tensor: torch.Tensor, op: str) -> None:
        self.calls.append(op)
        if op == "MIN":
            if not self.peer_ok:
                tensor.zero_()
        elif (
            op == "SUM"
            and self.peer_present is not None
            and tensor.numel() == self.peer_present.numel()
        ):
            tensor.add_(self.peer_present)
        elif op == "SUM" and self.peer_flat is not None:
            tensor.add_(self.peer_flat.to(tensor.dtype))


def _param(data: list[float], *, dtype: torch.dtype = torch.float32) -> torch.nn.Parameter:
    p = torch.nn.Parameter(torch.tensor(data, dtype=dtype))
    return p


def _sync(params: list[torch.nn.Parameter], fake: FakeCollective) -> GradSync:
    return GradSync(params, enabled=True, world=2, device=torch.device("cpu"), all_reduce=fake)


# --- P0 resolve ---------------------------------------------------------------


def test_resolve_no_env_is_singleton() -> None:
    topo = resolve_topology({})
    assert (topo.world_size, topo.rank, topo.local_rank) == (1, 0, 0)
    assert topo.backend == "none" and topo.device == torch.device("cpu") and topo.device_key == ""


def test_resolve_torchrun_env_parsed() -> None:
    topo = resolve_topology(FULL_ENV)
    assert (topo.world_size, topo.rank, topo.local_rank) == (2, 1, 1)
    assert topo.backend == "nccl" and topo.device == torch.device("cuda:1")
    solo = resolve_topology({"WORLD_SIZE": "1", "RANK": "0", "LOCAL_RANK": "0"})
    assert solo.backend == "none" and solo.device == torch.device("cuda:0")


@pytest.mark.parametrize("missing", ["WORLD_SIZE", "RANK", "LOCAL_RANK"])
def test_resolve_partial_env_refuses(missing: str) -> None:
    env = {k: v for k, v in FULL_ENV.items() if k != missing}
    with pytest.raises(LoudError, match="partial torchrun env"):
        resolve_topology(env)


def test_resolve_non_integer_refuses() -> None:
    with pytest.raises(LoudError, match="non-integer"):
        resolve_topology({**FULL_ENV, "WORLD_SIZE": "two"})


@pytest.mark.parametrize(
    "env",
    [
        {**FULL_ENV, "RANK": "2"},
        {**FULL_ENV, "RANK": "-1"},
        {**FULL_ENV, "LOCAL_RANK": "2"},
    ],
)
def test_resolve_out_of_range_refuses(env: dict[str, str]) -> None:
    with pytest.raises(LoudError, match="outside world"):
        resolve_topology(env)


def test_resolve_shared_bypass_refuses_at_world2_only() -> None:
    with pytest.raises(LoudError, match="ALLOW_SHARED"):
        resolve_topology({**FULL_ENV, "DORMOUSE_ALLOW_SHARED": "1"})
    solo = resolve_topology(
        {"WORLD_SIZE": "1", "RANK": "0", "LOCAL_RANK": "0", "DORMOUSE_ALLOW_SHARED": "1"}
    )
    assert solo.world_size == 1 and solo.backend == "none"


# --- P1 facts / verdicts / probe sizing ---------------------------------------


def test_check_homogeneous_mixed_refuses_uniform_passes() -> None:
    a = DeviceFact(0, "RTX 5070 Ti", "u0", 16 << 30)
    mixed = DeviceFact(1, "RTX 5060 Ti", "u1", 8 << 30)
    same = DeviceFact(1, "RTX 5070 Ti", "u1", 16 << 30)
    with pytest.raises(LoudError, match="heterogeneous"):
        check_homogeneous([a, mixed])
    check_homogeneous([a, same])
    check_homogeneous([])


def test_device_inventory_empty_count() -> None:
    assert device_inventory(0) == []


def test_bw_formula_and_verdict_thresholds() -> None:
    # 2(N-1)/N * size / time: N=2 halves, N=4 is 1.5x.
    assert allreduce_bw_gbps(10**8, 0.004, 2) == pytest.approx(25.0)
    assert allreduce_bw_gbps(10**8, 0.004, 4) == pytest.approx(37.5)
    assert allreduce_bw_gbps(10**8, 0.0, 2) == 0.0 and allreduce_bw_gbps(10**8, 1.0, 1) == 0.0
    assert bw_verdict(24.9) == "refuse" and bw_verdict(25.0) == "warn"
    assert bw_verdict(99.9) == "warn" and bw_verdict(100.0) == "ok"


def test_latency_verdict_thresholds() -> None:
    assert latency_verdict(20.0) == "ok" and latency_verdict(20.1) == "warn"
    assert latency_verdict(100.0) == "warn" and latency_verdict(100.1) == "refuse"


def test_probe_sizes_strictly_increasing() -> None:
    assert all(s > 0 for s in PROBE_SIZES)
    assert all(b > a for a, b in itertools.pairwise(PROBE_SIZES))


def test_p4_probes_skip_cleanly_uninitialized() -> None:
    topo = Topology(2, 0, 0, torch.device("cuda:0"), "nccl")
    assert probe_allreduce_bw(topo) == {} and probe_pingpong(topo) == {}


def test_refuse_graph_distributed() -> None:
    with pytest.raises(LoudError, match="captured replay"):
        refuse_graph_distributed(2, cuda_graph=True)
    refuse_graph_distributed(1, cuda_graph=True)
    refuse_graph_distributed(2, cuda_graph=False)


def test_peer_access_and_init_world1_are_noops() -> None:
    peer_access(1)
    init_group(resolve_topology({}))
    probed = probe_topology(resolve_topology({}))
    assert probed.device_key.endswith(".0") and "devices" not in probed.probe
    import torch.distributed as dist

    assert not dist.is_initialized()


def test_topology_as_dict_is_json_serializable() -> None:
    topo = Topology(
        2, 1, 1, torch.device("cuda:1"), "nccl", "u1", {"devices": [{"name": "RTX 5070 Ti"}]}
    )
    payload = json.loads(json.dumps(topo.as_dict()))
    assert payload["world_size"] == 2 and payload["backend"] == "nccl"
    assert payload["device"] == "cuda:1" and payload["devices"][0]["name"] == "RTX 5070 Ti"


# --- GradSync with fake collectives -------------------------------------------


def test_grad_sync_mean_with_fake_collective_exact() -> None:
    vec = _param([1.0, 3.0])
    vec.grad = torch.tensor([1.0, 3.0])
    scale = torch.nn.Parameter(torch.zeros(2, 2))  # scale-shaped (2D) param
    scale.grad = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    bf16 = _param([2.0], dtype=torch.bfloat16)
    bf16.grad = torch.tensor([2.0], dtype=torch.bfloat16)
    peer_flat = torch.tensor([3.0, 5.0, 1.0, 2.0, 3.0, 4.0, 6.0])
    fake = FakeCollective(peer_flat=peer_flat, peer_present=torch.tensor([1.0, 1.0, 1.0]))
    sync = _sync([vec, scale, bf16], fake)
    sync.sync_()
    assert torch.equal(vec.grad, torch.tensor([2.0, 4.0]))
    assert torch.equal(scale.grad, torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
    assert bf16.grad.dtype == torch.bfloat16 and float(bf16.grad[0]) == 4.0
    assert fake.calls == ["SUM", "SUM"]  # presence, then flat


def test_grad_sync_none_grad_uniform_stays_none() -> None:
    used = _param([2.0, 2.0])
    used.grad = torch.tensor([2.0, 2.0])
    idle = _param([9.0])
    fake = FakeCollective(
        peer_flat=torch.tensor([4.0, 0.0, 0.0]), peer_present=torch.tensor([1.0, 0.0])
    )
    _sync([used, idle], fake).sync_()
    assert used.grad.tolist() == [3.0, 1.0] and idle.grad is None


def test_grad_sync_presence_asymmetry_refuses() -> None:
    a, b = _param([1.0]), _param([1.0])
    a.grad, b.grad = torch.ones(1), torch.ones(1)
    fake = FakeCollective(peer_present=torch.tensor([1.0, 0.0]))  # peer lacks b's grad
    with pytest.raises(LoudError, match="presence differs"):
        _sync([a, b], fake).sync_()


def test_noop_world1_untouched_and_no_buffer() -> None:
    def explode(_t: torch.Tensor, _op: str) -> None:
        raise AssertionError("collective called at world=1 disabled")

    p, q = _param([1.0, -1.0]), _param([5.0])
    p.grad = torch.tensor([1.0, -1.0])
    sync = GradSync([p, q], enabled=False, world=1, device=torch.device("cpu"), all_reduce=explode)
    assert sync.flat.numel() == 0
    sync.sync_()
    assert torch.equal(p.grad, torch.tensor([1.0, -1.0])) and q.grad is None
    ok = torch.tensor(True)
    assert sync.sync_min_flag(ok) is ok


def test_enabled_world1_identity_mean() -> None:
    p = _param([1.0, 3.0])
    p.grad = torch.tensor([1.0, 3.0])
    fake = FakeCollective(peer_present=torch.tensor([0.0]))  # no peer at world=1
    GradSync([p], enabled=True, world=1, device=torch.device("cpu"), all_reduce=fake).sync_()
    assert torch.equal(p.grad, torch.tensor([1.0, 3.0]))


def test_sync_min_flag_inf_nan_and_peer_bad() -> None:
    def local_ok(grads: list[torch.Tensor], loss: torch.Tensor) -> torch.Tensor:
        oks = [torch.isfinite(g).all() for g in grads] + [torch.isfinite(loss).all()]
        out = oks[0]
        for o in oks[1:]:
            out = out & o
        return out

    good = _param([1.0])
    good.grad = torch.tensor([1.0])
    bad = _param([1.0])
    bad.grad = torch.tensor([float("inf")])
    nanp = _param([1.0])
    nanp.grad = torch.tensor([float("nan")])
    for grads, loss_val in [([good], 1.0), ([bad], 1.0), ([nanp], 1.0), ([good], float("inf"))]:
        ok = local_ok([g.grad for g in grads], torch.tensor(loss_val))
        peer_ok = grads[0] is good and loss_val == 1.0
        sync = _sync(list(grads), FakeCollective(peer_ok=peer_ok))
        expected = bool(ok) and peer_ok
        assert bool(sync.sync_min_flag(ok)) is expected


def test_replica_checksum_detects_drift() -> None:
    def build(values: list[float]) -> GradSync:
        p = _param(values)
        p.grad = torch.tensor(values)
        q = _param([7.0])  # grad None everywhere: skipped by the checksum
        return GradSync([p, q], enabled=False, world=1, device=torch.device("cpu"))

    assert float(build([1.0, 2.0]).replica_checksum()) == 3.0
    assert float(build([1.0, 2.0]).replica_checksum()) == float(
        build([1.0, 2.0]).replica_checksum()
    )
    assert float(build([1.0, 3.0]).replica_checksum()) != 3.0


# --- A1/A2 microfix (re-debug A): world=1 short-circuits before any check ----


def test_probe_topology_world1_cuda_noop_on_mixed_host() -> None:
    # Method: direct Topology(cuda:0) per existing patterns (no PG init, no CUDA
    # call on the world=1 path); on this mixed host (5060 Ti + 5070 Ti) the old
    # code raised heterogeneous before the world>1 guard.
    import torch.distributed as dist

    probed = probe_topology(Topology(1, 0, 0, torch.device("cuda:0"), "none"))
    assert probed.world_size == 1 and probed.backend == "none"
    assert probed.device == torch.device("cuda:0")
    assert probed.device_key.endswith(".0") and "devices" not in probed.probe
    solo = probe_topology(resolve_topology({"WORLD_SIZE": "1", "RANK": "0", "LOCAL_RANK": "0"}))
    assert solo.world_size == 1 and solo.backend == "none" and solo.device_key.endswith(".0")
    assert not dist.is_initialized()


def test_gradsync_world1_enabled_no_collective_identity() -> None:
    def explode(_t: torch.Tensor, _op: str) -> None:
        raise AssertionError("collective called at world=1 enabled")

    p, q = _param([1.0, 3.0]), _param([5.0])
    p.grad = torch.tensor([1.0, 3.0])
    sync = GradSync([p, q], enabled=True, world=1, device=torch.device("cpu"), all_reduce=explode)
    sync.sync_()
    assert torch.equal(p.grad, torch.tensor([1.0, 3.0])) and q.grad is None
    ok = torch.tensor(True)
    assert sync.sync_min_flag(ok) is ok
    assert float(sync.replica_checksum()) == 4.0
    # Real-default backend (no fake): must also be identity, never touching PG.
    real = GradSync([p], enabled=True, world=1, device=torch.device("cpu"))
    real.sync_()
    assert torch.equal(p.grad, torch.tensor([1.0, 3.0]))
    assert real.sync_min_flag(ok) is ok
