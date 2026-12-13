"""Topology probe (P0-P4) and manual flat grad sync for multi-rank launches (WAVE2-DDP T1).

World=1 is a no-op by construction: no torchrun env resolves to a singleton topology,
`probe_topology` never calls `init_process_group`, and `GradSync(enabled=False)`
allocates no flat buffer and injects no collectives.

Sync order at world>1 (flag first, cap after sync; consumed by T2, not wired here):
the caller computes `local_ok` = all-finite(loss, grads) BEFORE scrub and BEFORE
`param_clip` (the flag captures inf/NaN evidence the scrub destroys), `nan_to_num_`
scrubs, `sync_()` averages, `param_clip()` runs post-sync, then `sync_min_flag()`
MIN-reduces: inf/NaN on ANY rank zeroes the whole step everywhere. No per-parameter
cap rescue at world>1 (bad rank contributes zeros, step zeroed), so single-rank
seeded-cap rescue diverges from world>1 on inf steps, by decision.

Stochastic-rounding seeding is NOT handled here: only the fused 8-bit Adam arm is
`(k, salt)`-seeded; bitsandbytes/batched arms draw rank-locally (uniformity UNKNOWN).
T3 must refuse unproven arms at world>1; T1 seeds no optimizer RNG.

Dtype: the flat buffer is bf16, the dtype the production launch's grads already have
(bf16 shadow), so a bf16 grad round-trips exactly and NCCL sums in the input dtype --
the same bf16 allreduce torch DDP performs for bf16 parameters. An fp32 grad is
rounded to bf16 once before the sum and the mean is divided in bf16: the standard
gradient-compression trade, not exact for fp32 masters. Presence counts and the
finite flag are int64 (exact in any world); the replica checksum accumulates in an
fp64 scalar, because the 1e-4 replica gate would be masked by bf16/fp32 summation.
"""

from __future__ import annotations

import os
import socket
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import timedelta
from typing import Any

import torch
import torch.distributed as dist
from dormouse_core.errors import LoudError

__all__ = [
    "PROBE_SIZES",
    "DeviceFact",
    "GradSync",
    "Topology",
    "allreduce_bw_gbps",
    "bw_verdict",
    "check_homogeneous",
    "device_inventory",
    "init_group",
    "latency_verdict",
    "peer_access",
    "probe_allreduce_bw",
    "probe_pingpong",
    "probe_topology",
    "refuse_graph_distributed",
    "resolve_topology",
]

#: Three classes: probed device facts, the resolved launch shape, the sync engine.
__concepts__ = ("DeviceFact", "Topology", "GradSync")

PROBE_SIZES: tuple[int, ...] = (1 << 20, 16 << 20, 256 << 20)  # bf16 elements per P4 probe
_BW_REFUSE_GBPS = 25.0
_BW_WARN_GBPS = 100.0
_LATENCY_WARN_US = 20.0
_LATENCY_REFUSE_US = 100.0
_INIT_TIMEOUT = timedelta(minutes=5)
#: Communication dtype: model grads are bf16 in the production launch.
_COMM_DTYPE = torch.bfloat16


@dataclass(frozen=True)
class DeviceFact:
    """One probed GPU (P1). `uuid` is "" when the driver does not expose it."""

    index: int
    name: str
    uuid: str = ""
    memory_bytes: int = 0


@dataclass(frozen=True)
class Topology:
    """Resolved launch shape; `probe` holds JSON-able P1/P4 facts for the T5 journal."""

    world_size: int
    rank: int
    local_rank: int
    device: torch.device
    backend: str  # "nccl" | "none"
    device_key: str = ""
    probe: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            **self.probe,
            "world_size": self.world_size,
            "rank": self.rank,
            "local_rank": self.local_rank,
            "device": str(self.device),
            "backend": self.backend,
            "device_key": self.device_key,
        }


def resolve_topology(env: Mapping[str, str] | None = None) -> Topology:
    """P0: parse the torchrun env. No torchrun keys at all means singleton world=1."""
    source = os.environ if env is None else env
    keys = ("WORLD_SIZE", "RANK", "LOCAL_RANK")
    if not any(k in source for k in keys):
        return Topology(1, 0, 0, torch.device("cpu"), "none")  # device fixed by trainer
    missing = [k for k in keys if k not in source]
    if missing:
        raise LoudError(
            f"partial torchrun env: missing {missing}",
            "launch via torchrun or clear all three keys",
        )
    try:
        world, rank, local = (int(source[k]) for k in keys)
    except ValueError as e:
        raise LoudError(
            "non-integer torchrun env", "set WORLD_SIZE/RANK/LOCAL_RANK to integers"
        ) from e
    if not 0 <= rank < world:
        raise LoudError(f"rank {rank} outside world {world}", "check the torchrun launch")
    if not 0 <= local < world:
        raise LoudError(f"local_rank {local} outside world {world}", "check the torchrun launch")
    if world > 1 and source.get("DORMOUSE_ALLOW_SHARED") == "1":
        raise LoudError(
            "DORMOUSE_ALLOW_SHARED=1 at world>1", "per-device gpulock owns the bypass (T4)"
        )
    backend = "nccl" if world > 1 else "none"
    return Topology(world, rank, local, torch.device(f"cuda:{local}"), backend)


def device_inventory(count: int) -> list[DeviceFact]:
    """P1: one fact per visible device. Empty when CUDA is unavailable."""
    if count <= 0 or not torch.cuda.is_available():
        return []
    facts: list[DeviceFact] = []
    for i in range(count):
        try:
            props = torch.cuda.get_device_properties(i)
        except (AssertionError, RuntimeError):
            continue
        uuid = getattr(props, "uuid", "") or ""
        facts.append(DeviceFact(i, str(props.name), str(uuid), int(props.total_memory)))
    return facts


def check_homogeneous(facts: Sequence[DeviceFact]) -> None:
    """P1 verdict: mixed device classes (name or memory) refuse the launch."""
    classes = {(f.name, f.memory_bytes) for f in facts}
    if len(classes) > 1:
        raise LoudError(
            f"heterogeneous devices: {sorted(classes)}", "launch on identical cards only"
        )


def peer_access(world: int) -> None:
    """P2: ring successors must reach each other over P2P. No-op at world=1 or no CUDA."""
    if world <= 1 or not torch.cuda.is_available():
        return
    for i in range(world):
        if not torch.cuda.can_device_access_peer(i, (i + 1) % world):
            raise LoudError(
                f"device {i} cannot access peer {(i + 1) % world}", "check NVLink/topology flags"
            )


def init_group(topo: Topology) -> None:
    """P3: initialise the process group. World=1 (or already initialised) is a no-op."""
    if topo.world_size <= 1 or dist.is_initialized():
        return
    if torch.cuda.is_available():
        torch.cuda.set_device(topo.local_rank)
    try:
        dist.init_process_group(topo.backend, timeout=_INIT_TIMEOUT)
    except Exception as e:
        raise LoudError(
            f"init_process_group({topo.backend!r}) failed: {e}",
            "world>1 needs MASTER_ADDR/MASTER_PORT (torchrun provides them)",
        ) from e


def allreduce_bw_gbps(size_bytes: int, seconds: float, world: int) -> float:
    """Bus-bandwidth formula for a ring allreduce: 2(N-1)/N * size / time."""
    if seconds <= 0.0 or world <= 1:
        return 0.0
    return 2.0 * (world - 1) / world * size_bytes / seconds / 1e9


def bw_verdict(gbps: float) -> str:
    """P4 verdict (DESIGN thresholds until T8 measures): refuse <25, warn <100 GB/s."""
    if gbps < _BW_REFUSE_GBPS:
        return "refuse"
    return "warn" if gbps < _BW_WARN_GBPS else "ok"


def latency_verdict(microseconds: float) -> str:
    """P4 verdict (DESIGN thresholds until T8 measures): warn >20, refuse >100 us."""
    if microseconds > _LATENCY_REFUSE_US:
        return "refuse"
    return "warn" if microseconds > _LATENCY_WARN_US else "ok"


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def probe_allreduce_bw(topo: Topology, *, sizes: Sequence[int] = PROBE_SIZES) -> dict[str, float]:
    """P4a: timed fp32 allreduce per size, keys are element counts. Skips cleanly uninitialised."""
    if topo.world_size <= 1 or not dist.is_initialized():
        return {}
    out: dict[str, float] = {}
    for size in sizes:
        buf = torch.zeros(size, dtype=_COMM_DTYPE, device=topo.device)
        dist.all_reduce(buf)
        _sync_device(topo.device)
        start = time.perf_counter()
        for _ in range(3):
            dist.all_reduce(buf)
        _sync_device(topo.device)
        elapsed = (time.perf_counter() - start) / 3
        out[str(size)] = allreduce_bw_gbps(size * buf.element_size(), elapsed, topo.world_size)
    return out


def probe_pingpong(topo: Topology, *, size: int = 1024) -> dict[str, float]:
    """P4b: ring ping-pong latency in us. Skips cleanly uninitialised."""
    if topo.world_size <= 1 or not dist.is_initialized():
        return {}
    succ, pred = (topo.rank + 1) % topo.world_size, (topo.rank - 1) % topo.world_size
    send_buf = torch.ones(size, dtype=_COMM_DTYPE, device=topo.device)
    recv_buf = torch.empty(size, dtype=_COMM_DTYPE, device=topo.device)

    def exchange() -> None:
        recv = dist.irecv(recv_buf, src=pred)
        send = dist.isend(send_buf, dst=succ)
        assert recv is not None and send is not None
        send.wait()
        recv.wait()

    exchange()
    _sync_device(topo.device)
    start = time.perf_counter()
    for _ in range(10):
        exchange()
    _sync_device(topo.device)
    return {
        "latency_us": (time.perf_counter() - start) / 10 * 1e6,
        "size_bytes": float(size * send_buf.element_size()),
    }


def refuse_graph_distributed(world_size: int, *, cuda_graph: bool) -> None:
    """Pure refusal helper (T3 wires it): collectives cannot live in a captured replay."""
    if cuda_graph and world_size > 1:
        raise LoudError(
            "collectives cannot live inside a captured replay; run eager at world>1",
            "disable cuda_graph or launch single-rank",
        )


def probe_topology(topo: Topology) -> Topology:
    """P0-P4/P6 orchestration. World=1 records P1 facts only and never initialises a group."""
    if topo.world_size <= 1:
        # Singleton NO-OP before homogeneity/peer/PG checks: a mixed host must
        # not refuse a world=1 cuda launch (A1); shape mirrors resolve world=1.
        return replace(topo, device_key=f"{socket.gethostname()}.{topo.local_rank}")
    probe: dict[str, Any] = {}
    facts: list[DeviceFact] = []
    if topo.device.type == "cuda" and torch.cuda.is_available():
        count = torch.cuda.device_count()
        if topo.world_size > 1 and not 0 <= topo.local_rank < count:
            raise LoudError(
                f"LOCAL_RANK {topo.local_rank} outside {count} visible devices",
                "launch without CUDA_VISIBLE_DEVICES remapping or with fewer ranks",
            )
        facts = device_inventory(count)
        check_homogeneous(facts)
        probe["devices"] = [asdict(f) for f in facts]
    key = next((f.uuid for f in facts if f.index == topo.local_rank and f.uuid), "")
    if not key:  # ponytail: hostname fallback until a driver without uuid is observed, upgrade then
        key = f"{socket.gethostname()}.{topo.local_rank}"
    if topo.world_size > 1:
        peer_access(topo.world_size)
        init_group(topo)
        bw = probe_allreduce_bw(topo)
        probe["allreduce_bw_gbps"] = bw
        if bw and bw_verdict(min(bw.values())) == "refuse":
            raise LoudError(
                f"allreduce bus bandwidth {min(bw.values()):.1f} GB/s below refuse floor",
                "inspect the interconnect before launching world>1",
            )
        probe["pingpong"] = probe_pingpong(topo)
    return replace(topo, device_key=key, probe=probe)


def _real_all_reduce(tensor: torch.Tensor, op: str) -> None:
    dist.all_reduce(tensor, op={"SUM": dist.ReduceOp.SUM, "MIN": dist.ReduceOp.MIN}[op])


class GradSync:
    """One flat fp32 buffer; caller owns the flag-first order (module docstring).

    `all_reduce(tensor, op)` is injectable so CPU tests run fake collectives.
    The flat buffer is bf16 (module docstring): grads are cast in and the mean is
    copied back into the EXISTING `.grad` storages (never rebound), so a bf16 grad
    round-trips exactly and an fp32 grad pays one bf16 rounding.
    Presence is asserted symmetric: a parameter must have a grad on every rank
    or on none, else `sync_` refuses rather than letting replicas drift.
    """

    def __init__(
        self,
        params: Sequence[torch.nn.Parameter],
        *,
        enabled: bool,
        world: int,
        device: torch.device,
        all_reduce: Callable[[torch.Tensor, str], None] | None = None,
    ) -> None:
        self.params = [p for p in params if p.requires_grad]
        self.enabled, self.world, self.device = enabled, world, device
        self._ar = all_reduce or _real_all_reduce
        if enabled:
            self.flat = torch.zeros(
                sum(p.numel() for p in self.params), dtype=_COMM_DTYPE, device=device
            )
        else:
            self.flat = torch.empty(0, dtype=_COMM_DTYPE, device=device)

    def sync_(self) -> None:
        """Average grads in place. Assumes the caller's pre-sync scrub already ran."""
        if not self.enabled or self.world <= 1 or not self.params:
            return  # world=1 identity NO-OP regardless of enabled (A2)
        with torch.no_grad():
            present = torch.tensor(
                [p.grad is not None for p in self.params],
                dtype=torch.int64,
                device=self.device,
            )
            summed = present.clone()
            self._ar(summed, "SUM")
            # ponytail: one presence read/step; upgrade = pack into MIN flag in T2
            if not torch.equal(summed, present * self.world):
                raise LoudError(
                    "grad presence differs across ranks",
                    "a trainable parameter needs a grad on every rank or none",
                )
            offset = 0
            for p in self.params:
                n = p.numel()
                target = self.flat[offset : offset + n]
                if p.grad is not None:
                    target.copy_(p.grad.reshape(-1).to(self.flat.dtype))
                else:
                    target.zero_()
                offset += n
            self._ar(self.flat, "SUM")
            #: SUM in bf16, then one bf16 rounding of the mean (NCCL sums in the
            #: input dtype; the division is the second and last rounding).
            self.flat /= self.world
            offset = 0
            for p in self.params:
                n = p.numel()
                if p.grad is not None:
                    p.grad.copy_(self.flat[offset : offset + n].view_as(p.grad))
                offset += n

    def sync_min_flag(self, local_ok: torch.Tensor) -> torch.Tensor:
        """MIN-reduce a bool/float ok-flag: any rank's 0 makes every rank's step bad."""
        if not self.enabled or self.world <= 1:
            return local_ok  # world=1 MIN identity (A2)
        flag = local_ok.reshape(1).to(torch.int64)
        self._ar(flag, "MIN")
        return (flag.reshape(local_ok.shape) > 0).to(local_ok.dtype)

    def replica_checksum(self) -> torch.Tensor:
        """fp64 sum over present grads; identical replicas checksum equal (bench lineage).

        An fp64 scalar accumulator, not storage: the replica gate's 1e-4 bound
        needs more than bf16/fp32 summation to stay meaningful.
        """
        total = torch.zeros((), dtype=torch.float64, device=self.flat.device)
        for p in self.params:
            if p.grad is not None:
                total = total + p.grad.detach().sum(dtype=torch.float64)
        return total
