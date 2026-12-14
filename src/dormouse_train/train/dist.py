"""Topology probe and manual flat grad sync for multi-rank launches.

World=1 is a no-op by construction: no torchrun env resolves to a singleton,
`probe_topology` never calls `init_process_group`, and `GradSync(enabled=False)`
allocates no buffer and injects no collectives.

Sync order at world>1 is flag first: `local_ok` is captured before the scrub and
before `param_clip`, then scrub, `sync_()` mean, `param_clip()`, `sync_min_flag()`
MIN-reduce (inf/NaN on ANY rank zeroes the step everywhere). The flat buffer is
bf16, the dtype the production launch's grads have; an fp32 grad pays one bf16
rounding, the standard gradient-compression trade.
"""

from __future__ import annotations

import os
import socket
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import timedelta
from typing import Any

import torch
import torch.distributed as dist
from dormouse_core.errors import LoudError

__all__ = [
    "DeviceFact",
    "GradSync",
    "Topology",
    "check_homogeneous",
    "device_inventory",
    "init_group",
    "peer_access",
    "probe_topology",
    "refuse_graph_distributed",
    "resolve_topology",
]

#: Three classes: probed device facts, the resolved launch shape, the sync engine.
__concepts__ = ("DeviceFact", "Topology", "GradSync")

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
    """Resolved launch shape; `probe` holds JSON-able P1/P4 facts for the journal."""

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


def refuse_graph_distributed(world_size: int, *, cuda_graph: bool) -> None:
    """Pure refusal helper: collectives cannot live in a captured replay."""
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
    return replace(topo, device_key=key, probe=probe)


def _real_all_reduce(tensor: torch.Tensor, op: str) -> None:
    dist.all_reduce(tensor, op={"SUM": dist.ReduceOp.SUM, "MIN": dist.ReduceOp.MIN}[op])


class GradSync:
    """One flat bf16 buffer; the caller owns the flag-first order (module docstring).

    `all_reduce(tensor, op)` is injectable so CPU tests run fake collectives. The
    mean is copied back into the existing `.grad` storages (never rebound), and grad
    presence must be symmetric across ranks or `sync_` refuses instead of drifting.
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
        """fp64 sum over present grads; identical replicas checksum equal (bench lineage)."""
        total = torch.zeros((), dtype=torch.float64, device=self.flat.device)
        for p in self.params:
            if p.grad is not None:
                total = total + p.grad.detach().sum(dtype=torch.float64)
        return total
