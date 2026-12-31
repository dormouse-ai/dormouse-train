"""One whole optimizer step captured as a CUDA graph, replayed per step.

Captured: pinned batch copy, zero-grad, forward with chunked CE, backward, optional
per-parameter cap, finite scrub, global-norm clip, and (unless body-only) the
optimizer step. The cap-before-mask order and bad definition match the eager step.
Arms whose Python control flow reads a device value mid-forward are refused at load,
never captured-and-hoped. Capture warmups are undone: weights, buffers, clip state
and moments are snapshotted and restored in place.

Zero host reads per replay: the captured body decides finiteness on device, and the
only host read of loss/norm/bad counters is `boundary_values()`, one stacked copy at
an eval boundary. Body-only mode keeps `optimizer.step()` outside the graph for
AdamW8Bit, whose state rebinding cannot be recorded.
"""

from __future__ import annotations

import contextlib
import math
from typing import Any

import torch
from dormouse_core.counters import Counters
from dormouse_core.errors import LoudError

from ..model import fused, hbit, lowbit_mm, moe, quant
from ..model.kda import KDA
from ..model.model import DormouseModel
from ..optim.eightbit import AdamW8Bit, take_8bit_steps
from .gradclip import PerParamClip, scrub_grads
from .step import StepResult, _clip_grads_

__all__ = ["GraphStep"]

#: Warmup steps on a side stream before capture; the captured step is the last.
WARMUP = 3

#: Smallest normal fp32, written for a zero rate: capturable AdamW folds
#: `1/lr` into its denominator, so an exact 0.0 would divide by zero. At
#: FLOOR the update rounds to nothing in fp32, which is what a zero rate asks.
FLOOR = 1.1754943508222875e-38


def _rate(lr: float) -> float:
    """A zero learning rate becomes `FLOOR`; every other rate passes through."""
    return max(lr, FLOOR)


def _to_host(value: Any) -> Any:
    """Snapshot tensors to the host, walking dicts/lists (capture undo)."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _to_host(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_host(item) for item in value]
    return value


#: Pin cap for reachable tensors: at/above the caching allocator's 1 MiB
#: small/large split a tensor occupies large segments that stay mapped while
#: weights live; the replay crash came from small tensors in dict/list caches
#: (quant scales, lowbit reads) whose shared segments go fully free.
_PIN_MAX_BYTES = 1024 * 1024


def _reachable_cuda_tensors(module: torch.nn.Module) -> list[torch.Tensor]:
    """Small CUDA tensors reachable from module state, held by reference only.

    Registered buffers are not the whole live set the captured exec reads:
    plain tensor attributes inside dict/list caches are missed by
    `model.buffers()`, and a segment holding only such a tensor is fully
    free after capture, so the allocator can release and unmap it under the
    exec (measured at 600M/pack4: SIGSEGV in cuGraphLaunch on the first
    replay, fixed by holding these identities; removing the post-capture
    `empty_cache` alone did not fix it). Holding references (no copies, no
    host sync) keeps those segments mapped. Tensors over `_PIN_MAX_BYTES`
    are not pinned: pinning every reachable tensor retained ~2.9 GiB of
    cache copies and OOMed the EMA boundary (measured). The container walk
    is depth- and count-bounded.
    """
    seen: set[int] = set()
    pinned: list[torch.Tensor] = []

    def visit(value: Any, depth: int) -> None:
        if depth > 3 or len(pinned) >= 8192:
            return
        if isinstance(value, torch.Tensor):
            if (
                id(value) not in seen
                and value.device.type == "cuda"
                and value.numel() * value.element_size() <= _PIN_MAX_BYTES
            ):
                seen.add(id(value))
                pinned.append(value)
        elif isinstance(value, dict):
            for item in value.values():
                visit(item, depth + 1)
        elif isinstance(value, (list, tuple, set, frozenset)):
            for item in value:
                visit(item, depth + 1)

    for submodule in module.modules():
        for value in vars(submodule).values():
            visit(value, 0)
    return pinned


def _restore_in_place(live: Any, saved: Any) -> None:
    """Write a snapshot back into the live objects; never rebind a tensor."""
    if isinstance(saved, torch.Tensor):
        assert isinstance(live, torch.Tensor)
        live.copy_(saved)
    elif isinstance(saved, dict):
        for key, item in saved.items():
            _restore_in_place(live[key], item)
    elif isinstance(saved, list):
        for item, other in zip(live, saved, strict=True):
            _restore_in_place(item, other)


def _refuse(model: DormouseModel, *, distributed: bool = False) -> None:
    """Name every arm whose Python path cannot be recorded, before capture."""
    if distributed:
        #: Manual grad sync sits between replay and optimizer; a captured replay
        #: runs kernels only, so the collective could never fire (WAVE2-DDP B4).
        raise LoudError(
            "collectives cannot live inside a captured replay; run eager at world>1",
            "disable cuda_graph or launch single-rank",
        )
    config = model.config
    if config.weight_qat not in ("none", "ternary_native", "int4_native", "nvfp4"):
        raise LoudError(
            f"cuda_graph cannot report weight_qat={config.weight_qat!r}",
            "only the shadow arms know their per-replay backward count by construction",
        )
    if config.sleep_chunks > 1:
        raise LoudError(
            f"cuda_graph cannot record sleep_chunks={config.sleep_chunks}",
            "the sleep arm re-enters the stack once per chunk and carries KDA's state "
            "between them; the captured step is the single-window step. Run "
            "sleep_chunks<=1 with cuda_graph.",
        )


class GraphStep:
    """`train_step` recorded into a CUDA graph, replayed with a new batch each call."""

    def __init__(
        self,
        model: DormouseModel,
        optimizer: torch.optim.Optimizer,
        *,
        batch: int,
        seq_len: int,
        clip: float,
        device: torch.device,
        counters: Counters | None = None,
        hooks: Any = None,
        param_clip: PerParamClip | None = None,
        body_only: bool = False,
        distributed: bool = False,
    ) -> None:
        """Warm up, capture, and put the model and optimizer back where they were."""
        if math.isnan(clip):
            raise LoudError(
                f"clip={clip} is NaN and would poison every scrubbed gradient",
                "use the loss-unit ceiling (1.0 in this recipe) or math.inf for none",
            )
        if clip <= 0.0:
            raise LoudError(
                f"clip={clip} scales every gradient to zero",
                "use the loss-unit ceiling (1.0 in this recipe) or math.inf for none",
            )
        self.body_only = body_only
        lr = optimizer.param_groups[0]["lr"]
        if body_only:
            # The eager step after the replay reads a Python rate: a tensor
            # rate would synchronise there, inside the zero-sync path. Check
            # every group (not just group 0); this refusal stays first,
            # before the non-AdamW8Bit refusal below.
            for group in optimizer.param_groups:
                group_lr = group["lr"]
                if isinstance(group_lr, torch.Tensor):
                    # A resumed run hands back a device tensor rate (resume.
                    # restore tensorises it for a graph run). Fold it to a
                    # float once here, before capture: never per replay, so
                    # the eager step after the replay stays sync-free. The
                    # trainer overwrites the rate from the schedule each step.
                    if group_lr.numel() != 1:
                        raise LoudError(
                            "cuda_graph body_only needs a scalar learning rate, "
                            f"got a tensor with {group_lr.numel()} elements",
                            "build AdamW8Bit with a float lr for body_only, "
                            "or drop body_only so the step stays captured",
                        )
                    group["lr"] = float(group_lr.detach())
            if not isinstance(optimizer, AdamW8Bit):
                raise LoudError(
                    f"cuda_graph body_only needs AdamW8Bit, got {type(optimizer).__name__}",
                    "use the 8-bit engine with body_only, or the captured "
                    "optimizer step without it",
                )
            self.lr_tensor = None
        else:
            for group in optimizer.param_groups:
                group_lr = group["lr"]
                if not isinstance(group_lr, torch.Tensor):
                    raise LoudError(
                        f"cuda_graph needs a tensor learning rate, got {type(group_lr).__name__}",
                        "build the optimizer with lr=torch.tensor(...) and "
                        "capturable=True, or use the body-only graph of the "
                        "8-bit engine",
                    )
                if group_lr.device != device:
                    # A resumed run hands back the host-mapped rate; rebind
                    # this group's own tensor before capture (never group 0's).
                    group["lr"] = group_lr.to(device)
            lr = optimizer.param_groups[0]["lr"]
        if device.type != "cuda":
            raise LoudError(
                f"cuda_graph needs a CUDA device, got {device.type}",
                "turn train.cuda_graph off on CPU, or run on the card",
            )
        _refuse(model, distributed=distributed)
        self.model = model
        self.optimizer = optimizer
        self.clip = clip
        self.batch = batch
        self.seq_len = seq_len
        self.tokens = batch * seq_len
        self._defer_clip = bool(
            body_only
            and param_clip is not None
            and isinstance(optimizer, AdamW8Bit)
            and optimizer.mode == "triton"
        )
        self._clip_groups: list[tuple[torch.dtype, torch.Tensor, list[torch.Tensor]]] | None = None
        self._clip_coef = torch.zeros((), dtype=torch.float32, device=device)
        if not body_only:
            self.lr_tensor = lr
            self.lr_tensors = [group["lr"] for group in optimizer.param_groups]
        else:
            self.lr_tensors = []
        self.device = device
        self.counters = counters
        self.hooks = hooks or contextlib.nullcontext
        self.param_clip = param_clip
        self.ste_per_replay = 0
        self.rotations_per_replay = 0
        self.lowbit_per_replay: dict[str, int] = {}
        self.lowbit_totals: dict[str, int] = {}
        #: Cumulative bad-loss count reported to the host so far; the device
        #: counter is the source of truth, this is only the boundary delta base.
        self._nan_reported = 0
        self._code_builds = 0
        self.codes_per_replay = 0
        self.scales_per_replay = 0
        self._fp4_store = False
        if counters is not None:
            counters.enable(
                "cuda_graph",
                counter="graph_replay",
                why="one replay per step, or the flag fell back to eager",
            )
            if model.loop_passes > 1:
                counters.enable(
                    "loop",
                    counter="loop_fwd",
                    why="each replay runs every extra pass of the middle window",
                )
        self._build()  # pragma: no cover - the capture below needs a CUDA card

    def _build(self) -> None:  # pragma: no cover - needs a CUDA card
        """Allocate the static buffers (batch, loss, norm, bad counters) and capture."""
        self.host_x = torch.zeros(self.batch, self.seq_len, dtype=torch.int64, pin_memory=True)
        self.host_y = torch.zeros(self.batch, self.seq_len, dtype=torch.int64, pin_memory=True)
        self.x = torch.zeros(self.batch, self.seq_len, dtype=torch.int64, device=self.device)
        self.y = torch.zeros(self.batch, self.seq_len, dtype=torch.int64, device=self.device)
        self.loss = torch.zeros((), device=self.device)
        self.norm = torch.zeros((), device=self.device)
        self._bad = torch.zeros((), dtype=torch.int64, device=self.device)
        self._nan_steps = torch.zeros((), dtype=torch.int64, device=self.device)
        self.graph = torch.cuda.CUDAGraph()
        self._capture()

    def _forward(self) -> torch.Tensor:  # pragma: no cover - runs inside a capture
        """The forward half of the step: batch copy, code rebuild, loss.

        Shared by capture and replay; counters are deliberately not passed.
        """
        self.x.copy_(self.host_x, non_blocking=True)
        self.y.copy_(self.host_y, non_blocking=True)
        # Codes are rebuilt inside the graph once per replay: the weights move
        # on every replay, so a frozen pack would go stale immediately.
        self._code_builds = quant.prepare(self.model)
        self._code_builds += lowbit_mm.prepare(self.model)
        with (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16),
            self.hooks(),
            quant.deferred_scale(),
        ):
            loss = self.model.loss(self.x, self.y)
        self._fp4_store = self.model.fp4_store_used
        return loss

    def _body(self) -> None:  # pragma: no cover - runs inside a capture or a replay
        """The eager step's arithmetic, with no host read: what the graph records."""
        if self.body_only and isinstance(self.optimizer, AdamW8Bit):
            self.optimizer.zero_grad(set_to_none=False, skip_overwrite=True)
        else:
            self.optimizer.zero_grad(set_to_none=not self.body_only)
        loss = self._forward()
        with quant.deferred_scale():
            loss.backward()  # type: ignore[no-untyped-call]
            self.scales_per_replay = quant.scale_grads(self.model)
        grads = [p.grad for p in self.model.parameters() if p.grad is not None]
        # F1 Option A (same order as the eager step): cap FIRST, so a seeded
        # cap rescues an inf gradient per-parameter before the mask is decided.
        if self.param_clip is not None:
            self.param_clip()
        tail = None if self.param_clip is None else self.param_clip.take_tail(grads)
        norms = None
        scale_parts = None
        if tail is not None:
            grad_ok, norms, scale_parts = tail
        else:
            grad_ok = (
                scrub_grads(grads)
                if grads
                else torch.ones((), dtype=torch.bool, device=loss.device)
            )
        # F2 unified bad definition: loss non-finite OR any (post-cap)
        # gradient non-finite -- the same producer contract as the eager
        # arm's bad_steps. Decided BEFORE the scrub (nan_to_num_ would hide
        # a bad batch), kept on device; boundary_values reports the delta.
        finite_bool = torch.isfinite(loss) & grad_ok
        # The fused tail scrubbed in place (nan_to_num_ semantics on the device).
        bad = (~finite_bool).to(torch.int64)
        self._bad.copy_(bad)
        self._nan_steps.add_(bad)
        finite = finite_bool.to(loss.dtype)
        defer = self.body_only and self._defer_clip
        norm = _clip_grads_(
            grads,
            self.clip,
            finite,
            norms,
            scale_parts,
            coef_out=self._clip_coef if defer else None,
        )
        if defer and self.param_clip is not None and scale_parts is not None:
            self._clip_groups = self.param_clip._tail_groups
        self.loss.copy_(loss.detach())
        self.norm.copy_(norm.detach())
        if not self.body_only:
            self.optimizer.step()

    def _capture(self) -> None:  # pragma: no cover - needs a CUDA card
        """Run warmups on a side stream, record the body, then undo every effect."""
        weights = _to_host(self.model.state_dict())
        # Non-persistent buffers (MoE bias/counters) move during warmup too;
        # snapshot by identity so the first replay starts from the run's state.
        buffers = _to_host(list(self.model.buffers()))
        clip_state = _to_host(self.param_clip.capture()) if self.param_clip is not None else None
        params = [p for group in self.optimizer.param_groups for p in group["params"]]
        moments = {
            index: _to_host(self.optimizer.state[param])
            for index, param in enumerate(params)
            if param in self.optimizer.state
        }
        self.model.train()
        from ..model.quant import set_code_cache, take_ste_backward

        # Body-only does not cache codes: one bf16 copy of the ternary body
        # would not fit beside the 8-bit state on the production card.
        set_code_cache(not self.body_only)
        #: Direct expert overwrite is on for the warmups too: skip_overwrite in
        #: zero_grad and the captured backward check the same flag.
        moe.set_direct_grad(True)
        try:
            stream = torch.cuda.Stream(device=self.device)  # type: ignore[no-untyped-call]
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream):
                for _ in range(WARMUP):
                    self._body()
            torch.cuda.current_stream(self.device).wait_stream(stream)
            torch.cuda.synchronize(self.device)
            take_ste_backward()  # reset: the warmups above ran the same body
            hbit.take_rotations()  # same reset: warmup rotations are phantom
            lowbit_mm.set_stats(lowbit_mm.enabled())
            if self.body_only:
                assert isinstance(self.optimizer, AdamW8Bit)
                self.optimizer.materialize()
            torch.cuda.empty_cache()
            #: The eager warmups rebind every buffer a module assigns inside its
            #: forward (KDA's `_alpha_floor_hit/_seen = ... | hit`), so the capture
            #: reads the identities live NOW. After capture the module points at the
            #: graph's own output and drops these; their blocks return to the
            #: allocator, and `empty_cache` below can unmap a fully free segment while
            #: the exec still reads it (measured: an illegal address on replay, the
            #: read faulting in the KDA flag kernel). At 600M the same fault came
            #: from small tensors in module dict/list caches that `buffers()`
            #: misses, so hold every reachable small tensor (see
            #: `_reachable_cuda_tensors`) until this GraphStep dies.
            pinned = _reachable_cuda_tensors(self.model)
            with torch.cuda.graph(self.graph):
                self._body()
        finally:
            moe.set_direct_grad(False)
        self._pinned = pinned
        self.ste_per_replay = take_ste_backward()
        # Rotations are a Python-side counter, like ste: measured once here
        # per captured body (forward issuance, recompute included), then
        # drained. A replay runs no Python forward, so the global stays at
        # zero and _report_replay credits this constant instead.
        self.rotations_per_replay = hbit.take_rotations()
        self.codes_per_replay = self._code_builds
        self.lowbit_per_replay = {
            key: value for key, value in lowbit_mm.take_stats().items() if key != "on"
        }
        set_code_cache(not self.body_only)
        with torch.no_grad():
            _restore_in_place(self.model.state_dict(), weights)
            _restore_in_place(list(self.model.buffers()), buffers)
        if clip_state is not None and self.param_clip is not None:
            _restore_in_place(self.param_clip.capture(), clip_state)
        if moments:
            for index, param in enumerate(params):
                if index in moments:
                    _restore_in_place(self.optimizer.state[param], moments[index])
        else:
            for state in self.optimizer.state.values():
                for value in state.values():
                    if isinstance(value, torch.Tensor):
                        value.zero_()
        # Warmups incremented the device bad counter; capture is undone, so
        # the run's counter starts at zero.
        self._nan_steps.zero_()
        self._bad.zero_()
        self._nan_reported = 0
        torch.cuda.empty_cache()

    def set_lr(self, lr: float) -> None:
        """Write the schedule's value into the tensor the captured step reads.

        A rate of 0 is written as `FLOOR`. Body-only writes each group's scalar.
        """
        if self.body_only:
            for group in self.optimizer.param_groups:
                group["lr"] = lr
            return
        assert self.lr_tensor is not None
        for tensor in self.lr_tensors or [self.lr_tensor]:
            tensor.fill_(_rate(lr))

    def boundary_values(self) -> tuple[float, float, int]:
        """`(loss, grad_norm, nan_delta)` of the last replay: ONE host read.

        Run at an eval boundary, before the next replay overwrites the buffers;
        count `nan_delta` into `nan_guard` there.
        """
        # tolist() on the stacked fp64 tensor already returns Python floats:
        # no further conversion (or second read) is needed at this boundary.
        values = torch.stack(
            [self.loss.double(), self.norm.double(), self._nan_steps.double()]
        ).tolist()
        cumulative = round(values[2])
        delta = cumulative - self._nan_reported
        self._nan_reported = cumulative
        return values[0], values[1], delta

    def _report_replay(self, counters: Counters) -> None:
        """Credit one replay with everything its Python body would have counted.

        Counter calls are Python side effects: they ran during capture, not during
        replay. `nan_guard` is not counted here; its delta is reported at the
        boundary from the device total.
        """
        counters.count("fwd", self.tokens)
        counters.count("bwd", self.tokens)
        counters.count("clip")
        counters.count("graph_replay")
        if self.model.grad_checkpoint:
            blocks = self.model.config.layers
            if self.model.config.loop_scan:
                blocks *= self.model.loop_passes
            counters.count("ckpt_blocks", blocks)
        if self.model.loop_passes > 1:
            if self.model.config.loop_scan:
                passes = self.model.loop_passes
                counters.count("loop_fwd", passes)
                counters.count("loop_scan", passes)
                start, end = self.model.loop_start, self.model.loop_end
                kda = sum(
                    1 for block in self.model.blocks[start:end] if isinstance(block.attn, KDA)
                )
                counters.count("scan_carry", (passes - 1) * kda)
            else:
                counters.count("loop_fwd", self.model.loop_passes - 1)
        counters.count("nan_check")
        if self.ste_per_replay:
            counters.count("ternary_ste_bwd", self.ste_per_replay)
        if self.rotations_per_replay:
            counters.count("hbit_act", self.rotations_per_replay)
        if self.param_clip is not None:
            counters.count("param_clip")
        if self.body_only:
            counters.count("eightbit_steps", take_8bit_steps())
            counters.count("optim_steps")
        if self.codes_per_replay:
            counters.count("code_builds", self.codes_per_replay)
        if self._fp4_store:
            counters.count("fp4_act_store")
        for key, value in self.lowbit_per_replay.items():
            counters.count(f"lowbit_{key}", value)
            self.lowbit_totals[key] = self.lowbit_totals.get(key, 0) + value
        if fused.available():
            counters.count(fused.kernel_counter() or fused.EAGER_COUNTER)

    def step(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        *,
        lr: float,
    ) -> StepResult:  # pragma: no cover - replays a captured graph
        """Replay one recorded step on `x`/`y [batch, seq]`; results stay on device.

        The returned tensors alias the static buffers the next replay overwrites.
        """
        if tuple(x.shape) != (self.batch, self.seq_len) or tuple(y.shape) != (
            self.batch,
            self.seq_len,
        ):
            raise LoudError(
                f"cuda_graph step got x shape {tuple(x.shape)}, y shape {tuple(y.shape)}",
                f"the captured batch is [{self.batch}, {self.seq_len}]; "
                "copy_ would broadcast the rest silently",
            )
        self.set_lr(lr)
        self.host_x.copy_(x)
        self.host_y.copy_(y)
        self.graph.replay()
        if self.body_only:
            if self._defer_clip and self._clip_groups is not None:
                self.optimizer._grad_scale = (self._clip_groups, self._clip_coef)  # type: ignore[attr-defined]
                try:
                    self.optimizer.step()
                finally:
                    self.optimizer._grad_scale = None  # type: ignore[attr-defined]
            else:
                self.optimizer.step()
        if self.counters is not None:
            self._report_replay(self.counters)
        return StepResult(
            loss=self.loss.detach(),
            grad_norm=self.norm.detach(),
            tokens=self.tokens,
            bad_steps=self._bad.detach(),
        )
