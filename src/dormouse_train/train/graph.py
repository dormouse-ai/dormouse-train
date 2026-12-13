"""One whole optimizer step captured as a CUDA graph, replayed per step.

Captured: pinned host-to-device batch copy, zero-grad, forward with chunked
cross-entropy, backward, optional per-parameter cap, arithmetic finite
scrub, global-norm clip, and (unless body-only) the optimizer step. A replay
is one graph launch instead of a Python-dispatched kernel per operator.
The cap-before-mask order and the loss-or-grad bad definition match the
eager step exactly (F1 Option A / F2, see step.py).

REFUSED AT LOAD, never captured-and-hoped: arms whose Python control flow
reads a device value mid-forward (loop pass-loss logging, entropy cascade,
depth cascade gather), data-dependent routing (MoD/MoR), the multi-chunk
sleep arm, ternary weights whose STE count is a backward side effect beyond
the measured replay constant, and any optimizer but tensor-lr AdamW or the
body-only 8-bit arm. Capture executes warmup steps and then undoes them, so
capture does not move the run: weights, buffers, clip state and optimizer
moments are snapshotted to the host and restored in place.

ZERO HOST READS PER REPLAY. The captured body decides finiteness on device
and scrubs arithmetically (the same semantics as the eager step: a bad step
steps on zero gradients, moments decay). The last replay's loss/norm and the
cumulative bad-loss count stay in static device buffers. The ONLY host read
of those scalars is `boundary_values()`, one stacked copy, which the caller
runs at an eval boundary before the next replay overwrites the buffers;
its returned nan delta is what the caller counts into `nan_guard`.

Body-only mode keeps `optimizer.step()` outside the graph for AdamW8Bit,
whose state rebinding and stochastic rounding cannot be recorded; the replay
writes the gradient buffers the eager step then reads.
"""

from __future__ import annotations

import contextlib
import math
from typing import Any

import torch
from dormouse_core.counters import Counters
from dormouse_core.errors import LoudError

from ..model import fused, hbit, lowbit_mm, quant
from ..model.kda import KDA
from ..model.model import DormouseModel
from ..optim.eightbit import AdamW8Bit, take_8bit_steps
from .gradclip import PerParamClip
from .step import StepResult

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


def _refuse(model: DormouseModel) -> None:
    """Name every arm whose Python path cannot be recorded, before capture."""
    config = model.config
    if config.weight_qat not in ("none", "ternary_native", "int4_native"):
        raise LoudError(
            f"cuda_graph cannot report weight_qat={config.weight_qat!r}",
            "only the shadow arms know their per-replay backward count by construction",
        )
    if config.mod or config.mor:
        raise LoudError(
            f"cuda_graph cannot record routing (mod={config.mod}, mor={config.mor})",
            "MoD and MoR choose tokens from device values inside the forward; capture "
            "would record one routing and replay it for every batch",
        )
    if config.sleep_chunks > 1:
        raise LoudError(
            f"cuda_graph cannot record sleep_chunks={config.sleep_chunks}",
            "the sleep arm re-enters the stack once per chunk and carries KDA's state "
            "between them; the captured step is the single-window step. Run "
            "sleep_chunks<=1 with cuda_graph.",
        )
    if config.loop_log_pass_loss:
        raise LoudError(
            "cuda_graph cannot record loop_log_pass_loss",
            "the per-pass loss reads a device scalar inside the forward; "
            "turn loop_log_pass_loss off or cuda_graph off",
        )
    if config.loop_depth_cascade:
        raise LoudError(
            f"cuda_graph cannot record loop_depth_cascade={config.loop_depth_cascade}",
            "the cascade gathers each row's hard tokens with nonzero/index_select and "
            "scatters them back, so the window's shape is a device value; run the "
            "cascade arm eager, or replace the gather with a fixed-window mask",
        )
    if config.cascade_entropy_threshold:
        raise LoudError(
            "cuda_graph cannot record cascade_entropy_threshold",
            "the window cascade reads its mean entropy on the host and picks the pass "
            "count from it; a replay cannot branch on a device value",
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
                    raise LoudError(
                        "cuda_graph body_only needs a Python-float learning rate, "
                        f"got a tensor ({type(group_lr).__name__})",
                        "build AdamW8Bit with a float lr for body_only, "
                        "or drop body_only so the step stays captured",
                    )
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
        _refuse(model)
        self.model = model
        self.optimizer = optimizer
        self.clip = clip
        self.batch = batch
        self.seq_len = seq_len
        self.tokens = batch * seq_len
        if not body_only:
            self.lr_tensor = lr
            self.lr_tensors = [group["lr"] for group in optimizer.param_groups]
        else:
            self.lr_tensors = []
        self.device = device
        self.counters = counters
        self.hooks = hooks or contextlib.nullcontext
        self.param_clip = param_clip
        if model.keystore is not None:
            docs = max(seq_len // model.config.seq_len, 1)
            model.prepare_keystore(batch * docs, model.config.seq_len)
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

    def _body(self) -> None:  # pragma: no cover - runs inside a capture or a replay
        """The eager step's arithmetic, with no host read: what the graph records.

        `counters` is deliberately not passed: capture and warmup are undone,
        so their counts would be phantom. `step()` reports per replay instead.
        """
        self.x.copy_(self.host_x, non_blocking=True)
        self.y.copy_(self.host_y, non_blocking=True)
        self.optimizer.zero_grad(set_to_none=not self.body_only)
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
        with quant.deferred_scale():
            loss.backward()  # type: ignore[no-untyped-call]
            self.scales_per_replay = quant.scale_grads(self.model)
        # F1 Option A (same order as the eager step): cap FIRST, so a seeded
        # cap rescues an inf gradient per-parameter before the mask is decided.
        if self.param_clip is not None:
            self.param_clip()
        # F2 unified bad definition: loss non-finite OR any (post-cap)
        # gradient non-finite -- the same producer contract as the eager
        # arm's bad_steps. Decided BEFORE the scrub (nan_to_num_ would hide
        # a bad batch), kept on device; boundary_values reports the delta.
        grads = [p.grad for p in self.model.parameters() if p.grad is not None]
        finite_bool = torch.isfinite(loss)
        for grad in grads:
            finite_bool = finite_bool & torch.isfinite(grad).all()
        bad = (~finite_bool).to(torch.int64)
        self._bad.copy_(bad)
        self._nan_steps.add_(bad)
        finite = finite_bool.to(loss.dtype)
        for grad in grads:
            torch.nan_to_num_(grad, nan=0.0, posinf=0.0, neginf=0.0)
            grad.mul_(finite)
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip)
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
        store_builds = self.model.keystore.builds if self.model.keystore is not None else 0
        with torch.cuda.graph(self.graph):
            self._body()
        if self.model.keystore is not None and self.model.keystore.builds != store_builds:
            raise LoudError(
                "the keystore allocated state inside the captured region",
                "a graph replays fixed addresses; size the cells with prepare_keystore "
                "before capture, or the replay will read the buffer it captured once",
            )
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

        A rate of 0 is written as `FLOOR` (see module constant). Every
        param group's tensor is filled (groups may hold distinct tensors;
        the trainer shares one). Body-only: the eager step reads the
        group's scalar rate, so the group is written.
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

        The only place the captured scalars reach the host. Run at an eval
        boundary, before the next replay overwrites the static buffers;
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

        Counter calls are Python side effects: they ran during capture, not
        during replay. `nan_guard` is NOT counted here; its total lives on
        device and the caller reports the delta at the next boundary.
        """
        counters.count("fwd", self.tokens)
        counters.count("bwd", self.tokens)
        counters.count("clip")
        counters.count("graph_replay")
        if self.model.keystore is not None:
            counters.count("keystore_read", self.model.keystore.replayed_reads)
            counters.count("keystore_write", self.model.keystore.replayed_writes)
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
                if self.model.config.loop_loss_weight:
                    counters.count("pass_loss", passes)
            else:
                counters.count("loop_fwd", self.model.loop_passes - 1)
                if self.model.config.loop_loss_weight:
                    counters.count(
                        "pass_loss",
                        min(
                            self.model.config.loop_loss_passes or self.model.loop_passes - 1,
                            self.model.loop_passes - 1,
                        ),
                    )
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

        The returned tensors alias the static buffers the next replay
        overwrites: read them through `boundary_values()` at a boundary
        before replaying again if the values must survive.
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
            self.optimizer.step()
        if self.counters is not None:
            self._report_replay(self.counters)
        return StepResult(
            loss=self.loss.detach(),
            grad_norm=self.norm.detach(),
            tokens=self.tokens,
            bad_steps=self._bad.detach(),
        )
