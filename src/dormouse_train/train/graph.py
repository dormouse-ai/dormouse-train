"""One whole optimizer step, recorded once as a CUDA graph and replayed per step.

WHAT IS CAPTURED. The batch's host-to-device copy, `zero_grad`, forward with the
chunked cross-entropy, backward, the global-norm clip and `optimizer.step()`: a
replay is one `cudaGraphLaunch` instead of a python-dispatched kernel per operator.
The kernels are the ones the eager step launches; the mathematics is unchanged.

WHAT IS REFUSED. A capture records the kernels a python path launched, so a path
whose control flow reads the device cannot be recorded: a `float(tensor)` in the
forward synchronises and capture stops. `GraphStep` therefore refuses the arms that
do that rather than capturing something else: SFT's mask (the trainer refuses it),
`loop_log_pass_loss` (a `float()` per pass), MoD and MoR (data-dependent routing),
`loop_depth_cascade` (a per-row token gather) and `cascade_entropy_threshold` (a host
read of the mean entropy choosing the pass count), the sleep arm (`sleep_chunks>1`
re-enters the stack per chunk with carried KDA state), ternary weights (the STE counter
is a python side effect of backward), and any optimizer but AdamW or the body-only
8-bit arm (Muon's Newton-Schulz is not the captured step; `AdamW8Bit` rebinds its
state and draws its stochastic rounding from the generator, so only its forward and
backward are recorded). The KDA chunk core is
already capture-safe: it writes the decay-floor flag into a device buffer instead of
reading it, and the FLA adapter is refused by its own missing dependency unless
installed.

WHY THE LEARNING RATE IS A TENSOR. `AdamW(capturable=False)` reads its step counter
with `.item()`, which synchronises and is refused during capture. `capturable=True`
keeps the counter in a tensor, so the learning rate must be a tensor too: a python
float is baked into the captured kernel arguments and would freeze the schedule at
the capture step. `set_lr` writes each step's scheduled value into that tensor. A
resumed run loads its checkpoint on the host, so the constructor moves the rate to
the parameter device before anything is captured.

WHY A ZERO RATE IS WRITTEN AS `FLOOR`. `capturable=True` folds `1/lr` into AdamW's
denominator, so a step at exactly 0.0 divides by zero; the warmup schedule's first
step is exactly 0. `set_lr` writes the smallest normal fp32 instead, and an update
that small rounds to nothing in fp32, which is the step a zero rate asks for.

WHY THE CAPTURE DOES NOT MOVE THE RUN. Capture needs a few warmup steps (allocator
and kernel selection settle) and it executes one real step. Both would advance the
weights and the AdamW moments behind the run's back, so the state is copied to the
host before the warmup and copied back afterwards. Copied back in place: the graph
holds the addresses of the moment tensors, and replacing an object would leave the
graph writing to orphans.

WHY THE BATCH IS PINNED HOST MEMORY. A host-to-device copy is recordable only when
its source is pinned; `pin_memory=True` pays that once, then the replay moves the
tokens itself.

WHY `check()` STILL SEES THE STEP. Counter calls are python side effects: they run
during capture, not during replay. `step` reports fwd, bwd, clip, graph_replay, the
model's ckpt_blocks, the loop's extra passes and the fused backward for every
replay, so an enabled mechanism cannot be silently absent: `grad_checkpoint=true`
with a graph would otherwise raise `MissingReport` on the first step.

WHY THE 8-BIT OPTIMIZER CAPTURES THE BODY ONLY. `AdamW8Bit` rebinds its state on
every step (`state["m"], state["m_scale"] = quantize(...)`), so the addresses a
graph would hold are orphans after one replay; its stochastic-rounding write-back
also draws from the global generator. `body_only=True` records everything up to and
including the clip, and runs `optimizer.step()` eagerly after the replay. The
gradient buffers come from the capture warmup and stay alive on `p.grad`, so the
captured zero and add kernels rewrite exactly the tensors the eager step reads.
`zero_grad(set_to_none=False)` puts a zeroing kernel in the graph instead of a
python assignment, so replay k does not accumulate into replay k-1.
"""

from __future__ import annotations

import contextlib
from typing import Any

import torch
from dormouse_core.counters import Counters
from dormouse_core.errors import LoudError

from ..model import fused, lowbit_mm, quant
from ..model.kda import KDA
from ..model.model import DormouseModel
from ..optim.eightbit import AdamW8Bit, take_8bit_steps
from .gradclip import PerParamClip
from .step import StepResult

__all__ = ["GraphStep"]

#: Warmup steps on the side stream before capture; the last of them is the capture
#: step itself, so four full steps are executed and then undone.
WARMUP = 3

#: The smallest normal fp32. `capturable=True` folds `1/lr` into AdamW's
#: denominator, so a step at exactly 0.0 computes `0/0` and poisons every parameter
#: with NaN. A rate this small moves no fp32 parameter by even one ulp, which is
#: what a zero rate means. The trainer takes its first step at lr=0: the warmup
#: schedule starts there.
FLOOR = 1.1754943508222875e-38


def _rate(lr: float) -> float:
    """A zero learning rate becomes `FLOOR`; every other rate passes through."""
    return max(lr, FLOOR)


def _to_host(value: Any) -> Any:
    """Copy tensors to the host and walk dicts/lists, so the restore is in place."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _to_host(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_host(item) for item in value]
    return value


def _restore_in_place(live: Any, saved: Any) -> None:
    """Write `saved` back into the live objects; never rebind a tensor."""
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
    """Name every arm whose python path cannot be recorded, before capture tries."""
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
            "the per-pass loss reads the device with float() inside the forward; "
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
    if config.lowbit_backward in ("dx", "both"):
        raise LoudError(
            f"cuda_graph cannot capture lowbit_backward={config.lowbit_backward!r}: the fp4 "
            "dx backward segfaults cuGraphLaunch on replay at production shapes (12 layers, "
            ">=3584 tokens/step, grad checkpointing on); dw-only and dense backward capture "
            "clean. The crash moves with pool layout changes and no kernel fault reproduces "
            "under compute-sanitizer, so it is refused rather than captured",
            "set lowbit_backward='dw' or 'off' with cuda_graph, or run dx/both eager "
            "(cuda_graph=false)",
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
        """Warm up, capture, and put the model and optimizer back where they were.

        `body_only=True` keeps `optimizer.step()` out of the graph: the replay ends at
        the clip and the eager step runs on the gradient buffers the replay wrote. It
        is the arm `AdamW8Bit` needs, because its state rebinding and stochastic
        rounding cannot be recorded.
        """
        self.body_only = body_only
        lr = optimizer.param_groups[0]["lr"]
        if body_only:
            # The eager step runs after the replay and reads a python rate, so a float
            # rate is the one it needs; a tensor would freeze nothing and is unwrapped
            # by the optimizer anyway.
            self.lr_tensor = None
        else:
            if not isinstance(lr, torch.Tensor):
                raise LoudError(
                    f"cuda_graph needs a tensor learning rate, got {type(lr).__name__}",
                    "build the optimizer with lr=torch.tensor(...) and capturable=True, "
                    "or use the body-only graph of the 8-bit engine",
                )
            if lr.device != device:
                # `load` maps a checkpoint to the host, so a resumed run hands the saved
                # rate back on the CPU; capturable AdamW divides by it beside the
                # parameters. Rebinding before capture is safe: the graph is not built.
                lr = lr.to(device)
                for group in optimizer.param_groups:
                    group["lr"] = lr
        if device.type != "cuda":
            raise LoudError(
                f"cuda_graph needs a CUDA device, got {device.type}",
                "turn train.cuda_graph off on CPU, or run on the card",
            )
        if clip <= 0.0:
            raise LoudError(
                f"clip={clip} scales every gradient to zero",
                "use the loss-unit ceiling (1.0 in this recipe) or math.inf for none",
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
        self.device = device
        self.counters = counters
        #: A context-manager factory wrapped around the forward and backward: the
        #: saved-tensor store is entered here, so a replay re-packs its own graph.
        self.hooks = hooks or contextlib.nullcontext
        self.param_clip = param_clip
        #: The keystore's cells and gate statistic are state at fixed addresses: a graph
        #: cannot grow a cell buffer or read the gate on the host. Size every buffer for
        #: this window before the warmups, so the captured body only writes slices. A packed
        #: window is `docs` documents on the store's batch axis, one seq_len each.
        if model.keystore is not None:
            docs = max(seq_len // model.config.seq_len, 1)
            model.prepare_keystore(batch * docs, model.config.seq_len)
        #: The STE count is a python side effect of backward, which a replay does not
        #: run; one capture body measures the exact number a replay performs, so the
        #: report stays honest without pretending the replay incremented anything.
        self.ste_per_replay = 0
        #: One capture body's low-bit counters: a replay runs the kernels but not the
        #: Python that increments them, so this is what each replay is credited with.
        self.lowbit_per_replay: dict[str, int] = {}
        self.lowbit_totals: dict[str, int] = {}
        #: Cumulative bad-step count (loss or any gradient non-finite),
        #: incremented on device inside the captured body; the host reads the
        #: delta only at an eval boundary (`boundary_values`), which is what
        #: reports `nan_guard`.
        self._nan_reported = 0
        #: Capture-entry buffer identities, held for this GraphStep's lifetime (see
        #: `_capture`): the graph's exec reads the allocations live at capture entry,
        #: and a module that rebinds a buffer in its forward drops them right after.
        self._pinned: list[torch.Tensor] = []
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
        """Allocate the static buffers and capture; test_graph.py covers it on GPU."""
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
        """The eager step, byte for byte, with no host read: what the graph records.

        `counters` is deliberately not passed: capture and warmup are undone, so
        their counts would be phantom. `step` reports for every replay instead.
        """
        self.x.copy_(self.host_x, non_blocking=True)
        self.y.copy_(self.host_y, non_blocking=True)
        #: Body-only: the replay must overwrite last replay's gradients, so the zero is
        #: a kernel in the graph, not the python assignment `set_to_none=True` makes.
        self.optimizer.zero_grad(set_to_none=not self.body_only)
        #: One code per weight per replay: the weights do not move between the forward and
        #: the backward, so every later use in this step is the same tensor. Building them
        #: here puts the code kernels in the graph once instead of once per projection.
        self._code_builds = quant.prepare(self.model)
        #: The low-bit codes are weight-sized and the optimizer moves the weights on
        #: every replay, so the packing kernels have to sit inside the graph too.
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
            #: One `_foreach_mul` and one `_foreach_powsum` for every ternarised weight's
            #: scale, after the backward has summed each shadow's uses.
            self.scales_per_replay = quant.scale_grads(self.model)
        #: The replay cannot branch on the loss, so the guard is arithmetic: every
        #: gradient is made finite and then scaled by 1 or 0. `0 * nan` would still be
        #: nan, which is why the scrub comes first.
        finite = torch.isfinite(loss).to(loss.dtype)
        grads = [p.grad for p in self.model.parameters() if p.grad is not None]
        #: The mask is decided *before* the scrub: `nan_to_num_` would make every gradient
        #: finite and the check below would always pass, which is how a NaN batch used to
        #: slip through as a zero update.
        for grad in grads:
            finite = finite * torch.isfinite(grad).all().to(loss.dtype)
        #: Bad-step count, exactly the eager contract: the loss is non-finite
        #: OR any gradient is non-finite, i.e. the folded mask above is zero.
        #: Decided here, before the scrub, and kept on device in `_bad` so a
        #: replay never reads the host; `_nan_steps` accumulates it for the
        #: boundary read that reports `nan_guard`.
        bad = (finite == 0).to(torch.int64)
        self._bad.copy_(bad)
        self._nan_steps.add_(bad)
        for grad in grads:
            torch.nan_to_num_(grad, nan=0.0, posinf=0.0, neginf=0.0)
            grad.mul_(finite)
        if self.param_clip is not None:
            self.param_clip()
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip)
        self.loss.copy_(loss.detach())
        self.norm.copy_(norm.detach())
        if not self.body_only:
            self.optimizer.step()

    def _capture(self) -> None:  # pragma: no cover - needs a CUDA card
        """Run the step on a side stream, record it, then undo the run's side effects."""
        weights = _to_host(self.model.state_dict())
        #: `state_dict` is the persistent tensors only. The MoE's balance bias and hit
        #: counters are non-persistent buffers, and the capture's four forwards move
        #: them: the first replay would start from a routing bias four updates ahead
        #: of the eager step. Every buffer is snapshotted by identity and restored.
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

        #: A graph replays kernels, not Python: the code cache's tensor is frozen into the
        #: capture unless the code kernels are recorded there. `_body` calls
        #: `quant.prepare`, which rebuilds every code at the top of the captured step and
        #: leaves the per-use reads as cache hits, so a replay re-codes once per weight.
        #: BODY-ONLY DOES NOT CACHE. The cached codes are one bf16 weight copy for the
        #: whole ternary body (2.8 GiB here); the eager step with grad_checkpoint has the
        #: cache off and rebuilds per use, and the graph must do the same to fit beside
        #: the 8-bit state on a 15.5 GiB card.
        set_code_cache(not self.body_only)
        stream = torch.cuda.Stream(device=self.device)  # type: ignore[no-untyped-call]
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(WARMUP):
                self._body()
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)
        take_ste_backward()  # reset: the warmups above ran the same body
        lowbit_mm.set_stats(lowbit_mm.enabled())
        if self.body_only:
            #: The eager step runs outside the graph and its moments must exist before the
            #: graph's private pool is reserved, or the first step allocates 3.2 GiB in
            #: the fragmented remainder.
            assert isinstance(self.optimizer, AdamW8Bit)
            self.optimizer.materialize()
        #: The warmups' saved tensors are dead, but their segments are still reserved in
        #: the ordinary allocator and the graph's private pool cannot read them. Returning
        #: them first is the difference between a 256 MiB shortfall and a capture at the
        #: 1.6B shape with other jobs on the card.
        torch.cuda.empty_cache()
        store_builds = self.model.keystore.builds if self.model.keystore is not None else 0
        #: The warmups rebind every buffer a module assigns inside its forward (KDA's
        #: `_alpha_floor_hit/_seen = ... | hit`, model/kda.py), so the capture reads
        #: the identities live NOW: after capture the module points at the graph's own
        #: output and drops these. Their blocks return to the allocator, and the
        #: `empty_cache` below can unmap a fully free segment while the exec still
        #: reads it (wt-v3 569bb2c: an illegal address on replay, the read faulting in
        #: the KDA flag kernel). The snapshot above holds host clones for the undo,
        #: not identities; pin one reference per capture-entry buffer until this
        #: GraphStep dies.
        pinned = list(self.model.buffers())
        with torch.cuda.graph(self.graph):
            self._body()
        self._pinned = pinned
        if self.model.keystore is not None and self.model.keystore.builds != store_builds:
            raise LoudError(
                "the keystore allocated state inside the captured region",
                "a graph replays fixed addresses; size the cells with prepare_keystore "
                "before capture, or the replay will read the buffer it captured once",
            )
        self.ste_per_replay = take_ste_backward()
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
        #: The warmup bodies incremented the on-device bad-loss counter; the
        #: capture is undone, so the counter starts at zero with the run.
        self._nan_steps.zero_()
        self._bad.zero_()
        self._nan_reported = 0
        #: The capture's transients are dead, and the graph's private pool is not the
        #: ordinary allocator's to reuse. Returning the cached segments here is what makes
        #: the first eager 8-bit step (3.2 GiB of int8 moments) fit beside the pool.
        torch.cuda.empty_cache()

    def set_lr(self, lr: float) -> None:
        """Write the schedule's value into the tensor the captured step reads.

        A rate of 0 is written as `FLOOR`: capturable AdamW divides by the rate, and
        the warmup schedule's first step is exactly 0. At `FLOOR` the update rounds
        to nothing in fp32, which is the step a zero rate asks for.

        Body-only: the eager step reads the parameter group's scalar rate, so the
        group is written instead; a zero is a zero, no division to guard.
        """
        if self.body_only:
            for group in self.optimizer.param_groups:
                group["lr"] = lr
            return
        assert self.lr_tensor is not None
        self.lr_tensor.fill_(_rate(lr))

    def boundary_values(self) -> tuple[float, float, int]:
        """`(loss, grad_norm, nan_delta)` of the last replay: ONE host read.

        This is the only place the captured step's scalars reach the host.
        The caller runs it at an eval boundary (every `eval_every` steps),
        counts `nan_delta` into `nan_guard`, and must run it before the
        graph is deleted or replayed again, because `loss`/`norm` are the
        static buffers the next replay overwrites.
        """
        values = torch.stack(
            [self.loss.double(), self.norm.double(), self._nan_steps.double()]
        ).tolist()
        cumulative = round(float(values[2]))
        delta = cumulative - self._nan_reported
        self._nan_reported = cumulative
        return float(values[0]), float(values[1]), delta

    def step(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        *,
        lr: float,
    ) -> StepResult:  # pragma: no cover - replays a captured graph
        """Replay one recorded step on `x`/`y [batch, seq]`; report loss, norm, tokens."""
        self.set_lr(lr)
        self.host_x.copy_(x)
        self.host_y.copy_(y)
        self.graph.replay()
        if self.body_only:
            #: Outside the graph on purpose: the 8-bit moments are rebound every step.
            self.optimizer.step()
        counters = self.counters
        if counters is not None:
            counters.count("fwd", self.tokens)
            counters.count("bwd", self.tokens)
            counters.count("clip")
            counters.count("graph_replay")
            if self.model.keystore is not None:
                #: The capture body ran the store's Python once; a replay runs its
                #: kernels but not the `counters.count` calls. Report what one body did.
                counters.count("keystore_read", self.model.keystore.replayed_reads)
                counters.count("keystore_write", self.model.keystore.replayed_writes)
            if self.model.grad_checkpoint:
                #: A scan checkpoints every block of every slice, not the stack once.
                blocks = self.model.config.layers
                if self.model.config.loop_scan:
                    blocks *= self.model.loop_passes
                counters.count("ckpt_blocks", blocks)
            if self.model.loop_passes > 1:
                if self.model.config.loop_scan:
                    #: A scan replay runs the same P slice passes and the same carries the
                    #: captured python path did: the plan is static, so the count is exact.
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
            #: `nan_guard` is NOT counted here: the bad-step total lives on
            #: device (`_nan_steps`) and the trainer reports its delta at
            #: the next eval boundary via `boundary_values`.
            if self.ste_per_replay:
                counters.count("ternary_ste_bwd", self.ste_per_replay)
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
        #: The static buffers themselves, no host read: the next replay
        #: overwrites them, so a caller that needs the values past this
        #: step reads them through `boundary_values` at a boundary first.
        return StepResult(
            loss=self.loss.detach(),
            grad_norm=self.norm.detach(),
            tokens=self.tokens,
            bad_steps=self._bad.detach(),
        )
