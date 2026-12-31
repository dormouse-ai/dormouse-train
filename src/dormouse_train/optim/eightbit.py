"""Block-wise 8-bit AdamW (Dettmers et al. 2022).

AdamW keeps two fp32 moments per parameter: 8 bytes that outlive every step and, at
1B parameters, 9.2 GB of the device budget. The paper quantises each moment to int8
in blocks of 2048 with one fp32 absmax per block, so both moments cost 2.00 bytes per
parameter instead of 8 — a 4x cut, exact for sizes that are a multiple of the block and
proportionally worse for small tensors, which `state_bytes` reports rather than hides. A
step dequantises the block, applies the AdamW update, and quantises the new moments back.

WHICH ENGINE. There is one engine: the torch implementation below. It runs on CPU
and CUDA, which is what the numerical tests cover. A `bitsandbytes` arm existed but
was never reachable here (the package is not a dependency) and it dropped the decay
partition, so it was removed rather than kept untested.

EXACTNESS. The fp32 path is unchanged; this module only replaces the moment storage.
The decode is `code * absmax / 127`, the same symmetric range the paper uses.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, MutableMapping
from typing import Any

import torch
from torch import nn
from torch.optim import Optimizer

from ..config import Config
from .muon import BETAS, WEIGHT_DECAY
from .rowlr import GROWN_VOCAB, body_rate, checkpoint_rows, configure, scale_rows

__all__ = [
    "BLOCK_SIZE",
    "AdamW8Bit",
    "build_8bit",
    "quantize",
    "state_bytes",
    "take_8bit_steps",
]

#: Parameters per quantisation block; the paper's 2048.
BLOCK_SIZE = 2048

#: Symmetric int8 range.
QMAX = 127

#: Elements per batched update chunk. `_step_batched` holds six fp32 buffers of this
#: size at once (m, v, grad, denom, the new weight and one quantise row), so 16M
#: elements is 384 MB of transient against a card whose training peak is 9.76 GiB. The
#: cost is per chunk, not per element: 100 chunks put the whole step near 5,000 ATen
#: calls against the per-parameter loop's 122,082.
CHUNK_ELEMENTS = 16 << 20

#: Elements per offloaded update chunk (`offload_states`). The staging bound is the
#: point: int8 codes cost 2 bytes per element (8 MiB at 4M) and the fp32 transients
#: the chunked math already allocates (m, v, grad, denom, new weight, rounding
#: buffers) stay under ~150 MiB, so the whole staged step fits under 256 MiB of
#: device memory whatever the model size, at the price of one H2D/D2H round trip
#: per chunk over the pinned host state.
OFFLOAD_CHUNK_ELEMENTS = 4 << 20

#: AdamW8Bit steps since the last read; zeroed by `take_8bit_steps` and by
#: `reset_8bit_steps`, which the trainer calls when a run starts so a second run in one
#: process does not inherit the first one's count.
_8bit_steps = 0


def _padded(flat: torch.Tensor, block: int) -> torch.Tensor:
    """Pad `flat` with zeros to a whole number of blocks."""
    pad = (-flat.numel()) % block
    return flat if pad == 0 else torch.cat((flat, flat.new_zeros(pad)))


def stochastic_round_bf16_(dest: torch.Tensor, src: torch.Tensor) -> None:
    """Write the fp32 `src` into the bf16 `dest` with stochastic rounding.

    A bf16 master weight cannot take a 1e-5 Adam update: the step is a fraction of one
    ulp, and round-to-nearest drops most of them, so the shadow freezes while the loss
    says it is training (measured: 9.53 -> 9.33 in 200 steps at lr 1e-5, against
    fp32's 9.51 -> 6.38). Stochastic rounding picks the neighbouring grid point with
    probability equal to the residual, so the expected update is the fp32 one.

    The grid step is the low 16 mantissa bits of the fp32 bit pattern: bf16 keeps the
    top 16. `low` is the residual in those units, so one 16-bit uniform draw per
    element decides. Values are sign-magnitude, so `base` truncates toward zero and
    `base + 0x10000` is the next magnitude away from zero.
    """
    bits = src.view(torch.int32)
    low = bits & 0xFFFF
    base = bits - low
    pick = torch.randint_like(low, low=0, high=0x10000) < low
    dest.copy_((base + (pick.to(torch.int32) << 16)).view(torch.float32))


def _grad(param: nn.Parameter) -> torch.Tensor:
    """The parameter's gradient; the caller has already skipped a missing one."""
    grad = param.grad
    if grad is None:  # pragma: no cover - unreachable through the update
        raise RuntimeError(f"{param.shape} has no gradient")
    return grad


def _flat(view: torch.Tensor) -> torch.Tensor:
    """A parameter or gradient as one dimension."""
    return view.reshape(-1)


def _init_state(
    state: dict[str, Any], param: nn.Parameter, block: int, *, offload: bool = False
) -> None:
    """Allocate a parameter's zero moments, block-padded, at power-on.

    The codes are a whole number of blocks because that is the shape `quantize` returns;
    allocating the unpadded size here would make the first step grow them and the flat
    batched layout would not be block-aligned. The tail is never written. With
    `offload` the state lives in pinned host memory instead (pinned only when the
    parameter is on CUDA, where the copies are DMA; a CPU parameter's state is a
    plain CPU tensor and the staging copies are memcpy).
    """
    size = param.numel()
    padded = size + (-size) % block
    blocks = (size + block - 1) // block
    state["step"] = 0
    if offload:
        pin = param.device.type == "cuda"
        state["m"] = torch.zeros(padded, dtype=torch.int8, pin_memory=pin)
        state["v"] = torch.zeros(padded, dtype=torch.int8, pin_memory=pin)
        state["m_scale"] = torch.zeros(blocks, dtype=torch.float32, pin_memory=pin)
        state["v_scale"] = torch.zeros(blocks, dtype=torch.float32, pin_memory=pin)
    else:
        state["m"] = torch.zeros(padded, dtype=torch.int8, device=param.device)
        state["v"] = torch.zeros(padded, dtype=torch.int8, device=param.device)
        state["m_scale"] = torch.zeros(blocks, dtype=torch.float32, device=param.device)
        state["v_scale"] = torch.zeros(blocks, dtype=torch.float32, device=param.device)


def _chunked(params: list[nn.Parameter], block: int, budget: int) -> Iterable[list[nn.Parameter]]:
    """Split `params` into runs whose padded moments fit `budget` elements each."""
    chunk: list[nn.Parameter] = []
    total = 0
    for param in params:
        padded = param.numel() + (-param.numel()) % block
        if chunk and total + padded > budget:
            yield chunk
            chunk, total = [], 0
        chunk.append(param)
        total += padded
    if chunk:
        yield chunk


def _by_dtype(params: list[nn.Parameter]) -> Iterable[list[nn.Parameter]]:
    """Group `params` by dtype: the bf16 write-back rounds, the fp32 one does not."""
    groups: dict[torch.dtype, list[nn.Parameter]] = {}
    for param in params:
        groups.setdefault(param.dtype, []).append(param)
    yield from groups.values()


def _padded_sizes(sizes: list[int], block: int) -> list[int]:
    """Each size rounded up to a whole block."""
    return [size + (-size) % block for size in sizes]


def _slots(flat: torch.Tensor, sizes: list[int], padded: list[int]) -> list[torch.Tensor]:
    """One narrow view per parameter, at its block-aligned offset in `flat`."""
    out: list[torch.Tensor] = []
    offset = 0
    for size, pad in zip(sizes, padded, strict=False):
        out.append(flat.narrow(0, offset, size))
        offset += pad
    return out


def _lay_out(
    params: list[nn.Parameter], block: int, dtype: torch.dtype, device: torch.device
) -> tuple[torch.Tensor, list[torch.Tensor], list[int], list[int]]:
    """A zeroed block-aligned buffer with one slice per parameter.

    Every parameter owns a whole number of 2048-element blocks, and the unused tail is
    zero. That is the layout `_padded` already writes per tensor, so a flat buffer can
    be updated, quantised and split back without a per-parameter call. The slices are
    only the real elements: a copy into them leaves the tail zero, and a zero gradient
    tail leaves the moment tail at zero, which is the state a fresh `quantize` writes.
    """
    sizes = [p.numel() for p in params]
    padded = _padded_sizes(sizes, block)
    flat = torch.zeros(sum(padded), dtype=dtype, device=device)
    return flat, _slots(flat, sizes, padded), sizes, padded


def _quantise_into(
    flat: torch.Tensor,
    params: list[nn.Parameter],
    state: MutableMapping[torch.Tensor, Any],
    codes: str,
    scales: str,
    block: int,
    padded: list[int],
) -> None:
    """Write `flat`'s new moments and block scales back into the int8 state in place."""
    rows = flat.view(-1, block)
    scale = rows.abs().amax(dim=1) / QMAX
    scale.clamp_min_(torch.finfo(torch.float32).tiny)
    rounded = torch.round(rows / scale[:, None]).clamp_(-QMAX, QMAX).to(torch.int8)
    blocks = [pad // block for pad in padded]
    torch._foreach_copy_(
        [state[p][codes] for p in params], list(torch.split(rounded.reshape(-1), padded))
    )
    torch._foreach_copy_([state[p][scales] for p in params], list(torch.split(scale, blocks)))


def _quantise_to_host(
    flat: torch.Tensor,
    params: list[nn.Parameter],
    state: MutableMapping[torch.Tensor, Any],
    codes: str,
    scales: str,
    block: int,
    padded: list[int],
) -> None:
    """`_quantise_into`'s arithmetic, written back one parameter at a time into host
    state pinned on the CPU. The per-parameter `copy_` is the cross-device copy the
    batched path's `_foreach_copy_` is not relied on for; `non_blocking` queues the
    DMA and `_step_offloaded`'s closing synchronise makes the host state complete
    before `step` returns."""
    rows = flat.view(-1, block)
    scale = rows.abs().amax(dim=1) / QMAX
    scale.clamp_min_(torch.finfo(torch.float32).tiny)
    rounded = torch.round(rows / scale[:, None]).clamp_(-QMAX, QMAX).to(torch.int8).reshape(-1)
    offset = 0
    block_offset = 0
    for param, pad in zip(params, padded, strict=True):
        blocks = pad // block
        state[param][codes].copy_(rounded.narrow(0, offset, pad), non_blocking=True)
        state[param][scales].copy_(scale.narrow(0, block_offset, blocks), non_blocking=True)
        offset += pad
        block_offset += blocks


def _to_host(value: torch.Tensor, pin: bool) -> torch.Tensor:
    """Move a state tensor to host memory, pinned when its copies will be DMA."""
    if value.device.type == "cpu" and (not pin or value.is_pinned()):
        return value
    if pin:
        out = torch.empty(value.shape, dtype=value.dtype, pin_memory=True)
        out.copy_(value)
        return out
    return value.to("cpu")


def quantize(x: torch.Tensor, block: int = BLOCK_SIZE) -> tuple[torch.Tensor, torch.Tensor]:
    """Return int8 codes and one fp32 absmax per block for `x`, flattened."""
    rows = _padded(x.detach().reshape(-1).to(torch.float32), block).reshape(-1, block)
    scale = (rows.abs().amax(dim=1) / QMAX).clamp_min(torch.finfo(torch.float32).tiny)
    codes = torch.round(rows / scale[:, None]).clamp_(-QMAX, QMAX).to(torch.int8)
    return codes.reshape(-1), scale


def dequantize(codes: torch.Tensor, scale: torch.Tensor, block: int = BLOCK_SIZE) -> torch.Tensor:
    """Expand int8 `codes` back to fp32 with their block's absmax, flattened."""
    rows = _padded(codes.to(torch.float32), block).reshape(-1, block)
    return (rows * scale[:, None]).reshape(-1)


def state_bytes(optimizer: Optimizer) -> int:
    """Bytes the optimizer's state tensors occupy, whatever the engine."""
    total = 0
    for state in optimizer.state.values():
        for value in state.values():
            if torch.is_tensor(value):
                total += value.numel() * value.element_size()
    return total


class AdamW8Bit(Optimizer):
    """AdamW whose moments live as int8 blocks instead of fp32 tensors.

    The update is torch's AdamW, decoupled weight decay first; only the storage of
    `m` and `v` changes. `state_dict` round-trips the codes, the absmax table and the
    step, which is what makes a checkpoint resume the same trajectory.

    `offload_states` moves the int8 codes and fp32 scales to pinned host memory:
    device VRAM then holds only the weights, the gradients and one chunk's staged
    `OFFLOAD_CHUNK_ELEMENTS` of state (8 MiB of codes), at the price of an H2D/D2H
    round trip per chunk per step. The step is the batched arm's arithmetic run on
    staged buffers, so an offloaded run and a resident batched run agree bit for
    bit given the same rounding seed. It is incompatible with `mode="triton"` (the
    fused kernel dereferences device pointers into the state) and with CUDA-graph
    capture of the optimizer step (the copies are host-side); both are refused or
    bypassed rather than silently mis-run. State keys and shapes are unchanged, so
    checkpoints load across placements in either direction.
    """

    def __init__(
        self,
        params: Iterable[nn.Parameter] | Iterable[dict[str, Any]],
        lr: float = 1e-3,
        betas: tuple[float, float] = BETAS,
        eps: float = 1e-8,
        weight_decay: float = WEIGHT_DECAY,
        block_size: int = BLOCK_SIZE,
        mode: str = "batched",
        offload_states: bool = False,
    ) -> None:
        """Bind the AdamW numbers and refuse ones that would divide by zero."""
        if lr < 0.0:
            raise ValueError(f"lr={lr} is negative")
        if not 0.0 <= betas[0] < 1.0 or not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"betas={betas} must both be in [0, 1)")
        if block_size < 1:
            raise ValueError(f"block_size={block_size} is not a positive block")
        if mode not in ("loop", "batched", "triton"):
            raise ValueError(f"mode={mode!r} is not loop, batched or triton")
        if offload_states and mode == "triton":
            raise ValueError(
                "offload_states is incompatible with mode='triton': the fused kernel "
                "dereferences device pointers into the state; use mode='batched'"
            )
        defaults = {
            "lr": lr,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay,
            "block_size": block_size,
        }
        super().__init__(params, defaults)
        #: `loop` is the reference arm and the rollback, `batched` is the chunked
        #: `_foreach` update, `triton` is the one-kernel-per-parameter update.
        self.mode = mode
        #: When set, the moments live in pinned host memory and every step stages
        #: one bounded chunk onto the device and the updated codes back.
        self.offload_states = offload_states
        #: The grown token-table rows move at their own absolute rate; `configure` sets
        #: these three, and they stay inert when the table was never grown.
        self.row_lr = 0.0
        self.row_table: nn.Parameter | None = None
        self.row_from = GROWN_VOCAB
        self.row_cap = 0.0
        #: The median the cap was measured from; kept beside it so a resume can refuse
        #: a table whose recomputed median would move the clamp by more than 1%.
        self.row_median = 0.0
        self.row_saved = False
        self._coeff: torch.Tensor | None = None
        self._seed: torch.Tensor | None = None
        #: Device step index for `prepare`: written with a scalar-fill kernel
        #: (the value is a launch argument, not a copy from a host buffer).
        self._k64: torch.Tensor | None = None
        self._coeff_rows: list[torch.Tensor] = []
        self._seed_rows: list[torch.Tensor] = []
        #: Rounding seed for the Triton arm; fixed so a run is reproducible.
        self.seed = 0x5EED
        #: Cached launch buckets for the triton arm, keyed by `_bucket_sig`.
        #: Membership/hyperparameter changes rebuild them; per-step grad and
        #: state reallocations only refresh the pointer table inside them.
        self._buckets: list[dict[str, Any]] = []
        self._bucket_sig: Any = None

    def state_dict(self) -> dict[str, Any]:
        """The base moments plus the row clamp, so a resume keeps the same cap."""
        state = super().state_dict()
        if self.row_table is not None:
            state["row"] = {
                "row_from": self.row_from,
                "row_cap": self.row_cap,
                "row_median": self.row_median,
            }
        return state

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore the base moments and the row clamp written beside them.

        `Optimizer.load_state_dict` casts every state tensor to its parameter's
        dtype, so the int8 codes arrive as fp32 (or bf16) and a bf16 weight's
        fp32 scales arrive as bf16. The codes are exact small integers in
        either dtype, so cast the moments back to the layout `state_dict`
        wrote; the triton arm addresses them through typed int8/fp32 pointers
        and would read the widened storage as codes. Scales keep the widened
        values (the rounding the cast already applied), in fp32.
        """
        row = state_dict.get("row")
        if isinstance(row, dict):
            self.row_from = int(row["row_from"])
            self.row_cap = float(row["row_cap"])
            self.row_median = float(row["row_median"])
            self.row_saved = True
        super().load_state_dict(state_dict)
        layout = (
            ("m", torch.int8),
            ("v", torch.int8),
            ("m_scale", torch.float32),
            ("v_scale", torch.float32),
        )
        for state in self.state.values():
            for key, dtype in layout:
                value = state.get(key)
                if torch.is_tensor(value) and value.dtype != dtype:
                    state[key] = value.to(dtype)
        if self.offload_states:
            #: The base loader cast the state onto each parameter's device; an
            #: offloaded instance's moments belong on the host, pinned when the
            #: parameter is on CUDA. Keys and shapes are the resident ones.
            for param, state in self.state.items():
                pin = torch.is_tensor(param) and param.device.type == "cuda"
                for key, _dtype in layout:
                    value = state.get(key)
                    if torch.is_tensor(value):
                        state[key] = _to_host(value, pin)

    @torch.no_grad()
    def materialize(self) -> None:
        """Allocate every parameter's zero state without stepping the moments.

        The body-only graph runs its first optimizer step after the capture, when the
        graph's private pool already holds the step's transients. Allocating 8 bytes per
        parameter for the two int8 moments in that moment fragmented a 15.5 GiB card
        into an OOM. Allocating them up front, in one pass, leaves `step=0` and zeros, so
        the first real step's bias correction and values are unchanged.
        """
        for group in self.param_groups:
            block = int(group["block_size"])
            for param in group["params"]:
                if param.grad is None or param in self.state:
                    continue
                self.state[param] = {}
                _init_state(self.state[param], param, block, offload=self.offload_states)

    @torch.no_grad()
    def step(  # type: ignore[override]
        self, closure: Callable[[], torch.Tensor] | None = None
    ) -> torch.Tensor | None:
        """Apply one AdamW step, re-quantising the moments afterwards."""
        global _8bit_steps
        _8bit_steps += 1
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        before = None
        if self.row_table is not None:
            before = checkpoint_rows(self.row_table, self.row_from)
        if self.offload_states:
            self._step_offloaded()
        elif self.mode == "triton":
            self._step_fused()
        elif self.mode == "batched":
            self._step_batched()
        else:
            self._step_per_parameter()
        if self.row_table is not None and self.row_lr:
            #: Relative to the schedule's current body rate, so the rows keep their own
            #: absolute rate while the body decays.
            rate = body_rate(self)
            scale_rows(
                self.row_table,
                self.row_from,
                before,
                self.row_lr / rate if rate > 0 else 1.0,
                self.row_cap,
            )
        return loss

    @torch.no_grad()
    def _ready(self, param: nn.Parameter, block: int) -> dict[str, Any]:
        """Return a parameter's state, allocating or block-padding it once."""
        state: dict[str, Any] = self.state[param]
        if not state:
            _init_state(state, param, block, offload=self.offload_states)
        elif state["m"].numel() != param.numel() + (-param.numel()) % block:
            #: A checkpoint written before the codes were block-padded resumes at
            #: `size`; grow it once so the flat layouts stay aligned.
            state["m"] = _padded(state["m"], block)
            state["v"] = _padded(state["v"], block)
        return state

    @torch.no_grad()
    def _step_per_parameter(self) -> None:
        """The reference arm: every parameter's whole update in its own ATen calls."""
        for group in self.param_groups:
            lr = float(group["lr"])
            beta1, beta2 = group["betas"]
            eps = float(group["eps"])
            decay = float(group["weight_decay"])
            block = int(group["block_size"])
            for param in group["params"]:
                if param.grad is None:
                    continue
                grad = param.grad
                if grad.is_sparse:
                    raise RuntimeError("AdamW8Bit does not support sparse gradients")
                state = self.state[param]
                size = param.numel()
                if not state:
                    _init_state(state, param, block)
                state["step"] += 1
                k = int(state["step"])
                m = dequantize(state["m"], state["m_scale"], block)[:size].reshape_as(param)
                v = dequantize(state["v"], state["v_scale"], block)[:size].reshape_as(param)
                m.mul_(beta1).add_(grad.to(torch.float32), alpha=1.0 - beta1)
                v.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
                bias1 = 1.0 - beta1**k
                bias2 = 1.0 - beta2**k
                denom = (v.sqrt() / bias2**0.5).add_(eps)
                if param.dtype == torch.bfloat16:
                    #: The master weight is bf16, so the step has to land on its grid
                    #: without losing the sub-ulp part. Decay and the Adam update are
                    #: applied in fp32, then written back with stochastic rounding.
                    new = param.detach().float()
                    if decay:
                        new.mul_(1.0 - lr * decay)
                    new.addcdiv_(m, denom, value=-lr / bias1)
                    stochastic_round_bf16_(param, new)
                else:
                    if decay:
                        param.mul_(1.0 - lr * decay)
                    param.addcdiv_(m, denom, value=-lr / bias1)
                state["m"], state["m_scale"] = quantize(m, block)
                state["v"], state["v_scale"] = quantize(v, block)

    @torch.no_grad()
    def _step_batched(self) -> None:
        """Apply the step to chunks of parameters, one `_foreach` call per operation.

        The arithmetic is the per-parameter loop's: the same dequantise, the same
        in-place moment update, the same bias correction, the same stochastic-rounding
        write-back and the same `round(clamp(x / absmax))` encode. Only the number of
        ATen calls changes, because a chunk of parameters is one call instead of a
        thousand. `CHUNK_ELEMENTS` bounds the fp32 transients.
        """
        for group in self.param_groups:
            lr = float(group["lr"])
            beta1, beta2 = group["betas"]
            eps = float(group["eps"])
            decay = float(group["weight_decay"])
            block = int(group["block_size"])
            #: Bias correction is per parameter, so a parameter that missed a step keeps
            #: its own count: bucket on the post-increment count and chunk inside a bucket.
            by_step: dict[int, list[nn.Parameter]] = {}
            for param in group["params"]:
                grad = param.grad
                if grad is None:
                    continue
                if grad.is_sparse:
                    raise RuntimeError("AdamW8Bit does not support sparse gradients")
                state = self._ready(param, block)
                state["step"] = int(state["step"]) + 1
                by_step.setdefault(int(state["step"]), []).append(param)
            for k in sorted(by_step):
                for same_dtype in _by_dtype(by_step[k]):
                    for chunk in _chunked(same_dtype, block, CHUNK_ELEMENTS):
                        self._update_chunk(chunk, k, lr, beta1, beta2, eps, decay, block)

    @torch.no_grad()
    def _update_chunk(
        self,
        params: list[nn.Parameter],
        k: int,
        lr: float,
        beta1: float,
        beta2: float,
        eps: float,
        decay: float,
        block: int,
    ) -> None:
        """The whole update for one block-aligned chunk, in a fixed number of calls."""
        state = self.state
        device = params[0].device
        codes_m = torch.cat([state[p]["m"] for p in params])
        codes_v = torch.cat([state[p]["v"] for p in params])
        scale_m = torch.cat([state[p]["m_scale"] for p in params])
        scale_v = torch.cat([state[p]["v_scale"] for p in params])
        m = (codes_m.view(-1, block).to(torch.float32) * scale_m[:, None]).reshape(-1)
        v = (codes_v.view(-1, block).to(torch.float32) * scale_v[:, None]).reshape(-1)
        grad, grad_slots, sizes, padded = _lay_out(params, block, torch.float32, device)
        torch._foreach_copy_(grad_slots, [_flat(_grad(p)) for p in params])
        m.mul_(beta1).add_(grad, alpha=1.0 - beta1)
        v.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
        denom = torch.sqrt(v)
        denom.div_((1.0 - beta2**k) ** 0.5)
        denom.add_(eps)
        rate = -lr / (1.0 - beta1**k)
        if params[0].dtype == torch.bfloat16:
            #: The master weight is bf16, so the step has to land on its grid without
            #: losing the sub-ulp part: decay and update in fp32, then stochastic
            #: rounding back.
            new, _, _, _ = _lay_out(params, block, torch.float32, device)
            torch._foreach_copy_(_slots(new, sizes, padded), [p.view(-1) for p in params])
            if decay:
                new.mul_(1.0 - lr * decay)
            new.addcdiv_(m, denom, value=rate)
            bits = new.view(torch.int32)
            low = bits & 0xFFFF
            pick = torch.randint(0, 0x10000, low.shape, dtype=torch.int32, device=device) < low
            #: `(bits - low)` truncates toward zero because the pattern is sign-magnitude;
            #: `+ 0x10000` is the next magnitude away from zero. Writing that fp32 through
            #: bf16 is exact: its low 16 bits are zero by construction.
            rounded = (bits - low) + (pick.to(torch.int32) << 16)
            torch._foreach_copy_(
                [p.view(-1) for p in params], _slots(rounded.view(torch.float32), sizes, padded)
            )
        else:
            flat_params = [p.view(-1) for p in params]
            if decay:
                torch._foreach_mul_(flat_params, 1.0 - lr * decay)
            torch._foreach_addcdiv_(
                flat_params, _slots(m, sizes, padded), _slots(denom, sizes, padded), value=rate
            )
        _quantise_into(m, params, state, "m", "m_scale", block, padded)
        _quantise_into(v, params, state, "v", "v_scale", block, padded)

    @torch.no_grad()
    def _step_offloaded(self) -> None:
        """The batched step with the moments staged from host memory, chunk by chunk.

        Grouping, per-parameter step counts and chunk arithmetic are `_step_batched`
        and `_update_chunk`'s; only where the codes live differs. One device
        synchronise closes the step so the queued D2H copies have landed in the
        pinned host state before `step` returns and anything reads it.
        """
        on_cuda = False
        for group in self.param_groups:
            lr = float(group["lr"])
            beta1, beta2 = group["betas"]
            eps = float(group["eps"])
            decay = float(group["weight_decay"])
            block = int(group["block_size"])
            by_step: dict[int, list[nn.Parameter]] = {}
            for param in group["params"]:
                grad = param.grad
                if grad is None:
                    continue
                if grad.is_sparse:
                    raise RuntimeError("AdamW8Bit does not support sparse gradients")
                on_cuda = on_cuda or param.device.type == "cuda"
                state = self._ready(param, block)
                state["step"] = int(state["step"]) + 1
                by_step.setdefault(int(state["step"]), []).append(param)
            for k in sorted(by_step):
                for same_dtype in _by_dtype(by_step[k]):
                    for chunk in _chunked(same_dtype, block, OFFLOAD_CHUNK_ELEMENTS):
                        self._update_chunk_offloaded(chunk, k, lr, beta1, beta2, eps, decay, block)
        if on_cuda:
            torch.cuda.synchronize()

    @torch.no_grad()
    def _update_chunk_offloaded(
        self,
        params: list[nn.Parameter],
        k: int,
        lr: float,
        beta1: float,
        beta2: float,
        eps: float,
        decay: float,
        block: int,
    ) -> None:
        """One staged chunk: H2D the codes, run `_update_chunk`'s math verbatim on
        device, D2H the re-quantised codes into the host state.

        The staging buffers are `empty` flat tensors the codes are copied into at
        their block-aligned offsets; the padded tails arrive as the zeros the
        resident state already holds there. Chunk composition is `_chunked`'s at
        `OFFLOAD_CHUNK_ELEMENTS`, so the bf16 stochastic-rounding draw covers the
        same padded shape as the resident batched chunk it mirrors.
        """
        state = self.state
        device = params[0].device
        sizes = [p.numel() for p in params]
        padded = _padded_sizes(sizes, block)
        blocks = [pad // block for pad in padded]
        codes_m = torch.empty(sum(padded), dtype=torch.int8, device=device)
        codes_v = torch.empty(sum(padded), dtype=torch.int8, device=device)
        scale_m = torch.empty(sum(blocks), dtype=torch.float32, device=device)
        scale_v = torch.empty(sum(blocks), dtype=torch.float32, device=device)
        offset = 0
        for param, pad in zip(params, padded, strict=True):
            codes_m.narrow(0, offset, pad).copy_(state[param]["m"], non_blocking=True)
            codes_v.narrow(0, offset, pad).copy_(state[param]["v"], non_blocking=True)
            offset += pad
        offset = 0
        for param, pad in zip(params, blocks, strict=True):
            scale_m.narrow(0, offset, pad).copy_(state[param]["m_scale"], non_blocking=True)
            scale_v.narrow(0, offset, pad).copy_(state[param]["v_scale"], non_blocking=True)
            offset += pad
        m = (codes_m.view(-1, block).to(torch.float32) * scale_m[:, None]).reshape(-1)
        v = (codes_v.view(-1, block).to(torch.float32) * scale_v[:, None]).reshape(-1)
        grad, grad_slots, sizes, padded = _lay_out(params, block, torch.float32, device)
        torch._foreach_copy_(grad_slots, [_flat(_grad(p)) for p in params])
        m.mul_(beta1).add_(grad, alpha=1.0 - beta1)
        v.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
        denom = torch.sqrt(v)
        denom.div_((1.0 - beta2**k) ** 0.5)
        denom.add_(eps)
        rate = -lr / (1.0 - beta1**k)
        if params[0].dtype == torch.bfloat16:
            new, _, _, _ = _lay_out(params, block, torch.float32, device)
            torch._foreach_copy_(_slots(new, sizes, padded), [p.view(-1) for p in params])
            if decay:
                new.mul_(1.0 - lr * decay)
            new.addcdiv_(m, denom, value=rate)
            bits = new.view(torch.int32)
            low = bits & 0xFFFF
            pick = torch.randint(0, 0x10000, low.shape, dtype=torch.int32, device=device) < low
            rounded = (bits - low) + (pick.to(torch.int32) << 16)
            torch._foreach_copy_(
                [p.view(-1) for p in params], _slots(rounded.view(torch.float32), sizes, padded)
            )
        else:
            flat_params = [p.view(-1) for p in params]
            if decay:
                torch._foreach_mul_(flat_params, 1.0 - lr * decay)
            torch._foreach_addcdiv_(
                flat_params, _slots(m, sizes, padded), _slots(denom, sizes, padded), value=rate
            )
        _quantise_to_host(m, params, state, "m", "m_scale", block, padded)
        _quantise_to_host(v, params, state, "v", "v_scale", block, padded)

    @torch.no_grad()
    def _scalars(self) -> None:
        """Allocate the replayable scalars once: three fp32 per group and one seed.

        Rebuilt only when the param-group count changes; the row views the
        fused buckets hold are re-aimed by dropping the bucket cache, whose
        signature cannot see a buffer swap.
        """
        rows = len(self.param_groups)
        if self._coeff is not None and self._coeff.shape[0] == rows:
            return
        device = self.param_groups[0]["params"][0].device
        self._coeff = torch.zeros((rows, 3), dtype=torch.float32, device=device)
        self._seed = torch.zeros(rows, dtype=torch.int32, device=device)
        self._k64 = torch.zeros((), dtype=torch.float64, device=device)
        self._coeff_rows = list(self._coeff)
        self._seed_rows = list(self._seed)
        self._buckets = []
        self._bucket_sig = None

    @torch.no_grad()
    def prepare(self, k: int) -> None:
        """Write the coefficients a replay reads for step `k`.

        `[value, sqrt_bias2, keep]` is `-lr / (1 - beta1**k)`, `(1 - beta2**k) ** 0.5`
        and `1 - lr * decay`, all computed in double and rounded to fp32 once. They live
        in device memory rather than in kernel arguments because a captured graph bakes
        its arguments in: the host calls this before a replay and the replay sees the
        new step. The rounding seed moves with `k` for the same reason.

        No host-to-device copy: the buffers are allocated once (`_scalars`) and
        the values are computed on device from a scalar-fill step index plus
        the groups' host hyper-parameters, which enter as launch immediates.
        The old pinned staging copy was blocking on purpose (an async copy
        could still read the buffer when the next `prepare` overwrote it);
        computing on device removes the copy and the hazard together. On CPU
        the float64 pow is the same libm call the host version made, so the
        fp32 coefficients are bitwise the old ones; on CUDA the double pow
        can differ by an ulp before the fp32 rounding.
        """
        if k <= 0:
            raise ValueError(f"prepare(k={k}): bias correction needs a step k >= 1")
        self._scalars()
        assert self._coeff is not None and self._seed is not None and self._k64 is not None
        self._k64.fill_(float(k))
        for i, group in enumerate(self.param_groups):
            lr = float(group["lr"])
            beta1, beta2 = group["betas"]
            decay = float(group["weight_decay"])
            self._coeff[i, 0].copy_((-lr) / (1.0 - beta1**self._k64))
            self._coeff[i, 1].copy_((1.0 - beta2**self._k64) ** 0.5)
            self._coeff[i, 2].fill_(1.0 - lr * decay)
            self._seed[i].fill_(self.seed ^ (k * 0x9E3779B1 & 0x7FFFFFFF))

    @torch.no_grad()
    def _launch_fused(self) -> None:
        """One Triton launch per bucket, reading the scalars `prepare` wrote.

        A bucket groups parameters by param group, dtype, device, betas, eps,
        decay and block size, and its kernel dereferences a per-block pointer
        table into each parameter's own weight, grad and state allocations.
        State layout and `state_dict` are untouched, the per-parameter salt
        keeps the rounding stream identical, and parameters the batched
        kernel cannot address keep the per-parameter launch below. This is
        the capturable unit: the buckets are built on the warmup call, the
        same contract `_ready` already had, so a graph that records this
        replays the same buffers and makes no host write. `prepare` stays
        outside the capture, the way `set_lr` does for the body graph.
        """
        from .eightbit_triton import (
            bucket_specs,
            build_bucket,
            launch,
            launch_batched,
            refresh_bucket,
        )

        order, specs, fallbacks = bucket_specs(self.param_groups, self._ready)
        signature = tuple(
            (key, tuple((id(entry[0]), entry[3], entry[0].numel()) for entry in specs[key]))
            for key in order
        )
        if signature != self._bucket_sig:
            self._buckets = []
            for key in order:
                gi, _dtype, _device, beta1, beta2, eps, decayed, _block = key
                self._buckets.append(
                    build_bucket(
                        specs[key],
                        self._coeff_rows[gi],
                        self._seed_rows[gi],
                        beta1=beta1,
                        beta2=beta2,
                        eps=eps,
                        decayed=decayed,
                    )
                )
            self._bucket_sig = signature
        else:
            for bucket, key in zip(self._buckets, order, strict=True):
                refresh_bucket(bucket, specs[key])
        for bucket in self._buckets:
            launch_batched(bucket)
        for param, grad, state, gi, beta1, beta2, eps, decay, salt in fallbacks:
            launch(
                param,
                grad,
                state,
                self._coeff_rows[gi],
                self._seed_rows[gi],
                beta1=beta1,
                beta2=beta2,
                eps=eps,
                decay=decay,
                salt=salt,
            )

    @torch.no_grad()
    def _step_fused(self) -> None:
        """Advance every parameter by one Triton kernel each.

        A group's three coefficients are one buffer, so every parameter in the step must
        share a bias correction. A parameter that missed a step would need its own, and
        the chunked arm handles that case; a normal step has one count for all of them.
        """
        steps: set[int] = set()
        for group in self.param_groups:
            for param in group["params"]:
                if param.grad is None:
                    continue
                if param.grad.is_sparse:
                    raise RuntimeError("AdamW8Bit does not support sparse gradients")
                state = self.state[param]
                steps.add(int(state["step"]) + 1 if state else 1)
        if len(steps) != 1:
            self._step_batched()
            return
        k = steps.pop()
        for group in self.param_groups:
            block = int(group["block_size"])
            for param in group["params"]:
                if param.grad is None:
                    continue
                self._ready(param, block)["step"] = k
        self.prepare(k)
        self._launch_fused()


def reset_8bit_steps() -> None:
    """Clear the process-wide counter at the start of a run."""
    global _8bit_steps
    _8bit_steps = 0


def take_8bit_steps() -> int:
    """Return and reset the number of AdamW8Bit steps since the previous read."""
    global _8bit_steps
    seen = _8bit_steps
    _8bit_steps = 0
    return seen


def build_8bit(model: nn.Module, config: Config, *, offload_states: bool = False) -> Optimizer:
    """Build the same AdamW that `build_optimizer` builds, with 8-bit moments.

    The arm is meant to be a drop-in for AdamW, so the betas and the decay partition come
    from the same two definitions; a different beta2 or a decayed token table would make the
    comparison measure the recipe rather than the quantisation.
    """
    from .adana import decay_groups
    from .muon import ADAMW_BETAS, WEIGHT_DECAY

    decay, no_decay = decay_groups(model)
    groups: list[dict[str, Any]] = [
        {"params": decay, "weight_decay": WEIGHT_DECAY},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    #: Only the live set: a frozen parameter takes no state, and the whole point of a
    #: frozen slice is that most of the model must not be walked by the optimizer.
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError(
            "the optimizer was handed a model with no trainable parameter: "
            "train.trainable selected a slice that matches nothing"
        )
    device = params[0].device
    #: The Triton arm is the measured fast path (0.05 s against the loop's 1.5 s at the
    #: 1.605B shape). The CPU path stays on the reference loop: it is the arm the
    #: numerical tests compare against, and it is not what the card is waiting for.
    mode = "loop"
    if offload_states:
        #: The fused arm dereferences device state pointers; an offloaded state
        #: has none, so the staged batched arm is the offloaded engine.
        mode = "batched" if device.type == "cuda" else "loop"
    elif device.type == "cuda":
        try:
            import triton  # noqa: F401
        except ImportError:
            mode = "batched"
        else:
            mode = "triton"
    optimizer = AdamW8Bit(
        groups, lr=config.train.lr, betas=ADAMW_BETAS, mode=mode, offload_states=offload_states
    )
    configure(optimizer, model, config.train.row_lr)
    return optimizer
