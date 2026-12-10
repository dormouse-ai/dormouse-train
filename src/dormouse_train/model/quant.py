"""Ternary weights trained from step zero: a learnable scale and a straight-through read.

THE FORWARD READS CODES, NEVER THE SHADOW. A ternarised matrix is `scale · t` with
`t ∈ {-1, 0, +1}` and `t = round(w / mean|w|)` clipped. `w` stays fp32 as the
optimizer's shadow; the matmul sees `scale · t`, so no fp32 weight value reaches the
GEMM. The boundary is `mean|w|` under `detach`, so growing the scale changes the
magnitude of the code, never the codes themselves.

THE SCALE IS LEARNABLE. `round` has zero gradient almost everywhere, and a detached
`mean|w|` scale shrinks a Gaussian draw about six times. The scale is initialised so
the ternary read has the fp32 shadow's own RMS, which keeps the block's activation
statistics where the dense draw put them, and then trains as a scalar.

THE STRAIGHT-THROUGH ESTIMATOR. The backward passes the incoming gradient to the
shadow unchanged and `Σ grad·t` to the scale. The shadow therefore receives exactly
the gradient a dense matrix holding the same ternary values would receive; the
forward, not the backward, is where the quantisation lives.

WHY A CLASS SWAP, NOT A CONSTRUCTOR FLAG. `Block` builds the same dense modules in
both arms and `native_ternarize` swaps their class afterwards. The draw, and a
checkpoint's loaded values, survive the swap; only the scale parameter is added.
The tied head lives outside the blocks and is never swapped: ternarising the token
table would quantise the logits' matrix and the embedding together.
"""

from __future__ import annotations

from typing import Any, cast

import torch
from torch import nn
from torch.nn import functional

from . import lowbit_mm, packed, scalars

__all__ = [
    "NativeTernaryLinear",
    "cached_ternarized",
    "current_width",
    "deferred_scale",
    "native_ternarize",
    "note_ste_backward",
    "prepare",
    "refresh_scales",
    "scale_for_rms",
    "scale_grads",
    "set_code_cache",
    "set_width",
    "take_ste_backward",
    "ternarized",
    "ternary_codes",
    "width_quantized",
]

#: Straight-through backwards issued since the last read; zeroed by `take_ste_backward`.
_ste_backward = 0

#: Reuse one ternary code per weight across the scan's slices. Off while a CUDA graph
#: records, because the captured step has to contain the code kernels it replays.
_code_cache = True

#: Whether the scale gradient is deferred to `scale_grads` after the backward. Every
#: ternarised matrix is the same operation on a different shape, so the per-weight
#: `(grad·code).sum()` is one `_foreach_mul` plus one `_foreach_powsum` for all of them.
_deferred = False

#: Decision boundary for the ternary code. `absmean` is BitNet's, `gaussian` is the
#: MSE-optimal boundary for a Gaussian weight, measured at +1.5 dB SQNR on our matrices.
_THRESHOLD_MODE = "absmean"

#: The width an annealed body reads. `2` is the shipped ternary arm and the default, so a
#: model without a schedule is unchanged; `3` and `4` read the uniform per-row code.
_width = 2


def set_width(bits: int) -> None:
    """Set the weight width every ternarised projection reads; refuse a width we cannot read."""
    global _width
    if bits not in (2, 3, 4):
        raise ValueError(f"weight width {bits} is not 2, 3 or 4")
    _width = bits


def current_width() -> int:
    """Return the width in force, so a journal can prove which one ran."""
    return _width


def _threshold(shadow: torch.Tensor) -> torch.Tensor:
    """Return the code boundary from the shadow's own magnitude, detached.

    The boundary must not move with the learnable scale: if it did, multiplying the
    scale by two would shift the codes as well as their magnitude.
    """
    if _THRESHOLD_MODE == "gaussian":
        #: For a three-level quantiser on a Gaussian, the MSE-optimal decision boundary is
        #: 0.612 sigma and the level is 1.225 sigma; BitNet's mean absolute value is
        #: 0.798 sigma, which zeroes a third more weights than the optimum.
        return (
            shadow.detach().std().clamp_min(scalars.scalar(1e-8, shadow))
            * scalars.scalar(0.6120, shadow)
        ).reshape(())
    return shadow.detach().abs().mean().clamp_min(scalars.scalar(1e-8, shadow))


def set_threshold_mode(mode: str) -> None:
    """Choose the ternary decision boundary: `absmean` (BitNet) or `gaussian` (optimal)."""
    global _THRESHOLD_MODE
    if mode not in ("absmean", "gaussian"):
        raise ValueError(f"threshold mode {mode!r} is not absmean or gaussian")
    _THRESHOLD_MODE = mode


def threshold_mode() -> str:
    """Return the boundary in force, so a packed-code cache can key on it."""
    return _THRESHOLD_MODE


def scale_for_rms(shadow: torch.Tensor) -> torch.Tensor:
    """Return the scale whose ternary read has the shadow's fp32 RMS at init.

    A plain `mean|x|` init would shrink a Gaussian factor about six times after
    rounding, which moves every activation statistic on step 0. Restoring the RMS
    keeps the dense draw's variance contract while the scale stays trainable.
    """
    with torch.no_grad():
        threshold = _threshold(shadow)
        if _THRESHOLD_MODE == "gaussian":
            level = shadow.detach().std().clamp_min(scalars.scalar(1e-8, shadow)) * scalars.scalar(
                1.2247, shadow
            )
            return level.reshape(()).clone()
        t = (shadow / threshold).round().clamp(-1, 1)
        code_rms = t.square().mean().sqrt().clamp_min(scalars.scalar(1e-8, shadow))
        return (shadow.square().mean().sqrt() / code_rms).reshape(()).clone()


class _TernarySTE(torch.autograd.Function):
    """Forward `scale·code`; straight-through to the shadow, real gradient to scale.

    The code is an input, not something the forward recomputes: it is a constant for a
    given shadow, so `ternarized` can hand the same one to every slice of a scan.
    """

    @staticmethod
    def forward(shadow: torch.Tensor, scale: torch.Tensor, code: torch.Tensor) -> torch.Tensor:
        """Return the ternary read; no fp32 shadow value reaches the matmul."""
        return scale * code

    @staticmethod
    def setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
        """Save the code for the scale gradient, unless a step defers that to one pass.

        Without `save_for_backward` `torch.func.jvp` refuses the ternarised projection,
        which blocks every Jacobian measurement on a quantised model. During a training
        step the deferred path returns no scale gradient from this node, so the code is
        not needed after the forward and keeping it would hold one weight-sized bf16
        tensor per projection through the whole backward (3.2 GiB at the 3B shape).
        """
        if not _deferred:
            ctx.save_for_backward(inputs[2])

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None, None]:
        """Pass `grad` to the shadow unchanged and `Σ grad·code` to the learnable scale."""
        global _ste_backward
        _ste_backward += 1
        if _deferred:
            #: `scale_grads` reads the accumulated shadow instead of this use's grad: the
            #: sum is linear, so the total over every use is the same number.
            return grad, None, None
        (code,) = ctx.saved_tensors
        return grad, (grad * code).sum(), None


def ternary_codes(shadow: torch.Tensor) -> torch.Tensor:
    """Return the detached code `{-1, 0, +1}` the forward reads for this shadow."""
    if _THRESHOLD_MODE == "gaussian":
        detached = shadow.detach()
        sigma = detached.std().clamp_min(scalars.scalar(1e-8, shadow))
        return torch.sign(detached) * (detached.abs() > scalars.scalar(0.6120, shadow) * sigma).to(
            detached.dtype
        )
    return (
        (shadow.detach() / _threshold(shadow))
        .round()
        .maximum(scalars.scalar(-1.0, shadow))
        .minimum(scalars.scalar(1.0, shadow))
    )


def ternarized(shadow: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Return the only forward read of a ternarised matrix: `scale·{-1,0,+1}`."""
    return cast("torch.Tensor", _TernarySTE.apply(shadow, scale, ternary_codes(shadow)))


class _WidthSTE(torch.autograd.Function):
    """Forward a wider uniform code; straight-through to the shadow.

    The 3- and 4-bit reads cannot pass through `_TernarySTE`, whose alphabet is three
    levels; they get the same contract in their own node. The backward reports itself to
    the same counter, so a width change that quietly detaches the shadow is a missing
    `ternary_ste_bwd` report instead of a silent stop.
    """

    @staticmethod
    def forward(shadow: torch.Tensor, code: torch.Tensor, step: torch.Tensor) -> torch.Tensor:
        """Return `code·step`; the fp32 shadow itself reaches no GEMM."""
        return code * step

    @staticmethod
    def setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
        """Save nothing: the shadow receives the incoming gradient unchanged."""

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, None, None]:
        """Pass `grad` to the shadow, the straight-through estimator at every width."""
        note_ste_backward()
        return grad, None, None


def _uniform_codes(shadow: torch.Tensor, bits: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the per-row symmetric uniform code and step for `bits` bits."""
    qmax = (1 << (bits - 1)) - 1
    rows = shadow.detach().reshape(-1, shadow.shape[-1])
    step = rows.abs().mean(dim=1, keepdim=True).clamp_min(scalars.scalar(1e-8, shadow)) / qmax
    code = (rows / step).round().clamp(-qmax, qmax)
    return code.reshape(shadow.shape), step.reshape(*shadow.shape[:-1], 1)


def width_quantized(shadow: torch.Tensor, bits: int) -> torch.Tensor:
    """Return the `bits`-wide read of a shadow, with a straight-through backward.

    Four and three bits read a per-row absmean step and symmetric uniform levels; the
    three-level alphabet cannot express either grid. Two bits is the shipped ternary
    read and stays in `ternarized`, where the learnable scale lives.
    """
    if bits == 2:
        raise ValueError("width_quantized is the 3- and 4-bit read; two bits is ternarized")
    code, step = _uniform_codes(shadow, bits)
    return cast("torch.Tensor", _WidthSTE.apply(shadow, code, step))


def refresh_scales(model: nn.Module) -> int:
    """Re-derive every ternary layer's learnable scale from its shadow; return the count.

    A width change re-reads the shadow with a new alphabet, so the scale fitted to the
    previous read no longer matches. `scale_for_rms` is the same rule that initialises the
    ternary arm: it makes the read's RMS the shadow's, which is what the tail needs at the
    moment it takes over.
    """
    count = 0
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, NativeTernaryLinear):
                module.scale.copy_(scale_for_rms(module.weight))
                count += 1
    return count


def set_code_cache(enabled: bool) -> None:
    """Turn the per-step code cache off around a CUDA graph capture."""
    global _code_cache
    _code_cache = bool(enabled)


def cached_read(
    module: nn.Module, slot: str, deps: tuple[torch.Tensor, ...], build: Any, force: bool = False
) -> torch.Tensor:
    """Return `build()` once per weight version and hand the same tensor back after.

    A decode step reads the same weights as the step before it, so the dequantised
    read is a constant of the weights, not a per-token cost: block 0 alone pays ~10
    kernels and an 8-level nearest-rounding search over every weight, and the INT4
    path paid it 72 times per token before this cache existed. The optimizer bumps
    `_version` on every update, and a new tensor object forces a rebuild even if the
    version matches, so nothing stale survives a step.
    """
    if not _code_cache and not force:
        return cast(torch.Tensor, build())
    cache = cast(dict[str, tuple[Any, ...]], module.__dict__.setdefault("_reads", {}))
    entry = cache.get(slot)
    if force:
        entry = None
    stamps = tuple(tensor._version for tensor in deps)
    if entry is not None and entry[0] is deps[0] and entry[1] == stamps:
        return cast(torch.Tensor, entry[2])
    value = build()
    cache[slot] = (deps[0], stamps, value)
    return cast(torch.Tensor, value)


def cached_ternarized(
    module: nn.Module, slot: str, shadow: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """`ternarized`, with one code per weight version reused across the scan's slices.

    The weights cannot change inside one forward/backward, so the scan's passes read the
    code one pass builds. The tensor's version counter is its in-place update marker: the
    optimizer step bumps it and the next call re-codes. The straight-through node is
    still built per call, so the shadow's gradient accumulates over every use.
    """
    if not _code_cache:
        return ternarized(shadow, scale)
    cache = cast(
        dict[str, tuple[torch.Tensor, int, str, torch.Tensor]],
        module.__dict__.setdefault("_codes", {}),
    )
    _register(module, slot, shadow, scale)
    entry = cache.get(slot)
    if (
        entry is not None
        and entry[0] is shadow
        and entry[1] == shadow._version
        and entry[2] == _THRESHOLD_MODE
    ):
        code = entry[3]
    else:
        code = ternary_codes(shadow)
        cache[slot] = (shadow, shadow._version, _THRESHOLD_MODE, code)
    if torch.is_grad_enabled():
        return cast("torch.Tensor", _TernarySTE.apply(shadow, scale, code))
    #: Inferring: the read itself is reusable, so the multiply runs once per version.
    return cached_read(module, slot + "/read", (shadow, scale), lambda: scale * code)


def _register(module: nn.Module, slot: str, shadow: torch.Tensor, scale: torch.Tensor) -> None:
    """Remember which tensors `prepare` must re-code, so a step does not discover them."""
    module.__dict__.setdefault("_code_slots", {})[slot] = (shadow, scale)


def prepare(model: nn.Module) -> int:
    """Re-code every ternary weight once, before the step's projections read it.

    A CUDA graph replays kernels, so the Python cache `cached_ternarized` keeps cannot
    follow a replay's optimizer update: the graph has to contain the code kernels, one
    per weight. This runs them at the top of the captured step, from the weights the
    previous replay left, and every later use inside the same step is a cache hit. In
    eager training the cache already keys on the weight's version, so the rebuild is
    the one the first use would have paid; the count is returned for the report.

    A frozen weight never moves, so its cached code stays the code its version
    describes. Rebuilding it would record a kernel per replay that recomputes a
    constant, which is why the freshness check short-circuits it: `code_builds` then
    counts only the weights the optimizer can change.
    """
    if not _code_cache:
        return 0
    built = 0
    for module in model.modules():
        for slot, (shadow, _scale) in getattr(module, "_code_slots", {}).items():
            cache = cast(
                dict[str, tuple[torch.Tensor, int, str, torch.Tensor]],
                module.__dict__.setdefault("_codes", {}),
            )
            entry = cache.get(slot)
            if (
                not shadow.requires_grad
                and entry is not None
                and entry[0] is shadow
                and entry[1] == shadow._version
                and entry[2] == _THRESHOLD_MODE
            ):
                continue
            cache[slot] = (shadow, shadow._version, _THRESHOLD_MODE, ternary_codes(shadow))
            built += 1
    return built


def note_ste_backward() -> None:
    """Record one straight-through backward issued outside this module."""
    global _ste_backward
    _ste_backward += 1


class deferred_scale:
    """Defer every ternary scale gradient to one batched pass after the backward.

    A training step has 42 of these, all the same operation on different shapes. Done
    inside each autograd node, every use is two weight-sized kernels on the critical
    path; done here, the whole set is `_foreach_mul` plus `_foreach_powsum` and the
    shadow's gradient has already summed the uses, so the work is the same number and
    the launches are two.
    """

    def __enter__(self) -> None:
        """Turn the deferral on for the backward inside this block."""
        global _deferred
        _deferred = True

    def __exit__(self, *exc: object) -> None:
        """Restore the per-node path: anything outside a step keeps its own gradient."""
        global _deferred
        _deferred = False


def deferred() -> bool:
    """Whether a backward should leave the scale gradient to `scale_grads`."""
    return _deferred


def scale_grads(model: nn.Module) -> int:
    """Compute every ternary scale's gradient once per step; return how many.

    `Σ_uses grad·code` is `(Σ_uses grad)·code` because the sum is linear, so the
    shadow's accumulated gradient already carries every use and this pass reads it
    once. The code is the one `prepare` built for the step; a weight whose code is
    missing (eager, code cache off) rebuilds it here rather than going stale.

    One weight at a time, not a list of every code: the list held a bf16 copy of the
    whole ternary body (3.3 GiB at the 1.8B shape) across the pass, and the backward
    then had no room for its own recompute. The per-weight code is freed before the
    next weight is built.
    """
    count = 0
    with torch.no_grad():
        for module in model.modules():
            for slot, (shadow, scale) in getattr(module, "_code_slots", {}).items():
                if shadow.grad is None:
                    continue
                entry = module.__dict__.get("_codes", {}).get(slot)
                fresh = (
                    entry is not None
                    and entry[0] is shadow
                    and entry[1] == shadow._version
                    and entry[2] == _THRESHOLD_MODE
                )
                code = entry[3] if fresh else ternary_codes(shadow)
                scale.grad = (shadow.grad * code).sum().reshape(scale.shape)
                count += 1
    return count


def take_ste_backward() -> int:
    """Return and reset the number of STE backwards since the previous read."""
    global _ste_backward
    seen = _ste_backward
    _ste_backward = 0
    return seen


class NativeTernaryLinear(nn.Linear):
    """An `nn.Linear` whose forward reads a ternary code, not its fp32 weight.

    The fp32 weight is the optimizer's shadow only. `scale` is sized at construction
    (or at `native_ternarize`) to keep the layer's ternary RMS equal to the dense
    draw's, and is the one parameter that can move every code's magnitude at once.
    """

    scale: torch.Tensor

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        """Build the dense draw, then size the scale to its ternary read's RMS."""
        super().__init__(in_features, out_features, bias=bias, device=device, dtype=dtype)
        with torch.no_grad():
            self.scale = nn.Parameter(scale_for_rms(self.weight))
        _register(self, "weight", self.weight, self.scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run `nn.Linear`'s contract on the ternary code, never on the fp32 shadow."""
        if _width != 2:
            #: The packed and low-bit kernels read the two-bit alphabet, so an annealed
            #: width takes the dense projection over its own code.
            wide = width_quantized(self.weight, _width)
            read = wide if wide.dtype == x.dtype else wide.to(x.dtype)
            return functional.linear(x, read, self.bias)
        if packed.enabled_for(x):
            return packed.ternary_matmul(
                x, packed.ternary_codes(self, "weight", self.weight), self.scale
            )
        low = lowbit_mm.ternary_linear(self, x, self.weight, self.scale, self.bias)
        if low is not None:
            return low
        code = cached_ternarized(self, "weight", self.weight, self.scale)
        return functional.linear(x, code if code.dtype == x.dtype else code.to(x.dtype), self.bias)


def native_ternarize(model: nn.Module) -> int:
    """Swap every plain `nn.Linear` under `model` to the native arm; return the count.

    A class swap, not a rebuild: the weight keeps the draw (or a checkpoint's loaded
    values) and only the scale parameter is added.
    """
    swapped = 0
    for module in model.modules():
        if type(module) is nn.Linear:
            module.__class__ = NativeTernaryLinear
            with torch.no_grad():
                module.scale = nn.Parameter(scale_for_rms(module.weight))
            _register(module, "weight", module.weight, module.scale)
            swapped += 1
    return swapped
