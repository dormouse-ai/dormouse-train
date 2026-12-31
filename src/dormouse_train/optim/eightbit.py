"""Block-wise 8-bit AdamW (Dettmers et al. 2022), with bitsandbytes when it loads.

Each fp32 moment is stored as int8 codes in blocks of 2048 plus one fp32 absmax per
block: 2.00 bytes per parameter for both moments instead of 8. A step dequantises the
block, applies the AdamW update, and re-quantises. `bitsandbytes.optim.AdamW8bit` is the
CUDA fast path when it imports; the torch implementation below is the CPU and fallback
arm, and the trainer journals which engine ran. The fp32 path is unchanged: the decode
is `code * absmax / 127`, the same symmetric range bitsandbytes uses.

`state_bits=4` is ZIP-SR (arXiv:2610.12444): packed NF4 first-moment codes and
zero-inclusive Dyn4 second-moment codes whose stochastic-rounding probabilities are
computed in preconditioner space (Update-SR), with block size 128. The packed moments
cost 1.0 B/param plus one fp32 scale per 128 values per moment.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import torch
from torch import nn
from torch.optim import Optimizer

from ..config import Config
from .muon import ADAMW_BETAS, BETAS, WEIGHT_DECAY
from .rowlr import GROWN_VOCAB, body_rate, checkpoint_rows, configure, scale_rows

__all__ = [
    "BLOCK_SIZE",
    "BLOCK_SIZE_4",
    "DYN4",
    "NF4",
    "AdamW8Bit",
    "Int8Master",
    "build_8bit",
    "codebook",
    "dequantize4",
    "dequantize4_dyn4",
    "dequantize4_nf4",
    "quantize",
    "quantize4",
    "quantize4_dyn4_sr",
    "quantize4_nf4",
    "state_bytes",
    "take_8bit_steps",
]

#: Parameters per quantisation block; the paper's 2048.
BLOCK_SIZE = 2048

#: Default 4-bit moment block; the state is padded to TILE so Triton tiles are whole.
BLOCK_SIZE_4 = 128

#: Symmetric int8 range.
QMAX = 127

#: Symmetric int4 range (codes -7..7; nibbles store code + 8).
QMAX4 = 7

#: Smallest per-block scale (paper's delta_s); an all-zero block has zero decoded value.
SCALE_FLOOR = 1e-12

#: 4-bit NormalFloat codebook for the signed first moment (Dettmers et al. 2023).
NF4 = torch.tensor(
    [
        -1.0,
        -0.6961928,
        -0.5250731,
        -0.3949175,
        -0.2844414,
        -0.1847734,
        -0.09105,
        0.0,
        0.0795803,
        0.1609302,
        0.2461123,
        0.3379152,
        0.4407098,
        0.562617,
        0.7229568,
        1.0,
    ],
    dtype=torch.float32,
)

#: Zero-inclusive unsigned dynamic-exponent codebook for the second moment.
DYN4 = torch.tensor(
    [
        0.0,
        0.00325,
        0.00775,
        0.02125,
        0.04375,
        0.06625,
        0.08875,
        0.15625,
        0.26875,
        0.38125,
        0.49375,
        0.60625,
        0.71875,
        0.83125,
        0.94375,
        1.0,
    ],
    dtype=torch.float32,
)

#: Zero-excluding linear 4-bit second-moment codebook (TorchAO Lin4-NZ).
LIN4_NZ = torch.linspace(0.0, 1.0, 17, dtype=torch.float32)[1:]

#: Zero-excluding Dyn4 with a sentinel top entry so the 16-entry search stays exact.
DYN4_NZ = torch.cat((DYN4[1:], torch.tensor([2.0], dtype=torch.float32)))

_CODEBOOK_CACHE: dict[tuple[str, torch.device], torch.Tensor] = {}


def codebook(name: str, device: torch.device) -> torch.Tensor:
    """Return the fp32 normalized codebook `name` resident on `device`."""
    tables = {"nf4": NF4, "dyn4": DYN4, "lin4nz": LIN4_NZ, "dyn4nz": DYN4_NZ}
    if name not in tables:
        raise ValueError(f"unknown codebook {name!r}")
    key = (name, device)
    cached = _CODEBOOK_CACHE.get(key)
    if cached is None:
        cached = tables[name].to(device)
        _CODEBOOK_CACHE[key] = cached
    return cached


#: AdamW8Bit steps since the last read; zeroed by `take_8bit_steps` and by
#: `reset_8bit_steps`, which the trainer calls when a run starts so a second run in one
#: process does not inherit the first one's count.
_8bit_steps = 0


def _padded(flat: torch.Tensor, block: int) -> torch.Tensor:
    """Pad `flat` with zeros to a whole number of blocks."""
    pad = (-flat.numel()) % block
    return flat if pad == 0 else torch.cat((flat, flat.new_zeros(pad)))


def stochastic_round_bf16_(dest: torch.Tensor, src: torch.Tensor) -> None:
    """Write fp32 `src` into bf16 `dest` with stochastic rounding.

    A 1e-5 Adam update is a fraction of one bf16 ulp, so round-to-nearest freezes the
    shadow. The grid step is the low 16 mantissa bits; `low` is the residual in those
    units, and values are sign-magnitude so `base` truncates toward zero and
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
    state: dict[str, Any],
    param: nn.Parameter,
    block: int,
    *,
    int8_master: bool = False,
    factored_v: bool = False,
    int8_grad: bool = False,
    state_bits: int = 8,
    m_bits: int | None = None,
) -> None:
    """Allocate a parameter's zero moments, block/tile-padded (the tail is never written)."""
    size = param.numel()
    m_bits = state_bits if m_bits is None else m_bits
    unit = _state_pad(block, state_bits)
    padded = size + (-size) % unit
    blocks = padded // block
    state["step"] = 0
    if m_bits == 4:
        state["m"] = torch.zeros(padded // 2, dtype=torch.uint8, device=param.device)
    else:
        state["m"] = torch.zeros(padded, dtype=torch.int8, device=param.device)
    state["m_scale"] = torch.zeros(blocks, dtype=torch.float32, device=param.device)
    if factored_v and param.ndim >= 2:
        #: Adafactor factors: one int8 vector per side (per leading index for
        #: stacked experts) plus one fp32 scale each, and the fp32 rounding error
        #: carried into the next accumulation.
        leading = tuple(param.shape[:-2])
        rows, cols = param.shape[-2:]
        state["vr"] = torch.zeros((*leading, rows), dtype=torch.int8, device=param.device)
        state["vc"] = torch.zeros((*leading, cols), dtype=torch.int8, device=param.device)
        state["vr_scale"] = torch.ones((*leading, 1), dtype=torch.float32, device=param.device)
        state["vc_scale"] = torch.ones((*leading, 1), dtype=torch.float32, device=param.device)
        state["vr_err"] = torch.zeros((*leading, rows), dtype=torch.float32, device=param.device)
        state["vc_err"] = torch.zeros((*leading, cols), dtype=torch.float32, device=param.device)
    elif state_bits == 4:
        state["v"] = torch.zeros(padded // 2, dtype=torch.uint8, device=param.device)
        state["v_scale"] = torch.zeros(blocks, dtype=torch.float32, device=param.device)
    else:
        state["v"] = torch.zeros(padded, dtype=torch.int8, device=param.device)
        state["v_scale"] = torch.zeros(blocks, dtype=torch.float32, device=param.device)
    if int8_master:
        state["wm"], state["w_scale"] = quantize(param.detach(), block)
    if int8_grad:
        #: Error-feedback residual of the int8 gradient: int8 codes plus one bf16
        #: scale per block. The gradient itself is this step's transient.
        state["gq"] = torch.zeros(padded, dtype=torch.int8, device=param.device)
        state["gq_scale"] = torch.zeros(blocks, dtype=torch.bfloat16, device=param.device)


def quantize4(
    x: torch.Tensor, block: int = BLOCK_SIZE_4, pad_to: int | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Packed 4-bit codes and one fp32 absmax per block for `x`, flattened.

    The low nibble is the even element and the high nibble the odd one; each
    nibble stores `code + 8` for a symmetric signed code in [-7, 7]. `pad_to`
    pads to a whole Triton tile before block quantisation.
    """
    if block < 2 or block % 2:
        raise ValueError(f"4-bit block={block} must be an even positive integer")
    unit = block if pad_to is None else pad_to
    if unit < block or unit % block:
        raise ValueError(f"4-bit pad_to={pad_to} is not a positive multiple of block={block}")
    flat = x.detach().reshape(-1).to(torch.float32)
    rows = _padded(flat, unit).reshape(-1, block)
    scale = (rows.abs().amax(dim=1) / QMAX4).clamp_min(torch.finfo(torch.float32).tiny)
    codes = torch.round(rows / scale[:, None]).clamp_(-QMAX4, QMAX4).to(torch.int16)
    unsigned = (codes + 8).reshape(-1).to(torch.uint8)
    packed = (unsigned[0::2].to(torch.int16) | (unsigned[1::2].to(torch.int16) << 4)).to(
        torch.uint8
    )
    return packed, scale


def dequantize4(
    codes: torch.Tensor, scale: torch.Tensor, block: int = BLOCK_SIZE_4
) -> torch.Tensor:
    """Expand packed 4-bit `codes` back to fp32 with their block absmax, flattened."""
    if block < 2 or block % 2:
        raise ValueError(f"4-bit block={block} must be an even positive integer")
    packed = codes.reshape(-1).to(torch.int16)
    low = packed & 0x0F
    high = (packed >> 4) & 0x0F
    values = torch.stack((low, high), dim=1).reshape(-1).to(torch.float32) - 8.0
    rows = values.reshape(-1, block)
    if rows.shape[0] != scale.numel():
        raise ValueError(f"4-bit codes hold {rows.shape[0]} blocks, scales hold {scale.numel()}")
    return (rows * scale[:, None]).reshape(-1)


def _check4(block: int, pad_to: int | None) -> int:
    """Validate a 4-bit block/pad pair and return the padding unit."""
    if block < 2 or block % 2:
        raise ValueError(f"4-bit block={block} must be an even positive integer")
    unit = block if pad_to is None else pad_to
    if unit < block or unit % block:
        raise ValueError(f"4-bit pad_to={pad_to} is not a positive multiple of block={block}")
    return unit


def _pack4(codes: torch.Tensor) -> torch.Tensor:
    """Pack a flat sequence of 0..15 codes into nibbles (low nibble first)."""
    unsigned = codes.reshape(-1).to(torch.int16) & 0x0F
    return (unsigned[0::2] | (unsigned[1::2] << 4)).to(torch.uint8)


def _unpack4(codes: torch.Tensor) -> torch.Tensor:
    """Expand packed nibbles to the flat 0..15 code sequence."""
    packed = codes.reshape(-1).to(torch.int16)
    return torch.stack((packed & 0x0F, (packed >> 4) & 0x0F), dim=1).reshape(-1)


def _decode4(codes: torch.Tensor, scale: torch.Tensor, block: int, name: str) -> torch.Tensor:
    """Expand packed codebook codes with one fp32 block scale."""
    if block < 2 or block % 2:
        raise ValueError(f"4-bit block={block} must be an even positive integer")
    table = codebook(name, codes.device)
    rows = table[_unpack4(codes).to(torch.int64)].reshape(-1, block)
    if rows.shape[0] != scale.numel():
        raise ValueError(f"4-bit codes hold {rows.shape[0]} blocks, scales hold {scale.numel()}")
    return (rows * scale.to(torch.float32)[:, None]).reshape(-1)


def dequantize4_nf4(
    codes: torch.Tensor, scale: torch.Tensor, block: int = BLOCK_SIZE_4
) -> torch.Tensor:
    """Expand packed NF4 first-moment codes back to fp32, flattened."""
    return _decode4(codes, scale, block, "nf4")


def dequantize4_dyn4(
    codes: torch.Tensor, scale: torch.Tensor, block: int = BLOCK_SIZE_4
) -> torch.Tensor:
    """Expand packed zero-inclusive Dyn4 second-moment codes back to fp32, flattened."""
    return _decode4(codes, scale, block, "dyn4")


def quantize4_nf4(
    x: torch.Tensor, block: int = BLOCK_SIZE_4, pad_to: int | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Packed NF4 round-to-nearest codes and one fp32 absmax per block for `x`."""
    unit = _check4(block, pad_to)
    flat = x.detach().reshape(-1).to(torch.float32)
    rows = _padded(flat, unit).reshape(-1, block)
    scale = rows.abs().amax(dim=1).clamp_min(SCALE_FLOOR)
    scaled = rows / scale[:, None]
    table = codebook("nf4", rows.device)
    indices = torch.searchsorted(table, scaled.contiguous())
    left = (indices - 1).clamp_(min=0)
    right = indices.clamp_(max=table.numel() - 1)
    pick_left = (scaled - table[left]).abs() < (table[right] - scaled).abs()
    return _pack4(torch.where(pick_left, left, right)), scale


def quantize4_dyn4_sr(
    x: torch.Tensor,
    block: int = BLOCK_SIZE_4,
    pad_to: int | None = None,
    *,
    bias_correction: float = 1.0,
    eps: float = 1e-8,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Packed Dyn4 codes sampled in preconditioner space (ZIP-SR) for `x`."""
    unit = _check4(block, pad_to)
    flat = x.detach().reshape(-1).to(torch.float32)
    rows = _padded(flat, unit).clamp_min(0.0).reshape(-1, block)
    scale = rows.amax(dim=1).clamp_min(SCALE_FLOOR)
    scaled = (rows / scale[:, None]).clamp_(0.0, 1.0)
    table = codebook("dyn4", rows.device)
    indices = torch.searchsorted(table, scaled.contiguous())
    left = (indices - 1).clamp_(min=0)
    right = indices.clamp_(max=table.numel() - 1)
    left_vals = table[left]
    right_vals = table[right]
    width = right_vals - left_vals
    bias = max(float(bias_correction), SCALE_FLOOR)
    eps_f = float(eps)
    scale_col = scale[:, None]

    def preconditioner(levels: torch.Tensor) -> torch.Tensor:
        return 1.0 / ((scale_col * levels / bias).clamp_min(0.0).sqrt() + eps_f)

    f_left = preconditioner(left_vals)
    f_right = preconditioner(right_vals)
    f_x = preconditioner(scaled)
    denom = f_left - f_right
    prob_left = (f_x - f_right) / denom.clamp_min(1e-30)
    valid = (width > 0.0) & (denom > 0.0)
    prob_left = torch.where(valid, prob_left, torch.ones_like(prob_left)).clamp_(0.0, 1.0)
    draws = torch.rand(
        prob_left.shape,
        device=prob_left.device,
        dtype=torch.float32,
        generator=generator,
    )
    codes = torch.where(draws < prob_left, left, right)
    return _pack4(codes), scale


#: Second-moment 4-bit rules: (kernel constexpr, codebook name).
V_RULES: dict[str, tuple[int, str]] = {
    "zip": (0, "dyn4"),
    "lin4nz_rtn": (1, "lin4nz"),
    "lin4nz_sr": (2, "lin4nz"),
    "dyn4nz_rtn": (3, "dyn4nz"),
    "dyn4nz_sr": (4, "dyn4nz"),
}


def quantize4_v(
    x: torch.Tensor,
    rule: str,
    block: int = BLOCK_SIZE_4,
    pad_to: int | None = None,
    *,
    bias_correction: float = 1.0,
    eps: float = 1e-8,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Packed 4-bit second-moment codes for the selected rule."""
    if rule == "zip":
        return quantize4_dyn4_sr(
            x, block, pad_to, bias_correction=bias_correction, eps=eps, generator=generator
        )
    unit = _check4(block, pad_to)
    flat = x.detach().reshape(-1).to(torch.float32)
    rows = _padded(flat, unit).clamp_min(0.0).reshape(-1, block)
    scale = rows.amax(dim=1).clamp_min(SCALE_FLOOR)
    scaled = (rows / scale[:, None]).clamp_(0.0, 1.0)
    name = V_RULES[rule][1]
    table = codebook(name, rows.device)
    indices = torch.searchsorted(table, scaled.contiguous())
    left = (indices - 1).clamp_(min=0)
    right = indices.clamp_(max=table.numel() - 1)
    left_vals = table[left]
    right_vals = table[right]
    if rule.endswith("_rtn"):
        pick_left = (scaled - left_vals).abs() < (right_vals - scaled).abs()
    else:
        width = right_vals - left_vals
        prob_left = ((scaled - left_vals) / width.clamp_min(1e-30)).clamp_(0.0, 1.0)
        prob_left = torch.where(width > 0.0, prob_left, torch.ones_like(prob_left))
        draws = torch.rand(
            prob_left.shape, device=prob_left.device, dtype=torch.float32, generator=generator
        )
        pick_left = draws < prob_left
    codes = torch.where(pick_left, left, right)
    return _pack4(codes), scale


def dequantize4_v(
    codes: torch.Tensor, scale: torch.Tensor, rule: str, block: int = BLOCK_SIZE_4
) -> torch.Tensor:
    """Expand packed 4-bit second-moment codes for the selected rule."""
    return _decode4(codes, scale, block, V_RULES[rule][1])


def _state_pad(block: int, state_bits: int) -> int:
    """Element padding unit: whole blocks for 8-bit, whole tiles for 4-bit."""
    if state_bits == 8:
        return block
    if block < 2 or block % 2 or BLOCK_SIZE % block:
        raise ValueError(
            f"4-bit block_size={block} must be an even divisor of the {BLOCK_SIZE} tile"
        )
    return BLOCK_SIZE


def _grow(tensor: torch.Tensor, length: int) -> torch.Tensor:
    """Pad a state tensor with zeros up to `length` (no-op when already there)."""
    if tensor.numel() >= length:
        return tensor
    return torch.cat((tensor, tensor.new_zeros(length - tensor.numel())))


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


def stochastic_quantize(
    x: torch.Tensor, block: int = BLOCK_SIZE
) -> tuple[torch.Tensor, torch.Tensor]:
    """int8 codes and fp32 block absmax for `x`, rounding stochastically.

    Round-to-nearest is biased once a value repeats a grid cell; floor plus one
    with probability of the fraction is unbiased per element, which is what a
    gradient stream needs (its rounding error is what error feedback carries).
    """
    rows = _padded(x.detach().reshape(-1).to(torch.float32), block).reshape(-1, block)
    scale = (rows.abs().amax(dim=1) / QMAX).clamp_min(torch.finfo(torch.float32).tiny)
    scaled = rows / scale[:, None]
    base = scaled.floor()
    pick = torch.rand_like(scaled) < (scaled - base)
    codes = (base + pick.to(torch.float32)).clamp_(-QMAX, QMAX).to(torch.int8)
    return codes.reshape(-1), scale


class Int8Master:
    """Blockwise int8 master weights: 1 B/param plus one fp32 absmax per block.

    A bf16 master costs 2 bytes per parameter and still cannot take a sub-ulp
    AdamW delta without stochastic rounding. This stores the master itself as
    int8 codes and stochastic-rounds the fp32 target back onto the block grid,
    so the expected step is the fp32 delta and no fp32 shadow exists.
    """

    def __init__(self, weight: torch.Tensor, block: int = BLOCK_SIZE) -> None:
        """Quantise `weight` into int8 codes and per-block fp32 absmax scales."""
        if block < 1:
            raise ValueError(f"block_size={block} is not a positive block")
        self.shape = weight.shape
        self.numel_value = weight.numel()
        self.block = block
        self.codes, self.scales = quantize(weight.detach(), block)

    @classmethod
    def bind(
        cls, codes: torch.Tensor, scales: torch.Tensor, shape: torch.Size, block: int
    ) -> Int8Master:
        """A view over already-allocated codes/scales, for the optimizer's state tensors."""
        held = cls.__new__(cls)
        held.shape = shape
        held.numel_value = 1
        for dim in shape:
            held.numel_value *= int(dim)
        held.block = block
        held.codes = codes
        held.scales = scales
        return held

    def value(self) -> torch.Tensor:
        """The master as fp32, shaped like the original weight."""
        flat = dequantize(self.codes, self.scales, self.block)[: self.numel_value]
        return flat.reshape(self.shape)

    def bytes(self) -> int:
        """Bytes held now: int8 codes plus fp32 block scales."""
        return self.codes.numel() + 4 * self.scales.numel()

    @torch.no_grad()
    def apply_delta(
        self, delta: torch.Tensor, generator: torch.Generator | None = None
    ) -> torch.Tensor:
        """Add fp32 `delta` by stochastic rounding onto the block grid; return the value.

        Unbiased per element: floor plus one with probability of the fraction,
        after scaling by the block absmax, clamped to the symmetric int8 range.
        """
        target = self.value().reshape(-1) + delta.detach().reshape(-1).to(torch.float32)
        pad = (-target.numel()) % self.block
        rows = (
            torch.cat((target, target.new_zeros(pad))).reshape(-1, self.block)
            if pad
            else target.reshape(-1, self.block)
        )
        scale = (rows.abs().amax(dim=1) / QMAX).clamp_min(torch.finfo(torch.float32).tiny)
        scaled = rows / scale[:, None]
        base = scaled.floor()
        frac = scaled - base
        pick = (
            torch.rand(scaled.shape, generator=generator, device=scaled.device, dtype=torch.float32)
            < frac
        )
        codes = (base + pick.to(torch.float32)).clamp_(-QMAX, QMAX).to(torch.int8)
        self.codes = codes.reshape(-1)
        self.scales = scale
        return self.value()


def state_bytes(optimizer: Optimizer) -> int:
    """Bytes the optimizer's state tensors occupy, whatever the engine."""
    total = 0
    for state in optimizer.state.values():
        for value in state.values():
            if torch.is_tensor(value):
                total += value.numel() * value.element_size()
    return total


class AdamW8Bit(Optimizer):
    """AdamW whose moments live as int8 blocks; `state_dict` round-trips them."""

    def __init__(
        self,
        params: Iterable[nn.Parameter] | Iterable[dict[str, Any]],
        lr: float = 1e-3,
        betas: tuple[float, float] = BETAS,
        eps: float = 1e-8,
        weight_decay: float = WEIGHT_DECAY,
        block_size: int | None = None,
        mode: str = "loop",
        master: str = "param",
        v_mode: str = "block8",
        grad_mode: str = "full",
        state_bits: int = 8,
        m_bits: int | None = None,
        v_rule: str = "zip",
    ) -> None:
        """Bind the AdamW numbers and refuse ones that would divide by zero."""
        if lr < 0.0:
            raise ValueError(f"lr={lr} is negative")
        if not 0.0 <= betas[0] < 1.0 or not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"betas={betas} must both be in [0, 1)")
        if state_bits not in (4, 8):
            raise ValueError(f"state_bits={state_bits} is not 4 or 8")
        m_bits = state_bits if m_bits is None else m_bits
        if m_bits not in (4, 8):
            raise ValueError(f"m_bits={m_bits} is not 4 or 8")
        if v_rule not in V_RULES:
            raise ValueError(f"v_rule={v_rule!r} is not one of {sorted(V_RULES)}")
        if block_size is None:
            block_size = BLOCK_SIZE if state_bits == 8 else BLOCK_SIZE_4
        if block_size < 1:
            raise ValueError(f"block_size={block_size} is not a positive block")
        if mode not in ("loop", "triton"):
            raise ValueError(f"mode={mode!r} is not loop or triton")
        if master not in ("param", "int8"):
            raise ValueError(f"master={master!r} is not param or int8")
        if v_mode not in ("block8", "factored8"):
            raise ValueError(f"v_mode={v_mode!r} is not block8 or factored8")
        if grad_mode not in ("full", "int8"):
            raise ValueError(f"grad_mode={grad_mode!r} is not full or int8")
        if state_bits == 4:
            _state_pad(block_size, state_bits)
            if master != "param" or v_mode != "block8" or grad_mode != "full":
                raise ValueError(
                    "state_bits=4 stores the second moment in packed 4-bit blocks: "
                    "master='param', v_mode='block8', grad_mode='full' only"
                )
        if mode == "triton" and (master != "param" or v_mode != "block8" or grad_mode != "full"):
            raise ValueError(
                "the Triton kernel writes the parameter and reads block v: "
                "int8 master / factored v / int8 gradients need mode='loop'"
            )
        defaults = {
            "lr": lr,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay,
            "block_size": block_size,
        }
        super().__init__(params, defaults)
        #: `loop` is the reference arm and the rollback, `triton` is the
        #: one-kernel-per-parameter update.
        self.mode = mode
        #: `param` keeps the model weight as the master (bf16/fp32); `int8` keeps a
        #: 1 B/param int8 master in the state and writes the parameter from it.
        self.master = master
        #: `block8` is the per-element int8 second moment; `factored8` keeps
        #: Adafactor row/column factors in int8 with error feedback on 2-D params.
        self.v_mode = v_mode
        #: `full` feeds the autograd gradient to the moments; `int8` quantises it
        #: first with stochastic rounding and carries the residual (error feedback)
        #: as int8 codes, 1 B/param held.
        self.grad_mode = grad_mode
        #: Moments are 8-bit int8 blocks or 4-bit packed nibbles per block.
        self.state_bits = state_bits
        #: First-moment width; defaults to `state_bits`, 8 allows m8/v4 ZIP-SR.
        self.m_bits = m_bits
        #: Second-moment 4-bit rounding rule / codebook.
        self.v_rule = v_rule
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
        #: Device-resident step index for `prepare`: one scalar-fill kernel
        #: per call, no host-to-device copy on the step path.
        self._k64: torch.Tensor | None = None
        #: Reused fp64 scratch for `prepare`'s pow/sub/div chain: out= writes
        #: avoid three temporary allocations per group per call (measured
        #: -37% CPU prepare time, bitwise-identical coeffs; launch count
        #: unchanged). `prepare` runs outside any graph capture, like the
        #: coeff buffers it fills.
        self._pow_a: torch.Tensor | None = None
        self._pow_b: torch.Tensor | None = None
        self._pow_c: torch.Tensor | None = None
        self._coeff_rows: list[torch.Tensor] = []
        self._seed_rows: list[torch.Tensor] = []
        #: Rounding seed for the Triton arm; fixed so a run is reproducible.
        self.seed = 0x5EED

    def state_dict(self) -> dict[str, Any]:
        """The base moments plus the row clamp, so a resume keeps the same cap."""
        state = super().state_dict()
        state["state_bits"] = self.state_bits
        if self.m_bits != self.state_bits:
            state["m_bits"] = self.m_bits
        if self.v_rule != "zip":
            state["v_rule"] = self.v_rule
        if self.row_table is not None:
            state["row"] = {
                "row_from": self.row_from,
                "row_cap": self.row_cap,
                "row_median": self.row_median,
            }
        return state

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore the base moments and the row clamp written beside them."""
        saved_bits = state_dict.get("state_bits")
        if isinstance(saved_bits, int) and saved_bits != self.state_bits:
            raise ValueError(
                f"optimizer state was saved with state_bits={saved_bits}, "
                f"this optimizer holds {self.state_bits}"
            )
        saved_m = state_dict.get("m_bits", saved_bits)
        if isinstance(saved_m, int) and saved_m != self.m_bits:
            raise ValueError(
                f"optimizer state was saved with m_bits={saved_m}, "
                f"this optimizer holds {self.m_bits}"
            )
        saved_rule = state_dict.get("v_rule", "zip")
        if saved_rule != self.v_rule:
            raise ValueError(
                f"optimizer state was saved with v_rule={saved_rule!r}, "
                f"this optimizer holds {self.v_rule!r}"
            )
        row = state_dict.get("row")
        if isinstance(row, dict):
            self.row_from = int(row["row_from"])
            self.row_cap = float(row["row_cap"])
            self.row_median = float(row["row_median"])
            self.row_saved = True
        super().load_state_dict(state_dict)
        #: Torch casts every state tensor to the parameter dtype on load, widening
        #: the int8 codes and narrowing the fp32 scales under a bf16 shadow; restore
        #: the written layout (codes keep their exact values, scales keep the
        #: rounding super already applied) before the first post-load step.
        m_dtype = torch.uint8 if self.m_bits == 4 else torch.int8
        v_dtype = torch.uint8 if self.state_bits == 4 else torch.int8
        layout = (
            ("m", m_dtype),
            ("v", v_dtype),
            ("m_scale", torch.float32),
            ("v_scale", torch.float32),
            ("wm", torch.int8),
            ("w_scale", torch.float32),
            ("vr", torch.int8),
            ("vc", torch.int8),
            ("vr_scale", torch.float32),
            ("vc_scale", torch.float32),
            ("vr_err", torch.float32),
            ("vc_err", torch.float32),
            ("gq", torch.int8),
            ("gq_scale", torch.bfloat16),
        )
        for state in self.state.values():
            for key, dtype in layout:
                value = state.get(key)
                if torch.is_tensor(value) and value.dtype != dtype:
                    state[key] = value.to(dtype)

    @torch.no_grad()
    def materialize(self) -> None:
        """Allocate every parameter's zero state without stepping the moments.

        The body-only graph's first optimizer step runs after capture, when the graph's
        private pool holds the step's transients; allocating the int8 moments there
        fragmented a 15.5 GiB card into an OOM. Step 0 with zeros leaves the first real
        step's bias correction and values unchanged.
        """
        for group in self.param_groups:
            block = int(group["block_size"])
            for param in group["params"]:
                if param.grad is None or param in self.state:
                    continue
                self.state[param] = {}
                _init_state(
                    self.state[param],
                    param,
                    block,
                    int8_master=self.master == "int8",
                    factored_v=self.v_mode == "factored8",
                    int8_grad=self.grad_mode == "int8",
                    state_bits=self.state_bits,
                    m_bits=self.m_bits,
                )

    @torch.no_grad()
    def zero_grad(self, set_to_none: bool = True, skip_overwrite: bool = False) -> None:
        """Zero persistent grads in one Triton launch per dtype.

        `skip_overwrite` omits parameters whose captured backward overwrites the
        whole gradient buffer directly (`_direct_overwrite`), so a graph does not
        pay for zeroing the 1.13 GB of expert shadows every replay.
        """
        if set_to_none:
            super().zero_grad(set_to_none=True)
            return
        grads = [
            param.grad
            for group in self.param_groups
            for param in group["params"]
            if param.grad is not None
            and not (skip_overwrite and getattr(param, "_direct_overwrite", False))
        ]
        if not grads:
            return
        if all(
            grad.is_cuda
            and grad.is_contiguous()
            and not grad.requires_grad
            and grad.layout == torch.strided
            and grad.dtype in (torch.bfloat16, torch.float32)
            for grad in grads
        ):
            torch._foreach_zero_(grads)
            return
        super().zero_grad(set_to_none=False)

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
        if self.mode == "triton":
            self._step_fused()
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
        if self.mode == "triton":
            #: The fused kernel writes parameters outside autograd's dispatch, so their
            #: version counters stay frozen.  Code caches (`quant.cached_read`, the MoE
            #: ternary weight cache) key invalidation on `_version`; bump it so a later
            #: eager read (eval) or cached step sees the new weights instead of stale codes.
            for group in self.param_groups:
                for param in group["params"]:
                    if param.grad is not None:
                        torch.autograd.graph.increment_version(param)
            if self.row_table is not None:
                torch.autograd.graph.increment_version(self.row_table)
        return loss

    @torch.no_grad()
    def _ready(self, param: nn.Parameter, block: int) -> dict[str, Any]:
        """Return a parameter's state, allocating or block-padding it once."""
        state: dict[str, Any] = self.state[param]
        if not state:
            _init_state(
                state,
                param,
                block,
                int8_master=self.master == "int8",
                factored_v=self.v_mode == "factored8",
                int8_grad=self.grad_mode == "int8",
                state_bits=self.state_bits,
            )
            return state
        unit = _state_pad(block, self.state_bits)
        padded = param.numel() + (-param.numel()) % unit
        m_expected = padded // 2 if self.m_bits == 4 else padded
        v_expected = padded // 2 if self.state_bits == 4 else padded
        if state["m"].numel() != m_expected or state["v"].numel() != v_expected:
            blocks = padded // block
            state["m"] = _grow(state["m"], m_expected)
            state["v"] = _grow(state["v"], v_expected)
            state["m_scale"] = _grow(state["m_scale"], blocks)
            state["v_scale"] = _grow(state["v_scale"], blocks)
            if "wm" in state:
                state["wm"] = _padded(state["wm"], block)
        return state

    @torch.no_grad()
    def _factored_v(self, state: dict[str, Any], grad: torch.Tensor, beta2: float) -> torch.Tensor:
        """Adafactor v from int8 row/col factors, with error feedback on the factors.

        The factors are the row/column means of the second moment; their int8
        rounding error is carried in fp32 vectors and added back next step, so
        the factor estimate is unbiased in expectation instead of drifting.
        Leading dimensions (stacked experts) are a batch of matrices.
        """
        tiny = torch.finfo(torch.float32).tiny
        row: torch.Tensor = state["vr"].to(torch.float32) * state["vr_scale"] + state["vr_err"]
        col: torch.Tensor = state["vc"].to(torch.float32) * state["vc_scale"] + state["vc_err"]
        mean_row = row.mean(dim=-1, keepdim=True).clamp_min(tiny)
        v_hat = row.unsqueeze(-1) * col.unsqueeze(-2) / mean_row.unsqueeze(-1)
        v = beta2 * v_hat + (1.0 - beta2) * grad.float().square()
        for key, err_key, values in (
            ("vr", "vr_err", v.mean(dim=-1)),
            ("vc", "vc_err", v.mean(dim=-2)),
        ):
            #: One absmax scale per matrix (per expert for stacked weights): a
            #: single tensor-wide scale zeroes the quiet experts under the loud one.
            scale = (values.abs().amax(dim=-1, keepdim=True) / QMAX).clamp_min(tiny)
            scaled = values / scale
            base = scaled.floor()
            frac = scaled - base
            pick = torch.rand_like(frac) < frac
            codes = (base + pick.to(torch.float32)).clamp_(-QMAX, QMAX).to(torch.int8)
            state[key] = codes
            state[key + "_scale"] = scale
            state[err_key] = values - codes.to(torch.float32) * scale
        return v

    @torch.no_grad()
    def _int8_grad(self, state: dict[str, Any], grad: torch.Tensor, block: int) -> torch.Tensor:
        """Quantise this step's gradient to int8, carrying the error in int8 codes.

        The residual is the standard error-feedback buffer: the gradient fed to
        the moments is `g + residual`, quantised stochastically, and
        `residual = (g + residual) - dequantised` is stored back as int8 codes
        with one bf16 scale per block. Held bytes are 1 B/param (the residual);
        the int8 gradient itself is this step's transient, expanded before the
        moments read it. Without the feedback the rounding error random-walks
        with the gradient stream; with it the sequence's cumulative error is
        bounded by the residual grid.
        """
        flat = grad.detach().to(torch.float32).reshape(-1)
        if "gq" in state:
            carried = dequantize(state["gq"], state["gq_scale"].float(), block)
            flat = flat + carried[: flat.numel()]
        codes, scale = stochastic_quantize(flat, block)
        dequantised = dequantize(codes, scale, block)[: flat.numel()]
        err_codes, err_scale = quantize(flat - dequantised, block)
        state["gq"] = err_codes
        state["gq_scale"] = err_scale.to(torch.bfloat16)
        return dequantised.reshape_as(grad)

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
                    _init_state(
                        state,
                        param,
                        block,
                        int8_master=self.master == "int8",
                        factored_v=self.v_mode == "factored8",
                        int8_grad=self.grad_mode == "int8",
                        state_bits=self.state_bits,
                        m_bits=self.m_bits,
                    )
                state["step"] += 1
                k = int(state["step"])
                if self.grad_mode == "int8":
                    grad = self._int8_grad(state, grad, block)
                master = None
                if self.master == "int8":
                    master = Int8Master.bind(state["wm"], state["w_scale"], param.shape, block)
                    work = master.value()
                else:
                    work = param.detach().float()
                bias1 = 1.0 - beta1**k
                bias2 = 1.0 - beta2**k
                if self.m_bits == 4:
                    m = dequantize4_nf4(state["m"], state["m_scale"], block)[:size].reshape_as(
                        param
                    )
                else:
                    m = dequantize(state["m"], state["m_scale"], block)[:size].reshape_as(param)
                m.mul_(beta1).add_(grad.to(torch.float32), alpha=1.0 - beta1)
                if self.v_mode == "factored8" and param.ndim >= 2:
                    #: Shape rule, not a fallback: the factors are a per-matrix
                    #: representation, so vectors keep the block arm.
                    v = self._factored_v(state, grad, beta2)
                else:
                    if self.state_bits == 4:
                        v = dequantize4_v(state["v"], state["v_scale"], self.v_rule, block)[:size]
                        v = v.reshape_as(param)
                    else:
                        v = dequantize(state["v"], state["v_scale"], block)[:size]
                        v = v.reshape_as(param)
                    v.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
                    if self.state_bits == 4:
                        state["v"], state["v_scale"] = quantize4_v(
                            v,
                            self.v_rule,
                            block,
                            pad_to=_state_pad(block, 4),
                            bias_correction=bias2,
                            eps=eps,
                        )
                    else:
                        state["v"], state["v_scale"] = quantize(v, block)
                denom = (v.sqrt() / bias2**0.5).add_(eps)
                target = work.clone()
                if decay:
                    target.mul_(1.0 - lr * decay)
                target.addcdiv_(m, denom, value=-lr / bias1)
                if master is not None:
                    master.apply_delta((target - work).reshape(-1))
                    state["wm"], state["w_scale"] = master.codes, master.scales
                    param.copy_(master.value().to(param.dtype))
                elif param.dtype == torch.bfloat16:
                    #: The master weight is bf16, so the step has to land on its grid
                    #: without losing the sub-ulp part. Decay and the Adam update are
                    #: applied in fp32, then written back with stochastic rounding.
                    stochastic_round_bf16_(param, target)
                else:
                    param.copy_(target)
                if self.m_bits == 4:
                    state["m"], state["m_scale"] = quantize4_nf4(
                        m, block, pad_to=_state_pad(block, 4)
                    )
                elif self.state_bits == 4:
                    m_flat = _padded(m.reshape(-1), _state_pad(block, 4))
                    state["m"], state["m_scale"] = quantize(m_flat, block)
                else:
                    state["m"], state["m_scale"] = quantize(m, block)

    @torch.no_grad()
    def _scalars(self) -> None:
        """Allocate the replayable scalars once: three fp32 per group, one seed, step index."""
        rows = len(self.param_groups)
        if self._coeff is not None and self._coeff.shape[0] == rows:
            return
        device = self.param_groups[0]["params"][0].device
        self._coeff = torch.zeros((rows, 3), dtype=torch.float32, device=device)
        self._seed = torch.zeros(rows, dtype=torch.int32, device=device)
        self._k64 = torch.zeros((), dtype=torch.float64, device=device)
        self._pow_a = torch.zeros((), dtype=torch.float64, device=device)
        self._pow_b = torch.zeros((), dtype=torch.float64, device=device)
        self._pow_c = torch.zeros((), dtype=torch.float64, device=device)
        self._coeff_rows = list(self._coeff)
        self._seed_rows = list(self._seed)

    @torch.no_grad()
    def prepare(self, k: int) -> None:
        """Write the coefficients a replay reads for step `k`.

        `[value, sqrt_bias2, keep]` is `-lr / (1 - beta1**k)`, `(1 - beta2**k) ** 0.5`
        and `1 - lr * decay`, in double then rounded to fp32 once. They live in device
        memory because a captured graph bakes its arguments in: the host calls this
        before a replay and the replay sees the new step; the rounding seed moves with
        `k` for the same reason. The step index is a device fp64 scalar fill and the
        coefficients are computed on device, so there is no host-to-device copy and no
        overwrite hazard. On CPU the fp64 pow is the same libm call, so the fp32
        coefficients are bitwise the host version's; on CUDA it can differ by an ulp.
        """
        if k <= 0:
            raise ValueError(f"prepare(k={k}): bias correction needs a step k >= 1")
        self._scalars()
        assert (
            self._coeff is not None
            and self._seed is not None
            and self._k64 is not None
            and self._pow_a is not None
            and self._pow_b is not None
            and self._pow_c is not None
        )
        self._k64.fill_(k)
        for i, group in enumerate(self.param_groups):
            lr = float(group["lr"])
            beta1, beta2 = group["betas"]
            decay = float(group["weight_decay"])
            torch.pow(beta1, self._k64, out=self._pow_a)
            torch.sub(1.0, self._pow_a, out=self._pow_b)
            torch.div(-lr, self._pow_b, out=self._pow_c)
            self._coeff[i, 0].copy_(self._pow_c)
            torch.pow(beta2, self._k64, out=self._pow_a)
            torch.sub(1.0, self._pow_a, out=self._pow_b)
            torch.sqrt(self._pow_b, out=self._pow_c)
            self._coeff[i, 1].copy_(self._pow_c)
            self._coeff[i, 2].fill_(1.0 - lr * decay)
            self._seed[i].fill_(self.seed ^ (k * 0x9E3779B1 & 0x7FFFFFFF))

    @torch.no_grad()
    def _launch_fused(self) -> None:
        """One batched Triton launch per (dtype, hyper-parameter) group.

        This is the capturable unit: no host write, no allocation after the
        metadata cache is warm, so a graph that records it replays the same
        buffers. `prepare` stays outside the capture.
        """
        from .eightbit_triton import launch, launch_batched

        cache = self.__dict__.setdefault("_batch_meta", {})
        coeff = self._coeff.reshape(-1) if self._coeff is not None else None
        seed = self._seed
        assert coeff is not None and seed is not None
        grouped: dict[
            tuple[Any, ...], list[tuple[torch.Tensor, torch.Tensor, dict[str, Any], int, int]]
        ] = {}
        params_by_key: dict[tuple[Any, ...], tuple[float, float, float, float]] = {}
        for i, group in enumerate(self.param_groups):
            beta1, beta2 = group["betas"]
            eps = float(group["eps"])
            decay = float(group["weight_decay"])
            block = int(group["block_size"])
            for salt, param in enumerate(group["params"]):
                if param.grad is None:
                    continue
                state = self._ready(param, block)
                key = (param.dtype, param.grad.dtype, float(beta1), float(beta2), eps, decay)
                grouped.setdefault(key, []).append((param, param.grad, state, i, salt))
                params_by_key[key] = (float(beta1), float(beta2), eps, decay)
        grad_scale = getattr(self, "_grad_scale", None)
        scale_map: dict[int, tuple[torch.Tensor, int]] = {}
        coef = None
        if grad_scale is not None:
            scale_groups, coef = grad_scale
            for _dtype, factors, grads_g in scale_groups:
                for index, grad_tensor in enumerate(grads_g):
                    scale_map[id(grad_tensor)] = (factors, index)
        if self.state_bits == 4:
            from .eightbit_triton import launch4

            for key, items in grouped.items():
                _, _, beta1, beta2, eps, decay = key
                for param, grad, state, gi, salt in items:
                    factor = None
                    if grad_scale is not None:
                        hit = scale_map.get(id(grad))
                        if hit is None:
                            raise RuntimeError("deferred clip metadata is missing a gradient")
                        factor = hit[0][hit[1]]
                    launch4(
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
                        block=int(self.param_groups[gi]["block_size"]),
                        factor=factor,
                        coef=coef,
                        apply_scale=grad_scale is not None,
                        nf4=codebook("nf4", param.device),
                        dyn4=codebook(V_RULES[self.v_rule][1], param.device),
                        m4=self.m_bits == 4,
                        vrule=V_RULES[self.v_rule][0],
                    )
            return
        for key, items in grouped.items():
            beta1, beta2, eps, decay = params_by_key[key]
            small: list[tuple[torch.Tensor, torch.Tensor, dict[str, Any], int, int]] = []
            small_factors: list[torch.Tensor] = []
            for param, grad, state, gi, salt in items:
                factor = None
                if grad_scale is not None:
                    hit = scale_map.get(id(grad))
                    if hit is None:
                        raise RuntimeError("deferred clip metadata is missing a gradient")
                    factor = hit[0][hit[1]]
                if state["m"].numel() // 2048 >= 16:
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
                        factor=factor,
                        coef=coef,
                        apply_scale=grad_scale is not None,
                    )
                else:
                    small.append((param, grad, state, gi, salt))
                    small_factors.append(factor if factor is not None else grad)
            if small:
                cache[key] = launch_batched(
                    small,
                    coeff,
                    seed,
                    cache.get(key),
                    beta1=beta1,
                    beta2=beta2,
                    eps=eps,
                    decay=decay,
                    factors=small_factors if grad_scale is not None else None,
                    coef=coef,
                    apply_scale=grad_scale is not None,
                )

    @torch.no_grad()
    def _step_fused(self) -> None:
        """Advance every parameter by one Triton kernel each.

        A group's three coefficients are one buffer, so every parameter must share a
        bias correction; a parameter that missed a step falls back to the per-parameter
        arm, which keeps its own count.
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
            self._step_per_parameter()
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


def _bnb(params: list[nn.Parameter], lr: float) -> Optimizer | None:
    """`bitsandbytes.optim.AdamW8bit` when it loads, else None."""
    try:
        import bitsandbytes.optim as bnb
    except (ImportError, OSError):
        return None
    try:
        return bnb.AdamW8bit(params, lr=lr, betas=ADAMW_BETAS, weight_decay=WEIGHT_DECAY)  # type: ignore[no-any-return]
    except (RuntimeError, OSError):
        return None


def build_8bit(model: nn.Module, config: Config) -> Optimizer:
    """Build the same AdamW `build_optimizer` builds, with 8-bit moments.

    Betas and the decay partition come from the same definitions, so the comparison
    measures the quantisation and not the recipe.
    """
    from .adana import decay_groups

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
    state_bits = int(getattr(config.train, "adamw_state_bits", 8))
    factored = bool(getattr(config.train, "adamw_v_factored", False))
    if device.type == "cuda" and state_bits == 8 and not factored:
        fused = _bnb(params, config.train.lr)
        if fused is not None:
            if config.train.row_lr:
                raise SystemExit(
                    "train.row_lr needs the built-in AdamW8Bit; the fused bitsandbytes arm "
                    "does not expose the table to it"
                )
            return fused
    #: The Triton arm is the measured fast path (0.05 s against the loop's 1.5 s at the
    #: 1.605B shape). The CPU path stays on the reference loop: it is the arm the
    #: numerical tests compare against, and it is not what the card is waiting for.
    mode = "loop"
    if device.type == "cuda" and not factored:
        try:
            import triton  # noqa: F401
        except ImportError:
            mode = "loop"
        else:
            mode = "triton"
    optimizer = AdamW8Bit(
        groups,
        lr=config.train.lr,
        betas=ADAMW_BETAS,
        mode=mode,
        state_bits=state_bits,
        block_size=BLOCK_SIZE_4 if state_bits == 4 else BLOCK_SIZE,
        v_mode="factored8" if factored else "block8",
    )
    configure(optimizer, model, config.train.row_lr)
    return optimizer
