"""Packed 4-bit optimizer states: block quantisation, memory, resume, config wiring."""

from __future__ import annotations

import copy
import dataclasses
from pathlib import Path

import pytest
import torch

from dormouse_train.optim.eightbit import (
    BLOCK_SIZE,
    BLOCK_SIZE_4,
    DYN4,
    NF4,
    AdamW8Bit,
    dequantize4,
    dequantize4_dyn4,
    dequantize4_nf4,
    quantize4,
    quantize4_dyn4_sr,
    quantize4_nf4,
    state_bytes,
)


def test_quantize4_roundtrip_and_nibble_order() -> None:
    """Low nibble is the even index; block absmax bounds the round-trip error."""
    torch.manual_seed(0)
    codes, _scales = quantize4(torch.tensor([7.0, -7.0, 0.0, 1.0]), block=2)
    assert codes.dtype == torch.uint8
    # element 0 -> code +7 -> nibble 15; element 1 -> -7 -> nibble 1 => 0x1F
    # block 1: [0, 1] -> [0, 7] -> nibbles 8, 15 => 0xF8
    assert codes.tolist() == [0x1F, 0xF8]

    x = torch.randn(4096) * 0.17
    codes, scale = quantize4(x, BLOCK_SIZE_4, pad_to=BLOCK_SIZE)
    assert codes.numel() == x.numel() // 2
    assert scale.numel() == x.numel() // BLOCK_SIZE_4
    back = dequantize4(codes, scale, BLOCK_SIZE_4)[: x.numel()]
    assert (back - x).abs().max() <= float(scale.max()) / 2 + 1e-6
    assert torch.isfinite(back).all()


def test_4bit_state_is_half_the_bytes_of_8bit() -> None:
    """Both moments cost 1 B/param plus fp32 scales, against 2 B/param for int8."""
    n = 65536
    torch.manual_seed(1)
    p4 = torch.nn.Parameter(torch.randn(n))
    p8 = torch.nn.Parameter(p4.detach().clone())
    opt4 = AdamW8Bit([p4], lr=1e-3, state_bits=4)
    opt8 = AdamW8Bit([p8], lr=1e-3, state_bits=8)
    for opt, p in ((opt4, p4), (opt8, p8)):
        p.grad = torch.randn(n)
        opt.step()
    assert opt4.state_bits == 4 and opt8.state_bits == 8
    state = opt4.state[p4]
    assert state["m"].dtype == torch.uint8 and state["v"].dtype == torch.uint8
    assert state["m_scale"].dtype == torch.float32
    assert state_bytes(opt4) < 0.55 * state_bytes(opt8)
    # 2 packed moments + fp32 scales per 256-element block
    scale_bytes = 2 * (n // BLOCK_SIZE_4) * 4
    assert state_bytes(opt4) == n + scale_bytes


def test_4bit_state_dict_roundtrip_and_resume_parity() -> None:
    """Resume restores uint8 codes / fp32 scales and continues the exact trajectory."""
    shapes = [(37,), (8, 64), (2049,)]
    torch.manual_seed(7)
    grad_sequence = [[torch.randn(shape) * 1e-3 for shape in shapes] for _ in range(5)]

    def params() -> list[torch.nn.Parameter]:
        torch.manual_seed(7)
        return [torch.nn.Parameter(torch.randn(shape) * 0.02) for shape in shapes]

    def step(opt: AdamW8Bit, ps: list[torch.nn.Parameter], indices: range) -> None:
        for index in indices:
            for p, g in zip(ps, grad_sequence[index], strict=True):
                p.grad = g.clone()
            opt.step()

    twin_params = params()
    twin = AdamW8Bit(twin_params, lr=1e-3, state_bits=4, block_size=BLOCK_SIZE_4)
    step(twin, twin_params, range(5))

    first_params = params()
    first = AdamW8Bit(first_params, lr=1e-3, state_bits=4, block_size=BLOCK_SIZE_4)
    step(first, first_params, range(3))
    saved = copy.deepcopy(first.state_dict())
    at_save = [p.detach().clone() for p in first_params]

    resumed_params = [torch.nn.Parameter(w.clone()) for w in at_save]
    resumed = AdamW8Bit(resumed_params, lr=1e-3, state_bits=4, block_size=BLOCK_SIZE_4)
    resumed.load_state_dict(copy.deepcopy(saved))
    step(resumed, resumed_params, range(3, 5))

    for a, b in zip(twin_params, resumed_params, strict=True):
        assert torch.equal(a.detach(), b.detach())
    for p_twin, p_resumed in zip(twin_params, resumed_params, strict=True):
        s_twin = twin.state[p_twin]
        s_resumed = resumed.state[p_resumed]
        for key in ("m", "v"):
            assert s_resumed[key].dtype == torch.uint8
            assert torch.equal(s_resumed[key], s_twin[key])
        for key in ("m_scale", "v_scale"):
            assert s_resumed[key].dtype == torch.float32
            assert torch.allclose(s_resumed[key], s_twin[key], rtol=1e-6, atol=0.0)


def test_4bit_resume_restores_dtypes_under_bf16_shadow() -> None:
    """Torch widens state tensors to bf16 on load; the layout cast puts them back."""
    shapes = [(37,), (8, 64)]
    torch.manual_seed(11)
    params = [torch.nn.Parameter(torch.randn(shape).to(torch.bfloat16)) for shape in shapes]
    optimizer = AdamW8Bit(params, lr=1e-3, state_bits=4)
    for p in params:
        p.grad = torch.randn_like(p)
    optimizer.step()
    saved = copy.deepcopy(optimizer.state_dict())
    expected = [copy.deepcopy(optimizer.state[p]) for p in params]

    fresh = [torch.nn.Parameter(p.detach().clone()) for p in params]
    resumed = AdamW8Bit(fresh, lr=1e-3, state_bits=4)
    resumed.load_state_dict(saved)
    for index, p in enumerate(fresh):
        state = resumed.state[p]
        want = expected[index]
        for key in ("m", "v"):
            assert state[key].dtype == torch.uint8
            assert torch.equal(state[key], want[key])
        for key in ("m_scale", "v_scale"):
            assert state[key].dtype == torch.float32
            assert torch.allclose(state[key], want[key].to(torch.bfloat16).to(torch.float32))


def test_4bit_refuses_incompatible_modes() -> None:
    p = torch.nn.Parameter(torch.zeros(64))
    for kwargs in (
        {"state_bits": 4, "master": "int8"},
        {"state_bits": 4, "v_mode": "factored8"},
        {"state_bits": 4, "grad_mode": "int8"},
        {"state_bits": 4, "block_size": 255},
        {"state_bits": 5},
    ):
        with pytest.raises(ValueError):
            AdamW8Bit([p], **kwargs)


def _write_config(tmp_path: Path, **train_bits: object) -> Path:
    train_path = tmp_path / "train.bin"
    heldout = tmp_path / "heldout.bin"
    tokenizer = tmp_path / "tokenizer.json"
    train_path.write_bytes(b"\0" * 16)
    heldout.write_bytes(b"\0" * 16)
    tokenizer.write_text("{}", encoding="utf-8")
    extra = "".join(
        f"{key} = {str(value).lower() if isinstance(value, bool) else value}\n"
        for key, value in train_bits.items()
    )
    path = tmp_path / "config.toml"
    path.write_text(
        f"""
[model]
layers = 1
d_model = 32
n_heads = 4
n_kv_heads = 2
head_dim = 8
d_ffn = 64
vocab = 257
seq_len = 16
attn_pattern = ["gqa"]

[data]
train = "{train_path}"
heldout = "{heldout}"
tokenizer = "{tokenizer}"
dtype = "uint16"

[train]
tokens = 1000
batch = 1
lr = 1e-3
warmup = 0.01
schedule = "wsd"
seed = 7
out = "runs/test4"
eval_batches = 1
eval_every = 500
ckpt_every = 500
grad_clip = 1.0
bytes_per_token = 4.0
grad_checkpoint = false
{extra}""",
        encoding="utf-8",
    )
    return path


def test_config_and_resume_key_and_build_8bit(tmp_path: Path) -> None:
    """The opt-in field defaults to 8, accepts 4 only on adamw8bit, and is a resume key."""
    from dormouse_train.config_load import load_config
    from dormouse_train.model.model import DormouseModel
    from dormouse_train.optim.eightbit import build_8bit
    from dormouse_train.train.resume import _RESUME_KEYS

    assert ("train", "adamw_state_bits") in _RESUME_KEYS
    assert ("train", "adamw_v_factored") in _RESUME_KEYS
    default = load_config(_write_config(tmp_path))
    assert default.train.adamw_state_bits == 8

    four = load_config(_write_config(tmp_path, optimizer='"adamw8bit"', adamw_state_bits=4))
    assert four.train.adamw_state_bits == 4
    model = DormouseModel(four.model)
    optimizer = build_8bit(model, four)
    assert model.parameters() is not None
    assert getattr(optimizer, "state_bits", None) == 4
    assert optimizer.param_groups[0]["block_size"] == BLOCK_SIZE_4

    with pytest.raises(ValueError, match="adamw_state_bits must be 4 or 8"):
        load_config(_write_config(tmp_path, adamw_state_bits=5))
    with pytest.raises(ValueError, match="needs optimizer='adamw8bit'"):
        load_config(_write_config(tmp_path, adamw_state_bits=4))

    factored = load_config(_write_config(tmp_path, optimizer='"adamw8bit"', adamw_v_factored=True))
    assert factored.train.adamw_v_factored is True
    fact_opt = build_8bit(DormouseModel(factored.model), factored)
    assert fact_opt.v_mode == "factored8" and fact_opt.mode == "loop"
    with pytest.raises(ValueError, match="stores 8-bit m"):
        load_config(
            _write_config(
                tmp_path,
                optimizer='"adamw8bit"',
                adamw_state_bits=4,
                adamw_v_factored=True,
            )
        )

    # dataclasses.replace keeps Config immutable in the rest of the tree.
    assert dataclasses.replace(four.train, adamw_state_bits=4).adamw_state_bits == 4


def test_factored_v_scales_per_matrix_for_stacked_experts() -> None:
    """A 3-D expert stack keeps vr/vc per expert and one fp32 scale per expert."""
    from dormouse_train.optim.eightbit import state_bytes

    torch.manual_seed(5)
    param = torch.nn.Parameter(torch.zeros(4, 32, 64))
    optimizer = AdamW8Bit([param], lr=1e-3, v_mode="factored8")
    for _ in range(3):
        param.grad = torch.randn_like(param)
        optimizer.step()
    state = optimizer.state[param]
    assert state["vr"].shape == (4, 32) and state["vc"].shape == (4, 64)
    assert state["vr_scale"].shape == (4, 1) and state["vc_scale"].shape == (4, 1)
    assert state["vr_err"].dtype == torch.float32
    # v factors cost kilobytes; the 8-bit m (1 B/param) dominates the state.
    assert state_bytes(optimizer) < 1.3 * param.numel()
    assert state_bytes(optimizer) < 0.65 * 2 * param.numel()


def test_zip_sr_codebooks_pin_exact_levels_and_pack_nibbles() -> None:
    """NF4/Dyn4 codebooks decode every code exactly and included zero is exact."""
    assert NF4.numel() == 16 and DYN4.numel() == 16
    assert torch.equal(NF4, NF4.sort().values) and torch.equal(DYN4, DYN4.sort().values)
    assert float(NF4[7]) == 0.0 and float(DYN4[0]) == 0.0
    codes, scale = quantize4_nf4(NF4.clone(), block=16)
    assert torch.equal(scale, torch.ones(1))
    assert torch.equal(dequantize4_nf4(codes, scale, block=16), NF4)
    # Dyn4 SR on exact levels picks the exact level (lower weight zero).
    generator = torch.Generator().manual_seed(3)
    codes, scale = quantize4_dyn4_sr(
        DYN4.clone(), block=16, bias_correction=0.05, eps=1e-8, generator=generator
    )
    assert torch.equal(scale, torch.ones(1))
    assert torch.equal(dequantize4_dyn4(codes, scale, block=16), DYN4)
    # All-zero block decodes to exact zero, not a positive floor.
    for quantizer, decode in (
        (quantize4_nf4, dequantize4_nf4),
        (quantize4_dyn4_sr, dequantize4_dyn4),
    ):
        zero_codes, zero_scale = quantizer(torch.zeros(256), block=128)
        decoded = decode(zero_codes, zero_scale, block=128)
        assert torch.equal(decoded, torch.zeros(256))
        assert torch.isfinite(decoded).all()


def test_zip_sr_rounds_in_preconditioner_space_not_state_space() -> None:
    """Update-SR keeps rare zero selections rare and matches the preconditioner mean."""
    block = 128
    eps = 1e-8
    bias = 0.05

    def preconditioner(value: torch.Tensor) -> torch.Tensor:
        return 1.0 / ((value / bias).clamp_min(0.0).sqrt() + eps)

    # Moderate cell between Dyn4[6] and Dyn4[7]: both levels are sampled and their
    # preconditioner mean tracks the true value.
    x = 0.12
    blocks = 4000
    values = torch.zeros(block * blocks)
    values[::block] = 1.0
    values.view(-1, block)[:, 1:] = x
    generator = torch.Generator().manual_seed(5)
    codes, scale = quantize4_dyn4_sr(
        values, block=block, bias_correction=bias, eps=eps, generator=generator
    )
    decoded = dequantize4_dyn4(codes, scale, block=block).reshape(-1, block)[:, 1:]
    assert decoded.unique().numel() == 2
    ratio = float(preconditioner(decoded).mean() / preconditioner(torch.tensor(x)))
    assert 0.99 < ratio < 1.01, ratio

    # Near-zero cell: state-space SR would select zero ~85% of the time; Update-SR
    # selects zero with O(eps) probability, so essentially every sample is positive.
    tiny = 0.0005
    values[::block] = 1.0
    values.view(-1, block)[:, 1:] = tiny
    generator = torch.Generator().manual_seed(6)
    codes, scale = quantize4_dyn4_sr(
        values, block=block, bias_correction=bias, eps=eps, generator=generator
    )
    decoded = dequantize4_dyn4(codes, scale, block=block).reshape(-1, block)[:, 1:]
    assert float((decoded == 0).float().mean()) < 1e-3, "zero-point failure survived"
    positive = decoded[decoded > 0]
    assert torch.allclose(positive, torch.full_like(positive, float(scale[0]) * float(DYN4[1])))


def test_zip_sr_optimizer_state_bytes_and_steps_stay_finite() -> None:
    """Packed ZIP-SR moments keep the 4-bit footprint and move a bf16 shadow."""
    torch.manual_seed(13)
    n = 4096
    param = torch.nn.Parameter(torch.randn(n, dtype=torch.bfloat16) * 0.02)
    optimizer = AdamW8Bit([param], lr=1e-3, state_bits=4, block_size=BLOCK_SIZE_4)
    start = param.detach().clone()
    for _ in range(10):
        param.grad = torch.randn_like(param) * 1e-3
        optimizer.step()
    assert torch.isfinite(param).all()
    assert not torch.equal(param.detach(), start)
    state = optimizer.state[param]
    assert state["m"].dtype == torch.uint8 and state["v"].dtype == torch.uint8
    assert state["m_scale"].dtype == torch.float32 and state["v_scale"].dtype == torch.float32
    scale_bytes = 2 * (n // BLOCK_SIZE_4) * 4
    assert state_bytes(optimizer) == n + scale_bytes


def test_mixed_m8_v4_and_fallback_rules_state_roundtrip() -> None:
    """Mixed 8-bit m + 4-bit v keeps its state layout and resumes exact codes."""
    n = 4096
    for rule in ("zip", "lin4nz_rtn", "dyn4nz_sr"):
        torch.manual_seed(17)
        param = torch.nn.Parameter(torch.randn(n, dtype=torch.bfloat16) * 0.02)
        optimizer = AdamW8Bit(
            [param],
            lr=1e-3,
            state_bits=4,
            block_size=BLOCK_SIZE_4,
            m_bits=8,
            v_rule=rule,
        )
        for _ in range(3):
            param.grad = torch.randn_like(param) * 1e-3
            optimizer.step()
        state = optimizer.state[param]
        assert state["m"].dtype == torch.int8 and state["v"].dtype == torch.uint8
        assert state_bytes(optimizer) == n + n // 2 + 2 * (n // BLOCK_SIZE_4) * 4
        saved = copy.deepcopy(optimizer.state_dict())
        fresh = torch.nn.Parameter(param.detach().clone())
        resumed = AdamW8Bit(
            [fresh],
            lr=1e-3,
            state_bits=4,
            block_size=BLOCK_SIZE_4,
            m_bits=8,
            v_rule=rule,
        )
        resumed.load_state_dict(saved)
        for key in ("m", "v"):
            assert resumed.state[fresh][key].dtype == state[key].dtype
            assert torch.equal(resumed.state[fresh][key], state[key])
        for key in ("m_scale", "v_scale"):
            assert resumed.state[fresh][key].dtype == torch.float32
