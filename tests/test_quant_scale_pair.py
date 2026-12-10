"""The scale a quantiser divides by must be the scale the decoder multiplies by.

Five arms store a scale in a different container than the fp32 value they computed
it from: the fp4 activation store (bf16), the slot table (fp16), the rotated INT4
activation (an `eps` added only to the divisor), the fp4 backward's shift (folded
before the unscale read it) and the e4m3 pair pack (no ceiling). Each check below
fails on the arm that broke the pair, not on a shape.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest
import torch
from torch import nn

from dormouse_train.model import actstore, fp4_bwd, lowbit_mm, slots
from dormouse_train.model.hbit import quantize_int4
from dormouse_train.model.quant import (
    NativeTernaryLinear,
    prepare,
    set_code_cache,
)


class _Launches:
    """A stand-in for one Triton kernel: records its name when launched."""

    def __init__(self, name: str, log: list[str]) -> None:
        self.name = name
        self.log = log

    def __getitem__(self, grid: object) -> object:
        """Return the launch callable a `kernel[grid](...)` expression uses."""

        def launch(*args: object, **kwargs: object) -> None:
            self.log.append(self.name)

        return launch


def test_store_fp4_divides_by_the_bf16_scale_it_stores() -> None:
    """The codes are bucketed against the stored scale, not the fp32 one.

    `amax=1.0` gives `1/6`, whose bf16 rounding is 0.195% high. The probe sits
    between the two 3.5 boundaries, so the fp32 divisor picks level 4.0 and the
    stored divisor picks 3.0.
    """
    x = torch.full((1, 32), 1e-4)
    x[0, 0] = 1.0
    stored = (torch.tensor(1.0) / 6.0).to(torch.bfloat16).float()
    x[0, 1] = 3.5 * ((float(stored) + 1.0 / 6.0) / 2.0)

    packed, scales = actstore.store_fp4(x)
    step = scales.reshape(-1, 1).float()
    normal = x.reshape(-1, 32).float() / step
    index = torch.bucketize(normal.abs(), torch.tensor(actstore._BOUND_VALUES))
    level = torch.tensor(actstore.E2M1_LEVELS)[index]
    want = (torch.sign(normal) * level * step).reshape(x.shape)
    got = actstore.load_fp4(packed, scales, tuple(x.shape), x.dtype)
    assert torch.equal(want, got)


def test_quantize_int4_does_not_annihilate_a_row_below_eps() -> None:
    """A row whose absmean is under `eps` must still round to its own levels."""
    x = torch.linspace(1.0, 2.0, 64).reshape(2, 32) * 1e-9
    assert torch.count_nonzero(quantize_int4(x)) == x.numel()


def test_quantize_int4_is_scale_equivariant() -> None:
    """`q(k·x) = k·q(x)`: a divisor shifted by a constant `eps` breaks this."""
    torch.manual_seed(1)
    x = torch.randn(3, 64) * 1e-3
    scaled = quantize_int4(x * 1e-3)
    assert torch.allclose(scaled * 1e3, quantize_int4(x), rtol=1e-5)


def test_the_slot_threshold_uses_the_fp16_scale_it_stores() -> None:
    """The stored scale is fp16; a code decided at the fp32 threshold is a mismatch."""
    slot = slots.SlotMemory(
        vocab=8,
        d_model=16,
        slot_bits=4,
        d_slot=4,
        scheme="two_level",
        n_attr=4,
        attr_base=4,
        marker=7,
    )
    mean = torch.tensor(0.1)
    low = 0.5 * float(mean.half().float())
    high = 0.5 * float(mean)
    probe = (low + high) / 2.0
    values = torch.tensor([[probe, 0.1, 0.1, 0.2 - probe]])
    slot.write_keys(torch.zeros(1, dtype=torch.long), torch.zeros(1, dtype=torch.long), values)
    #: The probe is above the fp16 threshold and below the fp32 one.
    assert slot.codes[0, 0] != 0
    assert float(slot.scales[0]) == float(mean.half())


def test_the_transposed_pack_leaves_the_shift_for_the_fold_after_unscale(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`quantise_transposed` must not replace the shift its codes were divided by."""
    log: list[str] = []
    monkeypatch.setattr(fp4_bwd, "_pack_t_kernel", _Launches("pack", log))
    monkeypatch.setattr(fp4_bwd, "_step_shift_kernel", _Launches("fold", log))
    module = nn.Linear(64, 64, bias=False)
    x = torch.randn(64, 64)

    fp4_bwd.quantise_transposed(x, module, "dw")  # seeds, then packs
    state = module.__dict__["_fp4_shift"]["dw"][0].clone()
    log.clear()

    fp4_bwd.quantise_transposed(x, module, "dw")
    assert log == ["pack"], "the quantiser folded the shift before the unscale read it"
    assert torch.equal(state, module.__dict__["_fp4_shift"]["dw"][0])

    fp4_bwd.step(module, "dw")
    assert log == ["pack", "fold"], "the fold after the unscale must own the update"


def _e4m3(value: float) -> float:
    """Round a non-negative step to the nearest e4m3fn value, saturating at 448.

    Derived from the format (one sign, four exponent bits with bias 7, three mantissa
    bits, subnormals at 2^-9), not from the kernel's cast.
    """
    v = float(np.minimum(value, 448.0))
    if v <= 0.0:
        return 0.0
    step = 2.0**-9 if v < 2.0**-6 else 2.0 ** (int(np.floor(np.log2(v))) - 3)
    return float(np.minimum(np.round(v / step) * step, 448.0))


def _clamped_scale(amax: float) -> float:
    """The scale the format allows: `amax/6`, clamped at 448, rounded to e4m3, floored."""
    step = max(amax / 6.0, 1e-8)
    return max(_e4m3(min(step, 448.0)), 0.001953125)


#: The interpreter runs the Triton kernel on CPU and must be selected before Triton is
#: imported, so the probe is a fresh process. It returns the stored scale and the top
#: nibble of the row whose amax seeded it.
_PACK_PROBE = textwrap.dedent(
    """
    import json
    import sys

    import torch

    from dormouse_train.model import fp4_bwd

    amax = float(sys.argv[1])
    x = torch.zeros(64, 64)
    x[0, 0] = amax
    packed, scales = fp4_bwd.quantise_transposed(x)
    json.dump(
        {
            "scale": float(scales.to(torch.float32)[0]),
            "code": int(packed.view(torch.uint8)[0, 0]) & 0x0F,
        },
        sys.stdout,
    )
    """
)


def _quantise_transposed_scale(amax: float) -> dict[str, float]:
    done = subprocess.run(
        [sys.executable, "-c", _PACK_PROBE, str(amax)],
        capture_output=True,
        text=True,
        timeout=120,
        env={**os.environ, "TRITON_INTERPRET": "1"},
    )
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("amax", [2700.0, 3000.0])
def test_quantise_transposed_stores_the_clamped_e4m3_scale(amax: float) -> None:
    """An `amax` above 2688 asks for a step past e4m3's 448 maximum. The pack must
    store the clamped 448 it divided the codes by; without the ceiling the cast
    saturates to a different value (measured: 256 at amax 3000) and every nibble is
    decoded against a scale the row never used."""
    packed = _quantise_transposed_scale(amax)
    assert packed["scale"] == pytest.approx(_clamped_scale(amax))
    assert packed["scale"] == 448.0
    assert packed["code"] == 7, "the outlier must saturate the top e2m1 level"


def test_prepare_does_not_rebuild_a_frozen_weight_code() -> None:
    """A frozen ternary weight cannot change, so its cached code stays across steps."""
    set_code_cache(True)
    try:
        module = nn.Sequential(NativeTernaryLinear(8, 4), NativeTernaryLinear(4, 4))
        assert prepare(module) == 2
        module[0].weight.requires_grad_(False)
        module[0].scale.requires_grad_(False)
        frozen = module[0].__dict__["_codes"]["weight"][3]
        trainable = module[1].__dict__["_codes"]["weight"][3]
        assert prepare(module) == 1
        assert module[0].__dict__["_codes"]["weight"][3] is frozen
        assert module[1].__dict__["_codes"]["weight"][3] is not trainable
    finally:
        set_code_cache(True)


def test_the_int4_block_round_trips_exactly_with_the_ternary_body(tmp_path) -> None:
    """`hi_precision_blocks` builds block 0 at int4; a reload must reproduce its logits
    and its gradient bit for bit, scales and non-persistent level table included."""
    from dormouse_train.config import Config, DataConfig, ModelConfig, TrainConfig
    from dormouse_train.model.model import DormouseModel
    from dormouse_train.train.checkpoint import load, save

    config = ModelConfig(
        layers=2,
        d_model=32,
        n_heads=4,
        n_kv_heads=2,
        head_dim=8,
        d_ffn=64,
        vocab=256,
        seq_len=16,
        weight_qat="ternary_native",
        hi_precision_blocks=1,
        lowbit_mode="nvfp4",
    )
    train_bin = tmp_path / "train.bin"
    train_bin.write_bytes(b"\0" * 64)
    heldout = tmp_path / "heldout.bin"
    heldout.write_bytes(b"\0" * 64)
    run = Config(
        model=config,
        data=DataConfig(
            train=train_bin,
            heldout=heldout,
            tokenizer=tmp_path / "tokenizer.json",
            dtype="uint16",
        ),
        train=TrainConfig(
            tokens=64,
            batch=1,
            lr=1e-3,
            warmup=0.0,
            schedule="wsd",
            seed=7,
            out=tmp_path / "run",
            ckpt_every=1,
            eval_batches=1,
            eval_every=1,
            grad_clip=1.0,
            bytes_per_token=4.0,
            grad_checkpoint=False,
        ),
    )

    lowbit_mm.set_mode("nvfp4")
    try:
        torch.manual_seed(0)
        model = DormouseModel(config)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        x = torch.randint(0, config.vocab, (2, 16))
        y = torch.randint(0, config.vocab, (2, 16))
        want = model(x).detach()
        model.zero_grad(set_to_none=True)
        model.loss(x, y).backward()
        grad = model.get_parameter("blocks.0.attn.q_proj.weight").grad
        assert grad is not None and torch.count_nonzero(grad) > 0

        path = save(tmp_path / "ckpt.pt", model=model, optimizer=optimizer, step=1, config=run)
        torch.manual_seed(123)
        fresh = DormouseModel(config)
        fresh.load_state_dict(load(path).model)
        assert type(fresh.blocks[0].attn.q_proj).__name__ == "NativeInt4Linear"
        assert torch.equal(want, fresh(x).detach())

        fresh.zero_grad(set_to_none=True)
        fresh.loss(x, y).backward()
        again = fresh.get_parameter("blocks.0.attn.q_proj.weight").grad
        assert again is not None and torch.equal(grad, again)
    finally:
        lowbit_mm.set_mode("off")


def test_the_eight_bit_weight_operand_is_exact() -> None:
    """`int8` and `fp8` must both carry `-1/0/+1` with no error of their own."""
    t = torch.tensor([[-1, 0, 1, 1], [0, -1, 0, 1]])
    for mode in ("int8", "fp8"):
        assert torch.equal(lowbit_mm.weight_codes(t, mode).to(torch.float32), t.float())
    module = nn.Linear(128, 128, bias=False)
    for mode in ("int8", "fp8"):
        lowbit_mm.set_mode(mode)
        try:
            #: Neither 8-bit mode may claim a projection on a host tensor.
            assert (
                lowbit_mm.ternary_linear(
                    module, torch.randn(2, 128), module.weight, torch.tensor(1.0)
                )
                is None
            )
        finally:
            lowbit_mm.set_mode("off")
