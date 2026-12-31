"""AdamW8Bit resume must restore int8 codes and fp32 scales, not the param dtype.

Torch's ``Optimizer.load_state_dict`` casts every state tensor to the parameter
dtype, so under a bf16 shadow the int8 moment codes widen to bf16 and the fp32
block scales narrow to bf16 on every resume. ``AdamW8Bit.load_state_dict``
casts them back after ``super()``; these tests pin that behaviour and the
resulting uninterrupted-vs-resumed step parity.
"""

from __future__ import annotations

import copy

import torch

from dormouse_train.optim.eightbit import AdamW8Bit

SHAPES = [(37,), (8, 64), (2049,)]
MODES = ("loop",)


def _params(dtype: torch.dtype, seed: int = 7) -> list[torch.nn.Parameter]:
    generator = torch.Generator().manual_seed(seed)
    return [
        torch.nn.Parameter(torch.randn(shape, generator=generator).to(dtype) * 0.02)
        for shape in SHAPES
    ]


def _grads(params: list[torch.nn.Parameter], seed: int = 123) -> list[list[torch.Tensor]]:
    generator = torch.Generator().manual_seed(seed)
    return [[torch.randn(shape, generator=generator) * 1e-3 for shape in SHAPES] for _ in range(8)]


def _set_grads(params: list[torch.nn.Parameter], grads: list[torch.Tensor]) -> None:
    for param, grad in zip(params, grads, strict=True):
        param.grad = grad.clone().to(param.dtype)


def _step_n(
    optimizer: AdamW8Bit,
    params: list[torch.nn.Parameter],
    grad_sequence: list[list[torch.Tensor]],
    start: int,
    count: int,
) -> None:
    for i in range(start, start + count):
        _set_grads(params, grad_sequence[i])
        optimizer.step()


def test_load_state_dict_restores_int8_codes_and_fp32_scales() -> None:
    """bf16 params: codes come back int8-exact, scales fp32 at bf16-rounded values."""
    for mode in MODES:
        for dtype in (torch.bfloat16, torch.float32):
            params = _params(dtype)
            grad_sequence = _grads(params)
            optimizer = AdamW8Bit(params, lr=1e-3, mode=mode)
            _step_n(optimizer, params, grad_sequence, 0, 2)
            saved = copy.deepcopy(optimizer.state_dict())

            fresh = _params(dtype)
            resumed = AdamW8Bit(fresh, lr=1e-3, mode=mode)
            resumed.load_state_dict(copy.deepcopy(saved))

            saved_state = saved["state"]
            for index, param in enumerate(fresh):
                state = resumed.state[param]
                expected = saved_state[index]
                for key in ("m", "v"):
                    assert state[key].dtype == torch.int8, (mode, dtype, key)
                    assert torch.equal(state[key], expected[key]), (mode, dtype, key)
                for key in ("m_scale", "v_scale"):
                    assert state[key].dtype == torch.float32, (mode, dtype, key)
                    want = (
                        expected[key]
                        if dtype == torch.float32
                        else expected[key].to(torch.bfloat16).to(torch.float32)
                    )
                    assert torch.equal(state[key], want), (mode, dtype, key)
                assert int(state["step"]) == 2


def test_resume_step_parity_with_uninterrupted_twin() -> None:
    """fp32: save at step 3, load, step 2 more == 5 uninterrupted steps, exactly."""
    for mode in MODES:
        grad_sequence = _grads(_params(torch.float32))

        twin_params = _params(torch.float32)
        twin = AdamW8Bit(twin_params, lr=1e-3, mode=mode)
        _step_n(twin, twin_params, grad_sequence, 0, 5)

        first_params = _params(torch.float32)
        first = AdamW8Bit(first_params, lr=1e-3, mode=mode)
        _step_n(first, first_params, grad_sequence, 0, 3)
        saved = copy.deepcopy(first.state_dict())
        at_save = [param.detach().clone() for param in first_params]

        resumed_params = [torch.nn.Parameter(weight.clone()) for weight in at_save]
        resumed = AdamW8Bit(resumed_params, lr=1e-3, mode=mode)
        resumed.load_state_dict(copy.deepcopy(saved))
        _step_n(resumed, resumed_params, grad_sequence, 3, 2)

        for twin_param, resumed_param in zip(twin_params, resumed_params, strict=True):
            maxdiff = (twin_param.detach() - resumed_param.detach()).abs().max()
            assert maxdiff.item() == 0.0, mode
            twin_state = twin.state[twin_param]
            resumed_state = resumed.state[resumed_param]
            assert int(resumed_state["step"]) == int(twin_state["step"]) == 5
            for key in ("m", "v"):
                assert resumed_state[key].dtype == torch.int8, (mode, key)
                assert torch.equal(resumed_state[key], twin_state[key]), (mode, key)
            for key in ("m_scale", "v_scale"):
                assert resumed_state[key].dtype == torch.float32, (mode, key)
                assert torch.allclose(resumed_state[key], twin_state[key], rtol=1e-6, atol=0.0), (
                    mode,
                    key,
                )


def test_resume_restores_int8_master_and_factored_v_layouts() -> None:
    """The narrower state tensors come back at their stored dtypes after a resume."""
    params = _params(torch.bfloat16)
    grad_sequence = _grads(params)
    optimizer = AdamW8Bit(params, lr=1e-3, master="int8", v_mode="factored8")
    _step_n(optimizer, params, grad_sequence, 0, 2)
    saved = copy.deepcopy(optimizer.state_dict())
    expected = [copy.deepcopy(optimizer.state[param]) for param in params]

    fresh = _params(torch.bfloat16)
    resumed = AdamW8Bit(fresh, lr=1e-3, master="int8", v_mode="factored8")
    resumed.load_state_dict(saved)

    for index, param in enumerate(fresh):
        state = resumed.state[param]
        want = expected[index]
        keys = [
            ("wm", torch.int8),
            ("w_scale", torch.float32),
        ]
        if param.ndim == 2:
            keys += [
                ("vr", torch.int8),
                ("vc", torch.int8),
                ("vr_scale", torch.float32),
                ("vc_scale", torch.float32),
                ("vr_err", torch.float32),
                ("vc_err", torch.float32),
            ]
        for key, dtype in keys:
            assert state[key].dtype == dtype, key
            if dtype == torch.int8:
                assert torch.equal(state[key], want[key]), key
            else:
                # super().load_state_dict narrowed fp32 to bf16 first; the layout
                # cast restores the dtype but not the bits rounded away.
                assert torch.allclose(state[key], want[key].to(torch.bfloat16).to(torch.float32)), (
                    key
                )
