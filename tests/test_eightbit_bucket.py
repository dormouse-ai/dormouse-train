"""Bucketed triton launches must be the per-parameter launch, grouped.

The batched kernel dereferences a pointer table into each parameter's own
allocations, so the state layout and `state_dict` are untouched and the
rounding stream keeps its per-parameter salt. These tests pin: identical
outputs to the old per-parameter loop (the helper below is that loop,
verbatim), frozen and grad-less parameters skipped before any state is
allocated, and a fused run resumed from its own `state_dict`.
"""

from __future__ import annotations

import pytest
import torch

SHAPES = [(2049,), (768, 64), (768,), ()]


def _params(dtype: torch.dtype, device: torch.device) -> list[torch.nn.Parameter]:
    generator = torch.Generator(device=device).manual_seed(11)
    params = [
        torch.nn.Parameter(
            (torch.randn(shape, generator=generator, device=device) * 0.02).to(dtype)
        )
        for shape in SHAPES
    ]
    for param in params:
        param.grad = (torch.randn_like(param.float()) * 1e-3).to(dtype)
    return params


def _optimizer(params: list[torch.nn.Parameter], mode: str) -> torch.optim.Optimizer:
    from dormouse_train.optim.eightbit import AdamW8Bit

    decay, no_decay = params[:2], params[2:]
    return AdamW8Bit(
        [
            {"params": decay, "lr": 1e-3, "weight_decay": 0.1, "eps": 1e-8},
            {"params": no_decay, "lr": 2e-3, "weight_decay": 0.0, "eps": 1e-6},
        ],
        mode=mode,
    )


def _old_step(optimizer: torch.optim.Optimizer, k: int) -> None:
    """The pre-bucket `_launch_fused` body, one `launch` per parameter."""
    from dormouse_train.optim.eightbit import AdamW8Bit
    from dormouse_train.optim.eightbit_triton import launch

    assert isinstance(optimizer, AdamW8Bit)
    for group in optimizer.param_groups:
        block = int(group["block_size"])
        for param in group["params"]:
            if param.grad is not None:
                optimizer._ready(param, block)["step"] = k
    optimizer.prepare(k)
    for gi, group in enumerate(optimizer.param_groups):
        beta1, beta2 = group["betas"]
        for salt, param in enumerate(group["params"]):
            if param.grad is None:
                continue
            launch(
                param,
                param.grad,
                optimizer._ready(param, int(group["block_size"])),
                optimizer._coeff_rows[gi],
                optimizer._seed_rows[gi],
                beta1=beta1,
                beta2=beta2,
                eps=float(group["eps"]),
                decay=float(group["weight_decay"]),
                salt=salt,
            )


def _rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    scale = b.float().abs().max().item()
    return (a.float() - b.float()).abs().max().item() / max(scale, 1e-30)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_launch_matches_the_per_parameter_launch(dtype: torch.dtype) -> None:
    if not torch.cuda.is_available():
        pytest.skip("the triton buckets run on CUDA only")
    device = torch.device("cuda")
    base = _params(dtype, device)
    fused_params = [torch.nn.Parameter(p.detach().clone()) for p in base]
    old_params = [torch.nn.Parameter(p.detach().clone()) for p in base]
    for fused, old, ref in zip(fused_params, old_params, base, strict=True):
        fused.grad = ref.grad.clone()
        old.grad = ref.grad.clone()
    fused_opt = _optimizer(fused_params, "triton")
    old_opt = _optimizer(old_params, "triton")
    for k in (1, 2, 3):
        fused_opt.step()
        _old_step(old_opt, k)
        for fused, old in zip(fused_params, old_params, strict=True):
            assert _rel_err(fused.detach(), old.detach()) <= 1e-6, (dtype, k)
            for key in ("m", "v", "m_scale", "v_scale"):
                assert _rel_err(fused_opt.state[fused][key], old_opt.state[old][key]) <= 1e-6, (
                    dtype,
                    k,
                    key,
                )


def test_frozen_and_gradless_parameters_are_never_touched() -> None:
    from dormouse_train.optim.eightbit import AdamW8Bit
    from dormouse_train.optim.eightbit_triton import bucket_specs

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    mode = "triton" if device.type == "cuda" else "loop"
    stepped = _params(torch.float32, device)
    frozen = torch.nn.Parameter(torch.ones(512, device=device), requires_grad=False)
    gradless = torch.nn.Parameter(torch.ones(512, device=device))
    optimizer = AdamW8Bit(
        [
            {"params": [*stepped[:2], frozen], "lr": 1e-3, "weight_decay": 0.1},
            {"params": [*stepped[2:], gradless], "lr": 1e-3, "weight_decay": 0.0},
        ],
        mode=mode,
    )
    order, specs, fallbacks = bucket_specs(optimizer.param_groups, optimizer._ready)
    seen_ids = {id(entry[0]) for key in order for entry in specs[key]}
    seen_ids |= {id(entry[0]) for entry in fallbacks}
    assert id(frozen) not in seen_ids and id(gradless) not in seen_ids
    assert all(id(param) in seen_ids for param in stepped)
    if device.type == "cuda":
        # One bucket per param group here: decay and eps differ by group,
        # so a key that ignored either would merge them into one launch.
        assert {key[0] for key in order} == {0, 1}
        assert {key[6] for key in order} == {True, False}
    frozen_before = frozen.detach().clone()
    gradless_before = gradless.detach().clone()
    optimizer.step()
    assert torch.equal(frozen.detach(), frozen_before)
    assert torch.equal(gradless.detach(), gradless_before)
    assert frozen not in optimizer.state and gradless not in optimizer.state


def test_a_fused_run_resumes_from_its_own_state_dict() -> None:
    #: fp32 weights only: torch's load cast is lossless there (codes widen
    #: exactly and narrow back). For bf16 weights it also rounds the fp32
    #: scales to bf16 in every arm, so a resumed bf16 run cannot promise
    #: 1e-6 against the continuous one; see the dtype test below.
    if not torch.cuda.is_available():
        pytest.skip("the triton buckets run on CUDA only")
    import copy

    device = torch.device("cuda")
    base = _params(torch.float32, device)
    continuous = [torch.nn.Parameter(p.detach().clone()) for p in base]
    for param, ref in zip(continuous, base, strict=True):
        param.grad = ref.grad.clone()
    continuous_opt = _optimizer(continuous, "triton")
    continuous_opt.step()
    continuous_opt.step()
    saved_weights = [p.detach().clone() for p in continuous]
    #: `state_dict` shares storage with the live state; a checkpoint writes
    #: it to disk at once, so snapshot it the same way before stepping on.
    saved_state = copy.deepcopy(continuous_opt.state_dict())
    continuous_opt.step()
    expected = [p.detach().clone() for p in continuous]

    resumed = [torch.nn.Parameter(w.clone()) for w in saved_weights]
    for param, ref in zip(resumed, base, strict=True):
        param.grad = ref.grad.clone()
    resumed_opt = _optimizer(resumed, "triton")
    resumed_opt.load_state_dict(saved_state)
    for param in resumed:
        #: Torch's load casts state to the weight dtype; the optimizer must
        #: hand back the int8/fp32 layout it wrote.
        assert resumed_opt.state[param]["m"].dtype == torch.int8
        assert resumed_opt.state[param]["m_scale"].dtype == torch.float32
    resumed_opt.step()
    for got, want in zip(resumed, expected, strict=True):
        assert _rel_err(got.detach(), want) <= 1e-6
    for key in ("m", "v", "m_scale", "v_scale"):
        for got_param, want_param in zip(resumed, continuous, strict=True):
            assert (
                _rel_err(resumed_opt.state[got_param][key], continuous_opt.state[want_param][key])
                <= 1e-6
            )


def test_load_restores_the_written_dtypes_for_bf16_weights() -> None:
    if not torch.cuda.is_available():
        pytest.skip("the triton buckets run on CUDA only")
    import copy

    device = torch.device("cuda")
    base = _params(torch.bfloat16, device)
    params = [torch.nn.Parameter(p.detach().clone()) for p in base]
    for param, ref in zip(params, base, strict=True):
        param.grad = ref.grad.clone()
    optimizer = _optimizer(params, "triton")
    optimizer.step()
    saved = copy.deepcopy(optimizer.state_dict())

    restored = [torch.nn.Parameter(p.detach().clone()) for p in params]
    restored_opt = _optimizer(restored, "triton")
    restored_opt.load_state_dict(saved)
    for param, ref_param in zip(restored, params, strict=True):
        state = restored_opt.state[param]
        assert state["m"].dtype == torch.int8 and state["v"].dtype == torch.int8
        assert state["m_scale"].dtype == torch.float32
        assert torch.equal(state["m"], optimizer.state[ref_param]["m"])
        assert int(state["step"]) == 1
