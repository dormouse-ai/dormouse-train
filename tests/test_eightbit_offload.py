"""Optimizer-state offload (`offload_states=True`) must be one optimizer, staged.

The offloaded step runs the batched arm's arithmetic on buffers staged from
pinned host state, so in fp32 it agrees with the resident arms bit for bit, and
in bf16 it agrees with the resident batched arm when the rounding seed is reset
identically (the draw covers the same padded chunk shape). State keys and
shapes are the resident ones, so a checkpoint loads across placements.
"""

from __future__ import annotations

import pytest
import torch

from dormouse_train.optim import eightbit

#: One of every shape the 1.605B model has, as in `test_eightbit_arms.py`.
SHAPES = [
    (3168, 768),
    (768, 3168),
    (768,),
    (64, 768),
    (8, 768),
    (512, 64),
    (768, 512),
    (128, 768),
    (8, 64),
    (64,),
    (512,),
    (),
    (2049,),
]

CHUNK = 4096


def _zoo(dtype: torch.dtype, device: torch.device) -> list[torch.nn.Parameter]:
    # The grads below draw from the global generator (`randn_like` takes none), so
    # reseed it: two zoos must hold identical weights *and* gradients.
    torch.manual_seed(0)
    generator = torch.Generator(device=device).manual_seed(7)
    params = [
        torch.nn.Parameter(torch.randn(shape, generator=generator, device=device) * 0.02)
        for shape in SHAPES
    ]
    for param in params:
        param.data = param.data.to(dtype)
        param.grad = (torch.randn_like(param) * 1e-3).to(dtype)
    return params


def _run(
    mode: str,
    dtype: torch.dtype,
    device: torch.device,
    steps: int,
    *,
    offload: bool = False,
    seed_per_step: int | None = None,
) -> tuple[list[torch.nn.Parameter], eightbit.AdamW8Bit]:
    params = _zoo(dtype, device)
    optimizer = eightbit.AdamW8Bit(params, lr=1e-4, mode=mode, offload_states=offload)
    for step in range(steps):
        if seed_per_step is not None:
            torch.manual_seed(seed_per_step + step)
        optimizer.step()
    return params, optimizer


def _rel_err(a: list[torch.nn.Parameter], b: list[torch.nn.Parameter]) -> float:
    worst = 0.0
    for x, y in zip(a, b, strict=False):
        diff = (x.detach().double() - y.detach().double()).abs()
        scale = y.detach().double().abs().clamp_min(1e-30)
        worst = max(worst, (diff / scale).max().item() if diff.numel() else 0.0)
    return worst


def test_offloaded_fp32_is_bit_exact_against_both_resident_arms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Staging moves bytes, not numbers: fp32 has no rounding stream to differ."""
    monkeypatch.setattr(eightbit, "CHUNK_ELEMENTS", CHUNK)
    monkeypatch.setattr(eightbit, "OFFLOAD_CHUNK_ELEMENTS", CHUNK)
    device = torch.device("cpu")
    loop, _ = _run("loop", torch.float32, device, steps=3)
    batched, _ = _run("batched", torch.float32, device, steps=3)
    offloaded, off_opt = _run("batched", torch.float32, device, steps=3, offload=True)
    assert _rel_err(offloaded, loop) <= 1e-6
    assert _rel_err(offloaded, batched) <= 1e-6
    assert all(torch.equal(x, y) for x, y in zip(offloaded, batched, strict=False))
    for state in off_opt.state.values():
        assert state["m"].device.type == "cpu"


def test_offloaded_bf16_matches_the_resident_batched_arm_given_the_seed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Same chunk shapes, same reset seed: the stochastic draws line up exactly."""
    monkeypatch.setattr(eightbit, "CHUNK_ELEMENTS", CHUNK)
    monkeypatch.setattr(eightbit, "OFFLOAD_CHUNK_ELEMENTS", CHUNK)
    device = torch.device("cpu")
    batched, _ = _run("batched", torch.bfloat16, device, steps=3, seed_per_step=4242)
    offloaded, _ = _run(
        "batched", torch.bfloat16, device, steps=3, offload=True, seed_per_step=4242
    )
    assert all(torch.equal(x, y) for x, y in zip(offloaded, batched, strict=False))


def test_offload_state_dict_roundtrips_across_placements() -> None:
    """Keys and shapes are unchanged, so resident and offloaded load each other."""
    device = torch.device("cpu")
    offloaded, off_opt = _run("batched", torch.float32, device, steps=2, offload=True)
    resident, res_opt = _run("batched", torch.float32, device, steps=2)

    def shapes(opt: eightbit.AdamW8Bit) -> dict:
        return {
            index: {
                key: (value.shape, value.dtype)
                for key, value in sorted(state.items())
                if torch.is_tensor(value)
            }
            for index, state in opt.state_dict()["state"].items()
        }

    assert shapes(off_opt) == shapes(res_opt)
    assert eightbit.state_bytes(off_opt) == eightbit.state_bytes(res_opt)

    #: Offloaded checkpoint into a resident optimizer, then one more step each way.
    #: `deepcopy` stands in for the checkpoint file: a raw `state_dict()` aliases
    #: the live tensors when dtypes already match, and two arms sharing one
    #: moment tensor would step on each other's update.
    import copy

    res_opt.load_state_dict(copy.deepcopy(off_opt.state_dict()))
    res_opt.step()
    off_opt.step()
    # `resident` params were stepped twice before the load; the load restored the
    # moments, and both arms now apply the same third step to the same weights.
    assert all(torch.equal(x, y) for x, y in zip(resident, offloaded, strict=False))

    #: And the reverse direction.
    offloaded2, off_opt2 = _run("batched", torch.float32, device, steps=2, offload=True)
    off_opt2.load_state_dict(copy.deepcopy(res_opt.state_dict()))
    resident2, res_opt2 = _run("batched", torch.float32, device, steps=2)
    res_opt2.load_state_dict(copy.deepcopy(res_opt.state_dict()))
    off_opt2.step()
    res_opt2.step()
    assert all(torch.equal(x, y) for x, y in zip(offloaded2, resident2, strict=False))


def test_offload_without_grad_and_frozen_params_take_no_state() -> None:
    """A parameter with no gradient is skipped before any host state exists."""
    live = torch.nn.Parameter(torch.randn(3000))
    live.grad = torch.randn_like(live) * 1e-3
    idle = torch.nn.Parameter(torch.randn(3000))
    frozen = torch.nn.Parameter(torch.randn(3000), requires_grad=False)
    optimizer = eightbit.AdamW8Bit([live, idle], lr=1e-4, mode="batched", offload_states=True)
    optimizer.step()
    assert optimizer.state.get(live)
    assert idle not in optimizer.state or not optimizer.state[idle]
    assert frozen not in optimizer.state


def test_offload_builds_host_state_through_the_builder() -> None:
    """`build_8bit(..., offload_states=True)` keeps the frozen slice stateless."""
    from dormouse_train.config_load import load_config
    from dormouse_train.model.model import DormouseModel

    config = load_config("configs/archive/byte_ab.toml")
    model = DormouseModel(config.model)
    frozen = next(model.parameters())
    frozen.requires_grad_(False)
    optimizer = eightbit.build_8bit(model, config, offload_states=True)
    assert isinstance(optimizer, eightbit.AdamW8Bit)
    assert optimizer.offload_states is True
    grouped = {id(p) for group in optimizer.param_groups for p in group["params"]}
    assert id(frozen) not in grouped


def test_triton_and_offload_is_refused() -> None:
    """The fused kernel dereferences device state pointers; there are none to give it."""
    param = torch.nn.Parameter(torch.randn(10))
    with pytest.raises(ValueError, match="offload_states is incompatible"):
        eightbit.AdamW8Bit([param], mode="triton", offload_states=True)


def test_offload_is_off_by_default() -> None:
    param = torch.nn.Parameter(torch.randn(10))
    param.grad = torch.randn_like(param)
    optimizer = eightbit.AdamW8Bit([param], mode="batched")
    assert optimizer.offload_states is False
    optimizer.step()
    assert optimizer.state[param]["m"].device == param.device


def test_offloaded_state_is_pinned_host_memory_on_cuda() -> None:
    """On the card the moments live pinned on the host and step bit-exact in fp32.

    Opt-in only: this machine's GPU0 runs vision training, so the placement proof
    runs under `CUDA_VISIBLE_DEVICES=1 DORMOUSE_OFFLOAD_CUDA_TEST=1` (GPU1, the
    5060 Ti) from the bench harness, never against whatever `cuda` defaults to.
    """
    import os

    if os.environ.get("DORMOUSE_OFFLOAD_CUDA_TEST") != "1" or not torch.cuda.is_available():
        pytest.skip("pinned-placement proof is opt-in (see research/VRAM-LEAN.md)")
    param = torch.nn.Parameter(torch.randn(5000, device="cuda"))
    param.grad = torch.randn_like(param) * 1e-3
    optimizer = eightbit.AdamW8Bit([param], lr=1e-4, mode="batched", offload_states=True)
    optimizer.materialize()
    state = optimizer.state[param]
    for key in ("m", "v", "m_scale", "v_scale"):
        assert state[key].device.type == "cpu"
        assert state[key].is_pinned()
    before = param.detach().clone()
    optimizer.step()
    torch.cuda.synchronize()
    assert not torch.equal(before, param.detach())
    assert state["step"] == 1
