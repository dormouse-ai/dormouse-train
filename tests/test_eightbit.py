from __future__ import annotations

import torch


def test_the_8bit_arm_matches_the_adamw_recipe() -> None:
    """The arm only measures quantisation if betas and decay match adamw exactly."""
    from dormouse_train.config_load import load_config
    from dormouse_train.model.model import DormouseModel
    from dormouse_train.optim.eightbit import build_8bit
    from dormouse_train.optim.muon import ADAMW_BETAS

    config = load_config("configs/production.toml")
    model = DormouseModel(config.model)
    optimizer = build_8bit(model, config)
    betas = {group.get("betas", optimizer.defaults["betas"]) for group in optimizer.param_groups}
    assert all(beta == ADAMW_BETAS for beta in betas)
    decays = [group["weight_decay"] for group in optimizer.param_groups]
    assert 0.0 in decays, "the token table and norms must not decay"
    assert max(decays) > 0.0, "matrices must decay"


def test_int8_master_is_one_byte_per_param_and_the_update_is_unbiased() -> None:
    """The grid is int8 + one fp32 absmax per block; a sub-ulp delta still moves it."""
    from dormouse_train.optim.eightbit import BLOCK_SIZE, Int8Master

    torch.manual_seed(3)
    weight = torch.randn(4096) * 0.1
    master = Int8Master(weight)
    assert master.codes.dtype == torch.int8
    assert master.bytes() <= weight.numel() + 4 * (weight.numel() // BLOCK_SIZE + 1)
    start = master.value().clone()
    # 1e-5 is a fraction of one int8 ulp (~amax/127); round-to-nearest would freeze.
    for _ in range(64):
        master.apply_delta(torch.full((weight.numel(),), 1e-5))
    moved = float((master.value() - start).mean())
    assert moved > 3e-4, moved


def test_int8_master_optimizer_reaches_the_same_basin_as_the_param_master() -> None:
    """AdamW on a quadratic: the int8 master trades grid for 1 B/param, not the loss."""
    from dormouse_train.optim.eightbit import AdamW8Bit

    target = torch.randn(256)

    def run(master: str) -> tuple[float, AdamW8Bit]:
        torch.manual_seed(9)
        param = torch.nn.Parameter(torch.zeros(256))
        optimizer = AdamW8Bit([param], lr=1e-2, master=master)
        for _ in range(30):
            optimizer.zero_grad()
            (param - target).square().sum().backward()
            optimizer.step()
        return float((param - target).square().sum().detach()), optimizer

    loss_param, state_param = run("param")
    loss_int8, state_int8 = run("int8")
    assert loss_int8 < 2 * loss_param + 1e-6, (loss_int8, loss_param)
    assert all("wm" in state for state in state_int8.state.values())
    assert all("wm" not in state for state in state_param.state.values())


def test_factored_v_is_int8_factors_with_error_feedback_and_fewer_bytes() -> None:
    """Adafactor v on a matrix: int8 factors plus fp32 feedback, far under block v."""
    from dormouse_train.optim.eightbit import AdamW8Bit, state_bytes

    target = torch.randn(512, 256)

    def run(v_mode: str) -> tuple[float, AdamW8Bit]:
        torch.manual_seed(11)
        param = torch.nn.Parameter(torch.zeros(512, 256))
        optimizer = AdamW8Bit([param], lr=1e-2, v_mode=v_mode)
        for _ in range(40):
            optimizer.zero_grad()
            (param - target).square().mean().backward()
            optimizer.step()
        return float((param - target).square().mean().detach()), optimizer

    loss_block, block = run("block8")
    loss_factored, factored = run("factored8")
    assert loss_factored <= loss_block * 1.5 + 1e-6, (loss_factored, loss_block)
    state = next(iter(factored.state.values()))
    assert state["vr"].dtype == torch.int8 and state["vc"].dtype == torch.int8
    assert state["vr_err"].dtype == torch.float32 and state["vr_err"].shape == (512,)
    assert state_bytes(factored) < 0.6 * state_bytes(block)


def test_int8_grads_with_error_feedback_hold_one_byte_per_param_and_the_same_loss() -> None:
    """The int8 gradient is a transient; what is held is the int8 EF residual, 1 B/p."""
    from dormouse_train.optim.eightbit import AdamW8Bit, state_bytes

    target = torch.randn(1024)

    def run(grad_mode: str) -> tuple[float, AdamW8Bit]:
        torch.manual_seed(13)
        param = torch.nn.Parameter(torch.zeros(1024))
        optimizer = AdamW8Bit([param], lr=1e-3, eps=1e-4, grad_mode=grad_mode)
        for _ in range(40):
            optimizer.zero_grad()
            (param - target).square().mean().backward()
            optimizer.step()
        return float((param - target).square().mean().detach()), optimizer

    loss_full, full = run("full")
    loss_int8, int8 = run("int8")
    assert loss_int8 <= loss_full * 1.05 + 1e-6, (loss_int8, loss_full)
    state = next(iter(int8.state.values()))
    assert state["gq"].dtype == torch.int8 and state["gq"].numel() >= 1024
    assert state["gq_scale"].dtype == torch.bfloat16
    assert state_bytes(int8) - state_bytes(full) <= 2048 + 16


def test_the_grad_residual_is_the_quantisation_error_it_carries() -> None:
    """EF identity: quantised output + new residual == input + old residual."""
    from dormouse_train.optim.eightbit import BLOCK_SIZE, AdamW8Bit, dequantize

    torch.manual_seed(17)
    param = torch.nn.Parameter(torch.zeros(4096))
    optimizer = AdamW8Bit([param], lr=1e-3, grad_mode="int8")
    state: dict = {}
    grad = torch.randn(4096)
    out = optimizer._int8_grad(state, grad, BLOCK_SIZE)
    carried = dequantize(state["gq"], state["gq_scale"].float(), BLOCK_SIZE)[:4096]
    # The residual is itself int8-quantised, so the identity holds to half an
    # int8 step: out + residual is the gradient the next step will see.
    assert (out + carried - grad).abs().max() <= float(state["gq_scale"].max()) + 1e-6
    assert carried.abs().max() > 0, "the residual must carry the rounding error"


def test_the_fused_triton_arm_refuses_the_int8_gradient_path() -> None:
    from dormouse_train.optim.eightbit import AdamW8Bit

    try:
        AdamW8Bit([torch.nn.Parameter(torch.zeros(8))], mode="triton", grad_mode="int8")
    except ValueError as error:
        assert "int8 gradients" in str(error)
    else:  # pragma: no cover - the refusal is the contract
        raise AssertionError("triton accepted a path its kernel does not implement")
