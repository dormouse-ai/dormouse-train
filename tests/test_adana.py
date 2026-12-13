"""ADana's arithmetic against Algorithm 1 of arXiv:2602.05298, and its state round-trip.

The reference below is a transcription of the paper's update, not a second call to
the optimizer. The moment schedule starts at beta(0)=0 on purpose, so the first step
is a signed step of twice the learning rate; that is asserted directly.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
from torch import nn

from dormouse_train.config import Config, ModelConfig
from dormouse_train.config_load import load_config
from dormouse_train.optim import ADAMW_BETAS, build_optimizer
from dormouse_train.optim.adana import ADana, build_adana, decay_groups
from dormouse_train.optim.eightbit import state_bytes
from dormouse_train.train.step import train_step

#: Paper constants, restated here so a drift in the module is caught.
DELTA, KAPPA, OMEGA, EPS = 8.0, 0.85, 4.0, 1e-8
TOTAL = 40


def reference_step(
    weight: torch.Tensor,
    exp_avg: torch.Tensor,
    exp_avg_sq: torch.Tensor,
    grad: torch.Tensor,
    *,
    t: int,
    lr: float,
    peak_lr: float,
    total: int = TOTAL,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """One ADana step exactly as Algorithm 1 writes it, no bias correction."""
    beta = 1.0 - DELTA / (DELTA + t)
    exp_avg = beta * exp_avg + (1.0 - beta) * grad
    exp_avg_sq = beta * exp_avg_sq + (1.0 - beta) * grad * grad
    alpha = (1.0 + t) ** (1.0 - KAPPA)
    decay = (lr / peak_lr) * (OMEGA / (total * 0.1 + t))
    weight = weight * (1.0 - decay) - lr * (grad + alpha * exp_avg) / (exp_avg_sq.sqrt() + EPS)
    return weight, exp_avg, exp_avg_sq


def test_step_matches_the_paper_formula() -> None:
    generator = torch.Generator().manual_seed(5)
    start = torch.randn(24, 16, generator=generator)
    param = nn.Parameter(start.clone())
    optimizer = ADana([param], lr=1e-3, total_steps=TOTAL)
    expected, exp_avg, exp_avg_sq = start.clone(), torch.zeros_like(start), torch.zeros_like(start)
    for t in range(6):
        grad = torch.randn(24, 16, generator=generator)
        param.grad = grad.clone()
        lr = 1e-3 * (1.0 - t / 6)
        optimizer.param_groups[0]["lr"] = lr
        optimizer.step()
        expected, exp_avg, exp_avg_sq = reference_step(
            expected, exp_avg, exp_avg_sq, grad, t=t, lr=lr, peak_lr=1e-3
        )
    error = float((param.detach() - expected).norm() / expected.norm())
    assert error <= 1e-6, f"update error {error:.2e}"


def test_first_step_is_the_signed_step_with_no_bias_correction() -> None:
    param = nn.Parameter(torch.zeros(8))
    optimizer = ADana([param], lr=2e-4, total_steps=TOTAL, omega=0.0)
    grad = torch.tensor([1.0, -2.0, 0.5, 3.0, -0.25, 0.7, -1.5, 0.1])
    param.grad = grad.clone()
    optimizer.step()
    # beta(0)=0 gives m=g and v=g^2, alpha(0)=1, so the step is 2*lr*sign(g).
    expected = -2.0 * 2e-4 * grad.sign()
    assert torch.allclose(param.detach(), expected, atol=1e-9)


def test_state_dict_round_trip_resumes_the_same_trajectory() -> None:
    generator = torch.Generator().manual_seed(9)
    start = torch.randn(12, 8, generator=generator)
    continuous = nn.Parameter(start.clone())
    interrupted = nn.Parameter(start.clone())
    full = ADana([continuous], lr=1e-3, total_steps=TOTAL)
    first = ADana([interrupted], lr=1e-3, total_steps=TOTAL)
    grads = [torch.randn(12, 8, generator=generator) for _ in range(7)]
    for grad in grads:
        continuous.grad = grad.clone()
        full.step()
    for grad in grads[:4]:
        interrupted.grad = grad.clone()
        first.step()
    resumed = nn.Parameter(interrupted.detach().clone())
    second = ADana([resumed], lr=1e-3, total_steps=TOTAL)
    second.load_state_dict(first.state_dict())
    for grad in grads[4:]:
        resumed.grad = grad.clone()
        second.step()
    error = float((resumed.detach() - continuous.detach()).norm() / continuous.detach().norm())
    assert error <= 1e-7, f"resume error {error:.2e}"
    assert second.state[resumed]["step"] == full.state[continuous]["step"] == 7


def test_state_is_two_fp32_moments_like_adamw() -> None:
    generator = torch.Generator().manual_seed(13)
    ours = nn.Parameter(torch.randn(32, 32, generator=generator))
    theirs = nn.Parameter(ours.detach().clone())
    adana = ADana([ours], lr=1e-3, total_steps=TOTAL)
    adamw = torch.optim.AdamW([theirs], lr=1e-3)
    grad = torch.randn(32, 32, generator=generator)
    for parameter in (ours, theirs):
        parameter.grad = grad.clone()
    adana.step()
    adamw.step()
    assert state_bytes(adana) == 2 * ours.numel() * 4
    # torch keeps its step counter as a scalar tensor; the two moments are the same size.
    assert state_bytes(adamw) - 4 == state_bytes(adana)


def tiny_model() -> nn.Module:
    """A one-block stack, enough to hold more than one parameter tensor."""
    config = ModelConfig(
        layers=1,
        d_model=8,
        n_heads=2,
        n_kv_heads=1,
        head_dim=2,
        d_ffn=16,
        vocab=256,
        seq_len=8,
    )
    from dormouse_train.model.model import DormouseModel

    return DormouseModel(config)


def tiny_config(tmp_path: Path, *, optimizer: str, omega: float | None = None) -> Config:
    """A config whose data paths exist, so only the optimizer choice is under test."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    for name in ("train.bin", "heldout.bin"):
        (tmp_path / name).write_bytes(b"\0" * 16)
    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")
    path = tmp_path / "config.toml"
    path.write_text(
        f"""
[model]
layers = 1
d_model = 8
n_heads = 2
n_kv_heads = 1
head_dim = 2
d_ffn = 16
vocab = 32768
seq_len = 8

[data]
train = "{tmp_path / "train.bin"}"
heldout = "{tmp_path / "heldout.bin"}"
tokenizer = "{tmp_path / "tokenizer.json"}"
dtype = "uint16"

[train]
tokens = 128
batch = 1
lr = 2.5e-4
warmup = 0.0
schedule = "wsd"
seed = 7
out = "runs/test"
eval_batches = 1
eval_every = 1
ckpt_every = 1
grad_clip = 1.0
bytes_per_token = 4.0
grad_checkpoint = false
optimizer = "{optimizer}"
"""
        + (f"omega = {omega}\n" if omega is not None else ""),
        encoding="utf-8",
    )
    return load_config(path)


def test_config_accepts_adana_and_builds_it(tmp_path: Path) -> None:
    config = tiny_config(tmp_path, optimizer="adana")
    assert config.train.optimizer == "adana"
    optimizer = build_optimizer(tiny_model(), config)
    assert isinstance(optimizer, ADana)
    group = optimizer.param_groups[0]
    assert group["lr"] == config.train.lr
    assert group["peak_lr"] == config.train.lr
    assert group["total_steps"] == 16


def test_build_adana_takes_the_horizon_from_the_trainer(tmp_path: Path) -> None:
    config = tiny_config(tmp_path, optimizer="adana")
    optimizer = build_adana(tiny_model(), config, total_steps=2000)
    assert optimizer.param_groups[0]["total_steps"] == 2000


def test_omega_reaches_the_optimizer_and_defaults_to_the_paper(tmp_path: Path) -> None:
    default = tiny_config(tmp_path / "default", optimizer="adana")
    assert default.train.omega == 4.0
    tuned = tiny_config(tmp_path / "tuned", optimizer="adana", omega=0.021)
    optimizer = build_adana(tiny_model(), tuned, total_steps=2048)
    assert optimizer.param_groups[0]["omega"] == 0.021


def test_negative_omega_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"train\.omega must be >= 0"):
        tiny_config(tmp_path, optimizer="adana", omega=-0.1)


def test_ab_cli_takes_omega() -> None:
    import importlib.util

    path = Path(__file__).resolve().parent.parent / "tools" / "adana_ab.py"
    spec = importlib.util.spec_from_file_location("adana_ab", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.parse_args([]).omega == 4.0
    assert module.parse_args(["--omega", "0.021"]).omega == 0.021


def test_unknown_optimizer_is_still_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="optimizer must be adamw"):
        tiny_config(tmp_path, optimizer="sgd")


def kda_model() -> nn.Module:
    """One KDA block: the layer that owns `a_bias` and `beta.bias`."""
    from dormouse_train.model.model import DormouseModel

    config = ModelConfig(
        layers=1,
        d_model=32,
        n_heads=4,
        n_kv_heads=2,
        head_dim=8,
        d_ffn=64,
        vocab=256,
        seq_len=8,
        attn_pattern=("kda",),
        c_lat=8,
        kda_chunk=8,
    )
    return DormouseModel(config)


def test_decay_reaches_matrices_only(tmp_path: Path) -> None:
    model = kda_model()
    decay, no_decay = decay_groups(model)
    decay_ids = {id(param) for param in decay}
    no_decay_ids = {id(param) for param in no_decay}
    assert decay_ids.isdisjoint(no_decay_ids)
    names = {name: param for name, param in model.named_parameters()}
    for name in (
        "blocks.0.attn.q_lat.weight",
        "blocks.0.attn.proj.weight",
        "blocks.0.mlp.up.weight",
    ):
        assert id(names[name]) in decay_ids, name
    for name in (
        "embed.weight",
        "blocks.0.norm1.weight",
        "blocks.0.attn.beta.bias",
        "blocks.0.attn.a_bias",
        "blocks.0.attn.head_norm",
    ):
        assert id(names[name]) in no_decay_ids, name
    assert all(param.ndim == 2 for param in decay)
    assert all(
        not name.endswith("bias")
        for name, param in model.named_parameters()
        if id(param) in decay_ids
    )


def test_adamw_control_keeps_the_paper_betas_and_decay_partition(tmp_path: Path) -> None:
    model = tiny_model()
    config = tiny_config(tmp_path, optimizer="adamw")
    optimizer = build_optimizer(model, config)
    assert isinstance(optimizer, torch.optim.AdamW)
    assert ADAMW_BETAS == (0.9, 0.999)
    assert optimizer.param_groups[0]["betas"] == ADAMW_BETAS
    assert optimizer.param_groups[0]["weight_decay"] == 0.1
    assert optimizer.param_groups[1]["weight_decay"] == 0.0
    names = {id(param) for param in optimizer.param_groups[0]["params"]}
    assert id(model.embed.weight) not in names


def test_accumulation_matches_one_large_batch() -> None:
    """accum=4 x batch=2 reads the same 8 sequences as batch=8, one optimizer step."""
    import copy

    generator = torch.Generator().manual_seed(21)
    torch.manual_seed(21)
    large = tiny_model()
    micro = copy.deepcopy(large)
    large_opt = torch.optim.SGD(large.parameters(), lr=0.1)
    micro_opt = torch.optim.SGD(micro.parameters(), lr=0.1)
    x = torch.randint(1, 256, (8, 8), generator=generator)
    y = torch.randint(1, 256, (8, 8), generator=generator)
    big = train_step(large, large_opt, x, y, clip=math.inf)
    small = train_step(micro, micro_opt, x.view(4, 2, 8), y.view(4, 2, 8), clip=math.inf)
    #: StepResult loss/grad_norm are 0-d tensors (step.py:11); pytest.approx
    #: iterates its expected operand, which a 0-d tensor refuses. Convert to
    #: float first, same tolerance, same comparison (cf. test_graph.py:151).
    assert float(small.loss) == pytest.approx(float(big.loss), rel=1e-6)
    assert float(small.grad_norm) == pytest.approx(float(big.grad_norm), rel=1e-5)
    assert small.tokens == big.tokens == 64
    for left, right in zip(micro.parameters(), large.parameters(), strict=True):
        assert torch.allclose(left, right, rtol=1e-5, atol=1e-7)


def test_recipe_config_is_the_adana_recipe() -> None:
    root = Path(__file__).resolve().parent.parent
    config = load_config(root / "configs" / "archive" / "train_100m_adana_recipe.toml")
    train = config.train
    assert (train.batch, train.accum) == (2, 4)
    assert (train.warmup, train.warmup_start) == (0.02, 0.01)
    assert (train.schedule, train.min_lr_ratio) == ("cosine", 0.1)
    assert (train.grad_clip, train.omega) == (0.5, 4.0)
    assert train.optimizer == "adana"
    assert (config.model.seq_len, train.tokens) == (8192, 2_000_000_000)
    assert config.model.loop_passes == 2
    pattern = config.model.attn_pattern
    assert (pattern.count("kda"), pattern.count("gqa")) == (14, 4)
