"""Muon's arithmetic against the exact polar factor, and its AdamW arm against torch.

The anchor is external: `U V^T` from `torch.linalg.svd`, not a re-run of the
Newton-Schulz chain. A matrix with a well-conditioned spectrum (0.8 ... 1.0) is one the
five-iteration quintic resolves to ~1e-9, so a 1e-6 relative gate is about the port,
not about the iteration count.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch import nn

from dormouse_train.config import Config, DataConfig, ModelConfig, TrainConfig
from dormouse_train.config_load import load_config
from dormouse_train.model.model import DormouseModel
from dormouse_train.optim import build_optimizer
from dormouse_train.optim.adana import decay_groups
from dormouse_train.optim.muon import Muon, colrow, polar, route, spectral_bound

#: The two matrix shapes a GQA stack has: tall (q/k/v/up) and wide (down).
SHAPES = ((32, 24), (24, 48))


def conditioned(shape: tuple[int, int], *, seed: int) -> torch.Tensor:
    """A random matrix whose singular values lie in [0.8, 1.0]."""
    generator = torch.Generator().manual_seed(seed)
    u, _, vh = torch.linalg.svd(torch.randn(shape, generator=generator), full_matrices=False)
    spectrum = torch.linspace(0.8, 1.0, min(shape))
    return (u * spectrum) @ vh


def reference_step(
    weight: torch.Tensor,
    momentum: torch.Tensor,
    grad: torch.Tensor,
    *,
    lr: float,
    decay: float,
    mu: float = 0.95,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One Muon step with the exact polar factor, from the module's formula."""
    momentum = mu * momentum + (1.0 - mu) * grad
    u, _, vh = torch.linalg.svd(momentum, full_matrices=False)
    direction = u @ vh
    direction = direction / (direction.norm(dim=0, keepdim=True) + 1e-7)
    direction = direction / (direction.norm(dim=1, keepdim=True) + 1e-7)
    scale = weight.shape[1] ** 0.5
    weight = weight * (1.0 - lr * decay) - lr * scale * direction
    return weight, momentum


def muon_arm(param: nn.Parameter, *, lr: float = 0.02) -> Muon:
    """A Muon with one matrix in its Muon group and no weight decay."""
    return Muon(
        [{"params": [param], "use_muon": True, "lr": lr, "peak_lr": lr}],
        weight_decay=0.0,
    )


def test_polar_matches_the_svd_factor() -> None:
    for shape in SHAPES:
        matrix = conditioned(shape, seed=3)
        u, _, vh = torch.linalg.svd(matrix, full_matrices=False)
        exact = u @ vh
        error = (polar(matrix) - exact).norm() / exact.norm()
        assert float(error) <= 1e-6, f"{shape}: polar error {float(error):.2e}"


def spectrum_matrix(shape: tuple[int, int], spectrum: list[float], seed: int) -> torch.Tensor:
    """A matrix with exactly `spectrum` on the kept singular values and zeros after."""
    generator = torch.Generator().manual_seed(seed)
    u, _, vh = torch.linalg.svd(torch.randn(shape, generator=generator), full_matrices=False)
    values = torch.zeros(min(shape))
    values[: len(spectrum)] = torch.tensor(spectrum)
    return (u * values) @ vh


def polar_from_svd(matrix: torch.Tensor) -> torch.Tensor:
    """The thin polar factor `U V^T`, keeping only the non-zero singular values."""
    u, values, vh = torch.linalg.svd(matrix, full_matrices=False)
    keep = values > values.max() * 1e-6
    return u[:, keep] @ vh[keep, :]


@pytest.mark.parametrize(
    "spectrum",
    [
        [1.0, 0.999],
        [1.0, 0.8, 0.6, 0.5],
        [1.0, 0.99, 0.98, 0.97, 0.9, 0.7],
    ],
    ids=["rank2", "spread", "clustered"],
)
def test_bound_and_polar_on_pathological_matrices(spectrum: list[float]) -> None:
    matrix = spectrum_matrix((64, 48), spectrum, seed=len(spectrum))
    sigma_max = torch.linalg.svdvals(matrix)[0]
    bound = spectral_bound(matrix)
    ratio = float(sigma_max / bound)
    assert ratio <= 1.5, f"bound ratio {ratio:.3f}"
    assert float(bound) <= float(sigma_max) * 1.0001, "bound must stay a lower estimate"
    exact = polar_from_svd(matrix)
    error = float((polar(matrix) - exact).norm() / exact.norm())
    assert error <= 1e-3, f"polar error {error:.2e}"


def test_muon_step_matches_the_exact_update() -> None:
    for shape in SHAPES:
        start = conditioned(shape, seed=5) * 0.02
        grad = conditioned(shape, seed=6)
        param = nn.Parameter(start.clone())
        optimizer = muon_arm(param)
        expected, momentum = start.clone(), torch.zeros_like(start)
        for _ in range(3):
            param.grad = grad.clone()
            optimizer.step()
            expected, momentum = reference_step(expected, momentum, grad, lr=0.02, decay=0.0)
        error = (param.detach() - expected).norm() / expected.norm()
        assert float(error) <= 1e-6, f"{shape}: update error {float(error):.2e}"


@pytest.mark.parametrize(
    "shape",
    ((576, 576), (2304, 576), (576, 2304)),
    ids=["square", "tall", "wide"],
)
def test_update_rms_matches_adamw_at_equal_lr(shape: tuple[int, int]) -> None:
    """`sqrt(n)` cancels ColRow's `1/sqrt(n)`, so one lr is one step magnitude."""
    generator = torch.Generator().manual_seed(37)
    grad = torch.randn(shape, generator=generator)
    lr = 2.5e-4
    rms: dict[bool, float] = {}
    for use_muon in (True, False):
        param = nn.Parameter(torch.zeros(shape))
        param.grad = grad.clone()
        optimizer = Muon(
            [{"params": [param], "use_muon": use_muon, "lr": lr, "peak_lr": lr}],
            weight_decay=0.0,
        )
        before = param.detach().clone()
        optimizer.step()
        rms[use_muon] = float((param.detach() - before).square().mean().sqrt())
    ratio = rms[True] / rms[False]
    assert 0.9 <= ratio <= 1.1, f"{shape}: muon/adamw RMS ratio {ratio:.3f}"


def test_adamw_arm_matches_torch_adamw() -> None:
    generator = torch.Generator().manual_seed(11)
    ours = nn.Parameter(torch.randn(16, generator=generator))
    theirs = nn.Parameter(ours.detach().clone())
    optimizer = Muon(
        [{"params": [ours], "use_muon": False, "lr": 2e-4, "peak_lr": 2e-4}],
        betas=(0.9, 0.95),
        weight_decay=0.1,
    )
    torch_optimizer = torch.optim.AdamW([theirs], lr=2e-4, betas=(0.9, 0.95), weight_decay=0.1)
    for _ in range(5):
        grad = torch.randn(16, generator=generator)
        ours.grad = grad.clone()
        theirs.grad = grad.clone()
        optimizer.step()
        torch_optimizer.step()
    error = (ours.detach() - theirs.detach()).norm() / theirs.detach().norm()
    assert float(error) <= 1e-6, f"adamw arm error {float(error):.2e}"


def test_route_sends_the_table_and_vectors_to_adamw() -> None:
    assert route("embed.weight", torch.zeros(4, 4)) == "adamw"
    assert route("blocks.0.attn.q_proj.weight", torch.zeros(4, 4)) == "muon"
    assert route("blocks.0.norm1.weight", torch.zeros(4)) == "adamw"


def tiny_model() -> DormouseModel:
    """A one-block stack with every routed shape in it."""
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
    return DormouseModel(config)


def tiny_config(tmp_path: Path, *, optimizer: str) -> Config:
    """A config that only carries the optimizer choice and its two rates."""
    root = tmp_path
    return Config(
        model=ModelConfig(
            layers=1,
            d_model=8,
            n_heads=2,
            n_kv_heads=1,
            head_dim=2,
            d_ffn=16,
            vocab=256,
            seq_len=8,
        ),
        data=DataConfig(train=root / "t", heldout=root / "h", tokenizer=root / "k"),
        train=TrainConfig(
            tokens=1,
            batch=1,
            lr=2.5e-4,
            warmup=0.0,
            schedule="wsd",
            seed=7,
            out=root / "run",
            eval_batches=1,
            eval_every=1,
            ckpt_every=1,
            grad_clip=1.0,
            bytes_per_token=4.0,
            grad_checkpoint=False,
            cuda_graph=False,
            pack_docs=1,
            optimizer=optimizer,
            lr_muon=2.5e-4,
            lr_adamw=2e-4,
        ),
    )


def test_build_optimizer_routes_and_keeps_both_rates(tmp_path: Path) -> None:
    model = tiny_model()
    optimizer = build_optimizer(model, tiny_config(tmp_path, optimizer="muon"))
    assert isinstance(optimizer, Muon)
    groups = {bool(group["use_muon"]): group for group in optimizer.param_groups}
    assert groups[True]["lr"] == 2.5e-4
    assert groups[False]["lr"] == 2e-4
    muon_params = groups[True]["params"]
    muon_names = {
        name for name, param in model.named_parameters() if any(param is p for p in muon_params)
    }
    assert "blocks.0.attn.q_proj.weight" in muon_names
    assert "embed.weight" not in muon_names
    assert "blocks.0.norm1.weight" not in muon_names


def test_decay_groups_partition_both_arms(tmp_path: Path) -> None:
    """The AdamW and Muon builders use the same `decay_groups` split."""
    model = tiny_model()
    decay, no_decay = decay_groups(model)
    decay_ids = {id(param) for param in decay}
    no_decay_ids = {id(param) for param in no_decay}
    assert decay_ids and no_decay_ids
    for optimizer_name in ("adamw", "muon"):
        optimizer = build_optimizer(model, tiny_config(tmp_path, optimizer=optimizer_name))
        decayed = {
            id(param)
            for group in optimizer.param_groups
            if group["weight_decay"] > 0
            for param in group["params"]
        }
        plain = {
            id(param)
            for group in optimizer.param_groups
            if group["weight_decay"] == 0
            for param in group["params"]
        }
        assert decayed == decay_ids, optimizer_name
        assert plain == no_decay_ids, optimizer_name


def test_adamw_stays_the_default(tmp_path: Path) -> None:
    model = tiny_model()
    config = tiny_config(tmp_path, optimizer="adamw")
    optimizer = build_optimizer(model, config)
    assert isinstance(optimizer, torch.optim.AdamW)
    assert optimizer.param_groups[0]["lr"] == config.train.lr


def write_optimizer_config(tmp_path: Path, *, optimizer: str) -> Path:
    """A complete TOML whose data paths exist, so `_validate` gets to the optimizer."""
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
lr_muon = 2.5e-4
lr_adamw = 2e-4
""",
        encoding="utf-8",
    )
    return path


def test_load_config_parses_the_optimizer(tmp_path: Path) -> None:
    config = load_config(write_optimizer_config(tmp_path, optimizer="muon"))
    assert config.train.optimizer == "muon"
    assert config.train.lr_muon == 2.5e-4
    assert config.train.lr_adamw == 2e-4


def test_unknown_optimizer_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="optimizer must be adamw"):
        load_config(write_optimizer_config(tmp_path, optimizer="sgd"))


def test_spectral_bound_batched_matches_per_matrix() -> None:
    generator = torch.Generator().manual_seed(23)
    stack = torch.randn(5, 24, 16, generator=generator)
    batched = spectral_bound(stack)
    per_matrix = torch.stack([spectral_bound(matrix) for matrix in stack])
    error = (batched - per_matrix).norm() / per_matrix.norm()
    assert float(error) <= 1e-6, f"batched bound error {float(error):.2e}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA card")
def test_fused_triton_step_matches_torch_on_cuda() -> None:
    """Two steps of the fused Triton path against the torch reference on CUDA."""
    pytest.importorskip("triton")
    shapes = ((32, 24), (24, 48), (20, 64))
    torch.manual_seed(11)
    base = [torch.randn(shape, device="cuda", dtype=torch.float32) * 0.05 for shape in shapes]
    base.append(torch.randn(3, 64, 32, device="cuda", dtype=torch.float32) * 0.05)
    grads = [
        [torch.randn_like(t) * 0.01 for t in base],
        [torch.randn_like(t) * 0.01 for t in base],
    ]
    ref = [nn.Parameter(t.clone()) for t in base]
    fused = [nn.Parameter(t.clone()) for t in base]
    ref_mom = [torch.zeros_like(t) for t in base]
    lr, decay, mu = 0.01, 0.1, 0.95
    for step_grads in grads:
        for i, (param, grad) in enumerate(zip(ref, step_grads, strict=True)):
            ref_mom[i].mul_(mu).add_(grad, alpha=1.0 - mu)
            with torch.no_grad():
                param.mul_(1.0 - lr * decay)
                param.add_(colrow(polar(ref_mom[i])), alpha=-lr * param.shape[-1] ** 0.5)
    optimizer = Muon(
        [{"params": fused, "use_muon": True, "lr": lr, "peak_lr": lr}],
        weight_decay=decay,
        momentum=mu,
    )
    for step_grads in grads:
        for param, grad in zip(fused, step_grads, strict=True):
            param.grad = grad.clone()
        optimizer.step()
    assert optimizer._fused_plans, "CUDA path did not build a fused plan"
    for expected, got in zip(ref, fused, strict=True):
        error = float((got.detach() - expected.detach()).norm() / expected.detach().norm())
        assert error <= 1e-5, f"{tuple(got.shape)}: param rel error {error:.2e}"
    for param, ref_m in zip(fused, ref_mom, strict=True):
        momentum = optimizer.state[param]["momentum"]
        error = float((momentum - ref_m).norm() / ref_m.norm())
        assert error <= 1e-5, f"{tuple(param.shape)}: momentum rel error {error:.2e}"
