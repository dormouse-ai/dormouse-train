"""M6 triple anchors: vs f9c22f5 oracle (old), vs Keller Jordan Muon reference, vs torch AdamW.

KJ reference transcribed from KellerJordan/Muon muon.py (fetched primary source):
zeropower_via_newtonschulz5 uses coefficients (3.4445, -4.7750, 2.0315), Frobenius
prescale, Nesterov lerp, scale max(1, m/n)^0.5. Ours deliberately differs (Higham
(1.875,-1.25,0.375), spectral prescale, fp32, ColRow*sqrt(n), non-Nesterov): the anchor
asserts direction cosine and conditioned-spectrum closeness, not identity.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import torch
from torch import nn

torch.set_num_threads(2)

from dormouse_train.optim.adana import decay_groups  # noqa: E402
from dormouse_train.optim.muon import Muon, build_optimizer, polar, route  # noqa: E402
from dormouse_train.train.gradclip import PerParamClip  # noqa: E402

SHAPES = [(12, 8), (8, 12)]


def conditioned(shape: tuple[int, int], seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    u, _, vh = torch.linalg.svd(torch.randn(shape, generator=g), full_matrices=False)
    return (u * torch.linspace(0.8, 1.0, min(shape))) @ vh


def kj_ns(gmat: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Keller Jordan zeropower_via_newtonschulz5, fp32 transcription (fetched coefficients)."""
    a, b, c = (3.4445, -4.7750, 2.0315)
    x = gmat.float()
    if gmat.size(-2) > gmat.size(-1):
        x = x.mT
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        a_gram = x @ x.mT
        x = a * x + (b * a_gram + c * a_gram @ a_gram) @ x
    return x.mT if gmat.size(-2) > gmat.size(-1) else x


def kj_step_direction(grad: torch.Tensor, beta: float = 0.95) -> torch.Tensor:
    """KJ muon_update from zero momentum (Nesterov), before the lr multiply."""
    momentum = torch.zeros_like(grad).lerp_(grad, 1 - beta)
    update = grad.clone().lerp_(momentum, beta)
    out = kj_ns(update)
    return out * max(1, out.size(-2) / out.size(-1)) ** 0.5


def numpy_quintic(x: np.ndarray, steps: int = 5) -> np.ndarray:
    """Higham quintic in numpy, exact sigma_max prescale (einsum-free recompute)."""
    a, b, c = 1.875, -1.25, 0.375
    w = x / max(np.linalg.svdvals(x)[0], 1e-7)
    transposed = w.shape[0] > w.shape[1]
    if transposed:
        w = w.T
    for _ in range(steps):
        gram = w @ w.T
        w = a * w + (c * (gram @ gram) + b * gram) @ w
    return w.T if transposed else w


# --- vs old oracle (f9c22f5): routing, groups, state format ---


def test_route_factored_and_tables_to_adamw_conv_refused() -> None:
    assert route("embed.a", torch.zeros(9, 4)) == "adamw"
    assert route("embed.b", torch.zeros(4, 9)) == "adamw"
    assert route("head.weight", torch.zeros(4, 4)) == "adamw"
    assert route("blocks.0.attn.q_proj.weight", torch.zeros(4, 4)) == "muon"
    from dormouse_core.errors import LoudError

    with pytest.raises(LoudError, match="neither arm claims"):
        route("blocks.0.attn.conv.weight", torch.zeros(4, 3, 3))


def test_builder_factored_embed_in_adamw_arm_groups_partition(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from test_muon import tiny_config

    from dormouse_train.model.model import DormouseModel

    config = tiny_config(tmp_path, optimizer="muon")
    config = dataclasses.replace(config, model=dataclasses.replace(config.model, embed_rank=4))
    model = DormouseModel(config.model)
    opt = build_optimizer(model, config)
    assert isinstance(opt, Muon)
    arm = {id(p): bool(g["use_muon"]) for g in opt.param_groups for p in g["params"]}
    names = dict(model.named_parameters())
    assert arm[id(names["embed.a"])] is False and arm[id(names["embed.b"])] is False
    assert arm[id(names["blocks.0.attn.q_proj.weight"])] is True
    decay, no_decay = decay_groups(model)
    assert {id(p) for p in decay}.isdisjoint({id(p) for p in no_decay})
    decayed = {id(p) for g in opt.param_groups if g["weight_decay"] > 0 for p in g["params"]}
    assert decayed == {id(p) for p in decay}
    assert set(arm) == {id(p) for p in model.parameters() if p.requires_grad}


def test_old_format_state_dict_loads_and_resumes() -> None:
    """Hand-built old-format state (index-mapped) loads; resume matches continuous run."""
    g = torch.Generator().manual_seed(7)
    start = torch.randn(8, 6, generator=g)
    grads = [torch.randn(8, 6, generator=g) for _ in range(4)]

    def arm(param: nn.Parameter) -> Muon:
        return Muon(
            [{"params": [param], "use_muon": True, "lr": 0.02, "peak_lr": 0.02}], weight_decay=0.0
        )

    cont = nn.Parameter(start.clone())
    opt_c = arm(cont)
    for grad in grads:
        cont.grad = grad.clone()
        opt_c.step()
    part = nn.Parameter(start.clone())
    opt_p = arm(part)
    for grad in grads[:2]:
        part.grad = grad.clone()
        opt_p.step()
    resumed = nn.Parameter(part.detach().clone())
    opt_r = arm(resumed)
    opt_r.load_state_dict(opt_p.state_dict())  # old keys: param_groups + state{0:{momentum}}
    assert set(opt_r.state[resumed]) == {"momentum"}
    for grad in grads[2:]:
        resumed.grad = grad.clone()
        opt_r.step()
    assert float((resumed.detach() - cont.detach()).norm() / cont.detach().norm()) <= 1e-7


def test_clip_state_round_trip_and_release() -> None:
    p = nn.Parameter(torch.zeros(3))
    p.grad = torch.tensor([0.01, -0.02, 0.03])
    clip = PerParamClip([p], multiple=4.0, decay=0.0)
    clip()
    p.grad = torch.tensor([100.0, -100.0, 100.0])  # saturation: lands on 4*0.03
    clip()
    assert abs(float(p.grad.abs().max()) - 0.12) < 1e-6 and int(clip.scaled) == 1
    p2 = nn.Parameter(torch.zeros(3))
    clip2 = PerParamClip([p2], multiple=4.0, decay=0.0)
    clip2.load_state(clip.state())
    p2.grad = torch.tensor([0.02, -0.01, 0.01])  # release: under ceiling, untouched
    clip2()
    assert torch.equal(p2.grad, torch.tensor([0.02, -0.01, 0.01]))
    assert float(clip2.average[0]) == pytest.approx(0.02)  # decay=0: reference = last clipped peak


# --- vs Keller Jordan reference: NS orthogonality, step direction, momentum recurrence ---


def test_ns_orthogonality_and_numpy_recompute() -> None:
    for shape in SHAPES:
        mat = conditioned(shape, seed=3)
        q = polar(mat)
        short = q.mT @ q if shape[0] > shape[1] else q @ q.mT
        orth = float((short - torch.eye(min(shape))).norm())
        assert orth < 1e-5, f"{shape}: ||QQ^T-I||={orth:.2e}"
        ref = numpy_quintic(mat.numpy().astype(np.float64)).astype(np.float32)
        err = float(np.abs(ref - q.numpy()).max())
        assert err < 1e-5, f"{shape}: numpy-vs-torch quintic max err {err:.2e}"
        qk = kj_ns(mat)
        rel = float((qk - q).norm() / q.norm())
        assert rel < 0.2, (
            f"{shape}: KJ-vs-ours polar rel diff {rel:.3f} (KJ S'~U(0.5,1.5) by design)"
        )


def test_muon_step_direction_vs_kj_and_momentum_recurrence() -> None:
    g = torch.Generator().manual_seed(11)
    for shape in SHAPES:
        grad = torch.randn(shape, generator=g)
        param = nn.Parameter(torch.zeros(shape))
        opt = Muon(
            [{"params": [param], "use_muon": True, "lr": 0.02, "peak_lr": 0.02}], weight_decay=0.0
        )
        momentum = torch.zeros(shape)
        for _ in range(3):
            param.grad = grad.clone()
            opt.step()
            momentum = 0.95 * momentum + 0.05 * grad  # KJ lerp_ recurrence, momentum-SGD form
        assert float((opt.state[param]["momentum"] - momentum).abs().max()) < 1e-7
        ours = -param.detach() / (0.02 * shape[1] ** 0.5)  # undo our sqrt(n) + ColRow scale
        ref = kj_step_direction(grad)
        cos = float(ours.flatten() @ ref.flatten() / (ours.norm() * ref.norm()))
        assert cos > 0.9, f"{shape}: step-direction cosine vs KJ {cos:.4f}"


def test_muon_step_vs_exact_polar_formula() -> None:
    """Muon step vs SVD-exact polar+ColRow formula (paper anchor), max rel err."""
    shape = (10, 8)
    start = conditioned(shape, seed=5) * 0.02
    grad = conditioned(shape, seed=6)
    param = nn.Parameter(start.clone())
    opt = Muon(
        [{"params": [param], "use_muon": True, "lr": 0.02, "peak_lr": 0.02}], weight_decay=0.0
    )
    expected, momentum = start.clone(), torch.zeros(shape)
    for _ in range(3):
        param.grad = grad.clone()
        opt.step()
        momentum = 0.95 * momentum + 0.05 * grad
        u, _, vh = torch.linalg.svd(momentum, full_matrices=False)
        direction = u @ vh
        direction = direction / (direction.norm(dim=0, keepdim=True) + 1e-7)
        direction = direction / (direction.norm(dim=1, keepdim=True) + 1e-7)
        expected = expected - 0.02 * shape[1] ** 0.5 * direction
    err = float((param.detach() - expected).norm() / expected.norm())
    assert err <= 1e-6, f"exact-polar step rel err {err:.2e}"


# --- vs torch AdamW (Loshchilov & Hutter decoupled WD), identical hyperparams ---


def test_adamw_arm_vs_torch_identical_hyperparams() -> None:
    g = torch.Generator().manual_seed(13)
    ours = nn.Parameter(torch.randn(10, generator=g))
    theirs = nn.Parameter(ours.detach().clone())
    opt = Muon(
        [{"params": [ours], "use_muon": False, "lr": 2e-4, "peak_lr": 2e-4}],
        betas=(0.9, 0.95),
        weight_decay=0.1,
    )
    ref = torch.optim.AdamW([theirs], lr=2e-4, betas=(0.9, 0.95), weight_decay=0.1)
    for _ in range(5):
        grad = torch.randn(10, generator=g)
        ours.grad, theirs.grad = grad.clone(), grad.clone()
        opt.step()
        ref.step()
    err = float((ours.detach() - theirs.detach()).norm() / theirs.detach().norm())
    assert err <= 1e-6, f"AdamW-vs-torch rel err {err:.2e}"
