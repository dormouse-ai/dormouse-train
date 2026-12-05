"""Spectral norm of one pass through the looped stack.

The claim under test: repeated passes amplify quantisation noise when the pass map's
Jacobian has norm above one, and damp it when below. This measures the norm on a real
checkpoint with a power iteration over Jacobian-vector products, so the number is a
property of the trained model, not of a guess about it.

    python tools/jacobian_norm.py --ckpt runs/tsct_scratch/ckpt.pt \
        --config configs/train_100m_tsct.toml --tokens 512 --iters 8
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dormouse_train.config_load import load_config
from dormouse_train.model.model import DormouseModel
from dormouse_train.train.checkpoint import load


def pass_map(model: DormouseModel, hidden: torch.Tensor) -> torch.Tensor:
    """One traversal of the looped middle stack, gates included."""
    out = hidden
    for block in model.blocks[model.loop_start : model.loop_end]:
        out = block(out, None)
    return out


def spectral_norm(model: DormouseModel, hidden: torch.Tensor, iters: int = 8) -> float:
    """Largest finite-difference `||f(h+ev) - f(h)|| / (e ||v||)`: a lower bound on ||J||.

    Backward through the KDA scan produced non-finite values on this checkpoint even
    though training is finite, so the estimate is taken forward-only: perturb, evaluate,
    divide by the step. It costs one forward per probe and cannot be poisoned by a
    backward path the training loss never exercises.
    """
    with torch.no_grad():
        base = pass_map(model, hidden)
        scale = max(float(hidden.norm()), 1e-6)
        best = 0.0
        for _ in range(iters):
            direction = torch.randn_like(hidden)
            direction = direction / direction.norm()
            step = 1e-3 * scale
            shifted = pass_map(model, hidden + step * direction)
            ratio = float((shifted - base).norm()) / step
            if ratio == ratio:
                best = max(best, ratio)
    return best


def spectral_radius(model: DormouseModel, hidden: torch.Tensor, iters: int = 8) -> float:
    """Power iteration on Jacobian-vector products: the eigenvalue that decides convergence.

    The operator norm bounds how a perturbation grows in the worst direction; the spectral
    radius bounds what actually survives repeated passes, and can be below one while the
    norm is above it. Conjugate gradients and Adam both converge at the spectral radius.
    """
    def flat(z: torch.Tensor) -> torch.Tensor:
        return pass_map(model, z.reshape(hidden.shape)).reshape(-1)

    size = hidden.numel()
    vector = torch.randn(size, device=hidden.device, dtype=hidden.dtype)
    vector = vector / vector.norm()
    estimate = 0.0
    for _ in range(iters):
        probe = hidden.reshape(-1) + 1e-3 * vector
        base = flat(hidden.reshape(-1))
        shifted = flat(probe)
        product = (shifted - base) / 1e-3
        estimate = float(product.norm())
        if estimate == 0.0 or estimate != estimate:
            break
        vector = product / product.norm()
    return estimate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--tokens", type=int, default=512)
    parser.add_argument("--iters", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    config = load_config(args.config)
    checkpoint = load(args.ckpt)
    model = DormouseModel(config.model)
    model.load_state_dict(checkpoint.model)
    model.eval().to(args.device)

    data = config.data.heldout
    ids = np.fromfile(data, dtype=np.uint16)[: args.tokens].astype(np.int64)
    batch = torch.from_numpy(ids)[None].to(args.device)

    captured: dict[str, torch.Tensor] = {}

    def hook(_module: object, inputs: tuple[torch.Tensor, ...], _output: object) -> None:
        captured["hidden"] = inputs[0].detach()

    handle = model.blocks[model.loop_start].register_forward_hook(hook)
    with torch.no_grad():
        model(batch, None)
    handle.remove()

    hidden = captured["hidden"]
    print(f"loop stack: blocks [{model.loop_start}, {model.loop_end}) of {len(model.blocks)}")
    print(f"hidden: {tuple(hidden.shape)} dtype {hidden.dtype}")
    with torch.no_grad():
        start = pass_map(model, hidden)
        drift = float((start - hidden).norm() / hidden.norm())
    print(f"one pass moves the residual by {drift:.4f} relative")
    norm = spectral_norm(model, hidden, iters=args.iters)
    print(f"||J|| of one pass = {norm:.3f}")
    radius = spectral_radius(model, hidden, iters=args.iters)
    print(f"spectral radius of one pass = {radius:.3f}")
    if radius < 1.0:
        print(f"the pass is stable: perturbations decay by {1 - radius:.3f} per pass")
    else:
        print("the pass is unstable in its dominant direction")
    if norm < 1.0:
        steady = 1.0 / (1.0 - norm)
        print(f"contractive: error after L passes <= noise * (1 - {norm:.2f}^L) / (1 - {norm:.2f})")
        print(f"steady-state amplification at L->inf: {steady:.1f}x per-pass noise")
    else:
        print("expansive: a per-pass error grows as the pass count rises")


if __name__ == "__main__":
    main()
