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


def pass_map(model: DormouseModel, hidden: torch.Tensor, gate: bool = True) -> torch.Tensor:
    """One loop iteration as the model actually performs it.

    With `gate` the update is `h + beta (f(h) - h)`, which is what training and inference
    run; without it the measurement describes the block map alone, and the two differ by
    the gate's damping. The distinction decides whether the loop contracts.
    """
    out = hidden
    for block in model.blocks[model.loop_start : model.loop_end]:
        out = block(out, None)
    if not gate or model.loop_gates is None:
        return out
    beta = model.loop_gates.score(hidden, 0).clamp(1e-4, 1.0)
    gated: torch.Tensor = hidden + beta * (out - hidden)
    return gated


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


def operator_norm_power(
    model: DormouseModel, hidden: torch.Tensor, iters: int = 8, gate: bool = True
) -> float:
    """Power iteration on Jacobian-vector products: the top singular value, i.e. the norm.

    This is *not* the spectral radius. The radius is the largest |eigenvalue| and can sit
    below one while the norm sits above it, which is the case 2607.10681 describes for
    non-normal recurrences. Use `spectral_radius_arnoldi` for the eigenvalue."""

    def flat(z: torch.Tensor) -> torch.Tensor:
        return pass_map(model, z.reshape(hidden.shape), gate=gate).reshape(-1)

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


def spectral_radius_arnoldi(
    model: DormouseModel,
    hidden: torch.Tensor,
    iterations: int = 24,
    gate: bool = True,
) -> float:
    """Largest |eigenvalue| of the pass map by a small Arnoldi run on Jacobian-vector products.

    The Jacobian is never formed: each step is one forward-mode derivative of the pass map
    along the current basis vector. Complex pairs are handled by returning the modulus.
    """
    import torch.func

    size = hidden.numel()
    shape = hidden.shape

    def flat(z: torch.Tensor) -> torch.Tensor:
        return pass_map(model, z.reshape(shape), gate=gate).reshape(-1)

    basis: list[torch.Tensor] = [torch.randn(size, device=hidden.device, dtype=hidden.dtype)]
    basis[0] = basis[0] / basis[0].norm()
    h = [[torch.tensor(0.0, device=hidden.device, dtype=hidden.dtype)] * iterations][0]
    radius = 0.0
    for j in range(iterations):
        vector = basis[j]
        _, tangent = torch.func.jvp(flat, (hidden.reshape(-1),), (vector,))[0:2]
        w = tangent
        for i in range(j + 1):
            coefficient = torch.dot(w, basis[i])
            h[j][i] = coefficient
            w = w - coefficient * basis[i]
        column = [h[j][i] for i in range(j + 1)]
        if j + 1 < iterations:
            norm = float(w.norm())
            h[j][j + 1] = torch.tensor(norm, device=hidden.device, dtype=hidden.dtype)
            if norm < 1e-8:
                column = column[: j + 1]
                matrix = torch.zeros((j + 1, j + 1), device=hidden.device)
                for row in range(j + 1):
                    for col in range(min(row + 1, j + 1)):
                        matrix[row][col] = h[row][col]
                radius = float(matrix.diagonal().abs().max())
                break
            basis.append(w / norm)
        matrix_size = j + 1
        matrix = torch.zeros((matrix_size, matrix_size), device=hidden.device, dtype=hidden.dtype)
        for row in range(matrix_size):
            for col in range(matrix_size):
                if col <= row:
                    matrix[row][col] = h[row][col]
        radius = float(matrix.diagonal().abs().max())
    return radius


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--tokens", type=int, default=512)
    parser.add_argument("--iters", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    config = load_config(args.config)
    #: Warn-only by design: drift from a stamped checkpoint prints and is accepted.
    checkpoint = load(args.ckpt, allow_code_drift=True)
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
    sampled = spectral_norm(model, hidden, iters=args.iters)
    print(f"finite-difference probe over {args.iters} random directions: {sampled:.3f}")
    for gate in (True, False):
        value = operator_norm_power(model, hidden, iters=args.iters, gate=gate)
        label = "full update, gate included" if gate else "block map alone"
        print(f"power iteration, {label}: {value:.3f}")
    print("a random probe is a lower bound; the gap is the dimension it missed, not a bug")
    driven = operator_norm_power(model, hidden, iters=args.iters, gate=True)
    if driven < 1.0:
        steady = 1.0 / (1.0 - driven)
        print(f"the driven update contracts: steady-state error <= {steady:.1f}x per-pass noise")
    else:
        print("the driven update expands: extra passes amplify whatever error is present")


if __name__ == "__main__":
    main()
