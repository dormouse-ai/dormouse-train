"""EGGROLL: low-rank evolution strategies that never build a graph.

THE UPDATE. For an isotropic draw `E` and a scalar reward `f`,

    grad = (1 / sigma) * E[E * f(M + sigma E)]
    M <- M + alpha * (1 / N) sum_i E_i f_i

so the model only has to run forward. `f` is any scalar plan: a verifier score, a
rule reward, minus a held-out loss. There is no backward, no optimizer state and no
fp32 master copy beyond the shadow the model already holds.

LOW RANK, NOT LOW INFORMATION. `E_i = (1/sqrt(r)) A_i B_i^T` with `A_i [m, r]` and
`B_i [n, r]`. The per-entry variance is still one, so the estimate is the full-shape
ES estimate at `(m + n) r` storage. The factors are regenerated from
`(seed, step, member, parameter)` in the second pass, which is why the population is
never held in memory.

FORWARD-ONLY IS ENFORCED, NOT PROMISED. Every evaluation runs under `torch.no_grad`,
parameters are restored from one clone between members, and `p.grad` is left exactly
as it was. A ternary forward reads its codes from the perturbed shadow, so the same
call trains a ternary model as the deployment kernel sees it.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import torch

__all__ = ["EGGROLL", "ESConfig", "ESResult", "ternary_flip_fraction"]

__concepts__ = ("EGGROLL", "ESConfig", "ESResult")

#: Largest manual seed torch accepts on every backend.
_SEED_MODULUS = 2**63
_SEED_STRIDE = 1_000_003


def _mix(seed: int, step: int, member: int, index: int, which: int) -> int:
    """Return a stable seed for one factor, independent of draw order."""
    value = seed * _SEED_STRIDE
    for part in (step, member, index, which):
        value = (value * _SEED_STRIDE + part) % _SEED_MODULUS
    return value


@dataclass(frozen=True)
class ESConfig:
    """Population, smoothing and step size; all four are required to run."""

    population: int = 32
    sigma: float = 1e-3
    alpha: float = 1e-3
    rank: int = 1
    seed: int = 0

    def __post_init__(self) -> None:
        """Refuse a setting that cannot produce a non-zero update."""
        if self.population < 1:
            raise ValueError(f"population must be >= 1, got {self.population}")
        if not self.sigma > 0.0:
            raise ValueError(f"sigma must be > 0, got {self.sigma}")
        if not self.alpha > 0.0:
            raise ValueError(f"alpha must be > 0, got {self.alpha}")
        if self.rank < 1:
            raise ValueError(f"rank must be >= 1, got {self.rank}")
        if self.seed < 0:
            raise ValueError(f"seed must be >= 0, got {self.seed}")


@dataclass(frozen=True)
class ESResult:
    """One population's rewards and the norm of the update it produced."""

    rewards: tuple[float, ...]
    mean_reward: float
    update_norm: float


class EGGROLL:
    """Low-rank ES over named 2-D tensors, driven by one forward-only scalar."""

    def __init__(self, config: ESConfig, parameters: Mapping[str, torch.Tensor]) -> None:
        """Bind the population to the tensors it may move in place."""
        if not parameters:
            raise ValueError("EGGROLL needs at least one parameter tensor")
        for name, parameter in parameters.items():
            if parameter.ndim != 2:
                raise ValueError(
                    f"parameter {name!r} has shape {tuple(parameter.shape)}; EGGROLL "
                    "perturbs matrices, so every tensor must be 2-D"
                )
            if not parameter.is_floating_point():
                raise ValueError(f"parameter {name!r} is not a floating-point tensor")
            short = min(parameter.shape)
            if config.rank > short:
                raise ValueError(
                    f"rank={config.rank} exceeds min(shape)={short} of parameter {name!r}"
                )
        self.config = config
        self.parameters = dict(parameters)

    def _factors(self, parameter: torch.Tensor, step: int, member: int, index: int) -> torch.Tensor:
        """Return `A B^T / sqrt(r)` for one member and one parameter."""
        rows, columns = parameter.shape
        rank = self.config.rank
        scale = 1.0 / math.sqrt(rank)
        left = self._draw(rows, rank, parameter, step, member, index, 0)
        right = self._draw(columns, rank, parameter, step, member, index, 1)
        return (left @ right.transpose(0, 1)) * scale

    def _draw(
        self,
        rows: int,
        columns: int,
        parameter: torch.Tensor,
        step: int,
        member: int,
        index: int,
        which: int,
    ) -> torch.Tensor:
        """Draw a fresh normal factor from a seed that depends on nothing but the key."""
        generator = torch.Generator(device=parameter.device)
        generator.manual_seed(_mix(self.config.seed, step, member, index, which))
        return torch.randn(
            (rows, columns),
            generator=generator,
            device=parameter.device,
            dtype=parameter.dtype,
        )

    def _score(
        self, reward: Callable[[], float], *, step: int
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], ESResult]:
        """Evaluate every member, then score the perturbations back onto the base."""
        config = self.config
        with torch.no_grad():
            base = {name: parameter.clone() for name, parameter in self.parameters.items()}
            try:
                rewards: list[float] = []
                for member in range(config.population):
                    for index, (name, parameter) in enumerate(self.parameters.items()):
                        delta = self._factors(parameter, step, member, index)
                        parameter.copy_(base[name] + config.sigma * delta)
                    rewards.append(float(reward()))
                score = {name: torch.zeros_like(value) for name, value in base.items()}
                for member, value in enumerate(rewards):
                    for index, (name, parameter) in enumerate(self.parameters.items()):
                        score[name].add_(self._factors(parameter, step, member, index), alpha=value)
                gradient = {
                    name: value / (config.population * config.sigma)
                    for name, value in score.items()
                }
            finally:
                # A reward that raises leaves the population's last member in place,
                # so the restore has to run on the error path too.
                for name, parameter in self.parameters.items():
                    parameter.copy_(base[name])
        norm = math.sqrt(float(sum(gradient[name].square().sum() for name in gradient)))
        return base, gradient, ESResult(tuple(rewards), sum(rewards) / len(rewards), norm)

    def estimate(
        self, reward: Callable[[], float], *, step: int = 0
    ) -> tuple[dict[str, torch.Tensor], ESResult]:
        """Return the score-function gradient without moving the parameters."""
        _, gradient, result = self._score(reward, step=step)
        return gradient, result

    def step(self, reward: Callable[[], float], *, step: int = 0) -> ESResult:
        """Move every parameter by `alpha * gradient` and return the population's score."""
        base, gradient, result = self._score(reward, step=step)
        with torch.no_grad():
            for name, parameter in self.parameters.items():
                parameter.copy_(base[name] + self.config.alpha * gradient[name])
        return result


def ternary_flip_fraction(shadow: torch.Tensor, delta: torch.Tensor) -> float:
    """Return the fraction of ternary codes `delta` would change.

    The boundary moves too: `quant` recomputes `mean|w|` from the perturbed shadow.
    A tiny delta is the point, so a caller tuning `sigma` can check that most codes
    survive rather than turning ES into a genetic search over codes.
    """
    if shadow.shape != delta.shape:
        raise ValueError(
            f"delta shape {tuple(delta.shape)} does not match shadow {tuple(shadow.shape)}"
        )
    before = (shadow / shadow.abs().mean().clamp_min(1e-8)).round().clamp(-1, 1)
    moved = shadow + delta
    after = (moved / moved.abs().mean().clamp_min(1e-8)).round().clamp(-1, 1)
    return float((before != after).float().mean())
