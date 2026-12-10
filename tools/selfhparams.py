"""Learn the hand-set scalars: a Lagrangian spectral bound, a learned pass-loss weight,
a soft gradient clip and a learned weight-average decay.

The two arms run the same stack, seed and data. H0 fixes every scalar at the measured
point; H1 makes five of them parameters. The learned values are journalled at every
evaluation beside the held-out BPB, so a knob that walks to a bound is visible.

WHAT CAN TAKE A GRADIENT.

* `loop_spectral` is a constraint, not a target: `loss += lambda * mean(relu(sigma -
  target))` with `lambda` and `target` parameters. The hard projection stays as an
  emergency ceiling; below it the Lagrangian is the only mechanism.
* `loop_loss_weight` is `softplus(theta)`, clamped to a configured interval.
* `param_clip` is `g * tanh(multiple * ref / peak)`, replacing the hard `min(1, c)`.
  The multiple is learned through a one-step meta-gradient of the next loss with
  respect to the update the clip produced. Adam's normalisation is ignored; the
  approximation is named in the report, not hidden.
* `weight_average` is a sigmoid decay whose derivative is carried by the same EMA:
  `D_t = d D_{t-1} + (A_{t-1} - W_t)`, and one held-out batch gives `dL/dd`.
* `loop_anchor` (lambda_p per pass) is already a learned parameter; `reuse it` here
  means both arms run the same learned anchor, so it is not a treatment difference.

The clip's meta-gradient and the average's meta-gradient are the two knobs whose
gradient path is not a plain autograd edge. Both are measured, not assumed.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
from dormouse_core.errors import LoudError
from dormouse_core.journal import Journal
from torch import nn

from dormouse_train.config import Config
from dormouse_train.config_load import load_config
from dormouse_train.data.bin import TokenBin
from dormouse_train.eval.bpb import bpb, heldout_bytes_per_token, heldout_loss
from dormouse_train.model import lowbit_mm, quant
from dormouse_train.model.model import DormouseModel
from dormouse_train.optim.muon import build_optimizer
from dormouse_train.train.spectral import SpectrumBound

__all__ = ["main"]

CKPT = "ckpt.pt"


def _softplus_inverse(value: float) -> float:
    """`log(exp(value) - 1)`, stable for the small positive initial values here."""
    return math.log(math.expm1(value))


def _sigmoid(value: float) -> float:
    return 1.0 / (1.0 + math.exp(-value))


class Knobs(nn.Module):
    """The five learned scalars, each bounded by the run's hparams file."""

    def __init__(self, spec: dict[str, Any]) -> None:
        """Build one raw parameter per knob, initialised at the hand-set value."""
        super().__init__()
        self.spec = spec
        self.loss_raw = nn.Parameter(torch.tensor(_softplus_inverse(float(spec["loss"]["init"]))))
        self.lambda_raw = nn.Parameter(
            torch.tensor(_softplus_inverse(float(spec["spectral_lambda"]["init"])))
        )
        self.target_raw = nn.Parameter(torch.tensor(self._inverse("spectral_target")))
        self.clip_raw = nn.Parameter(torch.tensor(self._inverse("param_clip")))
        self.average_raw = nn.Parameter(torch.tensor(self._inverse("weight_average")))

    def _inverse(self, name: str) -> float:
        """Raw logit whose bounded sigmoid is the initial value."""
        lo = float(self.spec[name]["min"])
        hi = float(self.spec[name]["max"])
        value = (float(self.spec[name]["init"]) - lo) / (hi - lo)
        return math.log(value / (1.0 - value))

    def _bounded(self, name: str, raw: torch.Tensor) -> torch.Tensor:
        lo = float(self.spec[name]["min"])
        hi = float(self.spec[name]["max"])
        return (lo + (hi - lo) * torch.sigmoid(raw)).clamp(lo, hi)

    @property
    def loss_weight(self) -> torch.Tensor:
        """`softplus(theta)` inside the configured interval."""
        lo = float(self.spec["loss"]["min"])
        hi = float(self.spec["loss"]["max"])
        return torch.nn.functional.softplus(self.loss_raw).clamp(lo, hi)

    @property
    def spectral_lambda(self) -> torch.Tensor:
        lo = float(self.spec["spectral_lambda"]["min"])
        hi = float(self.spec["spectral_lambda"]["max"])
        return torch.nn.functional.softplus(self.lambda_raw).clamp(lo, hi)

    @property
    def spectral_target(self) -> torch.Tensor:
        return self._bounded("spectral_target", self.target_raw)

    @property
    def clip_multiple(self) -> torch.Tensor:
        return self._bounded("param_clip", self.clip_raw)

    @property
    def average_decay(self) -> torch.Tensor:
        return self._bounded("weight_average", self.average_raw)

    def average_slope(self) -> float:
        """`d decay / d raw`, the chain rule for the average's meta-gradient."""
        lo = float(self.spec["weight_average"]["min"])
        hi = float(self.spec["weight_average"]["max"])
        raw = float(self.average_raw.detach())
        norm = _sigmoid(raw)
        return (hi - lo) * norm * (1.0 - norm)

    def clip_slope(self) -> float:
        """`d multiple / d raw` for the soft clip's meta-gradient."""
        lo = float(self.spec["param_clip"]["min"])
        hi = float(self.spec["param_clip"]["max"])
        raw = float(self.clip_raw.detach())
        norm = _sigmoid(raw)
        return (hi - lo) * norm * (1.0 - norm)

    def values(self) -> dict[str, float]:
        """The learned values as plain floats, read once per evaluation."""
        return {
            "loop_loss_weight": float(self.loss_weight.detach()),
            "spectral_lambda": float(self.spectral_lambda.detach()),
            "spectral_target": float(self.spectral_target.detach()),
            "param_clip": float(self.clip_multiple.detach()),
            "weight_average": float(self.average_decay.detach()),
        }

    def at_bound(self) -> dict[str, int]:
        """`-1` at the floor, `+1` at the ceiling, `0` interior, per knob."""
        out: dict[str, int] = {}
        for name, value in self.values().items():
            key = name if name in self.spec else "loss"
            lo = float(self.spec[key]["min"])
            hi = float(self.spec[key]["max"])
            span = max(hi - lo, 1e-12)
            if value <= lo + 1e-6 * span:
                out[name] = -1
            elif value >= hi - 1e-6 * span:
                out[name] = 1
            else:
                out[name] = 0
        return out


def _read_for_gradient(module: Any, slot: str | None) -> torch.Tensor:
    """The matrix the forward reads, with the ternary straight-through shadow path.

    `quant.ternary_codes` is detached: a penalty on `code * scale` would reach only the
    scale. Adding `shadow - shadow.detach()` keeps the forward value exactly the read
    while sending the penalty's gradient to the shadow, which is the same straight-
    through path the task loss uses.
    """
    if slot is not None:
        shadow = getattr(module, slot)
        if getattr(module, "bits", 0) == 4:
            from dormouse_train.model.hbit import quantize_int4

            return quantize_int4(shadow)
        scale = getattr(module, "scale_" + slot, None)
        read = quant.ternary_codes(shadow) * scale if scale is not None else shadow
        return read + (shadow - shadow.detach())
    if isinstance(module, quant.NativeTernaryLinear):
        read = quant.ternary_codes(module.weight) * module.scale
        return read + (module.weight - module.weight.detach())
    return module.weight


def _sigma(matrix: torch.Tensor, iters: int) -> torch.Tensor:
    """Largest singular value by differentiable power iteration, fp32."""
    work = matrix.float()
    vector = torch.randn(work.shape[1], 1, device=work.device, dtype=torch.float32)
    vector = vector / vector.norm().clamp_min(1e-12)
    for _ in range(iters):
        vector = work.transpose(0, 1) @ (work @ vector)
        vector = vector / vector.norm().clamp_min(1e-12)
    return (work @ vector).norm()


def _spectral_terms(
    bound: SpectrumBound, target: torch.Tensor, iters: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean violation over every bounded matrix, and the worst value (detached)."""
    terms = [_sigma(_read_for_gradient(module, None), iters) for module in bound.modules]
    terms += [_sigma(_read_for_gradient(module, slot), iters) for module, slot in bound.factors]
    if not terms:
        raise LoudError("the spectral penalty has no matrix", "the looped window is empty")
    stacked = torch.stack(terms)
    violation = torch.relu(stacked - target).mean()
    return violation, stacked.detach().max()


def _project_above(bound: SpectrumBound, cap: float) -> int:
    """Hard-rescale any matrix above `cap`; the emergency ceiling, not the mechanism."""
    touched = 0
    with torch.no_grad():
        for module in bound.modules:
            matrix = bound._read(module, None)
            value = _sigma(matrix, 8)
            if float(value) > cap:
                bound._rescale(module, None, torch.tensor(cap / float(value)))
                touched += 1
        for module, slot in bound.factors:
            matrix = bound._read(module, slot)
            value = _sigma(matrix, 8)
            if float(value) > cap:
                factor = torch.tensor(cap / float(value))
                bound._rescale(module, slot, factor)
                touched += 1
    return touched


class SoftClip:
    """`g * tanh(multiple * ref / peak)` with a one-step meta-gradient for the multiple."""

    def __init__(self, parameters: list[nn.Parameter], decay: float = 0.99) -> None:
        self.parameters = [parameter for parameter in parameters if parameter.requires_grad]
        self.decay = float(decay)
        self.average: list[torch.Tensor | None] = [None] * len(self.parameters)
        self.previous: list[torch.Tensor | None] = [None] * len(self.parameters)
        self.previous_slope: list[torch.Tensor | None] = [None] * len(self.parameters)
        device = self.parameters[0].device if self.parameters else torch.device("cpu")
        self.scaled = torch.zeros((), dtype=torch.int32, device=device)
        self.calls = 0
        self.worst = torch.ones((), device=device)

    def __call__(self, multiple: torch.Tensor, raw: torch.Tensor, chain: float, lr: float) -> None:
        """Scale every gradient and leave the multiple's meta-gradient on `raw`."""
        self.calls += 1
        self.worst.fill_(1.0)
        dot = torch.zeros((), device=self.scaled.device)
        have_previous = any(value is not None for value in self.previous)
        if have_previous:
            for index, parameter in enumerate(self.parameters):
                grad = parameter.grad
                old = self.previous[index]
                slope = self.previous_slope[index]
                if grad is None or old is None or slope is None:
                    continue
                dot += (slope * (old * grad).sum()).detach()
        dot_value = float(dot)
        for index, parameter in enumerate(self.parameters):
            grad = parameter.grad
            if grad is None:
                continue
            peak = grad.detach().abs().amax()
            reference = self.average[index]
            if reference is None:
                self.average[index] = peak.clone()
                self.previous[index] = grad.detach().clone()
                self.previous_slope[index] = torch.zeros_like(peak)
                continue
            ceiling = reference * multiple.detach()
            ratio = ceiling / peak.clamp_min(1e-30)
            factor = torch.tanh(ratio)
            self.scaled += (factor < 0.999).to(torch.int32)
            self.worst = torch.minimum(self.worst, factor)
            self.previous_slope[index] = (1.0 - factor * factor) * (
                reference / peak.clamp_min(1e-30)
            )
            self.previous[index] = (grad * factor).detach().clone()
            reference.lerp_(torch.minimum(peak, ceiling), 1.0 - self.decay)
            grad.mul_(factor).nan_to_num_(0.0)
        #: dL/dm = -lr * sum(slope * <g_prev, g_now>); the update was -lr * factor * g.
        #: Adam's per-element normalisation is not differentiated; this is the SGD
        #: first-order term and the report says so.
        gradient = -lr * dot_value * chain
        raw.grad = torch.tensor(gradient, device=raw.device, dtype=raw.dtype)


class LearnedAverage:
    """The EMA plus `dA/ddecay`, and one held-out batch to turn it into a gradient."""

    def __init__(self, model: DormouseModel, *, start: float) -> None:
        self.start = float(start)
        self.updates = 0
        self.average = {name: value.detach().clone() for name, value in model.state_dict().items()}
        self.derivative = {
            name: torch.zeros_like(parameter.detach())
            for name, parameter in model.named_parameters()
        }

    def update(self, model: DormouseModel, *, progress: float, decay: float) -> bool:
        """Fold the live weights into the average and advance the derivative."""
        if progress < self.start:
            return False
        current = model.state_dict()
        if self.updates == 0:
            for name, value in current.items():
                if torch.is_tensor(value) and value.is_floating_point():
                    self.average[name].copy_(value)
                else:
                    self.average[name] = value.detach().clone()
        else:
            for name, _parameter in model.named_parameters():
                stored = self.average.get(name)
                derivative = self.derivative.get(name)
                live = current.get(name)
                if stored is None or derivative is None or live is None:
                    continue
                derivative.mul_(decay).add_(stored - live)
                stored.mul_(decay).add_(live, alpha=1.0 - decay)
            for name, value in current.items():
                if name in self.derivative:
                    continue
                stored = self.average.get(name)
                if stored is not None and torch.is_tensor(value):
                    stored.copy_(value)
        self.updates += 1
        return True

    def copy_to(self, model: DormouseModel) -> None:
        """Write the averaged weights into the model."""
        model.load_state_dict(self.average)

    def meta_loss(self, model: DormouseModel, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """`dL/ddecay` from one held-out batch, with the model currently holding the EMA.

        The caller owns restoring the live weights and zeroing the gradients this leaves
        on every model parameter.
        """
        model.eval()
        quant.prepare(model)
        loss = model.loss(x, y)
        loss.backward()
        total = torch.zeros((), device=x.device)
        for name, parameter in model.named_parameters():
            if parameter.grad is None:
                continue
            total = total + (parameter.grad * self.derivative[name]).sum()
        model.zero_grad(set_to_none=True)
        return total


class Runner:
    """One arm: build, train, evaluate, checkpoint."""

    def __init__(self, config: Config, spec: dict[str, Any], arm: str, out: Path) -> None:
        self.config = config
        self.spec = spec
        self.arm = arm
        self.out = out
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model: DormouseModel | None = None
        self.optimizer: torch.optim.Optimizer | None = None
        self.knobs: Knobs | None = None
        self.hp_optimizer: torch.optim.Optimizer | None = None
        self.clip: SoftClip | None = None
        self.hard_clip: Any = None
        self.average: LearnedAverage | None = None
        self.bound: SpectrumBound | None = None
        self.journal: Journal | None = None
        self.heldout: TokenBin | None = None
        self.step = 0
        self.tokens = 0
        self.step_seconds = 0.0
        self.last_bpb: float | None = None
        self.bound_evals: dict[str, int] = {}
        self.collapse: list[dict[str, Any]] = []
        self.history: list[dict[str, Any]] = []
        self.heldout_bytes = heldout_bytes_per_token(
            config.data.heldout, config.train.bytes_per_token
        )

    def _build(self) -> None:
        config = self.config
        lowbit_mm.set_mode(config.model.lowbit_mode)
        lowbit_mm.set_stats(lowbit_mm.enabled())
        if config.train.grad_checkpoint:
            quant.set_code_cache(False)
        torch.manual_seed(config.train.seed)
        self.model = DormouseModel(config.model, grad_checkpoint=config.train.grad_checkpoint).to(
            self.device
        )
        self.optimizer = build_optimizer(self.model, config, self.step_budget())
        self.knobs = Knobs(self.spec).to(self.device)
        self.hp_optimizer = torch.optim.Adam(self.knobs.parameters(), lr=float(self.spec["hp_lr"]))
        self.average = LearnedAverage(self.model, start=float(config.train.weight_average_start))
        self.bound = SpectrumBound(
            self.model.blocks[self.model.loop_start : self.model.loop_end], target=1.0
        )
        if self.arm == "h0":
            self.bound.target = float(config.model.loop_spectral)
            from dormouse_train.train.gradclip import PerParamClip

            self.hard_clip = PerParamClip(
                self.model.parameters(),
                multiple=float(config.train.param_clip),
                decay=float(config.train.param_clip_decay),
            )
        self.clip = SoftClip(
            list(self.model.parameters()), decay=float(config.train.param_clip_decay)
        )

    def step_budget(self) -> int:
        """The configured step count; `--steps` overrides it in `run`."""
        per_step = (
            self.config.train.batch
            * self.config.model.seq_len
            * self.config.train.pack_docs
            * self.config.train.accum
        )
        return self.config.train.tokens // per_step

    def _patched_config(self) -> Any:
        """The model's config with the learned pass-loss weight for this step.

        H0 keeps the float it was built with; H1 passes the tensor itself, so the
        softplus parameter is an ordinary autograd leaf of the loss.
        """
        assert self.knobs is not None
        if self.arm == "h0":
            return self.config.model
        return dataclasses.replace(  # type: ignore[arg-type]
            self.config.model, loop_loss_weight=self.knobs.loss_weight
        )

    def _train_step(self, x: torch.Tensor, y: torch.Tensor, lr: float) -> tuple[float, float]:
        """One step; return the task loss and the global gradient norm."""
        assert self.model is not None and self.optimizer is not None
        assert self.knobs is not None and self.hp_optimizer is not None and self.clip is not None
        model = self.model
        model.train()
        model.config = self._patched_config()  # type: ignore[assignment]
        self.optimizer.zero_grad(set_to_none=True)
        self.hp_optimizer.zero_grad(set_to_none=True)
        quant.prepare(model)
        lowbit_mm.prepare(model)
        device_type = self.device.type
        with quant.deferred_scale():
            with torch.autocast(
                device_type=device_type,
                dtype=torch.bfloat16,
                enabled=device_type == "cuda",
            ):
                loss = model.loss(x, y)
            total = loss
            worst = None
            if self.arm == "h1":
                #: The Lagrangian is added outside autocast: the power iteration is fp32.
                violation, worst = _spectral_terms(
                    self.bound,
                    self.knobs.spectral_target,
                    int(self.spec["spectral_iters"]),
                )
                total = loss + self.knobs.spectral_lambda * violation
            total.backward()
            quant.scale_grads(model)
        grads = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
        finite = bool(torch.isfinite(loss.detach()).all())
        if finite and grads:
            finite = bool(torch.stack([torch.isfinite(grad).all() for grad in grads]).all())
        if not finite:
            self.optimizer.zero_grad(set_to_none=False)
            self.hp_optimizer.zero_grad(set_to_none=False)
            return float("nan"), 0.0
        if self.arm == "h0":
            assert self.hard_clip is not None
            self.hard_clip()
        else:
            multiple = self.knobs.clip_multiple
            self.clip(multiple, self.knobs.clip_raw, self.knobs.clip_slope(), lr)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), self.config.train.grad_clip)
        self.optimizer.step()
        #: The loss weight and the target are primal: descent. The multiplier is the
        #: dual variable: its loss gradient is negated so the step is projected dual
        #: ascent. Without the sign flip every multiplier walks to its floor and the
        #: constraint is silently off, which is the collapse this run is looking for.
        if self.arm == "h1" and self.knobs.lambda_raw.grad is not None:
            self.knobs.lambda_raw.grad.neg_()
        self.hp_optimizer.step()
        self.hp_optimizer.zero_grad(set_to_none=True)
        if self.average is not None:
            assert self.knobs is not None
            decay = (
                float(self.knobs.average_decay.detach())
                if self.arm == "h1"
                else float(self.config.train.weight_average)
            )
            self.average.update(model, progress=(self.step + 1) / self.step_budget(), decay=decay)
        if self.arm == "h0":
            self.bound.step()
        elif worst is not None:
            self._emergency_projection(worst)
        return float(loss.detach()), float(norm)

    def _emergency_projection(self, worst: torch.Tensor) -> None:
        """Guard rail: only above the configured ceiling, after the penalty has spoken."""
        assert self.bound is not None
        cap = float(self.spec["spectral_hard_ceiling"])
        if float(worst) > cap:
            _project_above(self.bound, cap)

    def _evaluate(self) -> float:
        assert self.model is not None and self.journal is not None and self.heldout is not None
        loss = heldout_loss(
            self.model,
            self.heldout,
            batches=self.config.train.eval_batches,
            batch=self.config.train.batch,
            seq_len=self.config.model.seq_len,
            seed=self.config.train.seed,
            device=self.device,
        )
        return loss

    def _evaluate_average(self) -> tuple[float, float | None]:
        """Held-out BPB of the average, then its decay's meta-gradient."""
        assert self.model is not None and self.average is not None
        assert self.knobs is not None and self.hp_optimizer is not None
        assert self.heldout is not None
        if not self.average.updates:
            return 0.0, None
        live = {name: value.detach().clone() for name, value in self.model.state_dict().items()}
        self.average.copy_to(self.model)
        loss = heldout_loss(
            self.model,
            self.heldout,
            batches=self.config.train.eval_batches,
            batch=self.config.train.batch,
            seq_len=self.config.model.seq_len,
            seed=self.config.train.seed,
            device=self.device,
        )
        if self.arm == "h0":
            self.model.load_state_dict(live)
            return loss, None
        x, y = self.heldout.eval_batch(0, self.config.train.batch, self.config.model.seq_len)
        x, y = x.to(self.device), y.to(self.device)
        slope = self.knobs.average_slope()
        value = self.average.meta_loss(self.model, x, y)
        self.knobs.average_raw.grad = value * slope
        self.hp_optimizer.step()
        self.hp_optimizer.zero_grad(set_to_none=True)
        self.model.load_state_dict(live)
        return loss, value

    def _checkpoint(self, name: str) -> None:
        assert self.model is not None and self.knobs is not None
        torch.save(
            {
                "model": self.model.state_dict(),
                "knobs": self.knobs.state_dict(),
                "knob_values": self.knobs.values(),
                "step": self.step,
                "config": self.config,
                "arm": self.arm,
            },
            self.out / name,
        )

    def _collapse_gate(self, values: dict[str, int], value: float) -> None:
        """A bound plus a stalled loss is a collapse, not convergence."""
        if self.last_bpb is None:
            self.last_bpb = value
            return
        delta = self.last_bpb - value
        for name, side in values.items():
            if side == 0:
                self.bound_evals[name] = 0
                continue
            self.bound_evals[name] = self.bound_evals.get(name, 0) + 1
            if self.bound_evals[name] >= int(self.spec["collapse_patience"]) and delta < float(
                self.spec["collapse_min_delta"]
            ):
                self.collapse.append(
                    {
                        "knob": name,
                        "side": side,
                        "evals_at_bound": self.bound_evals[name],
                        "bpb_delta": round(delta, 6),
                    }
                )
                assert self.journal is not None
                self.bound_evals[name] = 0
        self.last_bpb = value

    def run(self, steps: int | None = None, reserve_gib: float = 0.0) -> dict[str, Any]:
        config = self.config
        self.out.mkdir(parents=True, exist_ok=True)
        if (self.out / "run.jsonl").exists():
            raise LoudError(
                f"{self.out / 'run.jsonl'} exists",
                "point --out at a fresh directory; this tool does not resume",
            )
        self.journal = Journal.open(self.out / "run.jsonl")
        if reserve_gib > 0.0:
            #: Take the block before the model build, then hand it back to the caching
            #: allocator: `del` keeps the segment reserved for this process, and every
            #: later allocation reuses it instead of racing another job for the card.
            count = int(reserve_gib * 2**30 / 4)
            held = torch.empty(count, dtype=torch.float32, device=self.device)
            del held
        self._build()
        assert self.model is not None and self.journal is not None and self.knobs is not None
        self.heldout = TokenBin(config.data.heldout, config.data.dtype)
        train = TokenBin(config.data.train, config.data.dtype)
        total = steps if steps is not None else self.step_budget()
        self.journal.write(
            "start",
            arm=self.arm,
            steps=total,
            params=sum(parameter.numel() for parameter in self.model.parameters()),
            seed=config.train.seed,
            knobs=self.knobs.values(),
            bounds=self.spec,
            device=str(self.device),
        )
        for step in range(total):
            began = time.perf_counter()
            x, y = train.batch(step, config.train.batch, config.model.seq_len, config.train.seed)
            fraction = _lr_fraction(step, total, config)
            lr = config.train.lr * fraction
            for group in self.optimizer.param_groups:
                group["lr"] = group.get("peak_lr", config.train.lr) * fraction
            loss, grad_norm = self._train_step(x.to(self.device), y.to(self.device), lr)
            self.step = step + 1
            self.tokens += int(x.numel())
            self.step_seconds += time.perf_counter() - began
            self.journal.write(
                "step",
                step=self.step,
                loss=round(loss, 6),
                grad_norm=round(grad_norm, 4),
                lr=round(lr, 9),
                tok_s=round(int(x.numel()) / max(time.perf_counter() - began, 1e-9), 1),
            )
            if self.step % config.train.eval_every == 0 or self.step == total:
                loss = self._evaluate()
                value = bpb(loss, self.heldout_bytes)
                avg_loss, avg_meta = self._evaluate_average()
                avg_bpb = bpb(avg_loss, self.heldout_bytes) if avg_loss else None
                values = self.knobs.values()
                at_bound = self.knobs.at_bound()
                self._collapse_gate(at_bound, value)
                self.history.append(
                    {
                        "step": self.step,
                        "bpb": round(value, 6),
                        "bpb_avg": None if avg_bpb is None else round(avg_bpb, 6),
                        "knobs": {key: round(item, 8) for key, item in values.items()},
                        "at_bound": at_bound,
                    }
                )
                self.journal.write(
                    "eval",
                    step=self.step,
                    loss=round(loss, 6),
                    bpb=round(value, 6),
                    bpb_avg=None if avg_bpb is None else round(avg_bpb, 6),
                    knobs={key: round(item, 8) for key, item in values.items()},
                    at_bound=at_bound,
                    spectral_worst=(
                        round(
                            float(
                                _spectral_terms(
                                    self.bound,
                                    self.knobs.spectral_target,
                                    int(self.spec["spectral_iters"]),
                                )[1]
                            ),
                            6,
                        )
                        if self.bound is not None
                        else None
                    ),
                    clip_scaled=(
                        int(self.clip.scaled)
                        if self.arm == "h1" and self.clip is not None
                        else int(self.hard_clip.scaled)
                        if self.hard_clip is not None
                        else None
                    ),
                    clip_worst=(
                        round(float(self.clip.worst), 6)
                        if self.arm == "h1" and self.clip is not None
                        else round(float(self.hard_clip.worst), 6)
                        if self.hard_clip is not None
                        else None
                    ),
                    avg_meta=None if avg_meta is None else round(float(avg_meta), 8),
                    collapse=self.collapse[-1] if self.collapse else None,
                    tok_s=round(self.tokens / max(self.step_seconds, 1e-9), 1),
                )
                if self.step % (config.train.eval_every * 10) == 0:
                    self._checkpoint(f"ckpt_{self.step}.pt")
        self._checkpoint(CKPT)
        final = self._evaluate()
        value = bpb(final, self.heldout_bytes)
        result = {
            "arm": self.arm,
            "steps": self.step,
            "bpb": round(value, 6),
            "knobs": self.knobs.values(),
            "at_bound": self.knobs.at_bound(),
            "collapse": self.collapse,
            "history": self.history,
            "tokens": self.tokens,
            "tok_s": round(self.tokens / max(self.step_seconds, 1e-9), 1),
        }
        self.journal.write("end", **result)
        (self.out / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        return result


def _lr_fraction(step: int, total: int, config: Config) -> float:
    """The production WSD/cosine shape, without importing the journal's helper."""
    from dormouse_train.train.schedule import lr_at

    return lr_at(
        step,
        total,
        1.0,
        schedule=config.train.schedule,
        warmup=config.train.warmup,
        min_ratio=config.train.min_lr_ratio,
        warmup_start=config.train.warmup_start,
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="production TOML for model/data/train")
    parser.add_argument("--hparams", required=True, help="JSON with bounds and initial values")
    parser.add_argument("--arm", choices=("h0", "h1"), required=True)
    parser.add_argument("--out", required=True, help="run directory under runs/selfhparams")
    parser.add_argument("--steps", type=int, default=None, help="override the token budget")
    parser.add_argument(
        "--reserve-gib",
        type=float,
        default=0.0,
        help="hold this block on the card from the first line, so the build cannot lose it",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    config = load_config(args.config)
    spec = json.loads(Path(args.hparams).read_text(encoding="utf-8"))
    runner = Runner(config, spec, args.arm, Path(args.out))
    result = runner.run(steps=args.steps, reserve_gib=args.reserve_gib)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
