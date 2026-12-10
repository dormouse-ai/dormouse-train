"""Catastrophic forgetting under three weight parameterisations.

Arm C: dense weights, AdamW.
Arm S: ternary codes read through the straight-through estimator, AdamW on the fp32
       shadow (the production path), one continuous scale per matrix.
Arm T: ternary codes updated by the project's FlipOpt rule (a flip needs accumulated
       signed evidence past a per-tensor threshold), per-row continuous scales.

Stage A trains on code, stage B on math, and code held-out BPB is measured after both
stages on the same windows. Every arm sees the same batches in the same order, the
same number of steps, and the same evaluation; the only difference is how a weight is
represented and updated.

    python tools/forgetting.py --arm C --steps 1000
    python tools/forgetting.py --arm T --steps 1000 --per-row
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import time
from pathlib import Path

import torch
from torch import nn

from dormouse_train.config import Config
from dormouse_train.config_load import load_config
from dormouse_train.data.bin import TokenBin
from dormouse_train.eval.bpb import bpb, heldout_bytes_per_token, heldout_loss
from dormouse_train.model import quant
from dormouse_train.model.model import DormouseModel
from dormouse_train.model.quant import NativeTernaryLinear, deferred_scale, ternary_codes
from dormouse_train.optim import build_flip
from dormouse_train.optim.adana import decay_groups
from dormouse_train.optim.muon import ADAMW_BETAS, WEIGHT_DECAY

__all__ = ["main"]

DATA = Path("runs/forgetting/data")
CODE_TRAIN = DATA / "code/train.bin"
CODE_HELDOUT = DATA / "code/heldout.bin"
MATH_TRAIN = DATA / "math/train.bin"
MATH_HELDOUT = DATA / "math/heldout.bin"

#: Every helper reads this; `main` sets it from `--device`.
DEVICE = torch.device("cuda")

#: A block held for the whole run. The card is shared with other sessions; without a
#: reservation a one-second window of free memory can vanish under the next import.
_RESERVED: torch.Tensor | None = None


def _reserve(gib: float, *, need_gib: float, timeout_s: float = 1800.0) -> torch.Tensor:
    """Hold a block until the card has room for both the block and this run's model.

    The card is shared; a free-memory reading can be gone before the next allocation.
    Waiting until `free >= reserve + need` and then taking the reserve means the model
    allocation that follows has somewhere to land.
    """
    want = int(gib * (1 << 30))
    need = int(need_gib * (1 << 30))
    deadline = time.time() + timeout_s
    while True:
        try:
            free, _total = torch.cuda.mem_get_info()
        except (RuntimeError, torch.AcceleratorError):
            #: Even retaining the primary context fails when another process took the
            #: last block; a later attempt can succeed without restarting the process.
            if time.time() >= deadline:
                raise
            time.sleep(5)
            continue
        if free >= want + need:
            try:
                return torch.empty(want // 4, dtype=torch.float32, device=DEVICE)
            except torch.OutOfMemoryError:
                pass
        if time.time() >= deadline:
            raise RuntimeError(f"no {gib:.1f} GiB window in {timeout_s:.0f}s: card stayed full")
        time.sleep(5)


def ternary_modules(model: nn.Module) -> list[NativeTernaryLinear]:
    """Every ternarised projection, in construction order."""
    return [m for m in model.modules() if isinstance(m, NativeTernaryLinear)]


class HystereticFlip:
    """AdamW on every continuous parameter, a hysteretic integrator on every code.

    A code `q` sits at the centre of its region; the latent `z` starts at `q` and moves
    by the Adam-normalised gradient of the effective weight `scale·q`. The code changes
    only when `z` leaves the region by `threshold` code units, and a flip resets `z` to
    the new code's centre. Evidence aligned with the code is capped at the centre, so a
    correct code needs a full threshold of *contrary* evidence before it can move. That
    reset is what the plain accumulated-evidence rule lacks: without it, a noisy
    gradient can flip a code back and forth every few steps.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        lr: float,
        code_lr: float,
        threshold: float = 0.5,
        betas: tuple[float, float] = ADAMW_BETAS,
        weight_decay: float = WEIGHT_DECAY,
        eps: float = 1e-8,
    ) -> None:
        self.code = [(m.weight, m.scale) for m in ternary_modules(model)]
        if not self.code:
            raise ValueError("flip optimizer needs at least one ternarised projection")
        self.code_lr = float(code_lr)
        self.threshold = float(threshold)
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.flips = 0
        self.reversals = 0
        self.elements = 0
        code_ids = {id(weight) for weight, _ in self.code}
        scale_ids = {id(scale) for _, scale in self.code}
        decay, no_decay = decay_groups(model)
        decay = [p for p in decay if id(p) not in code_ids and id(p) not in scale_ids]
        no_decay = [p for p in no_decay if id(p) not in code_ids and id(p) not in scale_ids]
        no_decay.extend(scale for _, scale in self.code)
        self.adam = torch.optim.AdamW(
            [
                {"params": decay, "weight_decay": weight_decay},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=lr,
            betas=betas,
        )
        self.state = {
            id(weight): {
                "latent": weight.detach().clone(),
                "momentum": torch.zeros_like(weight),
                "variance": torch.zeros_like(weight),
                "steps": 0,
                "prev": weight.detach().clone(),
            }
            for weight, _ in self.code
        }

    def zero_grad(self, set_to_none: bool = True) -> None:
        """Clear every gradient the previous step produced."""
        self.adam.zero_grad(set_to_none=set_to_none)
        for weight, _ in self.code:
            weight.grad = None

    def set_lr(self, lr: float) -> None:
        """Set the continuous-parameter rate; the code rate is separate."""
        for group in self.adam.param_groups:
            group["lr"] = lr

    @torch.no_grad()
    def step(self) -> None:
        """One continuous AdamW step, then one evidence-gated code step."""
        self.adam.step()
        for weight, scale in self.code:
            if weight.grad is None:
                continue
            state = self.state[id(weight)]
            state["steps"] += 1
            step = state["steps"]
            gradient = weight.grad * scale
            state["momentum"].mul_(self.beta1).add_(gradient, alpha=1.0 - self.beta1)
            state["variance"].mul_(self.beta2).addcmul_(gradient, gradient, value=1.0 - self.beta2)
            m_hat = state["momentum"] / (1.0 - self.beta1**step)
            v_hat = state["variance"] / (1.0 - self.beta2**step)
            latent = state["latent"]
            latent.addcdiv_(m_hat, v_hat.sqrt().add_(self.eps), value=-self.code_lr)

            old = weight.data
            new = old.clone()
            positive = old > 0.5
            negative = old < -0.5
            zero = ~(positive | negative)
            moved = torch.zeros_like(old, dtype=torch.bool)
            target = positive & (latent <= 0.5 - self.threshold)
            new[target] = 0.0
            moved |= target
            target = positive & (latent <= -0.5 - self.threshold)
            new[target] = -1.0
            moved |= target
            target = negative & (latent >= -0.5 + self.threshold)
            new[target] = 0.0
            moved |= target
            target = negative & (latent >= 0.5 + self.threshold)
            new[target] = 1.0
            moved |= target
            target = zero & (latent >= 0.5 + self.threshold)
            new[target] = 1.0
            moved |= target
            target = zero & (latent <= -0.5 - self.threshold)
            new[target] = -1.0
            moved |= target

            if moved.any():
                back = state["prev"][moved] == new[moved]
                self.reversals += int(back.sum())
                state["prev"][moved] = old[moved]
                latent[moved] = new[moved]
                self.flips += int(moved.sum())
            self.elements += old.numel()
            ones = torch.ones_like(latent)
            latent.copy_(torch.where(new > 0.5, torch.minimum(latent, ones), latent))
            latent.copy_(torch.where(new < -0.5, torch.maximum(latent, -ones), latent))
            weight.data.copy_(new)

    def take_stats(self) -> dict[str, int]:
        """Return this step's flips and reversals."""
        return {"flips": self.flips, "reversals": self.reversals}


def row_scales(model: nn.Module) -> int:
    """Replace each matrix scale with one per output row and put the weights on codes.

    The forward already broadcasts `scale * code`, so only the shape of `scale`
    changes. Afterwards the weight is `{-1, 0, +1}` and every magnitude lives in the
    row scale, which is what makes the checkpoints store codes rather than a rounded
    shadow.
    """
    changed = 0
    for module in ternary_modules(model):
        with torch.no_grad():
            weight = module.weight.detach()
            boundary = weight.abs().mean().clamp_min(1e-8)
            code = (weight / boundary).round().clamp(-1.0, 1.0)
            row_rms = weight.square().mean(dim=1).sqrt()
            code_rms = code.square().mean(dim=1).sqrt().clamp_min(1e-8)
            scale = (row_rms / code_rms).reshape(-1, 1)
            module.weight.copy_(code)
        module.scale = nn.Parameter(scale.clone())
        #: `build_flip` finds scales through this registry; the swap has to update it
        #: before the first forward does.
        quant._register(module, "weight", module.weight, module.scale)
        changed += 1
    return changed


def build_model(base: Config, arm: str, *, per_row: bool) -> DormouseModel:
    """Build the frozen stack; only `weight_qat` and arm T's scale shape differ."""
    weight_qat = "none" if arm == "C" else "ternary_native"
    model_config = dataclasses.replace(base.model, weight_qat=weight_qat)
    torch.manual_seed(base.train.seed)
    model = DormouseModel(model_config, grad_checkpoint=False)
    if arm == "T" and per_row:
        row_scales(model)
    return model.to(DEVICE)


def make_optimizer(
    model: DormouseModel,
    arm: str,
    base: Config,
    *,
    per_row: bool,
    flip_tau: float,
    flip_budget: int,
    flip_cautious: bool,
    flip_gamma: float,
    flip_impl: str,
    code_lr: float,
) -> object:
    """AdamW for C and S; FlipOpt or the hysteretic rule for T."""
    if arm == "T":
        if flip_impl == "hysteretic":
            return HystereticFlip(model, lr=base.train.lr, code_lr=code_lr, threshold=0.5)
        train = dataclasses.replace(
            base.train,
            optimizer="flip",
            flip_tau=flip_tau,
            flip_budget=flip_budget,
            flip_cautious=flip_cautious,
            flip_gamma=flip_gamma,
        )
        return build_flip(model, dataclasses.replace(base, train=train))
    decay, no_decay = decay_groups(model)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": WEIGHT_DECAY},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=base.train.lr,
        betas=ADAMW_BETAS,
    )


def scale_gradients(model: DormouseModel, *, per_row: bool) -> None:
    """Set every scale's gradient from the accumulated shadow gradient."""
    for module in ternary_modules(model):
        if module.weight.grad is None:
            continue
        code = ternary_codes(module.weight)
        if per_row:
            module.scale.grad = (module.weight.grad * code).sum(dim=1, keepdim=True)
        else:
            module.scale.grad = (module.weight.grad * code).sum().reshape(module.scale.shape)


def train_stage(
    model: DormouseModel,
    optimizer: object,
    data: TokenBin,
    *,
    arm: str,
    per_row: bool,
    flip_impl: str,
    steps: int,
    batch: int,
    seq_len: int,
    seed: int,
    log_every: int,
) -> list[dict[str, float]]:
    """Run `steps` optimizer steps and return the per-step loss log."""
    model.train()
    log: list[dict[str, float]] = []
    started = time.time()
    for step in range(steps):
        x, y = data.batch(step, batch, seq_len, seed)
        x = x.to(DEVICE, non_blocking=True)
        y = y.to(DEVICE, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with deferred_scale():
            with torch.autocast(
                device_type=DEVICE.type, dtype=torch.bfloat16, enabled=DEVICE.type == "cuda"
            ):
                loss = model.loss(x, y)
            loss.backward()
            if arm in ("S", "T"):
                scale_gradients(model, per_row=per_row)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if arm == "T" and per_row and flip_impl == "canonical":
            #: A row's code evidence is measured in its own units: a large-scale row
            #: needs proportionally more raw gradient to move its code. Clipping ran
            #: on the raw gradient, so this only changes what the flip rule reads.
            for module in ternary_modules(model):
                if module.weight.grad is not None:
                    module.weight.grad.mul_(module.scale)
        optimizer.step()
        value = float(loss.detach())
        if not math.isfinite(value):
            raise RuntimeError(f"non-finite loss at step {step}")
        if step % log_every == 0 or step == steps - 1:
            entry: dict[str, float] = {
                "step": step,
                "loss": value,
                "seconds": round(time.time() - started, 2),
            }
            if arm == "T":
                flips = optimizer.take_stats()  # type: ignore[attr-defined]
                entry["flips"] = float(flips["flips"])
                entry["reversals"] = float(flips["reversals"])
            log.append(entry)
            print(json.dumps(entry), flush=True)
    return log


@torch.no_grad()
def evaluate(
    model: DormouseModel, path: Path, *, batches: int, batch: int, seq_len: int
) -> dict[str, float]:
    """Held-out loss and BPB on one stream, with its own bytes-per-token."""
    data = TokenBin(path)
    loss = heldout_loss(
        model,
        data,
        batches=batches,
        batch=batch,
        seq_len=seq_len,
        seed=7,
        device=DEVICE,
    )
    value = bpb(loss, heldout_bytes_per_token(path, 1.0))
    return {"loss": float(loss), "bpb": float(value)}


def flip_record(optimizer: object) -> dict[str, float] | None:
    """Cumulative flips, reversals and ever-flipped fraction, for either flip rule."""
    elements = getattr(optimizer, "elements", None)
    if elements is not None:
        flips = float(getattr(optimizer, "flips", 0))
        reversals = float(getattr(optimizer, "reversals", 0))
        return {
            "flips": flips,
            "reversals": reversals,
            "ever": flips,
            "numel": float(elements),
            "ever_fraction": flips / max(float(elements), 1.0),
        }
    groups = getattr(optimizer, "param_groups", None)
    state = getattr(optimizer, "state", None)
    if groups is None or state is None:
        return None
    flips = reversals = ever = numel = 0.0
    for group in groups:
        if not group.get("flip", False):
            continue
        for parameter in group["params"]:
            entry = state.get(parameter)
            if not entry or "flips" not in entry:
                continue
            flips += float(entry["flips"])
            reversals += float(entry["reversals"])
            ever += float(entry["ever"].sum())
            numel += float(parameter.numel())
    return {
        "flips": flips,
        "reversals": reversals,
        "ever": ever,
        "numel": numel,
        "ever_fraction": ever / max(numel, 1.0),
    }


def run_arm(
    base: Config,
    arm: str,
    steps: int,
    out: Path,
    *,
    per_row: bool,
    flip_tau: float,
    flip_budget: int,
    flip_cautious: bool,
    flip_gamma: float,
    flip_impl: str,
    code_lr: float,
) -> dict[str, object]:
    """Stage A on code, stage B on math, with the same code held-out pass twice."""
    per_row = bool(per_row and arm == "T")
    out.mkdir(parents=True, exist_ok=True)
    model = build_model(base, arm, per_row=per_row)
    optimizer = make_optimizer(
        model,
        arm,
        base,
        per_row=per_row,
        flip_tau=flip_tau,
        flip_budget=flip_budget,
        flip_cautious=flip_cautious,
        flip_gamma=flip_gamma,
        flip_impl=flip_impl,
        code_lr=code_lr,
    )
    batch = base.train.batch
    seq_len = base.model.seq_len
    code_train = TokenBin(CODE_TRAIN)
    math_train = TokenBin(MATH_TRAIN)

    stage_a = train_stage(
        model,
        optimizer,
        code_train,
        arm=arm,
        per_row=per_row,
        flip_impl=flip_impl,
        steps=steps,
        batch=batch,
        seq_len=seq_len,
        seed=base.train.seed,
        log_every=100,
    )
    torch.save(model.state_dict(), out / "stageA.pt")
    code_a = evaluate(
        model, CODE_HELDOUT, batches=base.train.eval_batches, batch=batch, seq_len=seq_len
    )
    math_a = evaluate(
        model, MATH_HELDOUT, batches=base.train.eval_batches, batch=batch, seq_len=seq_len
    )
    record_a = flip_record(optimizer)
    print(json.dumps({"after": "A", "code": code_a, "math": math_a, "flip": record_a}), flush=True)

    model.load_state_dict(torch.load(out / "stageA.pt", map_location=DEVICE, weights_only=True))
    optimizer = make_optimizer(
        model,
        arm,
        base,
        per_row=per_row,
        flip_tau=flip_tau,
        flip_budget=flip_budget,
        flip_cautious=flip_cautious,
        flip_gamma=flip_gamma,
        flip_impl=flip_impl,
        code_lr=code_lr,
    )
    stage_b = train_stage(
        model,
        optimizer,
        math_train,
        arm=arm,
        per_row=per_row,
        flip_impl=flip_impl,
        steps=steps,
        batch=batch,
        seq_len=seq_len,
        seed=base.train.seed,
        log_every=100,
    )
    torch.save(model.state_dict(), out / "stageB.pt")
    code_b = evaluate(
        model, CODE_HELDOUT, batches=base.train.eval_batches, batch=batch, seq_len=seq_len
    )
    math_b = evaluate(
        model, MATH_HELDOUT, batches=base.train.eval_batches, batch=batch, seq_len=seq_len
    )
    record_b = flip_record(optimizer)

    result: dict[str, object] = {
        "arm": arm,
        "scale": "row" if (arm == "T" and per_row) else "matrix",
        "flip_impl": flip_impl if arm == "T" else None,
        "flip_tau": flip_tau if (arm == "T" and flip_impl == "canonical") else None,
        "code_lr": code_lr if (arm == "T" and flip_impl == "hysteretic") else None,
        "steps_per_stage": steps,
        "tokens_per_stage": steps * batch * seq_len,
        "code_bpb_A": code_a["bpb"],
        "code_bpb_B": code_b["bpb"],
        "forgetting_delta": code_b["bpb"] - code_a["bpb"],
        "backward_transfer": code_a["bpb"] - code_b["bpb"],
        "math_bpb_A": math_a["bpb"],
        "math_bpb_B": math_b["bpb"],
        "math_improvement": math_a["bpb"] - math_b["bpb"],
        "code_loss_A": code_a["loss"],
        "code_loss_B": code_b["loss"],
        "math_loss_A": math_a["loss"],
        "math_loss_B": math_b["loss"],
        "flip_after_A": record_a,
        "flip_after_B": record_b,
        "stage_a_log": stage_a,
        "stage_b_log": stage_b,
    }
    (out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("runs/forgetting/base.toml"))
    parser.add_argument("--arm", choices=("C", "S", "T"), required=True)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--flip-tau", type=float, default=1.0)
    parser.add_argument("--flip-budget", type=int, default=0)
    parser.add_argument("--flip-cautious", action="store_true")
    parser.add_argument("--flip-gamma", type=float, default=0.9)
    parser.add_argument("--flip-impl", choices=("canonical", "hysteretic"), default="hysteretic")
    parser.add_argument("--code-lr", type=float, default=0.05)
    parser.add_argument("--per-row", action="store_true", help="arm T: one scale per row")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--eval-batches", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--reserve-gib", type=float, default=0.0)
    parser.add_argument("--need-gib", type=float, default=1.5)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    global DEVICE, _RESERVED
    DEVICE = torch.device(args.device)
    if args.reserve_gib > 0.0 and DEVICE.type == "cuda":
        #: Reserve before any model allocation, and keep the block alive for the run.
        _RESERVED = _reserve(args.reserve_gib, need_gib=args.need_gib)
    base = load_config(args.config)
    if args.eval_batches is not None:
        base = dataclasses.replace(
            base, train=dataclasses.replace(base.train, eval_batches=args.eval_batches)
        )
    if args.seed is not None:
        base = dataclasses.replace(base, train=dataclasses.replace(base.train, seed=args.seed))
    out = args.out or Path("runs/forgetting") / args.arm.lower()
    run_arm(
        base,
        args.arm,
        args.steps,
        out,
        per_row=args.per_row,
        flip_tau=args.flip_tau,
        flip_budget=args.flip_budget,
        flip_cautious=args.flip_cautious,
        flip_gamma=args.flip_gamma,
        flip_impl=args.flip_impl,
        code_lr=args.code_lr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
