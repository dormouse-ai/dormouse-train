"""One-direction activation steering, calibrated on a labelled honest/hallucinated set.

The direction is the mean difference between calibration activations:
`mean(honest) - mean(hallucinated)`, normalised to unit length. Adding
`strength * direction` to one block's output moves the stream toward the honest side;
the sign is chosen so a positive strength reduces the hallucination direction, unlike
the persona-vector paper where the reported vector points at the failure. The vector
is fixed for the run: this is a hook, not a learned probe, and it reports a counter on
every forward so a silently absent hook fails `Counters.check`.

Steering is off by default (`antihalluc.hallucination_steering = false`) and refuted
by config when composed with graph capture or `torch.compile`, where a Python forward
hook is not part of the captured step. MoD blocks return a tuple and are refused at
attach time rather than silently unsteered.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from dormouse_core.counters import Counters
from dormouse_core.errors import LoudError
from torch import nn

from ..model.model import DormouseModel

__all__ = ["HallucinationSteering"]


class HallucinationSteering:
    """A unit direction plus strength, attached as a forward hook on one block."""

    #: The counter that proves the hook ran; the trainer enables it with this name.
    COUNTER = "steer_fwd"

    def __init__(
        self,
        direction: torch.Tensor,
        *,
        strength: float = 1.0,
        counters: Counters | None = None,
    ) -> None:
        """Normalise the direction and validate the strength."""
        if direction.ndim != 1 or direction.numel() == 0:
            raise LoudError(
                f"steering direction has shape {tuple(direction.shape)}, not a vector",
                "calibration activations must be [items, d_model]; take their mean difference",
            )
        if not torch.isfinite(direction).all():
            raise LoudError(
                "steering direction contains a non-finite value",
                "fix the calibration activations before attaching a hook",
            )
        if strength < 0.0:
            raise ValueError(f"strength must be >= 0, got {strength}")
        self.direction = direction.detach().to(torch.float32)
        self.strength = strength
        self._counters = counters
        self._handle: torch.utils.hooks.RemovableHandle | None = None

    @classmethod
    def from_calibration(
        cls,
        honest: torch.Tensor,
        hallucinated: torch.Tensor,
        *,
        strength: float = 1.0,
        counters: Counters | None = None,
    ) -> HallucinationSteering:
        """Mean-difference direction from `[items, d_model]` calibration activations."""
        if honest.ndim != 2 or honest.shape != hallucinated.shape:
            raise LoudError(
                f"calibration shapes {tuple(honest.shape)} and {tuple(hallucinated.shape)} "
                "do not match two [items, d_model] tables",
                "pass the same layer's activations for both labelled sets",
            )
        if honest.shape[0] == 0:
            raise LoudError(
                "calibration has zero items",
                "collect at least one honest and one hallucinated activation",
            )
        direction = honest.to(torch.float32).mean(dim=0) - hallucinated.to(torch.float32).mean(
            dim=0
        )
        norm = float(direction.norm())
        if norm == 0.0:
            raise LoudError(
                "the calibration means are identical, so there is no direction",
                "the labelled sets must differ at the steered layer",
            )
        return cls(direction / norm, strength=strength, counters=counters)

    @classmethod
    def from_npz(
        cls,
        path: str | Path,
        *,
        strength: float = 1.0,
        counters: Counters | None = None,
    ) -> HallucinationSteering:
        """Load `honest` and `hallucinated` arrays from an `.npz` calibration file."""
        source = Path(path)
        if not source.exists():
            raise ValueError(f"calibration file does not exist: {source}")
        with np.load(source, allow_pickle=False) as arrays:
            missing = {"honest", "hallucinated"} - set(arrays.files)
            if missing:
                raise ValueError(
                    f"{source} is missing {sorted(missing)}; it needs honest and hallucinated"
                )
            honest = torch.as_tensor(arrays["honest"])
            hallucinated = torch.as_tensor(arrays["hallucinated"])
        return cls.from_calibration(honest, hallucinated, strength=strength, counters=counters)

    def attach(self, model: DormouseModel, *, layer: int = -1) -> None:
        """Hook one block's output; `layer=-1` is the last block."""
        if self._handle is not None:
            raise LoudError(
                "steering is already attached",
                "detach the previous hook before attaching another",
            )
        if model.mod:
            raise LoudError(
                "steering and mixture-of-depths return different block outputs",
                "attach steering to the dense stack, not the MoD arm",
            )
        if self.direction.numel() != model.config.d_model:
            raise LoudError(
                f"direction has {self.direction.numel()} values, model d_model is "
                f"{model.config.d_model}",
                "recollect calibration activations at the steered model's width",
            )
        count = len(model.blocks)
        index = layer if layer >= 0 else count + layer
        if not 0 <= index < count:
            raise LoudError(
                f"layer={layer} selects no block in a {count}-layer stack",
                "use -1 for the last block or an index in range",
            )
        self._handle = model.blocks[index].register_forward_hook(self._hook)

    def detach(self) -> None:
        """Remove the hook; a second detach is a no-op."""
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    def _hook(
        self,
        module: nn.Module,
        inputs: tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> torch.Tensor:
        """Add the steering vector to one block's output and report the call."""
        if not isinstance(output, torch.Tensor):
            raise LoudError(
                f"block output is {type(output).__name__}, not a tensor",
                "this stack cannot be steered by an output hook",
            )
        if output.shape[-1] != self.direction.numel():
            raise LoudError(
                f"block output width {output.shape[-1]} does not match the direction "
                f"width {self.direction.numel()}",
                "attach the hook at the layer the calibration was collected from",
            )
        if self._counters is not None:
            self._counters.count(self.COUNTER)
        delta = self.direction.to(device=output.device, dtype=output.dtype)
        return output + self.strength * delta
