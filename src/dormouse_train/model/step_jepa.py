"""StepJEPA auxiliary objective: predict the next assistant-turn latent.

Experimental and default-off (`model.step_jepa_weight = 0` builds nothing and
the loss path is untouched). When on, one training step also:

1. segments each row into logical steps by the runs the SFT mask already
   marks: a supervised span is one `<|assistant|>` turn closed by `<|end|>`
   (`data/sft.py` builds that mask from exactly those markers), so a segment
   is a turn, and in agentic data usually one tool call;
2. encodes each segment by mean-pooling the backbone hidden states (before
   the head) into K=2 latent slots of 64 dims (linear + learned slot bias,
   the cheapest faithful stand-in for learned-query pooling);
3. predicts the next segment's slots from the previous segment's slots with
   a residual MLP whose output layer is small-random initialised
   (`N(0, PREDICTOR_INIT_STD²)`, bias zero — the synthetic package arm's init
   in `tools/step_jepa_seg_proto.py`), scored by MSE against the
   stop-gradient target slots plus VICReg variance and covariance terms on
   the predictions (the anti-collapse pair from `tools/step_jepa_proto.py`)
   plus an InfoNCE term: the flattened prediction against its stop-gradient
   target as positive, the other targets in the batch as negatives, cosine
   logits at temperature `CONTRAST_TEMPERATURE`. Arms B/B2 ran the output
   layer zero-initialised, i.e. the predictor *was* the identity at init and
   consecutive latents were already near-identical (step-0 MSE 0.050
   collapsing to 0.002 — nothing to learn); the synthetic ablation
   (`research/JEPA-SEG-FIX.md`) isolates this init+contrastive package as the
   larger term. Iteration C keeps turn segmentation and changes only this.

Every slot vector — encoder output and predictor output alike — is put on the
zero-mean/unit-variance sphere by a per-vector LayerNorm without affine
(`_unit`), so the unit-variance target of the variance hinge is satisfiable by
construction instead of fighting the encoder's output scale. The first A/B
(arm B, see `research/JEPA-INTEGRATION.md`) ran without this: decomposition was
MSE 0.051 / variance 0.899, i.e. the loss was almost entirely the hinge. The
variance/covariance terms are therefore also down-weighted (`var_weight`,
`cov_weight`): at init the weighted anti-collapse part is at most ~25% of the
total JEPA loss, a regulariser rather than the objective. The raw (unweighted)
MSE/variance/covariance of the last scored step are kept in `last_parts` and
journalled every step, so the decomposition is measurable at any step, not
only by post-hoc probing.

Deliberate simplifications against the StepJEPA recipe and the prototype:
no free-rollout training (teacher-forced one-step prediction only), no
decoder grounding head (the language loss already grounds the hidden
states the encoder reads), no halting head, and no conditioning segment
(the tool result between two turns is not encoded). Segments are turns, not
`<tool_call>` blocks inside a turn: with `tokenizer32k_special.json` a call
block is ordinary BPE text, not one id the loss could find without a
tokenizer the model does not carry.
"""

from __future__ import annotations

from typing import cast

import torch
from torch import nn
from torch.nn import functional as F

__all__ = ["StepJepaHead"]

#: Latent slots per segment and dims per slot, fixed for the experiment so
#: the arms differ in `step_jepa_weight` alone.
K_SLOTS = 2
LATENT_DIM = 64
#: Std of the predictor output layer's random init (bias zero). Seeded by the
#: run seed: the trainer seeds torch before building the model, so a given
#: config always constructs the same head. 0.05 mirrors the synthetic arm.
PREDICTOR_INIT_STD = 0.05
#: InfoNCE temperature on cosine logits between flattened prediction/target.
CONTRAST_TEMPERATURE = 0.2


def _unit(z: torch.Tensor) -> torch.Tensor:
    """Zero-mean/unit-variance per slot vector: LayerNorm over the last dim, no affine."""
    return F.layer_norm(z, (z.shape[-1],))


def _vicreg(z_flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Variance hinge (target std 1) and off-diagonal covariance on `[N, D]`."""
    std = z_flat.std(dim=0)
    var = F.relu(1.0 - std).mean()
    centred = z_flat - z_flat.mean(dim=0)
    cov = (centred.T @ centred) / max(z_flat.shape[0] - 1, 1)
    off = cov - torch.diag(torch.diag(cov))
    return var, (off**2).sum() / z_flat.shape[1]


def _infonce(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """In-batch InfoNCE: each prediction's positive is its own target slot set.

    `pred`/`target` are `[N, K, latent]`; flattened and L2-normalised, logits
    are cosine/temperature against every target in the batch, labels are the
    diagonal. With one pair the single logit makes the loss exactly 0.
    """
    q = F.normalize(pred.float().reshape(pred.shape[0], -1), dim=-1)
    k = F.normalize(target.float().reshape(target.shape[0], -1), dim=-1)
    logits = q @ k.T / CONTRAST_TEMPERATURE
    return F.cross_entropy(logits, torch.arange(q.shape[0], device=q.device))


class StepJepaHead(nn.Module):
    """Segment encoder + next-segment predictor for the JEPA auxiliary loss."""

    def __init__(
        self,
        d_model: int,
        *,
        slots: int = K_SLOTS,
        latent_dim: int = LATENT_DIM,
        var_weight: float = 0.01,
        cov_weight: float = 0.02,
        contrast_weight: float = 0.0,
    ) -> None:
        super().__init__()
        self.slots = slots
        self.latent_dim = latent_dim
        self.var_weight = var_weight
        self.cov_weight = cov_weight
        self.contrast_weight = contrast_weight
        self.to_slots = nn.Linear(d_model, slots * latent_dim)
        self.slot_bias = nn.Parameter(torch.randn(slots, latent_dim) * 0.1)
        flat = slots * latent_dim
        self.predictor = nn.Sequential(
            nn.Linear(flat, 2 * flat), nn.GELU(), nn.Linear(2 * flat, flat)
        )
        #: `Sequential[-1]` types as `Module`; this layer is the predictor's `Linear` out.
        out_layer = cast(nn.Linear, self.predictor[-1])
        nn.init.normal_(out_layer.weight, std=PREDICTOR_INIT_STD)
        nn.init.zeros_(out_layer.bias)
        #: Batch std of the target slots at the last scored step; 0 until then.
        #: The collapse monitor: a JEPA arm whose latents sit at std ~0 has
        #: learned to predict a constant, whatever the MSE says.
        self.last_latent_std = 0.0
        #: Raw (unweighted) `(mse, var, cov, nce)` of the last scored step, or
        #: `None` until one scores. Journalled per step so the decomposition
        #: — and the anti-collapse share — is never a post-hoc guess.
        self.last_parts: tuple[float, float, float, float] | None = None

    def encode(self, pooled: torch.Tensor) -> torch.Tensor:
        """`[N, d_model]` segment means -> `[N, K, latent]` slots, unit per vector."""
        z = self.to_slots(pooled).view(-1, self.slots, self.latent_dim) + self.slot_bias
        return _unit(z)

    def predict(self, z: torch.Tensor) -> torch.Tensor:
        """Residual one-step prediction: `[N, K, latent]` -> same shape, unit per vector.

        The residual stream is kept (as in the synthetic arms); what changed in
        iteration C is the output layer's init — small random instead of zero,
        so step 0 no longer predicts "unchanged" exactly and every predictor
        layer receives gradient from the first step.
        """
        flat = z.reshape(z.shape[0], -1)
        return _unit(z + self.predictor(flat).view(z.shape))

    def segment_loss(
        self, hidden: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor | None, int]:
        """MSE + VICReg for next-turn prediction over `[batch, seq, d]` hidden.

        `mask [batch, seq]` is the SFT supervision mask: each maximal run of
        ones is one assistant turn. Returns `(None, 0)` when no row holds two
        turns, which is most single-turn windows and every replay row (its
        mask is all ones: one segment, no pair to predict).
        """
        prevs: list[torch.Tensor] = []
        targets: list[torch.Tensor] = []
        for row in range(hidden.shape[0]):
            spans = _runs(mask[row] > 0)
            if len(spans) < 2:
                continue
            pooled = torch.stack([hidden[row, start:stop].mean(dim=0) for start, stop in spans])
            z = self.encode(pooled)
            prevs.append(z[:-1])
            targets.append(z[1:])
        if not prevs:
            self.last_parts = None
            return None, 0
        prev = torch.cat(prevs)
        target = torch.cat(targets).detach()
        pred = self.predict(prev)
        mse = ((pred.float() - target.float()) ** 2).mean()
        flat_t = target.float().reshape(target.shape[0], -1)
        self.last_latent_std = (
            float(flat_t.std(dim=0).mean().detach()) if flat_t.shape[0] > 1 else 0.0
        )
        if pred.shape[0] > 1:
            var, cov = _vicreg(pred.float().reshape(pred.shape[0], -1))
        else:
            var = cov = pred.new_zeros(())
        nce = _infonce(pred, target)
        self.last_parts = (
            float(mse.detach()),
            float(var.detach()),
            float(cov.detach()),
            float(nce.detach()),
        )
        total = mse + self.var_weight * var + self.cov_weight * cov
        if self.contrast_weight > 0.0:
            total = total + self.contrast_weight * nce
        return total, int(pred.shape[0])


def _runs(mask_row: torch.Tensor) -> list[tuple[int, int]]:
    """`[start, stop)` runs of true in one row, as host ints."""
    flags = mask_row.detach()
    prev = torch.cat([flags.new_zeros(1), flags[:-1]])
    starts = torch.nonzero(flags & ~prev).flatten().tolist()
    following = torch.cat([flags[1:], flags.new_zeros(1)])
    stops = (torch.nonzero(flags & ~following).flatten() + 1).tolist()
    return [(int(start), int(stop)) for start, stop in zip(starts, stops, strict=True)]
