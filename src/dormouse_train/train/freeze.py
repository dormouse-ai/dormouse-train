"""Freeze all but a named slice of the model, so a format can be added without
overwriting the language.

The measured failure this answers: full supervision of a 400M base on 163k chat tokens
for three epochs moved the held-out BPB from 1.933 to 5.5 and produced a model that never
emitted its stop token. The corpus was not the problem; every weight was free to move.
A frozen base with a small trainable slice keeps the language and only learns the
dialect.
"""

from __future__ import annotations

import re

import torch

__all__ = ["PATTERNS", "apply", "trainable_parameters"]

#: Each pattern is a regular expression over `named_parameters()` names. The last block,
#: the final norm, and the output head are the smallest slice that can express a new
#: output format. The head is tied: `FactoredHead` holds no parameter of its own and the
#: dense path names the shared weight `embed.weight`, so a `head\.` pattern matches
#: nothing. The slice names the tie directly; a frozen table is a frozen head.
PATTERNS: dict[str, str] = {
    "all": ".*",
    "last_block": r"blocks\.\d+\.(mlp|attn)\.(down|up|gate|o_proj|q_proj|k_proj|v_proj|scale)",
    "norms": r"(^norm\.|\.norm[12]\.|head_norm|q_norm|k_norm)",
    "head": r"(^head\.|embed\.(a|b|weight)$)",
    #: `{last}` is replaced by the deepest block index the model actually has. Writing
    #: `blocks\.11\.` unconditionally silently matched nothing on any other depth, which
    #: is how a slice can look configured and freeze everything.
    "format": (
        r"(blocks\.{last}\..*|^(norm|norm_f)\.weight$|^head\.|^keystore\.|"
        r"^loop_gates\.|^step_jepa\.|^tape\.|embed\.(a|b|weight)$)"
    ),
    #: The same slice with the tied table left frozen. The table is the output head on
    #: this stack (`logits = (h @ b.T) @ a.T`), so moving it trains the pretraining
    #: distribution: the measured run at lr 5e-5 moved held-out loss 2.385 -> 22.547 in
    #: 60 steps. A zero-initialised `FormatHead` (named `head.*`) can still learn a new
    #: format here; `embed.a` and `embed.b` never match.
    "format_frozen": (
        r"(blocks\.{last}\..*|^(norm|norm_f)\.weight$|^head\.|^keystore\."
        r"|^loop_gates\.|^step_jepa\.|^tape\.)"
    ),
}


def apply(model: torch.nn.Module, name: str) -> tuple[int, int]:
    """Freeze every parameter that does not match `name`; return `(trainable, frozen)`."""
    pattern = PATTERNS.get(name)
    if pattern is None:
        raise ValueError(
            f"train.trainable={name!r} is not one of {sorted(PATTERNS)}: a name that "
            "matches nothing would silently freeze the whole model"
        )
    last = -1
    for param_name, _param in model.named_parameters():
        match = re.match(r"blocks\.(\d+)\.", param_name)
        if match:
            last = max(last, int(match.group(1)))
    if "{last}" in pattern:
        if last < 0:
            raise ValueError(
                f"train.trainable={name!r} needs a numbered block, and this model has none"
            )
        pattern = pattern.replace("{last}", str(last))
    regex = re.compile(pattern)
    trainable = frozen = 0
    for param_name, param in model.named_parameters():
        keep = bool(regex.search(param_name))
        param.requires_grad_(keep)
        if keep:
            trainable += param.numel()
        else:
            frozen += param.numel()
    if trainable == 0:
        raise ValueError(
            f"train.trainable={name!r} matched no parameter: the pattern is wrong for "
            "this model's names, and a run with nothing to train would learn nothing"
        )
    return trainable, frozen


def trainable_parameters(model: torch.nn.Module) -> list[torch.nn.Parameter]:
    """The parameters an optimizer should own; frozen ones must not take state."""
    return [p for p in model.parameters() if p.requires_grad]
