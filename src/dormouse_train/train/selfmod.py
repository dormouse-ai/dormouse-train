"""Structural self-modification: turn one shape into another, and prove it loads.

The loop is deliberately a fixed search space, not an invention machine. Every
proposal here is one of six hand-defined moves, and every move produces a config, a
state dict that the *new* config can load strictly, and a record of what changed.
The transform is pure: the caller keeps the parent state dict, so a rejected
proposal cannot touch the tree it started from.

WHY THE STRICT LOAD IS THE POINT. `add_block` shifts every block index, `swap`
replaces an attention family, and `width` changes one dimension of a dozen tensors.
A name or shape mistake here would surface as a model that trains but is not the
shape the checkpoint says. `make_candidate` builds the candidate model and loads the
transformed state with `strict=True` before returning, so an incorrect transform is
a build error rather than a silent run.
"""

from __future__ import annotations

import dataclasses
import hashlib
from dataclasses import dataclass
from typing import Any, cast

import torch
from dormouse_core.errors import LoudError
from torch import nn

from ..config import Config, expand_pattern
from ..model.model import DormouseModel

__all__ = [
    "Proposal",
    "Transform",
    "digest",
    "make_candidate",
    "measure_usage",
    "replay",
    "shape_of",
]

#: The only proposals the loop may try. A name outside this tuple is refused, so the
#: report can say the model searched this space and did not invent a mechanism.
KINDS: tuple[str, ...] = (
    "add_block",
    "remove_block",
    "passes",
    "spectral",
    "swap_attn",
    "width",
)

#: Width of one copied channel block. 64 tiles the 768-wide residual and keeps the
#: attention split unchanged: d_kv = 8 * 64 = 512 at both 768 and 832.
WIDTH_BLOCK = 64

#: What one move returns: the new config, the state it loads, and its JSON detail.
TransformParts = tuple[Config, dict[str, torch.Tensor], dict[str, Any]]


@dataclass(frozen=True)
class Proposal:
    """One move in the fixed space: a kind and the parameters that pin it down."""

    kind: str
    params: dict[str, Any]


@dataclass(frozen=True)
class Transform:
    """The candidate config and state, plus the JSON record a checkpoint carries."""

    config: Config
    state: dict[str, torch.Tensor]
    record: dict[str, Any]


def shape_of(config: Config) -> dict[str, Any]:
    """The fields a resume would have to rebuild exactly; kept next to the history."""
    model = config.model
    return {
        "layers": int(model.layers),
        "d_model": int(model.d_model),
        "n_heads": int(model.n_heads),
        "n_kv_heads": int(model.n_kv_heads),
        "head_dim": int(model.head_dim),
        "d_ffn": int(model.d_ffn),
        "loop_passes": int(model.loop_passes),
        "loop_spectral": float(model.loop_spectral),
        "loop_anchor": float(model.loop_anchor),
        "attn_pattern": list(expand_pattern(model.attn_pattern, model.layers)),
        "loop_factor": float(model.loop_factor),
    }


def digest(state: dict[str, torch.Tensor]) -> str:
    """A byte digest of every tensor, for the bit-identical revert check."""
    hasher = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name].detach().to("cpu").contiguous()
        hasher.update(name.encode("utf-8"))
        hasher.update(str(tuple(tensor.shape)).encode("ascii"))
        hasher.update(tensor.flatten().view(torch.uint8).numpy().tobytes())
    return hasher.hexdigest()


def _clone(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {name: value.detach().clone() for name, value in state.items()}


def _noise(tensor: torch.Tensor, seed: int, scale: float = 0.01) -> torch.Tensor:
    """Gaussian noise at `scale` of the tensor's own spread, deterministic by seed."""
    if not tensor.is_floating_point() or tensor.numel() == 0:
        return tensor
    generator = torch.Generator(device="cpu").manual_seed(seed)
    if tensor.numel() > 1:
        spread = float(tensor.detach().float().std())
    else:
        spread = float(tensor.detach().float().abs().mean())
    if not spread > 1e-8:
        spread = 1e-3
    draw = torch.randn(tensor.shape, generator=generator, dtype=torch.float32)
    return (tensor.float() + draw * (spread * scale)).to(tensor.dtype)


def _copy_block(
    state: dict[str, torch.Tensor],
    old_index: int,
    new_index: int,
    out: dict[str, torch.Tensor],
    *,
    seed: int | None,
) -> None:
    prefix = f"blocks.{old_index}."
    for name, value in state.items():
        if not name.startswith(prefix):
            continue
        suffix = name[len(prefix) :]
        moved = value.detach().clone()
        #: A ternary scale is a scalar over a code; perturbing it is a global gain,
        #: not the Net2Net copy's noise. The shadow weights carry the perturbation.
        if seed is not None and not suffix.endswith(".scale"):
            moved = _noise(moved, seed)
        out[f"blocks.{new_index}.{suffix}"] = moved


def _add_block(
    config: Config, state: dict[str, torch.Tensor], params: dict[str, Any], seed: int
) -> TransformParts:
    source = int(params["source"])
    insert = int(params.get("insert", source + 1))
    pattern = list(expand_pattern(config.model.attn_pattern, config.model.layers))
    if not 0 <= source < len(pattern) or not 0 <= insert <= len(pattern):
        raise LoudError(
            f"add_block source={source} insert={insert} outside {len(pattern)} blocks",
            "the proposal names a block the current stack does not have",
        )
    new_pattern = [*pattern[:insert], pattern[source], *pattern[insert:]]
    new_config = dataclasses.replace(
        config,
        model=dataclasses.replace(
            config.model,
            layers=config.model.layers + 1,
            attn_pattern=tuple(new_pattern),
        ),
    )
    new_state: dict[str, torch.Tensor] = {}
    for name, value in state.items():
        if not name.startswith("blocks."):
            new_state[name] = value.detach().clone()
    for old in range(config.model.layers):
        target = old + 1 if old >= insert else old
        _copy_block(state, old, target, new_state, seed=None)
    _copy_block(state, source, insert, new_state, seed=seed)
    return new_config, new_state, {"source": source, "insert": insert}


def _remove_block(
    config: Config, state: dict[str, torch.Tensor], params: dict[str, Any]
) -> TransformParts:
    remove = int(params["block"])
    pattern = list(expand_pattern(config.model.attn_pattern, config.model.layers))
    if not 0 <= remove < len(pattern):
        raise LoudError(
            f"remove_block block={remove} outside {len(pattern)} blocks",
            "the proposal names a block the current stack does not have",
        )
    if len(pattern) < 2:
        raise LoudError(
            "remove_block would leave an empty stack",
            "the loop needs at least one block; refuse this proposal",
        )
    new_pattern = pattern[:remove] + pattern[remove + 1 :]
    new_config = dataclasses.replace(
        config,
        model=dataclasses.replace(
            config.model,
            layers=config.model.layers - 1,
            attn_pattern=tuple(new_pattern),
        ),
    )
    new_state: dict[str, torch.Tensor] = {}
    for name, value in state.items():
        if not name.startswith("blocks."):
            new_state[name] = value.detach().clone()
            continue
        index = int(name.split(".")[1])
        if index == remove:
            continue
        target = index if index < remove else index - 1
        suffix = name.split(".", 2)[2]
        new_state[f"blocks.{target}.{suffix}"] = value.detach().clone()
    return new_config, new_state, {"block": remove}


def _gate_count(state: dict[str, torch.Tensor]) -> int:
    return len({name.split(".")[2] for name in state if name.startswith("loop_gates.gates.")})


def _passes(
    config: Config, state: dict[str, torch.Tensor], params: dict[str, Any], seed: int
) -> TransformParts:
    delta = int(params["delta"])
    new_passes = config.model.loop_passes + delta
    if new_passes < 1:
        raise LoudError(
            f"passes delta={delta} would leave loop_passes={new_passes}",
            "a stack needs at least one pass",
        )
    new_config = dataclasses.replace(
        config,
        model=dataclasses.replace(config.model, loop_passes=new_passes),
    )
    torch.manual_seed(seed)
    fresh = DormouseModel(new_config.model).state_dict()
    new_state = {name: value.detach().clone() for name, value in fresh.items()}
    old_gates = _gate_count(state)
    for name, value in state.items():
        if name.startswith("loop_gates.gates."):
            continue
        if name in new_state and new_state[name].shape == value.shape:
            new_state[name] = value.detach().clone()
    #: Keep every gate the old model had. A new extra pass starts as a copy of the
    #: last one plus noise, so growth begins from the learned depth behaviour rather
    #: than a neutral zero (which would be a silent full write at exposure 2.2).
    for index in range(min(old_gates, new_passes - 1)):
        for suffix in ("weight", "bias"):
            name = f"loop_gates.gates.{index}.{suffix}"
            if name in state:
                new_state[name] = state[name].detach().clone()
    for index in range(old_gates, new_passes - 1):
        for suffix in ("weight", "bias"):
            source = f"loop_gates.gates.{old_gates - 1}.{suffix}"
            target = f"loop_gates.gates.{index}.{suffix}"
            if source in state:
                new_state[target] = _noise(state[source].detach().clone(), seed + index)
    return (
        new_config,
        new_state,
        {"delta": delta, "from": config.model.loop_passes, "to": new_passes},
    )


def _spectral(
    config: Config, state: dict[str, torch.Tensor], params: dict[str, Any]
) -> TransformParts:
    target = float(params["target"])
    if not 0.0 <= target <= 1.0:
        raise LoudError(
            f"spectral target={target} outside [0, 1]",
            "the cap is a spectral radius; above one it does not contract",
        )
    new_config = dataclasses.replace(
        config,
        model=dataclasses.replace(config.model, loop_spectral=target),
    )
    return new_config, _clone(state), {"from": config.model.loop_spectral, "to": target}


def _swap_attn(
    config: Config, state: dict[str, torch.Tensor], params: dict[str, Any], seed: int
) -> TransformParts:
    index = int(params["block"])
    pattern = list(expand_pattern(config.model.attn_pattern, config.model.layers))
    if not 0 <= index < len(pattern):
        raise LoudError(
            f"swap_attn block={index} outside {len(pattern)} blocks",
            "the proposal names a block the current stack does not have",
        )
    old_kind = pattern[index]
    new_kind = "gqa" if old_kind == "kda" else "kda"
    pattern[index] = new_kind
    new_config = dataclasses.replace(
        config,
        model=dataclasses.replace(config.model, attn_pattern=tuple(pattern)),
    )
    torch.manual_seed(seed)
    fresh = DormouseModel(new_config.model).state_dict()
    new_state = {name: value.detach().clone() for name, value in fresh.items()}
    prefix = f"blocks.{index}.attn."
    for name, value in state.items():
        if name.startswith(prefix):
            continue
        if name in new_state and new_state[name].shape == value.shape:
            new_state[name] = value.detach().clone()
    reset = sum(value.numel() for name, value in new_state.items() if name.startswith(prefix))
    return (
        new_config,
        new_state,
        {"block": index, "from": old_kind, "to": new_kind, "reset_params": reset},
    )


def _residual_dims(name: str, shape: tuple[int, ...], old: int) -> tuple[int, ...]:
    """Which dimensions of this tensor are the residual width, by construction.

    A shape-only rule would be wrong: KDA's packed conv is `d_kv + 2*d_kv_kv`, which
    happens to equal 768 at the anchor shape while being unrelated to `d_model`.
    These names are the tensors whose dimension really is the residual stream.
    """
    if name in ("norm.weight",) or name.endswith((".norm1.weight", ".norm2.weight")):
        return (0,) if shape and shape[0] == old else ()
    if name in ("embed.weight", "head.weight"):
        return (1,) if len(shape) == 2 and shape[1] == old else ()
    if name.startswith("embed.b"):
        return (1,) if len(shape) == 2 and shape[1] == old else ()
    if name.startswith("experts.router"):
        return (1,) if len(shape) == 2 and shape[1] == old else ()
    if name.startswith("experts.up"):
        return (2,) if len(shape) == 3 and shape[2] == old else ()
    if name.startswith("experts.down"):
        return (1,) if len(shape) == 3 and shape[1] == old else ()
    if name.startswith("loop_gates.gates."):
        return (1,) if len(shape) == 2 and shape[1] == old else ()
    if name.endswith(("mlp.gate.u", "mlp.up.u")):
        return (0,) if len(shape) == 2 and shape[0] == old else ()
    if name.endswith("mlp.down.v"):
        return (1,) if len(shape) == 2 and shape[1] == old else ()
    if name.endswith(("mlp.gate.weight", "mlp.up.weight")):
        return (1,) if len(shape) == 2 and shape[1] == old else ()
    if name.endswith("mlp.down.weight"):
        return (0,) if len(shape) == 2 and shape[0] == old else ()
    if name.endswith(("attn.q_lat.weight", "attn.kv_lat.weight", "attn.a_down.weight")):
        return (1,) if len(shape) == 2 and shape[1] == old else ()
    if name.endswith(("attn.beta.weight", "attn.gate.weight")):
        return (1,) if len(shape) == 2 and shape[1] == old else ()
    if name.endswith(("attn.proj.weight", "attn.o_proj.weight")):
        return (0,) if len(shape) == 2 and shape[0] == old else ()
    if name.endswith(("attn.q_proj.weight", "attn.k_proj.weight", "attn.v_proj.weight")):
        return (1,) if len(shape) == 2 and shape[1] == old else ()
    return ()


def _expand(tensor: torch.Tensor, dim: int, block: int, seed: int) -> torch.Tensor:
    old = int(tensor.shape[dim])
    tail = tensor.narrow(dim, old - block, block).detach().clone()
    if tail.is_floating_point():
        tail = _noise(tail, seed)
    return torch.cat((tensor, tail), dim=dim)


def _width(
    config: Config, state: dict[str, torch.Tensor], params: dict[str, Any], seed: int
) -> TransformParts:
    block = int(params.get("block", WIDTH_BLOCK))
    if block <= 0:
        raise LoudError(
            f"width block={block} is not a positive channel count",
            "a width copy adds at least one channel",
        )
    if config.model.c_lat == 0 and config.model.n_heads != config.model.n_kv_heads:
        raise LoudError(
            "width copy is ambiguous when c_lat=0 and the KDA bottleneck follows d_model",
            "the latent width would grow with the residual, which is not a channel copy; "
            "set c_lat>0 or leave the width move out",
        )
    new_width = config.model.d_model + block
    new_config = dataclasses.replace(
        config,
        model=dataclasses.replace(config.model, d_model=new_width),
    )
    torch.manual_seed(seed)
    fresh = DormouseModel(new_config.model).state_dict()
    new_state: dict[str, torch.Tensor] = {}
    for name, value in state.items():
        if name not in fresh:
            raise LoudError(
                f"width transform has no target tensor {name}",
                "the candidate model did not build the tensor the checkpoint holds",
            )
        target = fresh[name]
        dims = _residual_dims(name, tuple(value.shape), config.model.d_model)
        if not dims:
            if target.shape != value.shape:
                raise LoudError(
                    f"width transform left {name} at {tuple(value.shape)}, "
                    f"the candidate builds {tuple(target.shape)}",
                    "a residual-width tensor is missing from `_residual_dims`",
                )
            new_state[name] = value.detach().clone()
            continue
        expanded = value.detach().clone()
        for dim in dims:
            expanded = _expand(expanded, dim, block, seed)
        if expanded.shape != target.shape:
            raise LoudError(
                f"width transform made {name} {tuple(expanded.shape)}, "
                f"the candidate builds {tuple(target.shape)}",
                "the residual dimension rule and the model disagree",
            )
        new_state[name] = expanded
    return new_config, new_state, {"from": config.model.d_model, "to": new_width, "block": block}


def make_candidate(
    config: Config,
    state: dict[str, torch.Tensor],
    proposal: Proposal,
    *,
    seed: int,
) -> Transform:
    """Apply one allowed proposal and refuse it if the new config cannot load it."""
    if proposal.kind not in KINDS:
        raise LoudError(
            f"proposal kind={proposal.kind!r} is outside the allowed set",
            f"the loop may only search: {', '.join(KINDS)}",
        )
    params = proposal.params
    if proposal.kind == "add_block":
        new_config, new_state, detail = _add_block(config, state, params, seed)
    elif proposal.kind == "remove_block":
        new_config, new_state, detail = _remove_block(config, state, params)
    elif proposal.kind == "passes":
        new_config, new_state, detail = _passes(config, state, params, seed)
    elif proposal.kind == "spectral":
        new_config, new_state, detail = _spectral(config, state, params)
    elif proposal.kind == "swap_attn":
        new_config, new_state, detail = _swap_attn(config, state, params, seed)
    else:
        new_config, new_state, detail = _width(config, state, params, seed)

    torch.manual_seed(seed)
    check = DormouseModel(new_config.model)
    try:
        check.load_state_dict(new_state, strict=True)
    except RuntimeError as error:
        raise LoudError(
            f"structural proposal {proposal.kind} does not rebuild as a model: {error}",
            "the transform and the config disagree; the candidate was not run",
        ) from error
    record = {
        "kind": proposal.kind,
        "params": detail,
        "seed": seed,
        "shape": shape_of(new_config),
        "params_total": sum(parameter.numel() for parameter in check.parameters()),
    }
    return Transform(config=new_config, state=new_state, record=record)


def replay(
    config: Config,
    state: dict[str, torch.Tensor],
    operations: list[dict[str, Any]],
) -> Transform:
    """Re-apply accepted moves to the base checkpoint, for an equal-FLOP control."""
    current = config
    current_state = _clone(state)
    records: list[dict[str, Any]] = []
    for operation in operations:
        transform = make_candidate(
            current,
            current_state,
            Proposal(kind=str(operation["kind"]), params=dict(operation["params"])),
            seed=int(operation["seed"]),
        )
        current = transform.config
        current_state = transform.state
        records.append(transform.record)
    return Transform(
        config=current,
        state=current_state,
        record={"kind": "replay", "operations": records, "shape": shape_of(current)},
    )


def measure_usage(
    model: DormouseModel,
    x: torch.Tensor,
    y: torch.Tensor,
) -> dict[str, Any]:
    """Measure each block's write share and each pass gate's mean, on one batch.

    A block's usage is `rms(mlp output) / rms(mlp input)` averaged over tokens: how
    much of the state it rewrites. The gate mean is the unclamped sigmoid the pass
    would apply, so a closing gate is visible even though `forward` floors it.
    """
    shares: list[list[float]] = [[] for _ in model.blocks]
    gate_values: list[float] = []
    handles: list[Any] = []
    exposure = float(model.loop_gates.exposure) if model.loop_gates is not None else 0.0

    def block_hook(index: int, _module: nn.Module, inputs: tuple[Any, ...], output: Any) -> None:
        source = inputs[0].detach().float()
        written = output.detach().float()
        denominator = source.pow(2).mean().sqrt()
        shares[index].append(float(written.pow(2).mean().sqrt() / (denominator + 1e-12)))

    def gate_hook(_module: nn.Module, _inputs: tuple[Any, ...], output: Any) -> None:
        gate_values.append(float(torch.sigmoid(output.detach().float() + exposure).mean()))

    for index, block in enumerate(model.blocks):
        mlp = cast(nn.Module, block.mlp)
        handles.append(mlp.register_forward_hook(lambda *args, i=index: block_hook(i, *args)))
    if model.loop_gates is not None:
        for gate in model.loop_gates.gates:
            handles.append(gate.register_forward_hook(gate_hook))
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            model.loss(x, y)
    finally:
        for handle in handles:
            handle.remove()
        model.train(was_training)
    return {
        "block_write_share": [sum(values) / max(1, len(values)) for values in shares],
        "gate_mean": gate_values,
    }
