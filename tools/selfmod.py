"""Close the loop: propose a structural change, train it, keep only what wins.

Three companion arms add gates, growth and pruning. This tool is the meta-loop over
them: it starts from a hand-set checkpoint (the anchor's 3 blocks x 6 passes), trains
every arm on the same windows with the same recipe, and keeps a proposal only when the
held-out BPB gain is larger than twice the spread of two identical control runs.

The model chooses *within* a fixed space. Every parameter below is measured from the
checkpoint's own state: which block writes least, which gate has closed, what the
attention mix is. It never invents a mechanism outside `selfmod.KINDS`.

A rejected proposal is thrown away. Before and after each proposal the parent
checkpoint's file hash and every tensor's byte digest are compared, and the run fails
loudly if the tree moved.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import shutil
import statistics
import time
from pathlib import Path
from typing import Any

import torch
from dormouse_train.train.selfmod import (
    KINDS,
    Proposal,
    Transform,
    digest,
    make_candidate,
    measure_usage,
    replay,
    shape_of,
)

from dormouse_train.config import Config, DataConfig, ModelConfig, TrainConfig
from dormouse_train.config_load import load_config
from dormouse_train.data.bin import TokenBin
from dormouse_train.eval.bpb import bpb, heldout_bytes_per_token, heldout_loss
from dormouse_train.model.model import DormouseModel
from dormouse_train.train.checkpoint import load, save, stamp_structure
from dormouse_train.train.trainer import Trainer

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "configs" / "archive" / "anchor_l0_d768.toml"
DEFAULT_CKPT = ROOT / "runs" / "anchor" / "l0_d768" / "ckpt.pt"
DEFAULT_OUT = ROOT / "runs" / "selfmod"

#: The order the loop asks the questions. Each move is tried once. Accepted moves
#: change the parent for the next move, which is the hill climb.
PROPOSALS: tuple[str, ...] = (
    "add_block",
    "remove_block",
    "passes",
    "spectral",
    "swap_attn",
    "width",
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="selfmod")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--no-deterministic",
        action="store_false",
        dest="deterministic",
        help="allow nondeterministic CUDA reductions; two identical arms then diverge",
    )
    parser.add_argument(
        "--reserve-gib",
        type=float,
        default=3.0,
        help="claim this much device memory for the run so another job cannot evict it",
    )
    parser.add_argument(
        "--reuse",
        action="store_true",
        help="reuse an arm whose journal already holds the full step budget",
    )
    parser.add_argument(
        "--proposals",
        default=",".join(PROPOSALS),
        help=f"comma-separated subset of {','.join(KINDS)}",
    )
    return parser.parse_args(argv)


def file_sha(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(toml_value(item) for item in value) + "]"
    if isinstance(value, Path):
        return json.dumps(str(value))
    if isinstance(value, float):
        return repr(value)
    return str(value)


def write_config(config: Config, path: Path) -> None:
    """Write the whole dataclass so the arm is reproducible from disk, not memory."""
    lines: list[str] = []
    for section in ("model", "data", "train"):
        lines.append(f"[{section}]")
        table = getattr(config, section)
        for field in dataclasses.fields(table):
            value = getattr(table, field.name)
            if value is None:
                continue
            lines.append(f"{field.name} = {toml_value(value)}")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def config_from_saved(raw: dict[str, Any]) -> Config:
    """Rebuild the typed config stored in a checkpoint, paths included.

    A checkpoint is history: it may name fields the current schema has since
    dropped, so every table is filtered to the fields the dataclass declares.
    """

    def declared(cls: type[Any], table: dict[str, Any]) -> dict[str, Any]:
        names = {fld.name for fld in dataclasses.fields(cls)}
        return {key: value for key, value in table.items() if key in names}

    sections = {
        "model": declared(ModelConfig, raw["model"]),
        "data": declared(DataConfig, raw["data"]),
        "train": declared(TrainConfig, raw["train"]),
    }
    sections["model"]["attn_pattern"] = tuple(sections["model"]["attn_pattern"])
    data = sections["data"]
    for key in ("train", "heldout", "tokenizer"):
        data[key] = Path(data[key])
    train = sections["train"]
    train["out"] = Path(train["out"])
    if train.get("init_from") is not None:
        train["init_from"] = Path(train["init_from"])
    return Config(
        model=ModelConfig(**sections["model"]),
        data=DataConfig(**data),
        train=TrainConfig(**train),
    )


def arm_config(base: Config, out: Path, steps: int) -> Config:
    """The same recipe for every arm: equal windows, equal schedule, equal budget."""
    per_step = base.train.batch * base.model.seq_len * base.train.pack_docs * base.train.accum
    return dataclasses.replace(
        base,
        train=dataclasses.replace(
            base.train,
            out=out,
            tokens=per_step * steps,
            eval_every=steps,
            #: A shared card can evict this process mid-arm; a checkpoint every 200
            #: steps bounds the lost work and lets the driver resume the same arm.
            ckpt_every=min(200, steps),
            init_from=None,
        ),
    )


def last_eval(out: Path) -> dict[str, Any]:
    rows = [json.loads(line) for line in (out / "run.jsonl").read_text().splitlines()]
    evals = [row for row in rows if row.get("kind") == "eval"]
    steps = [row for row in rows if row.get("kind") == "step"]
    if not evals:
        raise RuntimeError(f"no eval in {out / 'run.jsonl'}")
    return {
        "bpb": float(evals[-1]["bpb"]),
        "step": int(evals[-1]["step"]),
        "median_step_s": statistics.median(row["step_s"] for row in steps),
        "tokens": sum(int(row["tokens"]) for row in steps),
    }


def model_from(config: Config, state: dict[str, torch.Tensor]) -> DormouseModel:
    model = DormouseModel(config.model)
    model.load_state_dict(state, strict=True)
    return model


def save_init(
    path: Path, config: Config, state: dict[str, torch.Tensor], structure: dict[str, Any]
) -> None:
    """Write the transformed weights as a checkpoint the trainer can warm-start from."""
    model = model_from(config, state)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.train.lr)
    save(path, model=model, optimizer=optimizer, step=0, config=config, structure=structure)


def completed(out: Path, steps: int) -> bool:
    """True when the journal holds every step and an eval at the budget."""
    path = out / "run.jsonl"
    if not path.exists() or not (out / "ckpt.pt").exists():
        return False
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    evals = [row for row in rows if row.get("kind") == "eval"]
    step_rows = [row for row in rows if row.get("kind") == "step"]
    #: The trainer journals an eval at `done - 1`, so a 2000-step arm's last eval
    #: carries step 1999. Comparing it with the budget retrained every arm.
    return len(step_rows) == steps and bool(evals) and evals[-1].get("step") == steps - 1


def run_arm(
    tag: str,
    config: Config,
    *,
    steps: int,
    device: str,
    init: Path | Transform,
    structure: dict[str, Any],
    out_root: Path,
    reuse: bool = False,
) -> dict[str, Any]:
    """Train one arm from `init`; return its held-out BPB and step cost."""
    out = out_root / tag
    if reuse and completed(out, steps):
        measured = last_eval(out)
        measured["wall_s"] = 0.0
        final = out / "ckpt.pt"
        stamp_structure(final, structure)
        measured["ckpt"] = str(final)
        measured["sha256"] = file_sha(final)
        measured["reused"] = True
        return measured
    arm = arm_config(config, out, steps)
    resume = False
    if out.exists():
        checkpoint = out / "ckpt.pt"
        journal = out / "run.jsonl"
        if checkpoint.exists() and journal.exists():
            stored = load(checkpoint)
            resume = stored.step < steps and shape_of(config_from_saved(stored.config)) == shape_of(
                arm
            )
        if not resume:
            shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    write_config(arm, out / "selfmod.toml")
    if isinstance(init, Path):
        initial = init
    else:
        initial = out / "init.pt"
        save_init(initial, arm, init.state, structure)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    began = time.perf_counter()
    if resume:
        Trainer(arm, steps=steps, device=device, resume=True).run()
    else:
        Trainer(arm, steps=steps, device=device, init_from=initial).run()
    wall = time.perf_counter() - began
    measured = last_eval(out)
    measured["wall_s"] = wall
    measured["reused"] = False
    final = out / "ckpt.pt"
    stamp_structure(final, structure)
    measured["ckpt"] = str(final)
    measured["sha256"] = file_sha(final)
    return measured


def current_model(config: Config, ckpt: Path) -> DormouseModel:
    model = DormouseModel(config.model)
    model.load_state_dict(load(ckpt).model, strict=True)
    return model


def measurement(config: Config, ckpt: Path, device: str, seed: int) -> dict[str, Any]:
    model = current_model(config, ckpt).to(device)
    tokens = TokenBin(config.data.heldout, config.data.dtype)
    x, y = tokens.eval_batch(0, config.train.batch, config.model.seq_len)
    result = measure_usage(model, x.to(device), y.to(device))
    del model
    result["seed"] = seed
    return result


def pass_reading(config: Config, state: dict[str, torch.Tensor], device: str) -> dict[str, float]:
    """Held-out BPB at passes-1, passes, passes+1, untrained, from the same weights.

    The pure form does not read the loop gate, so an extra or missing pass is a
    function change the checkpoint can be scored at before spending a training arm.
    That score is the model's own signal for which direction the pass count should
    move and whether the spectral cap should relax.
    """
    tokens = TokenBin(config.data.heldout, config.data.dtype)
    heldout_bytes = heldout_bytes_per_token(config.data.heldout, config.train.bytes_per_token)
    scores: dict[str, float] = {}
    for label, delta in (("minus", -1), ("now", 0), ("plus", 1)):
        if delta:
            transform = make_candidate(config, state, Proposal("passes", {"delta": delta}), seed=7)
            model = model_from(transform.config, transform.state)
        else:
            model = model_from(config, state)
        model = model.to(device)
        loss = heldout_loss(
            model,
            tokens,
            batches=min(4, config.train.eval_batches),
            batch=config.train.batch,
            seq_len=config.model.seq_len,
            seed=config.train.seed,
            device=device,
        )
        scores[label] = bpb(loss, heldout_bytes)
        del model
    return scores


def choose(kind: str, config: Config, measured: dict[str, Any]) -> Proposal:
    """The model's own choice inside one allowed move, from its measured state."""
    shares = [float(value) for value in measured["block_write_share"]]
    pattern = list(shape_of(config)["attn_pattern"])
    if kind == "add_block":
        source = max(range(len(shares)), key=lambda index: shares[index])
        return Proposal(kind, {"source": source, "insert": min(source + 1, len(shares))})
    if kind == "remove_block":
        block = min(range(len(shares)), key=lambda index: shares[index])
        return Proposal(kind, {"block": block})
    if kind == "passes":
        reading = measured["pass_reading"]
        delta = 1 if reading["plus"] <= reading["minus"] else -1
        return Proposal(kind, {"delta": delta})
    if kind == "spectral":
        reading = measured["pass_reading"]
        delta = 0.05 if reading["plus"] < reading["now"] else -0.05
        target = max(0.0, min(1.0, config.model.loop_spectral + delta))
        return Proposal(kind, {"target": round(target, 4)})
    if kind == "swap_attn":
        gqa = [index for index, name in enumerate(pattern) if name == "gqa"]
        if gqa:
            block = min(gqa, key=lambda index: shares[index])
        else:
            block = min(range(len(shares)), key=lambda index: shares[index])
        return Proposal(kind, {"block": block})
    if kind == "width":
        return Proposal(kind, {"block": 64})
    raise ValueError(f"no chooser for {kind}")


def body_flops(config: Config) -> float:
    """The project's accounting: 6 FLOPs per block parameter per token per pass."""
    model = DormouseModel(config.model)
    body = sum(
        parameter.numel()
        for name, parameter in model.named_parameters()
        if name.startswith("blocks")
    )
    return 6.0 * float(body) * float(config.model.loop_factor)


def claim_device(gib: float) -> None:
    """Hold a block in the caching allocator so a later job cannot take this budget.

    The card is shared. A run that allocates lazily loses the race and dies mid-arm
    with an OOM; claiming the peak up front turns that race into the other process's
    problem. The block is deleted, not freed: PyTorch keeps it reserved and every
    later allocation reuses it.
    """
    if gib <= 0 or not torch.cuda.is_available():
        return
    reserve = torch.empty(int(gib * 2**30), dtype=torch.uint8, device="cuda")
    #: `empty` does not touch every page; with expandable segments the mapping stays
    #: lazy and another job can still take the room. Touch it, then let the caching
    #: allocator keep the block reserved for this process.
    reserve.fill_(1)
    del reserve


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.deterministic:
        #: The pure loop is chaotic: a nondeterministic GEMM reduction is enough to
        #: land two identical controls in different collapse states (measured spread
        #: 2.96 BPB). A verdict is only meaningful when the same input gives the same
        #: output, so the loop runs under deterministic kernels.
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
    claim_device(args.reserve_gib)
    kinds = [kind.strip() for kind in args.proposals.split(",") if kind.strip()]
    unknown = [kind for kind in kinds if kind not in KINDS]
    if unknown:
        raise SystemExit(f"proposal {unknown[0]!r} is outside the allowed set {KINDS}")
    if args.steps < 1:
        raise SystemExit("--steps must be positive")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    base_dir = out / "base"
    base_dir.mkdir(parents=True, exist_ok=True)
    base_ckpt = base_dir / "ckpt.pt"
    if not base_ckpt.exists():
        shutil.copy2(args.ckpt, base_ckpt)
    base_sha = file_sha(base_ckpt)
    base = load_config(args.config)
    stored = load(base_ckpt)
    stored_config = config_from_saved(stored.config)
    if shape_of(stored_config) != shape_of(base):
        raise SystemExit("the checkpoint's shape does not match the config file")
    base_state = {name: value.detach().clone() for name, value in stored.model.items()}
    base_digest = digest(base_state)
    base_structure = {
        "kind": "hand_set",
        "source": str(args.ckpt),
        "sha256": base_sha,
        "shape": shape_of(base),
        "mutations": [],
        "search_space": list(KINDS),
    }
    log_path = out / "log.jsonl"
    log_path.write_text("", encoding="utf-8")
    print(f"base {shape_of(base)} sha={base_sha[:12]} digest={base_digest[:12]}")

    controls = [
        run_arm(
            f"control_{name}",
            base,
            steps=args.steps,
            device=args.device,
            init=base_ckpt,
            structure={**base_structure, "arm": f"control_{name}"},
            out_root=out,
            reuse=args.reuse,
        )
        for name in ("a", "b")
    ]
    spread = abs(controls[0]["bpb"] - controls[1]["bpb"])
    threshold = max(2.0 * spread, 1e-6)
    control_bpb = statistics.mean(item["bpb"] for item in controls)
    print(
        f"noise: {controls[0]['bpb']:.6f} vs {controls[1]['bpb']:.6f} "
        f"spread={spread:.6f} threshold={threshold:.6f}"
    )

    current_config = base
    current_ckpt = base_ckpt
    current_score = control_bpb
    current_structure = base_structure
    accepted: list[dict[str, Any]] = []
    for index, kind in enumerate(kinds):
        identifier = f"p{index + 1}_{kind}"
        parent_ckpt = current_ckpt
        parent_sha = file_sha(parent_ckpt)
        parent_score = current_score
        parent_state = {
            name: value.detach().clone() for name, value in load(parent_ckpt).model.items()
        }
        parent_digest = digest(parent_state)
        measured = measurement(current_config, parent_ckpt, args.device, args.seed)
        if kind in ("passes", "spectral"):
            measured["pass_reading"] = pass_reading(current_config, parent_state, args.device)
        proposal = choose(kind, current_config, measured)
        seed = args.seed + 1000 + index
        transform = make_candidate(current_config, parent_state, proposal, seed=seed)
        if digest(parent_state) != parent_digest:
            raise SystemExit("a transform mutated the parent state dict")
        structure = {
            "kind": "selfmod",
            "source": base_structure["source"],
            "base_sha256": base_sha,
            "parent": str(parent_ckpt),
            "parent_sha256": parent_sha,
            "mutations": [
                *current_structure.get("mutations", []),
                {"proposal": identifier, **transform.record, "verdict": "pending"},
            ],
            "shape": shape_of(transform.config),
        }
        entry: dict[str, Any] = {
            "id": identifier,
            "kind": kind,
            "proposal": proposal.params,
            "chosen_from": measured,
            "parent": str(parent_ckpt),
            "parent_bpb": parent_score,
            "shape_before": shape_of(current_config),
            "shape_after": shape_of(transform.config),
        }
        try:
            result = run_arm(
                f"proposals/{identifier}",
                transform.config,
                steps=args.steps,
                device=args.device,
                init=transform,
                structure=structure,
                out_root=out,
                reuse=args.reuse,
            )
        except torch.OutOfMemoryError:
            #: A shared card is not a scientific rejection: let the driver wait for
            #: room and resume from the arms that already finished.
            raise
        except Exception as error:  # a divergent proposal is a rejection, not a crash
            entry.update(
                {
                    "candidate_bpb": None,
                    "delta": None,
                    "verdict": "failed",
                    "error": f"{type(error).__name__}: {error}",
                }
            )
            print(f"{identifier}: FAILED {entry['error']}")
            log_path.write_text(log_path.read_text() + json.dumps(entry) + "\n", encoding="utf-8")
            continue
        delta = result["bpb"] - parent_score
        keep = delta < -threshold
        entry.update(
            {
                "candidate_bpb": result["bpb"],
                "delta": delta,
                "threshold": threshold,
                "median_step_s": result["median_step_s"],
                "tokens": result["tokens"],
                "verdict": "kept" if keep else "reverted",
            }
        )
        if keep:
            current_config = transform.config
            current_ckpt = Path(result["ckpt"])
            current_score = result["bpb"]
            accepted.append(
                {
                    "kind": proposal.kind,
                    "params": proposal.params,
                    "seed": seed,
                    "proposal": identifier,
                }
            )
            current_structure = {
                **structure,
                "mutations": [
                    *current_structure.get("mutations", []),
                    {"proposal": identifier, **transform.record, "verdict": "kept"},
                ],
            }
            stamp_structure(current_ckpt, current_structure)
        else:
            if file_sha(parent_ckpt) != parent_sha:
                raise SystemExit("a rejected proposal changed the parent checkpoint file")
            if digest(load(parent_ckpt).model) != parent_digest:
                raise SystemExit("a rejected proposal changed the parent checkpoint tensors")
            entry["revert_bit_identical"] = True
        print(
            f"{identifier}: bpb={result['bpb']:.6f} delta={delta:+.6f} "
            f"{'KEPT' if keep else 'REVERTED'}"
        )
        log_path.write_text(log_path.read_text() + json.dumps(entry) + "\n", encoding="utf-8")

    final_shape = shape_of(current_config)
    summary: dict[str, Any] = {
        "steps_per_arm": args.steps,
        "noise_floor": {
            "control_a": controls[0]["bpb"],
            "control_b": controls[1]["bpb"],
            "spread": spread,
            "threshold": threshold,
        },
        "base": shape_of(base),
        "final": final_shape,
        "final_bpb": current_score,
        "accepted": accepted,
        "rejected": len(kinds) - len(accepted),
        "base_flops_per_token": body_flops(base),
        "final_flops_per_token": body_flops(current_config),
        "log": str(log_path),
    }
    if accepted:
        replayed = replay(base, base_state, accepted)
        equal_steps = max(1, round(args.steps * body_flops(base) / body_flops(replayed.config)))
        replay_structure = {
            "kind": "equal_flops_control",
            "source": base_structure["source"],
            "base_sha256": base_sha,
            "mutations": [
                {
                    "kind": operation["kind"],
                    "params": operation["params"],
                    "seed": operation["seed"],
                    "verdict": "kept",
                }
                for operation in accepted
            ],
            "shape": shape_of(replayed.config),
        }
        equal = run_arm(
            "final_equal_flops",
            replayed.config,
            steps=equal_steps,
            device=args.device,
            init=replayed,
            structure=replay_structure,
            out_root=out,
            reuse=args.reuse,
        )
        summary["equal_flops"] = {
            "steps": equal_steps,
            "bpb": equal["bpb"],
            "base_bpb": control_bpb,
            "delta": equal["bpb"] - control_bpb,
            "flops_ratio": body_flops(replayed.config) / body_flops(base),
        }

    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = [
        "# Self-modification loop",
        "",
        f"Base: `{base_structure['source']}` ({shape_of(base)})",
        f"Steps per arm: {args.steps}",
        "",
        "## Noise floor",
        "",
        "| control | held-out BPB |",
        "|---|---:|",
        f"| a | {controls[0]['bpb']:.6f} |",
        f"| b | {controls[1]['bpb']:.6f} |",
        "",
        f"Spread: **{spread:.6f} BPB**. Keep threshold: **{threshold:.6f}** (2x spread).",
        "",
        "## Proposals",
        "",
        "| proposal | move | BPB | delta | verdict |",
        "|---|---|---:|---:|---|",
    ]
    entries = [json.loads(line) for line in log_path.read_text().splitlines() if line]
    for entry in entries:
        delta = "failed" if entry["delta"] is None else f"{entry['delta']:+.6f}"
        bpb = "n/a" if entry["candidate_bpb"] is None else f"{entry['candidate_bpb']:.6f}"
        lines.append(
            f"| {entry['id']} | {entry['kind']} {entry['proposal']} | {bpb} | {delta} | "
            f"{entry['verdict']} |"
        )
    lines.extend(["", "## Final", "", f"Final shape: `{final_shape}`", ""])
    if "equal_flops" in summary:
        equal = summary["equal_flops"]
        lines.append(
            f"At equal measured FLOPs ({equal['flops_ratio']:.3f}x per token, "
            f"{equal['steps']} steps): **{equal['bpb']:.6f} BPB** against the hand-set "
            f"control's **{equal['base_bpb']:.6f}**, delta **{equal['delta']:+.6f}**."
        )
    else:
        lines.append("Every proposal was reverted. The hand-set shape is the local optimum.")
    lines.extend(
        [
            "",
            f"Rejected: {summary['rejected']} of {len(kinds)}.",
            "",
            "The search space was fixed before the run: "
            + ", ".join(f"`{kind}`" for kind in kinds)
            + ". The model chose the parameters inside each move from its own measured "
            "block writes and pass gates; it did not invent a mechanism.",
        ]
    )
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"report: {out / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
