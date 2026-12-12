"""`dorm` commands: print the plan, prove the data path, train, evaluate a checkpoint."""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

import torch
from dormouse_core.errors import LoudError

from dormouse_train.config import Config
from dormouse_train.config_load import load_config
from dormouse_train.data.bin import TokenBin
from dormouse_train.data.eos import check_eos
from dormouse_train.data.manifest import check_manifest
from dormouse_train.data.sft import SFTBin
from dormouse_train.eval.bpb import bpb, heldout_bytes_per_token, heldout_loss
from dormouse_train.model.model import DormouseModel
from dormouse_train.preflight import preflight
from dormouse_train.train.checkpoint import FILENAME, load
from dormouse_train.train.trainer import Trainer

__all__ = ["main"]

DEFAULT_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="dormouse-train")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "smoke", "doctor"):
        command = commands.add_parser(name)
        command.add_argument("--config", type=Path, required=True)
    confirm = commands.add_parser("preflight")
    confirm.add_argument("--config", type=Path, required=True)
    confirm.add_argument(
        "--yes", action="store_true", help="skip the prompt; the block still prints and journals"
    )
    confirm.add_argument(
        "--allow-dirty",
        action="store_true",
        help="proceed on a dirty tree; the dirty list is journalled with the block",
    )
    train = commands.add_parser("train")
    train.add_argument("--config", type=Path, required=True)
    train.add_argument("--steps", type=int, default=None, help="absolute step budget")
    train.add_argument("--resume", action="store_true", help="continue from ckpt.pt")
    train.add_argument(
        "--reset-optimizer",
        action="store_true",
        help="resume the weights but start AdamW moments fresh; costs about 1000 steps",
    )
    train.add_argument("--device", default=DEFAULT_DEVICE)
    train.add_argument("--init-from", type=Path, default=None, help="warm start from ckpt.pt")
    train.add_argument(
        "--allow-code-drift",
        action="store_true",
        help="accept a checkpoint from a different source tree; journalled at start",
    )
    health = commands.add_parser("health")
    health.add_argument("--dir", type=Path, required=True, help="a run directory")
    health.add_argument("--max-age", type=float, default=900.0, help="seconds without a step")
    evaluate = commands.add_parser("eval")
    evaluate.add_argument("--config", type=Path, required=True)
    evaluate.add_argument("--checkpoint", type=Path, default=None)
    evaluate.add_argument("--device", default=DEFAULT_DEVICE)
    evaluate.add_argument(
        "--allow-code-drift",
        action="store_true",
        help="accept a checkpoint from a different source tree (default: refuse)",
    )
    return parser


def heldout_loader(config: Config) -> TokenBin | SFTBin:
    """Return the held-out loader that matches the run's training denominator.

    The trainer scores an SFT run by its assistant-only loss (`model.loss(..., mask=)`),
    so eval must read the same loader or its BPB is not the number `run.jsonl` holds.
    """
    if config.data.kind == "sft":
        return SFTBin.from_tokenizer(config.data.heldout, config.data.tokenizer, config.data.dtype)
    return TokenBin(config.data.heldout, config.data.dtype)


def _doctor(config: Config) -> int:
    """Print the data invariants for both streams; 1 when any of them is broken."""
    failures = 0
    for label, path in (("train", config.data.train), ("heldout", config.data.heldout)):
        manifest = check_manifest(path, tokenizer=config.data.tokenizer)
        verdict = "ok" if manifest.ok else "BAD"
        print(
            f"{label}: manifest {verdict} tokens={manifest.actual_tokens} "
            f"declared={manifest.tokens}"
        )
        for violation in manifest.violations:
            print(f"{label}: manifest: {violation}")
        failures += len(manifest.violations)
        eos = check_eos(path)
        verdict = "ok" if eos.ok else "BAD"
        print(
            f"{label}: eos {verdict} eos={eos.eos}/{eos.tokens} "
            f"share={eos.share:.4%} max_gap={eos.max_gap}"
        )
        for violation in eos.violations:
            print(f"{label}: eos: {violation}")
        failures += len(eos.violations)
    print(f"doctor: {failures} data violation(s)" if failures else "doctor: data ok")
    return 1 if failures else 0


def _evaluate(
    config: Config, checkpoint: Path, device: torch.device, *, allow_code_drift: bool = False
) -> float:
    """Load one checkpoint, score the held-out stream, print and return BPB."""
    model = DormouseModel(config.model).to(device)
    try:
        model.load_state_dict(load(checkpoint, allow_code_drift=allow_code_drift).model)
        model.checkpoint_id = str(checkpoint)  # type: ignore[assignment]
    except RuntimeError as exc:
        raise LoudError(
            f"checkpoint {checkpoint} does not fit this model: {exc}",
            "the checkpoint was trained with a different model config",
        ) from exc
    tokens = heldout_loader(config)
    loss = heldout_loss(
        model,
        tokens,
        batches=config.train.eval_batches,
        batch=config.train.batch,
        seq_len=config.model.seq_len,
        seed=config.train.seed,
        device=device,
    )
    value = bpb(
        loss,
        tokens.eval_bytes_per_token(
            batches=config.train.eval_batches,
            batch=config.train.batch,
            seq_len=config.model.seq_len,
        )
        if isinstance(tokens, SFTBin)
        else heldout_bytes_per_token(config.data.heldout, config.train.bytes_per_token),
    )
    print(f"heldout_loss={loss:.4f} bpb={value:.4f}")
    return value


def main(argv: list[str] | None = None) -> int:
    """Run one command and return its exit code."""
    args = _parser().parse_args(argv)
    if args.command == "health":
        from .train.health import check_health

        report = check_health(args.dir, args.max_age)
        print(
            f"step {report.step} | {report.age_s:.0f}s since the last step | "
            f"{report.tokens:,} tokens | checkpoint {report.checkpoint_step}"
        )
        if not report.ok:
            print(f"stale: no step for {report.age_s:.0f}s (limit {report.stale_after:.0f}s)")
            return 1
        return 0
    if args.command == "preflight":
        return preflight(args.config, yes=args.yes, allow_dirty=args.allow_dirty)
    config = load_config(args.config)
    if args.command == "plan":
        print(json.dumps(dataclasses.asdict(config), default=str, indent=2))
        return 0
    if args.command == "doctor":
        return _doctor(config)
    if args.command == "smoke":
        tokens = TokenBin(config.data.train, config.data.dtype)
        x, y = tokens.batch(0, config.train.batch, config.model.seq_len, config.train.seed)
        print(f"x: shape={tuple(x.shape)} dtype={x.dtype}")
        print(f"y: shape={tuple(y.shape)} dtype={y.dtype}")
        return 0
    if args.command == "train":
        Trainer(
            config,
            device=args.device,
            steps=args.steps,
            resume=args.resume,
            reset_optimizer=args.reset_optimizer,
            init_from=args.init_from,
            allow_code_drift=args.allow_code_drift,
        ).run()
        return 0
    checkpoint = args.checkpoint or config.train.out / FILENAME
    _evaluate(config, checkpoint, torch.device(args.device), allow_code_drift=args.allow_code_drift)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
