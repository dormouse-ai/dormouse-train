"""`dorm` commands: print the plan, prove the data path, train, evaluate a checkpoint."""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path
from typing import Any

from dormouse_core.errors import LoudError

from dormouse_train.config import Config
from dormouse_train.config_load import load_config
from dormouse_train.config_validate import check_data_paths

__all__ = ["main"]

#: Heavy imports stay inside the handlers that need them: importing this module (every
#: command, `--help` included) must not pull torch. PEP 562 keeps `cli.SFTBin` working.
_LAZY: dict[str, str] = {
    "torch": "torch",
    "TokenBin": "dormouse_train.data.bin",
    "SFTBin": "dormouse_train.data.sft",
    "check_eos": "dormouse_train.data.eos",
    "check_manifest": "dormouse_train.data.manifest",
    "bpb": "dormouse_train.eval.bpb",
    "heldout_bytes_per_token": "dormouse_train.eval.bpb",
    "heldout_loss": "dormouse_train.eval.bpb",
    "DormouseModel": "dormouse_train.model.model",
    "preflight": "dormouse_train.preflight",
    "FILENAME": "dormouse_train.train.checkpoint",
    "load": "dormouse_train.train.checkpoint",
    "Trainer": "dormouse_train.train.trainer",
}


def __getattr__(name: str) -> object:
    import importlib

    module_name = _LAZY.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module_name), name)
    globals()[name] = value
    return value


def _default_device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


#: Optional heavy dependencies a handler may need; a missing one is a refusal with a way out.
_KNOWN_OPTIONAL = frozenset({"torch", "fla", "bitsandbytes", "triton", "dormouse_kernels"})


def _device_or_none(value: str) -> str | None:
    """An empty `--device ''` means "pick one", same as omitting it."""
    return value or None


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="dormouse-train")
    commands = parser.add_subparsers(dest="command", required=True)

    def add(name: str, *, config: bool = True) -> argparse.ArgumentParser:
        command = commands.add_parser(name)
        if config:
            command.add_argument("--config", type=Path, required=True)
        return command

    for name in ("plan", "smoke", "doctor"):
        add(name)
    confirm = add("preflight")
    confirm.add_argument(
        "--yes", action="store_true", help="skip the prompt; the block still prints and journals"
    )
    confirm.add_argument(
        "--allow-dirty",
        action="store_true",
        help="proceed on a dirty tree; the dirty list is journalled with the block",
    )
    train = add("train")
    train.add_argument("--steps", type=int, default=None, help="absolute step budget")
    train.add_argument("--resume", action="store_true", help="continue from ckpt.pt")
    train.add_argument(
        "--reset-optimizer",
        action="store_true",
        help="resume the weights but start AdamW moments fresh; costs about 1000 steps",
    )
    train.add_argument("--device", type=_device_or_none, default=None)
    train.add_argument("--init-from", type=Path, default=None, help="warm start from ckpt.pt")
    train.add_argument(
        "--allow-code-drift",
        action="store_true",
        help="accept a checkpoint from a different source tree; journalled at start",
    )
    health = add("health", config=False)
    health.add_argument("--dir", type=Path, required=True, help="a run directory")
    health.add_argument("--max-age", type=float, default=900.0, help="seconds without a step")
    evaluate = add("eval")
    evaluate.add_argument("--checkpoint", type=Path, default=None)
    evaluate.add_argument("--device", type=_device_or_none, default=None)
    evaluate.add_argument(
        "--allow-code-drift",
        action="store_true",
        help="accept a checkpoint from a different source tree (default: refuse)",
    )
    return parser


# Return annotated Any, not TokenBin | SFTBin: those names are lazy imports, and
# `get_type_hints` would raise NameError until a lazy access caches them.
def heldout_loader(config: Config) -> Any:
    """The held-out loader matching the run's denominator: SFT reads its own masked stream.

    The trainer scores an SFT run by its assistant-only loss (`model.loss(..., mask=)`),
    so eval must read the same loader or its BPB is not the number `run.jsonl` holds.
    """
    from dormouse_train.data.bin import TokenBin
    from dormouse_train.data.sft import SFTBin

    if config.data.kind == "sft":
        return SFTBin.from_tokenizer(config.data.heldout, config.data.tokenizer, config.data.dtype)
    return TokenBin(config.data.heldout, config.data.dtype)


def _doctor(config: Config) -> int:
    """Print the data invariants for both streams; 1 when any of them is broken."""
    from dormouse_train.data.eos import check_eos
    from dormouse_train.data.manifest import check_manifest

    failures = 0
    for label, path in (("train", config.data.train), ("heldout", config.data.heldout)):
        manifest = check_manifest(path, tokenizer=config.data.tokenizer)
        print(
            f"{label}: manifest {'ok' if manifest.ok else 'BAD'} "
            f"tokens={manifest.actual_tokens} declared={manifest.tokens}"
        )
        for violation in manifest.violations:
            print(f"{label}: manifest: {violation}")
        failures += len(manifest.violations)
        eos = check_eos(path)
        print(
            f"{label}: eos {'ok' if eos.ok else 'BAD'} eos={eos.eos}/{eos.tokens} "
            f"share={eos.share:.4%} max_gap={eos.max_gap}"
        )
        for violation in eos.violations:
            print(f"{label}: eos: {violation}")
        failures += len(eos.violations)
    print(f"doctor: {failures} data violation(s)" if failures else "doctor: data ok")
    return 1 if failures else 0


# `device` annotated Any, not torch.device: torch is lazy, so annotating it
# makes `get_type_hints` raise NameError until a lazy access caches it.
def _evaluate(
    config: Config, checkpoint: Path, device: Any, *, allow_code_drift: bool = False
) -> float:
    """Load one checkpoint, score the held-out stream, print and return BPB."""
    from dormouse_train.data.sft import SFTBin
    from dormouse_train.eval.bpb import bpb, heldout_bytes_per_token, heldout_loss
    from dormouse_train.model.model import DormouseModel
    from dormouse_train.train.checkpoint import load

    model = DormouseModel(config.model).to(device)
    try:
        model.load_state_dict(load(checkpoint, allow_code_drift=allow_code_drift).model)
        model.checkpoint_id = str(checkpoint)
    except RuntimeError as exc:
        raise LoudError(
            f"checkpoint {checkpoint} does not fit this model: {exc}",
            "the checkpoint was trained with a different model config",
        ) from exc
    tokens = heldout_loader(config)
    batches, batch, seq_len = config.train.eval_batches, config.train.batch, config.model.seq_len
    loss = heldout_loss(
        model,
        tokens,
        batches=batches,
        batch=batch,
        seq_len=seq_len,
        seed=config.train.seed,
        device=device,
    )
    value = bpb(
        loss,
        tokens.eval_bytes_per_token(batches=batches, batch=batch, seq_len=seq_len)
        if isinstance(tokens, SFTBin)
        else heldout_bytes_per_token(config.data.heldout, config.train.bytes_per_token),
    )
    print(f"heldout_loss={loss:.4f} bpb={value:.4f}")
    return value


def _dispatch(args: argparse.Namespace) -> int:
    if args.command == "health":
        from .train.health import check_health

        report = check_health(args.dir, args.max_age)
        print(
            f"step {report.step} | {report.age_s:.0f}s since the last step | "
            f"{report.tokens:,} tokens | checkpoint {report.checkpoint_step}"
        )
        if report.ok:
            return 0
        print(f"stale: no step for {report.age_s:.0f}s (limit {report.stale_after:.0f}s)")
        return 1
    if args.command == "preflight":
        from dormouse_train.preflight import preflight

        return preflight(args.config, yes=args.yes, allow_dirty=args.allow_dirty)
    config = load_config(args.config)
    if args.command in ("smoke", "train", "eval"):
        check_data_paths(config)
    if args.command == "plan":
        print(json.dumps(dataclasses.asdict(config), default=str, indent=2))
        return 0
    if args.command == "doctor":
        return _doctor(config)
    if args.command == "smoke":
        from dormouse_train.data.bin import TokenBin

        x, y = TokenBin(config.data.train, config.data.dtype).batch(
            0, config.train.batch, config.model.seq_len, config.train.seed
        )
        print(f"x: shape={tuple(x.shape)} dtype={x.dtype}")
        print(f"y: shape={tuple(y.shape)} dtype={y.dtype}")
        return 0
    if args.command == "train":
        from dormouse_train.train.trainer import Trainer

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
    import torch

    from dormouse_train.train.checkpoint import FILENAME

    _evaluate(
        config,
        args.checkpoint or config.train.out / FILENAME,
        torch.device(args.device or _default_device()),
        allow_code_drift=args.allow_code_drift,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run one command and return its exit code."""
    args = _parser().parse_args(argv)
    try:
        return _dispatch(args)
    except ModuleNotFoundError as exc:
        root = (exc.name or "").split(".")[0]
        if root in _KNOWN_OPTIONAL:
            raise LoudError(
                f"optional dependency {root} is required for this command",
                "install the extras that provide it, or use the eager fallback "
                "where one exists (e.g. no kernels extra / CPU device)",
            ) from exc
        raise


if __name__ == "__main__":
    raise SystemExit(main())
