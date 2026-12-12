"""CLI: python -m dormouse_train.conveyor run|status|resume|plan|worker.

run/resume share semantics (resume is the default: sha-valid .done stages
skip). --dry-run prints the plan and writes nothing. No shell anywhere:
stages spawn as [sys.executable, -m, dormouse_train.conveyor, worker, ...].
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from dormouse_train.conveyor.core import (
    STAGE_NAMES,
    STAGES,
    StageSpec,
    deadline_epoch,
    load_config,
    plan_text,
    run_conveyor,
    stage_state,
    validate_run,
    worker_main,
)

DEFAULT_CONFIG: dict[str, Any] = {"seed": 1234, "inputs": []}


def _load(path: str | None) -> dict[str, Any]:
    return dict(DEFAULT_CONFIG) if path is None else load_config(Path(path))


def _stages(names: str | None) -> tuple[StageSpec, ...]:
    if not names:
        return STAGES
    wanted = [n.strip() for n in names.split(",") if n.strip()]
    unknown = [n for n in wanted if n not in STAGE_NAMES]
    if unknown:
        raise SystemExit(f"unknown stage(s): {', '.join(unknown)}")
    order = {name: i for i, name in enumerate(STAGE_NAMES)}
    by_name = {s.name: s for s in STAGES}
    return tuple(by_name[n] for n in sorted(wanted, key=order.__getitem__))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m dormouse_train.conveyor")
    sub = parser.add_subparsers(dest="cmd", required=True)
    for cmd in ("run", "resume", "plan"):
        p = sub.add_parser(cmd)
        p.add_argument("--config")
        p.add_argument("--out", default="runs/conveyor")
        p.add_argument("--stages", help="comma list subset, registry order kept")
        if cmd != "plan":
            p.add_argument("--dry-run", action="store_true")
            p.add_argument("--stub", action="store_true", help="in-process stub worker")
            p.add_argument("--fail", action="append", default=[], metavar="STAGE")
            p.add_argument("--deadline", help="HH:MM, ISO, epoch, or now")
            p.add_argument("--timeout", type=float, help="per-stage timeout override (s)")
    sp = sub.add_parser("status")
    sp.add_argument("--out", required=True)
    sp.add_argument("--config", help="if given, also validate manifests (exit 1 on error)")
    rest = list(argv) if argv is not None else sys.argv[1:]
    if rest and rest[0] == "worker":  # worker flags parsed fully by worker_main
        return worker_main(rest[1:])
    args = parser.parse_args(argv)
    # F1: chosen --out form is absolute-resolved at startup (default
    # "runs/conveyor" -> <cwd>/runs/conveyor); manifests store run-relative paths.
    if hasattr(args, "out"):
        args.out = str(Path(args.out).resolve())
    stages = _stages(getattr(args, "stages", None))
    if args.cmd == "plan":
        sys.stdout.write(plan_text(_load(args.config), stages))
        return 0
    if args.cmd == "status":
        run_dir = Path(args.out)
        lines = [f"{name}\t{stage_state(run_dir, name)}" for name in STAGE_NAMES]
        sys.stdout.write("\n".join(lines) + "\n")
        if args.config:
            errors = validate_run(run_dir, _load(args.config))
            for err in errors:
                print(err, file=sys.stderr)
            return 1 if errors else 0
        return 0
    config = _load(args.config)
    if args.timeout is not None:
        config["stage_timeouts"] = {s.name: args.timeout for s in stages}
    if args.dry_run:
        sys.stdout.write(plan_text(config, stages))
        return 0
    deadline = deadline_epoch(args.deadline) if args.deadline else None
    result = run_conveyor(
        config,
        Path(args.out),
        stages=stages,
        stub=args.stub,
        fail_stages=args.fail,
        deadline=deadline,
    )
    summary = {"exit_code": result.exit_code, "stopped": result.stopped, "states": result.states}
    print(json.dumps(summary, sort_keys=True))
    return result.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
