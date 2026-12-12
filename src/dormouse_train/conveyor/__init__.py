"""Conveyor package (V3 M10). Layout: core.py driver, manifest.py schema, __main__.py CLI.

Entry point: python -m dormouse_train.conveyor run|status|resume|plan.
Stdlib only; imports no engine modules, no torch, no network, no shell.
"""

from dormouse_train.conveyor.core import (
    STAGE_NAMES,
    STAGES,
    RunResult,
    StageSpec,
    load_config,
    merge_journals,
    parse_gpu_free_mib,
    plan_text,
    run_conveyor,
    stage_state,
    validate_run,
)

__all__ = [
    "STAGES",
    "STAGE_NAMES",
    "RunResult",
    "StageSpec",
    "load_config",
    "merge_journals",
    "parse_gpu_free_mib",
    "plan_text",
    "run_conveyor",
    "stage_state",
    "validate_run",
]
