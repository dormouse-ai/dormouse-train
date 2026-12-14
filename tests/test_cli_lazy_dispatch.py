"""Lazy CLI imports: importing `cli` pulls no torch; `preflight` dispatches once.

`cli.main` imports its heavy handlers inside the branch that runs them, so
the import claim is only provable in a fresh interpreter (once any test in
the process has touched torch, `sys.modules` in-process proves nothing).
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from dormouse_train.cli import _default_device, main

ROOT = Path(__file__).resolve().parents[1]


def test_cli_import_does_not_load_torch_in_fresh_interpreter() -> None:
    """`from dormouse_train.cli import main` leaves `torch` out of `sys.modules`."""
    code = (
        "import sys\n"
        "from dormouse_train.cli import main\n"
        "assert callable(main)\n"
        "print('torch_loaded=', 'torch' in sys.modules)\n"
    )
    env = dict(os.environ)
    pythonpath = os.pathsep.join(
        [
            str(ROOT / "src"),
            str(ROOT.parent / "core" / "src"),
            str(ROOT.parent / "dormouse-kernels" / "src"),
            env.get("PYTHONPATH", ""),
        ]
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=60,
        cwd=str(ROOT),
        env={**env, "PYTHONPATH": pythonpath},
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "torch_loaded= False" in result.stdout


def test_preflight_dispatch_invokes_handler_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`main(["preflight", ...])` calls the handler once with the parsed flags.

    The `preflight` branch in `cli.main` does a local
    `from dormouse_train.preflight import preflight`, so the home-module
    attribute is the seam: patching it is what the branch picks up.
    """
    import dormouse_train.preflight as preflight_module

    calls: list[tuple[Path, bool, bool]] = []

    def stub(config: Path, yes: bool = False, allow_dirty: bool = False) -> int:
        calls.append((config, yes, allow_dirty))
        return 7

    monkeypatch.setattr(preflight_module, "preflight", stub)
    config = tmp_path / "c.toml"
    rc = main(["preflight", "--config", str(config), "--yes"])

    assert rc == 7
    assert calls == [(config, True, False)]


def test_default_device_follows_cuda_availability(monkeypatch: pytest.MonkeyPatch) -> None:
    """`_default_device` is `cuda` iff `torch.cuda.is_available()`, else `cpu`."""
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert _default_device() == "cpu"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert _default_device() == "cuda"
