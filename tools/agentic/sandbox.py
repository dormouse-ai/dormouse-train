"""Confine a model-driven child process to its workspace, or say that it is not confined.

`bash -c` with a `cwd` is not a jail: the child keeps the parent's filesystem view, so a
probe read `~/.ssh/id_ed25519`, `cat /etc/hostname` and arbitrary host paths. Bubblewrap
gives the child an empty root with only the runtime and the workspace mounted; without
it the caller still runs the command but reports `sandboxed=False`, because a silent
pretence of confinement is worse than no confinement.

    sandbox = Sandbox(workspace)
    subprocess.run(sandbox.wrap(["bash", "-c", command]), cwd=workspace, env=sandbox.env())
"""

from __future__ import annotations

import functools
import os
import shutil
import subprocess
from pathlib import Path

__all__ = ["ENV_ALLOWED", "Sandbox", "bwrap_works"]

#: Variables a sandboxed command may inherit. Everything else, including any token, is
#: absent: a steered model that runs `env` has nothing to print.
ENV_ALLOWED = frozenset(
    {"PATH", "HOME", "LANG", "LC_ALL", "TERM", "TZ", "TMPDIR", "PYTHONPATH", "VIRTUAL_ENV"}
)

#: Host paths mounted read-only so the interpreter and shell still load. `/etc/hostname`
#: and `~/.ssh` are deliberately not here.
_RO_BINDS = ("/usr", "/lib", "/lib64", "/bin", "/sbin", "/etc/alternatives")


@functools.lru_cache(maxsize=1)
def bwrap_works() -> bool:
    """True when bubblewrap is installed and can start a process on this machine."""
    exe = shutil.which("bwrap")
    if exe is None:
        return False
    argv = [exe, "--unshare-all", "--die-with-parent"]
    for src in _RO_BINDS:
        if Path(src).exists():
            argv += ["--ro-bind", src, src]
    argv += ["--", "/usr/bin/env", "true"]
    try:
        probe = subprocess.run(argv, capture_output=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return probe.returncode == 0


class Sandbox:
    """A command wrapper and environment for one workspace.

    `writable` and `readable` are extra host paths the child legitimately needs (its
    data directory, a config file). Everything else outside the workspace disappears.
    """

    def __init__(
        self,
        workspace: Path | str,
        *,
        network: bool = True,
        writable: tuple[Path | str, ...] = (),
        readable: tuple[Path | str, ...] = (),
    ) -> None:
        self.workspace = Path(workspace).resolve()
        self.network = network
        self.writable = tuple(Path(path).resolve() for path in writable)
        self.readable = tuple(Path(path).resolve() for path in readable)
        self.sandboxed = bwrap_works()

    def env(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        """The allowlisted parent environment plus `extra`; never a copy of the parent."""
        env = {
            key: value
            for key, value in os.environ.items()
            if key.startswith("DORMOUSE_") or key in ENV_ALLOWED
        }
        if extra:
            env.update({key: str(value) for key, value in extra.items()})
        return env

    def wrap(self, argv: list[str]) -> list[str]:
        """Prefix `argv` with the bwrap mounts; return it unchanged when bwrap is absent."""
        argv = [str(item) for item in argv]
        if not self.sandboxed:
            return argv
        parts = ["bwrap", "--die-with-parent", "--unshare-all"]
        if self.network:
            #: The tasks fetch nothing, but the OpenCode launch talks to its provider.
            parts.append("--share-net")
        parts += ["--tmpfs", "/tmp", "--proc", "/proc", "--dev", "/dev"]
        #: A private home: `~` resolves to an empty directory, so `~/.ssh` is not there.
        home = Path(os.environ.get("HOME", ""))
        parts += ["--tmpfs", "/home"]
        if home.parent == Path("/home") and home.name:
            parts += ["--dir", str(home)]
        for src in _RO_BINDS:
            if Path(src).exists():
                parts += ["--ro-bind", src, src]
        for path in self.readable:
            parts += ["--ro-bind", str(path), str(path)]
        for path in self.writable:
            parts += ["--bind", str(path), str(path)]
        parts += ["--bind", str(self.workspace), str(self.workspace)]
        launcher = shutil.which(argv[0])
        if launcher is not None:
            #: The harness may launch a binary from outside the runtime mounts (a test
            #: stub, a local install). Its directory is bound read-only, nothing more.
            real = Path(launcher).resolve()
            covered = real.is_relative_to(self.workspace) or any(
                real.is_relative_to(Path(src).resolve()) for src in _RO_BINDS if Path(src).exists()
            )
            if not covered:
                directory = real.parent
                parts += ["--ro-bind", str(directory), str(directory)]
        parts += ["--chdir", str(self.workspace), "--", *argv]
        return parts
