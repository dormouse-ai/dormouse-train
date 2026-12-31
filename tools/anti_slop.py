"""Fail on host-sync and raw-pointer calls in the training path.

`.item()` copies one element to the host and drains the accelerator queue; called
inside a step it serializes every layer. `data_ptr` reaches through the tensor
abstraction to raw memory and breaks under `torch.compile` or a device move. Both
are legitimate in tests and tools, which this script does not scan.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DEFAULT_ROOT = REPO / "src" / "dormouse_train"

#: "path/to/file.py:line" -> why the sync point is legitimate. Add one entry per
#: line with a reason; there is deliberately no blanket skip.
ALLOWED: dict[str, str] = {
    "src/dormouse_train/model/fp4_bwd.py:543": (
        "tpack cache key (address + numel) for alias lookup; host metadata, not a kernel arg"
    ),
    "src/dormouse_train/model/lowbit.py:42": (
        "module-import bf16 rounding of 1e-8 on a CPU scalar tensor; not in a step"
    ),
    "src/dormouse_train/model/moe.py:1824": (
        "module-import bf16 rounding of 1e-8 on a CPU scalar tensor; not in a step"
    ),
    "src/dormouse_train/model/moe.py:1843": (
        "buffer-identity comparison to skip a self-copy into a module scratch buffer"
    ),
    "src/dormouse_train/model/moe.py:2917": (
        "bf16 rounding of 1e-8 on a CPU scalar inside cached one-time decode pack"
    ),
    "src/dormouse_train/model/quant.py:336": (
        "scale storage-identity key for tied-scale stash lookup; not a kernel arg"
    ),
    "src/dormouse_train/model/quant.py:339": (
        "scale storage-identity key for tied-scale stash insertion; not a kernel arg"
    ),
    "src/dormouse_train/model/quant.py:403": (
        "scale storage-identity key to consume a tied scale stash once; not a kernel arg"
    ),
    "src/dormouse_train/optim/eightbit_triton.py:261": (
        "parameter pointer table (int64) read by the _update_batched Triton kernel"
    ),
    "src/dormouse_train/optim/eightbit_triton.py:262": (
        "gradient pointer table (int64) read by the _update_batched Triton kernel"
    ),
    "src/dormouse_train/optim/eightbit_triton.py:263": (
        "first-moment pointer table (int64) read by the _update_batched Triton kernel"
    ),
    "src/dormouse_train/optim/eightbit_triton.py:264": (
        "second-moment pointer table (int64) read by the _update_batched Triton kernel"
    ),
    "src/dormouse_train/optim/eightbit_triton.py:265": (
        "first-moment scale pointer table (int64) read by the _update_batched kernel"
    ),
    "src/dormouse_train/optim/eightbit_triton.py:266": (
        "second-moment scale pointer table (int64) read by the _update_batched kernel"
    ),
    "src/dormouse_train/optim/eightbit_triton.py:268": (
        "per-factor clip pointer table (int64) read by the _update_batched Triton kernel"
    ),
    "src/dormouse_train/optim/eightbit_triton.py:270": (
        "fallback gradient pointer table for launches without per-factor scales"
    ),
    "src/dormouse_train/optim/muon_triton.py:554": (
        "grad pointer + element offset packed into the chunk int64 table read by Triton"
    ),
    "src/dormouse_train/optim/muon_triton.py:645": (
        "work_a scratch base address for the chunk int64 pointer table read by Triton"
    ),
    "src/dormouse_train/optim/muon_triton.py:646": (
        "work_b scratch base address for the chunk int64 pointer table read by Triton"
    ),
    "src/dormouse_train/optim/muon_triton.py:653": (
        "parameter pointer + element offset packed into the chunk int64 table read by Triton"
    ),
    "src/dormouse_train/optim/muon_triton.py:656": (
        "momentum pointer + element offset packed into the chunk int64 table read by Triton"
    ),
    "src/dormouse_train/train/checkpoint.py:205": (
        "storage identity (device, address) for shard alias dedup; host metadata only"
    ),
    "src/dormouse_train/train/gate.py:40": (
        "held-out gate scalar norm readout for the host journal; periodic, not per step"
    ),
    "src/dormouse_train/train/gradclip.py:333": (
        "gradient pointer table (int64) read by the fused gradclip Triton kernels"
    ),
    "src/dormouse_train/train/gradclip.py:481": (
        "gradient pointer table (int64) read by the _tail_kernel Triton kernel"
    ),
    "src/dormouse_train/train/gradclip.py:728": (
        "gradient pointer table (int64) read by the _peak_sq_kernel Triton kernel"
    ),
}


def offenses(source: str, filename: str) -> list[tuple[int, str]]:
    """Return `(line, banned)` for every `.item()` call and `data_ptr` access."""
    tree = ast.parse(source, filename=filename)
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "item"
        ):
            found.append((node.lineno, ".item()"))
        if isinstance(node, ast.Attribute) and node.attr == "data_ptr":
            found.append((node.lineno, "data_ptr"))
    return sorted(set(found))


def label(path: Path, line: int) -> str:
    """Repo-relative `file:line` when possible, absolute otherwise (scratch trees)."""
    try:
        return f"{path.resolve().relative_to(REPO)}:{line}"
    except ValueError:
        return f"{path}:{line}"


def main(argv: list[str]) -> int:
    """Scan one tree and return 0 when clean, 1 on offenses, 2 on a bad root."""
    root = Path(argv[0]) if argv else DEFAULT_ROOT
    if not root.is_dir():
        print(f"anti-slop: {root} is not a directory", file=sys.stderr)
        return 2
    files = sorted(root.rglob("*.py"))
    violations = 0
    for path in files:
        for line, what in offenses(path.read_text(), str(path)):
            key = label(path, line)
            if key in ALLOWED:
                continue
            print(f"{key}: {what}")
            violations += 1
    print(f"anti-slop: {len(files)} files, {violations} violations")
    return 1 if violations else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
