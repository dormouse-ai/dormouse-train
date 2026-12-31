"""The ratchet scripts must fail on synthetic violations, not just look green."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ANTI_SLOP = ROOT / "tools" / "anti_slop.py"
FILE_SIZE = ROOT / "tools" / "file-size.sh"


def run(*cmd: str) -> subprocess.CompletedProcess[str]:
    """Run `cmd` from the repo root and capture both streams."""
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False)


def scratch_repo(tmp_path: Path) -> Path:
    """A throwaway root with `src/` and an empty baseline."""
    (tmp_path / "src").mkdir()
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools" / "file-size.baseline").write_text("")
    return tmp_path


def test_anti_slop_flags_item_and_data_ptr(tmp_path: Path) -> None:
    (tmp_path / "bad.py").write_text("x = t.item()\ny = t.data_ptr()\n")
    result = run(sys.executable, str(ANTI_SLOP), str(tmp_path))
    assert result.returncode == 1, result.stdout + result.stderr
    assert "bad.py:1: .item()" in result.stdout
    assert "bad.py:2: data_ptr" in result.stdout


def test_anti_slop_allows_dict_items_and_comments(tmp_path: Path) -> None:
    (tmp_path / "ok.py").write_text("x = mapping.items()\n# t.item() in a comment\n")
    result = run(sys.executable, str(ANTI_SLOP), str(tmp_path))
    assert result.returncode == 0, result.stdout + result.stderr


def test_file_size_cap(tmp_path: Path) -> None:
    repo = scratch_repo(tmp_path)
    (repo / "src" / "big.py").write_text("x = 1\n" * 5201)
    result = run("bash", str(FILE_SIZE), str(repo))
    assert result.returncode == 1, result.stdout + result.stderr
    assert "FAIL > 5200 lines" in result.stdout


def test_file_size_growth_ratchet(tmp_path: Path) -> None:
    repo = scratch_repo(tmp_path)
    (repo / "tools" / "file-size.baseline").write_text("src/grown.py\t20\n")
    (repo / "src" / "grown.py").write_text("x = 1\n" * 25)
    result = run("bash", str(FILE_SIZE), str(repo))
    assert result.returncode == 1, result.stdout + result.stderr
    assert "FAIL > 120% of baseline" in result.stdout


def test_file_size_floor_skips_growth(tmp_path: Path) -> None:
    repo = scratch_repo(tmp_path)
    (repo / "tools" / "file-size.baseline").write_text("src/init.py\t1\n")
    (repo / "src" / "init.py").write_text("a = 1\nb = 2\n")
    result = run("bash", str(FILE_SIZE), str(repo))
    assert result.returncode == 0, result.stdout + result.stderr


def test_file_size_within_baseline(tmp_path: Path) -> None:
    repo = scratch_repo(tmp_path)
    (repo / "tools" / "file-size.baseline").write_text("src/ok.py\t10\n")
    (repo / "src" / "ok.py").write_text("x = 1\n" * 12)
    result = run("bash", str(FILE_SIZE), str(repo))
    assert result.returncode == 0, result.stdout + result.stderr
