#!/usr/bin/env python3
"""Freeze the v4 oracle MANIFEST.json from the oracle worktree + probe outputs.

Run after run_probes.py and the oracle CPU pytest suite.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

PATCHED_FILES = (
    "src/dormouse_train/model/quant.py",
    "src/dormouse_train/model/lowbit_mm.py",
)
CLEAN_BASE_FILES = {
    "src/dormouse_train/model/quant.py": "6feb7c39cb491b20054f8e45e06e7045fd89545cb56ce9038b8ba975f4ba32df",
    "src/dormouse_train/model/lowbit_mm.py": "3d721abe3620aa7a6ca838b77fa0a431310926d3e84e3b249c5649c1014e60f6",
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def parse_pytest(log: Path) -> dict:
    lines = log.read_text(errors="replace").splitlines()
    summary = ""
    for line in reversed(lines):
        if re.search(r"\d+ (passed|failed|skipped|deselected|error)", line):
            summary = line.strip()
            break
    counts: dict[str, int] = {}
    for number, name in re.findall(
        r"(\d+) (passed|failed|skipped|deselected|errors?|warnings?)", summary
    ):
        key = name.rstrip("s") if name.startswith("error") else name
        counts[key] = int(number)
    failed = [line.split()[1] for line in lines if line.startswith("FAILED ") and len(line.split()) > 1]
    error_nodes = [line.split()[1] for line in lines if line.startswith("ERROR ") and len(line.split()) > 1]
    files = Counter(node.split("::")[0] for node in failed + error_nodes)
    return {
        "summary": summary,
        "counts": counts,
        "total": sum(
            counts.get(key, 0)
            for key in ("passed", "failed", "skipped", "deselected", "error")
        ),
        "failed_nodeids": failed,
        "error_nodeids": error_nodes,
        "top_failing_files": [
            {"file": name, "count": count} for name, count in files.most_common(20)
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default="/home/sehaxe/dormouse2/wt-v4-oracle")
    parser.add_argument("--probes", default="/home/sehaxe/dormouse2/train/v4/oracle_probes/PROBES.json")
    parser.add_argument("--clean-probes", default="/tmp/opencode/v4_clean_probes.json")
    parser.add_argument("--patch-diff", default="/tmp/opencode/v4_oracle_patches.diff")
    parser.add_argument("--pytest-log", default="/home/sehaxe/dormouse2/train/v4/oracle/pytest_oracle.txt")
    parser.add_argument("--pytest-command", default="")
    parser.add_argument("--pytest-exit", type=int, default=1)
    parser.add_argument("--out", default="/home/sehaxe/dormouse2/train/v4/oracle/MANIFEST.json")
    parser.add_argument("--parity-differences", type=int, default=0)
    args = parser.parse_args(argv)

    repo = Path(args.repo).resolve()
    oracle_dir = Path(args.out).resolve().parent
    oracle_dir.mkdir(parents=True, exist_ok=True)
    probes_path = Path(args.probes).resolve()
    probes = json.loads(probes_path.read_text())

    # Freeze the selected patch diff and the clean-ed9e76d parity probe next to the manifest.
    patch_copy = oracle_dir / "selected_patch.diff"
    if Path(args.patch_diff).exists() and Path(args.patch_diff).resolve() != patch_copy:
        shutil.copy2(args.patch_diff, patch_copy)
    clean_probes_copy = oracle_dir / "clean_ed9e76d_PROBES.json"
    if Path(args.clean_probes).exists() and Path(args.clean_probes).resolve() != clean_probes_copy:
        shutil.copy2(args.clean_probes, clean_probes_copy)

    head = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    status = subprocess.run(
        ["git", "-C", str(repo), "status", "--short"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    src_root = repo / "src"
    blobs = []
    for path in sorted(src_root.rglob("*")):
        if not path.is_file():
            continue
        if "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        blobs.append(
            {
                "path": str(path.relative_to(repo)),
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
            }
        )

    tokenizer = repo / "tokenizer32k_special.json"
    uv_lock = repo / "uv.lock"
    probes_bytes = probes_path.read_bytes()
    p1 = probes.get("P1") or {}
    p4 = probes.get("P4") or {}
    p5 = probes.get("P5") or {}
    p6 = probes.get("P6") or {}
    p7 = probes.get("P7") or {}
    p8 = probes.get("P8") or {}
    ppatch = probes.get("P_patch") or {}

    def digest_json(value: object) -> str:
        return sha256_bytes(json.dumps(value, sort_keys=True, separators=(",", ":")).encode())

    probe_digests = {
        "PROBES.json_sha256": sha256_bytes(probes_bytes),
        "P1": {
            "step_count": p1.get("step_count"),
            "per_step_loss_fp64_sha256": digest_json(p1.get("per_step_loss_fp64")),
            "final_logits_sha256": p1.get("final_logits_sha256"),
            "final_state_dict_sha256": p1.get("final_state_dict_sha256"),
            "counters_snapshot_sha256": digest_json(p1.get("counters_snapshot")),
            "journal_kinds_sha256": digest_json(p1.get("journal")),
        },
        "P2": (probes.get("P2") or {}).get("status"),
        "P4": {
            "losses_bitwise_equal": p4.get("losses_bitwise_equal"),
            "final_state_dict_equal": p4.get("final_state_dict_equal"),
            "payload_version": p4.get("payload_version"),
            "payload_keys": p4.get("payload_keys"),
            "config_sha256": p4.get("config_sha256"),
            "refusals_sha256": digest_json(p4.get("refusals")),
        },
        "P5": {
            "modes_summary_sha256": digest_json(
                {
                    mode: {
                        length: {
                            "prefill_whole_equal": row.get("prefill", {}).get("whole_equal"),
                            "prefill_last_sha_equal": row.get("prefill", {}).get("last_sha_equal"),
                            "steps_argmax_equal": all(
                                step.get("argmax_equal") for step in row.get("greedy_steps", [])
                            ),
                            "steps_max_abs_delta_fp64": max(
                                (
                                    float(step.get("max_abs_delta_fp64"))
                                    for step in row.get("greedy_steps", [])
                                ),
                                default=0.0,
                            ),
                        }
                        for length, row in rows.items()
                    }
                    for mode, rows in (p5.get("modes") or {}).items()
                }
            )
        },
        "P6": {
            "configs_canonical_sha256": {
                rel: row.get("canonical_sha256")
                for rel, row in (p6.get("configs") or {}).items()
            },
            "dataclass_schema_sha256": p6.get("dataclass_schema_sha256"),
            "tree_sha256": p6.get("tree_sha256"),
        },
        "P7": {
            "count": p7.get("count"),
            "counts_by_kind": p7.get("counts_by_kind"),
            "items_sha256": digest_json(p7.get("items")),
        },
        "P8": {
            "status": p8.get("status"),
            "scored_tokens": p8.get("scored_tokens"),
            "bpt_fp64": p8.get("bpt_fp64"),
            "bpb_sha_formula_fp64": p8.get("bpb_sha_formula_fp64"),
            "per_window_loss_sha256": p8.get("loss_sha256"),
            "production_status": (p8.get("production_contract") or {}).get("status"),
        },
        "P_patch": {
            "ternary_codes_value_sha256": ppatch.get("ternary_codes_value_sha256"),
            "weight_codes_fp4_mismatches": ppatch.get("weight_codes_fp4_nibble_mismatches"),
            "tiny_ternary_sha256": digest_json(ppatch.get("tiny_ternary_forward_backward")),
        },
    }

    manifest = {
        "schema": "v4-oracle-manifest-1",
        "oracle_root": str(repo),
        "git": {
            "head": head,
            "detached": True,
            "status_short": status.splitlines(),
        },
        "selected_patches": {
            "files": list(PATCHED_FILES),
            "patched_file_sha256": {
                rel: sha256_file(repo / rel) for rel in PATCHED_FILES
            },
            "clean_ed9e76d_file_sha256": CLEAN_BASE_FILES,
            "patch_diff_sha256": sha256_file(patch_copy) if patch_copy.exists() else None,
            "patch_diff_file": str(patch_copy) if patch_copy.exists() else None,
            "excluded": [
                "ffn_wide_swiglu dirty hunks (config.py, config_validate.py, block.py, model.py, preflight.py, resume.py, test_ffn_wide_swiglu.py)",
                "dirty tools/*, research/*.md, pyproject.toml",
            ],
            "parity_vs_clean_ed9e76d": {
                "clean_probes_file": str(clean_probes_copy)
                if clean_probes_copy.exists()
                else None,
                "clean_probes_sha256": sha256_file(clean_probes_copy)
                if clean_probes_copy.exists()
                else None,
                "ignored_document_fields": ["package_file", "elapsed_s", "P6.tree_sha256"],
                "differences": args.parity_differences,
                "result": "0-diff" if args.parity_differences == 0 else "DIFF",
            },
        },
        "code_identity": {
            "tree_sha256": p6.get("tree_sha256"),
            "note": "sha256 of sorted path:git_blob_id over tracked working files + untracked imported py; includes the two selected patches",
        },
        "src_blobs": {
            "count": len(blobs),
            "blobs_sha256": digest_json(blobs),
            "files": blobs,
        },
        "uv_lock_sha256": sha256_file(uv_lock) if uv_lock.exists() else None,
        "tokenizer32k_special_json_sha256": sha256_file(tokenizer) if tokenizer.exists() else None,
        "tokenizer32k_special_expected_prefix": "0eaa43c9",
        "tokenizer32k_special_matches_expected": (
            tokenizer.exists() and sha256_file(tokenizer).startswith("0eaa43c9")
        ),
        "configs": {
            rel: {
                "raw_sha256": row.get("raw_sha256"),
                "canonical_sha256": row.get("canonical_sha256"),
                "checkpoint_config_sha256": row.get("checkpoint_config_sha256"),
                "load_mode": row.get("load_mode"),
            }
            for rel, row in (p6.get("configs") or {}).items()
        },
        "dataclass_schema_sha256": p6.get("dataclass_schema_sha256"),
        "oracle_cpu_tests": {
            "command": args.pytest_command,
            "exit_code": args.pytest_exit,
            "log_file": str(Path(args.pytest_log).resolve()),
            "log_sha256": sha256_file(Path(args.pytest_log))
            if Path(args.pytest_log).exists()
            else None,
            **parse_pytest(Path(args.pytest_log)),
            "note": (
                "pre-existing environment failures: data paths under /mnt and the "
                "wt-v3 untracked corpora are absent from the clean worktree"
            ),
        },
        "probe_digests": probe_digests,
        "blocked": {
            "P2": (probes.get("P2") or {}),
            "P8_production": (p8.get("production_contract") or {}),
        },
    }
    out_path = Path(args.out)
    out_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {out_path} ({out_path.stat().st_size} bytes)")
    print(f"git head {head} tree {p6.get('tree_sha256')}")
    print(f"src blobs {len(blobs)} uv.lock {manifest['uv_lock_sha256']}")
    print(f"pytest {manifest['oracle_cpu_tests']['summary']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
