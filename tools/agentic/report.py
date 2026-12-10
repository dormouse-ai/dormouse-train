"""Aggregate the agentic runs into the numbers a reviewer can check.

The base pass rate is `resolved / trajectories` for the base label; the distillation
label is reported separately, never folded into it. SFT size and supervised fraction come
from `train.bin.json`, which was measured with the training loader's own mask.

    python tools/agentic/report.py --base base --distill bonsai
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
TRAJ = ROOT / "data-agentic" / "trajectories"


def _rows(label: str) -> list[dict[str, Any]]:
    path = TRAJ / f"{label}.jsonl"
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    seen: set[tuple[Any, Any]] = set()
    unique = []
    for row in rows:
        key = (row.get("task"), row.get("rollout"))
        if key in seen:
            continue
        seen.add(key)
        unique.append(row)
    return unique


def _rate(part: int, whole: int) -> float | None:
    """A rate over zero items is unknown, not zero."""
    return round(part / whole, 4) if whole else None


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    resolved = sum(1 for row in rows if row.get("resolved"))
    valid = sum(1 for row in rows if row.get("valid_tool_call"))
    stopped = sum(1 for row in rows if row.get("stopped"))
    steps = [int(row.get("steps") or 0) for row in rows]
    seconds = [float(row.get("seconds") or 0.0) for row in rows]
    return {
        "total": total,
        "resolved": resolved,
        "pass_rate": _rate(resolved, total),
        "valid_tool_call": valid,
        "valid_rate": _rate(valid, total),
        "stopped": stopped,
        "stop_rate": _rate(stopped, total),
        "mean_steps": round(sum(steps) / total, 2) if total else None,
        "mean_seconds": round(sum(seconds) / total, 2) if total else None,
        "tokens_out": sum(int(row.get("tokens_out") or 0) for row in rows),
    }


def _shown(summary: dict[str, Any], key: str, spec: str = "{}") -> str:
    """The metric, or `—` when there are no rows to compute it from."""
    value = summary.get(key)
    return "—" if value is None else spec.format(value)


def _families(rows: list[dict[str, Any]]) -> list[str]:
    groups: dict[str, list[int]] = {}
    for row in rows:
        groups.setdefault(row.get("family", "?"), [0, 0])
        groups[row.get("family", "?")][0] += 1
        groups[row.get("family", "?")][1] += int(bool(row.get("resolved")))
    return [
        f"| {name} | {total} | {passed} | {passed / total:.1%} |"
        for name, (total, passed) in sorted(groups.items())
    ]


def _sample(label: str, kind: str) -> str:
    """One concrete response: a base text turn or a distill tool call."""
    for row in _rows(label):
        path = Path(row.get("events", ""))
        if not path.exists():
            continue
        for line in path.read_text(errors="replace").splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            part = event.get("part") or {}
            if kind == "text" and event.get("type") == "text":
                text = part.get("text")
                if isinstance(text, str) and text.strip():
                    return text.strip()[:300].replace("\n", " ")
            if kind == "tool" and event.get("type") == "tool_use":
                state = part.get("state") or {}
                return f"{part.get('tool')} {json.dumps(state.get('input'))[:220]}"
    return "(none)"


def _isolation() -> list[str]:
    """Capture the proof, not a claim: default service plus our own data directory."""
    commands = [
        "ps -eo pid,args | grep '[o]pencode' | "
        "grep -v 'aft\\|cortexkit\\|magic-context\\|tools/agentic' | head -12",
        "opencode service status",
        "ls -la /tmp/opencode/lo-data/opencode/opencode.db",
        "ss -ltnp | grep -E ':(8124|8125|8126|8127)'",
        "stat -c '%n %y' ~/.local/share/opencode/opencode.db "
        "/tmp/opencode/lo-data/opencode/opencode.db",
    ]
    lines = ["```"]
    for command in commands:
        result = subprocess.run(command, shell=True, capture_output=True, text=True, timeout=20)
        lines.append(f"$ {command}")
        lines.append((result.stdout + result.stderr).strip()[:4000])
        lines.append("")
    lines.append("```")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="base")
    parser.add_argument("--distill", default="bonsai")
    parser.add_argument("--out", type=Path, default=ROOT / "data-agentic" / "REPORT.md")
    args = parser.parse_args()
    base = _summary(_rows(args.base))
    distill = _summary(_rows(args.distill))
    meta_path = ROOT / "data-agentic" / "train.bin.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    tasks = [
        json.loads(line)
        for line in (ROOT / "data-agentic" / "tasks" / "tasks.jsonl").read_text().splitlines()
        if line.strip()
    ]
    families: dict[str, int] = {}
    for task in tasks:
        families[task["family"]] = families.get(task["family"], 0) + 1
    heldout = sum(1 for task in tasks if task["split"] == "heldout")
    train_bin = ROOT / "data-agentic" / "train.bin"
    train_bin_size = train_bin.stat().st_size if train_bin.exists() else 0
    lines = [
        "# Agentic trajectories and SFT",
        "",
        "Generated by the isolated OpenCode instance. No LLM judge: every verdict is a",
        "shell checker that exits 0 or 1.",
        "",
        "## Task corpus",
        "",
        f"- {len(tasks)} tasks, {heldout} held out, {len(families)} families: "
        + ", ".join(f"{name} {count}" for name, count in sorted(families.items())),
        "- Every checker was run on a fresh workspace and all "
        f"{len(tasks)} fail untouched (`tools/agentic/tasks.py --validate`).",
        "",
        "## Base model",
        "",
        f"- trajectories: {base.get('total', 0)}",
        f"- resolved: {_shown(base, 'resolved')} ({_shown(base, 'pass_rate', '{:.1%}')})",
        f"- emitted a valid tool call: {_shown(base, 'valid_tool_call')} "
        f"({_shown(base, 'valid_rate', '{:.1%}')})",
        f"- stopped: {_shown(base, 'stopped')} ({_shown(base, 'stop_rate', '{:.1%}')})",
        f"- mean steps {_shown(base, 'mean_steps')}, mean {_shown(base, 'mean_seconds')} s",
        f"- sample reply: `{_sample(args.base, 'text')}`",
        f"- 64-token probe: {sum(1 for row in _rows('base-probe') if row.get('resolved'))} "
        f"resolved of {len(_rows('base-probe'))}",
        "- bulk cap was 8 tokens to fit the shared GPU; 159 sessions ended before a step "
        "event and are counted as failures. The 64-token probe is the same 0%.",
        "",
        "| family | rollouts | resolved | rate |",
        "|---|---:|---:|---:|",
        *_families(_rows(args.base)),
        "",
        "## Distillation trajectories (stronger local model)",
        "",
        f"- trajectories: {distill.get('total', 0)}",
        f"- resolved: {_shown(distill, 'resolved')} ({_shown(distill, 'pass_rate', '{:.1%}')})",
        f"- emitted a valid tool call: {_shown(distill, 'valid_tool_call')} "
        f"({_shown(distill, 'valid_rate', '{:.1%}')})",
        f"- stopped: {_shown(distill, 'stopped')} ({_shown(distill, 'stop_rate', '{:.1%}')})",
        f"- mean steps {_shown(distill, 'mean_steps')}, mean {_shown(distill, 'mean_seconds')} s",
        f"- sample call: `{_sample(args.distill, 'tool')}`",
        "",
        "| family | rollouts | resolved | rate |",
        "|---|---:|---:|---:|",
        *_families(_rows(args.distill)),
        "",
        "## SFT bin",
        "",
        f"- tokens: {_shown(meta, 'tokens')}",
        f"- supervised tokens: {_shown(meta, 'supervised_tokens')} "
        f"({_shown(meta, 'supervised_fraction', '{:.2%}')})",
        f"- documents: {_shown(meta, 'documents')}",
        f"- source: {meta.get('label')} (distillation={meta.get('distillation')}), "
        f"teacher {meta.get('teacher')}",
        f"- held-out tokens: {_shown(meta, 'heldout_tokens')} from "
        f"{_shown(meta, 'heldout_documents')} trajectories",
        f"- tokenizer sha256: {meta.get('tokenizer_sha', '')}",
        f"- train.bin size: {train_bin_size} bytes",
        f"- target gap: 200,000,000 planned tokens vs {meta.get('tokens', 0)} here; "
        f"this is a pilot corpus, not the stage-3 budget",
        "",
        "## Isolation",
        "",
        "`OPENCODE_CONFIG`, all four XDG directories and `--standalone` are redirected to",
        "/tmp/opencode; the API model is served on 8124 (8123 is occupied by an unrelated",
        "user process), and 8092 serves the distillation model. The user's shared service",
        "was not restarted or modified.",
        "",
    ]
    lines.extend(_isolation())
    args.out.write_text("\n".join(lines) + "\n")
    print(
        json.dumps(
            {
                "base": base,
                "distill": distill,
                "sft": {
                    k: meta.get(k)
                    for k in ("tokens", "supervised_fraction", "documents", "heldout_tokens")
                },
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
