"""Build one rejection-sampling SFT bin: base fix3 train stream + checker-resolved train transcripts.

Reads evaluate.py transcripts (record + messages + calls), keeps only `resolved` trajectories
from the train split, sanitises workspace paths, dedupes by rendered text, tiles the accepted
documents to a requested share of the output stream (default 10%), appends to the base fix3
train.bin, writes the updated manifest, and asserts check_manifest + SFTBin loader.

    python build_selfplay_bin.py --transcripts l1/transcripts/l1_train_greedy \
        --out-dir cycle1_data --new-share 0.10
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TRAIN = ROOT / "train"
sys.path.insert(0, str(TRAIN / "src"))
sys.path.insert(0, str(TRAIN / "tools"))
sys.path.insert(0, str(TRAIN / "tools" / "agentic"))

from protocol import SYSTEM  # noqa: E402
from sft import _ABSOLUTE, _clean, _relative, _task_identity  # noqa: E402
from sft_encode import encode_chat as _encode  # noqa: E402

from dormouse_train.data.manifest import check_manifest  # noqa: E402
from dormouse_train.data.sft import ASSISTANT, END, SFTBin, assistant_mask, render_chat, token_bytes  # noqa: E402


def _terminal(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    last = messages[-1] if messages else {}
    if last.get("role") == "assistant" and "<tool_call>" not in str(last.get("content", "")):
        return messages
    return [*messages, {"role": "assistant", "content": "DONE"}]


def _sanitise(text: str, workspace: str) -> str:
    text = text.replace(workspace, ".")
    text = _clean(text)
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transcripts", type=Path, action="append", required=True)
    parser.add_argument("--tasks", type=Path, default=TRAIN / "data-agentic/tasks/tasks.jsonl")
    parser.add_argument("--base", type=Path, default=TRAIN / "data-posttrain-fix3/train.bin")
    parser.add_argument("--tokenizer", type=Path, default=TRAIN / "tokenizer32k_special.json")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--new-share", type=float, default=0.10)
    parser.add_argument("--label", default="posttrain-fix3-selfplay-cycle2")
    args = parser.parse_args()

    tasks = {
        row["id"]: row
        for row in (json.loads(line) for line in args.tasks.read_text().splitlines() if line.strip())
    }
    heldout_identity = {_task_identity(t) for t in tasks.values() if t["split"] == "heldout"}
    train_identity = {_task_identity(t) for t in tasks.values() if t["split"] == "train"}
    if heldout_identity & train_identity:
        raise SystemExit("heldout/train task identity overlap in task file")

    base = np.fromfile(args.base, dtype=np.uint16)
    base_meta = json.loads(args.base.with_suffix(args.base.suffix + ".json").read_text())
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    assistant_ids = tokenizer.encode(ASSISTANT, add_special_tokens=False).ids
    end_ids = tokenizer.encode(END, add_special_tokens=False).ids

    stats = Counter()
    docs: list[dict] = []
    added_pool: list[int] = []
    seen: set[str] = set()
    files = sorted(path for root in args.transcripts for path in root.rglob("*.json"))
    # Transcript root layout: <out>/transcripts/<label>/<task>/sNNN.json
    per_task_solved: dict[str, list[int]] = {}
    for path in files:
        item = json.loads(path.read_text())
        record = item.get("record") or {}
        stats["files"] += 1
        if not record.get("resolved"):
            stats["unresolved"] += 1
            continue
        if record.get("split") != "train":
            stats["not_train_split"] += 1
            continue
        task = tasks.get(record.get("task"))
        if task is None or task["split"] != "train":
            stats["not_train_task"] += 1
            continue
        if _task_identity(task) in heldout_identity:
            stats["heldout_leak"] += 1
            continue
        if not record.get("valid_tool_call"):
            stats["no_tool_call"] += 1
            continue
        label = record.get("label", "")
        sample = int(record.get("sample", 0))
        workspace = f"/tmp/opencode/agentic/eval/{label}/{task['id']}/s{sample:03d}"
        messages = []
        for message in item.get("messages") or []:
            messages.append(
                {
                    "role": message["role"],
                    "content": _sanitise(str(message.get("content", "")), workspace),
                }
            )
        if not messages or messages[0].get("role") != "system":
            stats["bad_messages"] += 1
            continue
        messages[0] = {"role": "system", "content": SYSTEM}
        messages = _terminal(messages)
        text = render_chat(messages)
        if _ABSOLUTE.search(text):
            stats["absolute_path"] += 1
            continue
        digest = hashlib.sha256(text.encode()).hexdigest()
        if digest in seen:
            stats["duplicate"] += 1
            continue
        seen.add(digest)
        ids = _encode(tokenizer, text)
        if not ids:
            stats["empty"] += 1
            continue
        added_pool.extend(ids)
        per_task_solved.setdefault(task["id"], []).append(len(ids))
        docs.append(
            {
                "task": task["id"],
                "rollout": record.get("sample"),
                "family": task["family"],
                "documents": 1,
                "tokens": len(ids),
                "transcript": str(path),
                "events": str(path),
            }
        )

    if not docs:
        raise SystemExit(f"no resolved train transcripts in {args.transcripts}: {dict(stats)}")
    unique_new = np.asarray(added_pool, dtype=np.uint16)
    # Tile accepted docs so the new share of the training stream reaches --new-share.
    share = max(0.0, min(0.5, args.new_share))
    target_new = int(round(base.size * share / max(1e-9, 1.0 - share)))
    repeat = max(1, int(np.ceil(target_new / max(1, unique_new.size))))
    added = np.tile(unique_new, repeat)
    ids = np.concatenate([base, added])
    mask = assistant_mask(ids, assistant_ids=assistant_ids, end_ids=end_ids)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    bin_path = args.out_dir / "train.bin"
    ids.tofile(bin_path)

    total_bytes = token_bytes(tokenizer, ids.tolist())
    previous_selfplay = base_meta.get("selfplay")
    manifest = {
        **base_meta,
        "label": args.label,
        "base_label": base_meta.get("label"),
        "base_selfplay_summary": (
            {k: previous_selfplay.get(k) for k in ("resolved_train_documents", "added_tokens", "repeat", "new_token_share")}
            if isinstance(previous_selfplay, dict)
            else None
        ),
        "tokens": int(ids.size),
        "supervised_tokens": int(mask.sum()),
        "supervised_fraction": round(float(mask.sum()) / max(1, ids.size), 4),
        "documents": int(base_meta.get("documents", 0)) + len(docs) * repeat,
        "bytes_per_token": round(total_bytes / max(1, ids.size), 6),
        "base_tokens": int(base.size),
        "added_tokens": int(added.size),
        "added_documents": len(docs),
        "added_repeat": repeat,
        "new_token_share": round(float(added.size) / max(1, ids.size), 4),
        "selfplay": {
            "transcripts": [str(root) for root in args.transcripts],
            "resolved_train_documents": len(docs),
            "unique_new_tokens": int(unique_new.size),
            "repeat": repeat,
            "added_tokens": int(added.size),
            "new_token_share": round(float(added.size) / max(1, ids.size), 4),
            "solved_tasks": len(per_task_solved),
            "solved_families": dict(
                sorted(Counter(t["family"] for t in tasks.values() if t["id"] in per_task_solved).items())
            ),
            "documents_meta": docs,
        },
    }
    bin_path.with_suffix(bin_path.suffix + ".json").write_text(json.dumps(manifest, indent=1))

    report = check_manifest(bin_path, tokenizer=args.tokenizer)
    if not report.ok:
        raise SystemExit("manifest failed: " + "; ".join(report.violations))
    SFTBin.from_tokenizer(bin_path, args.tokenizer)
    summary = {
        "files": stats["files"],
        "resolved_docs": len(docs),
        "unique_new_tokens": int(unique_new.size),
        "repeat": repeat,
        "added_tokens": int(added.size),
        "base_tokens": int(base.size),
        "total_tokens": int(ids.size),
        "supervised_tokens": int(mask.sum()),
        "supervised_fraction": round(float(mask.sum()) / max(1, ids.size), 4),
        "new_token_share": round(float(added.size) / max(1, ids.size), 4),
        "solved_tasks": len(per_task_solved),
        "solved_families": manifest["selfplay"]["solved_families"],
        "skipped": dict(stats),
        "manifest_ok": report.ok,
        "sftbin_ok": True,
    }
    (args.out_dir / "build_report.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
