"""Add resolved self-play transcripts to the agentic SFT corpus.

Rejection sampling keeps only trajectories whose exact checker exited 0. This script
renders those conversations with the same `render_chat` template the trainer reads,
deduplicates them, appends them to `train.bin`, and rewrites the mask statistics. The
original file is never overwritten: the output is a new bin next to it.

    python tools/agentic/augment.py --transcripts runs/sft_agent/transcripts/sft1_rs \
        --base data-agentic/train.bin --out data-agentic/train-rs.bin
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from dormouse_train.data.sft import ASSISTANT, END, assistant_mask, render_chat  # noqa: E402

__all__ = ["main"]


def _terminal(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    """End a resolved episode with DONE when the harness stopped on the step limit."""
    last = messages[-1] if messages else {}
    if last.get("role") == "assistant" and "<tool_call>" not in str(last.get("content", "")):
        return messages
    return [*messages, {"role": "assistant", "content": "DONE"}]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transcripts", type=Path, required=True)
    parser.add_argument("--base", type=Path, default=ROOT / "data-agentic" / "train.bin")
    parser.add_argument("--out", type=Path, default=ROOT / "data-agentic" / "train-rs.bin")
    parser.add_argument("--label", default="sft_rs")
    args = parser.parse_args()

    base = np.fromfile(args.base, dtype=np.uint16)
    meta = json.loads(args.base.with_suffix(args.base.suffix + ".json").read_text())
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(ROOT.parent / "app" / "tokenizer32k.json"))
    assistant_ids = tokenizer.encode(ASSISTANT, add_special_tokens=False).ids
    end_ids = tokenizer.encode(END, add_special_tokens=False).ids

    seen: set[str] = set()
    added: list[int] = []
    docs = []
    for path in sorted(args.transcripts.rglob("*.json")):
        item = json.loads(path.read_text())
        record = item.get("record") or {}
        if not record.get("resolved") or record.get("split") != "train":
            continue
        messages = _terminal(list(item.get("messages") or []))
        text = render_chat(messages)
        digest = hashlib.sha256(text.encode()).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        if not ids:
            continue
        added.extend(ids)
        docs.append(
            {
                "task": record.get("task"),
                "rollout": record.get("sample"),
                "family": record.get("family"),
                "documents": 1,
                "tokens": len(ids),
                "events": str(path),
            }
        )

    if not docs:
        raise SystemExit("no resolved train transcripts to add")

    ids = np.concatenate([base, np.asarray(added, dtype=np.uint16)])
    ids.tofile(args.out)
    mask = assistant_mask(ids, assistant_ids=assistant_ids, end_ids=end_ids)
    out_meta = {
        **meta,
        "label": args.label,
        "tokens": int(ids.size),
        "supervised_tokens": int(mask.sum()),
        "supervised_fraction": round(float(mask.sum()) / max(1, ids.size), 4),
        "documents": int(meta.get("documents", 0)) + len(docs),
        "base_tokens": int(base.size),
        "added_tokens": len(added),
        "added_documents": len(docs),
        "source": "stage-1 model rejection sampling, resolved checkers only",
        "documents_meta": list(meta.get("documents_meta") or []) + docs,
    }
    args.out.with_suffix(args.out.suffix + ".json").write_text(json.dumps(out_meta, indent=1))
    print(
        json.dumps(
            {
                key: out_meta[key]
                for key in (
                    "tokens",
                    "supervised_tokens",
                    "supervised_fraction",
                    "added_tokens",
                    "added_documents",
                )
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
