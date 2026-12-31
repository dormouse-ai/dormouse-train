"""Build data-posttrain-fix: the posttrain stream with two doc classes oversampled.

Source documents are the documents already inside `data-posttrain/train.bin`
(477 agentic-special docs followed by 535 chat docs per its manifest); the
current `data-agentic-special/train.bin` is a later rebuild and is NOT the
source of that stream, so the variant is cut from `data-posttrain` itself.
Document boundaries: agentic docs start at the `<|system|>` token pattern,
chat docs use `data-chat/train.bin.json` lengths (the chat suffix of
data-posttrain is byte-identical to data-chat/train.bin; verified here).

Oversampling (total copies, originals stay in place, extras appended):
- descending-sort docs x4: a `sort` invocation whose flag tokens (before the
  first non-flag token or shell terminator) include an option containing `r`
  (`-rn`, `-nr`, `-n -r`, `-k1,1nr`); 18 docs.
- late-edit docs x2: an assistant turn after the first (index >= 1) containing
  a `"name": "edit"` tool call; 71 docs.
The classes do not overlap in this stream; the multiplier composes anyway.

Heldout is copied byte-identical from `data-agentic-special/` and its hashes
are printed against the source. The manifest is recomputed from the written
stream (mask count, token_bytes) and proven with `check_manifest` +
`SFTBin.from_tokenizer`, the same gates the original builder runs.

    python tools/build_sft_posttrain.py  # original, untouched
    python tools/build_sft_posttrain_fix.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dormouse_train.data.manifest import check_manifest  # noqa: E402
from dormouse_train.data.sft import ASSISTANT, END, SFTBin, assistant_mask, token_bytes  # noqa: E402

DESC_MULT = 4
EDIT_MULT = 2
EXPECTED_DESC = 18
EXPECTED_EDIT = 71


def find_pattern(ids: np.ndarray, pattern: list[int]) -> list[int]:
    pat = np.array(pattern, dtype=ids.dtype)
    n = int(pat.size)
    hits = np.ones(ids.size - n + 1, dtype=bool)
    for i, token in enumerate(pat):
        hits &= ids[i : ids.size - n + 1 + i] == token
    return np.flatnonzero(hits).tolist()


def is_descending_sort(text: str) -> bool:
    for match in re.finditer(r"\bsort\b", text):
        segment = re.split(r'&&|;|\||>|\n|"', text[match.start() : match.start() + 80])[0]
        for token in segment.split()[1:]:
            if token.startswith("-"):
                if "r" in token[1:]:
                    return True
            else:
                break
    return False


def has_late_edit(text: str) -> bool:
    turns = text.split(ASSISTANT)[1:]
    return any(re.search(r'"name"\s*:\s*"edit"', turn) for turn in turns[1:])


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(tokenizer_path: Path, out: Path) -> dict:
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    src_meta = json.loads((ROOT / "data-posttrain/train.bin.json").read_text())
    ids = np.fromfile(ROOT / "data-posttrain/train.bin", dtype=np.uint16)
    if ids.size != src_meta["tokens"]:
        raise SystemExit(f"data-posttrain: {ids.size} tokens on disk, manifest says {src_meta['tokens']}")
    sources_by_name = {s["name"]: s for s in src_meta["sources"]}
    agentic_tokens = int(sources_by_name["agentic-special"]["tokens"])
    chat_meta = json.loads((ROOT / "data-chat/train.bin.json").read_text())
    chat_ids = np.fromfile(ROOT / "data-chat/train.bin", dtype=np.uint16)
    if not np.array_equal(ids[agentic_tokens:], chat_ids):
        raise SystemExit("data-posttrain chat suffix != data-chat/train.bin; boundaries unproven")
    chat_lengths = [int(n) for n in chat_meta["document_lengths"]]

    system_pattern = tokenizer.encode("<|system|>", add_special_tokens=False).ids
    agentic_starts = find_pattern(ids[:agentic_tokens], system_pattern)
    chat_starts = (agentic_tokens + np.cumsum([0, *chat_lengths[:-1]])).tolist()
    starts = agentic_starts + chat_starts
    bounds = [*starts, int(ids.size)]
    expected_docs = int(src_meta["documents"])
    if len(starts) != expected_docs:
        raise SystemExit(f"found {len(starts)} documents, data-posttrain manifest says {expected_docs}")

    assistant_ids = tokenizer.encode(ASSISTANT, add_special_tokens=False).ids
    end_ids = tokenizer.encode(END, add_special_tokens=False).ids
    source_mask = assistant_mask(ids, assistant_ids=assistant_ids, end_ids=end_ids)
    if int(source_mask.sum()) != int(src_meta["supervised_tokens"]):
        raise SystemExit("source mask does not reproduce the data-posttrain supervised count")

    docs: list[tuple[np.ndarray, bool, int]] = []  # ids, is_agentic, supervised
    descending: list[int] = []
    late_edit: list[int] = []
    for index, start in enumerate(starts):
        segment = ids[bounds[index] : bounds[index + 1]]
        text = tokenizer.decode(segment.tolist(), skip_special_tokens=False)
        copies = 1
        if is_descending_sort(text):
            descending.append(index)
            copies *= DESC_MULT
        if has_late_edit(text):
            late_edit.append(index)
            copies *= EDIT_MULT
        docs.append((segment, index < len(agentic_starts), int(source_mask[bounds[index] : bounds[index + 1]].sum()), copies))
    if len(descending) != EXPECTED_DESC or len(late_edit) != EXPECTED_EDIT:
        raise SystemExit(
            f"class counts moved: descending {len(descending)} (want {EXPECTED_DESC}), "
            f"late-edit {len(late_edit)} (want {EXPECTED_EDIT})"
        )

    sequence = list(range(len(docs)))
    for index, (_, _, _, copies) in enumerate(docs):
        sequence.extend([index] * (copies - 1))
    merged = np.concatenate([docs[i][0] for i in sequence]).astype(np.uint16)
    total = int(merged.size)
    supervised = int(
        assistant_mask(merged, assistant_ids=assistant_ids, end_ids=end_ids).sum()
    )
    per_source: dict[str, dict] = {}
    for name, is_agentic in (("agentic-special", True), ("chat", False)):
        members = [i for i in sequence if docs[i][1] is is_agentic]
        per_source[name] = {
            "name": name,
            "tokens": int(sum(docs[i][0].size for i in members)),
            "documents": len(members),
            "supervised_tokens": int(sum(docs[i][2] for i in members)),
        }
    if per_source["chat"]["tokens"] != int(sources_by_name["chat"]["tokens"]):
        raise SystemExit("chat part changed")
    sources = [per_source["agentic-special"], per_source["chat"]]
    for source in sources:
        source["share"] = round(source["tokens"] / total, 9)
    sources[-1]["share"] = round(1.0 - sum(s["share"] for s in sources[:-1]), 9)

    out.mkdir(parents=True, exist_ok=True)
    bin_path = out / "train.bin"
    bin_path.write_bytes(merged.tobytes())
    bytes_per_token = round(token_bytes(tokenizer, merged.tolist()) / total, 6)
    manifest = {
        "label": "posttrain-agentic-chat-fix1",
        "kind": "posttrain-sft",
        "format": "render_chat turns, uint16",
        "dtype": "uint16",
        "tokens": total,
        "supervised_tokens": supervised,
        "supervised_fraction": round(supervised / total, 4),
        "documents": len(sequence),
        "bytes_per_token": bytes_per_token,
        "sources": sources,
        "tokenizer": str(tokenizer_path),
        "tokenizer_sha": hashlib.sha256(tokenizer_path.read_bytes()).hexdigest(),
        "built_from": [str(ROOT / "data-posttrain/train.bin")],
        "oversample": {
            "descending_sort": {
                "documents": len(descending),
                "total_copies_each": DESC_MULT,
                "document_indexes": descending,
            },
            "late_edit_turn2plus": {
                "documents": len(late_edit),
                "total_copies_each": EDIT_MULT,
                "document_indexes": late_edit,
            },
        },
    }
    (out / "train.bin.json").write_text(json.dumps(manifest, indent=1))

    heldout_hashes = {}
    for name in ("heldout.bin", "heldout.bin.json"):
        src = ROOT / "data-agentic-special" / name
        dst = out / name
        shutil.copyfile(src, dst)
        heldout_hashes[name] = {"source": sha256(src), "copy": sha256(dst)}
        if heldout_hashes[name]["source"] != heldout_hashes[name]["copy"]:
            raise SystemExit(f"{name}: copy hash differs from source")

    report = check_manifest(bin_path, tokenizer=tokenizer_path)
    if not report.ok:
        raise SystemExit(f"{bin_path} fails its manifest: " + "; ".join(report.violations))
    SFTBin.from_tokenizer(bin_path, tokenizer_path)
    heldout_report = check_manifest(out / "heldout.bin", tokenizer=tokenizer_path)
    if not heldout_report.ok:
        raise SystemExit("copied heldout fails its manifest: " + "; ".join(heldout_report.violations))
    return {
        "manifest": manifest,
        "source_manifest": src_meta,
        "descending": descending,
        "late_edit": late_edit,
        "heldout_hashes": heldout_hashes,
    }


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tokenizer", type=Path, default=ROOT / "tokenizer32k_special.json")
    parser.add_argument("--out", type=Path, default=ROOT / "data-posttrain-fix")
    args = parser.parse_args(argv)
    result = build(args.tokenizer, args.out)
    manifest, source = result["manifest"], result["source_manifest"]
    print(
        f"data-posttrain-fix/train.bin: {manifest['tokens']} tokens "
        f"(was {source['tokens']}, +{manifest['tokens'] - source['tokens']}), "
        f"{manifest['documents']} documents (was {source['documents']}), "
        f"{manifest['supervised_tokens']} supervised (was {source['supervised_tokens']}), "
        f"fraction {manifest['supervised_fraction']:.2%}"
    )
    for src in manifest["sources"]:
        print(f"  {src['name']}: {src['tokens']} tokens, {src['documents']} docs, "
              f"{src['supervised_tokens']} supervised, share {src['share']:.4%}")
    print(f"oversampled: descending-sort {len(result['descending'])} docs x{DESC_MULT}, "
          f"late-edit {len(result['late_edit'])} docs x{EDIT_MULT}")
    print(f"bytes/token {manifest['bytes_per_token']} (recomputed from the written stream)")
    for name, hashes in result["heldout_hashes"].items():
        print(f"heldout {name}: sha256 {hashes['source']} == copy {hashes['copy'] == hashes['source']}")
    print("check_manifest and SFTBin both pass on train.bin and the heldout copy")
    return result


if __name__ == "__main__":
    main()
