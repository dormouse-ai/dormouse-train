"""Build the post-training stream: the agentic corpus plus the chat corpus.

The run this replaces was 124 steps, two epochs of a 477-document, 253,929-token agent
corpus. At 4 x 1024 that is one epoch per 62 steps, and the corpus was smaller than a
single pretraining shard: a format pass calling itself post-training.

This writes the one flat stream the SFT loader reads: `data-agentic-special/train.bin`
(253,929 tokens, 83,205 supervised) followed by `data-chat/train.bin` (480,205 tokens,
348,444 supervised). Merged: 734,134 tokens, 1,012 documents, 431,649 supervised
(58.8 %), chat 65.41 % of the stream. The generated trajectories extend the same file
later; until they do, the corpus is 265,866 tokens short of the 1M target.

The source manifests record `d0bbee57...`; the tokenizer on disk hashes to
`0eaa43c9...`. The two files are the same vocabulary and merges, re-serialised (same
`vocab` and `merges` digests, same pre-tokenizer/normalizer/decoder), so the recorded
sha is stale metadata, not a different tokenizer. A hash is still not a proof, so the
build checks the data instead: 20 evenly spaced documents per source are decoded and
re-encoded through `tools/sft_encode.py`, the encoder every SFT builder uses, and the
build refuses on the first document whose ids do not come back.

    python tools/build_sft_posttrain.py

Writes `data-posttrain/train.bin` and `.json`. `check_manifest(..., tokenizer=...)` and
`SFTBin.from_tokenizer` both run before the build reports success: the sidecar must
describe this stream, and the mask must supervise exactly the turns the sources count.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from sft_encode import encode_chat  # noqa: E402

from dormouse_train.data.manifest import check_manifest  # noqa: E402
from dormouse_train.data.sft import ASSISTANT, END, SFTBin, assistant_mask, token_bytes  # noqa: E402

#: Documents decoded and re-encoded per source; even spacing spans the whole corpus.
SAMPLES = 20

#: The two corpora in the order they are concatenated. Order is irrelevant to a random
#: window, but it is fixed here so the same inputs cannot produce two different files.
SOURCES = (("agentic-special", "data-agentic-special"), ("chat", "data-chat"))


def read_source(root: Path) -> tuple[np.ndarray, list[int], dict]:
    """Read one built corpus, its per-document lengths and its manifest."""
    meta = json.loads((root / "train.bin.json").read_text())
    ids = np.fromfile(root / "train.bin", dtype=np.dtype(meta.get("dtype", "uint16")))
    if ids.size != meta["tokens"]:
        raise SystemExit(
            f"{root}/train.bin: {ids.size} tokens on disk, manifest says {meta['tokens']}"
        )
    if "documents_meta" in meta:
        lengths = [int(doc["tokens"]) for doc in meta["documents_meta"]]
    else:
        lengths = [int(count) for count in meta["document_lengths"]]
    if sum(lengths) != ids.size:
        raise SystemExit(
            f"{root}/train.bin: document lengths sum to {sum(lengths)}, not {ids.size}"
        )
    return ids, lengths, meta


def round_trip(name: str, ids: np.ndarray, lengths: list[int], tokenizer: Tokenizer) -> list[dict]:
    """Decode and re-encode evenly spaced documents; refuse on the first mismatch."""
    starts = np.cumsum([0, *lengths])
    picks = np.linspace(0, len(lengths) - 1, SAMPLES).round().astype(int)
    rows: list[dict] = []
    for index in picks:
        document = [int(token) for token in ids[starts[index] : starts[index + 1]]]
        text = tokenizer.decode(document, skip_special_tokens=False)
        back = [int(token) for token in encode_chat(tokenizer, text)]
        ok = back == document
        rows.append({"document": int(index), "tokens": len(document), "round_trip": ok})
        if not ok:
            at = next(i for i, (a, b) in enumerate(zip(document, back, strict=False)) if a != b)
            raise SystemExit(
                f"{name} document {index} does not re-encode: token {at} is {document[at]}, "
                f"re-encoded as {back[at]}"
            )
    return rows


def build(tokenizer_path: Path, out: Path) -> dict:
    """Merge the sources, write the stream and its sidecar, and prove both."""
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    parts: list[np.ndarray] = []
    sources: list[dict] = []
    tables: list[tuple[str, list[dict]]] = []
    for name, directory in SOURCES:
        ids, lengths, meta = read_source(ROOT / directory)
        parts.append(ids)
        tables.append((name, round_trip(name, ids, lengths, tokenizer)))
        sources.append(
            {
                "name": name,
                "tokens": int(ids.size),
                "documents": len(lengths),
                "supervised_tokens": int(meta["supervised_tokens"]),
            }
        )
    merged = np.concatenate(parts).astype(np.uint16)
    total = int(merged.size)
    supervised = int(
        assistant_mask(
            merged,
            assistant_ids=tokenizer.encode(ASSISTANT, add_special_tokens=False).ids,
            end_ids=tokenizer.encode(END, add_special_tokens=False).ids,
        ).sum()
    )
    expected = sum(source["supervised_tokens"] for source in sources)
    if supervised != expected:
        raise SystemExit(
            f"the merge supervises {supervised} tokens, the sources count {expected}: "
            "a boundary changed the assistant mask"
        )
    for source in sources:
        #: `share` is the token share in the merged stream; `check_manifest` sums them.
        source["share"] = round(source["tokens"] / total, 9)
    sources[-1]["share"] = round(1.0 - sum(source["share"] for source in sources[:-1]), 9)

    out.mkdir(parents=True, exist_ok=True)
    bin_path = out / "train.bin"
    bin_path.write_bytes(merged.tobytes())
    bytes_per_token = round(token_bytes(tokenizer, merged.tolist()) / total, 6)
    manifest = {
        "label": "posttrain-agentic-chat",
        "kind": "posttrain-sft",
        "format": "render_chat turns, uint16",
        "dtype": "uint16",
        "tokens": total,
        "supervised_tokens": supervised,
        "supervised_fraction": round(supervised / total, 4),
        "documents": sum(source["documents"] for source in sources),
        "bytes_per_token": bytes_per_token,
        "sources": sources,
        "tokenizer": str(tokenizer_path),
        "tokenizer_sha": hashlib.sha256(tokenizer_path.read_bytes()).hexdigest(),
        "built_from": [str(ROOT / directory / "train.bin") for _, directory in SOURCES],
    }
    (out / "train.bin.json").write_text(json.dumps(manifest, indent=1))

    report = check_manifest(bin_path, tokenizer=tokenizer_path)
    if not report.ok:
        raise SystemExit(f"{bin_path} fails its manifest: " + "; ".join(report.violations))
    #: The loader recomputes the mask and checks the sidecar's counts against it; this is
    #: the same constructor the trainer runs before step 0.
    SFTBin.from_tokenizer(bin_path, tokenizer_path)
    return {"manifest": manifest, "tables": tables}


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tokenizer", type=Path, default=ROOT / "tokenizer32k_special.json")
    parser.add_argument("--out", type=Path, default=ROOT / "data-posttrain")
    args = parser.parse_args(argv)

    result = build(args.tokenizer, args.out)
    manifest = result["manifest"]
    for name, rows in result["tables"]:
        print(f"--- {name}: {len(rows)} documents re-encoded")
        for row in rows:
            print(
                f"  doc {row['document']:4d}  {row['tokens']:5d} tokens  "
                f"round-trip {'OK' if row['round_trip'] else 'DIFF'}"
            )
    shares = ", ".join(f"{source['name']} {source['share']:.4%}" for source in manifest["sources"])
    print(
        f"data-posttrain/train.bin: {manifest['tokens']} tokens, "
        f"{manifest['documents']} documents, "
        f"{manifest['supervised_tokens']} supervised ({manifest['supervised_fraction']:.2%}), "
        f"{shares}"
    )
    print(f"bytes/token {manifest['bytes_per_token']}; check_manifest and SFTBin both pass")
    return result


if __name__ == "__main__":
    main()
