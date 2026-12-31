"""Build one flat uint16 pretraining stream from the ten corpus-v3 components.

The trainer reads one file and picks windows from `(seed, step)` alone (TokenBin), so
a weighted multi-source mix has to exist on disk as an interleaved stream. Every token
of every component is used exactly once: each component is cut into 1024-token blocks
(a short tail block last), all blocks are shuffled with one seeded permutation, and
the blocks of each source are copied in source order. Because the components were
built to the target weights, the achieved token shares match them to <0.002 pp.

Disk guard: refuses to write the 1.1 GB output unless free space covers it plus
500 MB, and `--dry-run` prints the plan without writing anything.

    python tools/build_pretrain_v3_stream.py
    python tools/build_pretrain_v3_stream.py --dry-run
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import shutil
from pathlib import Path

import numpy as np

#: Target mix in percent, exactly the task weights; must sum to 100.
WEIGHTS = {
    "web": 15,
    "rus": 6,
    "math_openmath": 19,
    "math_openr1": 9,
    "math_finemath": 5,
    "code": 16,
    "wiki": 12,
    "cosmopedia": 10,
    "chat": 4,
    "agent": 4,
}

#: Tokens per interleaving block: short enough that a 2048-token window sees several.
BLOCK = 1024

#: Free bytes that must remain after the output is written.
MARGIN = 500_000_000

#: Special token ids whose totals must match the component manifests exactly.
SPECIALS = (32768, 32769, 32770, 32771, 32772)


def _sha256_file(path: Path, chunk: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def _plan(data_dir: Path) -> dict[str, object]:
    """Read and cross-check MANIFEST.json; return sources and totals."""
    manifest = json.loads((data_dir / "MANIFEST.json").read_text(encoding="utf-8"))
    target = manifest["mix_target"]
    if set(target) != set(WEIGHTS):
        raise SystemExit(f"weights name {sorted(WEIGHTS)}, manifest has {sorted(target)}")
    if sum(WEIGHTS.values()) != 100:
        raise SystemExit(f"weights sum to {sum(WEIGHTS.values())}, not 100")
    for name, percent in WEIGHTS.items():
        if abs(100.0 * float(target[name]) - percent) > 1e-9:
            raise SystemExit(f"weight {name}={percent} differs from manifest {target[name]}")
    order = list(target)
    components = manifest["components"]
    sources: list[dict[str, object]] = []
    for name in order:
        component = components[name]
        path = data_dir / component["file"]
        tokens = int(component["tokens"])
        if path.stat().st_size != tokens * 2:
            raise SystemExit(f"{path}: size {path.stat().st_size} != {tokens} uint16 tokens")
        if component["dtype"] != "uint16":
            raise SystemExit(f"{name}: dtype {component['dtype']!r} is not uint16")
        sources.append(
            {
                "name": name,
                "component": name,
                "file": component["file"],
                "sha256": component["sha256"],
                "tokens": tokens,
                "bytes_per_token": float(component["bytes_per_token"]),
                "marker_token_counts": component["marker_token_counts"],
                "target_share": float(target[name]),
            }
        )
    total = sum(int(source["tokens"]) for source in sources)
    if total != int(manifest["tokens"]):
        raise SystemExit(f"components sum to {total}, manifest says {manifest['tokens']}")
    return {
        "manifest": manifest,
        "sources": sources,
        "total": total,
        "vocab_size": int(manifest["vocab_size"]),
        "tokenizer_sha": manifest["tokenizer_sha"],
        "source_sha": manifest["sha256"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-dir", type=Path, default=Path("/home/sehaxe/dormouse2/train/data-corpus-v3")
    )
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--block", type=int, default=BLOCK)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    plan = _plan(args.data_dir)
    sources: list[dict[str, object]] = plan["sources"]  # type: ignore[assignment]
    total: int = plan["total"]  # type: ignore[assignment]
    out_path = args.out or args.data_dir / "train.interleaved.bin"
    block = args.block
    if block <= 0:
        raise SystemExit("--block must be > 0")

    blocks_per_source = [(int(source["tokens"]) + block - 1) // block for source in sources]
    total_blocks = sum(blocks_per_source)
    #: One block descriptor per entry, source-major, then one seeded uniform shuffle.
    labels = np.repeat(np.arange(len(sources), dtype=np.uint8), blocks_per_source)
    rng = np.random.default_rng(args.seed)
    block_sources = labels[rng.permutation(total_blocks)]
    counts = {source["name"]: int(source["tokens"]) for source in sources}
    shares = {name: count / total for name, count in counts.items()}
    sum_shares = math.fsum(shares.values())
    max_weight_error = max(
        abs(shares[source["name"]] - float(source["target_share"])) for source in sources
    )
    bytes_per_token = (
        math.fsum(float(s["bytes_per_token"]) * int(s["tokens"]) for s in sources) / total
    )
    out_bytes = total * 2
    free = shutil.disk_usage(out_path.parent if out_path.parent.exists() else args.data_dir).free
    print(
        f"plan: {len(sources)} sources, {total:,} tokens, {out_bytes:,} B, "
        f"{total_blocks:,} blocks x {block} tok, seed {args.seed}"
    )
    print(
        f"shares: sum={sum_shares:.12f} max|achieved-target|={max_weight_error:.3e} "
        f"bytes_per_token={bytes_per_token:.9f}"
    )
    print(
        f"disk: free={free / 1e9:.3f} GB, "
        f"need={out_bytes / 1e9:.3f} GB + {MARGIN / 1e9:.1f} GB margin"
    )

    if abs(sum_shares - 1.0) >= 1e-9 or max_weight_error >= 1e-3:
        raise SystemExit("achieved shares do not reproduce the target weights")
    if args.dry_run:
        print("dry-run: plan only, no file written")
        return
    if free < out_bytes + MARGIN:
        raise SystemExit(
            f"refusing to write {out_bytes / 1e9:.3f} GB: free {free / 1e9:.3f} GB < "
            f"{out_bytes / 1e9:.3f}+{MARGIN / 1e9:.1f} GB; use --dry-run"
        )
    if out_path.exists():
        raise SystemExit(f"{out_path} already exists; refusing to overwrite")

    maps = [
        np.memmap(args.data_dir / str(source["file"]), dtype=np.uint16, mode="r")
        for source in sources
    ]
    for source, array in zip(sources, maps, strict=True):
        if len(array) != int(source["tokens"]):
            raise SystemExit(f"{source['file']}: memmap holds {len(array)} tokens")
    out = np.memmap(out_path, dtype=np.uint16, mode="w+", shape=(total,))
    cursors = [0] * len(sources)
    written = 0
    for source_index in block_sources.tolist():
        start = cursors[source_index]
        length = min(block, int(sources[source_index]["tokens"]) - start)
        if length <= 0:
            raise SystemExit(
                f"source {sources[source_index]['name']} ran out at block {start // block}"
            )
        out[written : written + length] = maps[source_index][start : start + length]
        written += length
        cursors[source_index] = start + length
    if written != total:
        raise SystemExit(f"wrote {written} tokens, planned {total}")
    for source, cursor in zip(sources, cursors, strict=True):
        if cursor != int(source["tokens"]):
            raise SystemExit(f"source {source['name']} consumed {cursor}/{source['tokens']}")
    out.flush()
    del out, maps

    if out_path.stat().st_size != out_bytes:
        raise SystemExit(f"{out_path}: size {out_path.stat().st_size} != {out_bytes}")

    #: Sequential verification pass: sha256, token range, and exact marker counts.
    expected_specials = {
        str(token): sum(int(source["marker_token_counts"][str(token)]) for source in sources)
        for token in SPECIALS
    }
    actual_specials = {str(token): 0 for token in SPECIALS}
    bad = 0
    max_token = -1
    digest = hashlib.sha256()
    with out_path.open("rb") as handle:
        while data := handle.read(8 << 20):
            digest.update(data)
            tokens = np.frombuffer(data, dtype=np.uint16)
            bad += int(np.count_nonzero(tokens >= int(plan["vocab_size"])))
            max_token = max(max_token, int(tokens.max()))
            for token in SPECIALS:
                actual_specials[str(token)] += int(np.count_nonzero(tokens == token))
    if bad:
        raise SystemExit(f"{out_path}: {bad} tokens are outside the vocabulary")
    if actual_specials != expected_specials:
        raise SystemExit(
            f"{out_path}: special counts {actual_specials} != component sums {expected_specials}"
        )
    if actual_specials["32772"] != 0:
        raise SystemExit("retired <|result|> id 32772 occurs in the stream")
    sha256 = digest.hexdigest()

    manifest = {
        "schema": "dormouse-pretrain-stream-v3-interleaved",
        "kind": "pretrain",
        "dtype": "uint16",
        "file": out_path.name,
        "tokens": total,
        "file_bytes": out_bytes,
        "sha256": sha256,
        "bytes_per_token": bytes_per_token,
        "bytes_per_token_method": (
            "token-weighted mean of component manifest bytes_per_token "
            "(UTF-8 text bytes per token, end markers included)"
        ),
        "vocab_size": int(plan["vocab_size"]),
        "tokenizer": "tokenizer32k_special.json",
        "tokenizer_sha": plan["tokenizer_sha"],
        "source_manifest_sha256": _sha256_file(args.data_dir / "MANIFEST.json"),
        "source_concatenation_sha256": plan["source_sha"],
        "seed": args.seed,
        "block_size": block,
        "blocks_total": total_blocks,
        "block_order_encoding": (
            "block_sources_b64: base64 of uint8 source index per output block; "
            "each source's blocks are consumed in source order, last block may be short"
        ),
        "block_sources_b64": base64.b64encode(block_sources.tobytes()).decode("ascii"),
        "weights": {source["name"]: WEIGHTS[source["name"]] for source in sources},
        "weight_units": "percent",
        "sum_weights": sum(WEIGHTS.values()),
        "sum_shares_achieved": sum_shares,
        "max_abs_weight_error": max_weight_error,
        "sources": [
            {
                "name": source["name"],
                "component": source["component"],
                "file": source["file"],
                "sha256": source["sha256"],
                "tokens": source["tokens"],
                "share": shares[source["name"]],
                "share_target": source["target_share"],
                "weight_percent": WEIGHTS[source["name"]],
                "blocks": blocks_per_source[index],
            }
            for index, source in enumerate(sources)
        ],
        "counts": counts,
        "verification": {
            "all_tokens_in_vocab": True,
            "vocab_limit": int(plan["vocab_size"]),
            "max_token_id": max_token,
            "retired_32772_count": actual_specials["32772"],
            "special_token_counts": actual_specials,
            "special_token_counts_expected": expected_specials,
            "all_source_tokens_used_once": True,
        },
    }
    manifest_path = out_path.with_suffix(out_path.suffix + ".json")
    manifest_path.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    print(
        f"wrote {out_path} ({out_bytes:,} B, sha256 {sha256[:16]}...) "
        f"tokens max={max_token} bad={bad} specials={actual_specials}"
    )
    print(f"wrote {manifest_path}")


if __name__ == "__main__":
    main()
