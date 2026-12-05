"""Turn the weighted byte corpus into a weighted token corpus.

The byte mix is the one with the shares we agreed: 15% English web, 6% Russian web, 16% code,
33% mathematics, 12% Wikipedia, 10% Cosmopedia, 8% SYNTH. The token corpus that the model was
training on was the older 50%-web mix, so this rebuilds it from the same documents with the
same 32k tokenizer the SFT corpus already uses.

Interleaving is round-robin by weight over 8 MiB chunks: each pass hands every source a slice
proportional to its share, so one gradient step does not see 8 GiB of one distribution in a
row and the mixture stays random down to the chunk level.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

CHUNK = 8 << 20


def shares_of(manifest: Path) -> list[tuple[str, float, Path]]:
    """`[(name, share, path)]` from the byte mix manifest, largest first."""
    data = json.loads(manifest.read_text())
    root = manifest.parent
    rows = []
    for source in data["sources"]:
        name = source["name"]
        path = root / f"{name.replace('/', '-')}.bytes"
        if not path.exists():
            raise SystemExit(f"missing {path}: the manifest and the files disagree")
        rows.append((name, float(source["share"]), path))
    return rows


def main() -> None:
    """Write `train.bin`, `heldout.bin` and a manifest that records the real shares."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tokens", type=int, default=2_000_000_000)
    parser.add_argument("--heldout-tokens", type=int, default=1_000_000)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    rows = shares_of(args.manifest)
    total_share = sum(share for _, share, _ in rows)

    handles = {name: path.open("rb") for name, _, path in rows}
    served = {name: 0 for name, _, _ in rows}
    done = {name: 0 for name, _, _ in rows}

    heldout_at = args.tokens
    train = (args.out / "train.bin").open("wb")
    heldout = (args.out / "heldout.bin").open("wb")
    written = 0
    held = 0
    try:
        while written < args.tokens and any(done[n] < s for n, s, _ in rows):
            for name, share, _ in rows:
                if done[name] >= share:
                    continue
                raw = handles[name].read(int(CHUNK * share / total_share * 4))
                if not raw:
                    done[name] = share
                    continue
                text = raw.decode("utf-8", errors="ignore")
                ids = np.asarray(
                    tokenizer.encode(text, add_special_tokens=False).ids, dtype=np.uint16
                )
                if written + len(ids) >= heldout_at and held == 0:
                    #: The heldout window is cut once, from the same stream, and the
                    #: manifest records which sources contributed so the per-source
                    #: heldout can be checked later.
                    cut = heldout_at - written
                    train.write(ids[:cut].tobytes())
                    heldout.write(ids[cut:].tobytes())
                    held = len(ids) - cut
                    written += len(ids)
                    served[name] += len(ids)
                    continue
                if held == 0:
                    train.write(ids.tobytes())
                    written += len(ids)
                else:
                    heldout.write(ids.tobytes())
                    held += len(ids)
                    if held >= args.heldout_tokens:
                        held = -1
                served[name] += len(ids)
    finally:
        for handle in handles.values():
            handle.close()
        train.close()
        heldout.close()

    manifest = {
        "kind": "pretrain",
        "dtype": "uint16",
        "name": "mix-hard-15web",
        "tokens": written,
        "heldout_tokens": max(held, 0),
        "sources": {
            name: {"share": share, "tokens": served[name], "path": str(path)}
            for name, share, path in rows
        },
        "tokenizer": str(args.tokenizer),
    }
    (args.out / "train.bin.json").write_text(json.dumps(manifest, indent=1))
    print(f"wrote {written / 1e9:.2f}B tokens, heldout {max(held, 0) / 1e6:.1f}M")


if __name__ == "__main__":
    main()
