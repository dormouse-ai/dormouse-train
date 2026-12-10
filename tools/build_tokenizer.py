"""Write the atomic tokenizer from a base file and `STRUCTURAL_MARKERS`.

The marker list in `tools/agentic/protocol.py` is the only source of structural tokens. This
script loads the base tokenizer, keeps every row the base already has (so ids never move),
and appends each marker that is not there yet in list order. Adding a marker therefore means
editing one tuple and running one script:

    python tools/build_tokenizer.py

The base is `app/tokenizer32k.json`, the canonical file the corpus builders load: it already
carries `<|user|>`, `<|assistant|>`, `<|end|>`, `<|tool|>` and the dead `<|result|>` row at
32768-32772. The five markers added on top land exactly on 32773-32777, giving 32778 rows,
one past the live 32773-row vocabulary. Never reorder `STRUCTURAL_MARKERS`: its order is the
id order, and a checkpoint reads ids, not names.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "agentic"))

from protocol import STRUCTURAL_MARKERS  # noqa: E402

#: The upstream base: BPE 32768 rows plus the five role/end/result rows through 32772.
DEFAULT_BASE = ROOT.parent / "app" / "tokenizer32k.json"
DEFAULT_OUT = ROOT / "tokenizer32k_atomic.json"


def build(base: Path, out: Path) -> dict[str, object]:
    """Append every missing marker to `base` and save the result at `out`."""
    tokenizer = Tokenizer.from_file(str(base))
    for marker in STRUCTURAL_MARKERS:
        if tokenizer.token_to_id(marker) is None:
            tokenizer.add_special_tokens([marker])
    tokenizer.save(str(out))

    written = Tokenizer.from_file(str(out))
    for marker in STRUCTURAL_MARKERS:
        ids = written.encode(marker, add_special_tokens=False).ids
        if len(ids) != 1 or written.token_to_id(marker) != ids[0]:
            raise SystemExit(f"{marker} is {len(ids)} ids in {out}, not one")
    return {
        "base": str(base),
        "out": str(out),
        "vocab": written.get_vocab_size(with_added_tokens=True),
        "markers": {marker: written.token_to_id(marker) for marker in STRUCTURAL_MARKERS},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    print(json.dumps(build(args.base, args.out), indent=1))


if __name__ == "__main__":
    main()
