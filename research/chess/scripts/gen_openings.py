#!/usr/bin/env python3
"""Generate deterministic random 4-ply opening EPD lines for fastchess."""
import argparse, random, sys
from pathlib import Path
import chess

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--plies", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261224)
    ap.add_argument("--out", default="openings/random4ply_400.epd")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    seen, lines = set(), []
    while len(lines) < a.n:
        b = chess.Board()
        for _ in range(a.plies):
            moves = list(b.legal_moves)
            if not moves:
                break
            b.push(rng.choice(moves))
        if b.is_game_over():
            continue
        epd = " ".join(b.fen().split()[:4])
        if epd not in seen:
            seen.add(epd)
            lines.append(epd)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {len(lines)} openings to {out}")

if __name__ == "__main__":
    main()
