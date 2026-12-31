"""Chess-vs-Stockfish prototype: does 1-pass move prediction learn planning?

Arms (matched params, same data/steps):
  A chess-LM: board-token transformer -> from/to/promo heads, CE on SF bestmove.
  B chess-LM+legality: A + aux legal/illegal move classifier (BCE, weight 1.0)
    on sampled moves from the same positions. Head used in training only.
Baseline: greedy capture/check/promotion heuristic over legal moves.

Data: biased-random self-play games (capture/promo-biased, check bonus on a
shortlist) seeded from 20 hand-written openings; labels = Stockfish depth 10
(bestmove + eval). Puzzles: constructive corridor-sacrifice pattern (verified
by brute force: no mate-in-1, forced mate on move 2 vs every defence) and then
Stockfish depth-12 score must be mate-in-2. No production code touched.

Run (CPU only):
  PYTHONPATH=/tmp/opencode/chess_site .venv/bin/python tools/chess_proto.py gen
  PYTHONPATH=/tmp/opencode/chess_site .venv/bin/python tools/chess_proto.py label --probe 100
  PYTHONPATH=/tmp/opencode/chess_site .venv/bin/python tools/chess_proto.py label --n-train 8000 --n-eval 600
  PYTHONPATH=/tmp/opencode/chess_site .venv/bin/python tools/chess_proto.py puzzles
  PYTHONPATH=/tmp/opencode/chess_site .venv/bin/python tools/chess_proto.py train-eval --steps 2000
  PYTHONPATH=/tmp/opencode/chess_site .venv/bin/python tools/chess_proto.py transfer
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, "/tmp/opencode/chess_site")  # python-chess, local install
import chess
import chess.engine

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "chess_proto"
OUT.mkdir(parents=True, exist_ok=True)

OPENINGS = [
    "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6",
    "e2e4 e7e5 g1f3 b8c6 f1c4 g8f6 d2d4 e5d4",
    "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6",
    "e2e4 c7c6 d2d4 d7d5 b1c3 d5e4 c3e4 g8f6",
    "e2e4 e7e6 d2d4 d7d5 b1c3 g8f6 e4e5 f6d7",
    "d2d4 d7d5 c2c4 e7e6 b1c3 g8f6 c1g5 f8e7",
    "d2d4 g8f6 c2c4 e7e6 g1f3 d7d5 g2g3 f8e7",
    "d2d4 f7f5 g1f3 g8f6 g2g3 e7e6 f1g2 f8e7",
    "c2c4 e7e5 b1c3 b8c6 g2g3 g7g6 f1g2 f8g7",
    "g1f3 d7d5 g2g3 g8f6 f1g2 e7e6 d2d4 f8e7",
    "e2e4 e7e5 f1c4 g8f6 d2d3 f8c5 c2c3 d7d5",
    "e2e4 c7c5 c2c3 g8f6 e4e5 f6d5 d2d4 c5d4",
    "d2d4 d7d5 c1f4 g8f6 e2e3 e7e6 g1f3 f8e7",
    "e2e4 g7g6 d2d4 f8g7 b1c3 d7d6 g1f3 g8f6",
    "e2e4 d7d6 d2d4 g8f6 b1c3 g7g6 f2f4 c7c6",
    "g1f3 d7d5 d2d4 g8f6 c2c4 c7c6 b1c3 e7e6",
    "e2e4 e7e6 d2d4 d7d5 e4d5 e6d5 g1f3 b8c6",
    "c2c4 c7c5 b1c3 b8c6 g2g3 g7g6 f1g2 f8g7",
    "d2d4 g7g6 e2e4 f8g7 b1c3 d7d6 g1f3 e7e5",
    "e2e4 a7a6 d2d4 g8f6 b1c3 d7d5 e4e5 f6e4",
]


def sf_path(cli: str | None) -> str:
    if cli:
        return cli
    import shutil
    return shutil.which("stockfish") or "/tmp/opencode/stockfish_bin/stockfish/stockfish-linux-x86-64-universal"


def biased_move(board: chess.Board, rng: random.Random) -> chess.Move:
    legal = list(board.legal_moves)
    cand = legal[:]
    rng.shuffle(cand)
    short = cand[:8] + [m for m in legal if board.is_capture(m) or m.promotion]
    weights = []
    for m in legal:
        w = 1.0
        if board.is_capture(m):
            w += 2.5
        if m.promotion:
            w += 3.0
        if m in short and board.gives_check(m):
            w += 1.5
        if board.is_castling(m):
            w += 0.8
        weights.append(w)
    return rng.choices(legal, weights=weights)[0]


def gen_positions(n_target: int, seed: int) -> tuple[list[dict], dict]:
    rng = random.Random(seed)
    out, seen, games = [], set(), 0
    t0 = time.time()
    while len(out) < n_target:
        board = chess.Board()
        opening = rng.choice(OPENINGS).split()
        for u in opening[: rng.randint(2, len(opening))]:
            board.push_uci(u)
        gid = games
        games += 1
        for ply in range(80):
            if board.is_game_over():
                break
            fen = board.fen()
            if fen not in seen:
                seen.add(fen)
                out.append({"fen": fen, "game": gid})
            board.push(biased_move(board, rng))
            if len(out) >= n_target:
                break
    return out, {"games": games, "seconds": round(time.time() - t0, 1), "n": len(out)}


def open_engine(path: str) -> chess.engine.SimpleEngine:
    eng = chess.engine.SimpleEngine.popen_uci(path)
    eng.configure({"Threads": 2, "Hash": 128})
    return eng


def label_one(eng, fen: str, depth: int) -> dict:
    board = chess.Board(fen)
    info = eng.analyse(board, chess.engine.Limit(depth=depth))
    score = info["score"].pov(board.turn)
    return {"fen": fen, "best": info["pv"][0].uci(),
            "eval_cp": score.score(), "mate": score.mate()}


def do_gen(a) -> None:
    pos, meta = gen_positions(a.n, a.seed)
    with open(OUT / "positions.jsonl", "w") as f:
        for p in pos:
            f.write(json.dumps(p) + "\n")
    print("GEN", meta)


def do_label(a) -> None:
    pos = [json.loads(x) for x in open(OUT / "positions.jsonl")]
    train_pool = [p for p in pos if p["game"] % 12 != 0]
    eval_pool = [p for p in pos if p["game"] % 12 == 0]
    rng = random.Random(0)
    rng.shuffle(train_pool); rng.shuffle(eval_pool)
    if a.probe:
        sel = train_pool[: a.probe]
        eng = open_engine(sf_path(a.sf))
        try:
            t0 = time.time()
            for p in sel:
                label_one(eng, p["fen"], a.depth)
            dt = time.time() - t0
            print(f"PROBE n={len(sel)} depth={a.depth} sec={dt:.1f} pos/s={len(sel)/dt:.2f} "
                  f"-> N for 1200s={int(len(sel)/dt*1200)}")
        finally:
            eng.quit()
        return
    sel = ([{"fen": p["fen"], "game": p["game"], "split": "train"} for p in train_pool[: a.n_train]]
           + [{"fen": p["fen"], "game": p["game"], "split": "eval"} for p in eval_pool[: a.n_eval]])
    dest = OUT / "labels.jsonl"
    done = 0
    if dest.exists():
        done = len([json.loads(x) for x in open(dest)])
    eng = open_engine(sf_path(a.sf))
    t0 = time.time()
    try:
        with open(dest, "a") as f:
            for i, p in enumerate(sel):
                if i < done:
                    continue
                r = label_one(eng, p["fen"], a.depth)
                r.update({"game": p["game"], "split": p["split"]})
                f.write(json.dumps(r) + "\n")
                if (i + 1) % 200 == 0:
                    f.flush()
                    print(f"LABELED {i+1}/{len(sel)} elapsed={time.time()-t0:.0f}s "
                          f"pos/s={(i+1-done)/max(time.time()-t0,1e-9):.2f}", flush=True)
    finally:
        eng.quit()
    dt = time.time() - t0
    print(f"LABEL_DONE n={len(sel)} resumed={done} sec={dt:.1f} pos/s={(len(sel)-done)/max(dt,1e-9):.2f}")


# ---------------------------------------------------------------- puzzles
def mate_in_1(board: chess.Board) -> bool:
    for m in board.legal_moves:
        board.push(m)
        ok = board.is_checkmate()
        board.pop()
        if ok:
            return True
    return False


def forced_mate2(board: chess.Board) -> chess.Move | None:
    """Exists a checking first move forcing mate on move 2 vs every reply."""
    for m1 in board.legal_moves:
        is_check = board.gives_check(m1)
        board.push(m1)
        if board.is_checkmate():
            board.pop()
            return m1
        if not is_check:
            board.pop()
            continue
        ok = True
        replies = list(board.legal_moves)
        if not replies:
            ok = False
        for m2 in replies:
            board.push(m2)
            if not mate_in_1(board):
                ok = False
                board.pop()
                break
            board.pop()
        board.pop()
        if ok:
            return m1
    return None


def puzzle_candidates(rng: random.Random):
    """Corridor-sacrifice family, both colours/mirrors, randomized geometry."""
    cands = []
    for white_mates in (True, False):
        for mirror in (False, True):
            kf = chess.square_file(chess.A8 if mirror else chess.H8)
            for qsrc in range(64):
                for rfile_delta in (0,):
                    b = chess.Board(fen=None) if False else chess.Board.empty()
                    def sq(f, r):  # f: 0..7 from a-file (white view), r: 1..8
                        ff = 7 - f if mirror else f
                        return chess.square(ff, r - 1)
                    defcolors = chess.BLACK if white_mates else chess.WHITE
                    def P(piece, f, r):  # victim (defender) pieces
                        b.set_piece_at(sq(f, r), chess.Piece(piece, defcolors))
                    K = chess.KING; Q = chess.QUEEN; R = chess.ROOK; PAWN = chess.PAWN; BP = chess.BISHOP
                    # geometry in white-mating orientation:
                    # victim king h8, pawns g7 h7, defender rook f8, attacker rook f1, queen at qsrc
                    P(K, 7, 8); P(PAWN, 6, 7); P(PAWN, 7, 7)
                    b.set_piece_at(sq(5, 8), chess.Piece(chess.ROOK, chess.WHITE if not white_mates else chess.BLACK))
                    # attacker pieces (colour = mating side)
                    atk = chess.WHITE if white_mates else chess.BLACK
                    b.set_piece_at(sq(5, 1), chess.Piece(chess.ROOK, atk))
                    b.set_piece_at(qsrc if not mirror else chess.square(7 - chess.square_file(qsrc), chess.square_rank(qsrc)),
                                   chess.Piece(chess.QUEEN, atk))
                    # attacker king somewhere harmless far corner
                    b.set_piece_at(sq(0, 1), chess.Piece(chess.KING, atk))
                    b.turn = atk
                    b.castling_rights = 0; b.ep_square = None; b.halfmove_clock = 0; b.fullmove_number = 1
                    if b.is_valid():
                        cands.append(b.copy())
    rng.shuffle(cands)
    return cands


def do_puzzles(a) -> None:
    rng = random.Random(1)
    cands = puzzle_candidates(rng)
    tried = accepted = 0
    out = []
    seen_fen = set()
    attempt = 0
    while len(out) < a.n and attempt < a.n * 30:
        attempt += 1
        b = cands[attempt % len(cands)]
        tried += 1
        # add 0-3 harmless random pawns on empty squares, keep attacks intact-ish
        bb = b.copy()
        if rng.random() < 0.7:
            for _ in range(rng.randint(1, 3)):
                sq = rng.randrange(64)
                if bb.piece_at(sq) is None and chess.square_rank(sq) not in (0, 7):
                    bb.set_piece_at(sq, chess.Piece(chess.PAWN, rng.choice([chess.BLACK, chess.WHITE])))
        if bb.fen() in seen_fen or not bb.is_valid() or mate_in_1(bb):
            continue
        if forced_mate2(bb) is None:
            continue
        seen_fen.add(bb.fen())
        out.append({"fen": bb.fen(), "side": "w" if bb.turn == chess.WHITE else "b"})
        accepted += 1
    # Stockfish depth-12 verify: score must be mate in 2
    eng = open_engine(sf_path(a.sf))
    verified, reject = [], 0
    t0 = time.time()
    try:
        for p in out:
            board = chess.Board(p["fen"])
            info = eng.analyse(board, chess.engine.Limit(depth=12))
            m = info["score"].pov(board.turn).mate()
            if m == 2:
                verified.append(p)
            else:
                reject += 1
    finally:
        eng.quit()
    with open(OUT / "puzzles.jsonl", "w") as f:
        for p in verified:
            f.write(json.dumps(p) + "\n")
    print(f"PUZZLES brute_accepted={accepted} tried={tried} sf12_verified={len(verified)} "
          f"sf_reject={reject} sf_sec={time.time()-t0:.1f}")


# ---------------------------------------------------------------- model
import torch
from torch import nn
from torch.nn import functional as F

PROMOS = ["", "q", "r", "b", "n"]  # index 0 = none


def encode_rows(rows: list[dict]) -> dict:
    n = len(rows)
    pieces = torch.zeros(n, 64, dtype=torch.long)
    meta = torch.zeros(n, 3, dtype=torch.long)
    frm = torch.zeros(n, dtype=torch.long); to = torch.zeros(n, dtype=torch.long)
    promo = torch.zeros(n, dtype=torch.long)
    aux = torch.zeros(n, 6, 3, dtype=torch.long)  # from,to,y per sample
    rng = random.Random(7)
    for i, r in enumerate(rows):
        b = chess.Board(r["fen"])
        for sq in range(64):
            p = b.piece_at(sq)
            if p:
                pieces[i, chess.square_mirror(sq) if False else sq] = \
                    (p.piece_type if p.color == chess.WHITE else p.piece_type + 6)
        cast = 0
        cast |= 1 if b.castling_rights & chess.BB_H1 else 0
        cast |= 2 if b.castling_rights & chess.BB_A1 else 0
        cast |= 4 if b.castling_rights & chess.BB_H8 else 0
        cast |= 8 if b.castling_rights & chess.BB_A8 else 0
        meta[i] = torch.tensor([0 if b.turn == chess.WHITE else 1, cast,
                                (b.ep_square + 1) if b.ep_square is not None else 0])
        mv = chess.Move.from_uci(r["best"])
        frm[i] = mv.from_square; to[i] = mv.to_square
        promo[i] = PROMOS.index(mv.uci()[4] if len(mv.uci()) == 5 else "")
        legal = {m.uci(): m for m in b.legal_moves}
        samples = [(mv.from_square, mv.to_square, 1)]
        legal_moves = list(b.legal_moves)
        rng.shuffle(legal_moves)
        for m in legal_moves[:2]:
            samples.append((m.from_square, m.to_square, 1))
        own = [sq for sq in range(64) if (p := b.piece_at(sq)) and p.color == b.turn]
        tries = 0
        while len(samples) < 5 and tries < 40:
            tries += 1
            f_, t_ = rng.choice(own), rng.randrange(64)
            if chess.Move(f_, t_).uci() not in legal and (f_, t_, 0) not in samples:
                samples.append((f_, t_, 0))
        while len(samples) < 6:
            f_, t_ = rng.randrange(64), rng.randrange(64)
            if chess.Move(f_, t_).uci() not in legal and (f_, t_, 0) not in samples:
                samples.append((f_, t_, 0)); break
        for j, (f_, t_, y) in enumerate(samples[:6]):
            aux[i, j] = torch.tensor([f_, t_, y])
    return {"pieces": pieces, "meta": meta, "from": frm, "to": to, "promo": promo, "aux": aux}


class Block(nn.Module):
    def __init__(self, d: int, heads: int, dff: int):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False); self.proj = nn.Linear(d, d, bias=False)
        self.mlp = nn.Sequential(nn.Linear(d, dff), nn.GELU(), nn.Linear(dff, d))
        self.heads = heads; self.hd = d // heads

    def forward(self, x):
        h = self.ln1(x); bs, s, d = h.shape
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(bs, s, self.heads, self.hd).transpose(1, 2)
        k = k.view(bs, s, self.heads, self.hd).transpose(1, 2)
        v = v.view(bs, s, self.heads, self.hd).transpose(1, 2)
        att = torch.softmax(q @ k.transpose(-1, -2) / self.hd ** 0.5, dim=-1)
        x = x + self.proj((att @ v).transpose(1, 2).reshape(bs, s, d))
        return x + self.mlp(self.ln2(x))


class ChessNet(nn.Module):
    """Board transformer with per-square pointer heads (from/to scored per square)."""

    def __init__(self, arm_legality: bool, d: int = 192, layers: int = 4, heads: int = 6, dff: int = 768):
        super().__init__()
        self.arm_legality = arm_legality
        self.piece_emb = nn.Embedding(13, d); self.sq_emb = nn.Embedding(64, d)
        self.stm_emb = nn.Embedding(2, d); self.cast_emb = nn.Embedding(16, d)
        self.ep_emb = nn.Embedding(65, d); self.meta_pos = nn.Embedding(3, d)
        self.blocks = nn.ModuleList(Block(d, heads, dff) for _ in range(layers))
        self.ln = nn.LayerNorm(d)
        self.from_mlp = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.to_mlp = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.promo_head = nn.Linear(d, 5)
        if arm_legality:
            self.aux = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.d = d

    def encode(self, batch):
        x = self.piece_emb(batch["pieces"]) + self.sq_emb.weight.unsqueeze(0)
        metas = torch.stack([self.stm_emb(batch["meta"][:, 0]),
                             self.cast_emb(batch["meta"][:, 1]),
                             self.ep_emb(batch["meta"][:, 2])], dim=1) + self.meta_pos.weight.unsqueeze(0)
        h = torch.cat([x, metas], dim=1)
        for blk in self.blocks:
            h = blk(h)
        h = self.ln(h)
        return h[:, :64], h.mean(dim=1)

    @staticmethod
    def _gather(sq_h, idx):
        if idx.dim() == 1:
            ix = idx.view(-1, 1, 1).expand(-1, 1, sq_h.size(-1))
            return sq_h.gather(1, ix).squeeze(1)
        ix = idx.unsqueeze(-1).expand(*idx.shape, sq_h.size(-1))
        return sq_h.gather(1, ix).squeeze(-1)

    def heads_out(self, sq_h, pooled, teacher_from=None, teacher_to=None):
        fl = self.from_mlp(sq_h).squeeze(-1)
        f_idx = teacher_from if teacher_from is not None else fl.argmax(dim=-1)
        f_h = self._gather(sq_h, f_idx)
        tl = self.to_mlp(sq_h + f_h.unsqueeze(1)).squeeze(-1)
        t_idx = teacher_to if teacher_to is not None else tl.argmax(dim=-1)
        pl = self.promo_head(f_h + self._gather(sq_h, t_idx))
        return fl, tl, pl, f_idx, t_idx

    def forward(self, batch, teacher_from=None, teacher_to=None):
        sq_h, pooled = self.encode(batch)
        fl, tl, pl, _, _ = self.heads_out(sq_h, pooled, teacher_from, teacher_to)
        out = {"from": fl, "to": tl, "promo": pl}
        if self.arm_legality:
            aux = batch["aux"]  # [B,6,3]
            ac = self._gather(sq_h, aux[..., 0]) + self._gather(sq_h, aux[..., 1]) + pooled.unsqueeze(1)
            out["aux_logit"] = self.aux(ac).squeeze(-1)
        return out

    def predict_uci(self, batch) -> list[str]:
        with torch.no_grad():
            sq_h, pooled = self.encode(batch)
            _, _, _, f_idx, t_idx = self.heads_out(sq_h, pooled)
            _, _, pl, _, _ = self.heads_out(sq_h, pooled, f_idx, t_idx)
            p_idx = pl.argmax(dim=-1)
        return [chess.square_name(f_) + chess.square_name(t_) + PROMOS[p_]
                for f_, t_, p_ in zip(f_idx.tolist(), t_idx.tolist(), p_idx.tolist())]


def heuristic_move(board: chess.Board) -> str:
    vals = {chess.PAWN: 100, chess.KNIGHT: 300, chess.BISHOP: 300, chess.ROOK: 500, chess.QUEEN: 900}
    best, best_key = None, None
    for m in board.legal_moves:
        s = 0
        cap = board.piece_at(m.to_square)
        if cap:
            s += vals.get(cap.piece_type, 0) * 10 - vals.get(board.piece_at(m.from_square).piece_type, 0)
        if board.gives_check(m):
            s += 400
        if m.promotion:
            s += 800 + vals.get(m.promotion, 0)
        key = (s, m.uci())
        if best_key is None or key > best_key:
            best_key, best = key, m
    return best.uci()


def eval_moves(fens: list[str], pred_fn, bests: list[str]) -> dict:
    legal_ok = top1 = 0
    for fen, pred, best in zip(fens, pred_fn, bests):
        b = chess.Board(fen)
        try:
            ok = chess.Move.from_uci(pred) in b.legal_moves
        except Exception:
            ok = False
        legal_ok += bool(ok)
        top1 += (pred == best)
    n = len(fens)
    return {"legal_rate": round(legal_ok / n, 4), "top1": round(top1 / n, 4), "n": n}


def puzzle_solve(fens: list[str], move_fn, eng) -> dict:
    solved = 0
    for fen in fens:
        b = chess.Board(fen)
        try:
            u1 = move_fn(b)
            m1 = chess.Move.from_uci(u1)
            if m1 not in b.legal_moves:
                continue
        except Exception:
            continue
        b.push(m1)
        if b.is_checkmate():
            solved += 1
            continue
        if b.is_game_over():
            continue
        reply = eng.play(b, chess.engine.Limit(depth=10)).move
        b.push(reply)
        if b.is_game_over():
            continue
        try:
            u2 = move_fn(b)
            m2 = chess.Move.from_uci(u2)
            if m2 not in b.legal_moves:
                continue
        except Exception:
            continue
        b.push(m2)
        solved += bool(b.is_checkmate())
    return {"solve_rate": round(solved / max(len(fens), 1), 4), "solved": solved, "n": len(fens)}


def batch_tensors(rows_idx, data):
    return {k: v[rows_idx] for k, v in data.items()}


def do_train_eval(a) -> None:
    torch.set_num_threads(6)
    rows = [json.loads(x) for x in open(OUT / "labels.jsonl")]
    train_rows = [r for r in rows if r["split"] == "train"]
    eval_rows = [r for r in rows if r["split"] == "eval"]
    puzzles = [json.loads(x)["fen"] for x in open(OUT / "puzzles.jsonl")] if (OUT / "puzzles.jsonl").exists() else []
    print(f"DATA train={len(train_rows)} eval={len(eval_rows)} puzzles={len(puzzles)}", flush=True)
    t0 = time.time()
    train_data = encode_rows(train_rows); eval_data = encode_rows(eval_rows)
    ev_fens = [r["fen"] for r in eval_rows]; ev_best = [r["best"] for r in eval_rows]

    heur = eval_moves(ev_fens, [heuristic_move(chess.Board(f)) for f in ev_fens], ev_best)
    print("HEURISTIC", heur, flush=True)

    results = {"heuristic_eval": heur}
    (OUT / "summary.json").write_text(json.dumps(results, indent=1))
    eng = open_engine(sf_path(a.sf))
    try:
        results["heuristic_puzzles"] = puzzle_solve(puzzles, heuristic_move, eng) if puzzles else None
        (OUT / "summary.json").write_text(json.dumps(results, indent=1))
        for arm, legality in (("chess_lm", False), ("chess_lm_legality", True)):
            torch.manual_seed(0)
            model = ChessNet(legality, d=128, layers=3, heads=4, dff=512)
            nparam = sum(p.numel() for p in model.parameters())
            opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.steps)
            n = len(train_rows); bs = 64
            g = torch.Generator().manual_seed(0)
            idx = torch.randperm(n, generator=g)
            ptr = 0; t_arm = time.time()
            for step in range(a.steps):
                if ptr + bs > n:
                    idx = torch.randperm(n, generator=g); ptr = 0
                sel = idx[ptr:ptr + bs]; ptr += bs
                batch = batch_tensors(sel, train_data)
                out = model(batch, teacher_from=batch["from"], teacher_to=batch["to"])
                loss = (F.cross_entropy(out["from"], batch["from"])
                        + F.cross_entropy(out["to"], batch["to"])
                        + 0.5 * F.cross_entropy(out["promo"], batch["promo"]))
                if legality:
                    loss = loss + 1.0 * F.binary_cross_entropy_with_logits(
                        out["aux_logit"], batch["aux"][..., 2].float())
                opt.zero_grad(); loss.backward(); opt.step(); sched.step()
                if (step + 1) % 500 == 0:
                    print(f"{arm} step={step+1}/{a.steps} loss={loss.item():.3f} "
                          f"elapsed={time.time()-t_arm:.0f}s", flush=True)
            model.eval()
            # batched argmax prediction on eval
            preds = []
            with torch.no_grad():
                for i in range(0, len(eval_rows), 256):
                    sel = torch.arange(i, min(i + 256, len(eval_rows)))
                    preds += model.predict_uci(batch_tensors(sel, eval_data))
            ev = eval_moves(ev_fens, preds, ev_best)

            def mfn(board, _m=model):
                r = {"fen": board.fen(), "best": "a1a1"}
                d = encode_rows([r])
                return _m.predict_uci(d)[0]
            pz = puzzle_solve(puzzles, mfn, eng) if puzzles else None
            results[arm] = {"params": nparam, "steps": a.steps, "batch": bs,
                            "train_sec": round(time.time() - t_arm, 1), "eval": ev, "puzzles": pz}
            (OUT / "summary.json").write_text(json.dumps(results, indent=1))
            print(arm, results[arm], flush=True)
    finally:
        eng.quit()
    results["wall_sec_total"] = round(time.time() - t0, 1)
    (OUT / "summary.json").write_text(json.dumps(results, indent=1))
    print("SUMMARY", json.dumps(results))


def masked_scores_for(model, sq_h_i, board: chess.Board) -> dict[str, float]:
    """score(move)=logp(from)+logp(to|from)+logp(promo|from,to); summed, no length norm
    (every move has exactly these 3 terms, promo class includes 'none')."""
    with torch.no_grad():
        logp_from = F.log_softmax(model.from_mlp(sq_h_i).squeeze(-1).float(), dim=-1)
        scores, cache = {}, {}
        for m in board.legal_moves:
            f, t = m.from_square, m.to_square
            p = PROMOS.index(m.uci()[4] if len(m.uci()) == 5 else "")
            if f not in cache:
                f_h = sq_h_i[f]
                cache[f] = (f_h, F.log_softmax(model.to_mlp(sq_h_i + f_h).squeeze(-1).float(), dim=-1))
            f_h, logp_to = cache[f]
            lp = F.log_softmax(model.promo_head(f_h + sq_h_i[t]).float(), dim=-1)
            scores[m.uci()] = (logp_from[f] + logp_to[t] + lp[p]).item()
    return scores


def masked_picks(model, data, rows) -> list[str | None]:
    picks = []
    with torch.no_grad():
        for s in range(0, len(rows), 128):
            sel = torch.arange(s, min(s + 128, len(rows)))
            sq_h, _ = model.encode(batch_tensors(sel, data))
            for j in range(sq_h.shape[0]):
                sc = masked_scores_for(model, sq_h[j], chess.Board(rows[s + j]["fen"]))
                picks.append(max(sc, key=sc.get) if sc else None)
    return picks


def do_masked(a) -> None:
    import statistics
    torch.set_num_threads(6)
    t_all = time.time()
    rows = [json.loads(x) for x in open(OUT / "labels.jsonl")]
    train_rows = [r for r in rows if r["split"] == "train"]
    eval_rows = [r for r in rows if r["split"] == "eval"]
    puzzle_fens = [json.loads(x)["fen"] for x in open(OUT / "puzzles.jsonl")]
    print(f"DATA train={len(train_rows)} eval={len(eval_rows)} puzzles={len(puzzle_fens)}", flush=True)
    train_data = encode_rows(train_rows); eval_data = encode_rows(eval_rows)
    cfg = {"d": 128, "layers": 3, "heads": 4, "dff": 512}
    ckpt = OUT / "chess_lm_legality.pt"
    model = ChessNet(True, **cfg)
    nparam = sum(p.numel() for p in model.parameters())
    trained_sec = None
    if ckpt.exists() and not a.retrain:
        sd = torch.load(ckpt, weights_only=True)
        model.load_state_dict(sd["state_dict"])
        print(f"CHECKPOINT_LOADED {ckpt} params={nparam}", flush=True)
    else:
        torch.manual_seed(0)
        model = ChessNet(True, **cfg)
        nparam = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.steps)
        n, bs = len(train_rows), 64
        g = torch.Generator().manual_seed(0)
        idx = torch.randperm(n, generator=g); ptr = 0; t0 = time.time()
        for step in range(a.steps):
            if ptr + bs > n:
                idx = torch.randperm(n, generator=g); ptr = 0
            sel = idx[ptr:ptr + bs]; ptr += bs
            batch = batch_tensors(sel, train_data)
            out = model(batch, teacher_from=batch["from"], teacher_to=batch["to"])
            loss = (F.cross_entropy(out["from"], batch["from"])
                    + F.cross_entropy(out["to"], batch["to"])
                    + 0.5 * F.cross_entropy(out["promo"], batch["promo"])
                    + F.binary_cross_entropy_with_logits(out["aux_logit"], batch["aux"][..., 2].float()))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            if (step + 1) % 250 == 0:
                print(f"RETRAIN step={step+1}/{a.steps} loss={loss.item():.3f} elapsed={time.time()-t0:.0f}s", flush=True)
        trained_sec = round(time.time() - t0, 1)
        torch.save({"state_dict": model.state_dict(), "config": cfg, "params": nparam, "steps": a.steps}, ckpt)
        print(f"CHECKPOINT_SAVED {ckpt} params={nparam} train_sec={trained_sec}", flush=True)
    model.eval()
    ev_rows = eval_rows[: a.n_mask]
    ev_subset = batch_tensors(torch.arange(len(ev_rows)), eval_data)
    fens = [r["fen"] for r in ev_rows]; bests = [r["best"] for r in ev_rows]
    # masked eval (chunked encode, per-position legal scoring)
    picks, ranks, exceptions = [], [], 0
    with torch.no_grad():
        for s in range(0, len(ev_rows), 128):
            sel = torch.arange(s, min(s + 128, len(ev_rows)))
            sq_h, _ = model.encode(batch_tensors(sel, eval_data))
            for j in range(sq_h.shape[0]):
                r = ev_rows[s + j]
                sc = masked_scores_for(model, sq_h[j], chess.Board(r["fen"]))
                if not sc or r["best"] not in sc:
                    exceptions += 1
                    picks.append(next(iter(sc), "a1a1")); ranks.append(None); continue
                picks.append(max(sc, key=sc.get))
                ranks.append(1 + sum(v > sc[r["best"]] for v in sc.values()))
    legal_ok = sum(chess.Move.from_uci(p) in chess.Board(f).legal_moves for p, f in zip(picks, fens))
    masked_ev = {"legal_rate": round(legal_ok / len(fens), 4),
                 "top1": round(sum(p == b for p, b in zip(picks, bests)) / len(fens), 4),
                 "n": len(fens), "exceptions": exceptions,
                 "mean_rank_best": round(statistics.mean([r for r in ranks if r]), 3) if any(ranks) else None,
                 "median_rank_best": statistics.median([r for r in ranks if r]) if any(ranks) else None}
    unmasked_ev = eval_moves(fens, model.predict_uci(ev_subset), bests)
    print("MASKED_EVAL", masked_ev, flush=True)
    print("UNMASKED_EVAL", unmasked_ev, flush=True)
    # mate-in-2, brute-force adversarial defence (all legal replies must be mated by masked m2)
    prows = [{"fen": f, "best": heuristic_move(chess.Board(f))} for f in puzzle_fens]
    m1s = masked_picks(model, encode_rows(prows), prows)
    solved = [False] * len(puzzle_fens); failed = [False] * len(puzzle_fens); tasks = []
    for i, (fen, u1) in enumerate(zip(puzzle_fens, m1s)):
        b = chess.Board(fen)
        try:
            m1 = chess.Move.from_uci(u1)
            if m1 not in b.legal_moves:
                raise ValueError
        except Exception:
            failed[i] = True; continue
        b.push(m1)
        if b.is_checkmate():
            solved[i] = True; continue
        if b.is_game_over():
            failed[i] = True; continue
        for rep in b.legal_moves:
            b.push(rep); tasks.append((i, b.fen())); b.pop()
    if tasks:
        trows = [{"fen": f, "best": heuristic_move(chess.Board(f))} for _, f in tasks]
        m2s = masked_picks(model, encode_rows(trows), trows)
        bad = set()
        for (i, fen), u2 in zip(tasks, m2s):
            b = chess.Board(fen); ok = False
            try:
                m2 = chess.Move.from_uci(u2)
                if m2 in b.legal_moves:
                    b.push(m2); ok = b.is_checkmate()
            except Exception:
                ok = False
            if not ok:
                bad.add(i)
        for i in range(len(puzzle_fens)):
            if not failed[i] and not solved[i] and i not in bad and any(t[0] == i for t in tasks):
                solved[i] = True
    masked_pz = {"solve_rate": round(sum(solved) / max(len(puzzle_fens), 1), 4), "solved": sum(solved), "n": len(puzzle_fens), "protocol": "brute-force adversarial: all legal replies vs masked m2"}
    # heuristic under same adversarial protocol
    hsolved = 0
    for fen in puzzle_fens:
        b = chess.Board(fen)
        try:
            m1 = chess.Move.from_uci(heuristic_move(b))
            if m1 not in b.legal_moves:
                continue
        except Exception:
            continue
        b.push(m1)
        if b.is_checkmate():
            hsolved += 1; continue
        if b.is_game_over():
            continue
        ok_all = True
        for rep in b.legal_moves:
            b.push(rep)
            try:
                m2 = chess.Move.from_uci(heuristic_move(b))
                good = m2 in b.legal_moves
                if good:
                    b.push(m2); good = b.is_checkmate(); b.pop()
            except Exception:
                good = False
            b.pop()
            if not good:
                ok_all = False; break
        hsolved += bool(ok_all)
    heur_pz_adv = {"solve_rate": round(hsolved / max(len(puzzle_fens), 1), 4), "solved": hsolved, "n": len(puzzle_fens)}
    print("MASKED_PUZZLES", masked_pz, flush=True)
    print("HEURISTIC_PUZZLES_ADVERSARIAL", heur_pz_adv, flush=True)
    results = {"checkpoint": str(ckpt), "params": nparam, "retrained": trained_sec is not None,
               "retrain_sec": trained_sec, "steps": a.steps if trained_sec is not None else None,
               "scoring": "sum logp(from)+logp(to|from)+logp(promo|from,to), no length norm (constant 3 terms)",
               "masked_eval": masked_ev, "unmasked_eval": unmasked_ev,
               "masked_puzzles": masked_pz, "heuristic_puzzles_adversarial": heur_pz_adv,
               "wall_sec": round(time.time() - t_all, 1)}
    (OUT / "masked_summary.json").write_text(json.dumps(results, indent=1))
    print("MASKED_SUMMARY", json.dumps(results))


def do_transfer(a) -> None:
    """Chess-pretrained transformer blocks vs scratch on arithmetic chains."""
    torch.set_num_threads(6)
    rows = [json.loads(x) for x in open(OUT / "labels.jsonl")]
    train_rows = [r for r in rows if r["split"] == "train"][:4000]
    data = encode_rows(train_rows)

    class ArithNet(nn.Module):
        def __init__(self, blocks=None):
            super().__init__()
            self.emb = nn.Embedding(85, 192)
            self.blocks = blocks if blocks is not None else nn.ModuleList(
                Block(192, 6, 768) for _ in range(4))
            self.head = nn.Linear(192, 64)

        def forward(self, ids):
            h = self.emb(ids)
            for blk in self.blocks:
                h = blk(h)
            return self.head(h.mean(dim=1))

    def gen(rng, bs, depth):
        ids = torch.zeros(bs, 2 * depth + 3, dtype=torch.long)
        y = torch.zeros(bs, dtype=torch.long)
        for i in range(bs):
            v = rng.randrange(64); toks = [0, v + 2]
            for _ in range(depth):
                typ = rng.randrange(3)
                arg = rng.randint(2, 5) if typ == 1 else rng.randint(1, 15)
                toks += [66 + typ, 69 + arg]
                v = (v + arg) % 64 if typ == 0 else (v * arg) % 64 if typ == 1 else (v - arg) % 64
            toks.append(1)
            ids[i, :len(toks)] = torch.tensor(toks)
            y[i] = v
        return ids, y

    def run(init_blocks, tag):
        torch.manual_seed(0); rng = random.Random(0)
        model = ArithNet([b for b in init_blocks] if init_blocks is not None else None)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
        for step in range(a.steps):
            ids, y = gen(rng, 64, rng.randint(1, 3))
            loss = F.cross_entropy(model(ids), y)
            opt.zero_grad(); loss.backward(); opt.step()
        rng2 = random.Random(99)
        for dep in (2, 6):
            ids, y = gen(rng2, 512, dep)
            with torch.no_grad():
                acc = (model(ids).argmax(-1) == y).float().mean().item()
            print(f"TRANSFER {tag} depth={dep} acc={acc:.3f}", flush=True)

    torch.manual_seed(0)
    chess_model = ChessNet(False)
    opt = torch.optim.AdamW(chess_model.parameters(), lr=3e-4)
    for step in range(a.steps):
        sel = torch.randint(0, len(train_rows), (64,))
        batch = batch_tensors(sel, data)
        out = chess_model(batch, teacher_from=batch["from"], teacher_to=batch["to"])
        loss = (F.cross_entropy(out["from"], batch["from"]) + F.cross_entropy(out["to"], batch["to"]))
        opt.zero_grad(); loss.backward(); opt.step()
    print("TRANSFER chess pretrain done", flush=True)
    run(chess_model.blocks, "chess_pretrained")
    run(None, "scratch")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["gen", "label", "puzzles", "train-eval", "transfer", "masked"])
    p.add_argument("--n-mask", type=int, default=600)
    p.add_argument("--retrain", action="store_true")
    p.add_argument("--n", type=int, default=45000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--depth", type=int, default=10)
    p.add_argument("--probe", type=int, default=0)
    p.add_argument("--n-train", type=int, default=8000)
    p.add_argument("--n-eval", type=int, default=600)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--sf", default=None)
    a = p.parse_args()
    {"gen": do_gen, "label": do_label, "puzzles": do_puzzles,
     "train-eval": do_train_eval, "transfer": do_transfer, "masked": do_masked}[a.cmd](a)


if __name__ == "__main__":
    main()
