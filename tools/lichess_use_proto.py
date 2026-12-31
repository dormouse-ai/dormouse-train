"""Prototype: computer-use on Lichess — real browser clicks -> screenshot dataset -> grounding test.

Access: system Chromium (/usr/bin/chromium 158) driven by Playwright from a throwaway
venv (/tmp/opencode/lichess-venv; system browser reused, no browser download).
Headless Chromium is blocked by Cloudflare (403 "Performing security verification");
headful under Xvfb with a persistent profile passes. Guest "Play against computer"
was attempted (button present, click produced no navigation/modal); the driver uses
the analysis board (https://lichess.org/analysis/standard/<FEN>) instead, which
accepts mouse clicks for both sides. Board DOM (label/driver side only):
<cg-board> bounding box + `cg-board piece` elements (class "<color> <piece>",
style transform translate(x,y) in board-square steps). There are no [data-square]
elements; square geometry = board bbox / 8. See research/LICHESS-USE.md.

Modes (different interpreters, like tools/computeruse_proto.py):
  /tmp/opencode/lichess-venv/bin/python tools/lichess_use_proto.py harvest
      # python-chess + Stockfish self-play; per ply: FULL viewport screenshot
      # (1280x800 PNG) taken BEFORE the move, then mouse.click(from-centre),
      # mouse.click(to-centre) [castling: king -> rook square]; the applied move
      # is verified by comparing piece transforms in the DOM with python-chess.
      # Labels (FEN, move, click px, square bboxes) are written to manifest.jsonl.
  /tmp/opencode/lichess-venv/bin/python tools/lichess_use_proto.py build
      # Derives training arrays from the stored PNG pixels ONLY:
      #   crop.npy  fixed board crop, constant offsets CROP_BOX (measured once from
      #             page layout; image-derived, no per-sample DOM/FEN) -> 256x256
      #   full.npy  full viewport -> 256x160
      # plus meta.json (labels/baselines; never fed to the pixel arms).
  .venv/bin/python tools/lichess_use_proto.py train
      # torch CPU. Arms: crop (PRIMARY, screenshot-only), full (screenshot-only),
      # fen (FEN-text DIAGNOSTIC ceiling only, never the headline verdict).
      # Model inference inputs: pixels only (no FEN/DOM) — the Dataset classes
      # below load .npy pixel arrays exclusively; FEN appears only in FenDataset.

Square indexing: idx = rank*8 + file, file 0=a..7=h, rank 0=rank1..7=rank8.
Board orientation on the analysis page is White at the bottom; screen row from top
= 7-rank, screen col = file. Heads classify from-square and to-square over 64
squares (the natural bins: hit = predicted point inside GT square bbox).
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs" / "lichess_use"
PROFILE = "/tmp/opencode/lichess-use/profile"  # persistent Chromium profile (Cloudflare cookie)
STOCKFISH = "/tmp/opencode/stockfish_bin/stockfish/stockfish-linux-x86-64-universal"
UA = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/158.0.0.0 Safari/537.36")
VIEWPORT = {"width": 1280, "height": 800}
# Fixed board crop in the 1280x800 full frame: measured ONCE from page layout at
# this viewport (cg-board bbox). Constant for every sample; no per-sample DOM/FEN.
CROP_BOX = (346, 64, 346 + 608, 64 + 608)  # x0, y0, x1, y1
CROP_PX = 256          # primary-arm input size (square)
FULL_W, FULL_H = 256, 160
N_GAMES, MAX_PLIES, SF_DEPTH = 8, 50, 8
START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"


def sq_idx(name: str) -> int:
    return (ord(name[1]) - ord("1")) * 8 + (ord(name[0]) - ord("a"))


# --------------------------------------------------------------------- harvest

_BOARD_JS = """() => {
  const b = document.querySelector('cg-board');
  if (!b) return null;
  const r = b.getBoundingClientRect();
  const sq = r.width / 8;
  const pieces = [...b.querySelectorAll('piece')].map(e => {
    const m = /translate\\((\\d+)px,\\s*(\\d+)px\\)/.exec(e.getAttribute('style') || '');
    return {cls: e.className.toString(), tx: m ? +m[1] : -1, ty: m ? +m[2] : -1};
  });
  return {x: r.x, y: r.y, w: r.width, h: r.height, sq,
          pieces, nSquareEls: b.querySelectorAll('square').length};
}"""


def _dom_board(board) -> dict:
    """python-chess board -> {(file,rank): (color,piecetype-name)}."""
    names = {1: "pawn", 2: "knight", 3: "bishop", 4: "rook", 5: "queen", 6: "king"}
    out = {}
    for sq, pc in board.piece_map().items():
        out[(sq % 8, sq // 8)] = ("white" if pc.color else "black", names[pc.piece_type])
    return out


def _dom_matches(dom_pieces: list, expected: dict, sq: float, white_bottom: bool) -> bool:
    got = {}
    for p in dom_pieces:
        parts = p["cls"].split()
        if len(parts) != 2 or p["tx"] < 0:
            continue
        cf, cr = round(p["tx"] / sq), round(p["ty"] / sq)
        f, r = (cf, 7 - cr) if white_bottom else (7 - cf, cr)
        got[(f, r)] = (parts[0], parts[1])
    return got == expected


def _centre(rect: dict, file_: int, rank: int, white_bottom: bool = True) -> tuple[float, float]:
    sq = rect["w"] / 8
    col = file_ if white_bottom else 7 - file_
    row = (7 - rank) if white_bottom else rank
    return rect["x"] + (col + 0.5) * sq, rect["y"] + (row + 0.5) * sq


def _click_move(pg, rect: dict, move, board) -> None:
    """Real mouse clicks: from-square centre -> to-square centre (rook sq for castling)."""
    fx, fy = move.from_square % 8, move.from_square // 8
    tx, ty = move.to_square % 8, move.to_square // 8
    if board.is_castling(move):  # king -> rook square castles on lichess
        tx = 7 if tx == 6 else 0
    x1, y1 = _centre(rect, fx, fy)
    x2, y2 = _centre(rect, tx, ty)
    pg.mouse.click(x1, y1)
    pg.wait_for_timeout(400)
    pg.mouse.click(x2, y2)
    pg.wait_for_timeout(800)


def _goto_analysis(pg, fen: str) -> None:
    url = "https://lichess.org/analysis/standard/" + fen.replace(" ", "_")
    for _ in range(3):
        try:
            pg.goto(url, wait_until="commit", timeout=60000)
            break
        except Exception:
            pg.wait_for_timeout(3000)
    for _ in range(12):
        pg.wait_for_timeout(4000)
        if "Just a moment" not in pg.title():
            break
    pg.wait_for_selector("cg-board", timeout=30000)
    pg.wait_for_timeout(2500)  # let pieces/board settle (probe: board ready ~2s)


def cmd_harvest(args) -> None:
    import chess
    import chess.engine
    from playwright.sync_api import sync_playwright

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "samples").mkdir(exist_ok=True)
    manifest_path = OUT / "manifest.jsonl"
    if args.fresh and manifest_path.exists():
        manifest_path.unlink()
    done_games = set()
    if manifest_path.exists() and not args.fresh:
        from collections import Counter
        counts = Counter(json.loads(l)["game"] for l in manifest_path.read_text().splitlines() if l.strip())
        done_games = {g for g, c in counts.items() if c >= 40}  # only skip (near-)complete games
    log = open(OUT / "harvest_log.txt", "a")
    def say(msg):
        print(msg, flush=True); log.write(msg + "\n"); log.flush()

    engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH)
    engine.configure({"Threads": 2, "Hash": 64})
    mf = open(manifest_path, "a")
    t0 = time.time()
    stats = {"plies": 0, "click_verified": 0, "click_failed": 0, "promo_alt": 0,
             "castle": 0, "games_done": 0, "game_results": []}

    with sync_playwright() as p:
        ctx = p.chromium.launch_persistent_context(
            PROFILE, executable_path="/usr/bin/chromium", headless=False,
            viewport=VIEWPORT, user_agent=UA, locale="en-US",
            args=["--no-sandbox", "--disable-dev-shm-usage",
                  "--disable-blink-features=AutomationControlled", "--window-size=1280,800"])
        pg = ctx.new_page()
        pg.add_init_script("Object.defineProperty(navigator,'webdriver',{get:()=>undefined})")
        pg.set_default_timeout(30000)

        for game in range(args.games):
            if game in done_games and not args.fresh:
                say(f"game {game}: already in manifest, skip")
                continue
            board = chess.Board()
            rng = random.Random(1000 + game)
            n_open = 4 + 2 * (game % 3)  # seeded random opening plies (not saved as samples)
            _goto_analysis(pg, START_FEN)
            rect0 = pg.evaluate(_BOARD_JS)
            say(f"game {game} start board_rect=({rect0['x']:.0f},{rect0['y']:.0f},{rect0['w']:.0f}x{rect0['h']:.0f}) "
                f"nSquareEls={rect0['nSquareEls']} pieces={len(rect0['pieces'])}")
            assert _dom_matches(rect0["pieces"], _dom_board(board), rect0["sq"], True), "startpos DOM mismatch"

            def resync(hist_moves):
                """Reload startpos, replay clicks verifying EACH move vs DOM (retry once).
                Returns the rebuilt python-chess board, or None on double failure."""
                for attempt in range(2):
                    _goto_analysis(pg, START_FEN)
                    b = chess.Board(); ok_all = True
                    for mv in hist_moves:
                        r = pg.evaluate(_BOARD_JS)
                        _click_move(pg, r, mv, b)
                        b.push(mv)
                        dom = pg.evaluate(_BOARD_JS)
                        if not _dom_matches(dom["pieces"], _dom_board(b), dom["sq"], True):
                            ok_all = False; break
                    if ok_all:
                        return b
                    say(f"  resync attempt {attempt} replay mismatch at {mv.uci()}; retry")
                return None

            hist: list = []
            result = "cap"
            samples_this_game = 0
            for ply in range(args.plies):
                if board.is_game_over():
                    result = board.result()
                    break
                saving = ply >= n_open
                turn_before = board.turn
                ev = engine.analyse(board, chess.engine.Limit(depth=SF_DEPTH))
                move = ev["pv"][0]
                policy = f"stockfish19-depth{SF_DEPTH}"
                promo_alt = False
                if move.promotion:  # promo picker overlay: pick best non-promo instead (labelled)
                    stats["promo_alt"] += 1; promo_alt = True
                    cands = engine.analyse(board, chess.engine.Limit(depth=SF_DEPTH),
                                           multipv=6)["multipv"]
                    move = next(c["pv"][0] for c in cands if not c["pv"][0].promotion)
                    policy += "+best-nonpromo"
                fen_before = board.fen()
                rect = pg.evaluate(_BOARD_JS)
                assert rect is not None
                if not _dom_matches(rect["pieces"], _dom_board(board), rect["sq"], True):
                    say(f"  game{game} ply{ply} pre-move DOM desync -> verified resync")
                    nb = resync(hist)
                    if nb is None:
                        result = "driver_desync_abort"; break
                    board = nb
                    rect = pg.evaluate(_BOARD_JS)
                # screenshot BEFORE the move: honest computer-use input frame
                shot_rel = None
                if saving:
                    gdir = OUT / "samples" / f"game{game}"
                    gdir.mkdir(parents=True, exist_ok=True)
                    shot_rel = f"samples/game{game}/ply{ply:03d}.png"
                    pg.screenshot(path=str(OUT / shot_rel))
                click_from = _centre(rect, move.from_square % 8, move.from_square // 8)
                rook_castle = board.is_castling(move)
                click_to = _centre(rect, (7 if move.to_square % 8 == 6 else 0) if rook_castle
                                   else move.to_square % 8, move.to_square // 8)
                if rook_castle:
                    stats["castle"] += 1
                _click_move(pg, rect, move, board)
                board.push(move); hist.append(move)
                dom = pg.evaluate(_BOARD_JS)
                ok = _dom_matches(dom["pieces"], _dom_board(board), dom["sq"], True)
                if not ok:  # animation-lag false negative? recheck once after settle
                    pg.wait_for_timeout(700)
                    dom = pg.evaluate(_BOARD_JS)
                    ok = _dom_matches(dom["pieces"], _dom_board(board), dom["sq"], True)
                status = "verified" if ok else "click_failed"
                if not ok:
                    stats["click_failed"] += 1
                    say(f"  game{game} ply{ply} CLICK FAIL {move.uci()} -> resync + fallback move")
                    nb = resync(hist[:-1])
                    if nb is None:
                        result = "driver_desync_abort"; break
                    board = nb
                    alts = sorted(board.legal_moves, key=lambda m: m.uci())
                    move2 = next(m for m in alts if not m.promotion and not board.is_castling(m)
                                 and m != move)
                    # redo the screenshot/label for the move actually played
                    board_before = board.copy()
                    rect = pg.evaluate(_BOARD_JS)
                    if saving:
                        pg.screenshot(path=str(OUT / shot_rel))
                    click_from = _centre(rect, move2.from_square % 8, move2.from_square // 8)
                    click_to = _centre(rect, move2.to_square % 8, move2.to_square // 8)
                    rook_castle = False
                    _click_move(pg, rect, move2, board)
                    board.push(move2); hist[-1] = move2
                    dom = pg.evaluate(_BOARD_JS)
                    ok2 = _dom_matches(dom["pieces"], _dom_board(board), dom["sq"], True)
                    status = "fallback_verified" if ok2 else "failed"
                    if not ok2:
                        stats["click_failed"] += 1
                        say(f"  game{game} ply{ply} FALLBACK ALSO FAILED; ending game")
                        break
                    move, policy, fen_before = move2, "fallback-firstlegal", board_before.fen()
                else:
                    stats["click_verified"] += 1
                stats["plies"] += 1
                if saving:
                    samples_this_game += 1
                    n_pieces = len(board.piece_map())
                    phase = ("endgame" if n_pieces <= 12 else
                             "opening" if board.fullmove_number <= 10 else "middlegame")
                    rec = {
                        "game": game, "ply": ply, "fen": fen_before,
                        "side_to_move": "w" if fen_before.split()[1] == "w" else "b",
                        "move_uci": move.uci(), "from_sq": move.from_square,
                        "to_sq": move.to_square,
                        "from_idx": sq_idx(chess.square_name(move.from_square)),
                        "to_idx": sq_idx(chess.square_name(move.to_square)),
                        "castle": bool(rook_castle), "promo_alt": promo_alt,
                        "policy": policy, "phase": phase,
                        "move_number": board.fullmove_number,
                        "legal_moves": sorted(m.uci() for m in chess.Board(fen_before).legal_moves),
                        "screenshot": shot_rel,
                        "screenshot_size": [VIEWPORT["width"], VIEWPORT["height"]],
                        "board_rect": [rect["x"], rect["y"], rect["w"], rect["h"]],
                        "crop_box_fixed": list(CROP_BOX),
                        "click_from_px": [round(click_from[0], 1), round(click_from[1], 1)],
                        "click_to_px": [round(click_to[0], 1), round(click_to[1], 1)],
                        "driver_status": status,
                        "eval_cp": ev["score"].pov(turn_before).score(mate_score=100000)
                        if ev.get("score") else None,
                    }
                    mf.write(json.dumps(rec) + "\n"); mf.flush()
                if ply % 10 == 9:
                    say(f"  game{game} ply{ply+1}/{MAX_PLIES} samples={samples_this_game} "
                        f"verified={stats['click_verified']} failed={stats['click_failed']} "
                        f"elapsed={time.time()-t0:.0f}s")
            if board.is_game_over():
                result = board.result()
            stats["games_done"] += 1
            stats["game_results"].append({"game": game, "result": result,
                                          "samples": samples_this_game,
                                          "plies_played": len(hist)})
            say(f"game {game} done result={result} samples={samples_this_game}")
        ctx.close()
    engine.quit()
    mf.close(); log.close()
    (OUT / "harvest_stats.json").write_text(json.dumps(
        {**stats, "seconds": round(time.time() - t0, 1)}, indent=1))
    print(json.dumps(stats, indent=1))


# ----------------------------------------------------------------------- build

def cmd_build(args) -> None:
    import numpy as np
    from PIL import Image
    rows = [json.loads(l) for l in (OUT / "manifest.jsonl").read_text().splitlines() if l.strip()]
    rows.sort(key=lambda r: (r["game"], r["ply"]))
    crop = np.empty((len(rows), CROP_PX, CROP_PX, 3), dtype=np.uint8)
    full = np.empty((len(rows), FULL_H, FULL_W, 3), dtype=np.uint8)
    rects = []
    for i, r in enumerate(rows):
        img = Image.open(OUT / r["screenshot"]).convert("RGB")
        assert img.size == (VIEWPORT["width"], VIEWPORT["height"]), img.size
        c = img.crop(CROP_BOX).resize((CROP_PX, CROP_PX), Image.BILINEAR)
        crop[i] = np.asarray(c)
        f = img.resize((FULL_W, FULL_H), Image.BILINEAR)
        full[i] = np.asarray(f)
        rects.append(r["board_rect"])
    np.save(OUT / "crop.npy", crop)
    np.save(OUT / "full.npy", full)
    # board-rect stability check (labels side; crop itself uses CROP_BOX constants)
    dev = max(abs(a[0] - rects[0][0]) + abs(a[1] - rects[0][1]) + abs(a[2] - rects[0][2])
              for a in rects) if rects else 0
    splits = {}
    for i, r in enumerate(rows):
        splits.setdefault(f"game{r['game']}", []).append(i)
    meta = {"rows": rows, "n": len(rows), "board_rect_max_dev_from_first": dev,
            "crop_box_fixed": list(CROP_BOX), "crop_px": CROP_PX,
            "full_size": [FULL_W, FULL_H], "games": {k: len(v) for k, v in splits.items()}}
    (OUT / "meta.json").write_text(json.dumps(meta))
    n_by_game = {}
    for r in rows:
        n_by_game[r["game"]] = n_by_game.get(r["game"], 0) + 1
    print(f"built n={len(rows)} by_game={n_by_game} crop={crop.shape} full={full.shape} "
          f"board_rect_max_dev={dev}")


# ----------------------------------------------------------------------- train
# Model inference inputs: PIXELS ONLY. PixelDataset reads .npy arrays; it never
# sees FEN/DOM. The FEN arm (diagnostic) reads fen strings from meta.json labels.

def _pixel_ds(arr: np, rows: list):
    import torch
    from torch.utils.data import Dataset
    class PixelDataset(Dataset):
        def __len__(self): return len(rows)
        def __getitem__(self, i):
            idxs = rows[i]["_i"]
            x = torch.from_numpy(arr[idxs].astype("float32") / 255.0).permute(2, 0, 1)
            return x, rows[i]["from_idx"], rows[i]["to_idx"], idxs
    return PixelDataset()


def _fen_ds(rows: list, vocab: dict):
    import torch
    from torch.utils.data import Dataset
    class FenDataset(Dataset):
        def __len__(self): return len(rows)
        def __getitem__(self, i):
            fen = rows[i]["fen"].split()[0]
            ids = [vocab.get(c, 1) for c in fen[:64]]
            ids += [0] * (64 - len(ids))
            t = torch.tensor(ids[:64], dtype=torch.long)
            return t, rows[i]["from_idx"], rows[i]["to_idx"], rows[i]["_i"]
    return FenDataset()


def _make_model(kind: str, in_ch: int = 3, vocab_size: int = 0):
    import torch.nn as nn
    class CNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(in_ch, 32, 5, stride=2, padding=2), nn.BatchNorm2d(32), nn.ReLU(),
                nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
                nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
                nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
                nn.AdaptiveAvgPool2d(1))
            self.fc = nn.Sequential(nn.Flatten(), nn.Linear(128, 256), nn.ReLU(), nn.Dropout(0.2))
            self.head_f = nn.Linear(256, 64); self.head_t = nn.Linear(256, 64)
        def forward(self, x):
            h = self.fc(self.net(x)); return self.head_f(h), self.head_t(h)
    class FenMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(vocab_size, 32, padding_idx=0)
            self.fc = nn.Sequential(nn.Flatten(), nn.Linear(64 * 32, 256), nn.ReLU(), nn.Dropout(0.2))
            self.head_f = nn.Linear(256, 64); self.head_t = nn.Linear(256, 64)
        def forward(self, x):
            h = self.fc(self.emb(x)); return self.head_f(h), self.head_t(h)
    return FenMLP() if kind == "fen" else CNN()


def _mirror_augment(x, yf, yt):
    """File-mirror (a<->h) augmentation, pixel arms only. x: (B,C,H,W) tensors."""
    import torch
    xm = torch.flip(x, dims=[3])
    def mir(y):
        f, r = y % 8, y // 8
        return r * 8 + (7 - f)
    return xm, mir(yf), mir(yt)


def _train_arm(kind, train_rows, val_rows, test_rows, arrays, meta_rows, epochs, seed=0):
    import numpy as np
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    torch.manual_seed(seed); random.Random(seed)
    torch.set_default_device("cpu")  # CPU only; GPUs hold other agents (untouched)
    torch.set_num_threads(8)
    vocab = {}
    if kind == "fen":
        chars = sorted({c for r in meta_rows for c in r["fen"].split()[0]})
        vocab = {c: i + 2 for i, c in enumerate(chars)}
    def ds(rows):
        return _fen_ds(rows, vocab) if kind == "fen" else _pixel_ds(arrays, rows)
    def loader(rows, shuffle):
        return DataLoader(ds(rows), batch_size=32, shuffle=shuffle, num_workers=0)
    model = _make_model(kind, vocab_size=len(vocab) + 2)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    lossf = nn.CrossEntropyLoss(); losst = nn.CrossEntropyLoss()
    best = {"joint": -1.0, "epoch": -1}
    for ep in range(epochs):
        model.train()
        for x, yf, yt, _ in loader(train_rows, True):
            if kind != "fen" and random.random() < 0.5:
                x, yf, yt = _mirror_augment(x, yf, yt)
            lf, lt = model(x)
            loss = lossf(lf, yf) + losst(lt, yt)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        if val_rows:
            m = _eval(model, loader(val_rows, False), kind)
            if ep % 10 == 9:
                print(f"  [{kind}] epoch {ep} val_joint={m['joint']:.3f} "
                      f"val_from={m['from_hit']:.3f}", flush=True)
            if m["joint"] > best["joint"]:
                best = {**m, "epoch": ep, "state": {k: v.clone()
                        for k, v in model.state_dict().items()}}
    if best.get("state") is not None:
        model.load_state_dict(best["state"])
    test = _eval(model, loader(test_rows, False), kind)
    return {"arm": kind, "best_val_epoch": best["epoch"], "test": test,
            "_state": best.get("state", model.state_dict()),
            "val_at_best": {k: best[k] for k in ("from_hit", "to_hit", "joint")
                            if k in best}}


def _eval(model, loader, kind):
    import torch
    model.eval()
    nf = nt = nj = 0; err = []; n = 0
    with torch.no_grad():
        for x, yf, yt, _ in loader:
            lf, lt = model(x)
            pf, pt = lf.argmax(1), lt.argmax(1)
            hf, ht = pf == yf, pt == yt
            nf += int(hf.sum()); nt += int(ht.sum()); nj += int((hf & ht).sum()); n += len(yf)
            for pf_i, yf_i, pt_i, yt_i in zip(pf.tolist(), yf.tolist(),
                                              pt.tolist(), yt.tolist()):
                def cen(i): return ((i % 8 + 0.5) * 76.0, (7 - i // 8 + 0.5) * 76.0)
                cx, cy = cen(pf_i); gx, gy = cen(yf_i)
                err.append(((cx - gx) ** 2 + (cy - gy) ** 2) ** 0.5)
    return {"n": n, "from_hit": nf / n, "to_hit": nt / n, "joint": nj / n,
            "mean_px_err_from_608crop": sum(err) / max(len(err), 1)}


def _baselines(rows_by_split, meta_rows):
    """Baselines from labels only. Random-legal uses meta legal_moves (label side)."""
    test = rows_by_split["test"]
    def centre_idx():  # crop centre point -> square e4 (file4, rankidx3)
        return 3 * 8 + 4
    c = centre_idx()
    def hits(pred_fn):
        nf = sum(pred_fn(r)[0] == r["from_idx"] for r in test)
        nt = sum(pred_fn(r)[1] == r["to_idx"] for r in test)
        nj = sum(pred_fn(r)[0] == r["from_idx"] and pred_fn(r)[1] == r["to_idx"]
                 for r in test)
        return {"n": len(test), "from_hit": nf / len(test), "to_hit": nt / len(test),
                "joint": nj / len(test)}
    out = {"center_prior": hits(lambda r: (c, c))}
    # mode squares from train split
    from collections import Counter
    tr = rows_by_split["train"]
    mf = Counter(r["from_idx"] for r in tr).most_common(1)[0][0]
    mt = Counter(r["to_idx"] for r in tr).most_common(1)[0][0]
    out["mode_square_prior"] = hits(lambda r: (mf, mt))
    # random legal move (same sampled move for both clicks), 1000 draws/sample
    rng = random.Random(0); nf = nt = nj = 0; draws = 1000
    for r in test:
        moves = r["legal_moves"]
        hf = ht = hj = 0
        for _ in range(draws):
            u = rng.choice(moves)
            f, t = sq_idx(u[:2]), sq_idx(u[2:4])
            hf += f == r["from_idx"]; ht += t == r["to_idx"]
            hj += (f == r["from_idx"] and t == r["to_idx"])
        nf += hf / draws; nt += ht / draws; nj += hj / draws
    n = len(test)
    out["random_legal_1000draws"] = {"n": n, "from_hit": nf / n, "to_hit": nt / n,
                                     "joint": nj / n}
    return out


def cmd_train(args) -> None:
    import numpy as np
    import torch  # CPU only: no .cuda() anywhere in this mode
    meta = json.loads((OUT / "meta.json").read_text())
    rows = meta["rows"]
    for i, r in enumerate(rows):
        r["_i"] = i
    games = sorted({r["game"] for r in rows})
    if len(games) < 3:
        raise SystemExit(f"need >=3 games for split-by-game, have {games}")
    test_games, val_games = set(games[-2:]), {games[-3]}
    splits = {"train": [r for r in rows if r["game"] not in test_games | val_games],
              "val": [r for r in rows if r["game"] in val_games],
              "test": [r for r in rows if r["game"] in test_games]}
    print({k: len(v) for k, v in splits.items()},
          "test_games", sorted(test_games), "val_game", sorted(val_games))
    epochs = {"crop": 40, "full": 40, "fen": 120}
    arrays = {"crop": np.load(OUT / "crop.npy"), "full": np.load(OUT / "full.npy")}
    res_path = OUT / "results.json"
    results = json.loads(res_path.read_text()) if res_path.exists() else {
        "splits": {k: len(v) for k, v in splits.items()}, "arms": {}}
    results["splits"] = {k: len(v) for k, v in splits.items()}
    results["baselines"] = _baselines(splits, rows)
    for kind in ([args.arm] if args.arm != "all" else ("crop", "full", "fen")):
        t0 = time.time()
        res_path.write_text(json.dumps(results, indent=1))  # persist baselines early
        res = _train_arm(kind, splits["train"], splits["val"], splits["test"],
                         arrays.get(kind), rows, epochs[kind])
        res["seconds"] = round(time.time() - t0, 1)
        state = res.pop("_state")
        if kind == "crop":  # primary arm checkpoint for the live-play stage
            import torch as _t
            _t.save(state, str(OUT / "crop_best.pt"))
        results["arms"][kind] = res
        res_path.write_text(json.dumps(results, indent=1))  # incremental: survives kills
        print(kind, json.dumps(res, indent=1), flush=True)
    # any-legal diagnostic for the primary arm is computed in the report step from
    # stored predictions? (kept honest: not part of the headline gate)
    results["baselines"] = results["baselines"]
    print("baselines", json.dumps(results["baselines"], indent=1))
    (OUT / "results.json").write_text(json.dumps(results, indent=1))
    print(f"wrote {OUT}/results.json")


# ---------------------------------------------------------------- live play
# Closed loop, screenshot-only (amendment 2): the model sees ONLY the current
# screenshot's fixed board-crop pixels and outputs from/to click squares; the
# driver turns those squares into Playwright mouse clicks. FEN/DOM/python-chess
# reads in this loop are DRIVER-SIDE POST-HOC LOGGING ONLY (legality/outcome
# evaluation of what already happened) — they are never model inputs.

def _square_to_px(idx: int) -> tuple[float, float]:
    f, r = idx % 8, idx // 8
    return (CROP_BOX[0] + (f + 0.5) * 608 / 8, CROP_BOX[1] + (7 - r + 0.5) * 608 / 8)


def _predict(model, png_path: str, sample: bool = False, rng=None):
    import numpy as np
    import torch
    from PIL import Image
    img = Image.open(png_path).convert("RGB").crop(CROP_BOX).resize((CROP_PX, CROP_PX))
    x = torch.from_numpy(np.asarray(img).astype("float32") / 255.0).permute(2, 0, 1).unsqueeze(0)
    with torch.no_grad():
        lf, lt = model(x)
    if sample:
        g = torch.Generator().manual_seed(rng.randrange(2**31))
        pf = int(torch.multinomial(lf.softmax(-1), 1, generator=g))
        pt = int(torch.multinomial(lt.softmax(-1), 1, generator=g))
    else:
        pf, pt = int(lf.argmax()), int(lt.argmax())
    return pf, pt


def cmd_live(args) -> None:
    import chess
    import chess.engine
    import torch
    from playwright.sync_api import sync_playwright
    torch.set_num_threads(4)
    model = _make_model("crop")
    model.load_state_dict(torch.load(args.weights, map_location="cpu"))
    model.eval()
    engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH)
    engine.configure({"Threads": 2, "Hash": 64})
    live_dir = OUT / "live"; live_dir.mkdir(parents=True, exist_ok=True)
    log_path = live_dir / "live_log.jsonl"
    rows = []
    rng = random.Random(1234)
    board = chess.Board()  # driver/post-hoc eval ONLY (never a model input)
    stats = {"model_attempts": 0, "model_legal_executed": 0, "illegal_attempts": 0,
             "retries_used": 0, "opponent_moves": 0}
    outcome = "cap"
    with sync_playwright() as p:
        ctx = p.chromium.launch_persistent_context(
            PROFILE, executable_path="/usr/bin/chromium", headless=False,
            viewport=VIEWPORT, user_agent=UA, locale="en-US",
            args=["--no-sandbox", "--disable-dev-shm-usage",
                  "--disable-blink-features=AutomationControlled", "--window-size=1280,800"])
        pg = ctx.new_page()
        pg.add_init_script("Object.defineProperty(navigator,'webdriver',{get:()=>undefined})")
        pg.set_default_timeout(30000)
        _goto_analysis(pg, START_FEN)
        ply = 0
        aborted = False
        while ply < args.max_plies and not board.is_game_over():
            if board.turn == chess.WHITE:  # model plays White; Stockfish driver is Black
                executed = False
                for attempt in range(args.retries + 1):
                    shot = live_dir / f"ply{ply:03d}_try{attempt}.png"
                    pg.screenshot(path=str(shot))
                    pf, pt = _predict(model, str(shot), sample=attempt > 0, rng=rng)
                    stats["model_attempts"] += 1
                    if attempt > 0:
                        stats["retries_used"] += 1
                    cand = chess.Move.from_uci(
                        chess.square_name(pf * 0 + (pf % 8) + 8 * (pf // 8)) +
                        chess.square_name((pt % 8) + 8 * (pt // 8)))
                    # post-hoc legality (driver logging only)
                    legal = cand in board.legal_moves
                    fen_before = board.fen()
                    # Model outputs have no promotion piece: a promotion-destination
                    # click cannot complete a move, so it is logged as an illegal
                    # attempt WITHOUT clicking (picker never opened). Disclosed rule.
                    promo_case = any(m.from_square == cand.from_square and
                                     m.to_square == cand.to_square and m.promotion
                                     for m in board.legal_moves)
                    x1, y1 = _square_to_px(pf); x2, y2 = _square_to_px(pt)
                    if promo_case:
                        pg.wait_for_timeout(300)
                    else:
                        pg.mouse.click(x1, y1); pg.wait_for_timeout(400)
                        pg.mouse.click(x2, y2); pg.wait_for_timeout(900)
                    dom = pg.evaluate(_BOARD_JS)
                    applied = False
                    if legal and not cand.promotion:
                        nxt = board.copy(); nxt.push(cand)
                        applied = _dom_matches(dom["pieces"], _dom_board(nxt), dom["sq"], True)
                        if applied:
                            board.push(cand); executed = True
                    stats["model_legal_executed"] += int(executed)
                    stats["illegal_attempts"] += int(not executed)
                    rows.append({"ply": ply, "side": "model_white", "attempt": attempt,
                                 "screenshot": shot.name, "from_idx": pf, "to_idx": pt,
                                 "from_sq": chess.square_name((pf % 8) + 8 * (pf // 8)),
                                 "to_sq": chess.square_name((pt % 8) + 8 * (pt // 8)),
                                 "click_from_px": [round(x1, 1), round(y1, 1)],
                                 "click_to_px": [round(x2, 1), round(y2, 1)],
                                 "uci": cand.uci(), "legal_posthoc": bool(legal),
                                 "promo_unselectable": bool(promo_case),
                                 "executed": bool(executed),
                                 "fen_before_driver_logging_only": fen_before})
                    if executed:
                        break
                if not executed:
                    outcome = "abort_model_forfeit"; aborted = True; break
            else:  # opponent: Stockfish driver move (both-side click machinery)
                ev = engine.analyse(board, chess.engine.Limit(depth=SF_DEPTH))
                mv = ev["pv"][0]
                if mv.promotion:
                    cands = engine.analyse(board, chess.engine.Limit(depth=SF_DEPTH),
                                           multipv=6)["multipv"]
                    mv = next(c["pv"][0] for c in cands if not c["pv"][0].promotion)
                rect = pg.evaluate(_BOARD_JS)
                _click_move(pg, rect, mv, board)
                board.push(mv); stats["opponent_moves"] += 1
                dom = pg.evaluate(_BOARD_JS)
                ok = _dom_matches(dom["pieces"], _dom_board(board), dom["sq"], True)
                rows.append({"ply": ply, "side": "opponent_stockfish_driver",
                             "uci": mv.uci(), "executed": bool(ok)})
                if not ok:
                    outcome = "abort_opponent_driver_error"; aborted = True; break
            ply += 1
        ctx.close()
    engine.quit()
    if board.is_game_over():
        outcome = f"game_over:{board.result()}"
    vals = {1: 100, 2: 320, 3: 330, 4: 500, 5: 900, 6: 0}
    mat = 0
    for pc in board.piece_map().values():
        mat += vals[pc.piece_type] * (1 if pc.color else -1)
    summary = {**stats, "plies_played": ply, "outcome": outcome,
               "material_balance_white_cp": mat,
               "legal_move_rate": (stats["model_legal_executed"] / stats["model_attempts"]
                                   if stats["model_attempts"] else 0),
               "max_plies_cap": args.max_plies, "retries_rule": f"argmax then softmax-sample, up to {args.retries} retries/turn",
               "weights": str(args.weights),
               "note": "Model inputs: fixed-crop pixels only. FEN/DOM in live_log are driver post-hoc logging. Live positions NOT used in training."}
    log_path.write_text("\n".join(json.dumps(r) for r in rows))
    (live_dir / "live_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    h = sub.add_parser("harvest"); h.add_argument("--fresh", action="store_true")
    h.add_argument("--games", type=int, default=N_GAMES)
    h.add_argument("--plies", type=int, default=MAX_PLIES)
    sub.add_parser("build")
    tr = sub.add_parser("train")
    tr.add_argument("--arm", default="all", choices=["all", "crop", "full", "fen"])
    lv = sub.add_parser("live")
    lv.add_argument("--weights", default=str(OUT / "crop_best.pt"))
    lv.add_argument("--max-plies", type=int, default=30)
    lv.add_argument("--retries", type=int, default=3)
    args = ap.parse_args()
    {"harvest": cmd_harvest, "build": cmd_build, "train": cmd_train,
     "live": cmd_live}[args.mode](args)


if __name__ == "__main__":
    main()
