#!/usr/bin/env python3
"""Run budgeted fastchess batches vs SF19, persist cumulative W/D/L and SPRT LLR.

Designed for the chess-evolution pilot: each batch is short (<=~20 min), uses
one-thread engines, and resumes cumulative statistics from the state file.
"""
import argparse
import json
import math
import os
import re
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from sprt_calibrate import llr_counts, lelo_to_score  # noqa: E402


def logistic_llr(w, d, l, elo0, elo1):
    return float(llr_counts(np.array([w]), np.array([d]), np.array([l]), elo0, elo1)[0])


def elo_ci(w, d, l):
    n = w + d + l
    if n == 0:
        return 0.0, 0.0, 0.0
    s = (w + 0.5 * d) / n
    if s <= 0.0 or s >= 1.0:
        return float("-inf") if s <= 0 else float("inf"), 0.0, s
    elo = 400.0 * math.log10(s / (1.0 - s))
    var = ((1.0 - s) ** 2 * w + s * s * l + (0.5 - s) ** 2 * d) / n
    se_s = math.sqrt(max(var, 0.0) / n)
    se_elo = 400.0 / math.log(10.0) * se_s / (s * (1.0 - s))
    return elo, 1.96 * se_elo, s


def parse_summary(path):
    txt = open(path, errors="replace").read()
    ms = re.findall(r"Games:\s*(\d+),\s*Wins:\s*(\d+),\s*Losses:\s*(\d+),\s*Draws:\s*(\d+)", txt)
    if not ms:
        m = re.search(r"Results of .*?\n(?:.*\n)*?Games:\s*(\d+),\s*Wins:\s*(\d+),\s*Losses:\s*(\d+),\s*Draws:\s*(\d+)", txt)
        if m:
            ms = [m.groups()]
    if not ms:
        return None
    g, w, l, d = map(int, ms[-1])
    return w, d, l, g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True)
    ap.add_argument("--binary", required=True)
    ap.add_argument("--opponent", default=os.path.join(ROOT, "bin/stockfish-sf19"))
    ap.add_argument("--games-target", type=int, default=400, help="cumulative total games")
    ap.add_argument("--batch-games", type=int, default=200)
    ap.add_argument("--concurrency", type=int, default=3)
    ap.add_argument("--seedbase", type=int, default=20261225)
    ap.add_argument("--elo1", type=float, default=10.0)
    ap.add_argument("--alpha", type=float, default=0.02)
    ap.add_argument("--beta", type=float, default=0.02)
    ap.add_argument("--time-budget-min", type=float, default=19.0)
    ap.add_argument("--max-batches", type=int, default=100)
    args = ap.parse_args()

    matchdir = os.path.join(ROOT, "results/evo/matches")
    os.makedirs(matchdir, exist_ok=True)
    state_path = os.path.join(matchdir, args.id + ".json")
    state = {"id": args.id, "binary": args.binary, "batches": []}
    if os.path.exists(state_path):
        state = json.load(open(state_path))
    W = sum(b["w"] for b in state["batches"])
    D = sum(b["d"] for b in state["batches"])
    L = sum(b["l"] for b in state["batches"])
    games = W + D + L
    bounds = (math.log(args.beta / (1.0 - args.alpha)), math.log((1.0 - args.beta) / args.alpha))
    start_all = time.time()
    seed_idx = len(state["batches"])

    while games < args.games_target and len(state["batches"]) - seed_idx < args.max_batches:
        rem = args.games_target - games
        bg = min(args.batch_games, rem)
        if bg % 2:
            bg -= 1
        if bg < 2:
            break
        if (time.time() - start_all) / 60.0 > args.time_budget_min:
            print(f"[{args.id}] time budget reached after {games} games", flush=True)
            break
        seed = args.seedbase + seed_idx * 1009
        rounds = bg // 2
        logpath = os.path.join(matchdir, f"{args.id}_b{seed_idx}.log")
        workdir = os.path.join(matchdir, f"work_{args.id}")
        os.makedirs(workdir, exist_ok=True)
        cmd = [
            os.path.join(ROOT, "bin/fastchess"),
            "-engine", f"cmd={os.path.abspath(args.binary)}", "name=Cand",
            "option.Hash=16", "option.Threads=1",
            "-engine", f"cmd={os.path.abspath(args.opponent)}", "name=SF19",
            "option.Hash=16", "option.Threads=1",
            "-each", "tc=2+0.02",
            "-concurrency", str(args.concurrency),
            "-rounds", str(rounds),
            "-games", "2",
            "-openings", f"file={os.path.join(ROOT, 'openings/random4ply_1000.epd')}",
            "format=epd", "order=random",
            "-srand", str(seed),
            "-recover", "-report", "penta=false", "-ratinginterval", "1000",
        ]
        t0 = time.time()
        with open(logpath, "w") as lf:
            rc = subprocess.call(cmd, cwd=workdir, stdout=lf, stderr=subprocess.STDOUT)
        wall = time.time() - t0
        parsed = parse_summary(logpath)
        if rc != 0 or parsed is None:
            print(f"[{args.id}] batch {seed_idx} FAILED rc={rc} parsed={parsed} log={logpath}", flush=True)
            break
        w, d, l, g = parsed
        state["batches"].append({"batch": seed_idx, "seed": seed, "w": w, "d": d, "l": l,
                                 "games": g, "wall_s": round(wall, 1), "concurrency": args.concurrency,
                                 "rc": rc})
        W += w; D += d; L += l; games = W + D + L
        elo, ci, score = elo_ci(W, D, L)
        llr = logistic_llr(W, D, L, 0.0, args.elo1)
        state["W"], state["D"], state["L"], state["games"] = W, D, L, games
        state["elo"], state["ci95"], state["llr"] = elo, ci, llr
        with open(state_path, "w") as f:
            json.dump(state, f, indent=2)
        status = "H1" if llr >= bounds[1] else ("H0" if llr <= bounds[0] else "open")
        print(f"[{args.id}] games={games} WDL={W}/{D}/{L} score={score:.4f} Elo={elo:+.2f}±{ci:.2f} "
              f"LLR={llr:+.2f} ({bounds[0]:.2f},{bounds[1]:.2f}) {status} batch={w}/{d}/{l} "
              f"wall={wall:.0f}s conc={args.concurrency}", flush=True)
        seed_idx += 1
        if status == "H1" or status == "H0":
            break
    # final line
    if games:
        llr = logistic_llr(W, D, L, 0.0, args.elo1)
        elo, ci, score = elo_ci(W, D, L)
        print(f"FINAL {args.id} games={games} WDL={W}/{D}/{L} Elo={elo:+.2f}±{ci:.2f} LLR={llr:+.2f} state={state_path}", flush=True)


if __name__ == "__main__":
    main()
