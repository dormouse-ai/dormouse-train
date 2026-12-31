#!/usr/bin/env python3
"""SPRT sample-size / false-positive calibration (exact fastchess logistic LLR).

Fastchess `-sprt model=logistic -report penta=false` computes a trinomial
(W/D/L) sequential LLR using the multinomial MLE with fixed expected score
(see fastchess app/src/matchmaking/sprt/sprt.cpp, getLLR_logistic).  This
script reproduces that LLR exactly and simulates SPRT runs from the empirical
SF19 self-play draw rate, with independent games.

Usage:
  python3 scripts/sprt_calibrate.py --wdl 500,630,500 --games-per-hour 16364
  python3 scripts/sprt_calibrate.py --draw-rate 0.63 --runs 1000 --json out.json
"""
import argparse
import json
import math
import time

import numpy as np


def lelo_to_score(elo: float) -> float:
    return 1.0 / (1.0 + 10.0 ** (-elo / 400.0))


def _mle_probs(w, d, l, s: float):
    """Fastchess MLE p0/p1 for trinomial scores [0, 0.5, 1] and mean s."""
    w = np.where(w == 0, 1e-3, w.astype(float))
    d = np.where(d == 0, 1e-3, d.astype(float))
    l = np.where(l == 0, 1e-3, l.astype(float))
    total = w + d + l
    pL, pD, pW = l / total, d / total, w / total
    if abs(s - 0.5) < 1e-12:
        theta = 2.0 * (pW - pL) / np.maximum(pL + pW, 1e-300)
        return np.array([pL / (1.0 - 0.5 * theta), pD, pW / (1.0 + 0.5 * theta)])

    d0, d1, d2 = -s, 0.5 - s, 1.0 - s
    C = (pW + 0.5 * pD) - s
    Q = pL * d0 * d0 + pD * d1 * d1 + pW * d2 * d2
    B = (d0 + d1 + d2) * C - Q
    A = d0 * d1 * d2
    disc = np.maximum(B * B - 4.0 * A * C, 0.0)
    sq = np.sqrt(disc)
    r1 = (-B + sq) / (2.0 * A)
    r2 = (-B - sq) / (2.0 * A)
    tmin, tmax = -1.0 / (1.0 - s), 1.0 / s
    v1 = (r1 > tmin) & (r1 < tmax)
    v2 = (r2 > tmin) & (r2 < tmax)
    both = v1 & v2
    theta = np.where(v1, r1, np.where(v2, r2, 0.0))
    if np.any(both):
        theta = np.where(both & (np.abs(r2) < np.abs(r1)), r2, theta)
    return np.array([
        pL / (1.0 + theta * d0),
        pD / (1.0 + theta * d1),
        pW / (1.0 + theta * d2),
    ])


def llr_counts(w, d, l, elo0: float, elo1: float):
    """Exact fastchess logistic trinomial LLR for arrays of W/D/L counts."""
    wf = np.where(w == 0, 1e-3, w.astype(float))
    df = np.where(d == 0, 1e-3, d.astype(float))
    lf = np.where(l == 0, 1e-3, l.astype(float))
    total = wf + df + lf
    phat = np.array([lf / total, df / total, wf / total])
    p0 = _mle_probs(w, d, l, lelo_to_score(elo0))
    p1 = _mle_probs(w, d, l, lelo_to_score(elo1))
    lpr = np.log(p1) - np.log(p0)
    return total * np.sum(phat * lpr, axis=0)


def simulate(draw_rate, true_elo, elo0, elo1, alpha, beta, runs, max_games, seed):
    lower = math.log(beta / (1.0 - alpha))
    upper = math.log((1.0 - beta) / alpha)
    s_true = lelo_to_score(true_elo)
    p_win = s_true - draw_rate / 2.0
    p_loss = 1.0 - draw_rate - p_win
    if p_win <= 0 or p_loss <= 0:
        raise ValueError(f"invalid WDL probabilities: W={p_win}, D={draw_rate}, L={p_loss}")
    rng = np.random.default_rng(seed)
    W = np.zeros(runs, dtype=np.int64)
    D = np.zeros(runs, dtype=np.int64)
    L = np.zeros(runs, dtype=np.int64)
    active = np.ones(runs, dtype=bool)
    outcome = np.zeros(runs, dtype=np.int8)  # +1 H1, -1 H0, 0 censored
    n_games = np.zeros(runs, dtype=np.int64)
    for step in range(1, max_games + 1):
        idx = np.flatnonzero(active)
        if idx.size == 0:
            break
        u = rng.random(idx.size)
        res = np.where(u < p_win, 1, np.where(u < p_win + draw_rate, 0, -1))
        W[idx] += res == 1
        D[idx] += res == 0
        L[idx] += res == -1
        llr = llr_counts(W[idx], D[idx], L[idx], elo0, elo1)
        hit_hi = llr >= upper
        hit_lo = llr <= lower
        hit = hit_hi | hit_lo
        if np.any(hit):
            hidx = idx[hit]
            outcome[hidx] = np.where(hit_hi[hit], 1, -1)
            n_games[hidx] = step
            active[hidx] = False
    censored = int(active.sum())
    n_games[active] = max_games
    decided = outcome != 0
    acc_h1 = int((outcome == 1).sum())
    acc_h0 = int((outcome == -1).sum())
    return {
        "draw_rate": draw_rate,
        "true_elo": true_elo,
        "elo0": elo0,
        "elo1": elo1,
        "runs": runs,
        "max_games": max_games,
        "lower": lower,
        "upper": upper,
        "accept_h1": acc_h1,
        "accept_h0": acc_h0,
        "censored": censored,
        "false_positive_rate": acc_h1 / runs,
        "power": acc_h1 / runs,
        "median_games_all": float(np.median(n_games)),
        "mean_games_all": float(np.mean(n_games)),
        "median_games_decided": float(np.median(n_games[decided])) if np.any(decided) else None,
        "mean_games_decided": float(np.mean(n_games[decided])) if np.any(decided) else None,
        "p90_games": float(np.percentile(n_games, 90)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wdl", help="W,D,L counts from self-play; sets draw rate")
    ap.add_argument("--draw-rate", type=float)
    ap.add_argument("--games-per-hour", type=float, default=16364.0)
    ap.add_argument("--runs", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261224)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--beta", type=float, default=0.05)
    ap.add_argument("--elos", default="2,5,10")
    ap.add_argument("--max-games", type=int, default=1000000)
    ap.add_argument("--json", help="write full results JSON here")
    a = ap.parse_args()
    if a.wdl:
        w, d, l = [int(x) for x in a.wdl.split(",")]
        draw_rate = d / (w + d + l)
    elif a.draw_rate is not None:
        draw_rate = a.draw_rate
    else:
        ap.error("pass --wdl or --draw-rate")
    elos = [float(x) for x in a.elos.split(",")]
    print(f"draw_rate={draw_rate:.4f} runs={a.runs} bounds=+/-{math.log((1-a.beta)/a.alpha):.3f} games/h={a.games_per_hour:.0f}")
    print(f"{'H1':>4} {'true':>5} {'accH1':>8} {'accH0':>8} {'cens':>5} {'median':>9} {'mean':>9} {'p90':>9} {'hours(mean)':>11}")
    results = []
    for elo1 in elos:
        for true_elo in (0.0, elo1):
            t0 = time.time()
            seed = a.seed + int(elo1 * 100) + (0 if true_elo == 0 else 17)
            r = simulate(draw_rate, true_elo, 0.0, elo1, a.alpha, a.beta, a.runs, a.max_games, seed)
            r["hours_mean"] = r["mean_games_all"] / a.games_per_hour
            r["hours_median"] = r["median_games_all"] / a.games_per_hour
            r["seconds_wall"] = time.time() - t0
            results.append(r)
            print(f"{elo1:4.0f} {true_elo:5.0f} {r['accept_h1']/a.runs:8.3f} {r['accept_h0']/a.runs:8.3f} "
                  f"{r['censored']:5d} {r['median_games_all']:9.0f} {r['mean_games_all']:9.0f} "
                  f"{r['p90_games']:9.0f} {r['hours_mean']:11.2f}  ({r['seconds_wall']:.1f}s)", flush=True)
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"draw_rate": draw_rate, "games_per_hour": a.games_per_hour,
                       "alpha": a.alpha, "beta": a.beta, "results": results}, f, indent=2)
        print(f"wrote {a.json}")


if __name__ == "__main__":
    main()
