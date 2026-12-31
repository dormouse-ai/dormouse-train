#!/usr/bin/env python3
"""Sudoku prototype: constraint propagation vs loop models. CPU only.

Why Sudoku: exact rules, verifiable unique solutions, difficulty = givens
count + inference depth (singles -> pairs -> pointing/X-wing -> search).
Loop passes map to propagation rounds; convergence = fixed point. Unlike
arithmetic chains the algorithm is local constraint propagation, testing
whether loops learn that instead of memorizing solutions.

Formats (exact):
- Cells row-major 0..80, digits 0=blank, 1..9.
- Plain LM vocab: 0..9 digits, 10=SEP, 11=BOS, 12=EOS.
  Seq = BOS, puzzle81, SEP, answer81, EOS (165 tok). Loss on answer
  positions whose puzzle cell is blank. Scored one-forward teacher-forced
  argmax over answer positions (spec: one forward over puzzle+answer);
  givens clamped in the output grid.
- Loop vocab: 0..9 (0=unknown). Per pass input = current grid81 (givens
  fixed, committed cells filled, rest 0); shared 4-block transformer emits
  10 logits/cell for all 81 cells (non-autoregressive scratchpad grid).
  Train: P per batch in {1..16}: 85% Geometric(p=0.5) (mean2), 15% Uniform{1..16};
  per-pass CE vs full solution on
  originally-blank cells; between passes commit cells whose argmax equals
  the solution (oracle-filtered commit, detached). Inference: commit cells
  with softmax1..9 >= 0.85; snapshot = committed state + argmax fill.
  Iterate to 32 passes or no new commits.
- Arm3 (candidate-mask scratchpad): NOT RUN unless wall allows (see report).
Solver uniqueness/generation uses a small C helper compiled at runtime
into runs/sudoku_proto/ (pure-Python fallback, node-budgeted).
"""
import argparse, ctypes, hashlib, json, math, os, random, subprocess, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(8)
POP = [bin(i).count("1") for i in range(512)]
RC = [divmod(i, 9) for i in range(81)]
BX = [(r // 3) * 3 + c // 3 for r, c in RC]
RUNS = Path("runs/sudoku_proto")

C_SRC = r"""
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
typedef struct { unsigned char v[81]; unsigned int used[27]; } State;
static unsigned int candmask(const State*s,int i){
  int r=i/9,c=i%9,b=(r/3)*3+c/3;
  return (~(s->used[r]|s->used[9+c]|s->used[18+b])) & 511u;
}
static void assign(State*s,int i,unsigned int bit){
  int r=i/9,c=i%9,b=(r/3)*3+c/3;
  s->v[i]=(unsigned char)(__builtin_ctz(bit)+1);
  s->used[r]|=bit; s->used[9+c]|=bit; s->used[18+b]|=bit;
}
static void dfs(State*s,const unsigned char*guide,int limit,long budget,long*nodes,int*count,int*aborted){
  if(*aborted||*count>=limit) return;
  int progress=1;
  while(progress){
    progress=0;
    for(int i=0;i<81;i++) if(!s->v[i]){
      unsigned int m=candmask(s,i);
      if(!m) return;
      if(__builtin_popcount(m)==1){ assign(s,i,m); progress=1; }
    }
  }
  int best=-1,bestpc=10; unsigned int bestm=0;
  for(int i=0;i<81;i++) if(!s->v[i]){
    unsigned int m=candmask(s,i); int pc=__builtin_popcount(m);
    if(pc<bestpc){bestpc=pc;best=i;bestm=m; if(pc<=1)break;}
  }
  if(best<0){ (*count)++; return; }
  if(++(*nodes)>budget){ *aborted=1; return; }
  unsigned int bits[9]; int nb=0;
  if(guide){ unsigned int g=1u<<(guide[best]-1); if(bestm&g)bits[nb++]=g; }
  for(int d=0;d<9;d++){ unsigned int bit=1u<<d; if((bestm&bit)&&!(guide&&bit==(1u<<(guide[best]-1)))) bits[nb++]=bit; }
  for(int k=0;k<nb;k++){
    State copy=*s; assign(&copy,best,bits[k]);
    dfs(&copy,guide,limit,budget,nodes,count,aborted);
    if(*aborted||*count>=limit) return;
  }
}
int count_solutions(const int*grid,const int*guide,int limit,long budget,long*nodes_out){
  State s; memset(&s,0,sizeof(s));
  unsigned char g[81];
  for(int i=0;i<81;i++){
    g[i]= guide? (unsigned char)guide[i]:0;
    if(grid[i]){
      unsigned int bit=1u<<(grid[i]-1);
      int r=i/9,c=i%9,b=(r/3)*3+c/3;
      if((s.used[r]|s.used[9+c]|s.used[18+b])&bit) return 0;
      assign(&s,i,bit);
    }
  }
  long nodes=0; int count=0,aborted=0;
  dfs(&s, guide?g:NULL, limit, budget, &nodes, &count, &aborted);
  if(nodes_out)*nodes_out=nodes;
  return aborted?-1:count;
}
static uint64_t rng_state;
static uint64_t xr(void){ uint64_t x=rng_state; x^=x>>12; x^=x<<25; x^=x>>27; rng_state=x; return x*0x2545F4914F6CDD1DULL; }
static int fill(State*s){
  int best=-1,bestpc=10; unsigned int bestm=0;
  for(int i=0;i<81;i++) if(!s->v[i]){
    unsigned int m=candmask(s,i); if(!m) return 0;
    int pc=__builtin_popcount(m);
    if(pc<bestpc){bestpc=pc;best=i;bestm=m; if(pc<=1)break;}
  }
  if(best<0) return 1;
  unsigned int bits[9]; int nb=0;
  for(int d=0;d<9;d++){ unsigned int bit=1u<<d; if(bestm&bit)bits[nb++]=bit; }
  for(int k=nb-1;k>0;k--){ int j=(int)(xr()%(uint64_t)(k+1)); unsigned int t=bits[k];bits[k]=bits[j];bits[j]=t; }
  for(int k=0;k<nb;k++){ State copy=*s; assign(&copy,best,bits[k]); if(fill(&copy)){ *s=copy; return 1; } }
  return 0;
}
int gen_completed(int*out,unsigned int seed){
  uint64_t z=(uint64_t)seed+0x9E3779B97F4A7C15ULL;
  z=(z^(z>>30))*0xBF58476D1CE4E5B9ULL; z=(z^(z>>27))*0x94D049BB133111EBULL; z^=z>>31;
  rng_state=z; if(!rng_state)rng_state=1;
  for(int k=0;k<16;k++)(void)xr();
  State s; memset(&s,0,sizeof(s));
  if(!fill(&s)) return 0;
  for(int i=0;i<81;i++) out[i]=s.v[i];
  return 1;
}
"""

_LIB = None

def load_lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    RUNS.mkdir(parents=True, exist_ok=True)
    src, so = RUNS / "sudoku_solver.c", RUNS / "sudoku_solver.so"
    src.write_text(C_SRC)
    subprocess.run(["cc", "-O3", "-shared", "-fPIC", str(src), "-o", str(so)], check=True)
    lib = ctypes.CDLL(str(so.resolve()))
    i_p, l_p = ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_long)
    lib.count_solutions.argtypes = [i_p, i_p, ctypes.c_int, ctypes.c_long, l_p]
    lib.count_solutions.restype = ctypes.c_int
    lib.gen_completed.argtypes = [i_p, ctypes.c_uint]
    lib.gen_completed.restype = ctypes.c_int
    _LIB = lib
    return lib

def _arr81(x):
    return np.ascontiguousarray(np.asarray(x, dtype=np.int32).reshape(81))

def count_solutions(grid, guide=None, limit=2, budget=2_000_000):
    """Solutions capped at limit; -1 = node budget exceeded (C) / fallback."""
    lib = load_lib()
    g = _arr81(grid)
    gd = _arr81(guide) if guide is not None else None
    nodes = ctypes.c_long(0)
    n = lib.count_solutions(g.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        gd.ctypes.data_as(ctypes.POINTER(ctypes.c_int)) if gd is not None else None,
        limit, budget, ctypes.byref(nodes))
    return int(n)

def gen_completed_py(rng):
    grid = [0] * 81; rows = [0] * 9; cols = [0] * 9; boxes = [0] * 9; empt = list(range(81))
    def search(n):
        if n == 81: return True
        best, bestmask, bestpc = -1, 0, 10
        for j in range(n, 81):
            i = empt[j]; r, c = RC[i]
            mask = (~(rows[r] | cols[c] | boxes[BX[i]])) & 511; pc = POP[mask]
            if pc < bestpc: bestpc, best, bestmask = pc, j, mask
            if pc <= 1: break
        if bestpc == 0: return False
        empt[n], empt[best] = empt[best], empt[n]
        i = empt[n]; r, c = RC[i]; b = BX[i]
        cand = [d for d in range(9) if bestmask >> d & 1]; rng.shuffle(cand)
        for d in cand:
            bit = 1 << d; grid[i] = d + 1; rows[r] |= bit; cols[c] |= bit; boxes[b] |= bit
            if search(n + 1): return True
            rows[r] ^= bit; cols[c] ^= bit; boxes[b] ^= bit; grid[i] = 0
        empt[n], empt[best] = empt[best], empt[n]
        return False
    search(0)
    return grid

def gen_completed(seed):
    try:
        lib = load_lib(); out = np.zeros(81, dtype=np.int32)
        if lib.gen_completed(out.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), seed & 0xFFFFFFFF):
            return out.astype(int).tolist()
    except Exception:
        pass
    return gen_completed_py(random.Random(seed))

def valid_grid(g):
    s = set(range(1, 10))
    for k in range(9):
        if {g[k * 9 + j] for j in range(9)} != s: return False
        if {g[j * 9 + k] for j in range(9)} != s: return False
        br, bc = (k // 3) * 3, (k % 3) * 3
        if {g[(br + dr) * 9 + bc + dc] for dr in range(3) for dc in range(3)} != s: return False
    return True

UNITS = ([[r * 9 + c for c in range(9)] for r in range(9)] +
         [[r * 9 + c for r in range(9)] for c in range(9)] +
         [[(br + dr) * 9 + bc + dc for dr in range(3) for dc in range(3)]
          for br in (0, 3, 6) for bc in (0, 3, 6)])

def violations(g):
    """Duplicate excess summed over 27 units (0 iff valid permutation)."""
    tot = 0
    for u in UNITS:
        cnt = [0] * 10
        for i in u: cnt[g[i]] += 1
        tot += sum(max(0, cnt[d] - 1) for d in range(1, 10))
    return tot

def singles_solve(grid):
    """Naked+hidden singles propagation. Returns (solved_grid_or_None, filled_grid)."""
    vals = [0] * 81
    cand = [set(range(1, 10)) for _ in range(81)]
    for i, v in enumerate(grid):
        if v: vals[i] = v; cand[i] = {v}
    def assign(i, d):
        vals[i] = d; cand[i] = {d}
        r, c = RC[i]
        for j in range(81):
            if vals[j] == 0 and (RC[j][0] == r or RC[j][1] == c or BX[j] == BX[i]):
                cand[j].discard(d)
    for i, v in enumerate(grid):
        if v:
            vals[i] = 0; assign(i, v)
    while True:
        progress = False
        for i in range(81):
            if vals[i] == 0 and len(cand[i]) == 1:
                assign(i, next(iter(cand[i]))); progress = True
        for u in UNITS:
            placed = {vals[i] for i in u if vals[i]}
            for d in range(1, 10):
                if d in placed: continue
                spots = [i for i in u if vals[i] == 0 and d in cand[i]]
                if len(spots) == 1:
                    assign(spots[0], d); progress = True
        if not progress: break
    return (vals[:] if all(vals) else None), vals[:]

LEVELS = [44, 40, 38, 37, 34, 30, 27, 24, 23, 22]

def tier_of(givens, singles_ok):
    if givens >= 38: return 1 if singles_ok else 0
    if givens >= 30: return 2
    if givens >= 24: return 3
    return 4

def dig(grid, rng, budget=2_000_000):
    """Remove cells in random order keeping uniqueness; snapshot at LEVELS."""
    p = list(grid); order = list(range(81)); rng.shuffle(order)
    snaps = {}; givens = 81; timeouts = 0
    for cell in order:
        if givens <= 22: break
        saved = p[cell]; p[cell] = 0
        n = count_solutions(p, guide=grid, limit=2, budget=budget)
        if n == -1: timeouts += 1
        if n == 1:
            givens -= 1
            if givens in LEVELS: snaps[givens] = np.array(p, dtype=np.uint8)
        else:
            p[cell] = saved
    return snaps, givens, timeouts

def generate(quotas, seed0, max_digs, label):
    pools = {1: [], 2: [], 3: [], 4: []}
    stats = dict(digs=0, timeouts=0, snap={str(l): 0 for l in LEVELS},
                 t1_reject_nonsingles=0, wall=0.0)
    t0 = time.time(); digs_done = 0
    while digs_done < max_digs and any(len(pools[t]) < quotas.get(t, 0) for t in (1, 2, 3, 4)):
        seed = seed0 + digs_done
        grid = gen_completed(seed)
        assert valid_grid(grid), "generator produced invalid grid"
        snaps, final_g, to = dig(grid, random.Random(seed ^ 0x5DEECE66D))
        stats["timeouts"] += to; digs_done += 1
        sol = np.array(grid, dtype=np.uint8)
        for lvl, pz in snaps.items():
            stats["snap"][str(lvl)] += 1
            g = int((pz > 0).sum())
            if g >= 38:
                solved, _ = singles_solve(pz.tolist())
                if solved is None:
                    stats["t1_reject_nonsingles"] += 1; continue
                t = 1
            else:
                t = tier_of(g, False)
            if t in pools and len(pools[t]) < quotas.get(t, 0) * 3 + 64:
                pools[t].append((pz, sol))
        if digs_done % 200 == 0:
            print(f"[{label}] digs={digs_done} pools=" +
                  str({t: len(pools[t]) for t in pools}) +
                  f" elapsed={time.time()-t0:.0f}s", flush=True)
    stats["digs"] = digs_done; stats["wall"] = round(time.time() - t0, 1)
    rng = random.Random(seed0 ^ 0xABCDEF)
    out = {}
    for t in (1, 2, 3, 4):
        q = quotas.get(t, 0)
        if q == 0: continue
        pool = pools[t][:]
        rng.shuffle(pool)
        sel = pool[:q]
        out[t] = (np.stack([x[0] for x in sel]), np.stack([x[1] for x in sel]))
        stats[f"tier{t}_pool"] = len(pool); stats[f"tier{t}_kept"] = len(sel)
    return out, stats

def cmd_gen(args):
    t0 = time.time()
    train_q = {1: args.train_per_tier, 2: args.train_per_tier, 3: args.train_per_tier}
    test_q = {1: args.test_per_tier, 2: args.test_per_tier, 3: args.test_per_tier, 4: args.test_per_tier}
    train, tr_stats = generate(train_q, args.seed_train, args.max_digs_train, "train")
    test, te_stats = generate(test_q, args.seed_test, args.max_digs_test, "test")
    def pack(d):
        pz = np.concatenate([d[t][0] for t in sorted(d)]).astype(np.uint8)
        sol = np.concatenate([d[t][1] for t in sorted(d)]).astype(np.uint8)
        tier = np.concatenate([np.full(len(d[t][0]), t, dtype=np.uint8) for t in sorted(d)])
        return pz, sol, tier
    tr_pz, tr_sol, tr_t = pack(train); te_pz, te_sol, te_t = pack(test)
    # disjoint completed grids (solution hashes) + uniqueness re-verification sample
    hs_tr = {hashlib.sha256(s.tobytes()).hexdigest() for s in tr_sol}
    hs_te = {hashlib.sha256(s.tobytes()).hexdigest() for s in te_sol}
    overlap = len(hs_tr & hs_te)
    assert overlap == 0, f"solution overlap train/test: {overlap}"
    for pz, sol in list(zip(tr_pz.tolist(), tr_sol.tolist()))[::997] + \
                   list(zip(te_pz.tolist(), te_sol.tolist()))[::97]:
        assert valid_grid(sol) and count_solutions(pz, guide=sol) == 1
    assert all(valid_grid(s.tolist()) for s in list(tr_sol[:50]) + list(te_sol[:50]))
    RUNS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(RUNS / "data.npz", train_pz=tr_pz, train_sol=tr_sol, train_tier=tr_t,
                        test_pz=te_pz, test_sol=te_sol, test_tier=te_t)
    meta = dict(train_stats=tr_stats, test_stats=te_stats,
                n_train_grids=len(hs_tr), n_test_grids=len(hs_te), sol_overlap=overlap,
                wall=round(time.time() - t0, 1),
                tier_counts_train={str(t): int((tr_t == t).sum()) for t in (1, 2, 3)},
                tier_counts_test={str(t): int((te_t == t).sum()) for t in (1, 2, 3, 4)})
    (RUNS / "gen_stats.json").write_text(json.dumps(meta, indent=1))
    # propagation baseline on test
    base = {}
    for t in (1, 2, 3, 4):
        idx = np.where(te_t == t)[0]
        solved = 0
        for i in idx:
            s, _ = singles_solve(te_pz[i].tolist())
            solved += (s is not None and s == te_sol[i].tolist())
        base[f"T{t}"] = round(solved / max(1, len(idx)), 4)
    meta["singles_baseline_test"] = base
    (RUNS / "gen_stats.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1), flush=True)
    print(f"data: {RUNS/'data.npz'} sizeMB={(RUNS/'data.npz').stat().st_size/1e6:.2f}", flush=True)

def cmd_selftest(args):
    t0 = time.time()
    for seed in range(args.n):
        g = gen_completed(12345 + seed)
        assert valid_grid(g)
        assert count_solutions(g) == 1
        snaps, fg, to = dig(g, random.Random(seed))
        for lvl, pz in snaps.items():
            assert count_solutions(pz.tolist(), guide=g) == 1, (seed, lvl)
        print(f"seed={seed} final_givens={fg} snaps={sorted(snaps)} timeouts={to} "
              f"t={time.time()-t0:.2f}s", flush=True)
    print(f"SELFTEST OK n={args.n} wall={time.time()-t0:.1f}s", flush=True)

# ---------------- augmentation ----------------
def rand_cell_perm(rng):
    bands = rng.permutation(3); stacks = rng.permutation(3)
    rows = np.concatenate([b * 3 + rng.permutation(3) for b in bands])
    cols = np.concatenate([b * 3 + rng.permutation(3) for b in stacks])
    idx = np.empty(81, dtype=int)
    for r in range(9):
        for c in range(9):
            idx[r * 9 + c] = rows[r] * 9 + cols[c]
    if rng.random() < 0.5:  # transpose: swap src coords
        idx = np.array([ (i % 9) * 9 + (i // 9) for i in idx])
    return idx

def augment_batch(pz, sol, rng):
    out_p = np.empty_like(pz); out_s = np.empty_like(sol)
    for i in range(len(pz)):
        idx = rand_cell_perm(rng)
        dperm = np.zeros(10, dtype=np.uint8); dperm[1:] = rng.permutation(np.arange(1, 10))
        out_p[i] = dperm[pz[i][idx]]; out_s[i] = dperm[sol[i][idx]]
    return out_p, out_s

# ---------------- models ----------------
D = 256; NHEAD = 4; FF = 512; NBLOCK = 4

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(D); self.qkv = nn.Linear(D, 3 * D); self.out = nn.Linear(D, D)
        self.ln2 = nn.LayerNorm(D); self.fc1 = nn.Linear(D, FF); self.fc2 = nn.Linear(FF, D)
    def forward(self, x, causal=False):
        B, T, _ = x.shape; h = self.ln1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        def r(t): return t.view(B, T, NHEAD, D // NHEAD).transpose(1, 2)
        a = F.scaled_dot_product_attention(r(q), r(k), r(v), is_causal=causal)
        x = x + self.out(a.transpose(1, 2).reshape(B, T, D))
        x = x + self.fc2(F.gelu(self.fc1(self.ln2(x))))
        return x

def make_blocks():
    return nn.ModuleList([Block() for _ in range(NBLOCK)])

class PlainLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok = nn.Embedding(13, D); self.pos = nn.Embedding(165, D)
        self.blocks = make_blocks(); self.ln = nn.LayerNorm(D)
        self.head = nn.Linear(D, 13)
    def forward(self, x):
        h = self.tok(x) + self.pos(torch.arange(x.shape[1], device=x.device))
        for b in self.blocks: h = b(h, causal=True)
        return self.head(self.ln(h))

class LoopModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok = nn.Embedding(10, D); self.pos = nn.Embedding(81, D)
        self.blocks = make_blocks(); self.ln = nn.LayerNorm(D)
        self.head = nn.Linear(D, 10)
    def forward(self, state):  # state: (B,81) digits 0..9
        h = self.tok(state) + self.pos(torch.arange(81, device=state.device))
        for b in self.blocks: h = b(h)
        return self.head(self.ln(h))

def nparams(m): return sum(p.numel() for p in m.parameters())

def save_ckpt(model, name, steps, wall):
    RUNS.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=model.state_dict(), params=nparams(model), steps=int(steps),
                    wall=float(wall)), RUNS / name)

def load_data():
    d = np.load(RUNS / "data.npz")
    return d["train_pz"], d["train_sol"], d["train_tier"], d["test_pz"], d["test_sol"], d["test_tier"]

def train_plain(args):
    pz, sol, tier, *_ = load_data()
    rng = np.random.default_rng(args.seed); torch.manual_seed(args.seed)
    model = PlainLM(); opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.steps; warm = max(1, steps // 20)
    def lr_at(s): return args.lr * min(1.0, (s + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * s / max(1, steps - 1))))
    N = len(pz); order = rng.permutation(N); ptr = 0; t0 = time.time()
    for step in range(steps):
        if ptr + args.batch > N: order = rng.permutation(N); ptr = 0
        idx = order[ptr:ptr + args.batch]; ptr += args.batch
        bp, bs = augment_batch(pz[idx], sol[idx], rng)
        seq = np.empty((len(idx), 165), dtype=np.int64)
        seq[:, 0] = 11; seq[:, 1:82] = bp; seq[:, 82] = 10; seq[:, 83:164] = bs; seq[:, 164] = 12
        x = torch.from_numpy(seq)
        for g in opt.param_groups: g["lr"] = lr_at(step)
        logits = model(x)
        pred = logits[:, 82:163]                      # predicts answer tokens
        tgt = torch.from_numpy(bs.astype(np.int64))
        mask = torch.from_numpy(bp == 0)
        loss = F.cross_entropy(pred[mask], tgt[mask])
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if step % 25 == 0 or step == steps - 1:
            print(f"plain step={step} loss={loss.item():.4f} "
                  f"wall={time.time()-t0:.0f}s ({(time.time()-t0)/max(1,step+1):.2f}s/step)", flush=True)
            save_ckpt(model, "plain.pt", step + 1, time.time() - t0)
    save_ckpt(model, "plain.pt", steps, time.time() - t0)
    print(f"plain done params={nparams(model)} wall={time.time()-t0:.0f}s", flush=True)

def sample_passes(rng):
    ps = np.arange(1, 17); w = 1.0 / ps; w /= w.sum()
    return int(rng.choice(ps, p=w))

def train_loop(args):
    pz, sol, tier, *_ = load_data()
    rng = np.random.default_rng(args.seed); torch.manual_seed(args.seed)
    model = LoopModel(); opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.steps; warm = max(1, steps // 20)
    def lr_at(s): return args.lr * min(1.0, (s + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * s / max(1, steps - 1))))
    N = len(pz); order = rng.permutation(N); ptr = 0; t0 = time.time()
    for step in range(steps):
        if ptr + args.batch > N: order = rng.permutation(N); ptr = 0
        idx = order[ptr:ptr + args.batch]; ptr += args.batch
        bp, bs = augment_batch(pz[idx], sol[idx], rng)
        state = torch.from_numpy(bp.astype(np.int64))
        tgt = torch.from_numpy(bs.astype(np.int64))
        blank = state == 0
        for g in opt.param_groups: g["lr"] = lr_at(step)
        P = int(rng.geometric(0.5)) if rng.random() < 0.85 else int(rng.integers(1, 17))
        P = min(P, 16)
        losses = []
        for _ in range(P):
            logits = model(state)
            losses.append(F.cross_entropy(logits[blank], tgt[blank]))
            with torch.no_grad():
                pred = logits.argmax(-1)
                new = state.clone()
                commit = blank & (pred == tgt)
                new[commit] = tgt[commit]
                if int((new != state).sum()) == 0 or bool((new == tgt).all()):
                    state = new; break
                state = new
        loss = torch.stack(losses).mean()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if step % 25 == 0 or step == steps - 1:
            print(f"loop step={step} P={P} ran={len(losses)} loss={loss.item():.4f} "
                  f"wall={time.time()-t0:.0f}s ({(time.time()-t0)/max(1,step+1):.2f}s/step)", flush=True)
            save_ckpt(model, "loop.pt", step + 1, time.time() - t0)
    save_ckpt(model, "loop.pt", steps, time.time() - t0)
    print(f"loop done params={nparams(model)} wall={time.time()-t0:.0f}s", flush=True)

# ---------------- evaluation ----------------
def eval_plain(model, pz, sol, tier, batch=64):
    # One-forward teacher-forced argmax over answer positions (arm protocol).
    model.eval(); preds = np.zeros_like(sol)
    with torch.no_grad():
        for s in range(0, len(pz), batch):
            bp, bs = pz[s:s + batch], sol[s:s + batch]
            seq = np.empty((len(bp), 165), dtype=np.int64)
            seq[:, 0] = 11; seq[:, 1:82] = bp; seq[:, 82] = 10; seq[:, 83:164] = bs; seq[:, 164] = 12
            logits = model(torch.from_numpy(seq))[:, 82:163].clone()
            logits[:, :, 0] = -1e9; logits[:, :, 10:] = -1e9
            gen = logits.argmax(-1).numpy().astype(np.uint8)
            gen[bp > 0] = bp[bp > 0]  # clamp givens (loop arm fixes givens too)
            preds[s:s + batch] = gen
    return preds

def eval_loop(model, pz, sol, tier, batch=64, tau=0.85, maxp=32):
    model.eval()
    snaps_at = [1, 2, 4, 8, 16, 32]
    snap = {p: np.zeros_like(sol) for p in snaps_at}
    with torch.no_grad():
        for s in range(0, len(pz), batch):
            bp = pz[s:s + batch]
            state = torch.from_numpy(bp.astype(np.int64))
            written = set(); last = None
            for p in range(1, maxp + 1):
                logits = model(state)
                pr = torch.softmax(logits[:, :, 1:], dim=-1)
                conf, am = pr.max(-1); fill = am + 1
                grid = torch.where(state > 0, state, fill).numpy().astype(np.uint8)
                last = grid
                if p in snaps_at:
                    snap[p][s:s + batch] = grid; written.add(p)
                commit = (state == 0) & (conf >= tau)
                new = state.clone(); new[commit] = fill[commit]
                if int((new != state).sum()) == 0: break
                state = new
            for p in snaps_at:  # converged early: later snapshots = last grid
                if p not in written: snap[p][s:s + batch] = last
    return snap

def metrics(preds, sol, tier):
    out = {}
    for t in (1, 2, 3, 4):
        idx = np.where(tier == t)[0]
        if len(idx) == 0: continue
        exact = 0; cell = 0.0; viol = []
        for i in idx:
            ok = valid_grid(preds[i].tolist()) and bool((preds[i] == sol[i]).all())
            exact += ok
            cell += float((preds[i] == sol[i]).mean())
            if not ok: viol.append(violations(preds[i].tolist()))
        out[f"T{t}"] = dict(n=int(len(idx)), exact=round(exact / len(idx), 4),
                            cell=round(cell / len(idx), 4),
                            viol_invalid=round(float(np.mean(viol)), 2) if viol else 0.0,
                            n_invalid=int(len(idx) - exact))
    idx = np.arange(len(sol))
    exact = np.mean([valid_grid(preds[i].tolist()) and bool((preds[i] == sol[i]).all()) for i in idx])
    out["ALL"] = dict(n=int(len(idx)), exact=round(float(exact), 4),
                      cell=round(float((preds == sol).mean()), 4))
    return out

def first_error_stats(preds, sol, pz):
    pos = []
    for i in range(len(sol)):
        if bool((preds[i] == sol[i]).all()): continue
        w = np.where(preds[i] != sol[i])[0]
        pos.append(int(w[0]))
    if not pos: return {}
    pos = np.array(pos)
    return dict(n_invalid=int(len(pos)), first_err_mean=round(float(pos.mean()), 1),
                first_err_median=float(np.median(pos)),
                frac_first27=round(float((pos < 27).mean()), 3),
                frac_first54=round(float((pos < 54).mean()), 3))

def nn_overlap(tr_pz, te_pz, tr_sol, te_sol):
    """Nearest-neighbour given-pattern overlap of test vs train puzzles."""
    tr_given = (tr_pz > 0).astype(np.float32)
    te_given = (te_pz > 0).astype(np.float32)
    ov = te_given @ tr_given.T                      # shared given cells
    nn_best = ov.max(axis=1)
    frac = nn_best / np.maximum(1, te_given.sum(axis=1))
    return dict(nn_given_overlap_mean=round(float(frac.mean()), 4),
                nn_given_overlap_max=round(float(frac.max()), 4),
                sol_hash_overlap=len({hashlib.sha256(s.tobytes()).hexdigest() for s in tr_sol} &
                                     {hashlib.sha256(s.tobytes()).hexdigest() for s in te_sol}))

def cmd_eval(args):
    tr_pz, tr_sol, tr_t, te_pz, te_sol, te_t = load_data()
    plain = PlainLM(); ck_p = torch.load(RUNS / "plain.pt", weights_only=False)
    plain.load_state_dict(ck_p["state"])
    loop = LoopModel(); ck_l = torch.load(RUNS / "loop.pt", weights_only=False)
    loop.load_state_dict(ck_l["state"])
    t0 = time.time()
    pred_p = eval_plain(plain, te_pz, te_sol, te_t)
    t_plain = time.time() - t0; t0 = time.time()
    snaps = eval_loop(loop, te_pz, te_sol, te_t)
    t_loop = time.time() - t0
    res = dict(params=dict(plain=int(ck_p["params"]), loop=int(ck_l["params"])),
               steps=dict(plain=int(ck_p["steps"]), loop=int(ck_l["steps"])),
               train_wall=dict(plain=round(float(ck_p["wall"])), loop=round(float(ck_l["wall"]))),
               eval_wall=dict(plain=round(t_plain, 1), loop=round(t_loop, 1)),
               plain=metrics(pred_p, te_sol, te_t),
               loop_P32=metrics(snaps[32], te_sol, te_t),
               loop_curve={f"P{p}": metrics(snaps[p], te_sol, te_t)["ALL"]["exact"] for p in (1, 2, 4, 8, 16, 32)},
               loop_curve_cell={f"P{p}": metrics(snaps[p], te_sol, te_t)["ALL"]["cell"] for p in (1, 2, 4, 8, 16, 32)},
               loop_curve_T3={f"P{p}": metrics(snaps[p], te_sol, te_t).get("T3", {}).get("exact") for p in (1, 2, 4, 8, 16, 32)},
               loop_first_error=first_error_stats(snaps[32], te_sol, te_pz),
               plain_first_error=first_error_stats(pred_p, te_sol, te_pz),
               nn_overlap=nn_overlap(tr_pz, te_pz, tr_sol, te_sol))
    curve = [res["loop_curve"][f"P{p}"] for p in (1, 2, 4, 8, 16)]
    res["curve_nondec_to_P16_2pt"] = bool(all(curve[i + 1] >= curve[i] - 0.02 for i in range(len(curve) - 1)))
    res["gate_loop_ge_plain_T3_plus15"] = bool(
        res["loop_P32"].get("T3", {}).get("exact", 0) >= res["plain"].get("T3", {}).get("exact", 0) + 0.15)
    res["gate_loop_T2_ge_070"] = bool(res["loop_P32"].get("T2", {}).get("exact", 0) >= 0.70)
    gen = json.loads((RUNS / "gen_stats.json").read_text()) if (RUNS / "gen_stats.json").exists() else {}
    res["gen"] = gen
    (RUNS / "results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1), flush=True)

def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("selftest"); p.add_argument("--n", type=int, default=3); p.set_defaults(f=cmd_selftest)
    p = sub.add_parser("gen")
    p.add_argument("--train-per-tier", type=int, default=2400)
    p.add_argument("--test-per-tier", type=int, default=200)
    p.add_argument("--seed-train", type=int, default=1000003)
    p.add_argument("--seed-test", type=int, default=777000011)
    p.add_argument("--max-digs-train", type=int, default=12000)
    p.add_argument("--max-digs-test", type=int, default=12000)
    p.set_defaults(f=cmd_gen)
    for name in ("train-plain", "train-loop"):
        p = sub.add_parser(name)
        p.add_argument("--steps", type=int, default=2000)
        p.add_argument("--batch", type=int, default=64)
        p.add_argument("--lr", type=float, default=1e-3)
        p.add_argument("--seed", type=int, default=0)
        p.set_defaults(f=train_plain if name == "train-plain" else train_loop)
    p = sub.add_parser("eval"); p.set_defaults(f=cmd_eval)
    args = ap.parse_args()
    args.f(args)

if __name__ == "__main__":
    main()
