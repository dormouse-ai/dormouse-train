"""Counterfactual latent world model + planning vs reactive LM (CPU research proto).

Falsifiable claim: a JEPA-style transition model P(latent_{t+1}|latent_t, action)
trained on COUNTERFACTUAL pairs (same state, every action -> its true next state;
loss = latent MSE + decoder grounding CE + within-state contrastive over actions)
generalises compositionally: beam-search planning in latent space (width 8,
goal-latent distance + decoder Hamming tie-break, MPC replan each step) reaches
goals at unseen composition lengths H=6,8 after training only on H<=3, beating a
parameter-matched reactive LM (next-action-token transformer, greedy rollout,
no lookahead) by >=20pts @H6 (and >=0.60 absolute) and >=15pts @H8.
Reactive must reach >=0.80 @H3 or the harness is declared broken.
Counterfactual probe >=80%, latent collapse check mean pairwise cosdist >0.05.

Env1 (commands/state machine): fields [r0..r3 in Z8, flag]. 21 actions:
NOOP, INC/DEC per register, FLIP flag, SWAP-pair-if-flag, conditional INC/DEC
by flag, COPY, ADD-by-register, XOR1, SET0. Non-local + conditional effects.
Train goals: weighted random walks len<=3 (INC r0 x4, FLIP x2: frequent-token
distractor bias), labels = BFS shortest path. Test goals: BFS exact distance H.

Env2 (abstract logic): fields [a,b in Z32, flag, c1,c2 in 1..7 per-problem
operands]. 16 operators: ADD/SUB by operand, MUL2, ADD/SUB by other register,
SWAP, conditional rules COND_A (flag? a*=2 : a+=b) and COND_SWAP
(flag? swap : a-=b), FLIP, HALF, XOR-by-operand; arithmetic mod 32.
Train: random walks len<=3 (label = walk). Test: walks of length H=6,8
(guaranteed reachable in H; oracle = generating walk, verified by execution).

Arms per env: reactive LM, reactive+oracle-length-forced decode (ablation b),
world model + planning (MPC and open-loop), world model WITHOUT counterfactual
pairs + planning (ablation a; matched transitions/step, independent random
(state,action), no contrastive loss). Params matched +-2% (printed).
Run: CUDA_VISIBLE_DEVICES= .venv/bin/python tools/worldmodel_proto.py --seeds 0,1 --steps 1800
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import deque

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(8)
DEV = "cpu"
RE_D, RE_LAYERS, RE_HEADS, RE_FF = 144, 2, 4, 608
LAT_D, SLOT_D, ENC_HID, DEC_HID, PRED_HID, ACT_D = 128, 64, 192, 192, 256, 64
MAXLEN = 64


# ------------------------------------------------------------------ envs
class Env:
    name = "env"
    field_sizes: list[int] = []
    n_actions = 0

    def __init__(self) -> None:
        self.shape = tuple(self.field_sizes)
        self.n_states = int(np.prod(self.field_sizes))
        F_all = np.stack(np.unravel_index(np.arange(self.n_states), self.shape), axis=1)
        self.fields_np = F_all.astype(np.int64)
        trans = np.empty((self.n_states, self.n_actions), dtype=np.int64)
        for a in range(self.n_actions):
            trans[:, a] = np.ravel_multi_index(self.step_fields(F_all.copy(), a).T, self.shape)
        self.trans = trans
        self._bfs_cache: dict[int, np.ndarray] = {}
        self._rev_cache: dict[int, np.ndarray] = {}
        self._rev: list[np.ndarray] | None = None

    def _reverse_adj(self):
        if self._rev is None:
            rev: list[list[int]] = [[] for _ in range(self.n_states)]
            flat = self.trans.ravel()
            srcs = np.repeat(np.arange(self.n_states), self.n_actions)
            order = np.argsort(flat, kind="stable")
            bounds = np.searchsorted(flat[order], np.arange(self.n_states + 1))
            self._rev = [srcs[order[bounds[i]:bounds[i + 1]]] for i in range(self.n_states)]
        return self._rev

    def _bfs_to(self, goal: int) -> np.ndarray:
        rev = self._reverse_adj()
        dist = np.full(self.n_states, -1, dtype=np.int16)
        frontier = np.array([goal]); d = 0
        while frontier.size:
            dist[frontier] = d; d += 1
            nxt = np.concatenate([rev[u] for u in frontier])
            frontier = np.unique(nxt[dist[nxt] < 0])
        return dist

    def bfs_dist_to(self, goal: int) -> np.ndarray:
        """Distance TO goal for every state (reverse-graph BFS; graph is directed)."""
        if goal in self._rev_cache:
            return self._rev_cache[goal]
        dist = self._bfs_to(goal)
        self._rev_cache[goal] = dist
        return dist

    def step_fields(self, Fd: np.ndarray, a: int) -> np.ndarray:
        raise NotImplementedError

    def id_of(self, fields) -> int:
        return int(np.ravel_multi_index(np.asarray(fields), self.shape))

    def bfs_dist(self, src: int) -> np.ndarray:
        if src in self._bfs_cache:
            return self._bfs_cache[src]
        dist = np.full(self.n_states, -1, dtype=np.int32)
        dist[src] = 0
        frontier = np.array([src])
        d = 0
        while frontier.size:
            d += 1
            nxt = self.trans[frontier].ravel()
            nxt = nxt[dist[nxt] < 0]
            frontier = np.unique(nxt)
            dist[frontier] = d
        self._bfs_cache[src] = dist
        return dist

    def bfs_path(self, start: int, goal: int) -> list[int]:
        dist = self.dist_to_all[goal] if getattr(self, "dist_to_all", None) is not None else self.bfs_dist_to(goal)
        path, cur = [], start
        while cur != goal:
            nxt = self.trans[cur]
            a = int(np.argmin(dist[nxt]))
            path.append(a)
            cur = int(nxt[a])
        return path

    def sample_start(self, rng: random.Random) -> int:
        return rng.randrange(self.n_states)

    def train_episode(self, rng: random.Random):
        raise NotImplementedError

    def test_episode(self, rng: random.Random, H: int):
        raise NotImplementedError


class Env1(Env):
    name = "env1-commands"
    field_sizes = [8, 8, 8, 8, 2]
    n_actions = 21

    def __init__(self) -> None:
        super().__init__()
        t = time.time()
        self.dist_to_all = np.stack([self._bfs_to(g) for g in range(self.n_states)])
        print(f"env1 all-pairs dist-to precomputed in {time.time()-t:.0f}s", flush=True)

    def step_fields(self, Fd, a):
        r0, r1, r2, r3, f = (Fd[:, i] for i in range(5))
        if 1 <= a <= 4:
            Fd[:, a - 1] = (Fd[:, a - 1] + 1) % 8
        elif 5 <= a <= 8:
            Fd[:, a - 5] = (Fd[:, a - 5] - 1) % 8
        elif a == 9:
            Fd[:, 4] = 1 - f
        elif a == 10:
            m = f == 1; Fd[m, 0], Fd[m, 1] = r1[m].copy(), r0[m].copy()
        elif a == 11:
            m = f == 1; Fd[m, 2], Fd[m, 3] = r3[m].copy(), r2[m].copy()
        elif 12 <= a <= 15:
            i = a - 12
            Fd[:, i] = np.where(f == 1, (Fd[:, i] + 1) % 8, (Fd[:, i] - 1) % 8)
        elif a == 16:
            Fd[:, 3] = r0
        elif a == 17:
            Fd[:, 1] = r2
        elif a == 18:
            Fd[:, 2] = (r2 + r0) % 8
        elif a == 19:
            Fd[:, 1] = r1 ^ 1
        elif a == 20:
            Fd[:, 3] = 0
        return Fd

    WALK_W = None

    def train_episode(self, rng):
        if Env1.WALK_W is None:
            w = np.ones(21); w[0] = 0; w[1] = 4.0; w[9] = 2.0; Env1.WALK_W = w / w.sum()
        start = self.sample_start(rng)
        cur, L = start, rng.randint(1, 3)
        for _ in range(L):
            cur = int(self.trans[cur, rng.choices(range(21), weights=Env1.WALK_W)[0]])
        if cur == start:
            return self.train_episode(rng)
        return start, cur, self.bfs_path(start, cur)

    def test_episode(self, rng, H):
        for _ in range(200):
            start = self.sample_start(rng)
            dist = self.bfs_dist(start)
            cand = np.nonzero(dist == H)[0]
            if cand.size:
                goal = int(cand[rng.randrange(cand.size)])
                return start, goal, self.bfs_path(start, goal)
        raise RuntimeError(f"env1: no dist-{H} goal found")


class Env2(Env):
    name = "env2-abstract"
    field_sizes = [32, 32, 2, 7, 7]
    n_actions = 16

    def step_fields(self, Fd, a):
        A, B, f, c1, C2 = Fd[:, 0], Fd[:, 1], Fd[:, 2], Fd[:, 3] + 1, Fd[:, 4] + 1
        if a == 1: Fd[:, 0] = (A + c1) % 32
        elif a == 2: Fd[:, 0] = (A - c1) % 32
        elif a == 3: Fd[:, 1] = (B + C2) % 32
        elif a == 4: Fd[:, 1] = (B - C2) % 32
        elif a == 5: Fd[:, 0] = (A * 2) % 32
        elif a == 6: Fd[:, 1] = (B * 2) % 32
        elif a == 7: Fd[:, 0] = (A + B) % 32
        elif a == 8: Fd[:, 1] = (B + A) % 32
        elif a == 9: Fd[:, 0] = (A - B) % 32
        elif a == 10: Fd[:, 0], Fd[:, 1] = B.copy(), A.copy()
        elif a == 11:  # COND_A: flag ? a*=2 : a+=b
            Fd[:, 0] = np.where(f == 1, (A * 2) % 32, (A + B) % 32)
        elif a == 12:  # COND_SWAP: flag ? swap(a,b) : a-=b
            m = f == 1
            Fd[m, 0], Fd[m, 1] = B[m].copy(), A[m].copy()
            Fd[~m, 0] = (A[~m] - B[~m]) % 32
        elif a == 13: Fd[:, 2] = 1 - f
        elif a == 14: Fd[:, 0] = A // 2
        elif a == 15: Fd[:, 1] = B ^ c1
        return Fd

    def _start(self, rng):
        return self.id_of([rng.randrange(32), rng.randrange(32), rng.randrange(2),
                           rng.randrange(7), rng.randrange(7)])

    def _walk(self, rng, start, L):
        cur, acts = start, []
        for _ in range(L):
            a = rng.randrange(1, self.n_actions)
            acts.append(a); cur = int(self.trans[cur, a])
        return cur, acts

    def train_episode(self, rng):
        start = self._start(rng)
        goal, acts = self._walk(rng, start, rng.randint(1, 3))
        return (start, goal, acts) if goal != start else self.train_episode(rng)

    def test_episode(self, rng, H):
        start = self._start(rng)
        goal, acts = self._walk(rng, start, H)
        return start, goal, acts


# ------------------------------------------------------------------ reactive LM
BOS, SEP, STOP, PAD = 0, 1, 2, 3


class ReactiveNLM(nn.Module):
    def __init__(self, env: Env) -> None:
        super().__init__()
        self.env = env
        self.offsets, o = [], 4
        for s in env.field_sizes:
            self.offsets.append(o); o += s
        self.act_base = o
        self.vocab = o + env.n_actions
        self.emb = nn.Embedding(self.vocab, RE_D)
        self.pos = nn.Embedding(MAXLEN, RE_D)
        self.blocks = nn.ModuleList([self._block() for _ in range(RE_LAYERS)])
        self.ln = nn.LayerNorm(RE_D)
        self.head = nn.Linear(RE_D, self.vocab)

    def _block(self):
        class B(nn.Module):
            def __init__(self):
                super().__init__()
                self.ln1, self.ln2 = nn.LayerNorm(RE_D), nn.LayerNorm(RE_D)
                self.qkv = nn.Linear(RE_D, 3 * RE_D, bias=False)
                self.proj = nn.Linear(RE_D, RE_D, bias=False)
                self.mlp = nn.Sequential(nn.Linear(RE_D, RE_FF), nn.GELU(), nn.Linear(RE_FF, RE_D))
                self.heads = RE_HEADS

            def forward(self, x, padmask):
                b, s, d = x.shape
                hd = d // self.heads
                q, k, v = self.qkv(self.ln1(x)).chunk(3, -1)
                q = q.view(b, s, self.heads, hd).transpose(1, 2)
                k = k.view(b, s, self.heads, hd).transpose(1, 2)
                v = v.view(b, s, self.heads, hd).transpose(1, 2)
                mask = torch.ones(s, s, dtype=torch.bool).triu(1)
                att = (q @ k.transpose(-1, -2)) / math.sqrt(hd)
                att = att.masked_fill(mask, -1e4).masked_fill(padmask[:, None, None, :], -1e4)
                att = att.softmax(-1)
                x = x + self.proj((att @ v).transpose(1, 2).reshape(b, s, d))
                return x + self.mlp(self.ln2(x))
        return B()

    def field_toks(self, fields: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(fields)
        for i, off in enumerate(self.offsets):
            out[:, i] = fields[:, i] + off
        return out

    def forward(self, x):
        padmask = x == PAD
        h = self.emb(x) + self.pos(torch.arange(x.shape[1]))
        for blk in self.blocks:
            h = blk(h, padmask)
        return self.head(self.ln(h))


def reactive_batch(model, env, eps):
    """Build input/targets; loss only on action+STOP prediction positions."""
    rows, ys = [], []
    for i, (s, g, acts) in enumerate(eps):
        sf = model.field_toks(torch.tensor(env.fields_np[s]).unsqueeze(0))[0].tolist()
        gf = model.field_toks(torch.tensor(env.fields_np[g]).unsqueeze(0))[0].tolist()
        pre = [BOS] + sf + [SEP] + gf
        seq = pre + [model.act_base + a for a in acts] + [STOP]
        rows.append(seq)
        tgt = [-100]*len(pre) + [model.act_base + a for a in acts] + [STOP]  # tgt[p]=seq[p] for p>=len(pre)
        ys.append(tgt)
    L = max(len(r) for r in rows)
    x = torch.full((len(rows), L), PAD, dtype=torch.long)
    y = torch.full((len(rows), L), -100, dtype=torch.long)
    for i, r in enumerate(rows):
        x[i, :len(r)] = torch.tensor(r); y[i, :len(ys[i])] = torch.tensor(ys[i])
    return x, y


def train_reactive(env, seed, steps, batch=256, lr=1.5e-3):
    torch.manual_seed(seed)
    model = ReactiveNLM(env)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, 0.1*lr)
    for step in range(steps):
        rng = random.Random(seed*1000003 + step)
        eps = [env.train_episode(rng) for _ in range(batch)]
        x, y = reactive_batch(model, env, eps)
        logits = model(x)[:, :-1]
        loss = F.cross_entropy(logits.reshape(-1, model.vocab), y[:, 1:].reshape(-1), ignore_index=-100)
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
    return model


@torch.no_grad()
def reactive_rollout(model, env, eps, budget, force_len=False):
    model.eval()
    starts = torch.tensor([e[0] for e in eps]); goals = torch.tensor([e[1] for e in eps])
    sf = model.field_toks(torch.tensor(env.fields_np[starts.numpy()]))
    gf = model.field_toks(torch.tensor(env.fields_np[goals.numpy()]))
    seq = torch.cat([torch.full((len(eps), 1), BOS), sf, torch.full((len(eps), 1), SEP), gf], 1)
    cur = starts.clone(); reached = cur == goals
    allowed = torch.full((model.vocab,), -1e9)
    allowed[model.act_base:model.act_base+env.n_actions] = 0
    allowed[STOP] = 0
    if force_len:
        allowed[STOP] = -1e9
    for _ in range(budget):
        logits = model(seq)[:, -1] + allowed
        tok = logits.argmax(-1)
        is_act = (tok >= model.act_base)
        acts = torch.where(is_act, tok - model.act_base, torch.zeros_like(tok))
        cur = torch.tensor(env.trans[cur.numpy(), acts.numpy()])
        reached |= cur == goals
        seq = torch.cat([seq, tok.unsqueeze(1)], 1)
    return reached.float().mean().item()


# ------------------------------------------------------------------ world model
class WorldModel(nn.Module):
    def __init__(self, env: Env) -> None:
        super().__init__()
        self.env = env
        self.nf = len(env.field_sizes)
        self.femb = nn.ModuleList([nn.Embedding(s, 64) for s in env.field_sizes])
        self.enc = nn.Sequential(nn.Linear(self.nf*64, ENC_HID), nn.GELU(),
                                 nn.Linear(ENC_HID, ENC_HID), nn.GELU(),
                                 nn.Linear(ENC_HID, LAT_D))
        self.slot_ln = nn.LayerNorm(SLOT_D)
        self.dec_shared = nn.Sequential(nn.Linear(LAT_D, DEC_HID), nn.GELU(),
                                        nn.Linear(DEC_HID, DEC_HID), nn.GELU())
        self.dec_heads = nn.ModuleList([nn.Linear(DEC_HID, s) for s in env.field_sizes])
        self.act_emb = nn.Embedding(env.n_actions, ACT_D)
        self.pred_in = nn.Linear(LAT_D + ACT_D, PRED_HID)
        self.pred_blocks = nn.ModuleList([
            nn.Sequential(nn.Linear(PRED_HID, PRED_HID), nn.GELU(), nn.Linear(PRED_HID, PRED_HID))
            for _ in range(2)])
        self.pred_out = nn.Linear(PRED_HID, LAT_D)

    def encode(self, fields: torch.Tensor) -> torch.Tensor:
        x = torch.cat([self.femb[i](fields[:, i]) for i in range(self.nf)], -1)
        z = self.enc(x).view(-1, 2, SLOT_D)
        return self.slot_ln(z).reshape(-1, LAT_D)

    def decode_logits(self, z):
        h = self.dec_shared(z)
        return [head(h) for head in self.dec_heads]

    def decode_loss(self, z, fields):
        return sum(F.cross_entropy(l, fields[:, i]) for i, l in enumerate(self.decode_logits(z)))

    def predict(self, z, acts: torch.Tensor) -> torch.Tensor:
        x = torch.cat([z, self.act_emb(acts)], -1)
        h = self.pred_in(x)
        for blk in self.pred_blocks:
            h = h + blk(F.gelu(h))
        return self.slot_ln(self.pred_out(h).view(-1, 2, SLOT_D)).reshape(-1, LAT_D)

    def predict_all(self, z):
        a = torch.arange(self.env.n_actions)
        zr = z.repeat_interleave(self.env.n_actions, 0)
        ar = a.repeat(z.shape[0])
        return self.predict(zr, ar).view(z.shape[0], self.env.n_actions, LAT_D)


def train_world(env, seed, steps, counterfactual: bool, n_states=16, lr=1.5e-3):
    torch.manual_seed(seed + (777 if not counterfactual else 0))
    model = WorldModel(env)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, 0.1*lr)
    fields_t = torch.tensor(env.fields_np)
    A = env.n_actions
    for step in range(steps):
        rng_np = np.random.default_rng(seed*999983 + step)
        if counterfactual:
            sids = rng_np.integers(0, env.n_states, size=n_states)
            nxt = env.trans[sids]                      # [S,A]
            sf = fields_t[torch.tensor(sids)]
            nf_all = fields_t[torch.tensor(nxt.ravel())].view(n_states, A, model.nf)
            z = model.encode(sf)
            with torch.no_grad():
                zt = model.encode(nf_all.reshape(-1, model.nf)).view(n_states, A, LAT_D)
            pred = model.predict_all(z)
            mse = F.mse_loss(pred, zt.detach())
            dec = model.decode_loss(pred.reshape(-1, LAT_D), nf_all.reshape(-1, model.nf))
            dec_t = model.decode_loss(zt.reshape(-1, LAT_D), nf_all.reshape(-1, model.nf))
            pn = F.normalize(pred, dim=-1); tn = F.normalize(zt.detach(), dim=-1)
            sim = torch.einsum("sad,sbd->sab", pn, tn) / 0.1
            # mask same-outcome actions as negatives: duplicate-effect actions
            # (e.g. CINC_i==INC_i when f=1) have identical targets; forcing them
            # apart corrupts the predictor (found in pilot v3).
            nxt_t = torch.tensor(nxt)
            same_out = nxt_t.unsqueeze(1) == nxt_t.unsqueeze(2)
            eye = torch.eye(A, dtype=torch.bool).unsqueeze(0)
            sim = sim.masked_fill(same_out & ~eye, -1e4)
            con = F.cross_entropy(sim.reshape(-1, A), torch.arange(A).repeat(n_states))
            loss = mse + dec + 0.5*dec_t + con
        else:
            sids = rng_np.integers(0, env.n_states, size=n_states*A)
            aids = rng_np.integers(0, A, size=n_states*A)
            nxt = env.trans[sids, aids]
            sf = fields_t[torch.tensor(sids)]; nf = fields_t[torch.tensor(nxt)]
            z = model.encode(sf)
            with torch.no_grad():
                zt = model.encode(nf).detach()
            pred = model.predict(z, torch.tensor(aids))
            loss = F.mse_loss(pred, zt) + model.decode_loss(pred, nf) + 0.5*model.decode_loss(zt, nf)
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
    return model


# ------------------------------------------------------------------ planning
@torch.no_grad()
def plan_beam(model: WorldModel, env: Env, starts, goals, depth, width=8):
    fields_t = torch.tensor(env.fields_np)
    B = len(starts)
    m = model; m.eval()
    goal_f = fields_t[torch.tensor(goals)]
    goal_z = m.encode(goal_f)
    beam_z = m.encode(fields_t[torch.tensor(starts)]).unsqueeze(1).repeat(1, width, 1)
    beam_cum = torch.zeros(B, width)
    beam_seq = torch.empty(B, width, 0, dtype=torch.long)
    for _ in range(depth):
        pred = m.predict_all(beam_z.reshape(-1, LAT_D)).view(B, width, env.n_actions, LAT_D)
        cos = 1 - F.cosine_similarity(pred, goal_z.view(B, 1, 1, LAT_D), dim=-1)
        dl = m.decode_logits(pred.reshape(-1, LAT_D))
        ham = torch.zeros(B, width, env.n_actions)
        for i, lg in enumerate(dl):
            ham += (lg.argmax(-1).view(B, width, env.n_actions) != goal_f[:, None, None, i]).float()
        score = cos + 0.05 * ham / model.nf
        cum = (beam_cum.unsqueeze(-1) + score).view(B, -1)
        topv, topi = cum.topk(width, dim=1, largest=False)
        parent, act = topi // env.n_actions, topi % env.n_actions
        flat_pred = pred.view(B, -1, LAT_D)
        beam_z = flat_pred.gather(1, topi.unsqueeze(-1).expand(-1, -1, LAT_D))
        beam_seq = beam_seq.gather(1, parent.view(B, width, 1).expand(-1, -1, beam_seq.shape[-1]))
        beam_seq = torch.cat([beam_seq, act.view(B, width, 1)], -1)
        beam_cum = topv
    return beam_seq[:, 0]  # [B, depth]


@torch.no_grad()
def wm_execute(model, env, eps, budget, mpc: bool):
    starts = np.array([e[0] for e in eps]); goals = np.array([e[1] for e in eps])
    cur = starts.copy(); reached = cur == goals
    if mpc:
        for t in range(budget):
            rem = budget - t
            seq = plan_beam(model, env, cur.tolist(), goals.tolist(), rem)
            cur = env.trans[cur, seq[:, 0].numpy()]
            reached |= cur == goals
    else:
        seq = plan_beam(model, env, starts.tolist(), goals.tolist(), budget)
        for t in range(budget):
            cur = env.trans[cur, seq[:, t].numpy()]
            reached |= cur == goals
    return reached.mean().item()


@torch.no_grad()
def oracle_success(env, eps, budget):
    cur = np.array([e[0] for e in eps]); goals = np.array([e[1] for e in eps])
    reached = cur == goals
    for t in range(budget):
        acts = np.array([e[2][t] if t < len(e[2]) else 0 for e in eps])
        cur = env.trans[cur, acts]; reached |= cur == goals
    return reached.mean().item()


@torch.no_grad()
def cf_probe(model, env, seed, n=384):
    """Returns (outcome_acc, raw_acc). Outcome-level: argmin action's TRUE next
    state equals the true action's next state (duplicate-effect actions, e.g.
    CINC_i==INC_i when f=1, make raw-action ranking capped even for a perfect
    predictor). Raw kept for transparency."""
    model.eval()
    rng = np.random.default_rng(seed*424243 + 17)
    sids = rng.integers(0, env.n_states, size=n)
    true_a = rng.integers(0, env.n_actions, size=n)
    fields_t = torch.tensor(env.fields_np)
    z = model.encode(fields_t[torch.tensor(sids)])
    pred = model.predict_all(z)
    nxt = env.trans[sids]
    zt = model.encode(fields_t[torch.tensor(nxt.ravel())]).view(n, env.n_actions, LAT_D)
    d = ((pred - zt) ** 2).sum(-1)
    am = d.argmin(1).numpy()
    raw_e = float((am == true_a).mean())
    outcome_e = float((nxt[np.arange(n), am] == nxt[np.arange(n), true_a]).mean())
    dcos = 1 - F.cosine_similarity(pred, zt, dim=-1)
    amc = dcos.argmin(1).numpy()
    raw_c = float((amc == true_a).mean())
    outcome_c = float((nxt[np.arange(n), amc] == nxt[np.arange(n), true_a]).mean())
    return outcome_c, raw_c, outcome_e, raw_e


@torch.no_grad()
def collapse_stat(model, env, seed, n=1024):
    model.eval()
    rng = np.random.default_rng(seed*5150 + 3)
    sids = rng.choice(env.n_states, size=n, replace=False)
    fields_t = torch.tensor(env.fields_np)
    z = F.normalize(model.encode(fields_t[torch.tensor(sids)]), dim=-1)
    sim = z @ z.T
    iu = torch.triu_indices(n, n, offset=1)
    return float((1 - sim[iu[0], iu[1]]).mean())


def nparams(m):
    return sum(p.numel() for p in m.parameters())


# ------------------------------------------------------------------ main
def run_env(env: Env, seed: int, steps: int, eval_n: int, wm_states: int):
    t0 = time.time()
    tests = {}
    for H in (3, 6, 8):
        rng = random.Random(10_000 + seed*1000 + H)
        tests[H] = [env.test_episode(rng, H) for _ in range(eval_n)]
    out = {"env": env.name, "seed": seed, "steps": steps, "eval_n": eval_n,
           "oracle": {str(H): round(oracle_success(env, tests[H], H), 4) for H in (3, 6, 8)}}

    re = train_reactive(env, seed, steps)
    out["params_reactive"] = nparams(re)
    out["reactive"] = {str(H): round(reactive_rollout(re, env, tests[H], H), 4) for H in (3, 6, 8)}
    out["reactive_forced_len"] = {str(H): round(reactive_rollout(re, env, tests[H], H, force_len=True), 4) for H in (3, 6, 8)}
    del re
    print(f"[{env.name} s{seed}] reactive done {time.time()-t0:.0f}s " + json.dumps(out), flush=True)

    wm = train_world(env, seed, steps, counterfactual=True, n_states=wm_states)
    out["params_wm"] = nparams(wm)
    out["wm_mpc"] = {str(H): round(wm_execute(wm, env, tests[H], H, mpc=True), 4) for H in (3, 6, 8)}
    out["wm_openloop"] = {str(H): round(wm_execute(wm, env, tests[H], H, mpc=False), 4) for H in (3, 6, 8)}
    (out["cf_probe_wm"], out["cf_probe_raw_wm"], out["cf_probe_euc_wm"],
     out["cf_probe_raw_euc_wm"]) = [round(v, 4) for v in cf_probe(wm, env, seed)]
    out["collapse_wm"] = round(collapse_stat(wm, env, seed), 4)
    del wm
    print(f"[{env.name} s{seed}] wm-cf done {time.time()-t0:.0f}s " + json.dumps(out), flush=True)

    wm2 = train_world(env, seed, steps, counterfactual=False, n_states=wm_states)
    out["params_wm_nocf"] = nparams(wm2)
    out["wm_nocf_mpc"] = {str(H): round(wm_execute(wm2, env, tests[H], H, mpc=True), 4) for H in (3, 6, 8)}
    (out["cf_probe_wm_nocf"], out["cf_probe_raw_wm_nocf"], out["cf_probe_euc_wm_nocf"],
     out["cf_probe_raw_euc_wm_nocf"]) = [round(v, 4) for v in cf_probe(wm2, env, seed)]
    out["collapse_wm_nocf"] = round(collapse_stat(wm2, env, seed), 4)
    del wm2
    out["wall_s"] = round(time.time()-t0, 1)
    print(f"[{env.name} s{seed}] DONE {out['wall_s']}s", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--steps", type=int, default=1800)
    ap.add_argument("--eval-n", type=int, default=192)
    ap.add_argument("--envs", default="env1,env2")
    ap.add_argument("--wm-states", type=int, default=16)
    ap.add_argument("--counts-only", action="store_true")
    args = ap.parse_args()
    envs = {"env1": Env1(), "env2": Env2()}
    if args.counts_only:
        for name in args.envs.split(","):
            e = envs[name]
            print(name, "states", e.n_states, "reactive", nparams(ReactiveNLM(e)),
                  "wm", nparams(WorldModel(e)))
        return
    results = []
    for name in args.envs.split(","):
        for seed in [int(s) for s in args.seeds.split(",")]:
            r = run_env(envs[name], seed, args.steps, args.eval_n, args.wm_states)
            results.append(r)
            print("RESULT " + json.dumps(r), flush=True)
    print("ALL_RESULTS_JSON_BEGIN")
    print(json.dumps(results, indent=1))
    print("ALL_RESULTS_JSON_END")


if __name__ == "__main__":
    main()
