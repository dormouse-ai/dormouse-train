"""DEQ-style damped fixed-point loops to 128 passes (CPU, research-grade).

Question: can iteration run to 128 passes, converge to an input-dependent fixed
point, plateau in accuracy, and never degrade? Measured failures this must fix
(research/LOOP-INJECT.md iter3, research/LOOP-PASS64.md):
  - pure normed iteration saturates at P=2 (input-independent point, two-input
    distance 8e-8);
  - residual+injection no-norm (B-none) state norm explodes by pass 8 (pooled
    scale ~66); unbounded iteration diverges/degrades;
  - scalar gate-blend beta: harmful on B (iter3). Per-token gates were named
    but untested on the residual form (iter4 ptgate is pure-form, clamp form).

Form (exact; x = token embedding [B,S,d], h_t carried state, P = passes):
  h_0     = x
  u_t     = RMSNorm_branch(h_t + x)          (per-token, learned weight, eps 1e-5;
                                              branch input ONLY, no norm on h)
  Phi_t   = Block(u_t)                        (residual pre-norm block, see below)
  beta_t  = sigmoid(W_g h_t + b_g)            (ONE shared Linear(d,1), per token
                                              [B,S,1]; W_g zero-init, b_g init
                                              logit(0.3) so beta = 0.3 at init;
                                              shared across passes, so defined
                                              at pass 128 by construction)
  h_{t+1} = (1-beta_t) * h_t + beta_t * Phi_t (no post-LN on carried state)

Block (copied from tools/loop_inject_proto.py LoopBlock, pure=False): pre-norm
causal transformer with ALiBi: x + proj(attn(ln1(x))) then + mlp(ln2(.)),
mlp = Linear(d,640)-GELU-Linear(640,d), d=160, heads=4. Block-internal LN only.

Stability constraints (all three; the invention's core):
  1. Damping: beta_t per token in (0,1) (sigmoid, never clamped dead).
  2. Spectral cap: largest singular value of EVERY block linear weight
     (qkv, proj, mlp[0], mlp[2]) capped at <= 1.0 by power-iteration
     renormalization every CAP_EVERY optimizer steps (default 10; 20 power
     iterations, warm-started persistent vectors, fixed-seed init). Exact
     sigma_max (2-norm) printed at step 0, every 500 steps, and at end.
     Gate/head/embedding excluded (stated, not hidden). Cap <=1 per matrix
     does NOT prove block Jacobian <=1 (residual adds, LN gains, attention,
     GELU' up to ~1.1 compose above it): contractive-ish by construction.
  3. Convergence stop at inference: per-row mean|dh| over real tokens and dims
     < 1e-3, else P=128 cap. Passes-to-converge distribution reported.

Training: P sampled log-uniform {1..16} per step (whole batch):
  P = clamp(round(exp(U(0,1)*ln(16))), 1, 16) from Random(seed*999983+step);
data Random(seed*1000003+step) as proto (identical across arms). Per-pass CE
at ANS head, mean over passes. 4000 steps, batch 64, lr 3e-3 cosine to 0.1x,
AdamW wd=0, grad clip 1.0 (proto settings). Chains: Z_64 add/sub/mul, train
depths 1..3, test depths 2/3/6/8 (eval sets Random(777000+depth), n=500).

Arms:
  D0        B-none reference form in THIS regime: h0=0; h <- Block(h+x);
            no gate, no branch norm, no cap, no post-LN. (Iter3 fixed-6
            numbers, d2 .773/d3 .377, cited in report; D0 here re-measures
            under log-uniform{1..16} sampling for same-seed comparability.)
  D1        DEQ damped + spectral cap + injection + branch RMSNorm (above).
  D2        D1 minus spectral cap (isolates cap contribution).
  D3        D1 with P log-uniform {1..32} (only run if D1 passes gates).
  DEEP8     8 distinct residual blocks d=160, h=x, final-layer CE only.
  DEEP16    16 distinct residual blocks d=160, final CE only.
  DEEPWIDE  params-matched distinct layers: 8 blocks, d=56, heads=4, d_ff
            searched in code so total params within 5% of D1 (printed).
DEEP loss asymmetry stated: DEEP arms train final CE only (standard stack,
loops_eq convention); loop arms get per-pass CE exits by design.

Eval (loop arms): one 128-pass trajectory per depth; accuracy at
P in {1,2,4,8,16,32,64,128} on depths 2/3/6/8 (n=500). Convergence probe
(n=256, depths 3 and 6): per-row passes-to-converge (mean|dh|<1e-3), adaptive
accuracy (head at each row's convergence pass; censored rows use pass 128),
mean passes. State RMS + pooled norm + mean|dh| by pass, two-input pooled
distance at P=32/128, geometric tail decay rate rho = exp(slope of
log mean|dh| over fitted window). DEEP arms: per-layer accuracy curve.

Median-converged accuracy note: adaptive stop uses the same 1e-3 rule.

Run:
  CUDA_VISIBLE_DEVICES= .venv/bin/python tools/loop_deq_proto.py \
    --steps 4000 --seeds 0,1 --arms D1,D2,DEEPWIDE,DEEP8,DEEP16,D0 \
    --eval-n 500 --probe-n 256 --threads 4 --out /tmp/opencode/deq/results.json
Results JSON is flushed after every seed-arm completes (kill-safe).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time

import torch
from torch import nn
from torch.nn import functional as F

P = 64  # values in Z_64
VOCAB = 85  # 0 BOS, 1 ANS, 2..65 values, 66..68 op types, 69..84 args (0..15)
EVAL_PASSES = (1, 2, 4, 8, 16, 32, 64, 128)
MAX_PASSES = 128
CONV_TOL = 1e-3
CAP_AIM = 1.0
GATE_BIAS0 = math.log(0.3 / 0.7)  # sigmoid -> 0.3 at init


def apply_op(v: int, typ: int, arg: int) -> int:
    if typ == 0:
        return (v + arg) % P
    if typ == 1:
        return (v * arg) % P
    return (v - arg) % P


def gen_batch(rng: random.Random, batch: int, depth: int | None) -> dict[str, torch.Tensor]:
    """One batch of chains; depth=None samples 1..3 per row (training), else fixed."""
    rows = []
    for _ in range(batch):
        d = depth if depth is not None else rng.randint(1, 3)
        v = rng.randrange(P)
        values = [v]
        ops_t, ops_a = [], []
        for _ in range(d):
            typ = rng.randrange(3)
            arg = rng.randint(2, 5) if typ == 1 else rng.randint(1, 15)
            ops_t.append(typ)
            ops_a.append(arg)
            v = apply_op(v, typ, arg)
            values.append(v)
        rows.append((d, values, ops_t, ops_a))
    dmax = max(r[0] for r in rows)
    vals = torch.zeros(batch, dmax + 1, dtype=torch.long)
    ot = torch.zeros(batch, dmax, dtype=torch.long)
    oa = torch.zeros(batch, dmax, dtype=torch.long)
    dep = torch.zeros(batch, dtype=torch.long)
    for i, (d, values, ops_t, ops_a) in enumerate(rows):
        vals[i, : d + 1] = torch.tensor(values)
        dep[i] = d
        if d:
            ot[i, :d] = torch.tensor(ops_t)
            oa[i, :d] = torch.tensor(ops_a)
    return {"values": vals, "op_t": ot, "op_a": oa, "depth": dep, "dmax": dmax}


class LoopBlock(nn.Module):
    """Pre-norm causal transformer block with ALiBi (copied from loop_inject_proto)."""

    def __init__(self, d: int = 160, heads: int = 4, d_ff: int = 640) -> None:
        super().__init__()
        self.d, self.heads, self.hd = d, heads, d // heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.mlp = nn.Sequential(nn.Linear(d, d_ff), nn.GELU(), nn.Linear(d_ff, d))
        slopes = torch.tensor([2.0 ** (-8 * (i + 1) / heads) for i in range(heads)])
        self.register_buffer("slopes", slopes)

    def forward(self, x: torch.Tensor, key_pad: torch.Tensor) -> torch.Tensor:
        b, s, d = x.shape
        q, kk, v = self.qkv(self.ln1(x)).chunk(3, dim=-1)
        q = q.view(b, s, self.heads, self.hd).transpose(1, 2)
        kk = kk.view(b, s, self.heads, self.hd).transpose(1, 2)
        v = v.view(b, s, self.heads, self.hd).transpose(1, 2)
        idx = torch.arange(s, device=x.device)
        dist = (idx[:, None] - idx[None, :]).clamp(min=0).float()
        bias = -self.slopes.view(-1, 1, 1) * dist.unsqueeze(0)
        future = idx[None, :] > idx[:, None]
        bias = bias.masked_fill(future, -1e4).unsqueeze(0)
        bias = bias + key_pad.view(b, 1, 1, s) * -1e4
        att = torch.softmax((q @ kk.transpose(-1, -2)) / math.sqrt(self.hd) + bias, dim=-1)
        out = (att @ v).transpose(1, 2).reshape(b, s, d)
        x = x + self.proj(out)
        return x + self.mlp(self.ln2(x))


class RMSNorm(nn.Module):
    """RMSNorm: x * rsqrt(mean(x^2)+eps) * weight; no centering (harness copy)."""

    def __init__(self, d: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight


def block_matrices(block: LoopBlock) -> list[tuple[str, torch.Tensor]]:
    return [
        ("qkv", block.qkv.weight),
        ("proj", block.proj.weight),
        ("mlp0", block.mlp[0].weight),
        ("mlp2", block.mlp[2].weight),
    ]


class DeqModel(nn.Module):
    """Loop arms D0-D3. Shared params built emb->block->head (proto order)."""

    def __init__(self, arm: str, d: int = 160) -> None:
        super().__init__()
        self.arm = arm
        self.damped = arm in ("D1", "D2", "D3")
        self.capped = arm in ("D1", "D3")
        self.pmax = 32 if arm == "D3" else 16
        self.emb = nn.Embedding(VOCAB, d)
        self.block = LoopBlock(d)
        self.head = nn.Linear(d, P)
        if self.damped:
            self.branch_norm = RMSNorm(d)
            self.gate = nn.Linear(d, 1)
            nn.init.zeros_(self.gate.weight)
            nn.init.constant_(self.gate.bias, GATE_BIAS0)
        self.cap_touched = 0
        self._cap_vecs: dict[str, torch.Tensor] | None = None

    def encode_tokens(
        self, batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, dmax = batch["op_t"].shape
        length = 2 * dmax + 3
        ids = torch.zeros(b, length, dtype=torch.long)
        ans_pos, real_len = [], []
        maxlen = int(batch["depth"].max()) * 2 + 3
        for i in range(b):
            d = int(batch["depth"][i])
            toks = [0, int(batch["values"][i, 0]) + 2]
            for t in range(d):
                toks += [66 + int(batch["op_t"][i, t]), 69 + int(batch["op_a"][i, t])]
            toks.append(1)
            real_len.append(len(toks))
            off = maxlen - len(toks)
            ids[i, off : off + len(toks)] = torch.tensor(toks)
            ans_pos.append(off + len(toks) - 1)
        width = ids.shape[1]
        key_pad = torch.ones(b, width)
        for i in range(b):
            start = ans_pos[i] - real_len[i] + 1
            key_pad[i, start : ans_pos[i] + 1] = 0.0
        return ids, key_pad, torch.tensor(ans_pos)

    def step_state(
        self, h: torch.Tensor, x: torch.Tensor, key_pad: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if not self.damped:  # D0 B-none form
            return self.block(h + x, key_pad), None
        beta = torch.sigmoid(self.gate(h))  # [B,S,1] per token
        phi = self.block(self.branch_norm(h + x), key_pad)
        return (1.0 - beta) * h + beta * phi, beta

    def run_passes(
        self, x: torch.Tensor, key_pad: torch.Tensor, passes: int
    ) -> tuple[list[torch.Tensor], list[torch.Tensor | None]]:
        h = x if self.damped else torch.zeros_like(x)
        states, betas = [], []
        for _ in range(passes):
            h, beta = self.step_state(h, x, key_pad)
            states.append(h)
            betas.append(beta)
        return states, betas

    def forward(self, batch: dict[str, torch.Tensor], passes: int):
        ids, key_pad, ans_pos = self.encode_tokens(batch)
        x = self.emb(ids)
        states, _ = self.run_passes(x, key_pad, passes)
        bidx = torch.arange(ids.shape[0])
        return [self.head(st[bidx, ans_pos]) for st in states]

    # --- spectral cap (all block linears, aim sigma_max <= 1.0) ---
    def _vecs(self) -> dict[str, torch.Tensor]:
        if self._cap_vecs is None:
            g = torch.Generator().manual_seed(999)
            self._cap_vecs = {}
            for name, w in block_matrices(self.block):
                v = torch.randn(w.shape[1], 1, generator=g)
                self._cap_vecs[name] = v / (v.norm() + 1e-12)
        return self._cap_vecs

    @torch.no_grad()
    def apply_cap(self, aim: float = CAP_AIM, iters: int = 20) -> int:
        touched = 0
        vecs = self._vecs()
        for name, w in block_matrices(self.block):
            v = vecs[name]
            for _ in range(iters):
                v = w.transpose(0, 1) @ (w @ v)
                n = v.norm()
                if float(n) == 0.0:
                    break
                v = v / (n + 1e-12)
            vecs[name] = v
            sigma = float((w @ v).norm())
            if sigma > aim:
                w.mul_(aim / sigma)
                touched += 1
        self.cap_touched += touched
        return touched

    @torch.no_grad()
    def sigma_max_exact(self) -> dict[str, float]:
        return {
            name: float(torch.linalg.matrix_norm(w.float(), 2))
            for name, w in block_matrices(self.block)
        }


class DeepModel(nn.Module):
    """DEEP8 / DEEP16 / DEEPWIDE: distinct residual blocks, final CE only."""

    def __init__(self, arm: str, d: int, n_layers: int, d_ff: int) -> None:
        super().__init__()
        self.arm = arm
        self.emb = nn.Embedding(VOCAB, d)
        self.head = nn.Linear(d, P)
        self.blocks = nn.ModuleList(LoopBlock(d, heads=4, d_ff=d_ff) for _ in range(n_layers))

    def encode_tokens(self, batch: dict[str, torch.Tensor]):
        return DeqModel.encode_tokens(self, batch)  # same code path

    def run_layers(self, x: torch.Tensor, key_pad: torch.Tensor) -> list[torch.Tensor]:
        h = x
        states = []
        for blk in self.blocks:
            h = blk(h, key_pad)
            states.append(h)
        return states

    def forward(self, batch: dict[str, torch.Tensor], want_all: bool = False):
        ids, key_pad, ans_pos = self.encode_tokens(batch)
        x = self.emb(ids)
        states = self.run_layers(x, key_pad)
        bidx = torch.arange(ids.shape[0])
        logits = [self.head(st[bidx, ans_pos]) for st in states]
        return logits if want_all else logits[-1]


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def deepwide_config(target: int) -> tuple[int, int, int]:
    """8 layers, d=56, heads=4; search d_ff so params land closest to target."""
    best = None
    for d_ff in (192, 208, 224, 240, 256, 272, 288, 320):
        m = DeepModel("DEEPWIDE", d=56, n_layers=8, d_ff=d_ff)
        diff = abs(count_params(m) - target)
        if best is None or diff < best[0]:
            best = (diff, d_ff, count_params(m))
        del m
    assert best is not None
    return 56, 8, best[1]


def loguniform_passes(rng: random.Random, pmax: int) -> int:
    u = rng.random()
    return max(1, min(pmax, round(math.exp(u * math.log(pmax)))))


def train_loop_arm(seed: int, arm: str, steps: int, batch_n: int, lr: float, cap_every: int):
    torch.manual_seed(seed)
    model = DeqModel(arm)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
    sig_log: list[dict] = []
    if model.capped:
        s0 = model.sigma_max_exact()
        sig_log.append({"step": 0, "sigma": s0})
        print(
            f"  [{arm} s{seed}] sigma_max step0 "
            + " ".join(f"{k}={v:.3f}" for k, v in s0.items())
            + f" max={max(s0.values()):.3f}",
            flush=True,
        )
    for step in range(steps):
        rng = random.Random(seed * 1_000_003 + step)
        batch = gen_batch(rng, batch_n, None)
        pass_rng = random.Random(seed * 999_983 + step)
        passes = loguniform_passes(pass_rng, model.pmax)
        logits = model(batch, passes=passes)
        target = batch["values"][torch.arange(batch_n), batch["depth"]]
        loss = sum(F.cross_entropy(lg, target) for lg in logits) / len(logits)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if model.capped and (step + 1) % cap_every == 0:
            model.apply_cap()
        if model.capped and (step + 1) % 500 == 0:
            s = model.sigma_max_exact()
            sig_log.append({"step": step + 1, "sigma": s})
            print(
                f"  [{arm} s{seed}] sigma_max step{step + 1} "
                + " ".join(f"{k}={v:.3f}" for k, v in s.items())
                + f" max={max(s.values()):.3f} cap_touched={model.cap_touched}",
                flush=True,
            )
        if step % 1000 == 0 or step == steps - 1:
            print(
                f"  [{arm} s{seed}] step {step} passes {passes} loss {float(loss.detach()):.4f}",
                flush=True,
            )
    meta = {
        "sigma_log": sig_log,
        "cap_touched": model.cap_touched,
        "sigma_final_exact": model.sigma_max_exact(),
    }
    return model, meta


def train_deep_arm(seed: int, arm: str, steps: int, batch_n: int, lr: float, wide_cfg):
    torch.manual_seed(seed)
    if arm == "DEEP8":
        model = DeepModel(arm, d=160, n_layers=8, d_ff=640)
    elif arm == "DEEP16":
        model = DeepModel(arm, d=160, n_layers=16, d_ff=640)
    else:
        d, nl, dff = wide_cfg
        model = DeepModel(arm, d=d, n_layers=nl, d_ff=dff)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
    for step in range(steps):
        rng = random.Random(seed * 1_000_003 + step)
        batch = gen_batch(rng, batch_n, None)
        logits = model(batch)
        target = batch["values"][torch.arange(batch_n), batch["depth"]]
        loss = F.cross_entropy(logits, target)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 1000 == 0 or step == steps - 1:
            print(f"  [{arm} s{seed}] step {step} loss {float(loss.detach()):.4f}", flush=True)
    return model


# ------------------------------------------------------------------ eval


@torch.no_grad()
def eval_loop_curve(model: DeqModel, depth: int, n: int, batch_n: int = 250) -> dict[str, float]:
    model.eval()
    rng = random.Random(777_000 + depth)
    correct = {p: 0 for p in EVAL_PASSES}
    left = n
    while left:
        b = min(batch_n, left)
        batch = gen_batch(rng, b, depth)
        logits = model(batch, passes=MAX_PASSES)
        target = batch["values"][:, -1]
        for p in EVAL_PASSES:
            correct[p] += int((logits[p - 1].argmax(dim=-1) == target).sum())
        left -= b
    return {str(p): correct[p] / n for p in EVAL_PASSES}


@torch.no_grad()
def eval_deep_curve(model: DeepModel, depth: int, n: int, batch_n: int = 250) -> dict[str, float]:
    model.eval()
    nl = len(model.blocks)
    rng = random.Random(777_000 + depth)
    correct = [0] * nl
    left = n
    while left:
        b = min(batch_n, left)
        batch = gen_batch(rng, b, depth)
        logits = model(batch, want_all=True)
        target = batch["values"][:, -1]
        for i, lg in enumerate(logits):
            correct[i] += int((lg.argmax(dim=-1) == target).sum())
        left -= b
    return {str(i + 1): correct[i] / n for i in range(nl)}


def _quantiles(xs: list[float]) -> dict:
    s = sorted(xs)

    def q(frac):
        if not s:
            return None
        return s[min(len(s) - 1, max(0, round(frac * (len(s) - 1))))]

    return {
        "min": s[0] if s else None,
        "p25": q(0.25),
        "median": q(0.5),
        "p75": q(0.75),
        "p90": q(0.90),
        "max": s[-1] if s else None,
        "mean": sum(s) / len(s) if s else None,
    }


@torch.no_grad()
def convergence_probe(model: DeqModel, depth: int, n: int) -> dict:
    """128-pass trajectory; per-row mean|dh| (real tokens), convergence, adaptive acc."""
    model.eval()
    batch = gen_batch(random.Random(888_000 + depth), n, depth)
    ids, key_pad, ans_pos = model.encode_tokens(batch)
    x = model.emb(ids)
    real = (key_pad == 0.0).float()  # [B,S]
    h = x if model.damped else torch.zeros_like(x)
    dh_rows: list[torch.Tensor] = []  # per pass [B]
    correct_rows: list[torch.Tensor] = []
    beta_means: list[float] = []
    target = batch["values"][:, -1]
    bidx = torch.arange(n)
    state_rms: list[float] = []
    for _ in range(MAX_PASSES):
        h_new, beta = model.step_state(h, x, key_pad)
        dh = (h_new - h).abs() * real.unsqueeze(-1)
        dh_rows.append(dh.sum(dim=(1, 2)) / (real.sum(dim=1) * h.shape[-1]).clamp(min=1.0))
        h = h_new
        pred = model.head(h[bidx, ans_pos]).argmax(dim=-1)
        correct_rows.append((pred == target).float())
        if beta is not None:
            beta_means.append(float(beta.detach().mean()))
        state_rms.append(
            float(
                torch.sqrt(
                    ((h * real.unsqueeze(-1)) ** 2).sum()
                    / (real.sum() * h.shape[-1]).clamp(min=1.0)
                )
            )
        )
    dh_mat = torch.stack(dh_rows)  # [128, B]
    corr_mat = torch.stack(correct_rows)  # [128, B]
    conv_pass: list[int] = []
    censored = 0
    for j in range(n):
        hits = (dh_mat[:, j] < CONV_TOL).nonzero()
        if len(hits):
            conv_pass.append(int(hits[0]) + 1)  # pass index (1-based) of first small dh
        else:
            conv_pass.append(MAX_PASSES + 1)  # censored sentinel
            censored += 1
    conv_t = torch.tensor(conv_pass)
    idx = (conv_t.clamp(max=MAX_PASSES) - 1).clamp(min=0)
    adaptive_correct = corr_mat[idx, torch.arange(n)]
    converged_only = [p for p in conv_pass if p <= MAX_PASSES]
    mean_passes_censored128 = float(conv_t.clamp(max=MAX_PASSES).float().mean())
    fixed = {str(p): float(corr_mat[p - 1].mean()) for p in EVAL_PASSES}
    p_at_mean = round(mean_passes_censored128)
    p_at_mean = max(1, min(MAX_PASSES, p_at_mean))
    out = {
        "depth": depth,
        "n": n,
        "passes_to_converge": _quantiles([float(p) for p in conv_pass]),
        "frac_converged_by128": 1.0 - censored / n,
        "n_censored": censored,
        "mean_passes_censored_at128": mean_passes_censored128,
        "mean_passes_converged_only": (
            sum(converged_only) / len(converged_only) if converged_only else None
        ),
        "adaptive_accuracy": float(adaptive_correct.mean()),
        "accuracy_at_mean_passes_fixed": fixed.get(str(p_at_mean)),
        "fixed_pass_accuracy": fixed,
        "fixed_at_nearest_mean_pass": p_at_mean,
        "beta_mean_by_pass_sample": (
            {
                str(p): beta_means[p - 1]
                for p in (1, 2, 4, 8, 16, 32, 64, 128)
                if beta_means and p - 1 < len(beta_means)
            }
            if beta_means
            else None
        ),
        "state_rms_by_pass_sample": {str(p): state_rms[p - 1] for p in EVAL_PASSES},
    }
    return out


@torch.no_grad()
def norm_and_distance_probe(model: DeqModel, n: int = 256) -> dict:
    """State RMS/norm, mean|dh| tail decay, two-input distance at 32/128 (depth 3)."""
    model.eval()

    def trajectory(batch):
        ids, key_pad, _ = model.encode_tokens(batch)
        x = model.emb(ids)
        real = (key_pad == 0.0).float()
        h = x if model.damped else torch.zeros_like(x)
        w = real.unsqueeze(-1)
        denom = (real.sum(dim=1) * h.shape[-1]).clamp(min=1.0)
        rms, pooled, dh_list = [], [], []
        for _ in range(MAX_PASSES):
            h_new, _ = model.step_state(h, x, key_pad)
            dh_list.append(float((((h_new - h).abs() * w).sum(dim=(1, 2)) / denom).mean()))
            h = h_new
            real_sq = ((h * w) ** 2).sum()
            rms.append(float(torch.sqrt(real_sq / (real.sum() * h.shape[-1]).clamp(min=1.0))))
            pm = (h * w).sum(dim=1) / real.sum(dim=1, keepdim=True).clamp(min=1.0)
            pooled.append(float(torch.linalg.vector_norm(pm, dim=-1).mean()))
        return rms, pooled, dh_list, h, real

    b1 = gen_batch(random.Random(424_242 + 3), n, 3)
    b2 = gen_batch(random.Random(515_151 + 3), n, 3)
    rms1, pool1, dh1, _h1, _real1 = trajectory(b1)

    def pooled_of(hh, rr):
        return (hh * rr.unsqueeze(-1)).sum(dim=1) / rr.sum(dim=1, keepdim=True).clamp(min=1.0)

    def pooled_at(batch, want):
        ids, kp, _ = model.encode_tokens(batch)
        xx = model.emb(ids)
        rr = (kp == 0.0).float()
        hh = xx if model.damped else torch.zeros_like(xx)
        got = {}
        for t in range(1, MAX_PASSES + 1):
            hh, _ = model.step_state(hh, xx, kp)
            if t in want:
                got[t] = pooled_of(hh, rr)
        return got

    p1 = pooled_at(b1, (8, 32, 128))
    p2 = pooled_at(b2, (32, 128))
    dist = {}
    for t in (32, 128):
        dvec = torch.linalg.vector_norm(p1[t] - p2[t], dim=-1).mean()
        dist[str(t)] = {
            "pooled_dist": float(dvec),
            "pooled_norm_ref": float(torch.linalg.vector_norm(p1[t], dim=-1).mean()),
            "rel_dist": float(dvec / (torch.linalg.vector_norm(p1[t], dim=-1).mean() + 1e-12)),
        }
    # geometric tail fit: log mean|dh| over passes 33..128 with dh > 1e-9
    pts = [(t, dh1[t - 1]) for t in range(33, MAX_PASSES + 1) if dh1[t - 1] > 1e-9]
    rho, slope, window = None, None, None
    if len(pts) >= 4:
        xs = [math.log(v) for _, v in pts]
        ts = [float(t) for t, _ in pts]
        mt = sum(ts) / len(ts)
        mx = sum(xs) / len(xs)
        slope = sum((t - mt) * (v - mx) for t, v in zip(ts, xs, strict=True)) / sum(
            (t - mt) ** 2 for t in ts
        )
        rho = math.exp(slope)
        window = [pts[0][0], pts[-1][0]]
    return {
        "state_rms_by_pass": {str(p): rms1[p - 1] for p in EVAL_PASSES},
        "pooled_norm_by_pass": {str(p): pool1[p - 1] for p in EVAL_PASSES},
        "mean_abs_dh_by_pass": {str(p): dh1[p - 1] for p in EVAL_PASSES},
        "two_input_distance": dist,
        "tail_decay": {
            "rho_per_pass": rho,
            "slope_log_per_pass": slope,
            "fit_window_passes": window,
            "n_points": len(pts),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--eval-n", type=int, default=500)
    ap.add_argument("--probe-n", type=int, default=256)
    ap.add_argument("--arms", default="D1,D2,DEEPWIDE,DEEP8,DEEP16,D0")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--cap-every", type=int, default=10)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    arms_list = [a.strip() for a in args.arms.split(",") if a.strip()]
    torch.set_num_threads(args.threads)
    ref = DeqModel("D1")
    d1_params = count_params(ref)
    del ref
    wide_cfg = deepwide_config(d1_params)
    wide_tmp = DeepModel("DEEPWIDE", d=wide_cfg[0], n_layers=wide_cfg[1], d_ff=wide_cfg[2])
    wide_params = count_params(wide_tmp)
    del wide_tmp
    print(
        f"device=cpu threads={torch.get_num_threads()} steps={args.steps} seeds={seeds} "
        f"D1_params={d1_params} DEEPWIDE(d={wide_cfg[0]},L={wide_cfg[1]},dff={wide_cfg[2]})"
        f"={wide_params} ({100 * (wide_params - d1_params) / d1_params:+.1f}%)",
        flush=True,
    )
    results: dict = {
        "steps": args.steps,
        "batch": args.batch,
        "lr": args.lr,
        "seeds": seeds,
        "eval_n": args.eval_n,
        "probe_n": args.probe_n,
        "cap_every": args.cap_every,
        "cap_aim": CAP_AIM,
        "beta_init": 0.3,
        "conv_tol": CONV_TOL,
        "max_passes": MAX_PASSES,
        "d1_params": d1_params,
        "deepwide_config": {
            "d": wide_cfg[0],
            "layers": wide_cfg[1],
            "d_ff": wide_cfg[2],
            "params": wide_params,
        },
        "arms": {},
    }

    def flush():
        if args.out:
            with open(args.out, "w") as fh:
                json.dump(results, fh, indent=2)

    for seed in seeds:
        for arm in arms_list:
            results["arms"].setdefault(arm, {})
            t0 = time.time()
            print(f"[{arm} seed={seed}] training...", flush=True)
            row: dict = {}
            if arm.startswith("DEEP"):
                model = train_deep_arm(seed, arm, args.steps, args.batch, args.lr, wide_cfg)
                row["params"] = count_params(model)
                row["layer_curve"] = {
                    str(d): eval_deep_curve(model, d, args.eval_n) for d in (2, 3, 6, 8)
                }
            else:
                model, meta = train_loop_arm(
                    seed, arm, args.steps, args.batch, args.lr, args.cap_every
                )
                row["params"] = count_params(model)
                row.update(meta)
                row["pass_curve"] = {
                    str(d): eval_loop_curve(model, d, args.eval_n) for d in (2, 3, 6, 8)
                }
                row["convergence_d3"] = convergence_probe(model, 3, args.probe_n)
                row["convergence_d6"] = convergence_probe(model, 6, args.probe_n)
                row["norm_distance_d3"] = norm_and_distance_probe(model, n=args.probe_n)
                if model.damped:
                    bs = row["convergence_d3"].get("beta_mean_by_pass_sample")
                    row["beta_mean_d3"] = bs
            row["seconds"] = round(time.time() - t0, 1)
            results["arms"][arm][str(seed)] = row
            flush()
            print(f"[{arm} seed={seed}] done {row['seconds']}s params={row['params']}", flush=True)
            if "pass_curve" in row:
                for d in ("2", "3", "6"):
                    pc = row["pass_curve"][d]
                    curve_str = " ".join(f"P{p}={pc[str(p)]:.3f}" for p in EVAL_PASSES)
                    print(f"  curve d{d}: {curve_str}", flush=True)
                print(
                    f"  conv d3 median={row['convergence_d3']['passes_to_converge']['median']} "
                    f"frac={row['convergence_d3']['frac_converged_by128']:.2f} "
                    f"adaptive={row['convergence_d3']['adaptive_accuracy']:.3f}",
                    flush=True,
                )
            if "layer_curve" in row:
                for d in ("2", "3", "6", "8"):
                    lc = row["layer_curve"][d]
                    last = lc[max(lc, key=lambda k: int(k))]
                    curve_dbg = {k: round(v, 3) for k, v in lc.items()}
                    print(f"  layers d{d} final={last:.3f} curve={curve_dbg}", flush=True)
    print("RESULT_JSON " + json.dumps(results), flush=True)
    flush()


if __name__ == "__main__":
    main()
