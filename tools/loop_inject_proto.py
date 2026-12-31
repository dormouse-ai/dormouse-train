"""Input-injection token loops vs plain iteration, depth generalisation (CPU, research-grade).

Question: the production-style iteration h <- norm(Block(h)) with no input
re-injection contracts to an input-independent fixed point (measured on the real
model: two random windows -> final states 1.9e-6 apart; BPB flat from pass 2 even
with per-pass supervision). Huginn-style recurrent depth instead adds the input
embedding at every pass. Does re-injection fix the contraction here?

Task and harness (reused from tools/step_jepa_proto.py): values in Z_64, chains of
add/sub/mul ops. Train on chain depths 1..3, test exact-final-value accuracy at
depths 2/3/6/8. Same block (pre-norm causal transformer, ALiBi, d=160), same data
stream, same steps/batch/lr as the proto token arm.

Arms (exact forms; x = token embedding of the whole sequence, P = pass count):
  A  plain iteration:        h0 = x;  h <- LN(Block(h))        (no re-injection)
  B  input injection:        h0 = 0;  h <- LN(Block(h + x))    (x re-added every pass)
  C  injection + pass emb:   h0 = 0;  h <- LN(Block(h + x + e_p)), e_p learned per-pass
                             embedding, zero-init, table size 16. Training uses at
                             most 6 passes, so e_6/e_7 at test are untrained zeros:
                             passes 7-8 of C therefore degrade gracefully to B.
B uses direct addition (no W_in projection): parameter-matched to A, the cleanest
ablation. No read/write gates in any arm (isolates the injection variable); the
proto token arm's gates are not carried over. Per-pass CE on the ANS head at every
pass in all arms.

Skip-free pure arms (owner extension; block without residual adds, mirroring
production Block.run_pure: mlp(norm2(attn(norm1(x))))):
  A0  pure baseline:        h0=0; h <- LN(BlockPure(h)),          spectral cap 0.9
  A1  pure + h0=x:          h0=x; h <- LN(BlockPure(h)),          spectral cap 0.9
  A2  pure + injection:     h0=0; h <- LN(BlockPure(h+x)),        spectral cap 0.9
  A3  pure + inj, no cap:   h0=0; h <- LN(BlockPure(h+x)),        cap None
Spectral cap mirrors production train/spectral.py SpectrumBound: after every
optimizer step, FFN matrices only (attention qkv/proj excluded, as production)
are rescaled by 20-iteration power iteration so sigma_max <= 0.95*0.9=0.855.
For A2/A3 h0=0 vs x is immaterial at pass 1 (BlockPure reads its input only
through LN1, invariant to positive per-token scale).
Suspect ladder: A0->A1 isolates h0 init (suspect 4); A1->A2 isolates injection
(suspect 3); A2->A3 isolates the spectral cap (suspect 1). Suspect 2
(middle-half vs whole-stack looping) is deferred: this harness has one block, so
there is no layer subset to ablate; it needs a real-model test. Suspect 5 (post-
norm type) and suspect 6 (learned over-relaxation omega) are not ablated in this
run and no claim is made for them; the post-norm here is LayerNorm.
B (residual block + injection) vs A2 (pure block + injection) isolates the
skip-free cost under injection.

Gradient probe (vanishing check), per trained model: on a fixed depth-3 batch
(n=64, Random(202402+depth)), loss = CE at pass 8 only; report
||d loss / d h_p||_F for p=1..7 (states retained) and grad_norm_h1.

Iteration 2 (regime fix): the sampled-pass regime above trained far weaker than
the proto fixed-6 token arm, so accuracy verdicts were regime-bound. Fixed-6
arms (train P=6 every step, test P=8): A0-fixed6 (pure h0=0 cap control),
A3-fixed6 (pure+inj no cap), B-fixed6 (residual+inj). Conditional on a fixed-6
arm reaching d2 >= 0.30: post-norm variants (RMSNorm: x*rstd*weight, eps 1e-5,
no centering; or no norm) and a learned per-pass over-relaxation omega
(h <- h + omega_p*(raw-h), omega init 1.0) on the best fixed-6 form.

Iteration 3 (isolate remaining proto differences): B-fixed6-none (residual+inj,
no post-norm), A3-fixed6-none (pure+inj, no post-norm), A3g-fixed6 (pure+inj,
h0=x, gate-blended h <- (1-beta)h + beta*BlockPure(h+x) with one learned scalar
beta init 0.5, no post-norm), Bg-fixed6 (residual+inj+h0=0, same gate blend, no
post-norm; only if an arm 1-3 reaches d2 >= 0.20). Omega variants of the none /
gated forms exist for the d2 >= 0.30 trigger. Gated arms blend the raw block
output (no post-norm); omega, when combined with gate, blends toward the gated
target: h <- h + omega_p*(target-h).

Iteration 4 (pure-form suspects; base h0=x, BlockPure(h+x), no cap, no post-LN,
fixed-6 train): A3-ptgate copies the proto token gates exactly
(tools/step_jepa_proto.py:126-129,163-166): per-pass Linear(d,1) zero-init,
g = clamp(W_p h + b_p, 0.05, 1.0) per token [B,S,1] -- NO sigmoid in the proto
code, so g=0.05 at init with zero clamp gradient; table 16 (untrained rows stay
0.05). Deviation from proto: proto's first pass is ungated; here every pass is
gated per the arm spec. A3-omega: per-pass omega with clamp-to-last-trained
for passes >=6 (omega index min(p,5)). A3-win: W_in Linear(d,d,bias=False)
identity-init, h <- BlockPure(h + W_in x).

Scale test (iteration 6; LONG/PREINIT): --eval-every N records d2/d3/d6/d8 at
P=8 plus the d6 pass curve P1..8 every N training steps during one run
(cosine schedule over the full --steps); --wall-cap-min stops only at a
checkpoint at step>=8000 (partial run, reached_steps recorded);
--pretrain-steps K first trains the same arm as a plain LM with forced
passes=1 (single-pass CE) for K steps, evaluates it at P=1/P=8, then loads
all weights into a fresh loop-arm model (fresh optimizer/schedule) for the
--steps loop phase. Total steps = K + --steps. If the final checkpoint has
d6>=0.20, pass curves to P=16 are also recorded.

Iteration 5 (CAP8 suspects; base = B-none: residual+inj, h0=0, no post-LN, no cap):
CAP8 samples P log-uniform capped {1..8}: discrete P(P=k) proportional to 1/k
(k=1..8, normalized by H8=761/280=2.717857; probs 1:.368 2:.184 3:.123 4:.092
5:.074 6:.061 7:.053 8:.046, mean 2.945), per-step whole-batch from
Random(seed*999983+step) via one random() draw, per-pass CE mean, no detach,
no damping. CAP8-TBPTT adds h=h.detach() before passes 5,9,... (every 4) in
the forward (forward numerics unchanged; gradient within chunks of <=4
passes, per-pass CE still at every pass). CAP8-DAMP adds fixed beta=0.05:
h <- h + 0.05*(Block(h+x)-h) each pass (Block is the residual block, so the
increment is 0.05*(x + attn/mlp increments of Block(h+x))); 0.05 is the proto
per-token gate floor (iter4) and Bg's learned beta converged to 0.10-0.16
(iter3); per-pass Jacobian ~0.95I+0.05J_block keeps an identity path
(0.95^8=0.66 over 8 passes) while scaling the accumulating increment by 0.05.
Eval for CAP8 arms: accuracy by depth at P=8/16/32 (from per-depth pass
curves to 32), pooled state norm by pass to 32 (report P32/P8 ratio),
two-input (diff) and same-input contraction distances at P32.

Pass sampling (exact): each training step draws P ~ Uniform{1..6} for the whole
batch from Random(seed*999983+step), independent of the data rng
Random(seed*1000003+step) used in the proto, so every arm sees identical data and
identical pass sequences per seed. Test always uses P=8 passes (fixed), so test
passes 7-8 are one step beyond the training range. Chain depth and pass count are
both extrapolated at test (depth 6/8 unseen chains, 8 passes unseen count).

Contraction probes (trained models, 8 passes, depth-3 batches):
  diff-inputs: two independently generated batches, row-paired; report mean L2
    distance between mean-pooled (over real tokens) final states per pass.
  same-input: same batch/x for both strands, second strand starts from a random
    latent of embedding scale; distance decay isolates the iteration map itself.

Proto token-arm reference (gate-blended, fixed 6 passes, 3 seeds, eval_n=500):
d2 0.381, d3 0.146, d6 0.033, d8 0.027 (research/jepa-step-results.json).
Verdict gate: B or C beats A at d6 and d8 by >= 0.10 mean accuracy.

No production code is touched. Run:
  CUDA_VISIBLE_DEVICES= .venv/bin/python tools/loop_inject_proto.py \
    --steps 4000 --seeds 0,1,2 --arms A0,A1,A2,A3,A,B,C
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
TEST_PASSES = 8
TRAIN_PASS_MAX = 6
PASS_EMB_SIZE = 16

FORMS = {
    "A": "h0=x; h<-LN(Block(h)) repeated P times (no injection, no gates)",
    "B": (
        "h0=0; h<-LN(Block(h+x)) repeated P times, x re-added at every pass start"
        " (direct addition, no projection)"
    ),
    "C": (
        "h0=0; h<-LN(Block(h+x+e_p)) repeated P times, e_p zero-init learned pass"
        " embedding (table 16; e_6,e_7 untrained zeros at test)"
    ),
    "A0": (
        "pure block (no residual adds); h0=0; h<-LN(BlockPure(h));"
        " spectral cap 0.9 on FFN after each step"
    ),
    "A1": ("pure block; h0=x; h<-LN(BlockPure(h)); spectral cap 0.9 on FFN after each step"),
    "A2": ("pure block; h0=0; h<-LN(BlockPure(h+x)); spectral cap 0.9 on FFN after each step"),
    "A3": "pure block; h0=0; h<-LN(BlockPure(h+x)); spectral cap None",
    "A0-fixed6": "pure; h0=0; h<-LN(BlockPure(h)); cap 0.9; train P=6 fixed, test P=8",
    "A3-fixed6": "pure+inj; h0=0; h<-LN(BlockPure(h+x)); cap None; train P=6 fixed, test P=8",
    "B-fixed6": "residual+inj; h0=0; h<-LN(Block(h+x)); cap None; train P=6 fixed, test P=8",
    "A3-fixed6-rms": "A3-fixed6 with RMSNorm post-norm instead of LayerNorm",
    "A3-fixed6-none": "A3-fixed6 with no post-norm (Identity)",
    "A3-fixed6-omega": "A3-fixed6 + learned per-pass omega (init 1.0): h<-h+omega_p*(raw-h)",
    "B-fixed6-rms": "B-fixed6 with RMSNorm post-norm instead of LayerNorm",
    "B-fixed6-none": "B-fixed6 with no post-norm (Identity)",
    "B-fixed6-omega": "B-fixed6 + learned per-pass omega (init 1.0): h<-h+omega_p*(raw-h)",
    "A3g-fixed6": (
        "pure+inj; h0=x; h<-(1-beta)h+beta*BlockPure(h+x), beta learned scalar"
        " init 0.5, no post-norm; train P=6 fixed, test P=8"
    ),
    "Bg-fixed6": (
        "residual+inj; h0=0; h<-(1-beta)h+beta*Block(h+x), beta learned scalar"
        " init 0.5, no post-norm; train P=6 fixed, test P=8"
    ),
    "B-fixed6-none-omega": "B-fixed6-none + learned per-pass omega (init 1.0)",
    "A3-fixed6-none-omega": "A3-fixed6-none + learned per-pass omega (init 1.0)",
    "A3g-fixed6-omega": "A3g-fixed6 + learned per-pass omega toward gated target (init 1.0)",
    "Bg-fixed6-omega": "Bg-fixed6 + learned per-pass omega toward gated target (init 1.0)",
    "A3-ptgate": (
        "pure+inj; h0=x; h<-(1-g)h+g*BlockPure(h+x), g=clamp(W_p h+b_p,0.05,1)"
        " per-token proto gates zero-init (no sigmoid, proto code), no post-norm;"
        " train P=6 fixed, test P=8"
    ),
    "A3-omega": (
        "pure+inj; h0=x; h<-BlockPure(h+x) with per-pass omega (init 1.0), omega"
        " clamped to last trained (p>=6 uses omega_5), no post-norm;"
        " train P=6 fixed, test P=8"
    ),
    "A3-win": (
        "pure; h0=x; h<-BlockPure(h+W_in x), W_in Linear(d,d,bias=False)"
        " identity-init, no post-norm; train P=6 fixed, test P=8"
    ),
    "A3-win-ptgate": "A3-win + proto per-token gates",
    "A3-omega-ptgate": "A3-omega (clamped) + proto per-token gates",
    "A3-ptgate-s8": "A3-ptgate retrained P~Uniform{1..8} (depth-generalization follow-up)",
    "A3-win-s8": "A3-win retrained P~Uniform{1..8} (depth-generalization follow-up)",
    "A3-omega-s8": "A3-omega retrained P~Uniform{1..8}; omega clamp at p>=8 none in-range",
    "B-max32": (
        "resid+inj; h0=0; h<-Block(h+x) no post-norm; train P~Uniform{1..32}"
        " per step, test P up to 64"
    ),
    "B-max32-rmsinj": "B-max32 with RMSNorm(x) on injected branch only (state unnormalized)",
    "CAP8": (
        "B-none base (resid+inj, h0=0, no post-LN); train P~log-uniform{1..8}"
        " P(P=k)~1/k, per-pass CE, no detach, no damping"
    ),
    "CAP8-TBPTT": (
        "CAP8 + detach h every 4 passes in training forward (chunks <=4;"
        " per-pass CE every pass; forward numerics unchanged)"
    ),
    "CAP8-DAMP": (
        "CAP8 + fixed beta=0.05: h<-h+0.05*(Block(h+x)-h) each pass"
        " (increment = 0.05*(x+attn/mlp increments)); no detach"
    ),
    "B-lit": (
        "Huginn protocol (Geiping et al. 2025, arXiv:2502.05171 SS3.3): residual+inj,"
        " h0=0, no post-norm; r per step from log-normal Poisson (mean 6, sigma 0.5,"
        " capped 16, locked-step per batch); loss CE at final sampled r only;"
        " TBPTT detach before last k=4 passes; test P=8"
    ),
}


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
    """Pre-norm causal transformer block with ALiBi bias (copied from step_jepa_proto).

    pure=True drops both residual adds (mlp(ln2(attn(ln1(x)))), mirroring production
    Block.run_pure: skip-free inside the block.
    """

    def __init__(self, d: int = 160, heads: int = 4, d_ff: int = 640, pure: bool = False) -> None:
        super().__init__()
        self.pure = pure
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
        att_out = self.proj(out)
        if self.pure:
            return self.mlp(self.ln2(att_out))
        x = x + att_out
        return x + self.mlp(self.ln2(x))


SPECTRAL_TARGET = 0.9

ARM_CONFIG: dict[str, dict] = {
    "A": dict(pure=False, h0="x", inject=False, pass_emb=False, cap=None),
    "B": dict(pure=False, h0="0", inject=True, pass_emb=False, cap=None),
    "C": dict(pure=False, h0="0", inject=True, pass_emb=True, cap=None),
    "A0": dict(pure=True, h0="0", inject=False, pass_emb=False, cap=SPECTRAL_TARGET),
    "A1": dict(pure=True, h0="x", inject=False, pass_emb=False, cap=SPECTRAL_TARGET),
    "A2": dict(pure=True, h0="0", inject=True, pass_emb=False, cap=SPECTRAL_TARGET),
    "A3": dict(pure=True, h0="0", inject=True, pass_emb=False, cap=None),
    "A0-fixed6": dict(
        pure=True, h0="0", inject=False, pass_emb=False, cap=SPECTRAL_TARGET, train_passes=6
    ),
    "A3-fixed6": dict(pure=True, h0="0", inject=True, pass_emb=False, cap=None, train_passes=6),
    "B-fixed6": dict(pure=False, h0="0", inject=True, pass_emb=False, cap=None, train_passes=6),
    "A3-fixed6-rms": dict(
        pure=True, h0="0", inject=True, pass_emb=False, cap=None, train_passes=6, postnorm="rms"
    ),
    "A3-fixed6-none": dict(
        pure=True, h0="0", inject=True, pass_emb=False, cap=None, train_passes=6, postnorm="none"
    ),
    "A3-fixed6-omega": dict(
        pure=True, h0="0", inject=True, pass_emb=False, cap=None, train_passes=6, omega=True
    ),
    "B-fixed6-rms": dict(
        pure=False, h0="0", inject=True, pass_emb=False, cap=None, train_passes=6, postnorm="rms"
    ),
    "B-fixed6-none": dict(
        pure=False, h0="0", inject=True, pass_emb=False, cap=None, train_passes=6, postnorm="none"
    ),
    "B-fixed6-omega": dict(
        pure=False, h0="0", inject=True, pass_emb=False, cap=None, train_passes=6, omega=True
    ),
    "A3g-fixed6": dict(
        pure=True,
        h0="x",
        inject=True,
        pass_emb=False,
        cap=None,
        train_passes=6,
        postnorm="none",
        gate=True,
    ),
    "Bg-fixed6": dict(
        pure=False,
        h0="0",
        inject=True,
        pass_emb=False,
        cap=None,
        train_passes=6,
        postnorm="none",
        gate=True,
    ),
    "B-fixed6-none-omega": dict(
        pure=False,
        h0="0",
        inject=True,
        pass_emb=False,
        cap=None,
        train_passes=6,
        postnorm="none",
        omega=True,
    ),
    "A3-fixed6-none-omega": dict(
        pure=True,
        h0="0",
        inject=True,
        pass_emb=False,
        cap=None,
        train_passes=6,
        postnorm="none",
        omega=True,
    ),
    "A3g-fixed6-omega": dict(
        pure=True,
        h0="x",
        inject=True,
        pass_emb=False,
        cap=None,
        train_passes=6,
        postnorm="none",
        gate=True,
        omega=True,
    ),
    "Bg-fixed6-omega": dict(
        pure=False,
        h0="0",
        inject=True,
        pass_emb=False,
        cap=None,
        train_passes=6,
        postnorm="none",
        gate=True,
        omega=True,
    ),
    "A3-ptgate": dict(
        pure=True,
        h0="x",
        inject=True,
        pass_emb=False,
        cap=None,
        train_passes=6,
        postnorm="none",
        ptgate=True,
    ),
    "A3-omega": dict(
        pure=True,
        h0="x",
        inject=True,
        pass_emb=False,
        cap=None,
        train_passes=6,
        postnorm="none",
        omega=True,
        omega_clamp=True,
    ),
    "A3-win": dict(
        pure=True,
        h0="x",
        inject=True,
        pass_emb=False,
        cap=None,
        train_passes=6,
        postnorm="none",
        win=True,
    ),
    "A3-win-ptgate": dict(
        pure=True,
        h0="x",
        inject=True,
        pass_emb=False,
        cap=None,
        train_passes=6,
        postnorm="none",
        win=True,
        ptgate=True,
    ),
    "A3-omega-ptgate": dict(
        pure=True,
        h0="x",
        inject=True,
        pass_emb=False,
        cap=None,
        train_passes=6,
        postnorm="none",
        omega=True,
        omega_clamp=True,
        ptgate=True,
    ),
    "A3-ptgate-s8": dict(
        pure=True,
        h0="x",
        inject=True,
        pass_emb=False,
        cap=None,
        train_passes="sampled8",
        postnorm="none",
        ptgate=True,
    ),
    "A3-win-s8": dict(
        pure=True,
        h0="x",
        inject=True,
        pass_emb=False,
        cap=None,
        train_passes="sampled8",
        postnorm="none",
        win=True,
    ),
    "A3-omega-s8": dict(
        pure=True,
        h0="x",
        inject=True,
        pass_emb=False,
        cap=None,
        train_passes="sampled8",
        postnorm="none",
        omega=True,
        omega_clamp=True,
    ),
    "B-max32": dict(
        pure=False,
        h0="0",
        inject=True,
        pass_emb=False,
        cap=None,
        train_passes="sampled32",
        postnorm="none",
    ),
    "B-max32-rmsinj": dict(
        pure=False,
        h0="0",
        inject=True,
        pass_emb=False,
        cap=None,
        train_passes="sampled32",
        postnorm="none",
        inj_rms=True,
    ),
    "CAP8": dict(
        pure=False, h0="0", inject=True, pass_emb=False, cap=None,
        train_passes="cap8loguni", postnorm="none",
    ),
    "CAP8-TBPTT": dict(
        pure=False, h0="0", inject=True, pass_emb=False, cap=None,
        train_passes="cap8loguni", postnorm="none", tbptt_every=4,
    ),
    "CAP8-DAMP": dict(
        pure=False, h0="0", inject=True, pass_emb=False, cap=None,
        train_passes="cap8loguni", postnorm="none", damp=0.05,
    ),
    "B-lit": dict(
        pure=False,
        h0="0",
        inject=True,
        pass_emb=False,
        cap=None,
        train_passes="lognorm",
        postnorm="none",
        final_loss=True,
        tbptt_k=4,
    ),
}


def apply_spectral_cap(block: LoopBlock, target: float) -> int:
    """Production-mirrored projected cap: rescale FFN matrices so sigma_max <= 0.95*target.

    Attention qkv/proj stay free, exactly as production SpectrumBound excludes them.
    20 power iterations on W^T W per matrix (scalar form of train/spectral.py).
    """
    aim = target * 0.95
    touched = 0
    with torch.no_grad():
        for lin in (block.mlp[0], block.mlp[2]):
            w = lin.weight
            vec = torch.randn(w.shape[1], 1)
            vec = vec / (vec.norm() + 1e-12)
            norm = vec.new_zeros(())
            for _ in range(20):
                vec = w.transpose(0, 1) @ (w @ vec)
                norm = vec.norm()
                vec = vec / (norm + 1e-12)
            sigma = float(norm.sqrt())
            if sigma > aim:
                w.mul_(aim / sigma)
                touched += 1
    return touched


class RMSNorm(nn.Module):
    """RMSNorm: x * rsqrt(mean(x^2) + eps) * weight; no mean centering, no bias."""

    def __init__(self, d: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight


class LoopInjectModel(nn.Module):
    """One shared block iterated P times; arm selects the pass form (see module docstring)."""

    def __init__(self, arm: str, d: int = 160) -> None:
        super().__init__()
        self.arm = arm
        self.cfg = ARM_CONFIG[arm]
        self.cap_target: float | None = self.cfg["cap"]
        self.emb = nn.Embedding(VOCAB, d)
        self.block = LoopBlock(d, pure=self.cfg["pure"])
        postnorm = self.cfg.get("postnorm", "ln")
        if postnorm == "ln":
            self.norm = nn.LayerNorm(d)
        elif postnorm == "rms":
            self.norm = RMSNorm(d)
        else:
            self.norm = nn.Identity()
        self.head = nn.Linear(d, P)
        if self.cfg.get("omega", False):
            self.pass_omega = nn.Parameter(torch.ones(PASS_EMB_SIZE))
        if self.cfg.get("gate", False):
            self.beta = nn.Parameter(torch.tensor(0.5))
        if self.cfg.get("ptgate", False):
            self.pt_gates = nn.ModuleList(nn.Linear(d, 1) for _ in range(PASS_EMB_SIZE))
            for g in self.pt_gates:
                nn.init.zeros_(g.weight)
                nn.init.zeros_(g.bias)
        if self.cfg.get("win", False):
            self.w_in = nn.Linear(d, d, bias=False)
            nn.init.eye_(self.w_in.weight)
        if self.cfg.get("inj_rms", False):
            self.inj_norm = RMSNorm(d)
        if self.cfg["pass_emb"]:
            # Built last and zero-init: shared params match A/B at init for a given seed,
            # and untrained rows (e_6, e_7) stay zero.
            self.pass_emb = nn.Embedding(PASS_EMB_SIZE, d)
            nn.init.zeros_(self.pass_emb.weight)

    def encode_tokens(
        self, batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """[BOS, v0, op,arg..., ANS] left-padded; returns (ids, key_pad, ans_pos)."""
        b, dmax = batch["op_t"].shape
        length = 2 * dmax + 3
        dev = self.emb.weight.device
        ids = torch.zeros(b, length, dtype=torch.long, device=dev)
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
        key_pad = torch.ones(b, width, device=dev)
        for i in range(b):
            start = ans_pos[i] - real_len[i] + 1
            key_pad[i, start : ans_pos[i] + 1] = 0.0
        return ids, key_pad, torch.tensor(ans_pos, device=dev)

    def initial_state(self, x: torch.Tensor) -> torch.Tensor:
        return x if self.cfg["h0"] == "x" else torch.zeros_like(x)

    def run_passes(
        self,
        x: torch.Tensor,
        key_pad: torch.Tensor,
        passes: int,
        h_init: torch.Tensor | None = None,
    ) -> list[torch.Tensor]:
        h = self.initial_state(x) if h_init is None else h_init
        states = []
        gate_means: list[float] = []
        for p in range(passes):
            tbptt_k = self.cfg.get("tbptt_k")
            if tbptt_k and p == passes - int(tbptt_k) and p > 0:
                h = h.detach()  # Huginn SS3.3: backprop through last k iterations only
            tbptt_every = self.cfg.get("tbptt_every")
            if tbptt_every and p > 0 and p % int(tbptt_every) == 0:
                h = h.detach()  # CAP8-TBPTT: restart gradient chunk every k passes
            if self.cfg.get("win", False):
                inj_x = self.w_in(x)
            elif self.cfg.get("inj_rms", False):
                inj_x = self.inj_norm(x)
            else:
                inj_x = x
            inp = h + inj_x if self.cfg["inject"] else h
            if self.cfg["pass_emb"]:
                inp = inp + self.pass_emb.weight[p]
            block_out = self.block(inp, key_pad)
            if self.cfg.get("ptgate", False):
                g = self.pt_gates[p](h).clamp(0.05, 1.0)
                gate_means.append(float(g.detach().mean()))
                target = (1.0 - g) * h + g * block_out
            elif self.cfg.get("gate", False):
                target = (1.0 - self.beta) * h + self.beta * block_out
            else:
                target = self.norm(block_out)
            if self.cfg.get("damp") is not None:
                target = h + float(self.cfg["damp"]) * (target - h)
            if self.cfg.get("omega", False):
                oi = min(p, TRAIN_PASS_MAX - 1) if self.cfg.get("omega_clamp", False) else p
                h = h + self.pass_omega[oi] * (target - h)
            else:
                h = target
            states.append(h)
        self.last_gate_means = gate_means if self.cfg.get("ptgate", False) else None
        return states

    def forward(
        self, batch: dict[str, torch.Tensor], passes: int = TEST_PASSES, want_all: bool = False
    ):
        ids, key_pad, ans_pos = self.encode_tokens(batch)
        x = self.emb(ids)
        states = self.run_passes(x, key_pad, passes)
        bidx = torch.arange(ids.shape[0], device=ids.device)
        logits = [self.head(st[bidx, ans_pos]) for st in states]
        return logits if want_all else logits[-1]


def masked_mean(h: torch.Tensor, real_mask: torch.Tensor) -> torch.Tensor:
    """Mean over real (non-pad) tokens: h [B,S,D], real_mask [B,S] -> [B,D]."""
    w = real_mask.unsqueeze(-1)
    return (h * w).sum(dim=1) / w.sum(dim=1).clamp(min=1.0)


def train_arm(
    seed: int,
    arm: str,
    steps: int,
    batch_n: int,
    lr: float,
    device: str = "cpu",
    *,
    eval_every: int = 0,
    eval_n: int = 500,
    wall_cap_s: float | None = None,
    pretrained_state: dict | None = None,
    forced_passes: int | None = None,
) -> LoopInjectModel:
    torch.manual_seed(seed)
    model = LoopInjectModel(arm).to(device)
    if pretrained_state is not None:
        model.load_state_dict(pretrained_state)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
    t_start = time.time()
    checkpoints: list[dict] = []
    reached = steps
    for step in range(steps):
        rng = random.Random(seed * 1_000_003 + step)  # identical data stream across arms (proto)
        batch = gen_batch(rng, batch_n, None)
        if device != "cpu":
            batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        if forced_passes is not None:
            passes = forced_passes
        elif model.cfg.get("train_passes") == 6:
            passes = 6
        elif model.cfg.get("train_passes") == "lognorm":
            # Huginn SS3.3 log-normal Poisson, scaled to our test range:
            # tau~N(log(rbar)-sigma^2/2, sigma), r~Poisson(exp(tau))+1, cap 16.
            pass_rng = random.Random(seed * 999_983 + step)
            sigma = 0.5
            lam = math.exp(pass_rng.gauss(math.log(6.0) - 0.5 * sigma * sigma, sigma))
            # Knuth Poisson sampler (lam is single digits here)
            lim = math.exp(-lam)
            prod, kk = 1.0, 0
            while True:
                prod *= pass_rng.random()
                if prod <= lim:
                    break
                kk += 1
                if kk > 64:
                    break
            passes = min(16, max(1, kk + 1))
        elif model.cfg.get("train_passes") == "cap8loguni":
            # Discrete log-uniform on {1..8}: P(P=k) ~ 1/k (normalized by H8).
            pass_rng = random.Random(seed * 999_983 + step)
            u = pass_rng.random() * sum(1.0 / k for k in range(1, 9))
            acc_w, passes = 0.0, 8
            for k in range(1, 9):
                acc_w += 1.0 / k
                if u <= acc_w:
                    passes = k
                    break
        else:
            pass_rng = random.Random(seed * 999_983 + step)
            tp = model.cfg.get("train_passes")
            hi = 32 if tp == "sampled32" else 8 if tp == "sampled8" else TRAIN_PASS_MAX
            passes = pass_rng.randint(1, hi)
        logits = model(batch, passes=passes, want_all=True)
        target = batch["values"][torch.arange(batch_n), batch["depth"]]
        if model.cfg.get("final_loss"):
            # Huginn SS3.3: loss at the sampled recurrence only, not per-pass.
            loss = F.cross_entropy(logits[-1], target)
        else:
            loss = sum(F.cross_entropy(lg, target) for lg in logits) / len(logits)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if model.cap_target is not None:
            model.cap_touched = getattr(model, "cap_touched", 0) + apply_spectral_cap(
                model.block, model.cap_target
            )
        if step % 1000 == 0 or step == steps - 1:
            print(
                f"  arm={arm} seed={seed} step {step} passes {passes}",
                f"loss {float(loss.detach()):.4f}",
                flush=True,
            )
        if eval_every and (step + 1) % eval_every == 0:
            ck_accs = {d: eval_token(model, d, eval_n) for d in (2, 3, 6, 8)}
            ck_curve6 = eval_pass_curve(model, 6, eval_n)
            model.train()
            wall_s = round(time.time() - t_start, 1)
            checkpoints.append(
                {
                    "step": step + 1,
                    "accuracy": ck_accs,
                    "pass_curve_d6": ck_curve6,
                    "wall_s": wall_s,
                }
            )
            print(
                f"CHECKPOINT arm={arm} seed={seed} step={step + 1} wall={wall_s}s "
                f"acc={ck_accs} pass_curve_d6={[round(c, 3) for c in ck_curve6]}",
                flush=True,
            )
            if wall_cap_s is not None and wall_s > wall_cap_s and step + 1 >= 8000:
                reached = step + 1
                print(
                    f"  WALLCAP reached step {reached} wall {wall_s}s > cap {wall_cap_s}s; "
                    "stopping (partial)",
                    flush=True,
                )
                break
    model.checkpoints_ = checkpoints
    model.reached_steps_ = reached
    model.partial_ = reached < steps
    return model


@torch.no_grad()
def eval_token(
    model: LoopInjectModel, depth: int, n: int, passes: int = TEST_PASSES, batch_n: int = 250
) -> float:
    model.eval()
    rng = random.Random(777_000 + depth)  # same eval set for every arm/seed (proto)
    correct = 0
    left = n
    while left:
        b = min(batch_n, left)
        batch = gen_batch(rng, b, depth)
        pred = model(batch, passes=passes).argmax(dim=-1)
        correct += int((pred == batch["values"][:, -1].to(pred.device)).sum())
        left -= b
    return correct / n


@torch.no_grad()
def eval_pass_curve(
    model: LoopInjectModel, depth: int, n: int, passes: int = TEST_PASSES, batch_n: int = 250
) -> list[float]:
    """Accuracy after each pass count 1..passes on the same eval set as eval_token."""
    model.eval()
    rng = random.Random(777_000 + depth)
    correct = [0] * passes
    left = n
    while left:
        b = min(batch_n, left)
        batch = gen_batch(rng, b, depth)
        logits = model(batch, passes=passes, want_all=True)
        target = batch["values"][:, -1].to(logits[0].device)
        for p, lg in enumerate(logits):
            correct[p] += int((lg.argmax(dim=-1) == target).sum())
        left -= b
    return [c / n for c in correct]


def _pooled_trajectory(
    model: LoopInjectModel,
    batch: dict[str, torch.Tensor],
    passes: int,
    h_init: torch.Tensor | None = None,
):
    ids, key_pad, _ = model.encode_tokens(batch)
    x = model.emb(ids)
    real = (key_pad == 0.0).float()
    init = model.initial_state(x) if h_init is None else h_init
    pooled_init = masked_mean(init, real)
    states = model.run_passes(x, key_pad, passes, h_init=h_init)
    pooled = [masked_mean(st, real) for st in states]
    return pooled_init, pooled


def _dist_stats(a_list: list[torch.Tensor], b_list: list[torch.Tensor]) -> dict:
    dists, norms = [], []
    for a, b in zip(a_list, b_list, strict=True):
        dists.append(float(torch.linalg.vector_norm(a - b, dim=-1).mean()))
        norms.append(float(torch.linalg.vector_norm(a, dim=-1).mean()))
    return {
        "dist_by_pass": dists,
        "state_norm_by_pass": norms,
        "rel_dist_by_pass": [d / (nn_ + 1e-12) for d, nn_ in zip(dists, norms, strict=True)],
    }


@torch.no_grad()
def contraction_diff_inputs(
    model: LoopInjectModel, depth: int = 3, n: int = 256, passes: int = TEST_PASSES
) -> dict:
    """Two independent batches at fixed depth, row-paired; pooled-state distance per pass."""
    model.eval()
    b1 = gen_batch(random.Random(424_242 + depth), n, depth)
    b2 = gen_batch(random.Random(515_151 + depth), n, depth)
    init1, pool1 = _pooled_trajectory(model, b1, passes)
    init2, pool2 = _pooled_trajectory(model, b2, passes)
    stats = _dist_stats([init1, *pool1], [init2, *pool2])
    return {
        "dist_init": stats["dist_by_pass"][0],
        **{k: v[1:] for k, v in stats.items() if k != "dist_by_pass"},
        "dist_by_pass": stats["dist_by_pass"][1:],
    }


@torch.no_grad()
def contraction_same_input(
    model: LoopInjectModel, depth: int = 3, n: int = 256, passes: int = TEST_PASSES
) -> dict:
    """Same batch/x, second strand starts from a random latent at embedding scale."""
    model.eval()
    batch = gen_batch(random.Random(313_131 + depth), n, depth)
    ids, key_pad, _ = model.encode_tokens(batch)
    x = model.emb(ids)
    real = (key_pad == 0.0).float()
    g = torch.Generator().manual_seed(999 + depth)
    h_rand = torch.randn(x.shape, generator=g).to(x.device) * float(x.std())
    init_std = model.initial_state(x)
    dist_init = float(
        torch.linalg.vector_norm(
            masked_mean(init_std, real) - masked_mean(h_rand, real), dim=-1
        ).mean()
    )
    pool_std = [masked_mean(st, real) for st in model.run_passes(x, key_pad, passes)]
    pool_rand = [
        masked_mean(st, real) for st in model.run_passes(x, key_pad, passes, h_init=h_rand)
    ]
    stats = _dist_stats(pool_std, pool_rand)
    return {"dist_init": dist_init, **stats}


@torch.no_grad()
def state_norm_curve(
    model: LoopInjectModel, depth: int = 3, n: int = 256, passes: int = 64
) -> list[float]:
    """Mean pooled state norm after each pass 1..passes on a fixed depth batch."""
    model.eval()
    batch = gen_batch(random.Random(424_242 + depth), n, depth)
    ids, key_pad, _ = model.encode_tokens(batch)
    x = model.emb(ids)
    real = (key_pad == 0.0).float()
    states = model.run_passes(x, key_pad, passes)
    return [float(torch.linalg.vector_norm(masked_mean(st, real), dim=-1).mean()) for st in states]


def grad_probe(
    model: LoopInjectModel, depth: int = 3, n: int = 64, passes: int = TEST_PASSES
) -> dict:
    """||d CE(final pass) / d h_p||_F for p=1..passes-1 on a fixed depth-3 batch."""
    model.train()
    batch = gen_batch(random.Random(202_402 + depth), n, depth)
    ids, key_pad, ans_pos = model.encode_tokens(batch)
    x = model.emb(ids)
    states = model.run_passes(x, key_pad, passes)
    for st in states:
        st.retain_grad()
    bidx = torch.arange(ids.shape[0], device=x.device)
    loss = F.cross_entropy(
        model.head(states[-1][bidx, ans_pos]), batch["values"][:, -1].to(x.device)
    )
    model.zero_grad(set_to_none=True)
    loss.backward()
    norms = [float(st.grad.norm()) if st.grad is not None else 0.0 for st in states[:-1]]
    model.zero_grad(set_to_none=True)
    return {
        "loss_final": float(loss.detach()),
        "grad_norm_by_pass": norms,
        "grad_norm_h1": norms[0] if norms else 0.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--eval-n", type=int, default=500)
    ap.add_argument("--arms", default="A0,A1,A2,A3,A,B,C")
    ap.add_argument(
        "--threads", type=int, default=0, help="0 = proto default min(10, torch threads)"
    )
    ap.add_argument("--out", default="")
    ap.add_argument("--device", default="cpu")
    ap.add_argument(
        "--eval-every",
        type=int,
        default=0,
        help="if >0, eval d2/d3/d6/d8 at P=8 + d6 pass curve every N steps during training",
    )
    ap.add_argument(
        "--wall-cap-min",
        type=float,
        default=0.0,
        help="if >0, stop training after this many minutes (only at eval checkpoints, step>=8000)",
    )
    ap.add_argument(
        "--pretrain-steps",
        type=int,
        default=0,
        help="if >0, first train a plain LM (same arm, forced passes=1) for this many steps, "
        "eval it at P=1/P=8, then load its weights into the loop arm and train normally",
    )
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    else:
        torch.set_num_threads(min(10, torch.get_num_threads()))
    results: dict = {
        "steps": args.steps,
        "batch": args.batch,
        "lr": args.lr,
        "seeds": seeds,
        "eval_n": args.eval_n,
        "test_passes": TEST_PASSES,
        "train_pass_sampling": (
            f"per-step Uniform{{1..{TRAIN_PASS_MAX}}} whole-batch,"
            " Random(seed*999983+step); data Random(seed*1000003+step) as proto"
        ),
        "forms": FORMS,
        "arms": {},
        "eval_every": args.eval_every,
        "wall_cap_min": args.wall_cap_min,
        "pretrain_steps": args.pretrain_steps,
    }
    print(
        f"device={args.device} threads={torch.get_num_threads()} steps={args.steps}",
        f"seeds={seeds} test_passes={TEST_PASSES}",
        flush=True,
    )
    arms_list = [a.strip() for a in args.arms.split(",") if a.strip()]
    for arm in arms_list:
        results["arms"][arm] = {}
    # Seed-major order: seed 0 completes for every arm before seed 1 starts, so a
    # cut run still covers all arms on at least one seed (prints are salvageable).
    for seed in seeds:
        for arm in arms_list:
            t0 = time.time()
            print(f"[{arm} seed={seed}] training...", flush=True)
            pretrain_info = None
            pretrained_state = None
            if args.pretrain_steps > 0:
                print(
                    f"[{arm} seed={seed}] pretraining plain LM (forced passes=1) "
                    f"for {args.pretrain_steps} steps...",
                    flush=True,
                )
                pre_model = train_arm(
                    seed, arm, args.pretrain_steps, args.batch, args.lr,
                    device=args.device, forced_passes=1,
                )
                pre_acc_p1 = {
                    d: eval_token(pre_model, d, args.eval_n, passes=1) for d in (2, 3, 6, 8)
                }
                pre_acc_p8 = {
                    d: eval_token(pre_model, d, args.eval_n, passes=8) for d in (2, 3, 6, 8)
                }
                pretrain_info = {
                    "steps": args.pretrain_steps,
                    "accuracy_p1": pre_acc_p1,
                    "accuracy_p8": pre_acc_p8,
                }
                print(f"  pretrain done acc@P1={pre_acc_p1} acc@P8={pre_acc_p8}", flush=True)
                pretrained_state = {
                    k: v.detach().clone().cpu() for k, v in pre_model.state_dict().items()
                }
                del pre_model
            wall_cap_s = args.wall_cap_min * 60.0 if args.wall_cap_min > 0 else None
            model = train_arm(
                seed, arm, args.steps, args.batch, args.lr, device=args.device,
                eval_every=args.eval_every, eval_n=args.eval_n, wall_cap_s=wall_cap_s,
                pretrained_state=pretrained_state,
            )
            npar = sum(p.numel() for p in model.parameters())
            accs = {d: eval_token(model, d, args.eval_n) for d in (2, 3, 6, 8)}
            curve6 = eval_pass_curve(model, 6, args.eval_n)
            contr_diff = contraction_diff_inputs(model)
            contr_same = contraction_same_input(model)
            gprobe = grad_probe(model)
            ext: dict = {}
            if model.cfg.get("train_passes") == "cap8loguni":
                ext = {
                    "pass_curve32_d2": eval_pass_curve(model, 2, args.eval_n, passes=32),
                    "pass_curve32_d3": eval_pass_curve(model, 3, args.eval_n, passes=32),
                    "pass_curve32_d6": eval_pass_curve(model, 6, args.eval_n, passes=32),
                    "pass_curve32_d8": eval_pass_curve(model, 8, args.eval_n, passes=32),
                    "state_norm_by_pass32": state_norm_curve(model, depth=3, passes=32),
                    "contraction32_diff": contraction_diff_inputs(model, passes=32),
                    "contraction32_same": contraction_same_input(model, passes=32),
                }
            if getattr(model, "checkpoints_", []) and model.checkpoints_[-1]["accuracy"][6] >= 0.20:
                ext["pass_curve16_d6"] = eval_pass_curve(model, 6, args.eval_n, passes=16)
                ext["pass_curve16_d2"] = eval_pass_curve(model, 2, args.eval_n, passes=16)
            elif model.cfg.get("train_passes") == "sampled32":
                ext = {
                    "pass_curve64_d2": eval_pass_curve(model, 2, args.eval_n, passes=64),
                    "pass_curve64_d3": eval_pass_curve(model, 3, args.eval_n, passes=64),
                    "pass_curve64_d6": eval_pass_curve(model, 6, args.eval_n, passes=64),
                    "state_norm_by_pass64": state_norm_curve(model, depth=3, passes=64),
                    "contraction32_diff": contraction_diff_inputs(model, passes=32),
                    "contraction32_same": contraction_same_input(model, passes=32),
                }
            row = {
                "params": npar,
                "accuracy": accs,
                "pass_curve_d6": curve6,
                "contraction_diff_inputs": contr_diff,
                "contraction_same_input": contr_same,
                "grad_probe": gprobe,
                "spectral_cap_touched": int(getattr(model, "cap_touched", 0)),
                "arm_config": {str(k): str(v) for k, v in model.cfg.items()},
                "beta": float(model.beta.detach()) if hasattr(model, "beta") else None,
                "gate_mean_by_pass": getattr(model, "last_gate_means", None),
                "pass_omega": (
                    [round(float(v), 4) for v in model.pass_omega.detach()]
                    if hasattr(model, "pass_omega")
                    else None
                ),
                "seconds": round(time.time() - t0, 1),
                "pretrain": pretrain_info,
                "checkpoints": getattr(model, "checkpoints_", []),
                "reached_steps": getattr(model, "reached_steps_", args.steps),
                "partial": bool(getattr(model, "partial_", False)),
            }
            row.update(ext)
            results["arms"][arm][str(seed)] = row
            print(f"[{arm} seed={seed}] params={npar} acc={accs} {row['seconds']}s", flush=True)
            print(f"  pass_curve_d6={[round(c, 3) for c in curve6]}", flush=True)
            cd = [round(v, 6) for v in contr_diff["dist_by_pass"]]
            cs = [round(v, 6) for v in contr_same["dist_by_pass"]]
            gp = [round(v, 6) for v in gprobe["grad_norm_by_pass"]]
            print(f"  contr_diff init={contr_diff['dist_init']:.4f} by_pass={cd}", flush=True)
            print(f"  contr_same init={contr_same['dist_init']:.4f} by_pass={cs}", flush=True)
            print(f"  grad_probe h1={gprobe['grad_norm_h1']:.6f} by_pass={gp}", flush=True)
            if ext and "pass_curve32_d2" in ext:
                for k in ("pass_curve32_d2", "pass_curve32_d3", "pass_curve32_d6", "pass_curve32_d8"):
                    vals = {p: round(ext[k][p - 1], 3) for p in (1, 2, 4, 8, 16, 32)}
                    print(f"  {k} {vals}", flush=True)
                norms32 = ext["state_norm_by_pass32"]
                print(
                    "  state_norm32 "
                    + str({p: round(norms32[p - 1], 2) for p in (1, 2, 4, 8, 16, 32)}),
                    flush=True,
                )
                print(
                    f"  norm32/norm8={norms32[31] / max(norms32[7], 1e-12):.3f}",
                    flush=True,
                )
                d32 = ext["contraction32_diff"]["dist_by_pass"][-1]
                s32 = ext["contraction32_same"]["dist_by_pass"][-1]
                print(f"  contr32 diff={d32:.4f} same={s32:.4f}", flush=True)
            elif ext:
                for k in ("pass_curve64_d2", "pass_curve64_d3", "pass_curve64_d6"):
                    vals = {
                        p: round(ext[k][p - 1], 3)
                        for p in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64)
                    }
                    print(f"  {k} {vals}", flush=True)
                norms = {
                    p: round(ext["state_norm_by_pass64"][p - 1], 2)
                    for p in (1, 2, 4, 8, 16, 32, 48, 64)
                }
                print(f"  state_norm64 {norms}", flush=True)
                d32 = ext["contraction32_diff"]["dist_by_pass"][-1]
                s32 = ext["contraction32_same"]["dist_by_pass"][-1]
                print(f"  contr32 diff={d32:.4f} same={s32:.4f}", flush=True)
    for arm in arms_list:
        done = [s for s in seeds if str(s) in results["arms"][arm]]
        if done:
            mean_acc = {
                str(d): round(
                    sum(results["arms"][arm][str(s)]["accuracy"][d] for s in done) / len(done), 4
                )
                for d in (2, 3, 6, 8)
            }
            results["arms"][arm]["mean_accuracy"] = mean_acc
            results["arms"][arm]["mean_over_seeds"] = done
            print(f"[{arm}] mean_accuracy={mean_acc} over seeds={done}", flush=True)
    print("RESULT_JSON " + json.dumps(results), flush=True)
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(results, fh, indent=2)


if __name__ == "__main__":
    main()
