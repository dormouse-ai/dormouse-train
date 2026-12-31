# RESEARCH50 — optimizer-memory revival: four designs, ranked, each against the gate it failed

**Date:** 2026-12-13. **Status:** DESIGN ONLY. No new measurement in this file.
Every number below is either MEASURED in `research/VRAM-LEAN.md` (2026-12-12,
CPU/synthetic) or labelled ESTIMATE/PREDICTED. Code references are to
`src/dormouse_train/optim/` as of VRAM-LEAN §9.

## 0. Verdict (ranked)

| rank | design | gate it must pass | failed prototype number | new mechanism (one line) | stack B/p (ESTIMATE) | pass prob. (judgment) |
|---|---|---|---|---|---|---|
| 1 | **D2 Factored-v** (promote reference arm) | synthetic Δ@200 ≤ +0.02 | already passes: −0.0133 | fp32 row/col `v` factors cannot block-collapse; eps floor 1e-4 | 4.05 (Tier-1 row, VRAM-LEAN §4) | high — measured pass, replication only |
| 2 | **D3 Ternary master, deterministic flip accumulator** | code agreement ≥99% | 76.7% @800 shared-delta | sigma-delta: flip on threshold crossing, SR only for residue requantisation | master 1.25 packed (0.244 + 0.977 residue) | medium-high — tracking error bounded by construction |
| 3 | **D1 GaLore moment rotation (LDAdam transport)** | synthetic Δ@200 ≤ +0.02 | +0.237 @200 (r32/K50) | transport `m` by R, `v` by R∘R; keep global age; β2 0.999→0.99 | states 0.40 weighted (0.305 + 0.097 basis) | medium — primaries strong at scale; synthetic truncation may dominate |
| 4 | **D4 Fixed-grid int8 master, sigma-delta residue** | beat bf16-master ref (rel err ≤0.061 @800) | int8 master 86.0% @800, rel err 0.263 | stationary block grid + int8 sub-grid residue; SR demoted to residue only | 2.004 B/p — same bytes as bf16 master | low-medium — must beat bf16 at equal bytes to earn existence |

Composability (ESTIMATE, from VRAM-LEAN §4 anchors): D2+D3+int8-grads =
1.01 + 1.25 + 1.00 ≈ **3.26 B/p** with no subspace truncation anywhere;
D1+D3+int8-grads = **2.65 B/p** (the Tier-2 headline, now with fixes);
D2 alone with bf16 weights/int8 grads = 4.05 B/p. D4 is a leaf component
(non-ternary params are 2.3% of the 191M skeleton, VRAM-LEAN §4), not a stack.

Two cross-cutting invariants every design inherits (MEASURED, VRAM-LEAN §3.1):
eps ≥ 1e-4 for any int8-`v` arm (eps=1e-8 with int8 `v` diverges: loss
485,089 @200; eps=1e-4 tracks fp32 AdamW 0.0434 vs 0.0362; eps=1e-2
undertrains 0.438); int8 gradients with SR and **no** error feedback pass
(+0.000002 @200, rel. err 1.16%) and stay in all stacks below.

## 1. The exact gates failed (verbatim anchors)

Protocol A — synthetic regression (VRAM-LEAN §3.1): `y = X·W*`, 4096×256,
teacher 256×128, minibatch 32, lr 1e-3, β=(0.9, 0.999), eps=1e-4 all arms,
same init/batch sequence, loss = full-data MSE. External ref AdamW8Bit:
0.043389 @200. **Gate: Δ@200 ≤ +0.02.**

| arm | @200 loss | Δ@200 | gate |
|---|---|---|---|
| Factored-v + int8 m (ref harness) | 0.030137 | **−0.0133** | PASS |
| Factored-v, no momentum | 0.037113 | −0.0063 | PASS |
| GaLore r32 K50 (engine) | 0.280589 | **+0.237** | FAIL |
| GaLore r32 K10 | 0.206816 | +0.163 | FAIL |
| Adam8 + int8 grads SR, no EF | 0.043391 | +0.000002 | PASS |

Protocol B — shared-delta master fidelity (VRAM-LEAN §3.2): fp32 AdamW8Bit
trajectory, 256×256, lr 3e-4, 800 steps, fixed random grads, every master
applies the *same* fp32 deltas. **Gate: ternary-code agreement ≥99%.**

| master | rel err @100/@800 | agreement @100/@800 | gate |
|---|---|---|---|
| bf16 master (ref) | 0.022 / 0.061 | 99.4% / 98.4% | FAIL @800 |
| int8 master (ref) | 0.104 / 0.263 | 94.3% / 86.0% | FAIL |
| codes-only ternary (engine) | 0.579 / 0.631 | 86.1% / **76.7%** | FAIL |

Note the gate is harsh even for reference arms (Protocol B @800 fails bf16
too, because a random-walk trajectory parks many elements within one step
of a ternary threshold). Operational pass criteria in §6 therefore require
beating the bf16 reference arm @800, with ≥99% kept as the @200 stretch gate.

## 2. D2 — Factored second moments (rank 1: promote the arm that already passes)

**Why the prototype failed:** it did not. Factored-v passed Protocol A with
and without momentum (−0.0133 / −0.0063). It was excluded from the engine
only by the single-path ruling (VRAM-LEAN §5: Tier-1 arms survive "only as
the external reference harness"). This revival is therefore a ruling
re-open, not a mechanism invention — VRAM-LEAN §5 itself names this as the
honest escalation ("re-open the single-path ruling with these numbers, not
to smuggle Tier-1 in").

**Mechanism (unchanged from `factored.py`):** for eligible 2-D matrices
(decay group, both dims ≥64, ≥16384 elems; token table/norms/small keep
per-element int8 `v`) keep fp32 `v_row (r,1)`, `v_col (1,c)` as running
means of `g²` (`factored.py:193-200`), read `v̂_ij = v_row_i·v_col_j/mean(v_row)`.
This is the Adafactor rank-1 factored second moment [2]: row/col sums of the
smoothed accumulator are linear, so they commute with exponential smoothing,
and the outer product is the I-divergence-optimal rank-1 approximation.
The load-bearing property on our gate: a mean over ≥64 squared gradients
cannot round to zero the way an int8 block code can, so the eps-collapse
divergence of per-element int8 `v` does not exist here (VRAM-LEAN §3.1
reading (c)).

**Changes vs prototype (spec):**

1. `eps` default 1e-8 → **1e-4** (`factored.py:100`). The Protocol A pass was
   measured at eps=1e-4 for every arm; the code default still says 1e-8.
   The gate replication must run the shipped default, not the bench override.
2. Optional **update clipping** (Adafactor [2] §6): scale the per-matrix
   update down when `RMS(m/(sqrt(v̂)+eps)) > d=1`. D2a (primary) = measured
   config, no clipping, to replicate −0.0133→Δ≤+0.02 exactly. D2b (+clip)
   is the real-training variant: in [2] clipping is what rescues no-warmup
   training (BLEU 0.1 → 22.4). Do not conflate the two arms in the gate.
3. Escalation only if real-shape fails: block-factored `v` (column blocks of
   128: `v_row` per row×block, `v_col` per column) — still ~0.03 B/p.
   Not in the primary spec (one change at a time).

**Bytes:** `v` factors 4(r+c) B = 0.0071 B/p @768×3168 (`factored.py:8-9`);
+ int8 `m` 1.002 → states ≈1.01 B/p eligible. The fp32 factors are a ledger
exception of `r+c` elements per matrix (0.17% of matrix elems at 768×3168);
stated, not hidden. Stack with bf16 weights + int8 SR grads: 4.05 B/p
(VRAM-LEAN §4 Tier-1 ESTIMATE).

**Kill criteria:** replication Δ@200 > +0.02 (would indict the bench, not the
mechanism — stop and re-audit Protocol A); or skeleton Δ@200 > +0.02
(real-shape, §6) with D2b not recovering it.

## 3. D3 — Code-only ternary master with deterministic flip accumulator (rank 2)

**Why the prototype failed (76.7% @800):** two stacked lossy steps per step
in `ternarymaster.py:98-108` — (i) stochastic rounding of `total/scale` to
an integer: the flip *timing* is a coin toss each step, so code trajectories
random-walk away from the fp32 trajectory even though flips are unbiased in
expectation; (ii) the residue is then re-quantised by `quantize()`
(`eightbit.py:252-257`) into 2048-blocks with a **fresh absmax scale every
step**, so a small residue in a block with one outlier is stored on a coarse
grid and rounded (deterministically) — sub-threshold accumulation is partly
erased each step. VRAM-LEAN §3.2 names exactly this: "stochastic flips +
block-quantised residue lose exactly the sub-threshold accumulation that
decides crossings."

**New mechanism (sigma-delta / deterministic flip accumulator):** work in
row-scale units. Per element keep residue `a ∈ [-1, 1)` (units of row scale),
stored as int8 `q` on a fixed grid, step = scale/128 (128 levels per unit):

```
total_u = code + a + delta/scale_row          # fp32, transient
code'   = clamp(round_half_away(total_u), -1, 1)
a'      = total_u - code'                      # in [-0.5, 0.5) unless clamped at saturation
q       = SR_quantise(a' * 128)                # int8, fixed grid — SR ONLY here
```

Three properties the prototype lacks: (1) flip timing is deterministic —
the code flips exactly when the accumulated total crosses a half-level
boundary, so cumulative applied delta tracks cumulative requested delta
within one residue grid step plus the ≤±0.5-level rounding remainder, with
no per-step coin toss; (2) the residue grid is tied to the row scale
(absolute resolution scale/128), not to a per-block absmax that drifts with
outliers; (3) SR survives only where it is unbiased *and* low-variance —
quantising a residue whose grid step is scale/128 — which is the
VRAM-LEAN §8 prescription verbatim ("reserving stochastic rounding for
residue quantisation only"). SR for residue is also what defeats the stall
mode: a persistent delta below half a grid step is lost forever under
deterministic requantisation (state resets to the same grid point), but SR
preserves it in expectation [5][6]. Saturation: at code=±1 with `a'` pushed
past ±0.5 by same-sign deltas, `a'` ∈ [0.5, 1) is representable in the
[-1,1) range above, so reversal information is not destroyed; beyond 1.0
level of overshoot it clips — measured via saturation fraction in the gate
(§6). Row scale stays fixed-at-init in the primary spec (one change at a
time); the scale-velocity buffer of VRAM-LEAN §8.5 is D3-S, gated only if
saturation fraction >1% of elements.

**Bytes:** codes packed 2-bit 0.244 + residue int8 0.977 (weighted, 191M
shapes, VRAM-LEAN §4) + bf16 row scales ≈0.002 → **master ≈1.22 B/p packed**
(vs 1.25 in the prototype accounting; the 2048-block residue scales,
≈91k bf16 elems, are deleted). In-memory unpacked codes: 1.98 B/p.

**Predicted gate outcome (PREDICTED, unmeasured):** agreement @200 ≥99%,
@800 ≥98.4% (bf16 ref), rel err @800 ≤0.10; closed-loop Protocol A (D3 as
master under resident AdamW8Bit deltas — note Protocol A arms so far used
bf16/fp32 masters, so D3 needs its own closed-loop Δ@200 ≤+0.02 criterion).
**Kill:** cumulative tracking error (measured directly: `|code·scale +
dequant(q) − Σδ|` per element over Protocol B) exceeds 0.05·scale RMS @200,
or agreement @200 <99% with tracking error inside bound (would indict the
fixed row scale, escalate to D3-S or kill).

## 4. D1 — GaLore moment rotation fix (rank 3)

**Why the prototype failed (+0.237 @200, r32/K50; +0.163 @K10):** three
compounded costs, in `galore.py`:

1. **Reset:** `_reproject` (`galore.py:159-168`) zeroes projected `m`, `v`
   at every re-projection (K=50: 4 resets in a 200-step gate).
2. **Age miscalibration (the sharp bug):** the step counter is *not* reset,
   and the denominator uses global age (`galore.py:211`):
   `sqrt(v)/(1−β2^k)^0.5`. After a reset at local age t′, the applied ratio
   is the true ratio × `(1−β1^t′)/sqrt(1−β2^t′)` — with β=(0.9, 0.999) that
   factor is **6.5 at t′=10, 4.5 at t′=50, 2.35 at t′=200** (ESTIMATE
   arithmetic). A just-reset moment therefore produces oversized updates for
   hundreds of steps. The 2026 subspace-refresh study [4] isolates exactly
   this variable: resetting `v` while keeping the *global* bias-correction
   age raises perplexity ~64× over no-reset in GaLore-1B; restarting the
   age recovers carry-level quality. Our prototype is (accidentally) their
   failing branch.
3. **Truncation:** between re-projections the basis is stale and gradient
   energy outside the rank-32 subspace (75% of 128 cols on the synthetic
   teacher) is discarded. Reset→transport fixes (1)+(2) only.

**New mechanism (LDAdam transport [3], made precise for our right-sided
projection):** let `P_old, P_new` be the `(c,k)` fp32 bases before/after
re-projection, `R = P_newᵀ P_old` `(k,k)`. Moments live on `(r,k)`:

```
m' = m @ Rᵀ
v' = (1−β2^t) · | (R∘R)ᵀ·(v̂ − m̂²) + (m̂ @ Rᵀ)² |        # per [3] Alg.1 line 15
```

where `m̂, v̂` are bias-corrected (`m̂=m/(1−β1^t)`, etc.), `∘` is elementwise
square, and storage is the uncorrected form. `m` transport is exact (it is a
vector; [3] Prop. via change of basis, [4] Prop. 3). `v` transport is the
statistical estimator of [3] Eq. 5: expected squared projected gradient in
the new basis ≈ `Σ_j R_ji²·Var_j + (Σ_j R_ji·m̂_j)²`, with the
independence approximation for cross terms and clipping at 0. **Global age
is kept** — transported moments are not reset, so `(1−β^t)` stays correct.
Basis: SVD of the interpolated matrix `B = ρ·(m @ P_oldᵀ) + (1−ρ)·G_t`,
ρ=β1 ([3] §3.3), instead of the instantaneous gradient — one SVD per
re-projection, same cost class as now (34.1 s for two 768-col matrices on
loaded CPU, VRAM-LEAN §3.3; GPU cost still PENDING §3.4). β2: 0.999→**0.99**
(τ_v 1000→100 steps, comparable to K=50 refresh) and β1→0.908 per the LDAdam
consistency condition `β2 = (1−β2)(β1/(1−β1))²` ([3] §3.4); [4] measures
transport and shorter β2 as *partially independent* remedies (Pythia-1B/40k:
carry@0.999 22.07 PPL → transport@0.999 18.73 → transport@0.99 16.92; basis
averaging over 10⁴ steps does **not** help, span 0.36 PPL — plan item (b) of
VRAM-LEAN §8.1 is therefore dropped in favour of interpolation+transport).
**Error feedback: rejected in our stack.** LDAdam's generalized EF needs a
full-size buffer; stored in `p.grad` it is free there, but our grads are
measured best as int8 SR with no EF (+0.000002; int8 EF measured *worse*,
1.62% vs 1.16% rel err, at 2.00 B/p — VRAM-LEAN §3.3). A bf16 EF buffer
would add 2.00 B/p and erase the GaLore saving. Optional variant D1-EF:
fold the projection residual into the next step's projected gradient only
(zero stored bytes, transient fp32 grad already exists in `step`) — test
only if D1 primary passes and has margin to attribute.

**Bytes:** unchanged — projected int8 moments 0.305 + e4m3 basis 0.097
weighted B/p (VRAM-LEAN §4); transient `R` is 128×128 fp32 per matrix at
refresh only. Optional hybrid D1b: factored `v` *inside* the subspace
(`v_row (r,1)`, `v_col (1,k)` fp32 on the projected matrix) removes the
int8-`v` eps exposure entirely at ~0.01 B/p — specify if D1 passes but
shows eps sensitivity.

**Attribution arms (the decisive part):** (i) current reset+global-age
(replicate +0.237); (ii) reset+local-age-restart (isolates bug 2 alone);
(iii) transport, β=(0.9,0.999); (iv) transport, β=(0.908,0.99);
(v) K=∞ rank-32, no refresh (truncation-only floor). **Pass:** (iii) or (iv)
Δ@200 ≤+0.02. **Kill (pre-registered):** if arm (v) truncation-only
Δ@200 > +0.02, no rotation fix can pass Protocol A at rank 32 on a
full-rank teacher — GaLore revival then lives or dies on the real-shape
skeleton gate (§6), where LLM gradients are empirically low-rank [1];
do not spend further synthetic iterations. Note [1] itself reports
GaLore ≈ full-rank only at rank = ¼·d_model (128/256, 256/768, 512/2048)
and degrading below — our rank-32/128 synthetic is ¼, borderline.

## 5. D4 — 8-bit master with SR, revived as fixed-grid sigma-delta (rank 4)

**Why the prototype failed (86.0% @800, rel err 0.263):** `int8master.py:65-83`
stochastically rounds `dequant(master)+delta` onto a 2048-block grid whose
scale is **recomputed from the target absmax every step**. Two defects:
the grid itself drifts (stored codes change meaning when the scale moves —
even a no-op delta re-quantises the weight), and SR flip timing adds a
random walk on top of a trajectory that is already a random walk. No
residue is kept, so sub-grid deltas survive only in expectation.

**New mechanism:** stationary grid + sigma-delta residue, SR demoted
(same pattern as D3, linear grid instead of ternary):

```
scale_b fixed at init = block_absmax/127        # 2048-blocks, fp32 (ledger: 0.002 B/p)
total   = dequant(code) + delta + dequant(residue)
code'   = clamp(round(total/scale_b), -127, 127)          # deterministic RTN flip
residue = total − code'·scale_b  ∈ [−0.5, 0.5)·scale_b     # quantise SR to int8, step scale_b/128
overflow(target beyond ±127·scale_b): scale_b ×2, codes ≫1 # rare, whole-block
```

This is the ECO lesson [7] applied without ECO's machinery: ECO (2026)
shows master-free quantized training works when quantization error is
*fed back* rather than discarded (there, into the momentum buffer at zero
extra bytes; here, into an explicit residue — we reject the momentum-buffer
route for the primary spec because our `m` is itself int8-block-quantised
and absorbing master error of grid magnitude into it couples two error
sources; ECO-into-`m` is a comparator arm, not the primary). SR retained
for weights-without-master is supported by [5][6] (bf16+SR matches/beats
fp32-master mixed precision at 6.7B scale [6]); what changes is that SR no
longer decides flips — it only requantises a residue 128× finer than the
flip grid, so its variance per step is bounded by (scale_b/128)²/12 instead
of (scale_b)²/12.

**Bytes (stated plainly):** code 1.000 + residue 1.000 + scales 0.002 =
**2.004 B/p — identical to the bf16 master it replaces.** The saving is
vs an fp32 master (4 B/p), not vs bf16. D4 therefore earns its place only
(a) for non-ternary params (2.3% weighted: 0.023→0.046 B/p stack impact,
negligible either way), or (b) if it *beats* the bf16 arm on Protocol B at
equal bytes (linear per-block grid vs bf16's value-relative grid is the
only edge). **Pass criterion is beating bf16 ref (rel err ≤0.061 @800,
agreement ≥98.4% @800), stretch ≥99% @800. Kill:** fails to beat bf16 ref →
drop D4 entirely; bf16 master is simpler and already measured. Do not
revive it on bytes grounds — there are none.

## 6. Decisive 200-step gate harness (all designs, one protocol)

Run before any adoption claim; extends VRAM-LEAN §§3.1–3.2 without changing
their definitions. Same synthetic problems, same ref arms measured in the
same run (never trust the printed anchors alone):

- **Protocol A′** = §3.1 exactly (lr 1e-3, β=(0.9,0.999) except D1 arm (iv),
  eps=1e-4 all arms incl. shipped defaults) reported @100/@200, seeds 0,1,2.
  Pass per design: Δ@200 vs same-run resident AdamW8Bit ≤ **+0.02** (max over
  seeds) *and* no divergence in any seed. D1 additionally runs arms (i)–(v).
- **Protocol B′** = §3.2 exactly, reported @100/@200 (primary) and @800
  (secondary), seeds 0,1,2. Pass: agreement @200 ≥99% **and** @800 ≥98.4%
  (bf16 ref) with rel err @800 ≤0.061. Report cumulative tracking error for
  D3/D4 (design invariant, §3/§5) and saturation fraction for D3.
- **Bytes:** measured allocations from state dicts (shapes×itemsize), not
  formulas alone; report packed and unpacked for codes.
- **Real-shape confirmation (only for designs passing A′/B′):** 191M skeleton
  (`configs/train138m.toml`, 8192 tok/step), 200 steps, loss vs resident
  AdamW8Bit and vs D2a; GPU commands exactly as VRAM-LEAN §3.4 (still
  PENDING there — GPU1 was never free; CPU timing is not a tok/s proxy).
  Re-projection SVD cost included in step time for D1.
- **Kill discipline:** a design that fails its pre-registered criterion is
  dead, not re-tuned on the same gate. One retry with new evidence
  (different mechanism, e.g. D1-EF, D3-S scale update, D2b clipping), then
  stop. Expected order of execution: D2a replication (cheapest, already
  measured pass) → D3 → D1 attribution arms → D4 last (only if still
  needed for non-ternary params).

## 7. Primaries

[1] Zhao, Zhang, Chen, Wang, Anandkumar, Tian. *GaLore: Memory-Efficient
LLM Training by Gradient Low-Rank Projection.* ICML 2024. arXiv:2403.03507.
— rank-¼·d_model needed; 8-bit GaLore −82.5% optimizer memory; subspace
switching every T∈[50,1000] with moment reset (the cost measured here).

[2] Shazeer, Stern. *Adafactor: Adaptive Learning Rates with Sublinear
Memory Cost.* ICML 2018. arXiv:1804.04235. — factored rank-1 second moment
(row/col sums, I-divergence optimal); update clipping d=1 rescues
no-warmup instability; β2/decay pathology diagnosis.

[3] Robert, Safaryan, Modoranu, Alistarh. *LDAdam: Adaptive Optimization
from Low-Dimensional Gradient Statistics.* ICLR 2025. arXiv:2410.16103.
— projection-aware moment transport (`m` by R, `v` by R∘R + cross term),
interpolated subspace `B_t = ρ·Ûm̂ + (1−ρ)A_t`, β2=0.99/β1≈0.908 consistency,
generalized error feedback (rejected here on bytes, §4).

[4] *No Subspace to Track: Non-Identifiability and Optimizer State in
Low-Rank Training.* arXiv:2607.05872 (2026). — top-r gradient subspace past
a ~39/128 reproducible core is estimator noise; transport beats carry
(18.7 vs 22.1 PPL, Pythia-1B/40k) and β2=0.99 helps independently; basis
averaging over 10⁴ steps does not stabilise the basis (84% of max rotation)
— kills VRAM-LEAN §8.1(b). Companion result in the same line: resetting `v`
with global (vs restarted) bias-correction age is the failure, not the
history loss itself.

[5] Kalamkar et al. *Revisiting BFloat16 Training.* arXiv:2010.06192. —
SR on the weight update only makes the rounded update unbiased and removes
the small-update stall under round-to-nearest.

[6] Ozkara et al. *Stochastic Rounding for LLM Training: Theory and
Practice.* AISTATS 2025 (PMLR 258). — BF16+SR ≥ (BF16,FP32) mixed precision
to 6.7B, −30% memory, 1.54× throughput; SR theory under Adam.

[7] *ECO: Quantized Training without Full-Precision Master Weights.*
arXiv:2601.22101 (2026). — master-free FP8 training works iff quantization
error is fed back (into momentum, zero extra bytes); naive master removal
+ SR alone leaves a loss gap. Basis for D4's residue feedback and the
rejected ECO-into-`m` comparator.

[8] Zhang et al. *APOLLO: SGD-like Memory, AdamW-level Performance.*
MLSys 2025. arXiv:2412.05270; and Dettmers et al. *8-bit Optimizers via
Block-wise Quantization.* arXiv:2110.02861. — APOLLO: keep the full-rank
update, compress only the channel-wise scaling factor (rank-robust where
GaLore is not) — named here as the pre-registered fallback if D1 arm (v)
kills GaLore on Protocol A′. 8-bit Adam: blockwise dynamic quantization
(2048-blocks, as in our `eightbit.py`) matches 32-bit states; SR abandoned
there for Adam/momentum, noted as effective for wide-dynamic-range states.

Internal anchors: `research/VRAM-LEAN.md` §§3.1–3.3, §8 (all MEASURED gates
above); `optim/galore.py:159-168,211` (reset + global age), `optim/factored.py:100,193-200`
(eps default, factor update), `optim/ternarymaster.py:98-108` (SR flip +
block residue), `optim/int8master.py:65-83` (drifting grid, no residue),
`optim/eightbit.py:252-257` (deterministic block quantiser).
