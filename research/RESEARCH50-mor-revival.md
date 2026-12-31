# RESEARCH50 — MoR revival: price as quota, not as loss

Researcher R09, 2026-12-13. **Design + experiment spec. No new measurement.**
Evidence tags: **MEASURED** (number on disk, file:line), **DECISION** (this
doc), **UNKNOWN** (needs the run in §4).

## 0. Bold thesis

**Our router did not fail to learn. It learned exactly what we priced.**

A jointly trained soft router with loss `L = Σ w_t·CE_t + λ·E[passes]`
(`tools/adaptive_loop_proto.py:31-32`) pays the price *now*, on step 1,
while the utility of a late pass does not exist until the backbone has
been trained through that pass for hundreds of steps. Collapse to the
cheapest exit is therefore not a bug, a bad seed, or a bad λ. It is the
loss-optimal strategy in the only regime where the router can act, and
once taken it is absorbing: `alive_2 ≈ 0` zeroes the CE weight of every
later pass, so the passes whose utility would have justified staying
alive never receive the gradient that would create that utility. Price
wins the credit-assignment race against utility every time the two are
put on the same differentiable path during utility formation.

Consequences, stated as design law:

1. **Price must never be a loss term competing with CE on a shared
   backbone while pass utility is still forming.** It must be a
   *constraint enforced outside the differentiable path*: a quota
   (expert-choice top-k, MoR's primary form) or a hard cap with an
   external dual controller. The router then solves a ranking problem
   ("which tokens gain most from one more pass?"), which is learnable
   from step 0, instead of a stopping problem ("is compute worth it
   yet?"), which is not learnable until the answer is already yes.
2. **The absorbed state is the default outcome of any soft-price router,
   including a budget-conditioned one.** `SUPERADAPTIVE.md` §2/§4
   already names this (F1/F3) and guards it with λ curriculum +
   minimum-usage floors. Those guards are DECISION, unproven. A quota
   needs no guard: collapse is ruled out by construction (§5 invariant).
3. **Revival is conditional on the substrate, not only the router.**
   Production loops already lost to a deeper twin on real text at
   iso-applications (**MEASURED**, §1). A ranking gain over a fixed
   loop is worthless for pretrain if it does not also close the
   substrate gap to DEEP. Any MoR revival that compares only against
   FIXED-loop is answering the wrong question.

MoR's published form already embodies (1): expert-choice routing with a
*static* per-step token budget (`k_r` sequenced `N_r/N_r … 1/N_r`), a
router trained by an auxiliary loss to predict its own top-k selection,
and thresholded inference without future tokens (Bae et al.,
arXiv:2507.10524 §2.2.1; repo summary `FRONTIER-IDEAS.md:296-307`).
Our collapsed prototype was ACT hazard halting — a different mechanism
that shares only the word "router" with MoR. **We have never run MoR's
primary form at a horizon where its substrate works. The revival below
runs exactly that, against the controls that can kill it.**

## 1. Postmortem: three distinct collapses, one shared shape

Do not conflate these. Each was measured separately, and each kills a
different naive revival.

### 1.1 Priced soft halting collapsed to cheapest (**MEASURED**)

`research/ADAPTIVE-LOOP.md` (salvage run: 300 steps, seed 0, λ=0.02;
full 4000-step protocol not run — stated in file:3-6,79-92):

| signal | value | gate |
|---|---|---|
| exit@pass1 fraction | **100%** (2000/2000) | fail if >90% |
| mean passes, depths 2/3/6/8 | 1.0 / 1.0 / 1.0 / 1.0 | — |
| passes-vs-depth Pearson r | **0.0** | flat ⇒ negative |
| exit = oracle(depth) | **0.0%**, MAE 3.75 passes | — |
| training E[passes] (last 100) | 1.02 | router saturated p₁≈1 |
| ADAPT@6 vs FIXED@1 (matched 1.0 passes) | .034 vs .026 (+0.8pt) | gate ≥5pt: NOT SHOWN |

File's own mechanism, lines 142-147: at that horizon per-pass CE gaps
are **smaller than λ=0.02 nats/pass**, so exit-at-1 is loss-optimal,
and the weighted CE then trains ADAPT as a 1-pass model because
`alive_2 ≈ 0` kills later CE weight. ORACLE also showed no headroom at
300 steps (lines 125-129): passes 2-8 had learned almost nothing yet.
So the run proves the race exists; it does **not** prove allocation has
no headroom at full horizon. Both readings matter (§4 keeps both arms).

### 1.2 Learned self-pricing collapsed to the floor (**MEASURED**)

`research/SELFHPARAMS-REFUTED.md:21,26-29`: given freedom over its own
auxiliary weights, the model drove `loop_loss_weight` 0.5→0.05 (floor)
and finished +0.028 BPB worse. Any mechanism whose loss weight is
learned will be learned *off*, because an aux loss only adds loss
(file:26-27). This is why λ in both the proto and `SUPERADAPTIVE.md`
§2 is a fixed external constant — correct, and already incorporated.
Revival must not re-litigate it: **λ/quota is never a parameter.**

### 1.3 The loop substrate itself lost on real text (**MEASURED**)

`research/LOOP-REALTEXT.md:89-93,153-160`: 6 distinct layers ×2 passes
vs 12 distinct ×1, equal applications/token (12), tokens (49.152M),
seed, LR. LOOP finished **+0.188 BPB** behind DEEP (journal) / **+0.372**
(checkpoint-reproducible), gate was ≤+0.01 viable / >+0.03 rejected.
Pass curve degrades past trained P=2 (P4 3.12, P8 4.51, P32 5.87 BPB);
state RMS inflates 4.4→120.7 while two-input states converge
(cos 0.9988) — extra passes contract toward an input-insensitive
state (lines 128-149). Verdict there: REJECTED for pretrain.

`research/ELASTIC-LOOP.md:90-109` adds the regime caveat: sampled-pass
anytime loss at 500 steps diluted per-pass supervision, both elastic
arms at chance on depth 6, verdict explicitly "undertrained-regime,
not a form refutation." Its stated fix — fixed-pass warmup / higher
pass floor before anytime training — is the same lesson as §0(1),
reached from the substrate side.

### 1.4 Not this failure: structurally inert routers (**MEASURED**)

`research/ROUTER-INERT.md:12-32`: 1-expert MoE router, softmax over one
element ≡ 1.0, grad exactly 0 in 12/12 blocks. Different disease
(arithmetic, not dynamics); its lesson survives as a gate, not a
diagnosis: any revived router must pass randomise-weights-500× ⇒
output moves, and router grad norm > 0, or it is decoration
(`SUPERADAPTIVE.md` §4 F5).

## 2. The surviving design: constrained price

**DECISION — form.** Expert-choice quota routing, as already coded in
`train-cascade/src/dormouse_train/model/mor.py:47-202`
(`MoRRouter`, `select_by_confidence`, `run_mor`, `_budget`), which is
MoR's primary form, not the ACT proto:

```
score_r(t)  = sigmoid(w_r · h_t)                      # per extra pass r
k_r         = round(seq · (R - r + 1) / R)            # fixed quota, tile-rounded
active_{r+1} = top-k_r(score_r) among active_r tokens # nested, hierarchical
h_t ← h_t + score_r(t)·(Block_r(h)_t − h_t)           # selected tokens only
```

Properties that matter here, all **MEASURED by existing tests**
(`train/tests/test_adaptive.py:162-171,221-253`): BCE balance loss
reaches router grad through the stack; recursion counts satisfy
`sum = Σ_r k_r` exactly; skipped tokens are bit-identical to input;
shared-KV path equals dense block on same state; KDA windows fall back
to recompute on whole chunks in position order with
`mor_kv_shared = 0` said out loud by counter.

**DECISION — price invariant (the point of the design).** Realised
mean cost is a function of the quota schedule `(k_1,…,k_{R-1})` alone.
It is invariant to router weights, hidden states, training step, and
collapse pressure. The router chooses *which* tokens, never *how many*.
Budget conditioning for elastic serving changes the quota schedule
`(R, fractions)` externally — e.g. serving budgets
`B ∈ {0.85, 1.0, 1.15, 1.3, 1.6, 2.0}·B0` (`SUPERADAPTIVE.md:204`) map
to quota schedules, not to a learned λ the router might ignore (F2
there: realised-vs-conditioned deviation >20% = alarm).

**DECISION — losses, decoupled (the fix ADAPTIVE-LOOP.md:164-168
already prescribes, adopted as primary not fallback):**

```
L_backbone = uniform per-pass CE, weights independent of router   # utility forms first
L_router   = BCE(score_r, top-k mask_r)                            # ranking only
L_total    = L_backbone + β · L_router,  β fixed external, swept {0.03, 0.1, 0.3}
```

No ponder term anywhere. There is nothing to collapse *to*: the quota
forces every pass to run on its full budget every step, so late-pass
utility receives gradient from step 0, and the router's only signal is
"predict which tokens the quota should keep" — the exact auxiliary
objective MoR uses so inference can threshold without leakage
(paper §2.2.1, Table 2). Uniform per-pass CE is also the direct
antidote to the elastic-loop dilution failure (§1.3).

**DECISION — inference.** Threshold rule on `score_r` calibrated on
held-out data so realised mean cost matches the trained quota within
±5% (tighter than SUPERADAPTIVE F2's 20% alarm, because quota training
makes ±5% attainable; deviation >10% = claim frozen). Top-k over the
sequence is non-causal and training-only (`mor.py:23-25`); the
threshold router is the causal serving path, and train/serve cost
parity is a gate (§4 Gate 3), not an assumption.

**DECISION — where this sits in SUPERADAPTIVE.** S1 (loop passes)
only, substrate = the middle-window loop, R=3 trained passes,
fractions {3/3, 2/3, 1/3} ⇒ mean passes 2.0. S2-S6 unchanged and still
gated off on their own evidence (`SUPERADAPTIVE.md:101-112,282-304`).
If §4 Gate 0/1 fails, S1 exits the super-adaptive design entirely —
that file §6 step 1 already pre-commits to this.

## 3. Spec sheet

| item | spec | source / gate |
|---|---|---|
| Substrate gate (precondition) | fixed loop must be within +0.03 BPB of DEEP at matched applications, or MoR is midtrain/SFT-only | `LOOP-REALTEXT.md:112,153-160` (**MEASURED fail** at 49M tok; rerun at §4 scale is Gate 0) |
| Routing form | expert-choice top-k quota, nested active sets, 1 router/extra pass, zero-init | `mor.py:47-64,146-169`; MoR §2.2.1 |
| Quota schedule | train R=3 {1, 2/3, 1/3}; serving schedules per conditioned B (§2) | `mor.py:186-202`; `SUPERADAPTIVE.md:204-206` |
| Price | quota, external, never learned; no λ in loss at all | §1.2 (**MEASURED** learned-price collapse) |
| Backbone loss | uniform per-pass CE, router-independent weights | `ADAPTIVE-LOOP.md:164-168` prescription |
| Router loss | BCE(score, own top-k mask), fp32, autocast off; β ∈ {0.03,0.1,0.3} | `mor.py:74-84`; `test_adaptive.py:162-171` |
| KV | shared first-pass KV on all-GQA windows; KDA fallback recompute, counter says 0 shared | `mor.py:14-17,135-141,161-164` |
| Cost accounting | counter-derived MFLOP-eq/token (`mor_tokens/mor_skip/mor_fwd`), wall tok/s reported separately | `SUPERADAPTIVE.md:48-68,190-196` |
| Inference | causal threshold, calibrated ±5% cost parity vs quota | §2 DECISION; F2 extension `SUPERADAPTIVE.md:227` |
| Collapse watchdogs | exit@min-pass frac <90%, spend-vs-difficulty r>0.3, router grad>0, 500× randomisation moves output, zero-subsystem ablation moves output | `ADAPTIVE-LOOP.md:76-77,160-162`; `RESEARCH-IMPROVE.md:416-418`; `ROUTER-INERT.md:25-26` |
| Router-value controls | **random-quota** (same k_r, random selection) and **oracle-quota** (rank by true depth / ΔCE) arms mandatory | §4; missing from all prior local protos |

## 4. Decisive training-dynamics experiment

Two tracks, run in order. Track A is cheap and isolates dynamics;
Track B is the only one that can license a pretrain claim. Kill
criteria are pre-registered here; a FAIL at any gate stops the line
(no λ retuning, no "one more seed" — `SUPERADAPTIVE.md` §3 rule).

### Track A — synthetic full-horizon rerun (CPU, chained arithmetic)

Same harness/base as `tools/adaptive_loop_proto.py` (d=160, train
depths 1-3, test 2/3/6/8, n=500/depth). **4000 steps, seeds 0,1** —
the protocol whose absence made the 300-step verdict regime-bound.
Arms (identical backbone init per seed, router created last):

| arm | backbone weighting | router | price |
|---|---|---|---|
| A1 FIXED | uniform per-pass CE | none | fixed passes (frontier) |
| A2 ACT-JOINT | w_t-weighted CE (collapse replication) | hazard, λ∈{0.01,0.02,0.03} | ponder (expected FAIL; control that the race reproduces at full horizon) |
| A3 ACT-DECOUPLED | uniform per-pass CE | hazard, ponder+exit-CE only | λ=0.005 |
| A4 MOR-QUOTA | uniform per-pass CE | expert-choice k_r, BCE β=0.1 | quota {3/3,2/3,1/3} on R=3 |
| A5 RANDOM-QUOTA | uniform per-pass CE | random top-k_r selection | quota (router-value null) |
| A6 ORACLE-QUOTA | = A1 model | rank by true chain depth | quota (headroom bound) |

Instrumentation every 25 steps on a fixed probe batch (this is the
training-dynamics core; final accuracy alone cannot distinguish the
hypotheses): per-pass CE gap `Δ_p = CE_p − CE_{p+1}`, alive/active
mass per pass, hazard/score means, router-to-backbone grad-norm ratio,
exit histogram. Hypothesis H1 (thesis §0): in A2, collapse step ≺
step where `Δ_p > λ`; in A3/A4 no absorbing event occurs (`Δ_p` grows
under uniform weighting, router entropy stays >0). If A4's Δ_p never
exceeds A5's, ranking is not learnable on this harness and Track B
does not run.

**Track A gates:** A4 ≥ A1 at matched mean passes on depth 6 by ≥5pts
(pre-registered, `ADAPTIVE-LOOP.md:72-73`) **AND** A4 > A5 by ≥3pts
(router value over random quota) **AND** spend-vs-depth r > 0.3
(`RESEARCH-IMPROVE.md:416-418`) **AND** exit@1 ≤90%. A2 collapsing
while A4 passes is the predicted signature; A2 *and* A4 collapsing
kills the thesis, not just the arm.

### Track B — real-text isoFLOP Pareto (GPU, ≤1 GPU-h/arm-seed scale)

Per `FRONTIER-IDEAS.md:312-313` cheapest decisive test, at 40M params /
0.5B tokens, 2 seeds, arms at **matched mean block applications/token
= 12**:

| arm | distinct layers × routing | mean apps/token |
|---|---|---|
| B1 DEEP | 12 × fixed 1 pass | 12 |
| B2 LOOP-FIXED | 6 × fixed 2 passes | 12 |
| B3 MOR-QUOTA | 6 × quota {1, 2/3, 1/3} (mean 2.0 passes) | 12 |
| B4 RANDOM-QUOTA | 6 × random quota selections | 12 |
| B5 MOR-THRESHOLD | B3 ckpt, causal threshold serving per §2 | measured |

Budget points: quota schedules scaled to mean apps/token ∈
{10.2, 12, 13.8, 15.6, 19.2, 24} (= {0.85…2.0}·12), both FIXED
(B2 schedules) and MOR (B3 schedules) interpolated at matched
*measured* cost. Same tokens, data order, LR per seed across arms.

**Track B gates (pre-registered, in order):**

- **Gate 0 (substrate):** B2 within +0.03 BPB of B1 at 12 apps.
  (**MEASURED fail** at 49M tok in `LOOP-REALTEXT.md`; if it fails
  again at 0.5B tok, MoR-for-pretrain is dead regardless of ranking —
  midtrain/SFT arm only, per `ARCH-BEST.md:283`.)
- **Gate 1 (ranking):** B3 beats B4 by ≥0.010 BPB at matched cost
  (existing `bpb_gate` MAX_DELTA, `SUPERADAPTIVE.md:208-211`).
  B3 ≈ B4 ⇒ router adds nothing over fixed random allocation.
- **Gate 2 (dominance vs fixed allocation):** the §5 checker PASS —
  B3 ≥ B2 within noise (CI excludes −0.005 BPB) at every matched
  point **AND** strictly better by ≥0.010 BPB at ≥1 point ≤1.0·B̄.
  Winning only at high budget = FAIL (fixed allocation with extra
  parameters, `SUPERADAPTIVE.md:212-214`).
- **Gate 3 (serving parity):** B5 realised cost within ±10% of B3
  quota at every conditioned budget, BPB within 0.005 of B3. FAIL ⇒
  train/serve mismatch is the product, not adaptivity.

Cost estimate: Track A ≈10-17 min/arm-seed uncontended (measured
rates, `ELASTIC-LOOP.md:106-107`) × 6 arms × 2 seeds ≈ 2-3.5 CPU-h.
Track B ≈ 0.5B tok × 12 apps at 40M — order 1 GPU-h/arm-seed,
5 arms × 2 seeds ≈ 10 GPU-h worst case; B4/B5 are cheap (B5 is
eval-only). Neither track touches production config.

## 5. Price invariant — Lean candidate

The quota design's load-bearing claim is small enough to state
formally. Candidate for `verify/` (Lean 4 sketch, not yet compiled;
statement is the deliverable, proof obligations named):

```lean
-- Quota schedule: k_r tokens served at recursion step r+1 (r = 0..R-2)
structure Quota (seq R : Nat) where
  k : Fin (R - 1) → Nat
  hk : ∀ r, 1 ≤ k r ∧ k r ≤ seq          -- mor.py:_budget bounds

-- Nested active sets: active_{r+1} ⊆ active_r, |active_{r+1}| = k_r
-- (hierarchical filtering, MoR §2.2.1; mor.py:146-169)

theorem realised_cost_eq_quota_cost
    (Q : Quota seq R) (scores : ∀ r, Fin seq → Real) :
    total_passes Q = seq + ∑ r, Q.k r := by
  -- by induction on r: select_by_confidence returns exactly k_r indices
  -- from the active set (topk card), independent of score VALUES.
  sorry  -- obligation 1: Finset.card (topkFinset s a k) = k given 1 ≤ k ≤ |a|

theorem price_invariant_under_learning
    (Q : Quota seq R) (w w' : RouterWeights) (h : HiddenState) :
    realised_cost Q w h = realised_cost Q w' h := by
  rw [realised_cost_eq_quota_cost, realised_cost_eq_quota_cost]
  -- corollary of the above: cost does not depend on w or h at all.

theorem no_collapse (Q : Quota seq R) (r) :
    (Q.k r) ≥ 1 ∧ total_passes Q ≥ seq + (R - 1) := by
  -- every extra pass serves ≥1 token every step: the absorbing state
  -- of §1.1 (alive_2 = 0) is unreachable, for any router, any step.
  sorry  -- obligation 2: termwise bound from hk
```

What this buys beyond prose: the two failure modes that killed prior
attempts become *type errors*, not monitoring rules. ACT halting
cannot state `price_invariant_under_learning` — its realised cost is
`Σ_t alive_t`, a function of saturated sigmoids. If a future serving
path (threshold inference) violates quota parity, it does so outside
this theorem's scope, which is exactly why Gate 3 exists as a
measurement rather than a proof obligation.

## 6. Dominance checker — `verify/mor_dominance.py` spec

Input: frontier JSON from Track B (and Track A points for the ×5pt
synthetic gate), one record per (arm, seed, budget-point):
`{arm, seed, measured_cost_mflopeq_per_token, bpb, ci_bpb}` plus
collapse fields `{frac_exit_min, spend, difficulty}` where applicable.
Output: JSON verdict + exit code (0 PASS / 1 FAIL / 2 INCONCLUSIVE).

```
1. Interpolate each arm's (cost → BPB) curve in log-cost; require
   bracketed overlap of FIXED and MOR cost ranges, else INCONCLUSIVE.
2. At each pre-registered matched point B ∈ {0.85,...,2.0}·B0:
     Δ(B) = BPB_MOR(B) − BPB_FIXED(B), 95% CI over seed deltas (n≥3
     seeds required for PASS; n=2 ⇒ INCONCLUSIVE by construction).
3. PASS iff  ∀B: CI excludes Δ < −0.005            (no loss anywhere)
        AND ∃B ≤ 1.0·B0: CI excludes Δ < −0.010    (strict low-budget win)
   FAIL otherwise. Equal zeros / empty cells = INCONCLUSIVE, never a win
   (`SUPERADAPTIVE.md:213-214`, `NEXT-MODEL-GATES.md:108-109`).
4. Hard fail if any collapse field breaches §3 watchdog bounds
   (frac_exit_min > 0.90, r ≤ 0.3, realised-vs-conditioned > 10%),
   regardless of BPB — a dominating-but-collapsed router is a fixed
   allocation wearing a router's parameters.
5. Report Gate 0/1 side-verdicts (substrate gap B2−B1, ranking gap
   B3−B4) alongside; overall PASS requires all gates green.
```

Acceptance for the checker itself: unit tests on synthetic frontiers
covering each branch above (dominates, loses-low, wins-high-only,
collapsed-despite-winning, unbracketed ⇒ inconclusive), run in CI
without GPU. The checker is the §3 dominance criterion of
`SUPERADAPTIVE.md` made executable; it does not weaken it.

## Explicitly not claimed

- MoR revival works. Every local form to date collapsed, starved, or
  lost to depth (§1); the quota form has code + unit tests, no
  training measurement at any horizon.
- The 300-step collapse refutes adaptivity at full horizon — it
  proves the race (§1.1), and Track A A2 exists to check whether the
  race still wins at 4000 steps.
- Gate 0 passes: the substrate failed by +0.188/+0.372 BPB at 49M
  tokens (**MEASURED**). Track B may confirm it; then MoR is
  midtrain/SFT-only or nothing.
- Quota training cost ≈ serving cost: threshold inference parity is
  Gate 3, unmeasured; expert-choice top-k is non-causal in training
  (`mor.py:23-25`) and the gap is a real risk, not a formality.
- Any scalar multiplier: MoR's published result is a Pareto frontier
  (`FRONTIER-IDEAS.md:296-300`), and local banked range for elastic
  compute today is 1.0 (`EFFICIENCY-BUDGET.md` row 5).
