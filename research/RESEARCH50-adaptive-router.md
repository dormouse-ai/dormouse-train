# RESEARCH50 — adaptive depth router revival: fixed external price, utility before pressure

2026-12-13. Researcher R19. Spec only; no run claimed. Tags: **MEASURED / CITED / DECISION / UNKNOWN**.

## 0. Question

Can a per-token depth router be revived given two measured collapses, by (a) making the
compute price λ external and fixed, and (b) forming per-pass utility *before* any price
pressure exists? This sheet scopes S1 (loop passes) only, per `SUPERADAPTIVE.md` §6 step 1.

## 1. What collapsed, measured (two distinct failures — do not merge them)

| # | failure | evidence |
|---|---|---|
| C1 | **Learned price → floor.** Model learned `loop_loss_weight` 0.5→0.05, +0.028 BPB worse live (2.9567 vs 2.9212), averaged +0.028; collapse gate fired at evals 2000/2500/3000 | **MEASURED** `SELFHPARAMS-REFUTED.md:7-29` |
| C2 | **Fixed λ=0.02, router saturates exit@1 anyway.** 300 steps, seed 0 (salvage run, not full protocol): exit histogram 2000/2000 at pass 1, training E[passes]=1.02, passes-vs-depth r=0.0 (thr 0.9: −0.016), exit-vs-oracle exact 0%, MAE 3.75, gates 2+3 triggered. Mechanism named in-file: per-pass CE gaps < λ at this horizon, so exit@1 is loss-optimal and `alive_2≈0` then kills CE gradient for passes 2–8 (absorbing state) | **MEASURED** `ADAPTIVE-LOOP.md:131-162` |
| C3 | **Inert router (hazard).** One-expert softmax router: grad exactly 0 in 12/12 blocks, output bit-identical under 500× randomisation. Any revived router must pass the randomise-must-move + grad>0 test | **MEASURED** `ROUTER-INERT.md:12-26` |

C1 is a *price* failure; C2 is a *timing* failure. Fixing C1 alone (external λ) already
failed at 300 steps. λ=0.02 in C2 is not refuted at 4000 steps — the in-file verdict is
"inconclusive for the full regime" (`ADAPTIVE-LOOP.md:151-156`) — but the mechanism
(absorbing exit@1 before utility exists) is the thing to design against.

## 2. Primaries (cited, read)

- **MoR — Mixture-of-Recursions** (Bae et al., arXiv:2507.10524v3). Shared recursion block +
  lightweight router; 135M–1.7B, Pareto frontier at equal training FLOPs, 360M models on
  10B tokens. Best expert-choice config: sigmoid + **linear** router + auxiliary BCE loss
  (coeff 0.001): NLL 2.8667, dead-token ratio 0.1%, vs random routing 2.9335. Token-choice:
  balancing loss 0.01 → NLL 2.9118, MaxVio 0.682, entropy of mean assignment 0.921. Routers
  separate selected/unselected near 1.0/0.0. Depth assigned reflects next-token
  predictability (subword continuations get depth 1). Paper itself notes token-choice
  "struggles to achieve balance during quite long initial stage" and expert-choice ablations
  include **capacity warmup 1.0 → target** — i.e. no price pressure at init is already
  standard practice in the strongest primary.
- **PonderNet** (Banino et al., arXiv:2107.05407). Hazard halting `p_n = λ_n·Π_{j<n}(1−λ_j)`;
  loss `L = Σ_n p_n·L_n + β·KL(p ‖ geometric(λ_p))`, β=0.01 in its experiments. KL is in
  nats (same units as CE), gives nonzero probability to all step counts (exploration), and
  the prior mean `1/λ_p` is interpretable: λ_p=0.9 fails on parity, λ_p=0.1 (prior mean 10)
  settles to ~3 steps; extrapolation (train ≤48 bits, test 49–96) ponder time rises to ~5
  steps vs ~3 interpolation, ACT stays at chance. Contrast ACT (Graves, arXiv:1603.08983):
  remainder proxy → biased cost gradient, τ hard to set, unstable across seeds.
- **ACT** (Graves 2016, arXiv:1603.08983): original hazard + ponder-cost; retained as the
  biased-gradient baseline PonderNet improves on. Our proto is ACT-shaped
  (`tools/adaptive_loop_proto.py:25-39`, zero-init router, λ swept {0.01,0.02,0.03}).

**DECISION — borrow from each:** MoR → sigmoid+linear router, train-time capacity warmup,
report dead-token/MaxVio/entropy. PonderNet → KL-to-geometric-prior as a *comparator arm*
(not stacked with λ). ACT/proto → hazard form, unchanged.

## 3. Diagnosis → design

`SUPERADAPTIVE.md` §2 already decides external fixed λ and budget-conditioned sampling —
correct on C1 — but its λ curriculum (4×λ_target for the first 20% of steps, lines 151-162)
points the wrong way for C2: maximal price pressure exactly when per-pass utility is
unformed maximises absorbing-starvation risk (its own §6 top-risk, lines 306-312).
`ADAPTIVE-LOOP.md:164-168` names the right fix (decouple backbone CE from router ponder
term) but leaves it untested. This sheet makes that the experiment.

### Training phases (DECISION)

Shared: `L = Σ_t w_t·CE_t + λ(t)·E[passes] + β·L_bal`, hazard router as in proto,
`L_bal` = aggregate-entropy form (SUPERADAPTIVE §2, lines 134-143; sweep β∈{0,0.003,0.01,0.03}).

| phase | steps | λ(t) | backbone CE weights | purpose |
|---|---|---|---|---|
| P0 utility formation | 0–50% | **0** | uniform over passes (FIXED-8 per-pass CE mean); router grad only from β·L_bal + small KL-to-geometric prior (mean depth = P_max/2) | every pass gets gradient; per-pass CE gaps form and are journalled |
| P1 price ramp | 50–80% | cosine 0 → λ_target | mix `α(t)`: uniform → halting-weighted, α cosine 1→0 | price bites only after gaps exist |
| P2 target | 80–100% | λ_target fixed external, per-batch log-uniform in [λ/4, 4λ] | halting-weighted | elastic serving (SUPERADAPTIVE lines 164-179) |

Anti-absorbing guard (DECISION, the load-bearing piece): during P1, weights are floored,
`w'_t = (1−ε)w_t + ε/P_max`, ε decays 0.30→0.02. No pass can lose all gradient before P2.
ε→0 at P2, so eval (hard threshold exit) matches training there; the P1 mismatch is
temporary by construction. Per-subsystem minimum-usage floors (SUPERADAPTIVE §1) decay to
zero by 50% for the same reason.

λ_target selection rule (DECISION, pre-registered, replaces guessing): primary sweep
{0.005, 0.01, 0.02, 0.04} nats/pass on the proto; report the full frontier for all four,
gate on the best — λ is chosen by measured frontier, never learned (C1) and never set
from P0 gaps alone, since gaps at P0 are the *pre-price* quantity the price must beat.

## 4. Decisive dynamics experiment (Stage A — must pass before any BPB spend)

Rerun `tools/adaptive_loop_proto.py` at full protocol: 4000 steps, seeds 0,1, λ sweep above.
Arms: FIXED-8 · ADAPT-const (λ=0.02 from step 0; C2 replication) · ADAPT-curriculum (§3) ·
ADAPT-KL (PonderNet arm: β·KL(geom), λ_p = 2/P_max, no λ term) · ORACLE. Same data stream
and backbone init per seed (proto already guarantees, lines 36-45).

Journalled every 100 steps (new JSON fields, counters not prose): mean hazard entropy
`H̄ = mean_t H(p_t)`; aggregate depth entropy `H(p̄_depth)`; E[passes]; frac exit@1;
passes-vs-depth Pearson r (train depths 1–3 and test 2/3/6/8 separately);
per-pass CE gaps `CE_t − CE_{t+1}` (mean + median); alive mass per pass; router grad norm.

**Dynamics gate (pre-registered, DECISION).** Curriculum arm passes Stage A iff by end of P2,
on both seeds: (i) r ≥ 0.5 on test depths 2/3/6/8 pooled (C2 baseline: 0.0); (ii) frac
exit@1 ≤ 90% and ≥ 2% (some tokens must still stop early, else it is fixed-max in disguise);
(iii) normalised aggregate entropy `H(p̄_depth)/log P_max ≥ 0.6`; (iv) router randomisation
moves output and grad norm > 0 (C3 test). Fail any → curriculum falsified, do not proceed
to Stage B; report which clause.

**Token-level check (CITED target):** on the LM/prod harness, Spearman(depth,
−log p_pass1(next token)) > 0 — MoR's predictability claim (2507.10524 §5.2). Proto has
known ground-truth depth, so r above is the stronger synthetic version.

Stage B (only if Stage A passes): isoFLOP BPB at 40M / 0.5B tokens
(SUPERADAPTIVE §6 step 1, citing `FRONTIER-IDEAS.md:312-313` MoR cheapest test), same λ rule.

## 5. Dominance-vs-fixed gate (Stage B, pre-registered — inherits SUPERADAPTIVE §3)

Arms FIXED (passes∈{1,2,3} grid) vs ADAPTIVE (one checkpoint, conditioned λ grid), same
backbone/tokens/data order. Compare at **matched measured mean cost** (counter-derived
MFLOP-eq/token, never nominal settings), budget points B/B0 ∈ {0.85, 1.0, 1.15, 1.3, 1.6, 2.0},
3 seeds, 95% CI over seed deltas.

ADAPTIVE **dominates** iff at every matched point BPB ≥ FIXED within noise (CI excludes
−0.005 BPB) **and** strictly better by ≥0.010 BPB (existing `bpb_gate` MAX_DELTA) at ≥1
point ≤1.0·B0. Synthetic-scale analogue (proto): ≥+5 pts @depth6 at matched mean passes
(original gate, `ADAPTIVE-LOOP.md:72-73`). Losing at low budget = FAIL: that is fixed
allocation with extra parameters. Equal zeros = inconclusive, never a benefit.

Watchdogs carried over: W4 pass-curve flatness, W6 counter-delta abort, realised-vs-
conditioned cost deviation >20% = alarm (SUPERADAPTIVE §4 F1/F2). Training FLOPs in P0
equal FIXED-8 — savings are claimed only at inference, never in training.

## 6. Spec sheet

| item | value | source |
|---|---|---|
| router | Linear(d,1) sigmoid hazard, zero-init (p=0.5) | proto lines 19-45; MoR best config |
| router params | +161 (proto d=160); 103,052 @191M (0.052%) | proto; SUPERADAPTIVE §5 |
| λ | external, journalled, config round-trip must prove applied λ = sampled λ | SUPERADAPTIVE lines 126-133 |
| phases | P0 λ=0 uniform CE → P1 ramp + ε-floor → P2 fixed λ, per-batch log-uniform | §3 above (DECISION) |
| balance | aggregate entropy, β sweep {0, 0.003, 0.01, 0.03} | SUPERADAPTIVE lines 134-143 |
| hard cap | per-token B_cap after routers propose; routers propose, cap disposes | SUPERADAPTIVE §5 lines 256-266 |
| decisive command (Stage A) | `cd train && CUDA_VISIBLE_DEVICES= .venv/bin/python tools/adaptive_loop_proto.py --steps 4000 --seeds 0,1 --batch 64 --lams 0.005,0.01,0.02,0.04 --eval-n 500 --threads 2 --out /tmp/opencode/adaptive_loop.json` (add `--curriculum` / `--ponder-kl` arms to the proto) | ADAPTIVE-LOOP lines 164-168 + §3 |

## Explicitly not claimed

- Adaptivity works at any scale. Stage A has never run; C2 is a 300-step single-seed salvage.
- PonderNet's β=0.01 transfers to CE-scale LM loss; the KL arm is a comparator, not a promise.
- SUPERADAPTIVE's 4×λ early curriculum: superseded by §3 for S1; its external-λ and
  dominance-gate decisions are kept unchanged.
- Depth generalisation (d6/d8): all loop forms fail it to date (SUPERADAPTIVE lines 199-202);
  echo depth is a diagnostic slice, not a gate, until some form passes.
