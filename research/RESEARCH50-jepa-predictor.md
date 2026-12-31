# RESEARCH50 — JEPA predictor precision revival: Markov transition + error-replay + final-state readout

Status: design only. No code edited, no run launched for this document.
Primary track: `train/src/dormouse_train/model/step_jepa2.py` (faithful StepJEPA,
`FaithfulStepJEPA`) + `train/tools/step_jepa2_action_test.py` (Z32 register chains).
Secondary track: `train/tools/text_jepa_proto.py` (Text-JEPA v1–v5).

## 0. What was already isolated (do not re-propose these as novelties)

| Lever | Verdict | Evidence |
|---|---|---|
| Chunked Markov readout (≤4-token chunks, local scope) + gold+pred joint training, M=2→4, S_ro=2→3 scheduled | **FAIL, confounded.** MSE 0.69–0.83 (vs faithful 0.11–0.26); gold d6 0.079/0.109, pred d6 ≈ chance | `JEPA-FAITHFUL.md` V2 § |
| Predictor-only isolation (readout losses OFF, M=4, `w_out` init 0.05²) | **MSE recovered** 0.088/0.093 final (≤ faithful), but readout-after pred d6 0.037/0.048 (chance 0.031), gold d6 0.124/0.358 | `JEPA-FAITHFUL.md` V3 § |
| Scheduled self-rollout to depth 6 (self_prob 0→1) + pred-only readout-after | **FAIL.** Seq MSE pos6 0.681/0.418; TF MSE pos6 also 0.510/0.529; pred d6 0.083/0.068 | `JEPA-FAITHFUL.md` V4 § |
| Teacher-forced hop-2 aux (Text-JEPA v5, w=1.0) | **FAIL.** TF pos2 .080 vs rolled .065 (+.015); hops3 flat .155→.158; pos0 regressed .290→.000 | `TEXT-JEPA.md` §15 |
| Hop-weight λ=3 + shared-space cf (Text-JEPA v4) | Partial: pos2 .028→.090 (seed0 .150 / seed1 .030), cf correct .098 | `TEXT-JEPA.md` §12, `TEXT-JEPA-V4.md` §8 |

Read of the decomposition, both tracks: **the one-step transition is binding,
compounding is second-order.** StepJEPA V4: seq/TF MSE ratio at pos6 is
1.34 (seed0) / 0.79 (seed1) — feeding gold priors does not restore accuracy.
Text-JEPA v5: gold hop-1 input buys +.015 pos2. Any revival that only re-trains
rollout exposure (more scheduled sampling, more gold mixing) repeats V2/V4/v5.

## 1. Diagnosis the design must answer

1. **TF MSE rises with position even on gold priors** (StepJEPA V4: TF pos1
   .083/.113 → pos6 .510/.529). For a register machine the true transition is
   position-free: `v_t = f(v_{t-1}, op_t, arg_t)`. A predictor conditioned on the
   whole prior chain `z_0..z_{t-1}` (`step_jepa2.py:283-289`, all blocks sharing
   one RoPE base, order carried only by the causal mask) must *search* its input
   for the most recent block, and that search degrades as the chain grows.
   Position slope in TF MSE is therefore an architecture artifact until proven
   otherwise — testable in one staged run (§4, Stage 0).
2. **MSE plateau ~0.09–0.26/dim is far from decodable.** Per-slot L2 at MSE
   0.09 is √(64·0.09)=2.4 against an LN-sphere norm of 8; at 0.26 it is 4.1.
   Gold final-latent decode is near-perfect (`L_rec`→0.001) while predicted
   final-latent decode at d6 is chance — the gap is predictor distance, not
   readout capacity (P-ISO per-token emission: gold .244/.242 vs pred .177/.216,
   yet exact-final collapses — drifted final state crosses the decode boundary).
3. **Joint readout training taxes the shared backbone** (V2: total loss
   10.2/15.5 vs faithful 3.3/1.7; removing readout losses recovered MSE 7–9× in
   V3). The never-run dose-response point (readout CE at 0.1 weight,
   `P-JOINT-AUDIT` in V3) is still the cheapest unpriced quantity in this line.
4. **Shortcuts return when grounding lapses.** Pilot: JEPA MSE →0.01 with
   result-token decode at chance (latents encode given `(op,arg)`, drop result).
   Suppressed by `L_cot` + 50% `lambda_J` ramp + decoder warmup, not removed by
   construction (`JEPA-FAITHFUL.md` pilot §; StepJEPA paper App. A.2.1: forcing
   full JEPA weight by step 1173 cut 48M step reconstruction 99.3%→31.9%).

Text-JEPA predictor is already Markov — `predict(state, prem)`, one shared
block, 2 draft passes, residual delta on the sphere
(`tools/text_jepa_proto.py:695-707`) — and still fails at TF≈rolled. So on that
track the binding term is transition *capacity/supervision* (1 block at d=48),
not input conditioning. The design below treats the two tracks as one
experiment with two arms of the same hypothesis (H: position-free Markov
transition + deeper-narrow predictor + drift-targeted training), not two
unrelated fixes.

## 2. Design

### 2.1 Predictor: Markov, deeper-narrow, deep-supervised drafts

- **Input (StepJEPA2):** `[prompt; z_{t-1} blocks; action_t; draft slots]` —
  delete prior blocks `z_0..z_{t-2}` from `predict_step`
  (`step_jepa2.py:283-289`). One latent block ⇒ shared RoPE base is exact, no
  search, no chain-length variable. Sufficiency pressure moves to the encoder:
  `z_{t-1}` must become a sufficient state (true by construction for the
  register; for Text-JEPA already the case).
- **Input (Text-JEPA):** unchanged Markov form; widen supervision (below).
- **Capacity:** keep M=2 draft passes (StepJEPA paper default; V2's M=4 was
  never isolated from joint-readout damage). Predictor depth arm: loop the
  shared block to M=4 **only in the predictor-only stage**, with deep
  supervision `w_ref=0.5` on intermediate drafts (StepJEPA Jacobi variant uses
  `w_ref=0.5`; sequential runs set 0 — this arm prices the difference).
  Dedicated predictor parameters (JEPA-Reasoner decoupling, §5): predictor
  blocks are not the readout's; readout trains after, on frozen latents.
  I-JEPA ablation licenses deeper-narrow: predictor depth 6→12 layers lifted
  1%-low-shot 64.0→66.9, while width 384→1024 hurt (70.7 vs 68.4).
- **Output:** unchanged — `LN(W_out h)` candidate (StepJEPA2) / sphere-normalised
  residual delta (Text-JEPA).

### 2.2 Losses and order (warmup is a gate, not a step count)

1. **Grounding warmup:** `L_rec + L_cot` (+ SIGReg on gold) only, until
   gold-latent result-token decode ≥ 0.90 on held-out train-range chains.
   No JEPA MSE before this gate (shortcut guard, §1.4).
2. **TF Markov phase:** `lambda_J` ramp over 50% of phase steps (faithful
   protocol); losses = TF JEPA-MSE (1.0) + `L_pdec` on TF predictions (1.0) +
   SIGReg on gold **and** predicted (StepJEPA paper: SIGReg on `ẑ` prevents
   multi-step contraction; removing SIGReg cost −6.42 pts on matched GSM8k).
   Depths 1..3 only (train stream unchanged) — Markov form makes depth a
   rollout property, not a training requirement.
3. **Error-replay phase (drift term, targeted):** snapshot predictor, roll it
   closed-loop on train batches, harvest residuals `e_t = ẑ_t − z_t`. Train on
   inputs `z_{t-1} + α·e'` (e' resampled from replay, α∈{0.5,1,2} mixed),
   target gold `z_t`; 50% clean / 50% corrupted batches, fixed ratio (no online
   ramp). This is DAgger-style aggregation (Ross & Bagnell 2010; Venkatraman et
   al. multi-step prediction training), *not* online scheduled sampling
   (Bengio et al. 2015), whose nonstationary own-prediction inputs V2/V4 already
   priced as harmful here and whose objective Huszár (2015) showed inconsistent.
   Diagnostic logged per hop: empirical gain
   `G_t = ||P(z+e)−P(z)|| / ||e||`; revival requires `G_t ≤ 1` at t≤6 (contractive
   on replay noise), reported, not penalised in v1 of this design.
4. **Readout-after (frozen everything):** final-state readout only (§2.3),
   trained on **predicted** chains at lengths 1..3, 1000 steps (P-ISO protocol).

### 2.3 Readout: decode the final state, nothing else

Replace chain readout `R(x, ẑ_1..T)` and both chunked variants with
`R(ẑ_T) = D(ẑ_T)` (the existing step decoder, tied head): answer = result token
of final latent. Input dimension is depth-invariant by construction, so
depth-6 readout failure can only come from predictor distance — the attribution
V2/V3 could not make. Gold-chain decode of the same head is the ceiling
diagnostic (must stay ≥0.95; StepJEPA paper reports 97–100% gold step
reconstruction). Prompt-conditioned readout `R(x_masked, ẑ_T)` with
`p_drop=0.5` (StepJEPA App. A.2.2: 0.5 breaks the prompt shortcut, 1.0 removes
the query anchor and fails) is a named ablation only, for tasks where `z_T` is
not sufficient — neither synthetic track here is one.

## 3. Per-hop gate curve (primary track: StepJEPA2, Z32, n=1000/depth/seed)

MSE units: per-dim slot MSE, mean over slots×dims (faithful logging convention;
per-slot L2 = √(64·MSE)). Decode = result-token accuracy of `D(ẑ_t)` at hop t
on depth-8 chains. Chance: exact-final 0.031. All gates seed-mean, both seeds
must clear the TF gate individually.

| hop t | TF MSE gate | Seq MSE gate | Seq/TF ≤ | Decode(ẑ_t) ≥ | V4 measured (seq / TF) |
|---|---|---|---|---|---|
| 1 | 0.050 | 0.050 | 1.0 | 0.90 | .083/.113 seq |
| 2 | 0.050 | 0.065 | 1.3 | 0.87 | .139/.166 |
| 3 | 0.050 | 0.085 | 1.7 | 0.84 | .235/.231 |
| 4 | 0.050 | 0.110 | 2.2 | 0.80 | .350/.297 |
| 5 | 0.050 | 0.140 | 2.8 | 0.75 | .502/.360 |
| 6 | 0.050 | 0.175 | 3.5 | 0.70 | .681/.418 seq; .510/.529 TF |
| 7 | 0.055 | 0.215 | 3.9 | 0.65 | .850 (s0 seq) |
| 8 | 0.060 | 0.260 | 4.3 | 0.60 | 1.102 (s0 seq) |

Gate logic: TF column is **flat** — a Markov transition has no position, so any
TF slope >0.005/hop falsifies §1.1's mechanism attribution and stops the line at
that hop (report, do not tune). Seq column allows ≤1.22×/hop compounding
(0.050·1.22^(t−1), rounded) — half V4's observed growth. Final gates inherited:
pred depth6 exact ≥0.50 (strong ≥0.70, the original StepJEPA gate), depth8
reported not gated. Baselines to beat: faithful final-pass MSE 0.264/0.113,
P-ISO 0.088/0.093 (depths≤3), V4 pos6 seq 0.681/0.418.

Secondary track (Text-JEPA hops1–4, same run shape): rolled pos decode
pos1 ≥.60, pos2 ≥.50, pos3 ≥.42; TF−rolled gap ≤.10 at every pos (v5: +.015 with
both low — gap gate alone is vacuous, hence absolute floors); guards: pos0 ≥.25
(v5 regressed to .000), encoder-tokacc ≥.70 (v3 .854 / v4 .521 / v5 .572),
per-seed cos-dist ≥.05.

Intermediate-hop checkpoints inside training (500/1000/2000/phase-end): TF MSE
at pos6 ≤0.15 by end of TF phase, else stop before error-replay (do not spend
phase 3 on a transition that has not cleared Stage-0 gate §4). Decode gates
apply at phase ends only.

## 4. Staged protocol (each stage can kill the design cheaply)

- **Stage 0 — Markov TF test (falsifier, ~35 min GPU).** Predictor-only loss
  set (§2.2 item 2), depths 1..3, 2000 steps, seeds 0,1. Eval:
  `eval_mse_by_position` TF mode on depth-8 gold chains. **Pass:** TF MSE ≤0.05
  at pos6 and slope ≤0.005/hop. **Fail:** §1.1 wrong; next lever is predictor
  capacity (§2.1 M=4/`w_ref` arm), run as its own single-variable stage before
  any revival claim. Also price `P-JOINT-AUDIT` here if GPU window allows
  (readout CE @0.1 on faithful) — one arm, never run to date.
- **Stage 1 — Error-replay.** Continue Stage-0 checkpoint with §2.2 item 3
  (replay refreshed once per 500 steps). **Pass:** seq gates §3 through t6 and
  `G_t ≤1`. **Fail at Seq/TF gate with TF passing:** drift term real but replay
  insufficient → contraction penalty is the named v2, not more scheduled sampling.
- **Stage 2 — Final-state readout-after.** Frozen predictor, `R=D(ẑ_T)`.
  **Pass:** pred d6 ≥0.50 with gold d6 ≥0.95 (ceiling intact ⇒ failure, if any,
  is predictor distance, measurable in §3 columns, not readout).
- Text-JEPA confirmatory: same two phases on `text_jepa_proto.py` Markov
  predictor with M=4 deep-supervised arm vs M=2 control, `--tf-hop2-weight`
  replaced by digit-CE on TF states (weight 1.5, parity `dec_concl`) — v5's
  failure at w=1.0 with 1-block predictor does not price capacity.

Single-variable discipline (learned from V2/V4 confounds): exactly one of
{Markov input, M/`w_ref`, error-replay} changes per stage; sampler, LR, steps,
seeds (0,1), batch 64, lr 1e-3 cosine, `lambda_J` ramp 50% stay faithful.

## 5. Primaries cited (what each licenses — and what it does not)

- Assran et al., I-JEPA, arXiv:2301.08243 — EMA target encoder essential;
  predictor depth 6→12: 64.0→66.9 (1% low-shot, ViT-L/16); narrow predictor
  width 384 beats 1024 (70.7 vs 68.4). Licenses deeper-narrow dedicated
  predictor. Does not license rollout claims (single-step masking task).
- Elshabrawy et al., StepJEPA, arXiv:2611.40377v3 — M=2 drafts, S_ro=3 +
  scheduled sampling `p_ro=0.35`, `lambda_J` 3000-step ramp, SIGReg on gold+pred
  (removal −6.42 pts GSM8k), shared RoPE +50.0 pts at 8-step (seed0 30.4→80.4),
  Markov 2-chunk readout only for mazes (0.0→48.5% beyond train depth),
  `alpha_g=0.5` load-bearing in one 124M cohort only (59.6 vs 30.9 at
  `alpha_g=0`). Internal falsifications above override generic adoption:
  S_ro/scheduled and chunked readout were run here and failed (§0).
- Liu et al., JEPA-Reasoner, arXiv:2512.19171 — decoupled Reasoner/Talker:
  token-sampling errors have no path into the latent chain; +149.5% 8-shot
  GSM8K at 0.9B vs coupled baseline. Licenses readout-after isolation
  (separate Talker parameters), not depth generalisation per se.
- Bengio et al. 2015 (scheduled sampling, arXiv:1506.03099); Huszár 2015,
  "How good is scheduled sampling?" — inconsistency of the online mixture.
  Ross & Bagnell, AISTATS 2010 (DAgger reduction); Venkatraman et al. 2015,
  "Improving multi-step prediction of learned models" — train on visited
  (model-generated) states with expert relabelling. Together these license
  *aggregated* error-replay (§2.2.3) over online scheduled sampling.
- Internal primaries: `JEPA-FAITHFUL.md` V1–V4, `TEXT-JEPA.md` §9–§15,
  `TEXT-JEPA-V4.md`, `JEPA-PURE-VS-HYBRID.md` (pure JEPA rejected without token
  CE: synthetic P at chance, text BPB +17.9% vs LM — hence `L_cot`/`L_rec`
  retained throughout this design).

## 6. Risks and guards

| risk | guard |
|---|---|
| op/arg shortcut returns without readout loss | grounding gate ≥0.90 before `lambda_J`; `L_cot` stays on (P-ISO/V3 shortcut check) |
| Markov input too weak where state is not sufficient (Text-JEPA syllogisms) | Text-JEPA arm keeps premise latent `prem_t` as action input; sufficiency falsified if TF pos1 decode <.60 |
| Error-replay trains on stale residuals | refresh every 500 steps; log `G_t` and replay-vs-current residual KL proxy (per-dim std ratio) |
| pos0 encoder collapse under new loss mix (v5: .290→.000) | pos0 ≥.25 guard voids mechanism reads for that seed |
| Seed variance (faithful d3: 0.096 vs 0.500) | both-seed TF gate; no mean-only passes |

Verdict encoded in §3–§4: revival lives only if TF MSE goes flat at ≤0.05/hop
(Stage 0). If it does not, JEPA predictor precision at this scale is a capacity
problem, and the honest next step is predictor scale — not readout redesign.
