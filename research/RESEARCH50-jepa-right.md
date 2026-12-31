# RESEARCH50 — JEPA done right vs our three failed realizations

Date: 2026-12-13. Research only. No code, no runs in this document.
Question: what do the JEPA primaries actually do about predictor capacity,
rollout training, and pretrained-vs-scratch — and what cells did we never test?

Local evidence base (read this session): `train/research/TECHNOLOGIES.md`,
`train/research/jepa/REPORT.md`, `train/research/JEPA-FAITHFUL.md` (v1–v4),
`train/research/LITMATCH.md`, `train/research/JEPA-PURE-VS-HYBRID.md`,
`train/research/JEPA-INTEGRATION.md`, `train/research/JEPA-SEG-FIX.md`,
`train/research/JEPA-STEP-PROTO.md`, `train/research/EXPERIMENTAL-TECH-SPECS.md` §3.

---

## 1. Bold thesis

**JEPA done right is not a bigger predictor. It is a staged, coverage-matched
system: a large encoder trained at scale first, then a predictor trained
afterwards on frozen (or LoRA-adapted) representations, with token grounding
retained and training horizons that cover the test horizon.**

Every primary that works follows that shape. Every one of our three failed
realizations violates it in a different place:

1. Bolt-on aux: no staged encoder, no decoder grounding, no rollout at all.
2. Faithful scratch StepJEPA: roles/SIGReg/decoder correct, but joint
   from-scratch training at 4.7M params / 2000 steps, latent width compressed
   6×, training depths 1–3 tested at 6/8, readout never trained on gold chains.
3. Pure/text JEPA: token grounding removed — the one change the primaries
   never make for language (StepJEPA keeps `L_rec`/`L_cot`; LLM-JEPA and
   T-JEPA keep a generative term; JEPA-alone in text is 0.00% in the
   LLM-JEPA ablation cited by T-JEPA, and collapses in T-JEPA itself).

Prediction, stated so it can fail: **a pretrained-init + depth-covered +
staged-predictor StepJEPA will fix gold-readout and one-step MSE (litmatch
already proved both fixable: MSE 0.015, gold d6 0.542) but will still fail
closed-loop depth-6 rollout unless training unrolls cover depth 6 with
own-prior feedback — and even then only if the backbone was pretrained large
enough for the transition to be near-linear in its representation.** If that
cell also fails, JEPA is dead for us as a mechanism, not just as a recipe,
because it will have been tested in the only configuration the primaries
endorse. That cell has never been run here: LITMATCH explicitly lists
"pretrained LoRA backbone (GSM8k row) — deliberately not implemented"
(`LITMATCH.md:103-107`), and v4's depth-1..6 curriculum was still scratch.

## 2. What the primaries actually do

Visited this session via alphaXiv PDF queries (front/method pages returned):
I-JEPA arXiv:2301.08243v3, V-JEPA arXiv:2404.08471v1, V-JEPA 2
arXiv:2506.09985v1, StepJEPA arXiv:2611.40377v3. Deep ablation tables beyond
the returned pages are marked UNVISITED below rather than paraphrased.

### 2.1 Predictor capacity: narrow predictor, large encoder, capacity in the backbone

- **I-JEPA** (visited, abstract + §2–3): context encoder is the large ViT;
  predictor is described in Fig. 3 caption as a "narrow ViT" taking context
  encoder output conditioned on mask/position tokens. Target encoder is an
  EMA copy. Capacity thesis is explicit in the abstract: large semantic
  target blocks + informative context block + ViT scale, trained 300 epochs
  (ViT-H/14, 16×A100, <72h). The predictor is deliberately *not* the capacity.
- **V-JEPA** (visited, abstract + §3): trained "solely using a feature
  prediction objective, without pretrained image encoders, text, negative
  examples, reconstruction" on 2M videos; ViT-H/16 frozen-backbone results
  (81.9% K400, 72.2% SSv2). Predictor concatenated with mask tokens in Fig. 3.
  Training is masked feature prediction, ~90% masking (local `REPORT.md`
  summary of §4; masking ratios UNVISITED in primary text this session).
- **V-JEPA 2** (visited, abstract + §1–2): stagewise. Stage 1: action-free
  pretraining encoder up to 1B params on >1M hours video. Stage 2
  (V-JEPA 2-AC): "freeze the video encoder and train a new action-conditioned
  predictor" — 300M-param transformer, block-causal, autoregressive next-frame
  latent prediction, trained on 62h Droid robot data, used for MPC planning.
  This is the cleanest primary statement of the staged thesis: rollout
  predictor is a *separate model trained afterwards on frozen representations
  from a small interaction dataset*, not joint scratch training.
- **StepJEPA** (visited, abstract + §2.1): one shared backbone, four roles
  separated by role embeddings + structured causal masks, <1% extra params.
  Latent `z ∈ R^{K×d}`, K=2 default, linear `W_in/W_out ∈ R^{d×d}` (2d²).
  Capacity claim is about *backbone scale*: depth generalization "scales with
  model capacity" — 19M groks ProntoQA from scratch, 124M beats 1B explicit
  CoT OOD, +25.0pts over CoT at matched 1B (Fig. 2 visited). Predictor is the
  shared backbone itself via M=2 draft passes; there is no separate large
  predictor. The bottleneck the paper itself names is per-step latent slot
  budget (K slots), fixed by increasing capacity per step (+3.9pts lead).

Lesson: in all four, predictor *parameters* are never the scaling axis. The
axes are encoder/backbone scale, latent width per step, training amount
(epochs/tokens), and horizon coverage. Our v1–v4 varied predictor passes
(M=2→4) and readout form — axes the primaries do not vary — while holding
backbone tiny, steps at 2000, and train depth at 1–3.

### 2.2 Rollout training: primaries either don't roll out, or roll out a frozen-encoder predictor

- **I-JEPA / V-JEPA 1**: no autoregressive rollout training at all. One-step
  (one-mask) prediction from context to targets, EMA teacher. Rollout drift
  cannot appear because nothing is ever fed its own predictions.
- **V-JEPA 2-AC**: rollout exists but is stage-2 only, on frozen encoder,
  autoregressive, trained on interaction data where actions are real labels.
- **StepJEPA training** (visited App. A.1 fragment + local LITMATCH table):
  `S_ro=2` Jacobi self-rollout passes (teacher-forced pass + feedback pass),
  JEPA loss on final iterate only, `λ_J` linear ramp over first 3000 steps,
  gold-mixing `α_g` varies by row (0.5 on iGSM depth-extrapolation, 0 on
  GSM8k), scheduled-sampling pass optional (`p_ro` ramped over first half).
  Crucially, iGSM depth rows *train on 3–6 steps and test on unseen 8/10*
  (LITMATCH table, citing StepJEPA §4/Fig. 2). Coverage gap is 6→8 steps with
  a 1B backbone, not 3→6 with a 4.7M backbone.
- Our v4 applied scheduled-sampling self-rollout to depth 6 from scratch and
  sequential MSE still rose pos3→pos6 (0.235→0.681 seed0; TF rises too,
  0.268→0.510 — `JEPA-FAITHFUL.md:461-475`). TF rising means the predictor
  does not fit later positions even with gold priors: that is a
  representation/capacity failure, not a drift-control failure. Rollout
  training cannot fix a predictor that cannot fit teacher-forced targets.

### 2.3 Pretrained vs scratch: both exist, but never small-and-short

| Primary row | Init | Amount | Source |
|---|---|---|---|
| StepJEPA ProntoQA | scratch 19M | 60 epochs, groks 5/5 seeds only with wd=0.05 AND p_drop=0.50 jointly | LITMATCH Table 6 / §A.2 (local cite; paper tables UNVISITED this session) |
| StepJEPA iGSM | scratch | 10 epochs, lr 1e-3, wd 0.01 | LITMATCH Table 16 (local cite; UNVISITED) |
| StepJEPA GSM8k | pretrained GPT-2/Llama + LoRA r=128 α=32 | 40 epochs, 65.1h on 4×A100 (124M row) | LITMATCH Table 17 (local cite; UNVISITED) |
| I-JEPA ViT-H/14 | scratch | 300 epochs ImageNet, 16×A100 <72h | visited abstract |
| V-JEPA ViT-H/16 | scratch (video only) | 2M videos, 90k iters batch 3072 | `REPORT.md:16` (local cite; UNVISITED) |
| V-JEPA 2 | scratch encoder 1B, then frozen-encoder AC predictor | >1M hours video, then 62h robot | visited abstract/§1 |

Our scratch runs: 2000 steps × batch 64 = 128k chains, wd=0, α_g=0, no
p_drop, latent d_z=64 vs backbone 384. LITMATCH (8000 steps, wd=0.01,
d_z=384 full width, D_u=256, α_g=0.5) fixed one-step MSE (0.015) and gold
readout (d6 0.542) — proving width/readout/training-amount were real causes —
but predicted d6 stayed 0.076 because training unrolled only S_ro=2 on
depths ≤3. The remaining untested primary cell is exactly the GSM8k row:
*pretrained backbone + LoRA-style adaptation*. We have only ever tested the
scratch rows at 1/30th to 1/300th of their training amount, plus one
depth-covered scratch row (v4) at 2000 steps.

### 2.4 Anti-collapse and grounding

- I/V-JEPA: EMA teacher + stop-grad, no negatives, no reconstruction
  (visited abstracts). Collapse prevented asymmetrically.
- StepJEPA: SIGReg (Epps–Pulley, 17-pt grid on [−4,4], D_u=256) on gold and
  predicted latents + joint step decoder (`L_rec`/`L_pdec`) + optional
  trace CE `L_cot`. Paper App. A.1 (visited fragment): decoder trained jointly
  by default; removing/detaching D destroys GSM8k behavior (truncated in
  returned page — direction UNVISITED beyond the visible sentence).
- LeJEPA-family (local `REPORT.md`): SIGReg without EMA/teacher; text test
  (110M Llama, 10B tokens) cuts anisotropy 38%, PPL +<0.35%, no zero-shot
  gain — geometry change, not sample-efficiency gain (local cite; primary
  UNVISITED).

## 3. Our three failed realizations, mapped to primary violations

### R1 — Bolt-on pooled aux (`model/step_jepa.py`, JEPA-INTEGRATION)

Turn-mean pooling outside any role structure; residual-MLP predictor;
VICReg (not SIGReg); no step decoder, no halting, teacher-forced one-step
only (integrated as shipped; free-rollout explicitly out of scope,
`JEPA-INTEGRATION.md:34-35`). Measured: 800-step A/B endpoint worse
(1.3207 vs 1.2898 control), 0/3 tasks both arms; loss decomposition shows
~94% of JEPA loss is an unsatisfiable VICReg variance hinge (target std 1.0,
actual ≈0.2) — gradient is mostly "inflate variance", not "predict next
turn" (`JEPA-INTEGRATION.md:127-133`). Segmentation fix also failed on real
data: tool-call latents are 4.5× *more* alike consecutively than turn latents
(cos-dist 0.0029 vs 0.0131, gate FAIL, `JEPA-SEG-FIX.md:3-6`) because 72% of
calls share one shell template.

Primary violations: no grounding decoder, wrong anti-collapse term for the
latent scale, no rollout, turn-level steps that don't separate. This
realization never exercised the JEPA mechanism; it exercised a variance
hinge. Verdict in local spec: REJECTED-MEASURED, weight stays 0.0.

### R2 — Faithful StepJEPA from scratch (`step_jepa2.py`, JEPA-FAITHFUL v1–v4 + LITMATCH)

Roles E/P/D/R, structured ordering, SIGReg, decoder grounding, S_ro=2
self-rollout, λ_J ramp — implemented faithfully (JEPA-FAITHFUL impl. map).
Then four iterations isolated the causes honestly:

- v1 (2000 st): pred d6 0.057 vs LM 0.169, gate 0.70 FAIL. Predictor MSE
  plateau 0.11–0.26/dim; readout trained α_g=0 never saw gold chains (gold
  d6 0.042/0.127). Shortcut found in pilot: without L_cot, JEPA MSE →0.01
  while decode at chance (latents encode given op/arg only).
- v2 chunked readout + M=4 + scheduled rollout: MSE went *backwards*
  (0.69–0.83) — joint readout training degraded the shared backbone.
- v3 predictor isolation (readout losses off, readout-after on frozen
  latents): MSE recovered to 0.088/0.093 (interference confirmed), but
  pred d6 still 0.037/0.048 ≈ chance (0.031). Binding constraint moved to
  readout depth-generalization under drift.
- v4 depth-1..6 curriculum + scheduled self-rollout + pred-chain-only
  readout-after: pred d6 0.083/0.068, MSE rises pos3→6 sequentially *and*
  teacher-forced. Verdict: "stop the JEPA line" (JEPA-FAITHFUL:512-518).
- LITMATCH (full-width d_z=384, D_u=256, α_g=0.5, wd=0.01, 8000 st):
  MSE 0.015, gold d6 0.542, pred d6 0.076. Failure isolated to closed-loop
  rollout over unseen lengths; d6 probes peak mid-training (0.224 @5000)
  then decay — no grokking transition.

Primary violations remaining after litmatch: scratch init at tiny scale,
train-depth coverage 1–3 (litmatch) or scratch-at-depth-6 (v4), steps
2000–8000 vs paper 10–60 epochs. The one primary-endorsed cell never run:
pretrained backbone adapted for the task (GSM8k/LoRA row) or frozen-encoder
staged predictor (V-JEPA 2-AC row).

### R3 — Pure JEPA core + text JEPA (JEPA-PURE-VS-HYBRID, TEXT-JEPA v1–v4, REPORT survey)

Removing token CE everywhere (P arm): synthetic d6 0.026 = chance, JEPA MSE
→0.02 with decoder rec CE stuck 0.60 (shortcut, same as v1 pilot); text
held-out BPB +17.9% vs LM despite decoder peek advantages; hybrid H also
misses text gate (+12.6%) and faithful d6 gate (0.057 vs 0.70)
(`JEPA-PURE-VS-HYBRID.md:92-100`). Text-JEPA proto (EMA cf-contrastive):
v3 cf answers move the wrong way (changed .595, changed-to-correct .040),
hop-2 state lost, critic mixes EMA/online encoder spaces so train/eval
signatures differ (TEXT-JEPA-V4 §0). Literature agrees: LLM-JEPA with
generative weight 0 → 0.00% accuracy; T-JEPA pure latent on BERT-Large
collapses (effective rank 1.57, MI <0.35 nats) (`REPORT.md:52-60`, local
cites; primaries UNVISITED).

Primary violation: pure latent prediction without token grounding is not a
configuration any text primary ships. `L_cot`/LM loss is load-bearing twice:
forces latents to carry what the predictor isn't given, and improves decoder
CE (H < P both seeds).

Note on R0 (for completeness): the earliest standalone proto
(JEPA-STEP-PROTO, Z_64, per-step value labels) *succeeded* synthetically
(d6 0.852 vs token-loop 0.033) — but with supervision asymmetry (JEPA arm
gets every intermediate value, token arm only final) and a memorisable
finite transition table, both named as confounds by its own author. It
proved the recipe can work when transitions are tabular and labels dense;
it did not prove latents > tokens. Our Dormouse-backbone runs removed both
advantages and JEPA lost. Any revival must re-declare which regime it claims.

## 4. Synthesis: the three primary axes, our settings, the untested cell

| Axis | Primaries that work | R1 bolt-on | R2 faithful scratch | R3 pure/text | Untested cell |
|---|---|---|---|---|---|
| Encoder/backbone | 19M–1B, 300ep / 1M-hr video / pretrained LLM | pretrained SFT init, head only | 4.7M scratch, 2000 st | 4.7M-scale scratch text | pretrained Dormouse/LM init, LoRA-adapted |
| Predictor | narrow (I/V-JEPA) or shared backbone M=2 (StepJEPA); AC predictor separate 300M on frozen encoder | residual MLP, one-step | shared backbone M=2 (M=4 hurt) | shared/EMA variants | frozen-encoder AC predictor (V-JEPA 2 pattern) |
| Rollout training | none (I/V1) / staged-AC (V2) / S_ro=2 + α_g gold-mix (StepJEPA) | none | S_ro=2; v4 scheduled depth≤6 | TF rollout MSE only | staged: freeze encoder, train predictor closed-loop to test depth |
| Train-depth coverage | iGSM train 3–6 → test 8–10 (1B) | n/a (turns) | train 1–3 → test 6/8 (v4: 1–6 scratch) | n/a | pretrained + train 1–6 → test 6/8 |
| Grounding | decoder + SIGReg; token loss retained in text | none | L_rec/L_pdec/L_cot kept (correct) | removed in P (fatal) | keep (already correct in R2) |
| Latent width | K×d full width | 2×64 pooled | d_z=64 (v1–v4); 384 in litmatch (fixed) | 128-d flat | full width (litmatch setting) |

Cost context (`REPORT.md:96-116`): EMA teacher +33% step FLOPs; full
I-JEPA recipe +55% FLOPs / 2.2× params at 17.8M scale; break-even needs
1.55× tokens-to-loss gain at fixed compute, for which no text measurement
exists. At 112 tokens/param (5.6× Chinchilla) the binding constraint is
capacity, not objective — another reason scratch JEPA at tiny scale was the
wrong cell. The decisive experiment below therefore tests the *mechanism*
(depth generalization) at fixed small compute, not tokens-to-loss at 2B.

## 5. Decisive cheap experiment (the one untested primary cell)

**Design: pretrained-init StepJEPA-litmatch with depth coverage, staged
readout frozen after predictor. Single variable vs litmatch: backbone init
(pretrained vs scratch). Everything else litmatch.**

- Task/data: identical synthetic register-machine chains as JEPA-FAITHFUL
  (`tools/step_jepa2_action_test.py`): Z_32, ops ADD/SUB/MUL/XOR,
  train depths 1..6 (coverage, as v4/iGSM), test depths 2/3/6/8,
  n=1000/depth/seed, seeds 0,1, eval sets `Random(777000+d)`. Chance 1/32.
- Arm A (control): plain LM, same backbone, pretrained on the same explicit
  chains (token CE on full trace) — *pretrained identically*, so init is not
  confounded with JEPA. This control has never existed: prior LM arms were
  scratch too.
- Arm B (test): same pretrained-init backbone; StepJEPA roles E/P/D/R
  (litmatch settings: d_z=d full width, K=2, M=2, D_u=256 SIGReg, α_g=0.5
  gold-mix for readout, w_cot=1, λ_J ramp 50%, wd=0.01), S_ro=2 self-rollout,
  scheduled sampling p 0→1 over first 50% (v4 mechanism, now on pretrained
  init), readout-after trained on frozen predicted chains (v3 isolation, to
  avoid the v2 interference failure). Backbone LoRA-adapted (r=128 à la
  paper GSM8k row) or full-param with encoder LR 0.1× — pick ONE before
  running, record in advance; do not tune after seeing d6.
- Pretraining for both arms: explicit-chain LM to convergence on depths 1..6
  (same steps/data; count it in wall). This mimics "off-the-shelf LLM"
  init honestly at proto scale.
- Budget: pretrain ≈ litmatch-scale (8000 st) + JEPA phase 2000 st + readout
  1000 st, 2 seeds. Local anchors: litmatch JEPA arm 5182s shared-GPU for
  8000 st seed1 (`LITMATCH.md:252`); faithful B ≈985s/seed @2000 st. Total
  ≈2–3 GPU-hours. No 2B-token run implied.
- Metrics (all pre-declared): pred-chain exact-match by depth; gold-chain
  readout by depth; per-position sequential vs TF JEPA MSE at d6/d8;
  shuffle ablations (chain-roll, z0-shuffle); halt accuracy vs majority;
  latent std (collapse check); counter must fire (JEPA pairs scored >0 from
  step 0) or run is invalid, not null.

Why this is decisive: it varies exactly the axis litmatch named but did not
implement (pretrained init) while holding fixed everything litmatch proved
works (width, α_g, wd, steps) and everything v3/v4 proved necessary
(isolation, depth coverage, scheduled rollout). A pass licenses one
production-scale aux test (800-step A/B gate in §7). A fail at gold-readout
≥0.70 with pred <0.30 isolates rollout drift on pretrained features — then
the V-JEPA-2-AC staged variant (freeze encoder entirely, separate predictor)
is the last primary-endorsed cell. A fail at gold <0.30 kills the line
outright: pretrained features do not carry the register in decodable form.

## 6. Spec sheet

### 6.1 Invariants (must hold for any result to count)

1. **Counter invariant**: JEPA loss counter increments from step 0 on ≥95%
   of steps (R1 achieved 779/800 = 97.4% with pairs/step ≥1). Zero counter =
   failed run, never a null result.
2. **No-collapse invariant**: gold latent per-dim batch std ∈ [0.7, 1.1]
   (LN-sphere expectation √d scaling as coded); predicted std ≥0.7× gold.
   Std <0.3 = collapse, run invalid. (R2 healthy range: gold 0.87–0.97.)
3. **Grounding invariant**: `L_rec` (gold decode) ≤0.05 by end of phase 1
   AND result-token decode accuracy ≥0.90 on seen depths. MSE low with
   decode at chance = op/arg shortcut (R2 pilot, R3-P) = invalid run.
4. **Causality invariant**: rolling predicted chain across batch before
   readout drops accuracy to ≤2× chance (≤0.062) at d3/d6; z0-shuffle
   likewise. If shuffle does NOT collapse, answer is leaking through prompt
   — run invalid regardless of headline accuracy. (R2 passed this.)
5. **Precision invariant**: sequential JEPA MSE at pos1 ≤0.15 and pos6/pos1
   ratio ≤3.0 at d6 eval. TF MSE rising pos3→pos6 (v4 signature) = predictor
   cannot fit gold priors = mechanism failure, stop.
6. **Gold-pred gap invariant**: gold-chain readout d6 minus pred-chain d6
   ≤0.20 for adoption. Litmatch gap was 0.542−0.076=0.466 (drift binding).
7. **Token-grounding invariant**: w_cot=1 always in any revival. Pure-JEPA
   variant is out of scope by R3 evidence; do not re-test without new
   primary evidence.

### 6.2 Verify / checker

`verify/jepa/` (numpy oracle over exported latent traces + logits; no model
code in the checker):
- Inputs: per-seed JSON traces (latent chains gold/pred, per-position MSE,
  shuffle-ablated accuracies, counter log), eval manifests (depth, n, seed).
- Oracle checks: (a) recompute exact-match from exported final tokens;
  (b) shuffle-collapse test (invariant 4); (c) per-position MSE monotonicity
  bound (invariant 5); (d) gold-pred gap (invariant 6); (e) counter firing
  rate from journal (invariant 1); (f) paired-seed sign consistency.
- PASS iff all invariants hold AND gate (§6.3) met on both seeds' mean.
  Any invariant violation = INVALID (fix harness, rerun), gate miss with
  invariants holding = FAIL (mechanism verdict). The distinction matters:
  R1's loader bug (weight silently 0.0 for 107 steps) was an INVALID that
  looked like a null until the journal was read.

### 6.3 Gate (adoption bar, pre-declared)

Adopt for one production aux A/B iff ALL of:
- pred-chain d6 ≥0.50 (v1 gate value, retained) AND ≥ Arm A (pretrained LM)
  +20pts at d6, both seeds' mean, n=1000/depth/seed;
- gold-chain d6 ≥0.70 (readout can represent the function);
- invariants 1–7 hold; shuffle at chance;
- JEPA MSE final ≤0.05/dim (litmatch achieved 0.015 scratch; pretrained
  must not be worse).

### 6.4 Kill criteria (any one kills; no retune-then-rerun without new charge)

- **K1 (gold fail)**: gold d6 <0.30 with invariants 1–3 holding → pretrained
  latents don't carry register decodably. JEPA line permanently closed.
- **K2 (drift fail)**: gold d6 ≥0.70 but pred d6 <0.30 (gap >0.40) after
  depth-covered scheduled rollout → drift binding on pretrained features.
  One allowed successor: V-JEPA-2-AC staged cell (fully frozen encoder,
  separate predictor). If that also fails K2, line closed.
- **K3 (TF fail)**: TF MSE rises pos3→pos6 (ratio >3) → predictor objective
  cannot fit gold transitions. Closed (v4 already triggered at scratch;
  trigger at pretrained scale is final).
- **K4 (no-gain fail)**: pred d6 within noise of Arm A (pretrained LM) →
  JEPA adds nothing over pretrained explicit CoT at equal init. Closed as
  primary; aux weight>0 only via §7 production gate.
- **K5 (shortcut)**: low MSE with `L_rec` >0.05 or decode <0.90 seen-depth
  → invalid harness/objective, fix grounding before any mechanism claim.

### 6.5 Production follow-on gate (only if §6.3 passes)

800-step SFT A/B vs control (R1 protocol, weight sweep 0.05/0.2/1.0 — R1
tested only 1.0 where variance hinge dominated): adopt iff held-out endpoint
beats control by ≥0.01 nats/token-equivalent on both seeds AND greedy cells
non-inferior. Current R1 numbers it must beat: control 1.2898, JEPA 1.3207.

## 7. Provenance

Visited primaries (alphaXiv PDF text returned this session):
I-JEPA arXiv:2301.08243v3 (abstract, §2–3, Fig. 3 caption);
V-JEPA arXiv:2404.08471v1 (abstract, §1–3, Fig. 3);
V-JEPA 2 arXiv:2506.09985v1 (abstract, §1–2);
StepJEPA arXiv:2611.40377v3 (abstract, §2.1, Fig. 1–2, App. fragment p.17/19).

UNVISITED in primary text this session (cited only via local docs):
StepJEPA Tables 6/15/16/17 exact cells (60-epoch grokking conditions, LoRA
r/α, GSM8k wall-clock) — via LITMATCH local cites; I-JEPA predictor
depth/width exact numbers and EMA τ schedule — via REPORT.md table;
V-JEPA masking ratios and 90k-iter schedule — via REPORT.md;
LLM-JEPA JEPA-alone 0.00% ablation — via REPORT.md citing T-JEPA Table 4;
T-JEPA collapse numbers — via REPORT.md; LeJEPA text-test numbers — via
REPORT.md. Verify against primaries before quoting in external material.

Local measured numbers (all from train/research docs above, re-derived
nowhere in this document): R1 endpoint 1.3207 vs 1.2898; R2 v1 pred d6
0.057, v4 pred d6 0.076, litmatch MSE 0.015 / gold d6 0.542 / pred d6 0.076;
R3-P text BPB +17.9%, synth d6 0.026; SEG-FIX cos-dist 0.0029 vs 0.0131.

Skipped: no runs, no code — by charge. Next step if authorized: §5
experiment under a fresh charge with §6.3 gate recorded before launch.
