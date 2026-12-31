# RESEARCH50 — Latent world-model planning over tool actions vs reactive baseline

Date: 2026-12-13. Researcher R48. Tags: **MEASURED** (cited file:line),
**DECISION** (binding if adopted), **BET** (unproven, named kill gate),
**PENDING** (no measurement in this repo).

## 0. Verdict up front

**MEASURED (negative, already at proto scale):** the counterfactual latent
world model in `research/WORLDMODEL.md` does not pass its own pre-declared
gates on either environment, and its counterfactual ingredient *hurts*:

| Env | Arm | H3 | H6 | H8 |
|---|---|---:|---:|---:|
| env1 register machine, 21 actions | reactive LM | 0.539 | 0.000 | 0.000 |
| | WM + counterfactual + MPC beam-8 | 0.477 | 0.027 | 0.000 |
| | WM no-counterfactual + MPC (ablation a) | 0.863 | 0.352 | 0.188 |
| env2 chained logic, 16 ops, per-episode operands | reactive LM | 0.207 | 0.105 | 0.051 |
| | WM + counterfactual + MPC | 0.438 | 0.262 | 0.191 |
| | WM no-counterfactual + MPC | 0.523 | 0.449 | 0.402 |

(`research/WORLDMODEL.md:111-155`.) Outcome-level counterfactual probe
0.092-0.115 for *all* WM arms vs gate >=0.80 (`:122-131,147-155`);
raw-action probe at chance 1/21, 1/16 (`:123,148`). Reactive H3 baseline
gate >=0.80 failed on both envs, so per protocol no planning-win claim was
made (`:127-134,174-178`). Latent collapse check passed (`:124-125,149`).

**DECISION:** no latent planner enters pretrain, and no latent *loss* gets
weight > 0. This restates the load-bearing decision already taken:
"token CE + checker-verified counterfactual *data* + compositional
evaluation + dedup + full-body oracle SFT. Every latent *loss* enters at
weight 0 until its §4 gate passes" (`research/TRAIN-UNDERSTANDING.md:36-40`),
with `step_jepa_weight = 0` and JEPA params removed, not reserved (`:49-55`).
What this note adds is (a) the tool-action planner design worth *testing*,
(b) the decisive latent-shuffle ablation that separates "latents carry the
plan" from "decoder field-matching carries the plan," and (c) a
depth-generalization spec whose prerequisites fix the two protocol defects
the proto exposed (reactive baseline below gate; probe at chance coexisting
with planning success).

## 1. What the primaries actually require, and what we don't have

- **MuZero** (Schrittwieser et al., Nature 2020; arXiv:1911.08265):
  representation + dynamics + prediction (value/policy/reward) trained
  *only* on those prediction losses — value-equivalent model, no
  reconstruction — and planning by MCTS inside the learned model.
  UniZero (arXiv:2406.10667) keeps the recipe with a transformer model.
- **Dreamer / DreamerV3** (Hafner et al., arXiv:1912.01603; 2301.04104):
  RSSM world model (reconstruction + dynamics + reward heads), actor-critic
  trained on *imagined* rollouts, replanned every environment step.
  MuDreamer (arXiv:2405.15083) drops reconstruction and keeps the
  value/policy objective, reporting that reconstruction is not what makes
  imagination work at their scale.
- Common requirements neither primary gets for free: a dense or frequent
  training signal (reward/value on every step, millions of environment
  interactions), a stationary simulator-like environment, and an
  optimisation loop where the planner's errors are corrected by fresh
  interaction. Our agent slice has the opposite shape (measured below).

Scale arithmetic at our rung (**MEASURED**): 191M base, 3.83B seen tokens,
agent slice 4% conditional on >=38.3M effective-unique
(`TRAIN-UNDERSTANDING.md:49-55`); 600M rung = 12.00B tokens (`:59-61`).
Agent data today is 288 tasks / 8 families, 238 train / 50 held-out
identities (`:159`). Recorded trajectories contain exactly one continuation
per state — no counterfactual branches — so a transition predictor trained
on them can only learn turn-template dynamics (`WORLDMODEL.md:201-206`).
Branched data must be *generated* in a sandbox, at measured oracle
throughput 9.4 docs/s (sort) / 9.2 docs/s (edit) with MinHash-effective
keep rates of only 18.9% / 3.0% of submitted tokens
(`TRAIN-UNDERSTANDING.md:140-145`). Effective-unique generation, not raw
throughput, is the binding constraint.

Sparse-outcome mismatch (**DECISION-relevant**): our verifiable outcome is
binary (checker exit 0 + exact file hash). MuZero/Dreamer imagination
needs a per-step scalar the model can regress (reward, value-to-go).
A field-Hamming "partial credit" reward is available in tool tasks but is
gameable: a planner can maximise field overlap while failing the checker
(e.g. correct leaf value in the wrong file). Any shaped reward used for
*scoring search* must therefore be reported alongside, never instead of,
checker success (§3).

Adjacent measured failures that bound every latent attempt so far:

- Faithful StepJEPA: depth-6 exact-match 0.057 vs gate >=0.70, v2/v4 also
  fail (`TRAIN-UNDERSTANDING.md:186-188`). Two sequential bottlenecks:
  predictor precision (rollout MSE plateaus 0.11-0.26/dim, error compounds)
  and readout depth-generalisation (gold-chain depth-6 readout 0.042/0.127
  — fails even with perfect latents) (`JEPA-FAITHFUL.md:121-125,155-168`).
- Bolt-on JEPA aux at w=1.0: held-out 1.3207 vs control 1.2898
  (`TRAIN-UNDERSTANDING.md:72-79`).
- Latent-token replacement: 10.6% token top-1 vs 30% gate; mean-pooling
  itself is the bottleneck (`:241`).
- Logic games (`LOGIC-GAMES.md:15-17`): train loss 0.000 with compositional
  accuracy at/below majority; binding constraint is *search*, not emission;
  SAT compositional 0% on unseen variables (symbol grounding); knights/knaves
  exact 2-4% rand = name->role binding absent. A planner whose state
  representation drops operand identity repeats this failure at H=1,
  before depth ever matters.

## 2. The planner design to test (proto only, frozen backbone)

Scope restriction (**DECISION**): the planner is an inference-time search
head over a *frozen* backbone latent, trained on branched sandbox data.
It is not a pretrain objective and not a replacement sequence model.
Two implementation tiers, tested in this order:

**Tier 1 — proto replication on existing harness** (`tools/worldmodel_proto.py`,
`WORLDMODEL.md:99`): fix the two protocol defects first (reactive trained to
its H3 gate; scoring-signal ablation, §4), keep env1/env2, params matched
within 1% (prior: 545,307 vs 540,898 env1, `:90-95`).

**Tier 2 — tool-action planner** (only if Tier 1 passes §5 gates):

- State: backbone hidden state at the end of a tool-result segment
  (turn-boundary latent), projected to 2x64 slots with per-slot LayerNorm
  (prior proto shape, `WORLDMODEL.md:73-79`). No mean-pooling over the
  result (`TRAIN-UNDERSTANDING.md:241`).
- Action: embedding of (tool name, argument schema fields). Bindings that
  matter (which file, which leaf, which operand) are structured fields,
  not averaged tokens — direct response to the logic-games binding failure
  (`LOGIC-GAMES.md:16`).
- Transition: small MLP/GRU predictor `z_{t+1} = f(z_t, a_t)` (<5M params on
  frozen latents; a full-backbone rollout per expansion is rejected on cost,
  §6). Heads: (i) value-to-goal `V(z, goal)` regressing remaining exact
  distance / checker partial credit; (ii) per-field decoder reconstructing
  next tool-result fields (grounding; measured load-bearing in the proto,
  `WORLDMODEL.md:169-173`); (iii) policy prior over candidate actions for
  beam ordering (MuZero-style).
- Search: MPC beam width 8 (prior proto, `WORLDMODEL.md:80-82`), depth =
  remaining budget, score = `cosdist(z_pred, z_goal) + 0.05 * decoder
  Hamming/fields - log prior(a)` (weights changed only by pre-registered
  ablation, not tuned on test). Execute first action, observe real tool
  result, replan. Open-loop plan reported as diagnostic (`:81-82`).
- Training data: branched rollouts from replayable tools only —
  filesystem edits, shell in a scratch dir, unit-test runs, API mocks
  (`WORLDMODEL.md:207-210`). Same conversation state, k>=4 alternative
  tool calls, sandbox snapshot per branch, both results recorded.
  Transforms replace originals inside the §1 caps of
  `TRAIN-UNDERSTANDING.md` (<=1% pretrain main / <=5% anneal), never extra
  epochs (`:95-102,127-131`). Outcomes: checker exit 0 + exact hash;
  latent score is never a success label.

Losses (Tier 2, pre-registered): decoder CE on predicted-latent fields +
latent MSE (stop-grad target) + value regression. Contrastive term is a
separate arm, not default: measured harmful twice (ablation delta
noCF-CF = +0.19..+0.33 at H6/H8 both envs, `WORLDMODEL.md:131-134,154-155`),
confounded by distinct-state coverage (48 CF states/step vs 1008 random
transitions/step, `:83-86`). The disentangling arm is grouped multi-action
MSE *without* contrastive loss (`:220-224`) — pairing vs contrastive are
different hypotheses and prior evidence only convicts their sum as built.

## 3. Arms (matched params, steps, transitions, and search budget)

| Arm | Description | What it discriminates |
|---|---|---|
| A. Reactive LM | next-action-token transformer, greedy rollout | the inverse mapping goal->plan, no lookahead |
| B. Reactive + forced length | A with STOP masked to exactly H actions | stopping vs policy loss (prior: +0.04 @H3, ~0 @H6, `WORLDMODEL.md:132-134`) |
| C. Explicit-token planner | same LM trained as forward model predicting next tool-result *tokens*; beam-8 search in token space, scored by goal-field match | latent vs explicit simulation at equal search budget — the strongest small-scale competitor; latent must beat this, not only A |
| D. Latent WM, noCF + MPC | random (state, action) transitions | dynamics+search alone |
| E. Latent WM, grouped-CF MSE + MPC | branched same-state multi-action targets, no contrastive | pairing hypothesis, isolated |
| F. Latent WM, CF + contrastive + MPC | prior proto recipe | replication / regression check |
| G. Random-action rollout | uniform actions, budget H | empirical chance level for all shuffle gates |
| Oracle | BFS shortest path (env1) / generating walk (env2) / oracle trajectory (tool tasks) | harness sanity = 1.000 (`WORLDMODEL.md:40-41,61-65`) |

Scoring-signal sub-arms for D/E/F (mandatory, from `WORLDMODEL.md:218-220`):
full score; latent-cosdist only; decoder-Hamming only. If decoder-only is
within 2 pts of full at H6/H8, the working mechanism is decoder search and
no *latent* claim is made — the system is renamed and re-gated as arm C's
competitor, not as a world model.

## 4. Decisive latent-shuffle ablation (pre-registered)

Precedent: shuffling the predicted latent chain across the batch drops
StepJEPA readout accuracy to 0.028-0.040 = chance 1/32
(`JEPA-FAITHFUL.md:137-140`; protocol restated `TRAIN-UNDERSTANDING.md:161`).
That proves latents are *load-bearing*; it does not prove they are *good*
(the same model scored 0.057 at depth 6). Two distinct questions need two
distinct shuffles, applied at planning time on a frozen trained checkpoint,
3 seeds, n>=512 episodes/depth (§5), derangement fixed by seed:

| ID | Intervention | Pass condition (claim requires all) |
|---|---|---|
| S0 | intact | — (reference success rate) |
| S1 | roll predicted latent chain across batch before scoring/readout | success(S1) <= success(random arm G) + 2 pts at H6 and H8. If S1 ≈ S0, latents are decorative: **latent claim killed** regardless of S0 |
| S2 | roll z_0 across batch (keep actions/goals) | same collapse as S1 (state identity carried) |
| S3 | time-reverse latent chain within episode | success drops >=10 pts vs S0 at H6 (order matters, not just multiset of states) |
| S4 | roll action embeddings across candidate actions at each expansion | success drops >=15 pts vs S0 (predictor is action-conditioned, not action-agnostic template dynamics — the recorded single-continuation failure, `WORLDMODEL.md:201-206`) |
| S5 | zero latents (decoder sees zero vector) | reported; diagnostic only |

Plus the decoder/latent scoring split of §3. Decision rules:

- S1 fails to collapse => latents decorative => **kill latent claim**, do
  not tune the shuffle away; planner work redirects to arm C.
- S1 collapses but S0 fails §5 depth gates => load-bearing but insufficient
  (StepJEPA precedent) => **kill integration**, bottleneck localised by the
  gold-chain diagnostic (§5).
- Decoder-only ≈ full => mechanism is field-matching search => **no latent
  claim**; any system claim must beat arm C under the same gates.
- Latent-only ≈ full and decoder-only collapses => genuine latent ranking;
  only then does the outcome-level probe gate (>=0.80, prior proto) become
  the binding causal claim. Note the prior proto's paradox — planning
  success with a chance-level probe (`WORLDMODEL.md:165-173`) — is exactly
  what this matrix resolves; do not pre-judge which branch we are in.

Watchdogs printed every eval (carried): latent std, consecutive-step cosine
(collapse precedent cos 0.9988 across inputs, RMS 4.4->120.7,
`TRAIN-UNDERSTANDING.md:245`), predicted-vs-gold latent MSE per rollout step.

## 5. Depth-generalization experiment spec

Split discipline (from `TRAIN-UNDERSTANDING.md:149-161` and
`LOGIC-GAMES.md:4`): train compositions of length 1..3 only; test at exact
BFS distance (env1) or walk length (env2/tool tasks) H in {2,3,4,6,8,12}.
Compositional holdout is on the tuple (file-type x operation x leaf) /
(env2: operator x operand-pair), with **seen tokens** — holding out name
*tokens* conflates grounding with search and is explicitly the stricter,
confounded split (`LOGIC-GAMES.md:18`). Report seen-combo vs unseen-combo
per depth; unseen-template gap >10 pts = template-overfit alarm
(`TRAIN-UNDERSTANDING.md:242`).

Prerequisite gate (fixes the proto's unclaimable comparison): reactive arm
A must reach H<=3 success >=0.80 before any planner-vs-reactive claim is
scored (prior gate, `WORLDMODEL.md:18-19,127-128`). If A cannot reach it
at the matched budget, the budget is raised for *all* arms equally and the
run is labelled harness-calibration, not a result. n=512 episodes/depth/
seed/env, 3 seeds (prior n=128, 2 seeds, `WORLDMODEL.md:94-95`, gives
±8.7 pts at p=0.5 — too wide to adjudicate +15/+20 pt gates). Pooled
1,536/depth: SE ≈1.3 pts at p=0.5. Report per-seed and pooled with 95%
binomial intervals and paired differences vs arm A/C on identical episode
sets; success = goal reached within H executed actions by exact checker.

Pre-registered gates (not weakened from the proto, `WORLDMODEL.md:15-19`):

1. Planning (best latent arm, MPC) @H6 >= reactive +20 pts **and** >=0.60
   absolute; @H8 >= reactive +15 pts. New: also >= arm C (explicit-token
   planner) +5 pts at H6, else latent machinery is unjustified at this scale.
2. Shuffle matrix §4 passes (S1/S2 collapse to arm-G level; S4 action
   sensitivity) and decoder-only split does not account for the win.
3. Outcome-level counterfactual probe >=0.80 required **only** for the
   stronger claim "latent ranking is causal" (prior chance 0.09-0.115,
   threshold unreachable by decoder-carried search; two-tier claims are
   pre-registered here so the weaker system claim cannot be silently
   upgraded after seeing results).
4. Gold-chain diagnostic (localises failure, not a gate): feed true
   per-step latents to scorer/decoder. Gold passes + predicted fails =>
   predictor precision (JEPA failure 1, `JEPA-FAITHFUL.md:155-162`).
   Gold fails => readout/scoring depth-OOD (failure 2, `:163-168`).
   Also print per-step decode accuracy and outcome-probe by rollout step
   t=1..8 (error-compounding curve) and first-action agreement with the
   BFS/oracle action per depth.
5. No BPB/compositional regression rule from `TRAIN-UNDERSTANDING.md:163-180`
   applies unchanged if the head touches the shared backbone: random-split
   BPB delta <=+0.01 and no domain regresses >2 pts. Frozen-backbone Tier 2
   is exempt by construction (weight never enters pretrain).

Cost cap (**DECISION**): Tier 1 decisive run <= ~3 GPU-hours total across
arms/seeds (prior contended-CPU run: 703-2,962 s/env-seed all arms,
`WORLDMODEL.md:101-107` — already feasible). Tier 2 branched-data
generation budgeted from measured keep rates (§1): to land 10M effective
branched tokens at 3.0% keep (edit family) requires ~330M submitted
tokens of generation — infeasible; at 18.9% (sort family) ~53M. Tier 2
therefore starts from sort-like high-keep families only, and any family
below 10% effective keep is dropped before training, not after.

## 6. Inference-cost accounting

Beam-8 MPC, branching ~21 actions (env1) / candidate tool calls (Tier 2):
~168 transition calls per planned step x H replans = ~1,344 calls/episode
at H=8, vs H token generations for reactive. With a <5M-param transition
head on frozen latents this is negligible next to backbone decoding; with
full-backbone imagination per expansion it dominates the episode cost and
the approach loses to arm C (which imagines in token space it already
paid to produce) before quality is even measured. **DECISION:** transition
calls per episode and wall/episode are reported for every arm; a latent
win that costs >10x arm-C wall time at equal success is recorded as a
loss for deployment purposes (revisit only with a measured hardware
change). This mirrors the honest-arithmetic rule already applied to
latent speedups (`TRAIN-UNDERSTANDING.md:224-227`): booked saving today
from latent anything = 0.

## 7. Integration path if, and only if, gates pass

1. Frozen-backbone planner head in the agent runtime; backbone untouched
   (no pretrain weight change; `step_jepa_weight=0` stands,
   `TRAIN-UNDERSTANDING.md:49-55`).
2. Branched sandbox data enters only as checker-verified CE documents /
   SFT slices inside existing caps (§2), with replay 0.25 and base-forgetting
   gate abort >2% unchanged (`:246`).
3. Promotion by the §3 rule of `TRAIN-UNDERSTANDING.md:163-180` on
   reload-scored weights, compositional aggregate first, BPB tie-break only.
4. If gates fail at any tier: floor recipe unchanged, counterfactual stays
   as *data* (§2 transforms A-F), explicit-token search (arm C) becomes the
   planning baseline to beat. No third latent attempt by weight-tuning —
   "a third attempt needs a *different* mechanism, not a smaller weight"
   (`TRAIN-UNDERSTANDING.md:259-263`).

## 8. Bets and kill criteria

- **BET-W1:** grouped-CF MSE without contrastive (arm E) beats noCF (arm D)
  by >=5 pts @H6 at matched transitions. Kill: delta CI includes 0 over
  3 seeds, or distinct-state coverage matching erases the delta.
- **BET-W2:** latent search beats explicit-token search (arm C) by >=5 pts
  @H6 at equal expansions. Kill: arm C within CI — prefer the simpler system.
- **BET-W3:** the §4 shuffle matrix certifies latent load-bearing planning
  (S1 collapse + decoder-only split fails). Kill: any §4 kill rule fires.

## References

Training-side: `research/TRAIN-UNDERSTANDING.md` (floor recipe, §4 gates,
§6 failure modes), `research/WORLDMODEL.md` (proto measured above),
`research/JEPA-FAITHFUL.md:137-140` (shuffle precedent),
`research/LOGIC-GAMES.md:15-18` (search/binding failures).

External primaries: MuZero, Schrittwieser et al. 2020 (arXiv:1911.08265);
Dreamer, Hafner et al. 2019 (arXiv:1912.01603); DreamerV3 (arXiv:2301.04104);
MuDreamer (arXiv:2405.15083); UniZero (arXiv:2406.10667).
