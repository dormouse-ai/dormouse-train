# Counterfactual latent world model + planning vs reactive next-token model

## Falsifiable claim (pre-declared gates)

Smartness = simulating consequences, not predicting the next token. A JEPA-style
transition model P(latent_{t+1} | latent_t, action) trained on COUNTERFACTUAL
pairs (same state, every action, true next states; latent MSE + decoder
grounding CE + within-state contrastive over actions) learns causal dynamics;
beam-search planning in latent space (width 8, goal-latent cosine distance +
decoder Hamming tie-break, MPC replan each step) then reaches goals at unseen
composition lengths H=6,8 after training only on H<=3 compositions, beating a
parameter-matched reactive LM (next-action-token transformer, greedy rollout,
no lookahead).

Gates (not weakened): planning success@H6 >= reactive +20pts AND >=0.60
absolute; @H8 >= reactive +15pts. Counterfactual probe >=80% (chance 1/n_actions).
Latent collapse check: mean pairwise cosdist between distinct states' latents
>0.05. Reactive baseline must reach H<=3 success >=0.80, else the harness is
declared broken and no planning-win claim is made from it.

**Verdict up front: gates FAIL on both environments. No planning-win claim.**
The counterfactual variant never beats the no-counterfactual ablation; the
reactive baseline gate also fails, so per protocol the reactive comparison is
reported as measured fact, not as a win. Details below.

## Environments

### Env1 — commands / state machine (primary)

State: 4 registers r0..r3 in Z8 + flag f in {0,1} (8192 states, fields tokenised
per position). 21 actions: 0 NOOP; 1-4 INC r_i; 5-8 DEC r_i; 9 FLIP f;
10 SWAP(r0,r1) if f; 11 SWAP(r2,r3) if f; 12-15 conditional INC/DEC r_i
(direction by f); 16 COPY r0->r3; 17 COPY r2->r1; 18 r2 += r0 (mod 8);
19 r1 ^= 1; 20 SET r3=0. Non-local effects: conditional swaps, copies,
add-by-register. Distractor/frequency trap: training goals come from weighted
random walks (INC r0 weight x4, FLIP x2, NOOP excluded) of length 1..3; labels
are BFS shortest paths (reverse-graph BFS — the graph is directed because
COPY/SET are irreversible; all-pairs dist-to matrix precomputed once, 57s).
Test goals: BFS exact distance H from start (H=3,6,8), uniform among states at
that distance. Success = goal reached within H executed actions. Oracle sanity
(BFS path executed): 1.000 at H3/H6/H8 on every eval set (verified in-run).

Duplicate-effect actions exist by construction (e.g. CINC_i == INC_i when f=1;
SWAP-if-f == NOOP when f=0). Consequence for the probe: raw-action ranking is
capped well below 100% even for a perfect predictor (equivalent actions tie).
Probe is therefore reported at outcome level (does the argmin action's TRUE
next state equal the true action's next state) as primary, raw-action as
secondary. Same issue in env2 (COND ops duplicate plain ops given f).

### Env2 — abstract chained logic (extension)

State: values a,b in Z32, flag f, per-problem operands c1,c2 in 1..7 (constant
within an episode, part of the statement both models see). 16 operators: NOOP;
a+=c1; a-=c1; b+=c2; b-=c2; a*=2; b*=2; a+=b; b+=a; a-=b; SWAP(a,b);
COND_A (if f then a*=2 else a+=b); COND_SWAP (if f then swap else a-=b);
FLIP f; a//=2; b^=c1. All arithmetic mod 32. Rule family (explicit): COND_A and
COND_SWAP branch on f; f is toggled by FLIP; ADD/SUB/XOR take their operand
from the per-problem statement (c1,c2), so the same operator token has
different effects across problems. Counterfactual pairs = same (a,b,f,c1,c2)
with a different operator. Train: random walks of 1..3 operators (label =
walk). Test: walks of length H=6,8 (reachable in H by construction; oracle =
generating walk, verified by execution = 1.000 on all eval sets). BFS exact
distance is not used in env2: with these operators the graph diameter is small
and exact-distance-8 goals are rare/nonexistent; env1 carries the BFS-exact
design. Success = goal reached within H executed actions.

## Arms (per env, per seed; matched optimizer steps)

1. Reactive LM: 2-layer transformer (d=144, learned positions), sequence
   [BOS, start fields, SEP, goal fields, action tokens..., STOP], CE on
   action+STOP positions. Greedy rollout constrained to action tokens (+STOP),
   budget H actions; STOP ends emission (NOOP thereafter).
2. World model + planning: field embeddings -> MLP encoder -> 2x64 latent
   slots (per-slot LayerNorm); transition predictor conditioned on action
   embedding; per-field decoder heads (grounding). Counterfactual training:
   48 states x all actions per step; loss = latent MSE (stop-grad target) +
   decoder CE on predicted latents + 0.5 decoder CE on target latents +
   InfoNCE contrastive across actions within the same state (cosine, tau=0.1),
   with same-outcome actions masked out of the negatives (pilot fix, below).
   Planning: beam width 8, depth = remaining budget, score = cumulative
   (cosdist to goal latent + 0.05 * decoder-Hamming/fields); MPC replans every
   executed step (primary) and open-loop plan executed once (also reported).
3. World model WITHOUT counterfactual pairs (ablation a): same transitions/step
   (1008 env1 / 768 env2) as independent random (state, action) pairs, no
   contrastive loss. Note the inherent tradeoff: at matched transitions/step
   the CF arm sees 48 distinct states/step vs 1008 for noCF.
4. Reactive + oracle-length forcing (ablation b): same trained reactive LM,
   STOP masked at decode so exactly H actions are emitted.

Params (matched): env1 reactive 545,307 vs WM 540,898 (delta 0.8%);
env2 reactive 557,156 vs WM 552,400 (delta 0.9%). Training: AdamW lr 1.5e-3
cosine to 10%, grad clip 1.0, 3000 matched steps all arms; reactive batch 256
episodes/step (token-parity: WM sees ~1000 transitions/step, reactive ~256x3
supervised action tokens); WM 48 states/step. Seeds 0,1 (2 labelled; 3rd seed
dropped for wall under shared-machine contention). Eval n=128/H/seed/env.
Device: CPU, torch threads=8 (both GPUs held >2GiB by other agents at every
check: 15.6GiB and 4.9-6.0GiB used). Exact command:

  CUDA_VISIBLE_DEVICES= .venv/bin/python -u tools/worldmodel_proto.py --seeds 0,1 --steps 3000 --eval-n 128 --envs env1,env2 --wm-states 48

Wall (per env-seed, all arms+evals, contended machine): env1 s0 703s, s1 955s;
env2 s0 1984s, s1 2962s; plus 57s all-pairs BFS precompute once. Code:
tools/worldmodel_proto.py (this run). Pilot iterations (not the reported run):
1200 steps / 14 CF states / unmasked contrastive / reactive batch 64 gave the
same qualitative pattern (CF <= noCF, probes ~chance); fixes (48 states,
same-outcome negative masking, reactive batch 256) improved reactive H3
(0.05 -> 0.54 env1 mean) but did not rescue CF.

## Results (main run, means over seeds 0,1; per-seed in parentheses)

### Env1 — commands/state machine

| arm | H3 | H6 | H8 |
|---|---|---|---|
| oracle (BFS) | 1.000 | 1.000 | 1.000 |
| reactive | 0.539 (0.469, 0.609) | 0.000 (0.000, 0.000) | 0.000 (0.000, 0.000) |
| reactive forced-len (abl. b) | 0.578 (0.516, 0.641) | 0.004 (0.008, 0.000) | 0.000 |
| WM-CF + MPC planning | 0.477 (0.422, 0.531) | 0.027 (0.023, 0.031) | 0.000 (0.000, 0.000) |
| WM-CF open-loop | 0.367 (0.320, 0.414) | 0.000 | 0.000 |
| WM-noCF + MPC (abl. a) | 0.863 (0.852, 0.875) | 0.352 (0.445, 0.258) | 0.188 (0.188, 0.188) |

Probe (outcome-level, cosine): WM-CF 0.115 (0.122, 0.107); WM-noCF 0.113
(0.115, 0.112). Raw-action: CF 0.052, noCF 0.049 (chance 1/21 = 0.048).
Euclid outcome probe: CF 0.109, noCF 0.115. Collapse (mean pairwise cosdist,
gate >0.05): WM-CF 0.959 PASS; WM-noCF 0.812 PASS.

Gate verdicts env1: reactive H3 gate 0.539 < 0.80 FAIL (harness baseline gate;
note eval@H3 is the exact-distance-3 slice, the hardest part of the train
horizon). Planning@H6: CF 0.027 vs reactive 0.000 = +2.7pts < +20 FAIL, and
0.027 < 0.60 absolute FAIL. @H8: 0.000 FAIL. Probe 0.115 << 0.80 FAIL.
Collapse PASS. Ablation delta (noCF - CF): +0.325 @H6, +0.188 @H8 points —
counterfactual pairing as implemented HURTS. Forced-length ablation: +0.04
@H3, ~0 @H6/H8 — reactive failure at H6 is not stopping, it is loss of the
policy at goal-distances 6-8 never trained.

### Env2 — abstract logic

| arm | H3 | H6 | H8 |
|---|---|---|---|
| oracle (generating walk) | 1.000 | 1.000 | 1.000 |
| reactive | 0.207 (0.188, 0.227) | 0.105 (0.070, 0.141) | 0.051 (0.055, 0.047) |
| reactive forced-len (abl. b) | 0.273 (0.273, 0.273) | 0.125 (0.094, 0.156) | 0.066 (0.055, 0.078) |
| WM-CF + MPC planning | 0.438 (0.414, 0.461) | 0.262 (0.242, 0.281) | 0.191 (0.211, 0.172) |
| WM-CF open-loop | 0.414 (0.391, 0.438) | 0.270 (0.250, 0.289) | 0.148 (0.141, 0.156) |
| WM-noCF + MPC (abl. a) | 0.523 (0.500, 0.547) | 0.449 (0.430, 0.469) | 0.402 (0.477, 0.328) |

Probe (outcome-level, cosine): WM-CF 0.092 (0.094, 0.091); WM-noCF 0.069
(0.076, 0.063). Raw-action: CF 0.065, noCF 0.053 (chance 1/16 = 0.063).
Collapse: WM-CF 0.947 PASS; WM-noCF 0.902 PASS.

Gate verdicts env2: reactive H3 gate 0.207 < 0.80 FAIL. Planning@H6: CF 0.262
vs reactive 0.105 = +15.7pts < +20 FAIL; absolute 0.262 < 0.60 FAIL. @H8:
+14.1pts < +15 FAIL (within noise of the threshold, but gates are gates).
Probe 0.092 << 0.80 FAIL. Collapse PASS. Ablation delta (noCF - CF):
+0.187 @H6, +0.211 @H8 — pairing hurts here too.

### Reading the pattern honestly

- Reactive collapses at H6/H8 on both envs (0.000-0.141) while forced-length
  decoding barely helps: the failure is distance/length generalisation of the
  inverse (goal->plan) mapping trained only at distance <=3, not stopping.
- Latent planning degrades much more gracefully (noCF WM: 0.35-0.45 @H6,
  0.19-0.40 @H8 on both envs). One-step dynamics + search composes where the
  reactive policy does not. This part of the intuition survives.
- But the COUNTERFACTUAL ingredient — the claimed causal signal — is inert or
  harmful as implemented: CF <= noCF on every horizon >=6 in both envs, and
  the counterfactual probe is ~0.09-0.12 (outcome level) for ALL arms,
  i.e. latent-space ranking of one-step predictions barely beats outcome
  chance. Planning success (noCF) coexisting with a chance-level probe says
  the working mechanism is not accurate latent ranking: beam search + MPC
  feedback + decoder grounding (decoded-field progress toward goal fields)
  can succeed with smeared predictions. A decoder-ablated planning diagnostic
  would settle this; it was not run.
- Because the reactive H3 gate fails on both envs, per protocol no
  "planning beats reactive" claim is made, even where absolute gaps are large.
  Reactive needs far more training (pilot: 600 steps -> H3 0.05; 3000 steps
  batch256 -> 0.54 env1 / 0.21 env2) — the inverse problem is intrinsically
  harder to fit than forward dynamics at equal steps.

## Does latent planning beat reactive prediction on ABSTRACT compositional logic?

Not established. On env2 the same pattern as env1 appears (reactive collapses
with horizon; CF planning deltas +16pts@H6 / +14pts@H8 fall short of the
+20/+15 gates and far short of 0.60 absolute; probe fails; baseline gate
fails), and the noCF ablation beats CF by ~+0.19-0.21pts at H6/H8. Env2 is
not a different story from env1: whichever way the comparison is sliced,
pairing+contrastive adds nothing over random-transition learning here.

## Integration sketch into DormouseModel / agent SFT

Where heads would live: a transition predictor on the model's turn-boundary
latent (the loop hidden state at the end of a tool-result segment), conditioned
on an embedding of the next action (tool name + argument tokens), outputting
the predicted next-turn latent; decoder heads reconstruct the next tool-result
fields/tokens (grounding). At inference: beam search over candidate tool calls
(width 8), score = cosdist(predicted result latent, goal-state latent) +
decoder field-match bonus; execute first action, observe the real tool result,
replan (MPC). Training data = agent trajectories segmented as
(latent_t, action_t, tool_result_t -> latent_{t+1}).

Why agent-turn JEPA failed before, and what must change: recorded agent
trajectories contain exactly one continuation per state (no counterfactual
pairs) and heavily templated turns, so a transition predictor trained on them
can only learn turn-template dynamics ("after a tool call comes a result of
this shape") — its action ranking would look like the ~chance probes measured
here. Counterfactual pairs exist only where the environment can be branched:
sandboxed/replayable tools (filesystem edits, shell in a scratch dir, unit-test
runs, API mocks). The honest prerequisite is generating branched rollouts
(same conversation state, alternative tool call, both results recorded),
training the predictor on those slices, and passing the outcome-level probe
gate (>=0.80) on held-out branched states before any planning claim. This
prototype's negative ablation also warns that contrastive pairing may need
masking of same-outcome actions and enough distinct-state coverage; decoder
grounding, not latent ranking, is what carried search here.

## Next step

Do not integrate on this evidence. Cheapest decisive follow-ups, in order:
(1) decoder-ablated planning (score by latent cosdist only vs Hamming only)
to identify the working signal; (2) CF training with distinct-state coverage
matched to noCF (more steps at same transitions/step is impossible — pairing
costs coverage by construction; instead mask contrastive negatives AND drop
the contrastive term while keeping grouped multi-action MSE, isolating
pairing from contrastive); (3) reactive baseline trained to the H3 gate
(more steps/batch) so the comparison becomes claimable at all.
