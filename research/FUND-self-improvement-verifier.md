# FUND F02: verifier-driven self-improvement and the zero-gap wall
Wave F02, 2026-12-18. Read-only, no GPU, no git. Scope: training-time verifier/data flywheel for the 650M point;
sibling F03 covers inference-time search. Tags: **MEASURED** = local file or task brief; **ESTIMATE** = arithmetic
from measured constants; **PAPER** = published primary claim, not reproduced here; **DESIGN** = proposed/unmeasured.

## 1. Thesis
A verifier-driven flywheel is the only self-improvement class whose labels are exact and whose data can compound
without a larger teacher, but the naive loop is dead at step 0. MEASURED(brief): the 650M checkpoint has
pass@1 = 34% (17/50 greedy) and pass@8 - pass@1 = 0 pts, so 33/50 groups are all-wrong and 17/50 all-right;
GRPO has exactly zero advantage on every group (PAPER: DeepSeekMath Eq. 3) and DAPO dynamic sampling discards
100% of prompts (PAPER: arXiv:2503.14476 Eq. 11). More samples do not help because failed tasks have zero
support. What is needed is not a better RL loss but a new **improvement operator** that manufactures
checker-certified successes outside current pass@8 support and turns them into weights. I propose
**Conflict-Driven Verifier-Weakening Curriculum (VWC)**: decompose a task's exact checker into independent
checks, train on exact *weaker* tasks obtained by keeping a solvable subset of those checks (same environment,
public requirements only), then widen the scope back to the full checker. Scoped tasks supply nonzero
checker-verified trajectories where full pass@8 = 0; the falsifiable question is whether scope success
composes and transfers to the full verifier. VWC is not F03's inference search, not reward shaping, and not a
synthetic-task generator. Verdict: **speculative**, cheap to falsify, with a Stage-A kill before large spend.

## 2. Arithmetic

### 2.1 Tokens and compute on one card

Card: RTX 5070 Ti 16 GB, fp4 peak 483 TF, bf16 90.5 TF, 729 GB/s; EPYC 48 threads. Model 649.6M params,
ternary + NVFP4, 3.9 GFLOP/tok nominal. All table rows are ESTIMATE arithmetic over MEASURED constants
unless tagged otherwise.

| quantity | value | tag |
|---|---|---:|
| training step (650M, 8192 tok) | 0.895 s = 9,146 tok/s; 3.9 GFLOP/tok; 32.77M seen in 4,000 steps = **0.994 GPU-h** | MEASURED |
| training throughput | 32.95M token-passes/GPU-h = **790.7M token-passes/day** at 100% duty | ESTIMATE |
| decode throughput | old 400M graph: 241.8 tok/s (B=1), 1,701 tok/s (B=16 aggregate); 650M planning **2-5k tok/s** aggregate (anchor 3k) | MEASURED(400M) / ESTIMATE |
| generated tokens | **0.17-0.43B/day** at 100% duty; 0.09-0.22B/day at 50% duty; 3k anchor = 259M/day | ESTIMATE |
| 50 GPU-h split 25 h gen + 25 h train | 180-450M generated + 823M train token-passes = 1.0-1.3B token-touches = **31-39x** baseline 32.77M | ESTIMATE |
| raw token multiplier vs baseline | 10x = 327.7M: 18-46 h gen at 2-5k + 10 h train; 100x = 3.28B: 7.6-19 days gen; **10^4x = 327.7B: 2.1-5.2 years gen** (415 days train) | ESTIMATE |
| 50 GPU-h vs baseline compute | 50.3x wall/FLOPs; one 30-day month = 720 GPU-h = 724x; **10^4x baseline compute needs 10,000 GPU-h = 417 GPU-days** | ESTIMATE |

At 3k tok/s a 1k-token episode costs 0.33 s, so ~259k episodes/day raw; at 2-5k the range is 173k-432k.
The card can touch ~10x baseline tokens within 50 GPU-h only at the optimistic end (28-55 h for 10x raw
gen+train), and ~31-39x baseline token-touches if all 50 h are spent 25/25 gen/train. 10^4x raw tokens
or compute is not reachable in a 50 GPU-h experiment or a 30-day month. Any 10^4x claim therefore means
algorithmic leverage per example, not extra tokens; nothing in the literature below demonstrates that.

### 2.2 Filter rates at the zero-gap point

Current full-task exact filter: 17/50 tasks solved, 33/50 never solved in 8 samples (pass@8 = pass@1 = 34%,
gap 0). Per-episode acceptance is at most ~34% (zero on the 33 failed tasks): ~59-147M accepted tokens/day if
solved tasks survive T=0.8, but **distinct task coverage is capped at 17/50 = 34%** and every accepted trajectory
repeats the same 17 tasks. Fixed-pool coverage ceiling is 50/17 = 2.94x, not 10x; on 238 train tasks ~157 tasks
stay at zero positives forever. More rollouts of the same 17 tasks are volume without new information and risk memorisation.

### 2.3 How many rounds to compound 10x-10^4x?

On a fixed task pool compounding is bounded by coverage, so G = 10x-10^4x must mean verified task/data
volume via new tasks (or effective compute leverage). If a mechanism multiplies verified data by g per
round, rounds R = ln(G)/ln(g), with cost ~2-5 GPU-h/round at 5-10M tokens gen + SFT:

| per-round g | 10x rounds | 10^4x rounds | 10x cost | 10^4x cost |
|---:|---:|---:|---:|---:|
| 1.2 | 13 | 51 | 26-65 GPU-h | 102-255 GPU-h |
| 1.5 | 6 | 23 | 12-30 GPU-h | 46-115 GPU-h |
| 2.0 | 4 | 14 | 8-20 GPU-h | 28-70 GPU-h |

The g > 1 premise is DESIGN and unproven at zero gap; g = 1 (present rejection/GRPO operator) gives R =
infinity. Even if g = 1.5 holds, the 10^4x row exceeds 50 GPU-h and scales data volume by 10^4, which must
still be generated and trained on; only sub-10x flywheels fit the card. Saturation is the literature norm:
(i) ScaleRL (Khatri et al. 2025, arXiv:2510.13786, PAPER): sigmoidal compute-performance curves over
>400,000 GPU-h (single 8B run to 100,000 GPU-h); most recipe choices modulate efficiency, not the asymptote.
(ii) Yue et al. 2025 (arXiv:2504.13837, PAPER): RLVR beats base at small k but base wins pass@k at large k;
current RLVR creates no fundamentally new reasoning patterns, distillation does. (iii) Lian 2026
(arXiv:2612.04560, PAPER): 30 Countdown runs, Qwen2.5-1.5B-Instruct; mean accuracy <5% -> 36.9-40.4%, but
22/30 checkpoints solve fewer MATH-500 problems within 64 attempts than base, with up to 52 pts run
variance. Sparse-success RL moves a narrow metric but often trades away coverage; it does not license
10x-10^4x self-compounding. First target here: beat controls on full-verifier heldout pass@1 by >=12 pts
and make pass@8 - pass@1 >=10 pts.

## 3. Primary literature

| Work | Source | Claim used here | Status / caveat |
|---|---|---|---|
| STaR / rejection fine-tuning | Zelikman et al., NeurIPS 2022, arXiv:2203.14465 | Generate rationales, keep correct answers, rationalise with answer hint, fine-tune, repeat. | PAPER. Explicit limitation: initial few-shot success above chance is required; GPT-2 could not bootstrap arithmetic. Our pass@8=pass@1 is the same wall. |
| ReST^EM | Singh et al., TMLR 2024, arXiv:2312.06585 | Generate k, filter by binary reward, fine-tune, iterate; scales with model size on MATH/APPS. | PAPER. Needs verified positives in the sample set; on 0/8 tasks its E-step yields nothing. |
| GRPO / RLVR | Shao et al. 2024, arXiv:2402.03300; Lambert et al. 2024, arXiv:2411.15124; Guo et al. 2025, arXiv:2501.12948 | Group-normalized advantage; RLVR post-training; R1 rejection-SFT + RL stages. | PAPER. Zero reward variance gives zero gradient; R1 starts from a strong base/large-scale pipeline, not 650M zero-gap. |
| DAPO | Yu et al. 2025, arXiv:2503.14476 | Dynamic sampling drops all-0/all-1 groups; clip-higher; token-level loss. | PAPER. With 0 mixed groups the filter keeps nothing; it optimises a learnable prompt distribution and cannot create one. |
| Expert Iteration / AlphaZero | Anthony et al. 2017, arXiv:1705.08439; Silver et al. 2018, Science 362:1140-1144 | Stronger search produces policy targets distilled into an apprentice; iterate. | PAPER. Requires expert > apprentice; our checkers give sparse terminal truth, so a cheap improvement operator is the missing piece. |
| RLVR capability boundary | Yue et al. 2025, arXiv:2504.13837 | RLVR improves small-k but base wins large-k; no new reasoning patterns from current RLVR. | PAPER (NeurIPS 2025 Oral). Directly predicts that more GRPO on a zero-gap policy cannot expand support. |
| ScaleRL | Khatri et al. 2025, arXiv:2510.13786 | Sigmoidal compute curves; recipes mostly efficiency; predictable to 100k GPU-h at 8B. | PAPER. Frontier-scale budget; confirms diminishing returns, not 10^4 compounding. |
| R-Zero / Absolute Zero | Huang et al., arXiv:2508.05004 (ICLR 2026); Zhao et al., arXiv:2505.03335 (NeurIPS 2025) | Challenger-solver co-evolution with majority-vote pseudo-labels; self-proposed code tasks with executor. | PAPER. Rely on solver self-consistency or code competency as catalyst; heavy RL, not shown at 650M with pass@8=pass@1. |
| Small-model RLVR variance | Lian 2026, arXiv:2612.04560 | Countdown <5% -> 36.9-40.4% over 30 runs, but 22/30 lose pass@64 vs base; large run variance. | PAPER. Shows low-success RL can move; warns against accuracy-only claims and unseen breadth loss. |

Uncertainty: 2026 arXiv IDs above were read from arXiv abstract pages; classic IDs are canonical. None of
these papers establishes verifier-weakening and fading at 650M; nearest neighbours are STaR/ReST
(rejection), R-Zero/AZR (self-play curricula), and ExIt (search distillation), all of which assume the
loop produces successes.

## 4. New mechanism: Conflict-Driven Verifier-Weakening Curriculum (VWC)

DESIGN. VWC changes the task goal using the task's own exact checker, then fades the goal back to full.

1. Decompose the task's exact verifier V_x into deterministic, independently executable checks
   C_x = {c_1, ..., c_m}, audited to satisfy V_x(y) = 1 iff all c_j(y) = 1 on gold/random artifacts.
2. For scope S subset of C_x, define the weakened task x_S: same prompt/environment/tools, with the
   stated goal reduced to the public requirements in S; its exact verifier is V_{x_S}(y) = AND_{j in S}
   c_j(y). The prompt never reveals expected outputs, hidden tests, or checker code.
3. Frontier pass: evaluate policy pi_t on full tasks (k=8) and record check vectors on failures. Choose a
   nonempty scope S whose current pass@1 is in [0.2, 0.8] (or at least one success in 8); sample, keep only
   scoped-checker-passing trajectories. If no proper scope has any success on a failed task, try single
   checks; if all single checks are 0/8, the task has no foothold and is dropped.
4. Conflict-driven widening: once a scope is mastered (pass@1 >=0.8), add failing checks from the full
   task conflict set F = {j: c_j=0}; repeat until S = C_x. Full-task acceptance always uses V_x.
5. Fade and retrain: per round, mix verified scoped trajectories with full-task verified trajectories,
   replay and base-forgetting gates; final training mix is >=50% full-scope tokens. Evaluate only full
   V_x on untouched heldout task identities and parameter cells. Optional GRPO only after RL-1 passes;
   VWC itself is off-policy SFT and does not need mixed groups.

Why this is new relative to the closed lines: synthetic-factory/logic games used prebuilt generators and
tiny models; logic certificates/traces were answer-conditioned; decomp L5 appended a raw diagnostic once
and decomp L8 beamed over literal assignments; GRPO/rejection needs full-task successes; F03 searches at
inference without changing weights. VWC mechanically derives exact easier tasks from the existing
checkers of real agentic tasks, generates positives where full pass@8=0, and fades them back. It is not
partial-credit reward shaping: the reduced goal is an exact task with an exact checker, and only V_x
counts as a full success.

Formal invariants (each machine-checkable; fail = red):
- **I1 Equivalence:** frozen decomposition satisfies AND_{j in C_x} c_j(y) iff V_x(y) on audit inputs;
  checker code is hashed, deterministic after rerun.
- **I2 Exact acceptance and non-leakage:** every scoped positive passes V_{x_S} in a clean sandbox rerun;
  every full positive passes V_x; prompts contain only public requirements; no gold output, hidden test
  input, or checker source enters the policy prompt.
- **I3 Frontier:** scoped positives only from scopes with pass@1 in [0.2, 0.8] (or nonzero pass@8); counters
  log scoped positives, full positives, per-check pass vectors, and mixed groups; any zero counter blocks
  the round.
- **I4 Monotone widening and fade:** scopes only add checks after mastery; final token share of full-scope
  trajectories is >=50%; a task is never retried on an easier scope after its scope was widened.
- **I5 Transfer:** heldout full-verifier pass@1 and pass@8 are disjoint from all scoping/training tasks;
  improvement must beat a compute-matched success-only SFT control on full V_x.
- **I6 Sandbox integrity:** checker/tests are read-only and rollback-restored after each episode; hidden
  probe tests are never exposed; no neural judge or model self-report accepts anything.

External verifier: instrumented exact shell checkers from the agentic suite (288 tasks, 238 train / 50 heldout,
8 families; exit-0, no judge), assertion-level decomposition audited before use; optional code unit tests use
the same invariant; no new synthetic generator is built.

## 5. Decisive cheap experiment (<=50 GPU-h)

Starting point: the 650M checkpoint that produced pass@1 = 34% and pass@8 = pass@1 on 50 tasks; re-measure
baseline on the live checkpoint first, never inherit a brief number untouched.

- **Stage 0, CPU-only, <=2 CPU-h:** instrument and audit checker decompositions for the 238 train tasks
  (verify V_x iff all checks; reject any family with a monolithic or non-deterministic checker). Gate 0:
  decomposition exists for >=100 train tasks and >=5/8 families. If not, the mechanism has no object; stop.
- **Stage A, <=4 GPU-h:** measure pass@1 (T=0) and pass@8 (T=0.8, 8 samples) on 238 train + 50 heldout;
  record full check vectors for every failure. For train tasks with 0/8 full success, sample 8 attempts at
  single checks and small subsets. Gate A: on >=20% of 0/8 train tasks some proper scope has >=1/8
  checker success, spanning >=3 families; otherwise KILL before training.
- **Stage B, <=30 GPU-h:** two VWC rounds. Build scoped frontier pools, generate 5-10M scoped tokens/round
  (0.6-2.8 h pure generation at 2-5k tok/s plus overhead/tools, budget 4-8 GPU-h), widen and fade; SFT
  from the checkpoint with replay 0.25 and the existing heldout-loss abort (>2% abort). Controls at equal
  tokens/steps/LR/replay: (a) base checkpoint, (b) SFT on original full-task successes only. Reserve
  <=10 GPU-h for a third round and final paired evaluation.
- **Pre-registered PASS gate (after round 2, full V_x, no test-time search):**
  1. Heldout full-verifier pass@1 rises >=+12 pts absolute (>=6/50 tasks) vs base AND >=+8 pts vs the
     success-only SFT control; paired task-level test one-sided p<=0.05 (or 95% bootstrap CI excludes 0).
  2. Train full-verifier pass@8 - pass@1 rises from 0 to >=10 pts (>=20% mixed groups).
  3. At least one scope grade reaches pass@1 >=0.5; full-scope token share >=50%; base heldout BPB does
     not regress >0.02. Any failed subgate = FAIL.
- **KILL criteria:** Gate 0/Stage A fails; or after two rounds heldout full-verifier lift is <+4 pts or
  <+3 pts over success-only control; or scoped pass@1 rises while full-verifier pass@1 stays flat (no
  transfer/fade); or all gains sit on scoped checks/train identities while heldout is flat; or BPB/base
  forgetting gate fails; or total GPU-h would exceed 50. One retry only for a harness bug with new evidence.
- **Instrumentation:** per-check pass vector, scope id, pass@1/8/64, mixed groups, accepted tokens, full-scope
  share, GPU-h and verifier calls per full success; JSON summary emitted by one command.

## 6. Falsification

- Scope solvability absent: failed tasks are 0/8 even on single checks. The wall is capacity/format, not
  task-level difficulty; no verifier curriculum can manufacture a first success. Stop the flywheel line.
- Scoped pass@1 rises, full-verifier pass@1 does not after fading: weaker exact tasks teach isolated
  subskills that do not compose; verifier weakening is merely task simplification. Close VWC.
- VWC gain equals compute-matched success-only SFT gain: extra tokens/regularisation, not the mechanism.
- Heldout gain zero or negative while train gain positive: memorisation/leakage; reject the result.
- Full pass@1 rises but pass@8 - pass@1 stays 0 and pass@8 does not improve: narrow accuracy gain, no
  breadth/bootstrap; GRPO remains refused and the compounding thesis is false on this task set.
- Full success rate rises only on synthetic scope variants (e.g. "file exists") with no lift on real
  multi-requirement heldout tasks: benchmark-shaped win, not a capability flywheel.
- If VWC passes but a subsequent 200-step GRPO pilot (only after RL-1) fails to beat SFT, the RLVR branch
  remains closed; only the SFT data-flywheel claim survives, and 10^4x remains unsupported.

## 7. Honest verdict
**SPECULATIVE** (not plausible enough to spend a week; not likely-dead because the exact experiment has not
been run). Current evidence is negative for almost every adjacent attempt: pass@8=pass@1, 7/8 families at zero
on the older checkpoint (MEASURED), logic/Cicada/decomp/synthetic curricula failed every gate at tiny scale,
and RLVR literature shows saturation and breadth loss. VWC is the cleanest untried bootstrap because it
creates exact positives where pass@8=0 without a teacher model, generator, or judge, and it is falsifiable in
a <=2 CPU-h audit + <=4 GPU-h Stage A (subjective pass probability low, DESIGN judgment ~10-15%). If Stage A
fails, the honest conclusion is that a 650M model with zero support gap cannot bootstrap itself on these
checkers; the remaining path is external data or distillation, not a verifier flywheel. If it passes, the
claim stays narrow: a measured first flywheel on exact-checker agentic families, not frontier self-improvement.
