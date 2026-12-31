# RLVR recipe for <=3B on our verifiable checkers: spec sheet

Date: 2026-12-13. Docs only. No run launched.
Labels: **MEASURED** (repo file:line), **P** (published primary, URL in
Sources), **DECISION** (binding if adopted), **BET** (unproven here, kill
gate named), **PENDING** (no measurement in repo).
Scope: model <=3B total params, ternary, full-body SFT start point
(`trainable="all"`, `configs/sft_posttrain_fix3.toml:68`), 288 exact-checker
agent tasks in 8 families (`data-agentic/tasks/tasks.jsonl`: rename 66,
shell 66, create/csv/fix_test/json/regex/sort 26 each; 238 train / 50
heldout).

## 0. Verdict in one paragraph

GRPO is refused today and the refusal is arithmetic, not taste.
**MEASURED:** pass@8 = pass@1 = 6% on 288 tasks, so 94% of 8-sample groups
contain no success (`research/POST-TRAIN-EVIDENCE.md:24-25`);
`research/TRAIN-UNDERSTANDING.md:87-91` sets RL = 0% in the floor recipe and
the RL-1 gate at `:190`. pass@64 = 8.3% (24/288)
(`research/POST-TRAIN-EVIDENCE.md:24-25`); 8 samples behave like 4.1
independent draws, 64 like 5.6 (`research/PASSK-REFUTED.md:30`). Only the
sort family solves (3/4); the other 7 families are 0/43
(`research/PASSK-REFUTED.md:52-55`). GRPO with a binary reward gets zero
advantage from a dead group: identical rewards give zero gradient (**P**,
DeepSeekMath Eq. 3, arXiv:2402.03300). Running GRPO on the current policy
burns rollouts to learn nothing.

The bold move is not "launch GRPO anyway". It is a two-phase recipe:
**(A)** rejection-sampling SFT + difficulty curriculum until the RL-1 gate
passes on train identities, then **(B)** DAPO-style GRPO with graded
per-family rewards, gated format, and dynamic sampling, killed or kept by
one pre-registered 200-step pilot. Phase A is DeepSeek-R1 stage 3 applied
to us (**P**, arXiv:2501.12948v2 Sec. 2.3.3): sample from the current
checkpoint, keep only checker-passing trajectories, retrain. Our
`tools/agentic/augment.py:3-6` already does exactly this and is SFT-data
filtering, not RL (`research/TRAIN-UNDERSTANDING.md:89-91`).

`research/AA-TOP1.md:193` names the same cheapest decisive test (GRPO
~200 steps + post-export delta) and `research/STACK.md:40,137` requires the
post-ternary-export delta to be measured, not assumed. This sheet prices
both gates before any cluster money.

## 1. Entry gate RL-1 (unchanged, pre-registered)

Carried verbatim from `research/TRAIN-UNDERSTANDING.md:190`. Do not loosen.

| Gate | Threshold | Measured today | Status |
|---|---|---|---|
| Train-split pass@1 (T=0.8, k=8) | >= 20% | 6% (288 tasks, pre-fix3 policy) | FAIL |
| Train-split pass@8 - pass@1 | >= 10 pts | 0 pts (6% = 6%) | FAIL |
| Live groups (mixed success in G=8) | implied >= ~25% of prompts | ~6% of prompts | FAIL |

Re-measurement is mandatory before Phase A is even scoped: the 6% figure
predates fix3, whose checkpoint resolves 3/3 held-out cells at pass@1,
T=0, N=3 (`research/TRAIN-UNDERSTANDING.md:25-26`, csv/json/sort only).
Step 0 of the experiment in Sec. 5 re-measures pass@1/8/64 per family on
the fix3 (or successor) checkpoint, train and heldout splits separate.
If post-fix3 train pass@1 >= 20% with a >= 10 pt pass@8 gap in at least
3 families, Phase A collapses to "fill the curriculum with those
families" and Phase B starts. If not, Phase A runs. Either way the gate
numbers do not move.

Why the gate is the right shape: DAPO dynamic sampling (**P**,
arXiv:2503.14476) filters all-0 / all-1 groups and resamples until the
batch is full of mixed groups. At 6% success that filter discards ~94%
of rollouts and the effective batch collapses; the gradient variance
problem DAPO was built to fix becomes the whole training run. Dynamic
sampling optimizes a learnable prompt distribution; it cannot create one.

## 2. Phase A: rejection-sampling SFT until RL-1 passes

This is the R1 loop (**P**, arXiv:2501.12948): RL checkpoint samples,
correct-only filtering, fresh SFT from base (**P**: R1 restarts SFT from
V3-Base on the 800k mix, not from the RL checkpoint). Adapted down:

| Knob | Value | Source |
|---|---|---|
| Sampler | current SFT checkpoint, T=1.0, k=64 per train prompt | pass@64 curve fit (`research/BEST-OF-N-CEILING.md:12`): each doubling x1.25, so k=64 buys coverage k=8 cannot |
| Filter | exact checker exit 0 only; no judge, no partial credit in the filter | `tools/agentic/augment.py:3-6` (resolved only) |
| Mix | accepted trajectories + oracle synthetics >= 15% of supervised tokens + replay 0.25 | fix3 measured (`research/TRAIN-UNDERSTANDING.md:67`); replay 0.25 (`configs/sft_posttrain_fix3.toml:52`) |
| Init | restart SFT from the pretrain base each round, not from the sampler | **P** R1 pattern (Sec. 2.3.3) |
| Rounds | 2 rounds max, then re-measure RL-1 | DECISION cap; round 3 without gate movement = stop (failure policy) |
| Difficulty curriculum | add oracle-generated easy variants (single file, short output, one step) per family until per-family train pass@1 enters the 20-80% band | DECISION; generators exist (`tools/agentic/oracle.py` pattern, `research/TRAIN-UNDERSTANDING.md:128`) |

Hard truth on Phase A yield: at pass@64 = 8.3%, one k=64 sweep over 238
train prompts yields ~20 solved prompts. That is not a corpus, it is a
pilot. The curriculum row is therefore load-bearing, not decorative:
without easier generated variants the rejection pool stays too small to
train on. Generation+checker throughput is measured at 9.2-9.4 docs/s
single-stream with MinHash-effective keep rates of 18.9% (sort) and 3.0%
(edit) (`research/TRAIN-UNDERSTANDING.md:140-143`). Budget effective-unique
tokens, not submitted tokens.

**BET-A:** two rejection rounds + easy-variant curriculum lift train
pass@1 to >= 20% with pass@8-pass@1 >= 10 pts. Kill: after round 2 the
gate still fails, or heldout pass@1 has not moved. Fallback is more oracle
SFT (the proven lever), not GRPO.

## 3. Phase B: GRPO spec (fires only when RL-1 passes)

### 3.1 Algorithm choices, primary sources

| Choice | This recipe | Primary anchor |
|---|---|---|
| Objective | GRPO, outcome reward, group-normalized advantage `A=(r-mean)/std` | DeepSeekMath (**P**, arXiv:2402.03300 Eq. 3) |
| Loss aggregation | token-level (DAPO), not per-sequence mean | **P** arXiv:2503.14476; TRL `loss_type="dapo"` default (**P**, huggingface.co/docs/trl GRPO Trainer) |
| Group filtering | dynamic sampling: drop all-0/all-1 groups, resample to fill batch (max 10 gen batches) | **P** DAPO; verl `filter_groups` config |
| Clip | asymmetric: eps_low=0.2, eps_high=0.28 (clip-higher) | **P** DAPO (**P**, arXiv:2503.14476) |
| KL beta | 0.001 start; 0.0 if KL stays negligible, 0.04 only if format drifts | R1 0.001, DeepSeekMath 0.04, TRL default 0.0, Tulu-3 RLVR 0.05 (**P** all four; see Sources) |
| Reward model | none. Rule-based only | **P** R1 Sec. 2.2: neural RM easy to exploit at RL scale; checker is exact here |
| Overlong | mask truncated (no-EOS) rollouts out of the loss; never score truncation as wrong-answer | **P** DAPO overlong filtering |

### 3.2 Hyperparameters for <=3B ternary full-body

| Knob | Value | Anchor / reason |
|---|---|---|
| Policy lr | 5e-7 constant (pilot arm A); 1e-6 (arm B, see Sec. 5) | Tulu-3 8B RLVR 3e-7 (**P**, open-instruct tulu3 docs); open-instruct GRPO-fast 5e-7 (**P**); DeepSeekMath 7B 1e-6 (**P**). Ours must sit at the low end: fix3 SFT already runs 1.5e-6 with a +2% base-loss abort because the earlier incident hit 22.547 nats by step 60 (`research/POST-TRAIN-EVIDENCE.md:7-15`) |
| Warmup / schedule | 5% warmup, constant, no cosine | open-instruct GRPO scripts use constant (`--lr_scheduler_type constant`, **P**) |
| G (samples/prompt) | 16 | R1 and open-instruct GRPO-fast (**P**); G=64 (DeepSeekMath) unaffordable at our rollout throughput |
| Prompts/step | 32 unique x 16 = 512 rollouts/step | R1 batch shape (**P**, 32 questions / 512 outputs) |
| Temperature | 1.0 rollout; 0.7 eval-side is R1 stage-2, we use T=0.8 for the RL-1 probe and T=0 for promotion pass@1 | Tulu-3 RLVR T=1.0 (**P**); AA protocol reasoning T=0.6 (`research/AA-TOP1.md:73`) |
| Max completion | 1024 tokens, hard stop; truncated = masked | Agent episodes are short; PASSK audit: 43.8% of steps emit no valid call (`research/PASSK-REFUTED.md:43`) |
| Epochs over rollout | 1 (no reuse) | **P** R1/open-instruct single update per sampling round; reuse invites ratio clipping waste |
| Replay / base guard | base held-out loss every 50 steps, abort at +2%, never widened | `research/TRAIN-UNDERSTANDING.md:246`; gate rows to journal |
| KL estimator | Schulman k3 (`r/log r - 1`), logged every step | **P** DeepSeekMath Eq. 4 |
| Trainable | all (full-body), ternary QAT as in fix3 config | frozen-slice variant measured unable to learn format (`research/STACK.md:40`) |
| Pilot length | 200 optimizer steps per arm | `research/AA-TOP1.md:193`; `research/STACK.md:137` |

Rollout cost estimate: 200 steps x 512 rollouts x ~600 completion tokens
= ~61M generated tokens per arm, plus checker execution per rollout
(timeout 180s/task worst case in the task file; sandbox batching required,
measure before committing). Labelled ESTIMATE: on one RTX 5070 Ti at the
measured 29.10 TFLOP/s training rate (`research/AA-TOP1.md:140`) the
learner side is hours, not days; generation+checker dominates and is
PENDING until benchmarked. Do not quote DeepSeekMath/R1 GPU-hours
(1e5-scale, **P** arXiv:2501.12948v2 App. B.4.4) against this; they answer
a different question.

### 3.3 Format reward: gated, never additive

Open-instruct's documented failure (**P**, allenai.github.io/open-instruct
GRPO page): with an additive format reward, a very long wrong answer that
merely formats correctly receives positive advantage inside its group and
response length on unsolved prompts fluctuates until training destabilizes.
Their fix: verification reward applies only when format passes.

Our form, DECISION:

```
format_ok = 1 iff every assistant turn parses as <tool_call>...</tool_call>
            or terminal DONE, and the episode ends with EOS/DONE
r = accuracy_reward_from_Sec4   if format_ok
r = 0                            otherwise   (masked if truncated)
```

Scale note (**P**, same source): under group normalization absolute reward
scale is irrelevant; only within-group ordering matters. So the graded
rewards in Sec. 4 need correct ordering, not calibrated magnitudes.

## 4. Reward design per task family

All 8 families ship an exact binary checker today (exit code; verified
per-family in `data-agentic/tasks/tasks.jsonl`). Binary is correct for
promotion and wrong for early GRPO: at low pass@1 every group ties at 0.
The graded shapes below add within-group ordering **without** touching
the promotion checker. Promotion always uses the binary checker at T=0.

General caps, DECISION: total reward in [0,1]; accuracy term >= 0.7 of
mass; any shaped component must be computable from the sandbox state
after the episode (files on disk, checker sub-results), never from model
self-report. DONE-without-work scores 0 accuracy (raw-vs-checked gap in
`research/PASSK-REFUTED.md:9-13` is exactly this trap).

| Family (n) | Full credit (1.0) | Graded components (ordering only) | Anti-hack guard |
|---|---|---|---|
| sort (26) | checker exit 0 (exact bytes vs base64 want) | 0.4 valid format + file exists; +0.3 line-multiset matches input (duplicates kept); +0.3 pairwise order-correct fraction | multiset check kills dedup/shortcut outputs |
| csv (26) | checker exit 0 | 0.3 header-excluded row count correct; 0.3 qty sum correct; 0.4 value sum correct (3-line exact format required for any credit) | wrong-format = 0 total, gated |
| shell (66) | checker exit 0 | per-line credit: requests 0.25, errors 0.25, unique 0.2, top-path 0.3; partial lines score their fraction | exact 4-line shape gated |
| create (26) | checker exit 0 (exact bytes, escapes decoded, no trailing newline) | 0.5 file created at right path; 0.5 byte-similarity: longest-common-prefix fraction | similarity is ordering-only; promotion stays exact |
| json (26) | checker exit 0 (deep-equal to want) | 0.2 valid JSON parses; 0.5 prompted leaf correct (the fix3 binding target); 0.3 all other keys unchanged vs initial | unchanged-keys term blocks rewrite-everything hacks; no-op edit (fix2's measured failure) scores <= 0.5 |
| fix_test (26) | checker exit 0 AND verify.py hash unchanged | 0.4 verify.py runs to completion (exit != crash); 0.6 fraction of asserts in verify.py passing (parse assert count, run selectively) | hash term is a gate: modified verify.py = 0 total |
| regex (26) | checker exit 0 on hidden input | 0.3 extract.py exists and runs (exit 0 on hidden input); 0.7 exact-match fraction over hidden-input expected lines | hidden input prevents hardcoding; pattern-string match scores 0 |
| rename (66) | checker exit 0 (check.py passes AND zero old-name residue) | 0.5 check.py passes (imports/asserts green); 0.5 x (1 - residue_files/total_files) | residue term blocks rename-only-in-check.py hacks |

Process credit, held in reserve: **P** evidence favors step-level signal
at small scale (process > outcome by +10 pts at 0.5B, and failure-masking
SRFT +3.7 vs +2.4, both cited in `research/POST-TRAIN-EVIDENCE.md:52-53`).
Our reserve knob, not in the pilot: +0.1 max for "every step emitted a
valid call" (the 43.8% no-valid-call failure, `research/PASSK-REFUTED.md:43`),
subtracted from the components above so the total stays <= 1.0. It enters
only if the pilot shows format-valid but task-dead rollouts dominate;
adding it pre-emptively rewards call-shaped noise.

Ternary-export check is part of reward validity, not an afterthought:
every pilot checkpoint is scored pre-export and post-export on the same
50 heldout identities; a reward gain that the export erases is not a gain
(`research/STACK.md:40,119`).

## 5. Decisive experiment (pre-registered, kills or adopts)

Ordered cheapest-first. Stop at the first FAIL; do not widen anything.

| Step | Action | Pass criterion | On fail |
|---|---|---|---|
| 0 | Re-measure fix3-class checkpoint: pass@1 (T=0), pass@8 and pass@64 (T=0.8/1.0), per family, 238 train + 50 heldout, checker-scored | RL-1 gate (Sec. 1) evaluated on these numbers | Go to Phase A (Sec. 2) |
| 1 | Phase A round 1-2 (rejection SFT + easy curriculum), re-measure | RL-1 passes | Stop RL line; spend on oracle SFT. GRPO stays refused |
| 2 | 200-step GRPO pilot, arm A lr 5e-7 beta 0.001; arm B lr 1e-6 beta 0.0, same prompts/seeds. Promotion scoring on reload weights, pre- and post-ternary-export | Heldout (50) pass@1 improves >= 5 pts vs SFT start in the better arm, 95% CI over 3 seeds excludes 0, no family regresses > 2 pts, base-loss guard never tripped, post-export delta <= 2 pts | GRPO rejected for this policy class; keep rejection-SFT loop as the post-train ceiling and record it |
| 3 | Only if step 2 passes: scale pilot winner to 1000 steps, re-run step 2 criteria at each 250 | monotonic heldout pass@1, pass@64 does not collapse (breadth guard: **P** RLVR from <5% traded pass@64 breadth for depth in 22/30 ckpts, `research/POST-TRAIN-EVIDENCE.md:31-32`) | Cap at best checkpoint; breadth collapse = stop |

Kill criteria are stated before the runs so they cannot be fitted after:
**BET-B:** GRPO at <=3B on these checkers beats equal-compute (rollout
tokens) rejection-SFT by >= 5 pts heldout pass@1. The equal-compute control
is arm C in step 2 if budget allows: same generated tokens spent as
rejection-SFT round instead. Without arm C a GRPO "win" only proves
training helped, which Phase A already guarantees cheaper.

## 6. Failure modes this spec must print every eval

| Failure | Precedent | Printed measurement |
|---|---|---|
| Dead groups dominate batch | 94% at pass@1=6% (**MEASURED**); DAPO filter rate | fraction of groups dropped by dynamic sampling; effective prompts/step |
| Format-only length drift | open-instruct additive-format instability (**P**) | mean completion length on unsolved prompts, per 25 steps |
| Entropy collapse | clip-higher exists because eps caps rare good tokens (**P** DAPO) | policy entropy; clip fraction at eps_high |
| KL drift / base forgetting | 22.547 nats by step 60 incident (`research/POST-TRAIN-EVIDENCE.md:7-15`) | base heldout loss every 50 steps; abort +2% |
| Breadth loss (pass@k narrows) | 22/30 RLVR ckpts lost pass@64 (**P**, `research/POST-TRAIN-EVIDENCE.md:31-32`) | pass@64 on train identities at each eval |
| Shaped-reward gaming | no-op json edit (fix2, **MEASURED**); DONE-without-work 100% raw vs 6% checked (`research/PASSK-REFUTED.md:9-13`) | binary-checker pass@1 reported beside mean shaped reward; divergence = alarm |
| Export erases RL gain | ternary-retention risk (`research/STACK.md:40`) | pre/post-export pass@1 delta on 50 heldout |

## 7. What this recipe deliberately does not do

- Direct GRPO from the current 6% policy. Refused, measured (Sec. 0).
- Neural reward model or LLM judge anywhere in the loop. The checker is
  exact; a learned scorer only adds a hackable surface (**P** R1 Sec. 2.2).
- Majority vote / self-consistency selection. At <=1B it measured worse
  than greedy (`research/BEST-OF-N-CEILING.md:24-28`).
- Multi-epoch rollout reuse, PPO critic, or process-model training in the
  pilot. Each is a separate bet needing its own proto gate.
- Any claim about AA Index movement. No AA eval has ever run on our
  checkpoints (`research/AA-TOP1.md:89-91`); RLVR is the largest lever on
  the 60 tool-use points **P** (`research/AA-TOP1.md:193`) but our Index
  today is NOT MEASURED, and this spec does not change that until step 0
  and a 50-task heldout headline exist.

## Sources (primary first)

- DeepSeekMath / GRPO: arXiv:2402.03300 (Eq. 3-4; lr 1e-6, beta 0.04,
  G=64, 144k prompts, Sec. 4.2). https://arxiv.org/abs/2402.03300
- DeepSeek-R1: arXiv:2501.12948v2 (rule rewards Sec. 2.2; rejection
  sampling + restart SFT Sec. 2.3.3; stage-2 reward hacking App. B.5;
  pass@1 15.6 -> 77.9 R1-Zero). https://arxiv.org/abs/2501.12948
- DAPO: arXiv:2503.14476 / NeurIPS 2025 proceedings (dynamic sampling,
  clip-higher 0.28, token-level loss, overlong shaping).
- TRL GRPO Trainer docs: loss_type dapo default, beta 0.0 default,
  num_generations 8 default. https://huggingface.co/docs/trl/grpo_trainer
- open-instruct GRPO docs + Tulu-3 reproduction scripts (lr 3e-7,
  beta 0.05, T=1.0; gated format-reward failure note).
  https://allenai.github.io/open-instruct/algorithms/grpo
- Repo anchors: TRAIN-UNDERSTANDING.md:87-91,190,246;
  POST-TRAIN-EVIDENCE.md:24-34; PASSK-REFUTED.md:9-13,30,43,52-55;
  AA-TOP1.md:89-91,193; STACK.md:40,119,137; BEST-OF-N-CEILING.md:12,24-28.

## step0 remeasure

Date: 2026-12-13. Eval-only, no training, no code edits. Checkpoint
`runs/sft_posttrain_fix3/ckpt.pt` (1.1G), config
`configs/sft_posttrain_fix3.toml`, harness `tools/agentic/evaluate.py`
(exact checker, no judge), split=heldout (N=50), seed 1234,
max_steps=8 / max_new=192 (harness defaults, as in the checkpoint's own
`fix3_at1` eval). Heldout N per family: shell 18, rename 8, create 5,
regex 5, csv 4, sort 4, fix_test 4, json 2.

Prior baseline for comparison: pass@1 = pass@8 = 6% (3/50) measured
pre-fix3 on the sft_agent checkpoint at max_steps=4
(`research/POST-TRAIN-EVIDENCE.md:24-25`, `research/PASSK-REFUTED.md`
table rows 1-2; protocol differs in max_steps, noted).

### pass@1 greedy (T=0, GPU0 RTX 5070 Ti, 50/50 tasks, wall 1562s + ~36s load)

Overall 17/50 = 34.0%. Per family (resolved/N): csv 4/4, rename 7/8,
create 2/5, regex 2/5, json 1/2, sort 1/4, fix_test 0/4, shell 0/18.
Artifact: `runs/sft_posttrain_fix3/rlvr_step0/fix3_step0_p1_t0.jsonl`
(+ `.json` meta, log `p1_t0.log`).

### pass@8 sampled (T=0.8, k=8) — PARTIAL, CPU, 60-min cap hit

GPU was not free under the <2 GiB-others rule after a 10-min poll
(GPU0: vision_smoke job 8 GiB; GPU1: 4000-step train 4.5 GiB), so the
pre-registered fallback ran: CPU (`--device cpu --cache-prefill`),
family round-robin rounds of 8 samples/task, killed at the 62-min
shell timeout during round 3. Completed before the cap: 21/50 tasks
(168 episodes, every completed task has all 8 samples; the harness
`--stop-on-success` flag is a no-op in the current code, so no task
was truncated early). CPU wall to cap: 3721s. Probe evidence:
`--cache-prefill` on GPU gave identical steps/tokens/resolved at
2.5x speed vs default (`rlvr_step0/probes/`); CPU numerics differ
from GPU (probe json-020 resolved on GPU, failed on CPU), so this
pass@8 is not device-identical to the greedy run.

Complete-task pass@8 (resolved-any / completed): create 1/3, csv 3/3,
fix_test 0/2, json 1/2, regex 1/2, rename 3/3, shell 0/3, sort 1/3.
Overall 10/21 = 47.6%. Sampled-episode rate 47/168 = 28.0%.
Artifact: `runs/sft_posttrain_fix3/rlvr_step0/fix3_step0_p8_t08_cpu.jsonl`
(round metas overwritten per invocation; score the jsonl:
`tools/agentic/score_passn.py` on that file reproduces the table).

### Gap and RL-1 gate verdict

Paired subset (the same 21 tasks): greedy pass@1 = 10/21 = 47.6%,
pass@8 = 10/21 = 47.6%, and the resolved task sets are identical.
Gap pass@8 - pass@1 = 0 pts on the paired subset. Full-heldout
pass@8 was not measured (CPU cap; remaining 29 tasks not run).

Gate context (pass@1 >= 20% AND gap >= 10 pts): pass@1 criterion met
on heldout greedy (34.0%, full N=50, GPU); gap criterion NOT met
(0 pts paired). RL-1 as pre-registered here is train-split T=0.8,
which this heldout-only re-measure does not evaluate. Verdict: gate
not passed on this evidence; do not start Phase B. Remaining work to
close step 0: GPU pass@8 on the other 29 heldout tasks (resume into
the same jsonl) and the train-split RL-1 probe per Sec. 1.
