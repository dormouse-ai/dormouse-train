# AGENT-MODEL-PROGRAM — smartest agent on one RTX 5070 Ti 16 GB (v3 650M)

**Goal:** the smartest agent model buildable on one RTX 5070 Ti 16 GB on the v3 engine.
**Status:** design only, 2026-12-18, read-only, no GPU, no code edits.
**Labels:** MEASURED = repo artifact / recomputed here; ESTIMATE = arithmetic from measured constants;
PAPER = cited primary not reproduced; DESIGN = proposal.
## 0. Starting point and one hard caveat

- **North-star engine (v3):** 649,638,543 params, 15L, d1280, H20, kv2, d_ffn 5120, 10 KDA : 5 GQA
  (2:1), vocab 32773, ternary_native + NVFP4 read, trained at seq_len 2048; 8,192 tok/step at
  0.895 s = 9,146 tok/s = 790M tok/day; peak 10.07 GiB [MEASURED `wt-v3/configs/train600m_run.toml:1-41`,
  `ONE-CARD-LAB-PLAN.md:27-28,41]. **4M context** = 10 KDA gist (~3.1 MiB state) + 8,192 exact window
  (20 MiB KV) + HCA/CSA index ladder, not yet trained [DESIGN `LONGCTX-V3-PROGRAM.md:10-26,86-97`].
- **Every existing agentic number is legacy fix3, not v3:** protected `train/runs/sft_posttrain_fix3/ckpt.pt`,
  config 12L d768, d_ffn 3072, seq_len 1024, init fix2, 1024 steps x 4096 tok = 4.19M token-passes
  [MEASURED `train/configs/sft_posttrain_fix3.toml:14-70`]. The harness (`wt-v3/tools/agentic/evaluate.py`)
  is engine-agnostic. Re-baseline on the v3 base checkpoint before quoting any absolute agentic rate.
## 1. Target definition: "smartest agent model"

**Suite AGENT-SUITE-v2 (pre-registered, frozen manifest hash before any training; exact checkers only,
no LLM judge, held-out identities disjoint from train by prompt+files+checker):**
| stratum | n | content | verdict |
|---|---:|---|---|
| core50 (frozen) | 50 | existing `data-agentic/tasks/tasks.jsonl` heldout: shell 18, rename 8, create 5, regex 5, csv 4, sort 4, fix_test 4, json 2 | exit 0 |
| shell / tool-use | 60 | access.log 4-line + extras, pipelines, json/csv/text, find/glob/grep, permissions/links | byte compare |
| multi-step + recovery | 80 | 3-5 primitives, 5-15 turns, injected missing-file / wrong-field / failing-test errors, recovery turns | exact checker |
| repo-scale adapters | 40 | 2-10 file repos, failing test -> read/grep/edit/run -> pass | test exit 0 |
| tool-selection | 30 | read vs grep vs glob vs list vs shell vs edit; schema/arg traps; expected optimal tool | tool log + checker |
| long-horizon | 40 | 25 x 50-100 turns, persistent workspace; 15 x multi-session state | exact checker |
| context-4M | 20 | needle-in-long-log/trajectory at 8k-4M, >8k slice reported separately | exact retrieval |

Total 320 held-out tasks (ESTIMATE power: SE ~2.7 pts at p=0.34 vs 6.7 pts at n=50).
**Primary metrics** (report every arm with Wilson 95% CI / paired bootstrap, per stratum, cost/task):
1. **pass@1** greedy T=0, exact checker exit 0 (primary decision metric); **pass@4** T=0.8 unbiased
   estimator (coverage/steerability); **gap** = pass@8 - pass@1 on train and heldout (RL readiness).
2. **Code/shell success:** core50 shell >=8/18, shell stratum >=40%, repo-scale >=30%, fix_test >=50%.
3. **Recovery:** fraction of episodes with first tool error (exit != 0) that still resolve; multi-step
   recovery stratum >=30%.
4. **Tool selection:** valid call+valid schema rate >=99% of assistant turns (current baseline 90.3%
   pre-fix3); repeat-identical-call rate <=5%; optimal-tool agreement >=85% on tool-selection stratum;
   first productive action <=2 calls; wrong-tool/arg diagnostics logged.
5. **Long-horizon:** resolve at 25/50/100-step caps and steps-to-solve distribution; 50-step >=25%,
   100-step >=40%.
6. **4M context:** >=18/20 at 2k..128k; >=18/20 + >8k slice >=14/20 at 256k; >=16/20 + >8k slice
   >=14/20 at 512k, 1M, 2M, 4M; BPB <=+0.02 per stage, inference state+window <=2.0 GB [DESIGN,
   `LONGCTX-V3-PROGRAM.md:132-143`].
7. **External validity:** Terminal-Bench 4.1 official Harbor, 66 tasks, unhandicapped, >0% resolved
   once M2 passes [MEASURED today 0/21, 512-token/6 tok/s confounded `NUMBERS.md:129-140`].
8. **Cost:** <=$0.10/task on core50 [NUMBERS gate `NUMBERS.md:231`].
**Ladder (what "smartest" earns the name):**
- **M1 unlock:** core50 pass@1 >=40% (>=20/50), shell >=8/18, train RL-1 (pass@1>=20%, gap>=10 pts).
- **M2 agentic:** AGENT-SUITE-v2 pass@1 >=50%, pass@4 >=70%, shell >=40%, recovery >=30%, tool
  valid >=99% / optimal >=85%, 50-step >=25%, TB4.1 >0.
- **M3 frontier-slice:** pass@1 >=60%, 100-step >=40%, 1M >=16/20, 4M >=16/20.
## 2. Blocker diagnosis (numbers, recomputed from artifacts)
**Baseline fix3, heldout core50, greedy T=0, max_steps=8, max_new=192 [MEASURED
`runs/sft_posttrain_fix3/rlvr_step0/fix3_step0_p1_t0.jsonl`, `RESEARCH50-rlvr-recipe.md:262-319`]:**
17/50 = **34.0%** (SE 6.7 pts; Wilson 95% 22.4-47.9%). Per family: csv 4/4, rename 7/8, create 2/5,
regex 2/5, json 1/2, sort 1/4, fix_test 0/4, **shell 0/18**. Old pre-fix3 checkpoint: pass@1 = pass@8
= 6% (3/50), pass@64 = 8.3% (24/288) [MEASURED `POST-TRAIN-EVIDENCE.md:24-25`].
**Why pass@8 - pass@1 = 0 pts:** pass@8 run is partial: 21/50 tasks x 8 = 168 episodes, T=0.8 CPU;
10/21 tasks resolved = 47.6% vs greedy 10/21 = 47.6%, resolved sets identical; episode rate 47/168 =
28.0% [MEASURED `fix3_step0_p8_t08_cpu.jsonl`, `RESEARCH50-rlvr-recipe.md:284-311`].
- Per-task distribution is **bimodal**, not sampling-limited: 10 tasks each have 2-7/8 successes and are
  greedy-solved; 11/21 tasks have **0/8**; zero tasks are 1/8-only and unsolved greedily.
- Old checkpoint confirms: 64 attempts behave like 5.6 independent draws; pass@64 = 8.3%
  [MEASURED `PASSK-REFUTED.md`, `POST-TRAIN-EVIDENCE.md:24-29`]. Temperature rephrases, does not
  explore new strategies. No mixed groups => GRPO advantage identically 0 [PAPER DeepSeekMath Eq. 3].
- Caveat: remaining 29/50 heldout pass@8 unmeasured; CPU vs GPU numerics differ (json-020 resolved GPU,
  failed CPU) [MEASURED `RESEARCH50-rlvr-recipe.md:284-297`].
**Why shell 0/18 (classification from `fix3_step0_p1_t0.jsonl` `turns`, all 18 heldout episodes):**
| failure mode | /18 | evidence |
|---|---:|---|
| repeat-loop guard (`MAX_IDENTICAL_CALLS=3`) on identical call | 14 | repeated `read` same path; `evaluate.py:394` |
| never read actual task input file | 16 | `access.log`, `words.txt`, `hex.txt`, `tree/` never opened |
| `read` on hallucinated/nonexistent path | 14 | `settings.json`, `config.json`, `ctxt`, `nitable.txt`, `nдания.txt` |
| memorized json snippet on shell prompt | 2 | `cat config.json` + `data['features']=...` on tree/access.log tasks |
| read `data.csv` then wrote wrong content | 2 | literal filename `role="report.txt"`; malformed `"content":"xxd"` to budget |
| stopped cleanly (end token) | 17 | 1/18 hit token budget (malformed JSON) |
| used `ls` / `glob` / `list` to discover files | 0 | mean 2.39 tool calls; 0 wrote correct output |

Mechanism: prompt grounding + tool selection + zero error recovery; not shell syntax. The model never
learned "inspect the workspace named by the prompt, react to `exit 1`, change plan."

**Why SFT did not teach agency:**
- **Corpus is mostly chat + single-step oracle templates** [MEASURED `train/data-posttrain-fix3/train.bin.json`]:
  1,054,420 tokens / 1,572 docs, 508,500 supervised (48.2%). Sources: agentic-special 253,929 tok / 477
  docs (24.1%); chat 480,205 / 535 (45.5%); oracle sort 63,980 / 160 (6.1%); oracle edit 100,560 / 160
  (9.5%); oracle json-binding 155,746 / 240 (14.8%). Oracle synthetics = 30.4% train tokens, 15.1%
  supervised tokens.
- **Trajectories are short and template-bound:** agentic-special pool = 1,018 Bonsai-clean + 4,320
  "round" trajectories; mean steps 2.40 / 3.06, max 11, 77.9% exactly 3 steps; train task pool is a
  fixed 238 identities over 8 templates (shell train 48) [MEASURED recomputed from
  `data-agentic-special/trajectories/*.jsonl`].
- **Success-only data:** teacher/oracle traces contain only successful calls. No error->recovery, no
  wrong-file->`ls` correction, no loop-break demonstration. Eval failure modes are out-of-distribution.
- **Budget + overfit:** 0.51M supervised tokens; earlier 284k-token clean corpus overfit: train loss
  0.67 vs heldout 1.31 at step 250-276 [MEASURED `SFT-CLEAN-RESULT.md:46-62`]. Full-body SFT taught
  90.3% valid calls and 92% stop but only 6% resolved (3/50, all sort) [MEASURED `SFT-RESULT.md:24-37`]:
  format and agency decouple.
- **Horizon mismatch:** training trajectories <=11 steps, seq_len 1024; eval cap 8 steps / 192 new
  tokens. No long-horizon, recovery, or persistent-state data exists.
- **Eval underpowered:** n=50 SE 6.7 pts; 0/18 shell has 95% upper bound 15.3% (cannot distinguish 0%
  from 15%); json heldout n=2; 30% of pass@8 tasks missing; CPU/GPU mismatch.

## 3. The program

### 3.1 Data (own-oracle / own-rollout; license-clean; provenance per doc)

| corpus | target share | design | verification |
|---|---:|---|---|
| multi-step compositional + recovery | >=50% supervised | 3-5 primitives (inspect, parse, transform, verify), 5-15 turns, injected errors + recovery turns; fresh env x template x value combos; loop-free masked bad steps | executed in sandbox, exact checker exit 0; identity/Minhash disjoint from eval |
| repo-scale adapters | >=25% | 2-10 file repos; AST/procedural bugs; failing test -> grep/read/edit/run -> pass | hidden unit test exit 0, test file read-only |
| shell/tool-use procedural | >=10k identities | access.log + words/csv/json/text pipelines, find/glob/grep, permissions/links, hash/base64; arg-schema traps; optimal-tool labels | exact byte checker; oracle passes 100% |
| oracle single-step primer | <=20% | sort/edit/json-binding, distractors + contrastive leaves | checker-verified; keep as primer only |
| long-horizon | scale phase | 50-100 turn tasks, checkpointable workspace, multi-session recall | exact checker; context-matched seq_len |

- **Trajectory synthesis:** preferred = own-oracle scripted solver that issues real tool calls in the
  sandbox and keeps only checker exit 0 (CPU ~9.4 docs/s render+execute+check ~0.3-1.8 effective
  unique docs/s after dedup [MEASURED `RESEARCH50-sft-oracle.md:405-415`]); second = self-rollout
  rejection sampling when support exists; optional licensed local teacher only with provenance.
  **No Claude/DeepSeek/Nemotron traces without a training-use license** [`TOP3B.md:115-125`].
- **Verifier-filtered + failure data:** exact exit-0 acceptance only (no learned judge: biased verifier
  1% vs 71% [PAPER arXiv:2612.10167]); store failed trajectories with bad steps masked (SRFT +3.7 vs
  +2.4 [PAPER arXiv:2605.10674]); add recovery pairs. Deep-search-only failures do not transfer
  [PAPER arXiv:2609.35793]: only keep failures recovered by first samples.
- **Hygiene:** <=2 epochs unique pool, cross-source dedup, zero absolute paths, held-out identity
  manifest frozen and collision-checked before every build (fix2/fix3 pattern).

### 3.2 Training stages (RL last and gated)

- **S1 primer on v3 base:** format + one-step binding; full-body or last-block+norm, lr 1e-5 cosine,
  <=2 epochs, replay 0.25, base-forgetting abort >+2% every 50 steps [recipe `POST-TRAIN-EVIDENCE.md:59-73`];
  200-step in-band smoke first. Gate: valid calls >=99%, stop >=95%, base BPB delta <=+0.02.
- **S2 compositional SFT arms (token-matched, base-matched):** A = fix3-replica; B = compositional
  (A 20% + B 50% + D 5% + replay); C = B + repo-scale 25%; D = B success-only. Pilot 2M supervised
  tokens/arm; scale winner to >=10M supervised tokens; 25-turn cap; greedy primary
  [`RESEARCH50-sft-oracle.md:336-384`]. Falsification pre-registered there.
- **S3 rejection sampling / expert iteration:** only on tasks with non-zero support; sample k=8-16 at
  T=0.8 on train identities, keep exact checker pass, add recovery-masked failures, retrain; 2-3 rounds;
  stop if accept <5% or gains only on train identities.
- **S4 VWC off-policy flywheel if zero-gap persists** [F02 `FUND-self-improvement-verifier.md:97-190`]:
  decompose exact checker into atomic checks, build exact weaker scopes whose pass@1 is in [0.2,0.8],
  collect checker-verified scoped successes, widen/fade until >=50% full-scope tokens; full V_x always
  the only full verdict. Hard cap 50 GPU-h.
- **S5 RL (only after RL-1):** entry train-split pass@1 >=20% **and** pass@8 - pass@1 >=10 pts and
  >=~25% mixed groups; then 200-step DAPO/GRPO pilot, graded per-family reward, format gate, dynamic
  sampling, turn-level process signals from exit code/stderr (process reward +10 pts over outcome at
  0.5B [PAPER arXiv:2607.02869]); kill unless it beats SFT and does not reduce pass@64.
- **S6 context + long-horizon:** context ladder 2k->8k->...->4M: 500M base 13.5 GPU-h + 552M ladder
  tokens 16.6 GPU-h [MEASURED rates `LONGCTX-V3-PROGRAM.md:79-97`]; train 50-100-step trajectories at
  matched seq_len after C1/C2; claim 4M only after C4.
- **FUND map:** F02 (VWC) and F03 (VTRS) are the two mechanisms integrated now; F12 (VARC repair) is a
  candidate swap for S4; F04 (SFS neurosymbolic) is a later discrete-synthesis domain, not the agent
  path; F07 (loops/adaptive compute) is measured negative and gets no slot.

### 3.3 Harness

- **Keep the contract:** `protocol.py` tools {shell, read, write, edit, glob, grep, list}; one literal
  `<tool_call>{...}</tool_call>`; tool result becomes a user turn `Tool result (exit N):`; exact
  checkers; bwrap sandbox (allowlisted env, private home, workspace only; report `sandboxed=False` if
  bwrap absent) [`wt-v3/tools/agentic/protocol.py:60-127`, `sandbox.py:34-119`].
- **Fix for agency:** task-defined max_steps (25-100) instead of global 8; max_new large enough for
  multi-line commands; schema validation returns a teaching error turn; on repeated identical call
  return a hint and require a different action (train recovery on it); distinguish read-only
  exploration from no-progress; make `--stop-on-success` real in scoring (currently a no-op); keep
  episode state resumable/idempotent; fresh context per search candidate; persistent controller state
  (taboo set, bandit, archive hashes) without replaying failed traces.
- **Counters must fire:** valid calls, parse fails, tool choice, first productive step, repeat calls,
  recovery-after-error, unique failure signature, tokens, checker exit; zero on an enabled mechanism
  voids the run (repo counter convention).
- **Evaluation:** manifest hash frozen; greedy T=0 primary, T=0.8 pass@4/8 secondary; same device for
  paired runs; Wilson CI + paired McNemar; per-stratum and cost/task; no judge; TB4.1 official
  unhandicapped only after M2; never quote format rates as agent gates.

## 4. Staged plan, GPU-hour estimates, pre-registered gates / kill

Card constants: train 9,146 tok/s = 790M tok/day; decode 650M ESTIMATE 2-5k tok/s aggregate (anchor 3k)
[MEASURED/ESTIMATE `FUND-self-improvement-verifier.md:23-45`].

| stage | work | GPU-h ESTIMATE | PASS gate | KILL |
|---|---|---:|---|---|
| S0 now (CPU) | fix metrics/harness/schema; build AGENT-SUITE-v2 + shell corpus + checkers; decompose checkers; freeze manifest | 0 | >=300 heldout, >=6 strata, 0 overlap; oracle 100%, untouched reject 100% | any stratum without exact checker is excluded from verdict |
| S0b | re-baseline v3 650M base on core50 + v2 subset | 3-6 | recorded pass@1/4, valid call, per-tool table | never inherit legacy 34% |
| S1 | v3 primer SFT (200-step smoke + run) | 1-2 | valid >=99%, stop >=95%, BPB <=+0.02, pass@1 no worse | BPB >+0.02 or valid <95% |
| S2 | 4 arms x 2M supervised (then winner x10M); own-oracle data gen CPU | 2-5 train + CPU gen | core50 pass@1 >=20/50 (40%); shell >=8/18; B/C >= A+5 pts | all arms format>=85% but <20/50, or no arm >A+5: composition thesis dead, stop SFT scaling |
| S3 | rejection sampling 2-3 rounds on train (238 tasks x8-16) | 6-12 (cap 12) | train pass@1>=20% AND gap>=10 pts; heldout +8 pts vs S2 | accept <5% or train-only gains |
| S4 | VWC flywheel (2 rounds, scoped success + fade) | <=50 hard cap (4 scope + 30 rounds + 10 reserve) | F02: Gate0 >=100 tasks/>=5 families; GateA >=20% of 0/8 tasks have scope >=1/8 in >=3 families; heldout full +12 pts vs base and +8 vs success-only; train gap >=10; BPB <=+0.02 | Gate0/A fail; lift <+4 or <+3 over control; no transfer/fade; BPB regression |
| S4b | VTRS search A/B (50x64x2 arms) | <=15 (8-15) | pass@64 >= plain BoN +10 pts; unique signatures >=2x; >=2 zero families non-zero | <=+3 pts or diversity not up |
| S5 | RL pilot only after RL-1 (200 steps, graded/turn rewards) | <=15 | beats S3 SFT on heldout with CI excluding 0; pass@64 not down >2 pts | RL-1 not met or pilot fails |
| S6 | context ladder to 4M + 50-100-step agent SFT | ~30-40 (base 13.5 + ladder 16.6 + SFT) | C0-C4 LONGCTX gates; 50-step >=25%, 100-step >=40% | any C gate, BPB >+0.02, memory >14 GiB abort |
| external | TB4.1 official unhandicapped | 2-5 | >0% resolved after M2 | do not claim real-world before this |

Program envelope: **~90-140 GPU-h** total, each stage independently killable; one retry only with new
evidence and a fresh pre-registered config; no gate chasing.

## 5. Quick wins actionable now (CPU only, no GPU)

1. **Shell failure classification (done):** 14/18 loop guard, 16/18 never read the named input, 14/18
   hallucinated paths, 0/18 used `ls`/`glob`/`list`. Add harness repeat-hint + schema error turn,
   draft loop-breaking demonstrations, generate shell/tool-use corpus from `tasks.py` generators.
2. **Eval power:** state SE 6.7 pts at n=50 (Wilson 22.4-47.9%); 0/18 shell 95% upper 15.3% (needs
   ~59 shell tasks for <=5%); ~90 tasks for SE 5 pts; ~97/arm unpaired to detect 20 pts, ~386/arm for
   10 pts; use paired McNemar with the same tasks and report per-family CIs. Do not rule on json n=2.
3. **Finish the 29 missing pass@8 heldout tasks on GPU** with the same device as greedy (ESTIMATE
   1-2 GPU-h with `--cache-prefill`; resolves 21/50 partial and CPU/GPU json-020 discrepancy); score
   the jsonl with `score_passn.py`; fix its `--stop-on-success` no-op.
4. **Fix eval record metrics:** `valid_tool_calls` is `len(calls)`, not parse rate; add assistant_turns,
   parse_fail_turns, schema errors, wrong-tool count, first productive step, recovery count, loop reason.
5. **Run `tasks.py --validate` + `oracle.py`**, then decompose checkers into independent checks for
   VWC Stage 0 (<=2 CPU-h) and report families with exact decomposition.
6. **Build AGENT-SUITE-v2 generators** (shell 60, multi-step/recovery 80, repo-scale 40, tool-selection
   30, long-horizon 40, context-4M 20) and freeze the manifest hash before any arm trains.
7. **Quantify effective-unique retention** of the 4,320 round + 1,018 Bonsai trajectories before
   scaling (only 477 docs reached the fix3 stream): report dedup rate and identity coverage per family.
8. **Align harness horizons** for the new suite (remove global 8-step cap, raise max_new, log per-step
   exit/stderr for later process signal) and pin evaluation device.

## 6. What NOT to do

- **No GRPO/RLVR/STaR/self-generation before RL-1** (train pass@1 >=20% AND pass@8-pass@1 >=10 pts):
  measured gap 0 => zero advantage; old pass@64 8.3%; sparse RLVR trades breadth for depth
  [PAPER arXiv:2612.04560].
- **No more rejection sampling or rollouts on the same 17 solved tasks:** coverage ceiling 50/17 =
  2.94x, volume without information [F02 arithmetic].
- **No learned judge / PRM / majority vote / self-reported DONE acceptance:** exact checkers only;
  biased verifiers are catastrophic [PAPER arXiv:2612.10167].
- **No more format/oracle volume, epochs >2, duplicate templates, or absolute paths:** 90.3% valid
  calls with 6% resolved already measured; format metrics are not agent gates.
- **No long-horizon or 4M claims while seq_len is 1024/2048 and eval cap is 8 steps;** no 4M claim
  before C4 needle gate.
- **No decisions from n=50 deltas <10 pts or 2-3 task families;** no CPU-vs-GPU mixed comparisons;
  no per-arm prompt tuning; freeze the manifest first.
- **No unlicensed Claude/DeepSeek/Nemotron traces;** own-oracle and own-rollout only, provenance per doc.
- **No revival of closed architecture lines** (loops, JEPA, MoE, LSA, MTP) or new toy games without
  their recorded gates; do not conflate fix3 3/3 (N=3, csv/json/sort) or old 0/21 TB with capability.
- **No unsandboxed tools, writable checkers/tests, or network in the task sandbox;** hidden tests never
  enter prompts.

## Sources

Repo MEASURED: `train/runs/sft_posttrain_fix3/rlvr_step0/fix3_step0_p1_t0.jsonl`,
`fix3_step0_p8_t08_cpu.jsonl`, `train/configs/sft_posttrain_fix3.toml`,
`train/data-posttrain-fix3/train.bin.json`, `train/data-agentic/tasks/tasks.jsonl`,
`train/data-agentic-special/trajectories/{bonsai-clean,round}.jsonl`, `wt-v3/tools/agentic/{evaluate,protocol,sandbox,tasks}.py`,
`wt-v3/configs/train600m_run.toml`, `train/research/{RESEARCH50-rlvr-recipe,RESEARCH50-sft-oracle,POST-TRAIN-EVIDENCE,SFT-RESULT,SFT-CLEAN-RESULT,PASSK-REFUTED,NUMBERS,TRAIN-UNDERSTANDING,LONGCTX-V3-PROGRAM,ONE-CARD-LAB-PLAN,FUND-self-improvement-verifier,FUND-inference-search-persistent,FUND-neurosymbolic-induction,FUND-verifiable-environments,FUND-looped-adaptive-compute}.md`.
PAPER: arXiv:2402.03300 (GRPO), 2501.12948 (R1), 2510.13786, 2504.13837, 2612.04560, 2605.10674
(SRFT), 2607.02869 (process reward), 2612.10167 (verifier bias), 2609.35793 (failure transfer),
2610.09835 (output-scoped), 2609.01244 (lr), 2503.14476 (DAPO).
