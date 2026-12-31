# Full-body SFT + oracle-verified formats: why 3/3 synthetic and 0/21 real are both true

Date: 2026-12-13. Docs only. No run launched.
Labels: **MEASURED** (repo file:line), **P** (published primary, fetched
this session, URL in Sources), **DECISION** (binding if adopted),
**BET** (unproven here, kill gate named), **PENDING**.
Scope: the fix3-vs-TB gap (`research/NUMBERS.md:28,129-140`), the
50-heldout gate (`research/NUMBERS.md:231`, `research/TOP3B.md:295`),
and what SFT data composition does at real-benchmark scale.

## 0. Verdict and bold thesis

**The 3/3 and the 0/21 do not contradict each other. They measure
different checkpoints, different task distributions, and different
serving stacks (§1). Together they prove exactly one thing: full-body
SFT on checker-verified oracle data teaches the wire format and
one-step binding. It does not teach agency.**

> **Bold data-mix thesis (BET, §5 gate).** At fixed full-body SFT
> token budget, real-benchmark transfer is bought by *compositional
> diversity of identities* — distinct environments × skill
> combinations × templates, multi-step episodes with injected errors
> and recovery — and not by oracle token count, trajectory success
> filtering, difficulty, or epochs. Concretely: an SFT mix that is
> ≥50% multi-step compositional tasks (3-5 primitives, 10-40 turns,
> error-plus-recovery) plus ≥25% repo-scale adapter tasks (real
> codebases, SWE-smith-style procedural/PR-mirror bugs), with oracle
> single-step formats cut to ≤20% as a primer, will beat a
> fix3-replica mix by ≥15 pts on the 50 held-out identities and score
> >0 on unhandicapped Terminal-Bench 4.1, at the same supervised-token
> budget. If it does not, the thesis is dead at our scale (§5.4).

This is the Nemotron-Terminal and SWE-smith lesson at our size
(**P**, §2): their gains come from identity/scale/repo diversity and
from *not* filtering to success-only, while single-template oracle
data buys format only. Our own rejection-sampling measurement says
the same thing from below: at pass@1 = pass@8 = 6%, there is almost
nothing successful to filter *for* (`research/SFT-RESULT.md:52-62`).

License constraint carried from `research/TOP3B.md:115-125`: SWE-smith
trajectories are Claude-generated and Nemotron-Terminal trajectories
are DeepSeek-V3.2-generated (**P**, §2). Neither teacher's traces may
enter our mix without a training-use license on file. Our equivalent
must be own-oracle / own-rollout data with exact checkers. That is
slower, and §6 prices it; it is not optional.

## 1. Postmortem: 3/3 synthetic vs 0/21 real, disentangled

Four confounds stack. Any one of them alone could produce the gap;
together the gap is overdetermined, and the honest reading is
narrower than either headline.

| # | confound | fix3 synthetic 3/3 | TB real 0/21 | source |
|---|---|---|---|---|
| 1 | **Checkpoint differs** | `runs/sft_posttrain_fix3/ckpt.pt` (fix2 continuation) | `runs/sft_agent/ckpt.pt` (Stage-1 format SFT, step 187) — fix3 was never run on TB | `research/TB41-RESULT.md:11`; `train/configs/sft_posttrain_fix3.toml:67` |
| 2 | **Task distribution differs** | 3 held-out cells: csv/json/sort, 8-step cap, temp 0 | 66-task official harness, 21 run (disk), 40 steps / 900 s, Docker envs, install/explore/debug | `research/NUMBERS.md:132-135`; `research/TB41-RESULT.md:12-26` |
| 3 | **Serving stack handicapped** | local episode harness, full window | 512-token window, ~6 tok/s shared GPU — cannot hold a repo listing in context, let alone explore | `research/TB41-RESULT.md:43-45`; `research/NUMBERS.md:129-131` |
| 4 | **Train/eval horizon differs** | trained `seq_len=1024`, episodes ≤8 steps | trained episodes are 4-step-capped in the gate harness; TB allows 40 steps | `train/configs/sft_posttrain_fix3.toml:22`; `research/SFT-RESULT.md:24` |

What each number actually proves:

- **fix3 3/3 (MEASURED, narrow).** Full-body (`trainable="all"`,
  `train/configs/sft_posttrain_fix3.toml:68`) + replay 0.25 (`:52`) on
  1,054,420 train tokens / 1,572 docs, of which oracle synthetics are
  320,286 tok = 30.38% of train tokens and 76,851/508,500 = 15.11% of
  supervised tokens (`research/TRAIN-UNDERSTANDING.md:127,133-135`).
  The added slice is 240 contrastive json-binding docs (40 skeletons
  × 6 prompted targets, distractors in 130/240 docs, checker-passed,
  0 held-out collisions; `research/TRAIN-UNDERSTANDING.md:24-30,130`).
  Held-out is byte-identical to fix2 (`configs/sft_posttrain_fix3.toml:6-9`)
  and the eval is 3 cells at N=3 (`research/NUMBERS.md:132-135`).
  The frozen-slice predecessor (17.7M/193M trainable) could not learn
  the format at all (`research/STACK.md:40`; `research/NEXT-MODEL-ARCH-v2.md:34`).
  **Proved: wire format + prompted-leaf binding in one step.**
- **sft_agent Stage-1 (MEASURED, the real agency test).** Corpus:
  255,411 tokens / 450 docs, 766K SFT tokens over 3 epochs
  (`research/SFT-RESULT.md:8-12`). Held-out gate (50 tasks, 4-step):
  valid tool-call **130/144 turns = 90.3%**, stop-token 92%, but
  resolved **3/50 = 6.0%** — sort 3/4, every other family 0/46
  (`research/SFT-RESULT.md:26-33`). Rejection sampling on 238 train
  tasks: 11/220 tasks (5.0%) yielded any success, **all sort**
  (11/22); 0/198 non-sort (`research/SFT-RESULT.md:43-48`).
  pass@8 = pass@64 = 3/50 (`research/SFT-RESULT.md:52-62`). Failure
  mode is behavioural, not syntactic: the model emits the memorised
  sort command on a rename prompt and repeats it after the tool
  reports the file does not exist (`research/SFT-RESULT.md:75-98`).
  **Proved: format ≥90% coexists with resolved = 6%. Format is not
  agency, and syntax gates must never be quoted as agent gates.**
- **Data defects in that corpus (MEASURED).** 81/450 docs carry the
  teacher's absolute workspace paths; rename has 2 docs (both
  absolute-path) vs json 91 / sort 75 / shell 34
  (`research/SFT-RESULT.md:14-17`). Own verdict: "the next lever is
  the corpus, not more SFT" (`research/SFT-RESULT.md:100-103`).
- **TB 0/21 (MEASURED, handicapped).** Official Harbor 0.28 harness,
  OpenCode agent, 40 steps / 900 s, 21 of 66 tasks (disk-full image
  failures, named tasks skipped), **0 solved**; 15/21 reward 0.0 with
  no exception — "the model simply did not solve it"
  (`research/TB41-RESULT.md:28-45`). The 512-token / 6 tok/s handicap
  means this measures stack insufficiency, not a model ceiling —
  but the number stands as run (`research/TB41-RESULT.md:41-45`).

Postmortem conclusion: fix3's recipe is a *format primer* that works
(full-body was the binding constraint, not data volume — 1.05M tokens
sufficed for syntax). Nothing in either run trains or tests
error-recovery, multi-step exploration, or repo-scale work. The
50-heldout set already exists to test exactly that
(`data-agentic-special/heldout.bin.json:27,40`: 50 identities, 0
overlap; 288 tasks = 238 train / 50 heldout, 8 families,
`research/BEST-DATA.md:80-83`) and has never been run as a headline
(`research/NUMBERS.md:136-140`).

## 2. Primaries: how agent SFT composition scales to real benchmarks

### 2.1 SWE-smith (Yang et al., arXiv:2504.21798) — P

Pipeline: synthesize bugs in real Python repos (128 repos), validate
by execution (candidate must break ≥1 passing test), generate issue
text, roll expert (Claude 3.7) trajectories, rejection-sampling SFT
on resolved trajectories only. 50,137 instances, 295 GB envs
(shared per-repo image) vs 50-150 TB for SWE-bench-style collection.

Load-bearing numbers (**P**, fetched HTML §2-4):

- Final SFT set: **5,016 trajectories** from 8,686 attempted tasks
  (36% expert resolve rate over 17,906 attempts), capped at **≤3
  trajectories per task** — repeatedly-solved ("easy") trajectories
  degrade the student (Pan et al. effect, confirmed).
- Student: Qwen2.5-Coder-**7B → 15.2%** SWE-bench Verified pass@1
  (2k traj); **32B → 40.2%** (5k traj). At equal 500 trajectories:
  28.2% Verified, +8.2 pts over SWE-gym at the same set size.
  Performance rises with trajectory count (their Fig. 1).
- Bug-type ablation (7B, 507 traj each): **PR Mirror 9.2%** ≥ LM
  Rewrite 8.8% ≈ Procedural AST 8.6% ≫ **LM Modify 5.7%**. Cheap
  procedural bugs are competitive; LM-invented small edits are the
  weak slice. Yields/cost: Procedural 15,641 inst @ 0.00¢, LM Modify
  17,887 @ 0.38¢, LM Rewrite 4,173 @ 3.93¢, PR Mirror 2,344 @ 5.53¢.
- Issue-text ablation (259 traj): LM-generated 7.7% ≈ original issue
  7.8% > F2P-test-leaked 7.3% > fixed template 6.4%. Fixed templates
  cut unique actions 31% (379 vs 550). Leaking the test makes the
  student skip reproduction (379 → 127 of 500 runs attempt it, -66%).
- **Difficulty does not predict training value:** student pass@1 for
  difficulty-score 2/4/6/8 sets = 12.4 / 10.8 / 13.6 / 12.2% (no
  monotone trend), even though expert resolve rates span 58.6% →
  17.0%. Do not build a hard-only curriculum.
- **Repo diversity scales logarithmically** (700 traj from 4/25/50/100
  repos); single-repo specialisation boosts the target repo (+7.6
  pts single-stage) with minor general loss.
- Dominant student failure: repetitive actions (>25% of trajectories
  have a ≥10-repeat run vs <4% for the expert; length-10 repeat ⇒
  89% failure) and localisation stalls (53% of failures hit step/cost
  limits). This is the same failure our sft_agent shows (§1).

### 2.2 Nemotron-Terminal (Pi et al., NVIDIA, arXiv:2602.21193) — P

The only primary that trains *for Terminal-Bench itself* (TB 2.0,
89 tasks, Terminus-2 harness, 14-gram decontamination vs test).
Teacher: DeepSeek-V3.2. Base: Qwen3 8B/14B/32B (**pretrained**, not
instruct — relevant: full SFT from base is their regime too).

Data streams and TB2.0 results @8B (**P**, §5.2-5.3):

| stream | samples | TB2.0 |
|---|---:|---:|
| Adapter: Math (Nemotron-Cascade prompts wrapped as terminal) | 162,692 | 5.39 ±1.65 |
| Adapter: Code | 31,960 | 6.29 ±1.65 |
| Adapter: SWE | 31,661 | 7.02 ±2.13 |
| **Adapters combined** | 226,313 | **9.66 ±2.11** |
| Synthetic seed-based (adapted problems) | 124,366 | 6.18 ±1.91 |
| Synthetic skill-based (3-5 primitives/task, 9 domains) | 139,841 | **12.4 ±2.38** |
| Synthetic combined | 264,207 | 12.4 ±2.29 |
| **Full mix (main result)** | — | **13.0 ±2.2** (from 2.47 base) |

14B: 4.0 → 20.2. 32B: 3.4 → 27.4 (beats Qwen3-Coder-480B's 23.9).
Category unlocks from ~0: Data Querying 0→60, Model Training 0→50,
Data Processing 0→50, Debugging 0→33 (32B) — skills absent in the
base at every size, installed by data (§5.2, their Table 4).

Ablations that bear directly on our decisions (**P**):

- **Filtering (the anti-fix3-replica result).** On synthetic tasks:
  **no-filter 12.4% ≫ complete-only 6.74% ≫ success-only 5.06%**.
  Strict filtering discards >half the data; retaining unsuccessful
  trajectories exposes the model to error states and recovery
  (§5.4). On adapters (no tests available): no-filter 9.66% ≥
  complete-only 8.09%. *Caveat for us:* their failures come from a
  strong teacher mid-trajectory; our failures (§1) are degenerate
  repeats. §3/§5 therefore retain failure→recovery segments and
  mask repeated-action loops, rather than importing raw failures.
- **Mixing beats curriculum.** Single-stage mixed (adapters +
  synthetic) **13.03 ±2.16** vs two-stage curriculum (adapters then
  synthetic) 10.39 ±1.71 (§5.6). Do not sequence streams; mix them.
- **Long context does not help here.** SFT @32k seq, eval 40,960:
  13.0. SFT @65k: 10.3; YaRN eval-side: 11.9 (§5.5). Long-tail
  trajectories are noise. Match train window to the bulk of episode
  lengths; do not train at 512 (our handicap) or chase 65k.
- **Scaling is monotone in data %** (0/1/2/5/10/100% of synthetic,
  both 8B and 14B; larger base gains more per doubling) (§5.7).
  Their recipe at 8B: lr 2e-5, 2 epochs, seq 32,768, batch 128 (§5.1)
  — an 8B-class assumption we must not copy unscaled (§4).
- Task generation: seed-based conversion (reference solution used
  only to derive test expectations, never exposed) + skill taxonomy
  (algorithmic/systems/data/math/testing/web-security primitives,
  3-5 composed per task, novelty-prompted, 9 fixed Docker images,
  solution-leakage banned in prompts) (§4.2). This is the template
  for §3's compositional arm — with own-oracle generation instead of
  an LLM task author where a checker is possible.

### 2.3 LLaMA Factory lessons + packing/mixing (P)

"Llama Factory" is a framework paper (Zheng et al., arXiv:2403.13372),
not an empirical lessons study; its load-bearing defaults are:
completion-only loss by default (loss on completions, prompts
masked), chat-template rendering per model, optional sequence
packing. The empirical packing/mixing literature around it:

- **Packing + loss masking is the SFT default that wins**
  (LIONs, EMNLP 2024): packing with masking ≥ padding+masking at
  both 10k and 1.6M scales; unmasked packing overfits templates.
  Our assistant-mask already implements the masking half
  (59.63% supervised mass measured, `research/SFT-RESULT.md:10-12`) —
  keep it per-turn, and pack *whole episodes* greedily (do not split
  a trajectory across packed sequences; multi-turn coherence is the
  signal).
- **Packing gains grow with model/dataset size; single-turn-only
  packing harms few-shot transfer** (Packing Analysis, ACL Findings
  2025): greedy > random packing on IFEval etc.; packing-only-
  single-turn data dropped MATH few-shot sharply until multi-turn
  data was restored (1/40 → 1/20 of the mix sufficed). Directly
  relevant: our fix3 corpus is near-single-turn oracle; packing it
  harder will not create multi-turn competence. The multi-turn
  fraction is a *data* requirement, not a formatting one.
- **Optimal SFT mix weights are scale-dependent** (Data Mixing
  Optimization, arXiv:2508.11953): grid-searched optima at 5M / 20M /
  200M token budgets move; fitted-weight models land within 0.66%
  per-domain PPL of grid optimum. Consequence: fix3's mix (1M tokens,
  191M base) licenses no claim about the mix at 5M-50M supervised
  tokens on a 600M-3B base. Re-derive the mix at each scale point
  with the §5 arms, do not extrapolate percentages.

### 2.4 Cross-primary synthesis

| lever | evidence | our current state |
|---|---|---|
| distinct task identities / repos | SWE-smith log-in-repos; Nemotron % scaling monotone | 238 train identities — 1-2 orders short (§1) |
| trajectory count at fixed teacher | SWE-smith 500→5k traj: 28.2%→40.2% @32B | 320 oracle docs + 477 teacher docs |
| bug/task source quality | PR-mirror/procedural ≫ LM-invented edits | oracle templates only (procedural-like ✓) |
| issue/prompt diversity | fixed templates -31% unique actions | 5 sort templates, 1 edit skeleton (TRAIN-UNDERSTANDING:242) |
| difficulty selection | uncorrelated with student outcome | n/a (no difficulty axis) |
| success-only filtering | harmful at scale (Nemotron 5.06 vs 12.4) | RS fold refused at 5% — correctly (§1) |
| mixing vs curriculum | mixed > staged (13.03 vs 10.39) | single corpus ✓ |
| full-body vs frozen slice | (internal, §1) frozen cannot learn format | fix3 = all ✓ keep |

## 3. The scaling recipe (DECISION mix, BET transfer)

Stage order unchanged from `research/FIRST-MODEL-RECIPE.md:319-345`
(S1 full-body SFT; S2 RLVR skipped until its entry gate). What
changes inside S1 is composition. Supervised-token mix for the next
SFT run (DECISION; percentages are the §5 bet, not measurements):

| slice | share of supervised tok | content | primary justification |
|---|---:|---|---|
| A. Oracle format primer | ≤20% | fix3 families (sort/edit/json-binding/csv), shortened; floor ≥15% only inside the first anneal window | teaches wire format+stop (MEASURED §1); beyond primer it plateaus |
| B. Compositional multi-step | ≥50% | tasks = 3-5 primitives composed (file-io, parse, transform, test-run, error-fix); 10-40 turns; injected errors (missing file, wrong field, failing test) with recovery turns retained; degenerate repeat loops masked out | Nemotron skill-based 12.4 alone; recovery supervision (§2.2) |
| C. Repo-scale adapter | ≥25% | SWE-smith-style: procedural bugs + PR-mirror analogues in real owned codebases; permissive code/math prompts re-rendered as terminal tasks with pytest checkers; solution never in prompt | PR-mirror/procedural ≥ LM edits (§2.1); adapters 9.66 combined (§2.2) |
| D. General chat | ~5% | SmolTalk-class (existing data-chat) to hold assistant register | existing pool; BEST-DATA chat cap |

Hard rules (DECISION, each traced):

1. **Identities first.** Scale unique task identities 238 → 1k → 5k →
   25k before adding epochs. ≤3 trajectories per identity
   (SWE-smith cap); excess rollouts become held-out cells, not repeats.
2. **Environments over templates.** Maximise distinct
   (repo/filesystem-template × prompt-template) cells; hold out
   *cells* (file-type × operation × leaf/template), not documents
   (`research/TRAIN-UNDERSTANDING.md:159,242`). Report
   unseen-template vs seen-template/unseen-value separately;
   >10 pt gap = template-overfit alarm (DECISION threshold there).
3. **No absolute paths, no 2-doc families.** Workspace roots
   randomised and relative; every family ≥5% of B+C or it is dropped
   from claims. Fix the §1 defects by construction (generator
   asserts), not by filtering after the fact.
4. **Retain failure→recovery, mask loops.** Keep trajectories that
   error and then recover (the turn where the tool result is *read*
   and the plan changes is the training signal); drop/mask pure
   repeat sequences (our measured degeneracy, §1). Success-only
   filtering is refused as the default (§2.2) — but raw-failure
   import is also refused (§2.2 caveat); the §5 arm D tests this.
5. **Difficulty mixed, not maximised.** Sample easy/medium/hard
   broadly (SWE-smith §2.1); avoid repeatedly-solved duplicates.
6. **Prompt text varied, tests never leaked.** LM/paraphrase-varied
   instructions; no F2P test or reference solution in the prompt
   (reproduction behaviour -66% when leaked, §2.1).
7. **Dedup by effective-unique count.** MinHash keep rates measured
   locally are 18.9% (sort) / 3.0% (edit) of submitted tokens
   (`research/TRAIN-UNDERSTANDING.md:140-145`) — budget generation
   at 5-30× the target unique count, and cap pretrain-style
   repetition at ≤4 epochs over effective-unique pool
   (`research/TOP3B.md:265-267`).

Prediction attached to this mix (BET): on the §5 held-out cells,
syntax-valid rate saturates ≥85% in all arms (primer effect), but
resolved pass@1 separates: A ≤10% (format plateau, cf. 6% §1),
B ≥30%, B+C ≥35% at matched tokens — i.e. the 20/50 gate (§5) is
passed by the compositional arms only. On unhandicapped TB4.1 expect
>0% but low single digits at ≤600M (SWE-smith 7B = 15.2% Verified
with 2k expert traj; Nemotron 8B = 13.0 TB2.0 — scale is a real
ceiling, §7). TB4.1 ≥10% (= Nanbeige AA level, 0.96 index pts,
`research/AA15.md:145`) is a 3B-body goal, not a 600M expectation.

## 4. Full-body SFT mechanics kept / changed

Kept (MEASURED, fix3 config): `trainable="all"`; base replay 0.25
of tokens (`configs/sft_posttrain_fix3.toml:52`); gate every 50
steps, abort at >base×1.02 held-out loss, never widened
(`research/FIRST-MODEL-RECIPE.md:327-329`); assistant-turn masking
(completion-only loss, §2.3); cosine schedule, warmup 5%.

Changed (DECISION):

- **Context/window:** train and evaluate at the same window, ≥4,096
  tokens for SFT episodes (fix3 trained 1,024; TB serving ran 512 —
  both below any repo-exploration need). Do not chase 32k/65k:
  Nemotron's bulk fits 32k and 65k *hurt* (§2.2); our episodes at
  10-40 turns should fit 4-8k. Measure episode-length distribution
  first (their Appendix A.1 method), then set seq_len.
- **Packing:** greedy-pack whole episodes with per-turn completion
  masking (§2.3); never split a trajectory across pack boundaries.
- **LR:** fix3's 1.5e-6 is a continuation LR on 191M
  (`research/FIRST-MODEL-RECIPE.md:330-334` — width scaling UNKNOWN).
  A 200-step in-band SFT smoke precedes the full run; the 2% gate
  fails safe. Do not import Nemotron's 2e-5 (8B base) unscaled.
- **Epochs:** ≤2 over the unique pool for S1 (repetition is a
  memorisation risk our own data already shows: sort command
  reproduced on rename prompts, §1); spend budget on new identities.

## 5. Decisive experiment: the 50 held-out tasks gate

### 5.1 Arms (token-matched, base-matched, §4 mechanics identical)

| arm | mix | tests |
|---|---|---|
| A. fix3-replica | 100% oracle-format (A-slice scaled), success-only | plateau baseline |
| B. compositional | A 20% + B 50% + D 5% + replay | recovery/composition thesis |
| C. B + repo-scale | B + C 25% (repo bugs + adapters), single-stage mixed | breadth thesis (§2.1-2.2) |
| D. (if budget) B, success-only | B-filtered to resolved-only | filtering ablation (§2.2 caveat) |

Each arm: same promoted base checkpoint, same supervised-token
budget (pilot: 2M supervised tokens ≈ 2× fix3; scale winner to
≥10M), same steps/LR/window/replay from §4. Generation budget is
the real cost (§6); arms differ only in which generated tasks enter.

### 5.2 Held-out construction (pre-registered before any arm trains)

- Primary set: the existing 50 held-out identities
  (`data-agentic-special/heldout.bin.json:27,40`, 0 overlap with 238
  train). Extend with compositional cells: hold out
  (family × template × value-set) combinations whose parts appear in
  training but never together (`research/TRAIN-UNDERSTANDING.md:159`).
  Publish the held-out manifest hash before training; no arm sees it.
- Eval protocol: temp 0, pass@1 primary; 25-turn cap (between fix3's
  8 and TB's 40 — pre-register, do not tune per arm); window =
  training seq_len; dedicated GPU (no 512-token/6 tok/s confound);
  exact checker exit 0 = resolved, no model judge.
- Report per arm: resolved/50, per-family resolved, valid-format %,
  exact-DONE %, repeat-loop %, recovery-after-error %. (Format
  metrics are diagnostics; §1 shows they saturate independently.)

### 5.3 Gates

- **Primary (NUMBERS gate, unchanged): ≥20/50 pass@1 (40%) at
  ≤$0.10/task** (`research/NUMBERS.md:231`; also TOP3B G2,
  `research/TOP3B.md:295`). Wilson 95% (computed this session):
  20/50 → 27.6-53.8%; 3/50 → 2.1-16.2%; 0/50 → 0-7.1%. The gate
  therefore separates from the §1 baseline (6%) by construction.
- **Secondary (external validity):** TB4.1 official Harbor harness,
  **66×1, unhandicapped** (full window, dedicated GPU, disk rotated
  per task), successor checkpoint (not sft_agent). Pass = >0%
  (TOP3B G2 conjunct). TB 9.6% = Nanbeige AA level is *not* the
  gate at this scale (§3 prediction).
- **Arm decision:** arms share the same 50 tasks → paired comparison
  (McNemar on discordant tasks). Conservative unpaired power at
  n=50 (computed): 6%→40% ≈ 0.99; 20%→40% ≈ 0.61. So the *gate*
  (≥20/50) is the decision rule; arm-vs-arm significance at the
  20-vs-40 level is underpowered unpaired and must use the pairing.

### 5.4 Falsification (named in advance)

1. B and C ≤ A + 5 pts on the 50 → composition/breadth thesis dead
   at this scale; oracle format was already sufficient and the TB
   gap is scale/harness, not data composition. Stop §3 scaling.
2. Format ≥85% but resolved <20/50 in every arm → format≠agency
   reconfirmed at scale; next lever is base capability/pretrain
   agent slice, not more SFT data. Do not re-run SFT variants.
3. 50-gate passes but TB4.1 = 0 unhandicapped → synthetic→real
   transfer gap persists; C-arm (repo-scale) becomes the primary
   lever and synthetic-only claims are banned. (AA15 wording:
   ≥20/50 licenses "trajectory" language only, `research/AA15.md:291-299`.)
4. D ≥ B → filtering caveat wins at our scale (weak-teacher regime);
   keep success+recovery-masking, drop raw failures permanently.

RLVR stays out (§4): entry gate is train pass@1 ≥20% and
pass@8-pass@1 ≥10 pts after S1 (`research/FIRST-MODEL-RECIPE.md:339-345`);
measured today 6% / 0 pts (`research/POST-TRAIN-EVIDENCE.md:24-25`).

## 6. Generation economics (MEASURED local rates)

- Oracle render+execute+checker: 9.4 docs/s (sort), 9.2 docs/s
  (edit) single-stream, but MinHash-effective keep 18.9% / 3.0%
  (`research/TRAIN-UNDERSTANDING.md:140-145`) ⇒ effective-unique
  ≈0.3-1.8 docs/s. 5k identities ≈ 1-5 h single-stream generation
  per family — cheap vs training; parallelism is not the bottleneck,
  *identity design* (new envs/templates/checkers) is.
- SWE-smith programme cost for reference: $1,360 total for 50k
  instances (2.32¢ avg/instance; procedural ≈ free)
  (`research/TRAIN-UNDERSTANDING.md`-adjacent primary §2.1 Table 1).
  Our procedural/oracle analogue sits in the free tier *if* bugs are
  generated by AST-style transforms, not by an LLM author.
- Nemotron scale reference: 490k trajectories (226k adapters + 264k
  synthetic) for an 8B model (§2.2). We will not match absolute
  counts at 191-600M; §5 pilots at 2M supervised tokens/arm test
  direction before any 25k-identity commitment.

## 7. Limits and blocked items

- **Scale ceiling is real.** SWE-smith 7B with 2k expert trajectories
  = 15.2% Verified; Nemotron 8B = 13.0% TB2.0 (§2). At 191-600M,
  expect TB4.1 low-single-digits even if §3 works. The AA15-frame
  value of TB4.1 is 0.10 index pts per 1% (10% weight): 10% TB ≈
  +1.0 pt of 15 (`research/AA15.md:145,210-213`). Do not sell TB as
  the AA15 lever; Briefcase/AutomationBench/Non-Hallucination are
  (§4 there). This sheet's gate is a *trajectory* gate.
- **Teacher licensing:** no Claude/DeepSeek/other-lab trajectories
  in any arm without a training-use license (`research/TOP3B.md:115-125`).
  Own-oracle and own-rollout only; record provenance per doc, as
  fix3 manifests already do (checker_passed, heldout_collisions=0).
- **Unverified here:** episode-length distribution for our harness
  (sets seq_len, §4); optimal mix at 600M (scale-dependence, §2.3);
  whether recovery-retention transfers from a strong teacher to
  own-oracle failures (§5 arm D exists precisely for this).
- TB2.0 (Nemotron) ≠ TB4.1 (AA15/NUMBERS): different task sets and
  harnesses. Numbers are cited per-benchmark, never pooled.

## Sources

Primaries fetched this session (**P**):
SWE-smith, arXiv:2504.21798v2 (HTML, §2-4, Tables 1/3/4/5);
Nemotron-Terminal, arXiv:2602.21193v1 (HTML, §4-5, Tables 1-9);
Zheng et al., LLaMA Factory, arXiv:2403.13372 (defaults §dataset);
Packing Analysis, ACL Findings 2025 (arXiv:2407.09105 lineage);
LIONs, EMNLP 2024 (packing+masking); Data Mixing Optimization for
SFT, arXiv:2508.11953 (scale-dependent optima, 5M/20M/200M budgets).

Repo MEASURED: `research/NUMBERS.md:28,129-140,231`;
`research/TB41-RESULT.md:7-45`; `research/SFT-RESULT.md:8-103`;
`train/configs/sft_posttrain_fix3.toml:6-12,22,52,61-68`;
`data-posttrain-fix3/train.bin.json` (via TRAIN-UNDERSTANDING);
`research/TRAIN-UNDERSTANDING.md:24-30,87-91,127-145,159,242`;
`research/AA15.md:145,210-213,291-299`; `research/TOP3B.md:115-125,265-267,295`;
`research/FIRST-MODEL-RECIPE.md:319-345`;
`research/POST-TRAIN-EVIDENCE.md:24-25`;
`data-agentic-special/{train,heldout}.bin.json:27,40`;
`research/BEST-DATA.md:70-83`.
