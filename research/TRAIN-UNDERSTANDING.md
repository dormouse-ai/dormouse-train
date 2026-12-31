# Train understanding, not rote memorization: falsifiable recipe for the next model

Date: 2026-12-12. Docs only. No training run is launched or recommended here.
Tags: **MEASURED** (cited file:line or journal/manifest), **DECISION**
(judgment made here, binding if adopted), **BET** (unproven at our scale,
with a named kill gate), **PENDING** (no measurement exists in this repo).

## 0. Premise, restated so it can fail

Owner premise: principle/causal-transition training needs fewer examples,
generalizes compositionally, and reaches the same capability with less
compute than pure next-token memorization.

What this repo has actually measured, before any recipe:

- **MEASURED (negative):** every latent-transition objective tried so far
  failed its gate at our scale. Bolt-on JEPA at weight 1.0 lost to control
  on held-out loss (1.3207 vs 1.2898, `research/JEPA-INTEGRATION.md:100-104`,
  verdict `:256-260`). Faithful StepJEPA failed depth-6 (0.057 vs required
  >=0.70, `research/JEPA-FAITHFUL.md:106-107`), its chunked v2 failed both
  gates (`:281-285`), and v4 with rollout-depth curriculum still failed
  (`:501-518`, "stop the JEPA line"). Latent-token replacement fails
  reconstruction (10.6% top-1 vs 30% gate, `research/LATENT-COMPRESS.md:111-114`).
- **MEASURED (positive, narrow):** checker-verified oracle practice in SFT
  works. `runs/sft_posttrain_fix3/fix3_at1.json` resolves 3/3 held-out cells
  (csv/json/sort, split=heldout, samples=1, T=0); the corpus is
  full-body (`trainable = "all"`, `configs/sft_posttrain_fix3.toml:68`,
  replay 0.25 `:52`) with oracle synthetics checker-verified in workspace
  and 0 held-out collisions (`data-posttrain-fix3/train.bin.json`,
  `synthetic.checker_passed=240` for the json-binding family).
- **MEASURED (negative, adjacent):** production loops on real text lose to
  a deeper twin at isoFLOP (+0.188 BPB journal / +0.372 ckpt,
  `research/LOOP-REALTEXT.md:89-93,153-160`) — v3.1 already removed loops
  from the pretrain base (`research/NEXT-MODEL-ARCH-v3.md:312-320`).

**DECISION (load-bearing):** the floor recipe below is token CE +
checker-verified counterfactual *data* + compositional evaluation + dedup +
full-body oracle SFT. Every latent *loss* enters at weight 0 until its §4
gate passes. "Understanding-first" in this document means: verified
practice and compositional measurement first, latent objectives last.
Any claim that this saves compute today is **BET**, priced in §5.

Absent at read time (verified `ls` 2026-12-12T17:45Z, this session):
`research/TEXT-JEPA.md` and `research/WORLDMODEL.md` do not exist. Where
their proto thresholds would have been cited, this recipe marks PENDING
and works without them. If they land later, §4 gates must be re-read
against their exact numbers before any weight > 0.

Base-shape decisions this recipe does not override (carried):
`step_jepa_weight = 0`, JEPA params removed, not reserved
(`research/NEXT-MODEL-ARCH-v3.md:322-334`); 600M-class rung = 599,819,554
params, D = 12.00B Chinchilla (`:330-334`); data mix shares
web+math 72% / code 18% / chat 6% / agent 4% of 3,827,025,840 seen tokens
at 191M, scaled with chat/agent capped and reallocated to web at 600M
(`research/BEST-DATA.md:9-16,222-249`, `research/SCALING-LADDER.md:164-170`).

## 1. Stage proportions

Token budgets below use the 600M rung (D = 12.00B,
`research/SCALING-LADDER.md:54`) as the arithmetic example; 191M numbers
scale by the same fractions (3.83B: main 3,444M + anneal 383M).

| Stage | Share of seen tokens | Token-CE loss mass | Latent-transition loss | Counterfactual contrastive loss | Counterfactual / oracle *data* (still plain CE) | Data source | Gate to exit stage |
|---|---|---|---|---|---|---|---|
| Pretrain-main | 90% of D (10.80B @600M) | **100%** | 0 (DECISION, §4) | 0 (PENDING, §4) | <=1% of seen tokens, replaces same-source originals, never adds epochs (DECISION cap) | BEST-DATA §4 mix (`research/BEST-DATA.md:230-249`): FineWeb-Edu/DCLM stream, owned hard15 rows, math 459.3M-pool family, Stack-dedup + StarCoderData, Smol-SmolTalk, agent conditional gate | §3 eval at stage end: reload-scored random BPB + compositional suite printed; no promotion on BPB alone |
| Anneal / midtrain | final 10% of D, **inside** D, not extra (1.20B @600M) | **100%** | 0 | 0 | <=5% of anneal tokens = <=0.5% of D (DECISION cap); math share 12% -> 14% funded from web (BET-A2, §7) | Same pools; anneal drawn last so verified/oracle slices concentrate late (SmolLM2 staged math 0%->5%->10%->14% anneal, gains concentrated in anneal, **P** `research/BEST-DATA.md:162-165`) | Same §3 rule; anneal-vs-flat is itself BET-A2 until A/B'd |
| SFT (full-body) | separate post stage; measured examples: r2 ~14.3M tokens = 0.37% of 3.83B (`research/SCALING-LADDER.md:27-28`), fix3 1,054,420 tokens | **100% of supervised (assistant-mask) mass**; replay 25% (MEASURED config `configs/sft_posttrain_fix3.toml:52`) | 0 | 0 | oracle synthetic >=15% of supervised tokens (DECISION floor = fix3 measured 15.11%, §2 row E) | fix3 recipe shape: teacher/chat pool + oracle sort/edit/json-binding, `trainable="all"` (`configs/sft_posttrain_fix3.toml:68`) | Base-forgetting gate every 50 steps, abort >2% (`research/NEXT-MODEL-GATES.md:82`); held-out cells resolved on reload, not journal |
| RL | **0% in floor recipe** | — | 0 | 0 | 0 | — | Enters only via §4 gate RL-1 (currently REFUSED, measured) |

Rationale tied to measured failures, not preference:

1. **Why CE stays 100% in pretrain.** The only JEPA A/Bs on real data lost:
   bolt-on w=1.0 held-out 1.3207 vs control 1.2898 at every eval step
   (`research/JEPA-INTEGRATION.md:100-104,137-144`); B2 fix 1.3095 vs 1.2898
   (`:244-260`). The untried 0.05-0.2 sweep (`:155-156`) is why v2.1 set
   0.1 (`research/NEXT-MODEL-ARCH-v2.md:233-251`); its own flip condition
   then triggered and v3.1 set weight 0 with params removed
   (`research/NEXT-MODEL-ARCH-v3.md:322-334`). A recipe that restarts at
   0.1 without a new gate pass contradicts the recorded flip.
2. **Why counterfactual enters as data, not as a loss.** Data-level
   transforms are CE on new documents: they need a checker/recompute
   (§2), not a new objective. A contrastive *loss* has no proto in this
   repo (TEXT-JEPA.md absent, §0) — PENDING behind §4.
3. **Why anneal exists inside D.** Published staged-mix evidence puts math
   gains in the anneal (`research/BEST-DATA.md:162-165`, **P**). That is a
   published result at other scales, hence BET-A2 here, not MEASURED.
4. **Why RL is 0.** Measured refusal: pass@8 = pass@1 = 6% on 288 tasks, so
   94% of 8-sample groups contain no success to learn from
   (`research/POST-TRAIN-EVIDENCE.md:24-34`). Rejection-sampling infrastructure
   exists (`tools/agentic/augment.py:3-6`, resolved checkers only) but is
   SFT-data filtering, not RL, and stays in the SFT row.

## 2. Counterfactual augmentation pipeline

Rule for every transform (DECISION): **recompute-then-transform.** The
parser/checker must reproduce the *original* document's answer/result
first; only then is a value swapped and the answer/result recomputed or
re-executed. A document whose original does not recompute is rejected
untouched. Transformed docs replace originals token-for-token inside the
§1 caps; they are not extra epochs. All outputs pass exact-hash +
MinHash cross-source dedup and held-out disjointness
(`research/BEST-DATA.md:285-296,307-310`).

Sample audit run this session (CPU, method in Appendix): 3 windows x 2 MB
per owned byte file, docs split on `\x00`, regex-hit only. Regex hit is an
**upper bound** on parseable docs, not safe-recompute hit:

| File (owned `/mnt` byte pool) | Docs sampled | Equation-regex hit (docs / bytes) | Any-of(not/never/no) hit |
|---|---:|---:|---:|
| Nemotron-CC-Math-v1 | 2,090 | 15.50% / 18.72% | 42.44% |
| OpenMathReasoning | 266 | 85.71% / 88.44% | 94.74% |
| OpenR1-Math-220k | 4,966 | 15.93% / 18.41% | 27.73% |
| Stack-dedup code | 1,119 | 0.36% / 0.38% | 36.37% |
| Wikipedia | 1,341 | 0.00% / 0.00% | 35.50% |

The OpenMathReasoning hit is long CoT traces (266 docs in 6 MB): swapping
one operand invalidates every downstream trace step, so local swap is
unsafe there even though the regex fires. Safe-recompute coverage is
therefore **UNMEASURED and budgeted at 0** until a stricter parser audit
passes (gate A-0 below). Config-key regex (`"port"|"host"|...`) hit
0.000% in all sampled pretrain windows — harvested-code config swaps have
no measured base rate in the pretrain slice.

| # | Transform | Source slice | Coverage: eligible upper bound (MEASURED share) | Coverage: budgeted today | Verification (checker / recompute) |
|---|---|---|---|---|---|
| A | Number swap in self-contained arithmetic templates; answer span regenerated | Math pools: Nemotron-CC-Math 503.6M pool, OpenMathReasoning 148.9M, OpenR1 33.3M (`research/BEST-DATA.md:38,156-160`); mix subsample seen 459.3M = **12.0%** of D (`:238-241`) | 12.0% of seen tokens are math (**MEASURED** mix arithmetic); sample regex-hit inside math 15.5-85.7% of docs (upper bound, audit above) | **0% until gate A-0 passes**, then <= caps in §1 (1% main / 5% anneal) (DECISION) | Parser recomputes original value (reject on mismatch); swap operands; recompute with exact rational arithmetic; reject multi-answer/unit-ambiguous docs. Gate A-0: parser must recompute >=99% of a 10k-doc audited sample's originals before any swap ships (DECISION threshold) |
| B | Config/code leaf-value swap (port, host, timeout, ...) with the *prompted* leaf as target | Agent generator family, not harvested code: fix2 edit-completion 100,560 tok/160 docs + fix3 json-binding 155,746 tok/240 docs (`research/BEST-DATA.md:70-71`); harness json family only 24 train tasks (`data-agentic/tasks/tasks.jsonl`, §3) | In SFT (fix3): oracle-synthetic total 320,286/1,054,420 = **30.38% of train tokens** (MEASURED manifest arithmetic). In pretrain: agent slice 153.2M seen conditional on >=38.3M effective-unique (`research/BEST-DATA.md:247-248,257-258`) | SFT: >=15% of supervised tokens (fix3 measured 76,851/508,500 = 15.11%). Pretrain: inside the <=1%/5% caps (DECISION) | Reused skeleton, prompt picks the leaf; execute tool calls in workspace, exact checker exit 0; never a no-op edit (`tools/build_sft_posttrain_fix3.py:16` design; manifest `checker_passed=240`, `heldout_collisions=0`) |
| C | Operation/direction swap (sort ascending<->descending, add<->subtract in generated chains) | Generated only: fix2 descending-sort 63,980 tok/160 docs (`tools/build_sft_posttrain_fix2.py:87-105`); chained-arithmetic generators are eval-only today (`research/BEST-DATA.md:211`) | SFT sort already inside row B's 30.38%. Pretrain harvested coverage **0% budgeted** (no checker for harvested traces) | Inside §1 caps (DECISION) | Recompute expected output from swapped spec; workspace checker must pass on the oracle trajectory before the doc enters (`tools/agentic/oracle.py:73-100` pattern: intended result written, checker run, nonzero = fail) |
| D | Name/entity swap | Agent rename family (58 train / 8 held-out tasks, `data-agentic/tasks/tasks.jsonl`) and synthetic templates only. **Web/Wikipedia factual swaps EXCLUDED** (DECISION): no checker can verify a swapped fact, and consistent swap requires coreference + relation closure that harvested text does not provide | Rename family is a subset of the 4% agent slice (upper bound 4.0% of D, `research/BEST-DATA.md:248`) | Inside §1 caps; 0% on web/wiki slices (DECISION) | Rename applied to all occurrences in workspace files + checker rewritten to the new name, checker must pass (`tools/agentic/oracle.py:55-61` pattern). Any doc where the entity appears in a non-rewritten position is rejected |
| E | Distractor insertion with invariant target (same-value leaf elsewhere; dup key; unused numbers in prompt) | fix3 json-binding-v3, measured: same-value distractor docs 82/240 = 34.2%, dup-key docs 48/240 = 20.0% (`data-posttrain-fix3/train.bin.json`, `synthetic.binding`) | SFT: distractors cover 130/240 binding docs (MEASURED). Pretrain: no harvested base rate (audit cfg hit 0.000%) -> generated slices only | Inside §1 caps (DECISION) | Target leaf/value unchanged by construction; checker verifies the prompted target only; distractor values drawn fresh so position/value artifacts can be audited (§6) |
| F | Negation flip in logic statements | **No owned logic corpus in inventory** (`research/BEST-DATA.md:28-83` §1 inventory has none); word-presence regex (27.7-94.7% audit above) measures the word "not", not flippable logic | **0% of existing tokens** (MEASURED absence). Any logic slice is new generation, sized by DECISION inside §1 caps | 0 until a generator + truth-table checker exist (DECISION) | Statement generated from a truth-table template; flip one polarity, recompute truth value by evaluation, reject if any other clause's value changes |

Honest summary of §2: the only counterfactual coverage measured end-to-end
today is the SFT oracle slice (30.38% of fix3 train tokens, 15.11% of
supervised). Pretrain coverage is an audited upper bound (math 12.0% of
tokens; regex-hit 15.5-85.7% of math docs) with a safe subset that is
unmeasured. Budgeting pretrain transform coverage above the §1 caps
before gate A-0 would be inventing numbers.

Generation cost is real and measured: oracle render+execute+checker
9.4 docs/s sort, 9.2 docs/s edit single-stream, but MinHash-effective
keep rates only 18.9% (sort) and 3.0% (edit) of submitted tokens
(`research/BEST-DATA.md:209`). Effective-unique generation is the binding
constraint, not throughput — the same reason the agent slice is gated at
`min(153.2M, 4 x effective-unique)` (`:257-258`).

## 3. Compositional evaluation protocol (the anti-rote metric)

Split unit is the **combination tuple**, never the document. Every eval
report prints, side by side: (a) random-split held-out BPB with its own
manifest bytes/token, live and average weights on reload
(`research/NEXT-MODEL-GATES.md:151-163,167-176`), and (b) the compositional
metrics below. A checkpoint with only BPB numbers is unevaluated under
this protocol (DECISION).

| Domain | Tuple held out (unseen combo, seen parts) | Metric | Existing base to build on |
|---|---|---|---|
| Math / logic | (template x name x number-set x op-sequence); plus depth: train depths <=3, test 6/8 exact-match (protocol precedent `research/JEPA-FAITHFUL.md:66-67`) | Exact-match accuracy per depth; seen-combo vs unseen-combo gap | Procedural generators exist as eval probes (`research/BEST-DATA.md:211`); factorial combo holdout itself is new build (DECISION) |
| Agent | (file-type x operation x leaf/template); e.g. json leaf x phrasing, sort direction x filename pair | Resolved rate on held-out cells (exact checker), per family | 288 tasks, 238 train / 50 heldout identities, 8 families (`research/BEST-DATA.md:80-83`); fix3 binding already factorial in leaf (8 leaves) x template (5) x kind (3) with counts in manifest — hold out cells, not docs (DECISION) |
| Text facts | (entity x relation): entity clusters held out per relation, value never in prompt | Value recall / exact-match on held-out entity-relation pairs | **PENDING**: no such eval exists in repo. Build from the owned Wikipedia row (258.0M tok, `research/BEST-DATA.md:236`) before any claim (DECISION) |
| Latent (only if a latent objective is ever ON) | Shuffle ablation: roll/shuffle the latent chain across batch before readout | Accuracy must collapse to chance under shuffle (else latents are decorative) | Precedent measured: shuffle drops JEPA accuracy to 0.028-0.040 = chance (`research/JEPA-FAITHFUL.md:137-140`) |

**Promotion rule (exact, DECISION — pre-register these numbers before the
first compositional eval, then they do not move):**

A checkpoint is promotable iff ALL hold, on reload-scored weights:
1. Random-split BPB delta vs incumbent <= +0.01 BPB (the existing
   `bpb_gate` non-inferiority rule, `research/NEXT-MODEL-GATES.md:52,106-107`).
2. Primary compositional aggregate (mean of the three domain exact-match
   rates, agent resolved-rate counted per cell) improves vs incumbent by
   >= 1.0 percentage point, 95% interval over seeds excludes 0
   (3-seed rule shape from `research/NEXT-MODEL-GATES.md:99-109`).
3. No single domain regresses by > 2.0 points vs incumbent.
4. If random BPB improves but any domain in (3) regresses, promotion is
   REFUSED — BPB alone never promotes.

Rule (2)/(3) thresholds are DECISION, not measured optima; they are
stated now so they cannot be fitted to a result afterwards. Checkpoint
selection among same-stage candidates uses the same rule lexicographically:
compositional aggregate first subject to (1), BPB only as tie-break.

## 4. Gates before any auxiliary objective enters pretrain

| Objective | Status today | Exact gate that must pass (proto, pre-registered) | Evidence |
|---|---|---|---|
| Bolt-on JEPA aux (turn-pooled) | **MEASURED FAIL — closed** | 3-seed A/B, only weight differs: held-out delta <= +0.01 BPB AND compositional primary improves (extends `research/NEXT-MODEL-GATES.md:104-109`); W3 watchdogs armed (`:83`) | w=1.0: 1.3207 vs 1.2898 (`research/JEPA-INTEGRATION.md:100-104`); B2 fix: 1.3095 vs 1.2898, verdict "does not help. Stop" (`:244-260`). Weight 0.1 was the v2.1 default (`research/NEXT-MODEL-ARCH-v2.md:233-251`) and its flip condition fired (`research/NEXT-MODEL-ARCH-v3.md:322-334`) |
| Faithful JEPA transition (E/P/D/R) | **MEASURED FAIL — closed for pretrain** | Proto depth-6 predicted-chain accuracy >= 0.70 AND >= plain-LM + 20 pts (the original gate, `research/JEPA-FAITHFUL.md:106-107`), 2 seeds, before any pretrain weight > 0 | Faithful d6 0.057 (`:102-107`); v2 chunked pred 0.030-0.042, gold best 0.109 vs 0.70 (`:279-285`); v3 isolation pred 0.037/0.048 (`:400-406`); v4 curriculum pred 0.083/0.068, "stop the JEPA line" (`:501-518`) |
| Latent-next-step as replacement sequence | **MEASURED FAIL as replacement; aux signal only** | Replacement: position-conditioned token top-1 >= 30% at the compression used. Aux: same 3-seed A/B + §3 rule as bolt-on row | Replacement gate failed: 10.6% (`research/LATENT-COMPRESS.md:111-114`), toy LM +0.44 BPB at equal wall (`:128-136`). Aux signal measured: next-paragraph AUC 0.688 vs 0.606 ctx256 (`:9-20,204-206`) — supports an aux *hypothesis*, not a training sequence (`:201-206`) |
| Counterfactual contrastive **loss** | **PENDING — no proto in repo** | DECISION gate: proto on generated templates must (i) beat token-CE control on unseen-combo exact-match by >= 5 pts at equal tokens, 3 seeds, CI excludes 0, and (ii) pass the artifact probe in §6 (inverted-artifact variants must not collapse accuracy by > 5 pts). TEXT-JEPA/WORLDMODEL thresholds: **absent, not measured** (§0) | No file exists to cite; absence verified by `ls` 2026-12-12. Data-level counterfactuals (§2) do NOT need this gate — they are CE documents with checkers |
| RL / RLVR | **MEASURED REFUSED at current coverage** | DECISION gate: train-split pass@8 - pass@1 >= 10 pts with pass@1 >= 20% (a learnable, non-degenerate group distribution), measured on train identities before any RL run | Today pass@8 = pass@1 = 6%, 94% of groups have no success (`research/POST-TRAIN-EVIDENCE.md:24-29`); conclusion there: RLVR/STaR/self-generated refused (`:34`) |

**Floor recipe (works with every gate above failing):** token CE 100% in
pretrain-main and anneal; BEST-DATA mix with cross-source MinHash dedup
(`research/BEST-DATA.md:287-296`); verified-transform data only inside §1
caps after gate A-0; compositional eval + §3 promotion rule; full-body SFT
with replay 0.25, oracle share >= 15% of supervised, base gate abort > 2%.
Nothing in the floor needs a latent objective to exist.

## 5. Speed accounting (honest arithmetic, caveat attached)

Latent-position Amdahl from measured anchors (PROJECTED, labelled):
per-epoch cost fraction `cost = 0.238/E + 1/29.6 + 0.05`, E = epochs over
precomputed latents; E=1 -> 0.322 -> 3.11x, E=4 -> 0.143 -> 6.98x,
E->inf -> 11.9x ceiling (`research/LATENT-COMPRESS.md:151-158`).
Replacing fraction f of bytes at E epochs: `speedup = 1 / ((1-f) + f*cost)`.

| Scenario | Speedup (PROJECTED) | Wall @600M bare 412.4 h (`research/SCALING-LADDER.md:54`) | Status |
|---|---:|---:|---|
| f=0.25, E=1 | 1.20x | 342.5 h (saves 69.9 h) | Invalid today: quality gate failed |
| f=0.50, E=1 | 1.51x | 272.6 h (saves 139.8 h) | Invalid today: quality gate failed |
| f=1.00, E=1 | 3.11x | 132.7 h (saves 279.7 h) | Invalid today: quality gate failed |
| f=0.50, E=4 | 1.75x | 235.7 h (saves 176.7 h) | Invalid today, plus 4-epoch repetition caveat |
| f=1.00, E=4 | 6.98x | 59.1 h (saves 353.3 h) | Invalid today, plus repetition caveat |

Why "invalid today" is part of the number, not a footnote: the 0.05
decoder term assumes a cheap non-autoregressive head whose measured
output is 10.6% top-1 (`research/LATENT-COMPRESS.md:104-114`); an
autoregressive decoder pushes the decoder fraction toward the token arm
and the gain toward ~1x (`:156-158`); the equal-wall toy latent LM was
+0.44 BPB *worse* (`:123-136`). The measured-only speedup in that same
ledger is 1.124x (vocab-64 fertility), with dedup/fp4-backward/latent all
excluded as pending or projected (`:160-164`).

DECISION-grade statement: expected compute saving from understanding-first
today is **0x booked, 1.20-3.11x (E=1) conditional on a decoder quality
no measurement supports**. The counterfactual pipeline itself costs
generator/checker time at measured keep rates (§2) and claims no speedup.

**Understanding-first saves compute per capability at best (if a §4 gate
ever passes); it does not reduce unique bytes needed for world knowledge.**
Web/code unique supply is not the constraint at any ladder rung
(50-300x pools, `research/SCALING-LADDER.md:172-177`); the binding small
pools are chat/agent (`:173-175`). Factual coverage still requires the
unique 1-epoch web/math/code tokens in the mix (`research/BEST-DATA.md:225-249`).

## 6. Failure modes and their measurements

| Failure mode | Measured precedent in this repo | Mitigation in this recipe | Measurement that catches it (printed every eval) |
|---|---|---|---|
| Grounding loss -> fluent nonsense (latent predicts plausible, ungrounded content) | JEPA pilot shortcut: JEPA MSE -> 0.01 while result-token decode stayed at chance 0.01 — latents encoded (op, arg), dropped the register (`research/JEPA-FAITHFUL.md:79-90`); shortcut "remains a live failure mode" (`:178-181`) | CE floor 100% in pretrain; any latent aux must keep decoder grounding loss (`L_rec` analogue) and pass shuffle ablation | Random BPB (grounding proxy) + §3 compositional exact-match + shuffle-to-chance test (`research/JEPA-FAITHFUL.md:137-140`) |
| Mean-pool order/identity loss | Token top-1 10.6% from latent128 and pooled768 alike — "the bottleneck is mean-pooling itself" (`research/LATENT-COMPRESS.md:107-114`) | No latent replacement in floor; aux only behind §4 | Reconstruction probe if latent ever ON: top-1 vs the 30% gate |
| Synthetic templates narrow -> overfit to templates | Oracle families share 5 prompt templates (sort) / one skeleton family (edit) (`research/BEST-DATA.md:209`); fix3 template counts skewed (canonical 80/240 docs, `data-posttrain-fix3/train.bin.json`) | §3 holds out (template x value) **cells**, not just values; per-family effective-unique minima with reallocation (`research/BEST-DATA.md:259-267`) | Unseen-template cell accuracy reported separately from seen-template/unseen-value cells; gap > 10 pts = template overfit alarm (DECISION threshold) |
| Counterfactual label artifacts (transformed docs learnable by surface cues, e.g. distractor always in slot 2) | No measured incident; risk is structural to §2 transforms | Balance distractor position/value by construction (generator-side, DECISION); artifact-inverted variants in eval | Inverted-artifact eval slice: if accuracy drops > 5 pts vs matched non-inverted slice, artifact suspected, transform family frozen (DECISION thresholds, §4 contrastive gate) |
| False facts from entity swaps on harvested text | No checker exists for harvested facts (structural; §2 row D) | Excluded: entity swaps only in workspace-checked synthetic/agent slices | Text-fact compositional holdout (§3) would catch degraded entity-relation recall; web slice BPB monitored |
| Collapse / input-insensitivity with iteration | Loop states converge across different inputs (cos 0.9988 at P32) while RMS inflates 4.4->120.7 (`research/LOOP-REALTEXT.md:137-149`); JEPA latent-std alarms defined in `research/NEXT-MODEL-GATES.md:83` | No loops/latent iteration in floor pretrain (carried v3.1 decisions) | If ever ON: latent std, consecutive cosine, shuffle ablation at every eval (W3 thresholds) |
| SFT forgetting the base | Measured 2.385 -> 22.547 nats by step 60 in a cited incident (`research/POST-TRAIN-EVIDENCE.md:7-15`) | Replay 0.25 + lr from fix3 config; base gate abort > base x 1.02, never widened (`research/NEXT-MODEL-GATES.md:82`) | `gate`/`gate_base` journal rows every 50 steps; promotion by reload score, never journal (`:151-160`) |
| Repetition disguised as augmentation | Transformed near-duplicates could evade the 1-epoch rule | Transforms replace originals inside §1 caps; MinHash dedup across originals and transforms (`research/BEST-DATA.md:287-296`) | Manifest keep/drop counts per transform family at build; effective-unique pool reported, not submitted tokens |

## 7. The bets, with kill criteria

- **BET-A1 (counterfactual data):** checker-verified transforms inside §1
  caps improve the §3 compositional aggregate by >= 2 pts at equal seen
  tokens vs a matched no-transform control. Kill: 3-seed paired delta CI
  includes 0, or gate A-0 parser audit fails. (No measurement today.)
- **BET-A2 (anneal concentration):** final-10% anneal with math 14% +
  transform cap 5% beats flat mix at equal D on compositional aggregate.
  Kill: delta < 1 pt or any domain regresses > 2 pts (§3 rule). Published
  support is **P** only (`research/BEST-DATA.md:162-165`).
- **BET-B (latent aux at small weight):** unproven, weight 0. The 0.1
  bolt-on dose was never run (`research/JEPA-INTEGRATION.md:155-156`);
  running it now requires first beating the §4 bolt-on gate at proto
  scale. Kill conditions already fired twice (w=1.0, faithful) — a third
  attempt needs a *different* mechanism, not a smaller weight alone.
- **BET-C (compute saving):** the premise's "train faster" is conditional
  arithmetic (§5), expected booked saving today = 0. It becomes a claim
  only if a §4 latent gate passes at quality parity.
- **Not a bet:** "fewer unique bytes for world knowledge" — rejected
  outright in §5. And "compositional eval catches rote learning" is a
  protocol DECISION whose thresholds (§3) are pre-registered, not tuned;
  if the first incumbent comparison shows the metric cannot distinguish
  checkpoints that differ on held-out cells, the metric is rebuilt before
  use, not the thresholds loosened.

## Appendix: reproduction (this session, CPU only)

```
cd /home/sehaxe/dormouse2/train
ls research/TEXT-JEPA.md research/WORLDMODEL.md   # both absent at read time
python3 -c  # sample audit in §2: 3x2MB windows/file from
  # /mnt/e43497ab-*/data-bytes-final/{nvidia-Nemotron-CC-Math-v1,
  # nvidia-OpenMathReasoning,open-r1-OpenR1-Math-220k,
  # bigcode-the-stack-dedup,wikimedia-wikipedia}.bytes,
  # docs split on b"\x00", equation regex + negation word regex
cat runs/sft_posttrain_fix3/fix3_at1.json        # 3/3 held-out resolved
python3 -c  # fix3 oracle shares from data-posttrain-fix3/train.bin.json:
  # 320286/1054420 train, 76851/508500 supervised
```

No training was run for this document. No `src/`, config, or data files
modified; this file is the only write.
