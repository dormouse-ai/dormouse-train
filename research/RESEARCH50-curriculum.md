# RESEARCH50: curriculum / anti-curriculum order effects at 600M scale

Date: 2026-12-13. Docs/spec only; no training launched by this document.
Tags: **MEASURED** (cited file:line or paper), **ESTIMATE** (formula shown),
**DECISION** (pre-registered here, binding if adopted), **UNKNOWN** (absent fact
+ measurement that fills it).

## 0. Thesis under test (bold form)

> **Most order effects are noise.** At fixed model, fixed token multiset, fixed
> mixture shares, and the launch LR schedule, reordering pretraining documents
> easy→hard vs hard→easy vs interleaved changes final capability by less than
> the adoption threshold (1.0 pt compositional, 0.01 BPB). Apparent wins in the
> literature come from (a) small-model/early-phase effects that wash out,
> (b) confounding order with *which* data or *what share schedule*,
> (c) quality-ascending order tested under constant LR but shipped under decay,
> or (d) generating a progressive synthetic corpus (a different intervention).
> This experiment exists to prove that thesis false at 600M scale, or close
> the classical-ordering line with an equivalence result.

Operational reading: the null is not "exactly zero." The null to *establish*
is **equivalence within the adoption threshold** (TOST logic, §6). A win must
clear the same ≥1.0 pt / CI-excludes-0 / no-domain-regress rule the project
already uses for promotion (`TRAIN-UNDERSTANDING.md:163-180`, carried into
`FIRST-MODEL-RECIPE.md` §5). Anything smaller is not actionable at 600M and
closes the line regardless of sign.

## 1. What the recipe already decided (the ground this spec stands on)

From `FIRST-MODEL-RECIPE.md`:

- **600M candidate**: L18/d1536, 612,208,334 params built @64k vocab; launch
  tiers Chinchilla 12.24B tokens (1,494,650 steps @8192) or reduced 3.83B
  fallback (§2). Data mix at 600M: web+math 72%, code 18%, chat capped,
  agent gated, freed tokens to FineWeb-Edu; **never a second epoch** (§3).
- **Data pipeline order** (§3): owned rows → FineWeb-Edu/DCLM/StarCoderData/
  Smol-SmolTalk streams → dedup branch A/B → 64k tokenizer B → compositional
  eval splits built **before** training → counterfactual transforms budget 0
  until gate A-0. Nothing in §3 orders documents by difficulty; the implicit
  default is a shuffled stream. This spec tests exactly that default.
- **Stages** (§6 + `TRAIN-UNDERSTANDING.md:63-68`): pretrain-main 90% of D +
  anneal final 10% *inside* D (math 12%→14% in anneal = **BET-A2**, explicitly
  "not in the base launch unless adopted as a recorded variant",
  `FIRST-MODEL-RECIPE.md:260-262`), then S1 full-body SFT, S2 RLVR skipped.
  BET-A2 is a *mixture-share schedule*, not a difficulty order — §4 of this
  spec keeps the two factors separate so neither contaminates the other.
- **LR/schedule**: WSD, warmup 2%, `min_lr_ratio=0.1`, `weight_average=0.995`
  (EMA), lr 5e-6 provisional (§4). Both the low final LR and the EMA matter
  for order effects (§2, paper P3).
- **Compositional evals** (§3 step 5, §5): math (template×name×number-set×
  op-sequence) holdout, train depths ≤3, test exact-match at depths 6/8;
  agent (file-type×operation×leaf/template) held-out cells from 288 tasks
  (238 train / 50 heldout); text-fact (entity×relation) cluster holdout —
  **PENDING build** from owned Wikipedia row; random ~8M-token heldout.
  Promotion rule: BPB delta ≤+0.01 vs incumbent, compositional aggregate
  ≥+1.0 pt with 95% CI over seeds excluding 0, no domain regresses >2.0 pts,
  BPB win with any domain regression = refused (`FIRST-MODEL-RECIPE.md:302`,
  `TRAIN-UNDERSTANDING.md:166-175`).

## 2. Evidence: what is actually known (and what each result does NOT show)

| # | Source | Design | Finding | What it does not show |
|---|---|---|---|---|
| P1 | Zhang et al. 2025, arXiv:2506.11300 | 0.5B/10B tok + 1B/20B tok, >200 runs; vanilla/pacing/interleaved × 6 difficulty metrics (15 candidates screened) | Curriculum gains concentrated **early/mid-training**; lasting gains only as a **warmup** strategy, up to +3.5%; compression ratio, lexical diversity, readability are the effective difficulty signals | That strict easy→hard beats random **at end of training** at scale; benchmarks are downstream suites, not compositional holdouts |
| P2 | Elgaar & Amiri 2026, arXiv:2601.21698 | 14M–1B params, 300B tokens(!!), AoA / word-frequency / verb-variation curricula vs random; reverse VV control | Curricula change *time in phase*, not the phase sequence; stability differences (gradient noise, head spectral saturation) at 14M–160M, **smaller at larger scales**; reverse (descending) order loses much of the ascending advantage | Any claim at 600M/12B-token regime — most runs are far smaller models at far larger token counts; direction matters there, effect shrinks with scale |
| P3 | Luo et al. 2025, arXiv:2511.18903 (ICLR 2026) | 1.5B/30B tok; quality-ascending (DCLM score) vs uniform vs descending × {constant, WSD, cosine} LR | Ascending quality **substantially** beats uniform under constant LR; advantage **largely vanishes under LR decay** (best data lands at lowest LR). Moderate decay (final LR only moderately below peak) + checkpoint averaging recovers +1.64% avg benchmark over uniform | Anything about *difficulty* order (this is quality order); anything under this project's WSD `min_lr_ratio=0.1` + EMA 0.995 combination — the exact shipped configuration is untested |
| P4 | Jia et al. 2025, arXiv:2510.19099 | **Post-training (SFT)**, Llama3.1-8B/Mistral-7B/Gemma3-4B on math reasoning; 5 difficulty metric families × forward/reverse | **No curriculum dominates universally**; forward-vs-reverse winner depends jointly on model capability and task complexity; metric choice changes the answer | Pretraining evidence; also a warning that "easy→hard helps" has no universal sign even within one task family |
| P5 | Mordig et al. 2026, arXiv:2603.27226 | SFT + GRPO on synthetic arithmetic/logic with **true structural difficulty**; increasing/decreasing/mixed vs random, fixed budget | **No robust advantage** of any difficulty sequencing over random sampling in accuracy or response length, across model families and both training methods | Pretraining (this is post-training); construct mismatch is real but total — even with ground-truth difficulty and compositional tasks, order did ~nothing |
| P6 | Roque & Velasco 2025, arXiv:2509.24356 | 124M/256M, data-constrained (repeated exposure); low→high complexity, high→low, interleaved, simplified-text variants | Small models benefit from simple→complex; **larger models favor interleaved**; simplified-data addition helps independently of order | Unlimited-data pretraining (the 600M regime); text-complexity proxies only |
| P7 | Jha et al. 2026, arXiv:2612.04319 | Classical CL reimplemented on MEGAMATH++ and DCLM, then **generative** CL (synthetic grade-1→7 progression written into generated math/code data), 0.6B/1.7B, 1B/10B tok, 6 paired seed pairs | Classical sorting (length/compression/PPL) by one corpus-favored method: **+5.3–6.0 pp on MEGAMATH++, −5.8–7.8 pp on DCLM — sign flips by corpus**; only uniform sampling robust. Generative CL: +3–6 pp GSM8K/MATH-500 pass@8 at both scales | That sorting *this* harvested mix helps (P7 says the same method flips sign across corpora); generative CL is a data-generation program, not an ordering of the existing corpus |
| P8 | SmolLM2 staged math (local, `BEST-DATA.md:162-165`) | Staged **share** schedule: math 0%→5%→10%→14% anneal (P, published) | Math gains concentrated in the anneal; "if a staged schedule is ever adopted, math should move late, not vanish" | Difficulty-order evidence of any kind — shares changed, order within source did not. This is BET-A2's ancestor, a mixture-schedule effect |

Synthesis, stated plainly:

1. **Classical sorting of a harvested corpus is corpus-fragile** (P7 sign flip;
   P4 no universal direction; P5 null with true difficulty). The prior for
   this project's mix is noise-to-small, not a reliable ≥1 pt win.
2. **Where effects exist they are early-phase, small-model, or warmup-only**
   (P1, P2, P6) — exactly the regimes that wash out over a 12.24B-token run.
3. **Quality-ascending ≠ easy→hard** (P3 vs P1/P2). Conflating them has
   produced much of the "inconsistent literature." This spec tests difficulty
   order as primary; quality order enters only through the staged-mix arm.
4. **Mixture-share timing (P8/BET-A2) is a separate, better-supported lever**
   than difficulty order. It must be tested as its own factor (§4), because a
   naive global difficulty sort silently becomes a share schedule (sources
   cluster by readability/length) and would falsely credit "curriculum" for a
   staging effect — or vice versa.
5. **Generative CL (P7) is the only large, paired-seed, at-scale positive**
   — and it is not available here: it requires generating a progressive
   corpus. The math/agent slices have template generators with true depth
   (structural difficulty ordering within those slices is included in the
   E→H arm, §3), but rewriting web text by grade is out of scope and budget,
   consistent with `FIRST-MODEL-RECIPE.md` §3 step 6 (transforms budget 0
   until gate A-0). If classical arms close null, generative CL is the named
   reopening path, not a rescue arm inside this A/B.

## 3. Difficulty definition (the intervention *is* the metric)

A curriculum test with an unvalidated difficulty score tests nothing. Gate
D-0 must pass before any training arm is built.

**Per-document score, computed within source** (percentile ranks within
source, never global — global ranks would let doc difficulty proxy for
source identity and smuggle in a share schedule):

- Text sources (web/wiki/chat): composite = mean of within-source percentile
  ranks of (i) readability grade, (ii) lexical diversity (type-token ratio,
  length-controlled window), (iii) **negative** gzip compression ratio
  (high ratio = redundant = easy). These are P1's three effective signals.
  Exact formulas frozen in the builder config before scoring (§7).
- Math harvested docs: structural difficulty (op count / expression depth)
  where the gate-A-0 parser recomputes the original (`TRAIN-UNDERSTANDING.md`
  §2); fallback to the text composite within-source where unparseable.
- Code: composite within-source over (lines, AST nesting depth where a
  parser is available, else length/lexical proxies). **UNKNOWN** which code
  proxies predict per-doc loss — measurement: D-0 correlation per source.
- Agent/chat generated slices: template depth (turns × operations in the
  oracle trajectory) — ground-truth difficulty, no proxy needed.

Decile assignment: within-source composite percentile → deciles 1 (easiest)
… 10 (hardest). All arms draw from the **same decile×source cells**.

**Gate D-0 (DECISION, pre-registered):** on a held-out doc sample per source,
Spearman correlation between the composite and per-doc NLL under a proxy
scorer ≥ **0.30** in at least the web and math sources. Proxy scorer =
incumbent train138m-line checkpoint rescored on the 64k heldout
(`FIRST-MODEL-RECIPE.md` §5 already owes this rescore); if no usable
checkpoint exists, **UNKNOWN** — measurement that fills it: score with the
P10-smoke 600M checkpoint once it exists, or train a ≤138M scorer on the
random arm's first 10% (contamination-free: scorer never sees eval docs).
If D-0 fails for a source, that source is excluded from ordering (shuffled
within every arm) and the exclusion is reported — the test then covers the
sources where "difficulty" is measured, not asserted.

Cost of scoring: one pass over the tokenized corpus (CPU). Rate **UNKNOWN**;
measurement that fills it: time the scorer on a 1 GB shard at build, multiply
by corpus bytes. Scored once, reused by all arms/seeds/phases.

## 4. Arms: two factors, never confounded

All arms: **identical document multiset, identical per-source token totals,
identical per-source×decile totals, identical total D, identical model/init
per paired seed, identical LR schedule** (launch WSD, §5). Arms differ only
in document order (Factor O) or share timing (Factor M).

### Factor O — within-source difficulty order (primary)

Source shares held constant in every 10%-of-D window in all O arms
(builder asserts, §7). Timeline divided into phases; phase k draws decile-k
docs **from each source in global-share proportion**, shuffled within phase.

| Arm | Definition |
|---|---|
| **O-RND** (control) | Uniform shuffle of all docs (current recipe default). The bar every other arm must clear. |
| **O-EH** (easy→hard) | Strict decile progression 1→10 across D (phases of 10% D each), within-phase shuffled, source shares per phase = global shares. |
| **O-HE** (hard→easy, anti-curriculum) | Mirror: deciles 10→1. This is the **direction falsifier**: if O-EH ≈ O-HE > O-RND, the effect is batch-blocking/heterogeneity, not difficulty direction — do not adopt a curriculum on that basis (§6). |
| **O-INT** (interleaved pacing) | Every chunk (1% of D) samples deciles with weights ∝ exp(−(d−μ(t))²/2σ²), μ(t) linear 1→10 over D, σ=2 deciles, without replacement. Mean difficulty rises; every batch stays mixed (P1 interleaved; P6 large-model winner). |
| **O-WARM** (warmup-only) | First 10% of D: interleaved pacing (σ=1.5, μ ramp over that 10%); remaining 90%: uniform random over remaining docs. P1's only lasting-gain form. |

### Factor M — mixture-share schedule (secondary factor, tested separately)

| Arm | Definition |
|---|---|
| **M-STAGE** | Difficulty random within source (Factor O = O-RND mechanics). Source shares staged: first 50% of D at web-heavy shares (math/code/chat at 50% of target share, web absorbs the rest), linear ramp to anneal shares (math/code/chat at 150%×… capped by pool availability, web reduced) over the middle 40%, final 10% at anneal shares. **Per-source totals over D identical to O-RND** — only timing moves. This is the BET-A2/SmolLM2 hypothesis (P8) at detectable magnitude; BET-A2's 12%→14% step alone is below any plausible detection threshold and is not separately testable. |

Factorial discipline: the primary experiment varies O with M flat. M-STAGE
runs as one additional pilot arm against O-RND. If M-STAGE wins and O arms
null, the adopted lever is share staging (fold into BET-A2 decision), and
the difficulty-order line still closes. A full O×M factorial is explicitly
**not** run: 600M confirmatory budget (§5) buys direction falsification,
not interactions.

### Explicitly not arms

- Quality-ascending order (P3): requires changing the factor definition to
  quality score and co-varying LR mitigation; a separate spec if reopened.
  Note the launch EMA (`weight_average=0.995`) is already a partial
  P3-style averaging mitigation — primary endpoints are scored on EMA
  weights (§6), live weights secondary.
- Generative CL (P7): new data generation, out of scope (§2 synthesis 5).
- Global (cross-source) difficulty sort: confounds O with M by construction.

## 5. Staging and cost (decisive = falsify at pilot, confirm at 600M)

Rates from `FIRST-MODEL-RECIPE.md` §2: GPU0 29.10 TFLOP/s MEASURED; H100
395.6 TFLOP/s ESTIMATE (MFU 40% central, unmeasured for this stack — the P10
smoke on each device fills it). Hours = 6·N·D/rate/3600.

### Phase 0 — build (CPU, no training)
Difficulty scoring + D-0 gate (§3); doc-indexed bin builder emitting one bin
per arm from the same doc set (the launch config's single `[data] train` bin
cannot express arms — builder + permutation-invariance unit test: sorted
doc-hash multiset identical across arm bins, §7); compositional eval
expansion (§6 sizes); staged-share table frozen from BEST-DATA mix numbers.
Exit: D-0 pass, builder asserts green, eval item counts met.

### Phase 1 — pilot screen (138M shape, D = 1.0B tokens, launch LR)
Arms: O-RND, O-EH, O-HE, O-INT, O-WARM, M-STAGE × **3 paired seeds**
(same init per seed across arms = 18 runs), **plus** O-RND-calibration:
second shuffle of O-RND under the same 3 inits (3 runs) to measure pure
shuffle-to-shuffle SD — the noise floor the thesis claims effects hide under.

Why pilot-at-small is the right falsifier: P1/P2/P6 effects are *largest* at
small scale / early phase. A null at 138M/1B (where effects should be
easiest to detect) is strong evidence against a 600M effect; a positive
still owes Phase 2. Per run: 6·191,351,292·1.0e9 ⇒ **11.0 GPU0-h ESTIMATE**
(122,070 steps @8192). 21 runs ⇒ **231 GPU0-h** sequential local, or
~17 H100-h ESTIMATE ($46–75 at verified RunPod $2.69–4.39/h,
`FIRST-MODEL-RECIPE.md` §2) *if* H100 MFU transfers (UNKNOWN, P10 fills it).

**Phase 1 gate (DECISION):** advance an O arm to Phase 2 only if its paired
mean compositional diff vs O-RND ≥ **+1.0 pt**, paired 95% CI lower bound
> 0, no domain regresses >2.0 pts, and it beats the shuffle-calibration SD
by ≥2×. If all O arms fall inside the ±1.0 pt equivalence band (upper CI
< +1.0 pt) → **close the classical-order line at all scales**, adopt O-RND
(current default), done — no 600M order runs. M-STAGE judged by the same
gate against O-RND; a pass advances M-STAGE (not an O arm) to Phase 2 as a
share-staging test under BET-A2's decision slot.

Conditional Phase 1b (only if Phase 1 closes null): one diagnostic pair —
O-EH and O-RND under moderated decay (`min_lr_ratio=0.5`, no other change),
3 paired seeds (6 runs). Purpose: check P3's LR-interaction explanation on
*this* stack. **Not adoption evidence**: adopting moderate decay changes the
launch LR for every arm and needs its own A/B vs launch WSD+EMA. Phase 1b
result decides only whether a future LR×order spec is worth writing.

### Phase 2 — confirmatory at 600M (launch tier, launch LR)
Arms: O-RND, Phase-1 winning arm, and its direction falsifier (O-HE if the
winner is O-EH/O-INT/O-WARM; O-EH if winner is O-HE) × 3 paired seeds
(9 runs). Seed count rule (pre-registered): extend to 5 paired seeds iff
Pilot paired SD implies 3-seed CI half-width > 0.7 pt on the compositional
primary (half-width = t₀.₉₇₅,ₙ₋₁ · SD/√n; capped at 5, costed below).

| Tier | Per run (GPU0 MEASURED rate / H100 EST) | 9 runs | 15 runs (5 seeds) |
|---|---|---|---|
| Reduced 3.83B (467,530 steps) | 134.3 h / 9.9 h | 1,209 GPU0-h / 89 H100-h ($239–390) | 2,015 GPU0-h / 149 H100-h ($400–652) |
| Chinchilla 12.24B (1,494,650 steps) | 429.3 h / 31.6 h | 3,864 GPU0-h / 284 H100-h ($765–1,248) | 6,440 GPU0-h / 474 H100-h ($1,275–2,081) |

Tier decision (DECISION): Phase 2 runs at the tier *selected for launch*.
A reduced-tier pass licenses ordering only for a reduced-tier launch;
extrapolation to Chinchilla is labeled ESTIMATE, not MEASURED, because
P2-style phase effects are token-count-dependent. If launch tier is
Chinchilla, Phase 2 at Chinchilla is the decisive test and the reduced
tier is skipped as a confirmatory tier (pilot already screened at 138M).

Watchdogs: W1/W2/C1 from `FIRST-MODEL-RECIPE.md` §4–5 armed identically in
every arm. Divergence rule (DECISION, from the THREE-BLOCK B-seed2 explosion
precedent): a diverged seed (non-finite loss or W1 abort) is reported, not
silently rerun; paired diffs use surviving seeds with n printed; an arm
with >1/3 diverged seeds is rejected regardless of means (homogeneous-batch
arms are the divergence risk — this is part of what is being tested).

## 6. Endpoints, power, and verdict rules (frozen before Phase 1)

**Primary endpoint:** compositional aggregate = mean of the three domain
exact-match/resolved rates in `FIRST-MODEL-RECIPE.md` §3 step 5 (math
depths 6/8, agent held-out cells, text-fact held-out pairs), scored on
**EMA (average) weights on reload** at the final checkpoint. Secondary:
same on live weights; random-heldout BPB (own-manifest denominator, live +
EMA); intermediate-checkpoint compositional (100k steps @600M / pilot
equivalent) — phase-effect diagnostic, never a stopping basis; post-S1-SFT
compositional + agent 50-task gate (does any base effect survive the fixed
SFT recipe? reported, not gating adoption at Phase 1).

**Eval sizes (DECISION):** item-level noise must not swamp a 1 pt effect.
Unpaired, detecting ±1 pt at p≈0.2 needs ~12,300 items/domain (SE-diff
target 0.01/1.96); paired (same items, all arms — McNemar-style on
discordant pairs) needs far fewer, but the *seed*-level CI is the binding
constraint (§5 seed rule). Floors: math ≥4,096 items (procedural, depths
6 and 8 balanced), text-fact ≥4,096 pairs (after the pending build),
agent ≥512 held-out **cells** (combinations of file×op×leaf×phrasing from
the generator — cells, not the 50 current task identities; at n=50 the
single-rate SE is ±5.7 pts, which cannot adjudicate a 1 pt claim).
Random BPB heldout ~8M tokens as already specified.

**Adoption rule for an order arm (all must hold, Phase 2, vs O-RND):**
1. Compositional paired-mean diff ≥ +1.0 pt, 95% CI (paired t over seeds)
   excludes 0.
2. No single domain regresses > 2.0 pts (paired mean).
3. Random BPB diff ≤ +0.01 (non-inferiority, same rule as promotion).
4. Direction check: winner beats its reverse falsifier by ≥1.0 pt paired
   mean. Failure of (4) with (1)–(3) passing = blocking effect, **not**
   adopted as curriculum (recorded as a heterogeneity finding; any
   follow-up is a batch-composition spec, not this line).

**Close rule (thesis confirmed):** best O arm's Phase-2 (or Phase-1, if
Phase 2 never runs) upper 95% CI bound < +1.0 pt **and** BPB diff within
±0.01 ⇒ equivalence at the adoption threshold ⇒ adopt O-RND shuffle for the
600M launch, close classical difficulty ordering, record in
`NEGATIVE_RESULTS.md` with the paired numbers. A Phase-1 pass that fails
Phase 2 closes identically (pilot effects do not transfer — that *is* the
thesis, P2's scale-shrinkage made concrete).

**M-STAGE verdict:** same adoption rule vs O-RND (direction check n/a);
a pass feeds the BET-A2 slot as a recorded variant with its staged shares,
not as a curriculum claim.

## 7. Builder invariants (assert-or-fail, checked in Phase 0)

1. Doc-hash multiset identical across all arm bins; per-source and
   per-source×decile **token** totals identical across O arms and M-STAGE.
2. Difficulty arms: per-10%-window source shares within ±0.2 pt of global
   shares; window mean difficulty monotone (O-EH ↑, O-HE ↓) or flat (O-RND)
   — printed per arm, asserted within tolerance.
3. M-STAGE: window source shares match the frozen staged table; window
   mean difficulty flat (asserted — if it drifts, M-STAGE is secretly an
   O arm and the run is void).
4. Heldout disjointness unchanged (existing dedup vs heldout manifest);
   difficulty scoring never touches heldout docs (D-0 sample aside, scored
   by the proxy, not trained on).
5. Tokenizer/bin format identical to launch path (`uint16`, 64k B,
   pack_docs=4 geometry preserved — doc order in bin = training order).

Implementation note: this needs a doc-indexed intermediate (doc table with
source, decile, offset/length) that the current single-bin launch path does
not have. Build cost **UNKNOWN** (person-days); measurement that fills it:
the Phase 0 build itself. No arm runs on a hand-rolled shuffle script.

## 8. Risks and honest limitations

- **Pilot→600M transfer is the whole question** and cannot be assumed in
  either direction: P2 (effects shrink with scale) and P1's warmup result
  pull opposite ways. Phase 2 exists precisely because Phase 1 cannot
  settle adoption.
- **Difficulty ≠ learnability**: D-0 validates proxy-NLL correlation for a
  *fixed* proxy; a doc hard for the proxy at init may be easy at step
  500k. Static ordering is what is tested (dynamic/model-based curricula
  are a different, adaptive intervention — P4's confound warning).
- **Text-fact eval build is pending** (`FIRST-MODEL-RECIPE.md` §3 step 5).
  Phase 1 cannot start on a two-domain primary; if the build slips, the
  primary is re-registered as math+agent with text-fact secondary — before
  any run, in writing, not after seeing numbers.
- **H100 rates are ESTIMATE**: if P10 shows stack MFU on H100 far below
  40%, Phase 2 at Chinchilla on rented hardware reprices (×0.8–1.21 band in
  `FIRST-MODEL-RECIPE.md` §2 covers MFU 33–50% only). GPU0-measured rates
  are the fallback planning numbers.
- **Three paired seeds is thin** for a 1 pt claim if paired SD is large;
  the §5 extension rule (to 5 seeds) is pre-registered so the choice cannot
  be negotiated after results.
- **What this spec would miss**: generative curricula (P7) and
  model-adaptive sampling (P4) are real alternatives that this A/B does not
  test. Closing classical ordering closes *sorting the harvested corpus*,
  nothing else. The reopening path, if wanted, is a generator build for
  the math/agent slices with grade/depth progression written into the data
  — costed separately, gated like counterfactual transforms (A-0).

## 9. Decision summary

| Outcome | Action |
|---|---|
| Phase 1: all O arms within ±1 pt equivalence | Close line. Launch uses O-RND. Record negative result with paired CIs + shuffle SD. |
| Phase 1: an O arm passes gate; Phase 2 confirms (all §6 rules incl. direction) | Adopt that arm's ordering for the 600M launch bins (builder already emits it); M-STAGE/BET-A2 decided separately. |
| Phase 1 pass, Phase 2 fail | Close line (scale-shrinkage). O-RND launches. |
| O-EH ≈ O-HE > O-RND | Blocking/heterogeneity effect. No curriculum adoption; finding recorded. |
| Only M-STAGE passes | Adopt staged shares via BET-A2 slot; difficulty ordering closed. |
| D-0 fails globally | Stop before training. Difficulty is not measurable with cheap proxies on this mix; redesign metric or close. |

Default if this spec is never run: **O-RND (shuffle)** — which is also the
thesis's prediction. The burden of proof sits on order, at 138M first
(231 GPU0-h to screen) and at 600M only for a survivor (284 H100-h ESTIMATE
at Chinchilla tier). Prove otherwise, or close.

---

Reproduce cost arithmetic: hours = 6·N·D/(rate·3600 s), rates GPU0
29.10e12 / H100 395.6e12 FLOP/s (`FIRST-MODEL-RECIPE.md` §2); N=191,351,292
(pilot, per `FIRST-MODEL-RECIPE.md` §2 fn.1) and 612,208,334 (600M built,
§2 meta-build). Papers: P1 arXiv:2506.11300, P2 arXiv:2601.21698, P3
arXiv:2511.18903, P4 arXiv:2510.19099, P5 arXiv:2603.27226, P6
arXiv:2509.24356, P7 arXiv:2612.04319.
