# R50 — Derivation-trace training at scale: teach search, not instances

Source: `LOGIC-GAMES.md` v1. Backbone d192/4L/1.86M, 1200 inst/family, 1200 steps × batch 32
(~32 epochs), train loss 0.000 in every arm, eval at/below majority, `cert-valid|correct`
0% (ENT, KK), 47.7% rand / 0% comp (SAT). This design keeps the v1 checkers/generators and
replaces answer-only / answer+cert training with supervised derivation traces, fresh-instance
streaming, and a holdout protocol that separates symbol grounding from combinatorial search.

## 0. Diagnosis the design must fix

1. **Memorization was guaranteed:** 1200 instances seen ~32×. Loss 0.000 is the expected
   endpoint, not learning. Any bigger epoch count on a fixed set repeats this.
2. **Certificates were guesses, not derivations:** ENT CERT cited premise indices without
   emitting the steps they license (0% valid even when the VALID/INVALID answer was right);
   SAT CERT emitted a bare assignment (29.9% verified rand, 0% comp); KK CERT emitted
   per-statement truth tokens but no elimination logic (0% valid).
3. **Collapse:** ENT CERT predicted VALID 300/300; SAT DIRECT predicted UNSAT 300/300 comp.
   No per-instance evidence was required before the verdict token.
4. **Confounded splits:** v1 comp held out *tokens* (ENT/KK names M16–31 never trained;
   SAT n=9–10 with PV8–9 unseen, and 98% SAT by construction). Grounding failure and
   search failure were indistinguishable, and SAT comp accuracy was majority-dominated.

## 1. Principles (all families)

- **P1 Fresh stream, one pass.** Generator on-the-fly, seeded RNG; an instance (by canonical
  structural hash) is never repeated in training. No epochs. Train loss will not reach 0;
  if it approaches ~0, the stream is leaking repeats — stop and audit, do not celebrate.
- **P2 Canonical trace.** Every instance has exactly one gold trace, produced by the checker
  solver with deterministic tie-breaking (fixed rule/heuristic order, premise/clause scan
  order = input order). Unique trace = unique supervision target; no multi-target noise.
- **P3 Renaming + shuffling augmentation per instance.** Permute symbol names (M/P/V/k),
  shuffle premise/clause/statement order, inject 0–4 distractors. Trace is recomputed after
  augmentation, so citations always refer to the presented input. Memorized index patterns
  become useless; only the algorithm survives.
- **P4 Evidence before verdict.** The answer token is the *last* token, emitted only after a
  complete, checker-replayable trace. Training loss on the verdict alone is banned.
- **P5 Step-weighted loss.** Mask input tokens. Weight rule/decision tokens and derived-tuple
  tokens ×3, copied premise tokens ×1 (copying is easy; choosing the licensed step is the
  skill). EOS ×1.
- **P6 Counterfactuals at scale.** ≥20% of the stream is paired: one token-level change that
  flips the verdict (ENT premise swap, SAT one literal flip, KK one statement swap). Pairs
  share everything else. Pair-consistency is trained, not just measured.
- **P7 Curriculum by depth, reported by depth.** Train depth/n/k in a band; evaluate in-band
  and one step beyond (length extrapolation) as *separate* rows. Never mix into one comp number.

## 2. Trace formats

Vocabulary extends v1's 142 tokens only with step markers (`S`, `R#` reused, `=>`, `DEC`,
`UNIT`, `CON`, `BT`, `CAND`, `KEEP`, `ELIM`, `ANS`). All other tokens identical to premises.

### 2.1 ENT — minimal forward proof chain; exhaustive closure for INVALID

VALID: emit only the steps of a minimal proof, topologically ordered:

```
S1 R1 2 5 => ALL P3 P7      (premises 2,5; rule R1 in v1 numbering)
S2 R4 0 S1 => IS M4 P7
ANS VALID 0 2 5             (cert = premise indices actually used; minimality enforced)
```

INVALID: the asymmetry in v1 (`cert=NONE`, checker-side brute force only) is removed.
Emit the full forward closure in canonical order (rule order R1–R9, scan order within rule):

```
S1 R1 .. => ALL ..
...
ANS INVALID NONE            (verdict licensed iff conclusion tuple ∉ emitted closure)
```

The checker re-emits the closure and compares line-by-line (set equality + order). INVALID
becomes a falsifiable, model-produced proof of exhaustion, bounded because predicates ≤16
and premises ≤8 in the training band. Distractor premises appear in input, never in S-lines
for VALID; for INVALID they may appear in closure lines only if a rule actually fires.

Why forward, not backward: the closure is small at this scale, forward chaining needs no
goal-decomposition search, and the INVALID trace is the same procedure continued — one
algorithm for both verdicts, which is exactly what a single procedure learner needs.

### 2.2 SAT — DPLL trace (primary), assignment-with-witnesses only as the SAT leaf

Bare assignment emission (v1 CERT) made the model search silently in one forward pass.
The trace externalizes the search. Deterministic DPLL:

- Branch heuristic: first unsatisfied clause (lowest clause index); branch on its first
  unassigned literal; try the polarity satisfying that clause first.
- Unit propagation: scan clauses in input order, repeated to fixpoint, before each decision.

```
DEC V3=T clause4
UNIT V5=F clause9
UNIT V1=T clause2
DEC V7=F clause11
CON clause6
BT V7 clause6        (flip V7, re-propagate; backtrack prefix re-emitted, never edited)
...
SAT V1=T V3=T ...    (leaf: full assignment)
CHK c0 lit=.. c1 lit=.. ...   (per-clause witness literal; skipped clauses are a checker fail)
ANS SAT
```

UNSAT: the trace is a closed binary tree ending in `ANS UNSAT`; checker replays every
DEC/UNIT/CON/BT and verifies no branch is missing and no conflict is spurious. There is no
`NONE` escape. Lines capped at 256; instances whose gold tree exceeds the cap are excluded
from training (counted and reported — exclusion rate is itself a reported number, gate ≤5%).

Duplicates from backtracking are re-emitted verbatim (append-only scratchpad): the model
never edits its own history, so trace validity is a pure prefix replay.

### 2.3 KK — candidate-elimination trace (exhaustive role search made visible)

v1 CERT emitted statement-truth tokens and still scored 0% validity: truth values without
the elimination they feed are decoration. Replace with elimination over all 2^k role
assignments in lexicographic order (k≤4 in-band ⇒ ≤16 candidates; k=5 is the extrapolation
row, 32 candidates):

```
CAND KKNK
S0: stmt(kknk-says-..)=T role=K match
S1: stmt(..)=F role=N mismatch ELIM S1
KEEP KNNK ... (surviving candidate lines all match)
ANS KNNK
```

Each `CAND` line-pair evaluates every statement's truth *under that candidate* and compares
it to the speaker's hypothesized role. `ELIM <first mismatching statement>` cites the exact
witness. Exactly one `KEEP` must survive (generator already enforces unique solution);
`ANS` copies it. For k=5+ the same format scales linearly in candidates — if traces exceed
the line cap, switch the gold generator to DPLL-style branching over speakers (same line
grammar, `DEC speaker=K/N`) and record the switch; do not silently truncate.

This teaches search (systematic candidate enumeration + witness citation) and grounding
(statement truth evaluation) as separate, separately-checkable line types.

## 3. Data design at scale

| family | stream size (unique inst.) | band | held extrapolation |
|---|---|---|---|
| ENT | 2,000,000 | premises 3–6, chain depth 1–3, distractors 0–4 | depth 4–5 |
| SAT | 1,000,000 | nvars 5–8, clauses/n ∈ [2.0, 4.2] mixed planted+uniform | nvars 9–10 |
| KK | 1,000,000 | k=3–4, all 9 statement templates | k=5 |

- SAT balance is *constructed per nvars bucket*: 50% SAT / 50% UNSAT at every size
  (quota by offline brute force, as in v1, but enforced per bucket). This fixes the v1 flaw
  where comp was 98% SAT and accuracy meant nothing.
- ENT balance 50/50 VALID/INVALID per template; KK templates uniform, solutions uniform over
  role patterns (no positional prior to collapse onto — v1 KK rand 2–4% was below even
  independent-role chance, i.e. binding absent, not biased).
- Every instance carries: canonical structural hash (collision across splits = fail, audited
  pre-training), template id, depth/n/k, gold trace, verdict.
- Curriculum: first 10% of stream at minimum depth only (rule grounding), then full band.
  No instance-level repetition at any phase.
- Phase 2 (only if Phase-1 gates pass, §5): DAgger-style correction — run the trained model,
  take its first illegal step, construct a training example whose input prefix is the model's
  own valid prefix and whose target is the gold continuation from that state (state = trace
  prefix, solver resumes). ≤20% of phase-2 stream. This attacks exposure bias, the known
  failure mode of pure teacher forcing on long traces.

Token budget sanity: mean trace lengths ~15 (ENT VALID) / ~40–120 (SAT) / ~40 (KK) lines;
total training tokens ≈ streams' instantiated tokens, dominated by SAT. If SAT trace tokens
exceed 60% of budget, cut SAT stream before cutting trace completeness — a truncated DPLL
tree teaches guessing branches.

## 4. Combo-holdout protocol: grounding separated from search

Four evaluation rows per family, all with seen *tokens* except the last:

| row | what's held out | diagnoses |
|---|---|---|
| R0 rand | nothing (fresh instances, seen combos) | procedure learning |
| R1 combo | unseen (name×predicate) / (var×clause-pattern) / (speaker×template) *combinations*; every token seen ≥500× in other combos in train | **binding/grounding** |
| R2 depth | depth+1 or nvars+2 or k+1, combos seen | **search/length extrapolation** |
| R3 lexical | unseen tokens (v1-style comp) | vocabulary grounding only — reported, never gated |

Construction of R1: enumerate the combo space, hold out a random 15% of combos entirely from
the training stream (audited: zero training instances realize a held combo), generate R1 only
from held combos. R0/R1/R2 share generator parameters otherwise. This is the split v1 lacked:
v1 comp conflated R1+R2+R3.

Plus two invariance evaluations on R0/R1 instances:

- **Rename invariance:** permute all symbol names; verdict must match and the trace must be
  the isomorphic image of the original trace (checker compares structure, not surface).
- **Counterfactual pairs:** the paired flip (§1 P6); both verdicts must be correct *and*
  differ appropriately (both traces valid under their own instance).

## 5. Decisive gates (trace validity first; accuracy second)

All gates on free-running generation, greedy decode, checker replay of emitted traces.
Any gate failure = no claim for that family. Thresholds are pre-registered here.

| gate | metric | pass |
|---|---|---|
| T1 step validity | fraction of traces with zero illegal steps (premise exists, rule licensed, tuple/assignment/truth correct, deps ordered, no invented symbols) | ≥95% R0, ≥90% R1 |
| T2 cert-valid \| correct | correct verdict **and** replay-valid trace (ENT minimal cert; SAT witnesses/tree closed; KK unique KEEP) | ≥90% R0 and R1 (v1: 0% / 0% / 47.7%→0%) |
| T3 accuracy | R1 ≥ majority + 20pts and R1 ≥ R0 − 10pts (balanced SAT: majority = 50%) | per family; KK exact-match ≥70% R1 |
| T4 pair consistency | counterfactual pairs both-correct | ≥80% (v1: 1.5% DIRECT / 0.0% CERT) |
| T5 rename invariance | isomorphic verdict+valid trace under renaming | ≥95% |
| T6 no collapse | predicted verdict rate within 15pts of gold base rate, per row | mandatory |
| T7 trace necessity | answer accuracy of trace-arm minus no-trace arm (same stream, verdict-only loss) on R1 | ≥30pts, and no-trace arm ≤ majority+10pts |

T7 is the kill-switch for the whole thesis: if verdict-only training on the *same fresh
stream* matches the trace arm, traces are decorative and the claim dies regardless of T1–T3.

Failure reading (pre-committed): T1 fail + T3 pass ⇒ model guesses verdicts, trace is
post-hoc — fix traces, not data. T1 pass (R0) + T1 fail (R1) ⇒ grounding/binding failure —
fix augmentation/R1 exposure, not search. T1 pass R0/R1 + T3 fail R2 ⇒ length extrapolation
only; report as such, do not relax R1 gates. T4 fail alone ⇒ counterfactual stream fraction
too low; raise to 40% before any other change.

## 6. What is deliberately not claimed

- No claim that DPLL-trace SFT scales to industrial SAT (nvars 5–8 procedural competence
  ≠ solver). The claim under test is narrower: externalized derivation traces + fresh-stream
  training turn cert-emission from decoration into a learned procedure, measured by T1–T7.
- R3 (unseen tokens) and R2 (depth+1) are diagnostics, not gates; conflating them with R1
  was v1's measurement bug.
- If T7 fails, the honest conclusion is that at this scale the bottleneck is representation/
  capacity for search, and traces should be dropped in favor of architecture work — that
  outcome is a result, not a failed run.

Files to produce: `tools/logic_traces.py` (extend `logic_proto.py`: trace generators,
checkers as replay functions, streaming sampler, combo-holdout builder),
`runs/logic_traces/{results.json, train.log}` with per-gate numbers, exclusion rates, and
the split-combo audit. No `src/` edits; prototype only, as v1.
