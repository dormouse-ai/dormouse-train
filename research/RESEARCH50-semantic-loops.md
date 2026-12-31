# RESEARCH50 — Semantic intermediate supervision revival: per-pass targets done right

**Date:** 2026-12-13. **Role:** RESEARCHER R14 (read-only research; this file is the only write).
**Labels:** [L] local doc read this session · [P] primary paper · [A] arithmetic · [OPEN].

## 0. Verdict in one paragraph

S1 failed not because per-pass supervision is wrong, but because the S1 operationalisation
asked one shared block, with no pass-index signal, to be two different functions at once
("increment" at passes 1–3, "stay at final" at passes 4–8), trained only on depths 1–3 so
the increment rule was never supervised where it is tested (passes 4–6 at depth 6), and
scored through a single shared head whose state representation at pass 1 does not linearly
contain `partial_1` at all [L: SEMANTIC-LOOP.md:142-159]. A revival is worth exactly one
experiment, and only with all four defects fixed together: per-pass heads, a pass-index
signal, depth-matched training with `p > depth` losses masked (no stay-supervision), and a
curriculum that installs `partial_1` before any chaining is demanded. If that arm still
aligns at ≤.10, the supervision-shape hypothesis is dead and the remaining live form is
externalised partials (scratchpad input), not a better loss.

## 1. What S1 actually showed (local record)

Harness: chained arithmetic in Z_64, train depths 1..3, test exact-value at depths 2/3/6/8,
P=8 passes, d=160 B-none block (`h_p = Block(h_{p-1}+x)`, no post-LN), 4000 steps, seed 0;
chance 1/64 = .0156 [L: SEMANTIC-LOOP.md:5-11, 21-27].

| result | value | reading |
|---|---:|---|
| S1 (SEM) depth-6 alignment, passes 1..8 | .044/.050/.048/.020/.030/.028/.042/.052 | ≤.052 everywhere; majority baselines .028–.046 [L:86, 142-144] |
| S1 depth-6 semantic read (.028) vs S0 (.060) | S0 wins | gate 1 (≥.50) FAIL by wide margin [L:136-139] |
| First-wrong partial at depth 6 | k=1 in 95.6% (S1), 98.4% (S0) | chain never starts; not a mid-chain break [L:92-95, 144-145] |
| Pass-1 train CE | 2.19 (S1) vs .62 at passes 5–8 | one block application cannot read `partial_1` at ANS [L:108-111, 147-149] |
| Linear probe on S0 states, depth-6 | ≤.048 vs majority .028–.046 | partials not linearly present in states at any pass [L:100-103, 150-151] |
| S1 pass-8 seen depths | d2 .862 vs S0 .784; d3 .482 vs .428 | only positive signal; single seed, mechanism cannot be alignment [L:168-173] |
| S3 adapters / S2 tape | 1000 steps only, indistinguishable from S0 | NOT-TESTED-AT-SCALE [L:121-132; EXPERIMENTAL-TECH-SPECS.md:237-241] |

The doc's own diagnosis, which this revival adopts as the defect list [L:153-159, 175-184]:
(a) pass-1 readability of `partial_1` through one shared block application;
(b) target conflict across passes for the same shared block with no stage signal;
(c) passes 4–8 (target = final on every training row, depth ≤3) dominate the gradient.
Plus, stated in Limitations [L:195-200]: (d) S1 has no pass-index signal by spec, and
(e) "increment" is only ever supervised at passes 1–3.

Two neighbouring local results bound the design space:

- **Sudoku loop** [L: SUDOKU.md:3, 13-15]: per-pass CE vs full solution with the *current
  grid externalised as the next pass's input* (scratchpad = full state) still sat at its
  own-prediction fixed point (cell acc flat .4809 at every pass, conf≥.85 fraction 0.000) —
  but at 120 steps × bs32 (<1 epoch), so it shows undertrained externalisation fails too,
  not that externalisation fails.
- **LOOP-INJECT iter3** [L: LOOP-INJECT.md:250, 273-276]: B-none (residual + injection +
  no post-LN) reaches d2 .773 / d3 .377 seen-depth but d6 .047 — seen-depth learning and
  depth generalisation dissociate completely; no form fixed depth generalisation.
- **Production per-pass loss** [L: LOOPS-LITERATURE.md:69, 73]: per-pass supervision on web
  text bought 0.0023 BPB for 13% throughput; Ouro's version needs gates + entropy, not a
  loss at every pass. The per-slice machinery exists (`chunked_slice_loss`,
  train/src/dormouse_train/model/loss.py:134-145); what is missing is per-pass *targets
  that differ*. A `loop_stagger` flag exists only in the wt/infra-pr1 worktree
  (tests/test_loop_stagger.py:32-33), not in train/ [OPEN: not verified in train/src].

## 2. Why process supervision binds elsewhere, and what transfers

Primaries read locally are marked [L]; IDs from the literature are marked [P] (arXiv API
timed out this session; abstract-level claims below are the standard published results —
verify before external citation).

- **Lightman et al. 2023, "Let's Verify Step by Step" (2305.20050)** [P]: human-labelled
  per-step correctness (process reward, PRM800K) beat outcome-only supervision on held-out
  MATH. Transfer: the binding signal is *per-step*, not just final — but their steps are
  explicit text the model itself produced, i.e. externalised. Our S1 analogue kept steps
  latent inside one residual stream at one position; that is the gap, not the idea.
- **Uesato et al. 2022 (2211.14275)** [P]: process supervision helps on GSM8K-style tasks,
  with verifier-hacking caveats. Transfer: per-step labels must be *grounded* (derived
  from executed computation), not self-judged. Chained-arithmetic partials are grounded
  by construction — S1 already satisfied this; it failed on (a)–(e), not grounding.
- **Wang et al. 2023, Math-Shepherd (2312.15627)** [P]: automatic process labels =
  Monte-Carlo completion potential of a step (would a rollout from here succeed?).
  Transfer: this is the "probe-aligned label" idea in RL form — a step label is only as
  good as its measurability from the state. Section 3 turns this into a pre-flight gate.
- **Gloeckle et al. 2024, multi-token prediction (2404.19737)** [P]: several heads at
  graded future horizons, each with its own depth embedding, trained jointly. Transfer:
  the direct precedent for *per-pass heads* — head_p is a horizon-p head, not the shared
  final head read early. S1 scored every pass through the one final head; MTP's whole
  point is that horizon-k prediction needs horizon-k parameters.
- **Hao et al. 2024, Coconut (2412.06769)** [P/L: LOOPS-LITERATURE.md:24, 53]: last hidden
  state fed back as the next input embedding, trained with a **multi-stage curriculum**
  that progressively replaces CoT tokens with latent thoughts. GSM8K 34.1 vs CoT 42.9,
  ProsQA 97.0 vs 77.5 (local record). Transfer: (i) curriculum of partial answers —
  explicit intermediates first, latent later; (ii) the partial is *fed back as input*,
  externalised into the next step's input, not left implicit in the stream.
- **Deng et al. 2023, graduated CoT internalisation (2405.14838)** [P]: explicit CoT
  removed token-by-token over training; the model internalises steps it could previously
  do explicitly. Transfer: same curriculum shape as Coconut, independent confirmation
  that "install the readable step, then fade the scaffold" is the working order.
- **Lee et al. 2015, deeply-supervised nets (1409.5185)** [P]: auxiliary classifiers on
  intermediate layers, each with its own head, improve the shared trunk. Transfer:
  per-pass aux heads are deep supervision along the *pass* axis; the aux head exists to
  shape h_p, and must be able to decode its target from h_p (defect (a) is exactly a
  DSN head that cannot decode).
- **Dehghani et al. 2019, Universal Transformer** [L: LOOPS-LITERATURE.md:16]: fixed time
  embedding P^t added every step makes the step pass-dependent. **Ouro (Zhu et al.
  2025)** [L:19, 35]: per-loop LM heads + exit gates + entropy regulariser — "the gate
  decides which depth should be predictive". **Relaxed Recursive (Bae et al. 2025)**
  [L:25]: per-pass LoRA recovers much of the tying gap. **Huginn (Geiping et al. 2025)**
  [L:18, 36]: randomised depth + truncated BPTT, no per-pass loss. All three are the
  published fixes for defect (b); S1/S3 tested none of them at scale together.

## 3. The revival design: supervision that binds

Five components, each answering one defect from §1. All five ship together in the decisive
arm; ablating them one at a time is the follow-up, not the first run (S1's lesson: fixing
one defect while leaving the others reproduces the null and teaches nothing).

**D1 — Per-pass aux heads (fixes (a), MTP/DSN/Ouro precedent).** head_p : Linear(d, vocab)
per pass p=1..P, untied, trained only on horizon p (`partial_p`). The final answer is read
from head_depth, not from a shared head at pass 8. Init: all heads = final head (step-0
parity with S1, checkable exactly as S2/S3's selfcheck did [L: SEMANTIC-LOOP.md:64-66]).
Aux-head cost at P=8, d=160, vocab 64: trivial in the harness; at production scale it is
P×d×vocab — gate it behind the harness result before paying it in train/.

**D2 — Pass-index signal (fixes (b), UT/Ouro precedent).** Learned pass embedding e_p
(zero-init, so step-0 parity holds) added to the injected input each pass:
`h_p = Block(h_{p-1} + x + e_p)`. Zero-init is load-bearing: it makes the S4 arm a strict
extension of S1 whose first gradient step is identical, so any gain is attributable.

**D3 — Depth-matched training, no stay-supervision (fixes (c)+(e)).** Train chain depths
sampled 1..P (P=8), not 1..3. Loss mask: pass p contributes only where p ≤ depth. Passes
beyond depth receive **no** loss — neither "increment" nor "stay" — and a separate halt
head is supervised at p=depth (binary: stop here). This removes the contradiction at the
root: the block is never asked to stay, and increment is supervised at every pass that
will be tested. Depth-6 generalisation then becomes interpolation inside the trained
range; true extrapolation (train ≤6, test 8) is reported as its own row, not conflated.

**D4 — Curriculum of partial answers (fixes (a) ordering, Coconut/Deng precedent).**
Depth cap grows over training: steps 0–25% cap=1 (only `partial_1` demanded; pass-1 CE
must fall before chaining starts), then cap=2, 3, … doubling to P by 75%, full range for
the last 25%. Gate inside the run: if pass-1 CE has not fallen below 1.0 by the end of
stage 1, the run is already falsified at defect (a) — stop and report, do not spend the
remaining steps. Rationale: S1's pass-1 CE stuck at 2.19 because depth-2/3 rows demanded
composition through a pass-1 state that could not yet represent `partial_1`; the
curriculum makes the readable-step-first order explicit.

**D5 — Probe-aligned targets (the pre-flight gate).** Before any training arm runs, verify
the targets are decodable: teacher-force a reference computation (run the block with the
true partial fed back as the ANS-position input each pass — the oracle trace), collect
h_p, fit a linear probe per pass on a train split, score on held-out chains. **Gate: probe
accuracy ≥ majority + 10 pts at every pass 1..P.** S1's probe was ≤.048 vs majority
.028–.046 on *unforced* states [L:100-103] — that probe measured the trained model, not
target decodability. D5 measures the target side: if even oracle-forced states do not
linearly contain `partial_p`, the block/harness geometry (single ANS position, d=160) is
wrong and no loss shape fixes it — redesign the readout position before training. This is
Math-Shepherd's lesson operationalised: labels must be measurable from the state.

Explicitly **not** in the design: tape (S2, untested at scale, keep as later ablation),
per-pass adapters (S3 — becomes arm S5, §4), spectral cap and post-LN (LOOP-INJECT showed
no-LN residual+injection is the working form [L:273-288]).

## 4. Decisive experiment spec

Harness: `train/tools/semantic_loop_proto.py` as-is (Z_64 chains, d=160 B-none, P=8,
batch 64, lr 3e-3 cosine, eval n=500/depth, `Random(777000+depth)` eval sets) [L:
SEMANTIC-LOOP.md:3-11]. Extensions needed in the proto only (no production code):
per-pass heads, zero-init pass embedding, depth sampling 1..8 with p≤depth loss mask +
halt head, curriculum depth-cap schedule, oracle-forced probe (D5), shuffled-target
control arm.

| arm | form | question it answers |
|---|---|---|
| S0 | existing control (final CE every pass) | reference |
| S1 | existing SEM (shared head, depths 1..3) | rerun reference at seeds 0,1 for same-protocol comparability |
| S4 | **D1+D2+D3+D4** (heads + e_p + depth-matched/masked + curriculum) | the revival claim |
| S5 | S4 + per-pass rank-8 FFN adapters (S3 form, at scale this time) | does conflict relief (b) need parameters, or was signal enough? |
| S6 | S4 + externalised partial: argmax(partial_p) token embedding fed back as ANS input next pass (teacher-forced on train, free-running on eval) | if latent binding fails, does externalising the step (Coconut/Sudoku form) bind? |
| S7 | S4 with shuffled partial targets (permute partial labels within batch) | negative control: alignment must collapse to chance, proving causality |

Protocol: 4000 steps, seeds 0 and 1, all arms (prescribed protocol that S1's run could only
partially complete [L:227-235]). Metrics per arm: depth 2/3/6/8 accuracy under semantic
read (head_depth) and pass-8 read; depth-6 alignment curve passes 1..8; first-wrong-partial
distribution; per-pass train CE; D5 probe accuracies (pre-flight, seed 0).

**Gates (pre-registered, from EXPERIMENTAL-TECH-SPECS verifier [L:247-253] plus milestones):**

1. Pre-flight (D5): oracle-forced probe ≥ majority + 10 pts at every pass. Fail ⇒ stop,
   redesign readout; do not train.
2. Stage gate (inside S4/S5/S6): pass-1 CE < 1.0 at end of curriculum stage 1 (step 1000).
   Fail ⇒ defect (a) persists even with heads+curriculum; report and stop that arm.
3. Seen-depth binding: alignment at depth 3 ≥ .80 at step 4000 (the `verify/semloop/`
   predicate PASS threshold). Fail ⇒ supervision still does not bind where it is trained.
4. **PASS (adopt for real-model A/B): alignment ≥ .80 at depth 6, passes 4–6, AND final
   depth-6 accuracy ≥ .30**, both seeds, S7 at chance.
5. **Kill permanently:** S4 and S5 alignment ≤ .10 at depth 6 (the EXPERIMENTAL §10 kill
   line [L:252-253]) ⇒ supervision shape alone does not ground states; only S6
   (externalised) may continue, and only if it passes gate 4.

Wall: completed S1@4000 took 397 s and S0@4000 322 s under heavy machine load (load 19–49
on 20 cores) [L:237-241]; the full prescribed protocol was estimated ≈1.5 h at that
contention [L: EXPERIMENTAL-TECH-SPECS.md:251]. Budget ≈2 h CPU for 6 arms × 2 seeds,
or run on GPU if free (harness is device-agnostic; S1 ran CPU-only by choice [L:3]).

**What each outcome means.** S4 passes ⇒ per-pass supervision was right, S1's form was
wrong; next step is a real-model A/B (per-pass heads + masked stagger targets in train/,
iso-FLOP vs final-only loop, BPB + depth-probe). S4 fails but S6 passes ⇒ steps must be
externalised tokens (scratchpad/latent-feedback), and the LM integration is Coconut-form,
not loss-form. S4/S5/S6 all fail gate 3 ⇒ the single-block shared-weight loop cannot carry
an increment operation read at one position at this scale; close the semantic-loop line
and do not re-open without a different carrier state (tape/RTI form, already
REJECTED-MEASURED separately [L: EXPERIMENTAL-TECH-SPECS.md:257-279]).

## 5. Risks and honest limits

- **Harness ≠ LM.** Even a clean S4 pass shows binding on Z_64 chains with grounded
  partials. Web-text partials do not exist; production transfer needs a *derived* partial
  (e.g. MTP-style future-token horizons, or self-generated intermediate tokens), which is
  a new design problem, not a port. The production form of D3 (mask + halt) also needs the
  stagger machinery that currently exists only in wt/infra-pr1 [OPEN, §1].
- **Seed count.** S1's only positive signal (pass-8 seen-depth +.078 d2) is single-seed
  [L:170-173]; this spec runs 2 seeds because the prescribed protocol did. Two seeds
  resolve ~4 pt gaps at n=500 (~2 SE); treat anything under that as noise.
- **Curriculum confound.** D4 changes both target alignment and difficulty order; if S4
  passes, a follow-up ablation (S4 without curriculum, depth-matched only) is needed to
  price each component. The decisive run deliberately does not ablate — S1 showed
  one-defect-at-a-time testing reproduces nulls.
- **S6 teacher forcing.** Train/eval mismatch (forced vs free-running partials) can inflate
  S6; the gap between forced-pass alignment and free-running final accuracy must be
  reported, not hidden.

## 6. Sources

Local (read this session): `train/research/SEMANTIC-LOOP.md` (S0–S3 results, gates,
reproduction) · `train/research/EXPERIMENTAL-TECH-SPECS.md` §10 (verifier + kill line) ·
`train/research/LOOP-INJECT.md` (B-none form, iters 1–6) · `train/research/SUDOKU.md`
(externalised-grid loop, undertrained) · `train/research/LOOPS-LITERATURE.md` (UT, Huginn,
Ouro, Coconut, Relaxed Recursive, Parcae as published) · `train/src/dormouse_train/model/loss.py:134`
(per-slice loss machinery) · `wt/infra-pr1/tests/test_loop_stagger.py` (stagger flag,
worktree only).

Primary papers cited: Lightman et al. 2023 (2305.20050) · Uesato et al. 2022 (2211.14275) ·
Wang et al. 2023 Math-Shepherd (2312.15627) · Gloeckle et al. 2024 MTP (2404.19737) ·
Hao et al. 2024 Coconut (2412.06769) · Deng et al. 2023 (2405.14838) · Lee et al. 2015
DSN (1409.5185). arXiv lookup timed out this session; treat IDs as [P]-from-literature
and re-verify before external use. Numbers attributed to Coconut/UT/Ouro/Huginn above are
from the local literature doc, which read the primaries directly.
