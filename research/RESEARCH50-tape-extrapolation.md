# RESEARCH50 — Tape revival: extrapolation needs a forced walk, not a better lookup

Date: 2026-12-13. Researcher R13. Design-only (no code, no runs).
Question: can a position-free/content-addressed tape generalise exact-match
beyond trained length, or is the in-model tape line correctly closed?

## Bold thesis

**Exact-match length extrapolation fails whenever the tape is a fixed-depth
parallel lookup (content or shift), because reverse/copy at length n needs
O(n) sequential dependent steps and the computation depth does not grow
with n. It succeeds only when (a) the tape is the sole cross-token memory
path, (b) one identical local step (shift by at most one cell, read, emit)
is iterated once per emitted token, and (c) no content-jump shortcut can
replace the walk. Our one measured extrapolation success satisfies all
three; every in-model failure violates at least one.**

## What was measured (evidence base)

1. **The success to replicate.** Standalone 1-GRU + 256-cell tape, sole
   memory path, sequential shift head, curriculum lengths 4–16:
   copy exact 100% @8/16/32, 82.4% @64 (`papers/archive/tape/REPORT.md:10-18`);
   trained on length 8 only: 100/39.5/0% @8/16/32. Reverse: 0% at every
   length, 4000 steps — direction switch never learned. Wall at >4× train
   max is the signature of an algorithm, not a lookup.
2. **Structural defect of the stock in-model tape.** `apply_tape` gives
   each token position its own independent bank and reads back at the same
   weights it just wrote (`TAPE-REVERSE.md:31-43`, `loops.py` shift path).
   No tape operation moves information between tokens; all cross-token
   retrieval is attention. Load-bearing in-distribution (zeroing the read
   costs 0.12–0.18 nats) yet 200/200 @16 → 0/200 @32/64 on copy and
   reverse (`TAPE-REVERSE.md:88-90`).
3. **Shared content tape fixes structure, not extrapolation.**
   `write_sequential` (cell s ← position s) + causal cosine `read_all`
   (`tape.py:134-179`, `_apply_content_tape` in `loops.py:727-772`) at full
   scale (3L/768, 5000 steps): copy 196/197 vs shift 199/197 @16/32,
   reverse 200/200 vs shift 3/9 (single seed, confounded; TF 0.938/0.970 =
   decoding cascade) — `TAPE-PROD.md:27-36,74-84`. Zero-read ablation is a
   **no-op on copy** (196→197): attention carries copy, the read is unused
   there. Extrapolation to 64: exact 0/200 every arm.
4. **Coverage moves the wall; tape form does not.** Trained on 4–32, both
   content-320 and stock pass @32 (189–194/200) and both fail @64/128
   (0/200); content teacher-forced accuracy is higher @64 (copy 0.709 vs
   0.569; reverse 0.565 vs 0.462) but exact stays 0 everywhere
   (`TAPE-REVERSE.md:397-449`). Verdict recorded there: "both arms pass 32
   but fail 64, so the tape mechanism is irrelevant to length
   extrapolation… Stop the tape line." A wall that tracks train-max
   exactly (16→32 when coverage doubles, for both mechanisms) is lookup
   behaviour.
5. **RTI isolates the failure mode.** Single-vector recurrent tape
   interpreter, loop pass = Turing step (`RTI.md:22-39`): content-locate
   learns START/END markers and endpoints are exact to length 96, but the
   relative walk never wins — the walk-vs-locate gate λ→0.04–0.14 (content
   bypass), learned shift is +0.98 for reverse (wrong direction),
   head-position error grows ∝n/4 (3.6@16 → 11.7@48 → 23.4@96), exact 0
   even in-range for copy/reverse; sort 0.778@16 → 0.028@32 (per-token
   errors compound: 0.95³²≈0.19). G1 (reverse48 ≥0.50 ∧ copy48 ≥0.80):
   FAIL, both 0.000 (`RTI.md:112-136`).
6. **Scale was a real but solved defect.** Pre-fix read share was 0.03% of
   state (norm 700 vs 2×10⁶); `Tape.visible(mode="unit")` (`tape.py:91-124`)
   normalises the read to state magnitude (`TAPE-TURING-TRUTH.md:19-55`).
   Fixing scale made the read causal (ablations move) without fixing
   extrapolation — scale ≠ algorithm.

## NTM/DNC lessons, restated against our data

- **NTM (Graves et al. 2014, cited `tape.py:9-12`):** content addressing ×
  location (shift convolution) addressing in one product. Copy
  extrapolates under curriculum when the head walk is the only path;
  reverse/sort do not extrapolate without trace supervision. Fixed-β soft
  addressing blurs as n grows (softmax entropy ↑ with log n) — a
  length-dependent defect of global softmax reads. Our GRU tape is the
  NTM copy result reproduced; our RTI is the NTM reverse result reproduced.
- **DNC** adds allocation + temporal link matrix: it learns binding/
  relations in-distribution, but the links are still a fixed-depth
  parallel read per step. Relation chaining beyond trained length needs
  steps that scale with n, which no parallel-read memory provides.
- **Our addition to the literature record:** (i) a per-position bank is
  worse than blur — it cannot represent cross-token fetch at all;
  (ii) when attention is present, gradient takes the attention shortcut
  and the tape read can be exactly unused (copy ablation no-op at full
  scale) while counters still fire — mechanism-use must be proven by
  ablation, never by counters alone; (iii) content jumps generalise for
  markers/endpoints but actively prevent walk learning (λ→0) — the
  shortcut is not neutral, it is the blocker.

Designs that follow from this (position-free = no absolute index enters
any read/write address as a learned or RoPE quantity):

- **A (primary): forced-walk head, content anchor only at init.**
  Sequential write (cell s ← tanh(add(h_s)), existing `write_sequential`);
  head initialises by content-locating the END marker (learned marker
  embedding, position-free; RTI measured this locate exact to 96);
  thereafter per emitted token: `w ← shift(w, s(h))`, s∈{−1,0,+1} only,
  **λ≡1, no content term at any emit step**; read = gather at head
  (hard one-hot at eval, `tape.py:82-84` exists); emit; repeat. Locality
  per step is length-independent, iteration count scales with n, cost per
  step is local (shift convolution + gather, no global softmax over n —
  no blur growth). This is the already-sanctioned RTI reopen
  (`EXPERIMENTAL-TECH-SPECS.md` sheet 11: "Reopen only with forced
  relative-move head (no content jump)… Adopt iff forced-walk passes G1.
  Kill permanently iff forced-walk also exact≈0 @48") — in
  `tools/rti_proto.py` it is the one-line change λ:=1 (`rti_proto.py:175-176`
  currently learns λ per pass).
- **B (control/comparison, not primary): parallel bigram content read.**
  Keep `read_all` but make the query position-free by construction (prev
  emitted token + current cell content, stripped of RoPE) and hard/top-1
  or β∝log n sharpening. Predicted to fail the same gate as every
  parallel form: one hop per pass cannot chain 64 dependent fetches
  except through the autoregressive token stream, which is exactly the
  TF↑/exact-0 compounding pattern already measured. Included so a B-win
  would falsify the thesis; B is not a second implementation bet.

## Decisive experiment (gate unchanged)

Arena first: standalone RTI harness, forced-walk arm A vs λ-mix control
and LOOP-B no-tape control — because in-model nulls are uninterpretable
(RoPE-OOD queries + attention shortcut confound; small-scale lesson:
"0 at 32 proves nothing if in-distribution is not learned",
`TAPE-REVERSE.md:92-97,140-145`). In-model port (persistent decode-step
head; today `tape_state` resets every forward) only after A passes arena.

Protocol (matched to prior arms): train lengths 4–32 sampled per sequence
(also run 4–16 to test whether the wall moves >2×, the algorithm
signature); 1500 steps × batch 32 arena scale (RTI matrix) then full-scale
confirmation 5000 × 8 @3L/768 if arena passes; seeds {0,1} minimum (the
TAPE-PROD reverse win is single-seed confounded — seed 2 is owed regardless);
eval n=200 greedy exact + teacher-forced target accuracy + head-move stats
at lengths 16/32/64/128; cells ≥ max sequence (320-class bank, clamp
unreachable — the 64-cell clamp confound `TAPE-REVERSE.md:227-233,281-291`
must not re-enter); zero-read ablation at every length.

**Unchanged gate** (numbers carried verbatim from `TAPE-REVERSE.md:441-442`
and `RTI.md:114-115`, applied at 64): reverse64 exact ≥100/200 (≥0.50)
∧ copy64 exact ≥100/200 ∧ forced-walk − best control ≥10/200 at 64 ∧
zero-read ablation collapses exact64 (and in-distribution exact) ∧
precondition: in-distribution exact32 ≥90% in both tasks (else the run
proves nothing about length). Teacher-forced gains alone do not pass —
that conjunction is what every prior arm failed while TF rose.

Kill rule: if forced-walk reaches in-distribution ≥90% @32 but exact64
≈0 with token accuracy high (endpoints/middles split as in RTI), the
defect is state capacity/optimisation, not the addressing shortcut —
tape-as-algorithm dies permanently, no further tape line (this is
`EXPERIMENTAL-TECH-SPECS` sheet 11's stated kill condition and
`TAPE-REVERSE` branch-2 verdict). If A passes, B-arm result decides
whether locality or sole-path was the active ingredient.

## Spec sheet — forced-walk tape (Lean-candidate invariants)

1. Mechanism: §A above. Integration points if adopted: new persistent-head
   path beside `Tape` (`tape.py`) / `loops._apply_content_tape`
   (`loops.py:727`); arena form in `tools/rti_proto.py` (λ:=1).
2. Status: NOT-TESTED-AT-SCALE (form measured only as λ-mix, RTI §Form
   history; production content tape PARTIAL per
   `EXPERIMENTAL-TECH-SPECS.md` sheet 4, extrapolation REFUTED for all
   parallel forms).
3. Invariants:
   (a) **Causality (Lean ≤1wk, list induction on write order):** the read
   at emit step t depends only on cells written in the load phase and on
   head state after t shifts; no emit-phase write and no cell beyond the
   written interval is visible to step t. Formally, with bank as a list
   of length n and `head_t ∈ Fin n` support: `support(w_t) ⊆ [0,n)` and
   `read_t` is a function of `cells[0..n)` and `h_≤t` only. (Sheet-4
   invariant (a), specialised to decode steps.)
   (b) **Locality (≤1wk):** `|pos_{t+1} − pos_t| ≤ 1` for all t (forced
   walk, `shift` support ∈{−1,0,+1}); head-position error is then a
   decidable trace predicate, and its violation is exactly the RTI
   content-jump failure (`EXPERIMENTAL-TECH-SPECS` sheet 11 invariant (a)).
   (c) **Position-freeness / prefix invariance (≤1wk):** the local step
   `F(h, w, cells)` takes no absolute-position or n argument; two runs
   with identical cell sequences and identical `h_t` at step t produce
   identical `read_t` regardless of total length n. This is the
   formal content of "generalises by construction" — and its boundary:
   it does **not** imply exact-match extrapolation.
   (d) **Counter identity (≤1wk):** reads = emitted tokens per sequence;
   writes = load length; counters non-decreasing in sequence length
   (existing `tape_content_reads` probe discipline, `TAPE-PROD.md:51-60`).
   (e) Exact-match@64 ≥0.50 under the trained weights: **PAPER** — needs
   the learned-step premise "F implements −1 walk + successor-read
   correctly for all t", which is the empirical claim under test, not a
   theorem. Stating (e) as Lean would be circular; (a)–(d) are the
   provable residue and they are exactly what the verifier checks.
4. External verifier `verify/tape-extrap/`: inputs exported cell-write
   log + head-trajectory trace + zero-ablated outputs (JSONL; stdlib +
   numpy only, MUST NOT import `dormouse_train`, per
   `EXPERIMENTAL-TECH-SPECS.md` header rule); oracle replays the walk in
   numpy and checks (a)(b)(c)-prefix-invariance by truncation (replay the
   length-32 prefix of a length-64 run: reads at shared steps must match
   exactly) and (d); PASS iff all exact ∧ ablation collapses ≥20pts
   in-distribution. Truncation-prefix equality is the cheapest possible
   extrapolation probe: it needs no trained model at all beyond the trace.
5. Gate/cost: arena matrix ≈31 min CPU (RTI wall, `RTI.md:170`) for the
   λ:=1 arm + controls; full-scale confirmation ≈450–680 s/arm GPU
   (TAPE-PROD walls) ×2 seeds ×2 tasks.
6. Adoption: adopt forced-walk tape (arena + in-model port) iff the
   unchanged gate above passes at both seeds. Kill permanently iff the
   kill rule triggers. No adoption on TF, counters, or ablation alone.
7. Honest residue if it dies: keep `tape_address_mode="content"` as the
   measured in-distribution scratchpad (reverse ablation −39/−78pts,
   `TAPE-PROD.md:47-49`) with cells ≥ seq_len enforcement, pretrain OFF
   (`FIRST-MODEL-RECIPE.md:33`), and length generalisation owned by
   coverage/RoPE, not by tape.

## arena v2 (2026-12-13): forced-walk training fixes — anchor solved, walk/readout still fail in-distribution

v1 facts (parent-supplied): A copy32 .002/reverse32 .006, B all zero, 64 exact 0/200
both arms, kill rule NOT triggered (in-distribution failed too). v1 run in this
session was killed superseded on seed0-copy (load 46 from sibling jobs).

Diagnosis probes (init, n=16): forced ws gradnorm 0.007–0.008 vs wq 0.41–0.47,
wr 0.62–0.64, out ~1.0 (Adam rescales magnitude, so SNR/direction is the issue,
not LR); anchor argmax accuracy 0.094/0.062 ≈ chance 1/16; marker norms exactly
0.0 (anchor cells indistinguishable at init); wl grad None (expected, λ≡1).
Smoke-1 (300 steps, markers+anchorCE+read-before-shift+fast anneal): anchor
solved (first-token 1.0) but walk locked to wrong edge, head mass exited via
zero-fill shift and gradient vanished (edge absorption).

Fixes (forced arm only, `tools/rti_proto.py`): nonzero markers (std 0.5),
ws zero-init, supervised anchor CE (init-only, weight 1.0; anchor index per
task copy=0/reverse=n−1 — stated deviation from END-only spec text,
anchor-only preserved), read-before-shift step order, edge-clamped shift
(forced only), delayed temp anneal 1.0 (first half) → 0.25, hard eval.
Smoke-2 (300 steps): reverse walk direction correct (last-token 0.26–0.34),
copy stuck at cell 0.

Arena v2 (1500 steps, batch 32, lr 3e-3, seeds {0,1}, eval n=200, threads 8;
45-min tool timeout killed final B-reverse seed1 at step ~1000 — B-reverse
seed0 complete, A complete both seeds/tasks):

| arm | task/seed | exact32 | exact64 | tok first/last @64 | head @64 |
|---|---|---|---|---|---|
| A forced | copy s0/s1 | 0/200, 0/200 | 0/200, 0/200 | 1.0 / 0.04, 0.02 | pos_err 31.5 (stuck cell 0) |
| A forced | reverse s0 | 0/200 | 0/200 | 1.0 / 0.145 | move −1 prob 1.0, pos_err 0.0 (ideal walk) |
| A forced | reverse s1 | 0/200 | 0/200 | 1.0 / 0.01 | pos_err 30.5 (walk wrong) |
| B rti | copy s0/s1 | 0/200, 0/200 | 0/200, 0/200 | 0.93/0.845, 0.805/0.275 | content jump, compounding |
| B rti | reverse s0 | 0/200 | 0/200 | 1.0 / 0.98 | λ=0.076 bypass |

Ablation (zero read @32/64): 0→0 everywhere — degenerate/inconclusive on exact
(base exact already 0); token-level ablation not recorded.
Prefix probe: copy locality ≤1 holds, prefix positions equal @32 (structural);
reverse seed-smoke probe violated locality via edge wrap in probe eval —
probe is diagnostic only, not gating.

Gate verdicts (unchanged conjunction): in-dist exact32 ≥90% FAIL (0/200 all A);
copy64 ≥100/200 FAIL; reverse64 ≥100/200 FAIL; ≥control+10/200 FAIL (0−0);
ablation collapse NOT SHOWN. Kill rule NOT triggered (precondition in-dist
pass absent). Binding defects now isolated, candidates falsified: anchor init
(fixed, first-token 1.0 @64 — not binding); reverse walk learning (seed0 ideal
trajectory yet exact 0, last-token 0.145 — binding is h-recurrence readout
over 64 emit steps, not addressing); copy left-edge: edge-replicated shift
duplicates mass at cell 0 and hard argmax tie-breaks to 0 (fix-introduced
defect, seed1 +1-prob 0.9998 yet pos_err 31.5). No adoption; tape line remains
closed pending a readout/recurrence fix, which is outside v2 scope.
Artifacts: `research/rti-arena-v2-results.json` (24K), `research/rti-arena-v2.log`.

## Sources

`TAPE-REVERSE.md`, `TAPE-PROD.md`, `TAPE-INMODEL.md`, `TAPE-TURING-TRUTH.md`,
`INFINITE-CONTEXT-AS-TAPE.md`, `RTI.md`, `EXPERIMENTAL-TECH-SPECS.md` sheets
4+11, `papers/archive/tape/REPORT.md`, `train/src/dormouse_train/model/tape.py`,
`train/src/dormouse_train/model/loops.py:727-825`,
`train/tools/rti_proto.py`, `train/openspec/changes/tape-content-read/`.
