# Audit: scratchpad depth result

2026-12-09. Independent rerun of `DEPTH-FINALLY-PAYS.md` / `RESULTS.md`. Every number
below was produced in this audit; checkpoints and bins were not modified, nothing was
retrained except the 4-pass arm named below.

## Ablations at one checkpoint (same 8x8 held-out windows)

T1, trained at 8 passes, evaluated at 8 passes:

| id | perturbation | BPB | writes / reads |
|---|---|---:|---|
| A0 | as shipped | **0.402550** | 8 / 7 |
| A1 | read zeroed (add nothing) | **5.639437** | 8 / 0 |
| A2 | cell rows shuffled across tokens, fixed permutation | **5.928893** | 8 / 7 |
| A3 | read lag two instead of lag one | **5.487023** | 8 / 6 |
| A4 | read cell t (just written) instead of t-1 | **5.639438** | 8 / 8 |

A4 is a **null test**, not evidence: `Block.run_pure` starts with `norm1` (RMSNorm), so
adding the cell just written is `2*h`, a pure scale the next pass's norm removes. A4
equals A1 to 1e-6 (5.639438 vs 5.639437). It cannot test the read index. A1/A2/A3 all
degrade, so the read is load-bearing.

4-pass arm trained from scratch at 4 passes (same recipe, only `loop_passes` and
`scratch_cells` changed), evaluated at 4:

| id | perturbation | BPB | writes / reads |
|---|---|---:|---|
| A0 | as shipped | **0.309596** | 4 / 3 |
| A1 | read zeroed | **4.763116** | 4 / 0 |
| A2 | cell rows shuffled | **10.705473** | 4 / 3 |
| A3 | read lag two | **5.649895** | 4 / 2 |
| A4 | read cell t | **4.763120** | 4 / 4 |

## Pass curves (same checkpoints)

| passes | T0 | T1 (trained 8) | T1 (trained 4) |
|---|---:|---:|---:|
| 1 | 3.173309 | 4.757689 | 5.612698 |
| 2 | 3.172337 | 7.489304 | 7.851390 |
| 4 | 3.172337 | 5.543618 | **0.309596** |
| 8 | 3.172337 | **0.402550** | 8.405008 |
| 16 | 3.172337 | 5.865405 | — |
| 32 | 3.172337 | 5.650740 | — |

The plunge follows the **trained depth**, not the constant 8: 4-trained wins at 4
(0.3096 against 5.5436 for 8-trained at 4). The non-monotone curve is depth
specialisation; the read index is not 8-specific.

## Leakage

- The held-out bin is **not disjoint** from train. 739 of 3000 held-out documents
  (prompt and full text coincide) appear verbatim in the training stream. In the 107
  documents the BPB actually scores: **28 / 107** are verbatim training documents.
  By width: w1 110/110, w2 382/445, w3 211/959, w4 36/1486.
- A leak-free held-out bin (2261 docs, widths 2-4) gives T1@8 **0.423548** (published
  0.402550) and T1@4 **0.322484** (published 0.309596). The leakage is real but it
  does not drive the score.
- Answer in the input: the answer does not appear in the prompt (1/3000), but the
  exact answer string appears in the trace prefix for **110/110** width-1 documents
  (the answer line copies the column result), 22/445 width-2, 1/959 width-3, 0/1486
  width-4.
- Train / clean-heldout gap: T1@8 0.415884 / 0.423548 (+0.008); T1@4 0.322908 /
  0.322484 (−0.0004); T0 3.179852 / 3.189380. No memorisation gap.

Example scored held-out document, decoded exactly as the model sees it:

```
sub 265 97
c0: 5-7-0=-2 -> 8 borrow 1
c1: 6-9-1=-4 -> 6 borrow 1
c2: 2-0-1=1 -> 1 borrow 0
answer: 168
```

(`168` is not in the prompt; it is assembled from the trace digits 8, 6, 1.)

## Free-running, no teacher forcing

| arm | tasks | leaky split exact | clean split exact | teacher-forced tokens |
|---|---|---:|---:|---:|
| T0@8, width 1 | 24 | 0/24 | (no clean w1 docs exist) | 0.1707 |
| T1@8, width 1 | 24 | 2/24 | (no clean w1 docs exist) | 0.9685 |
| T1@8, width 3 | 24 | 0/24 | **0/24** | 0.9383 clean |
| T1@8, width 4 | 24 | — | **0/24** | — |
| T1@4, width 1 | 24 | 24/24 | (no clean w1 docs exist) | 1.0000 |
| T1@4, width 3 | 24 | — | **16/24** | 0.9918 clean |
| T1@4, width 4 | 24 | — | **17/24** | — |

The published 2/24 are width-1 documents present verbatim in train; the 4-pass 24/24
at width 1 is also on memorised documents (all 110 width-1 held-out documents are in
train, so no clean width-1 probe exists). On documents absent from train the 8-pass arm
produces **0 correct traces**. Its failure mode is operand corruption: e.g. for
`sub 265 97` it emits `c1: 5-4-1=0` instead of `6-9-1=-4`, then `answer: 8528`. The
0.969/0.946 teacher-forced token accuracy is a prefix-conditioned statistic; it does
not survive free running. The 4-pass arm does produce correct traces on clean width-3
and width-4 documents (16/24 and 17/24).

## Fairness

- Configs T0/T1 are identical except `scratch_cells` (0 vs 8) and `out`: `seed=7`,
  `tokens=9_000_000`, `batch=8`, `lr=3.0e-4`, `warmup=0.02`, `schedule=wsd`,
  `eval_batches=8`. All three runs logged the same corpus digest
  `852e5710f3d5e895`, size 18,690,668, 8789 steps.
- Both T0 and T1 were trained at 8 passes and evaluated through the same
  `measure.py`; T0 has `scratch_cells=0`, so `model.scratch is None` and
  `apply_scratchpad` returns `h`. Same build, ring disabled.
- Parameters: identical (the scratchpad adds zero parameters). Compute for T0 vs T1
  is also equal: both run 8 traversals per step. T0 606.2 s / 14.85k tok/s; T1
  592.0 s / 15.20k tok/s. The 4-pass arm is 533.1 s / 16.88k tok/s, a different
  compute budget and a separate test.

## Verdict

**ARTIFACT**: the reasoning claim fails free running on clean data (0/24 exact at
width 3 and width 4) and the published split fails disjointness (28/107 scored
documents verbatim in train), although the BPB effect itself survives a leak-free
rerun (0.4235).

What survives: the 0.4026 BPB reproduces exactly, and the read is necessary
(A1/A2/A3 all degrade by 5 to 10 BPB). The BPB is a real teacher-forced language-model
score, not a leakage artefact. What does not survive is the reading of 0.969 as
reasoning, and A4 as an index test (RMSNorm makes it identical to A1). A 4-pass arm
trained at 4 is strictly better on every honest measure (0.3225 clean BPB, 16/24 width
3, 17/24 width 4), so 8 is not the depth where the mechanism pays; the plunge is depth
specialisation, not an 8-specific address alignment.
