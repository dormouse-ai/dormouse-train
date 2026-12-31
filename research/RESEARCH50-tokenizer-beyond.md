# RESEARCH50: Tokenizers beyond BPE-64k — fertility ≠ BPB audit

**Date:** 2026-12-13. **Role:** R26 researcher. **Status:** audit + spec sheet, no training run yet.
**Question:** does our measured −11.25% fertility (64k vs shipped 32k) license a BPB
claim, and what experiment would decide 32k vs 64k vs byte-patch at fixed bytes?

**Verdict in one line:** No. The −11.25% is real compression, but only −4.91%
of it is vocab size; the rest is corpus-match any retrained tokenizer captures.
Primaries say marginal fertility gains inside the family of sane tokenizers do
not predict downstream/BPB gains (Schmidt et al. 2024; Goldman et al. 2024
reconciled in §2). The twin run in §5 is the only license for a BPB number.

Naming audit: no tokenizer paper named "MANTIS" was found (arXiv/alphaXiv/web,
2026-12-13). The two real neighbours are MANTa (differentiable tokenizer,
arXiv:2212.07284) and Mantis-50M (a 49M model whose lesson is small-vocab
budgeting, §3.5). Both are used below under their real names; "MANTIS lessons"
is treated as those two.

---

## 1. What we measured (in-repo primaries)

Final-mix gate, disjoint heldout 22,297,899 B (`TOKENIZER-FINALMIX.md:49-63`):

| tokenizer | tokens | bytes/tok | Δ vs shipped 32k | Δ vs control32 |
|---|---:|---:|---:|---:|
| shipped 32k atomic (32,778) | 6,155,388 | 3.6225 | — | — |
| control32, same-sample retrain (32,768) | 5,745,271 | 3.8811 | −6.66% | — |
| 64k candidate A (65,527+9) | 5,463,135 | 4.0815 | **−11.25%** | **−4.91%** |
| 64k candidate B (65,524+12, AV markers) | 5,463,141 | 4.0815 | −11.25% | −4.91% |

Decomposition (`TOKENIZER-FINALMIX.md:59-60`, hard15 original in
`TOKENIZER-64K-DECISION.md:99-105`): **pure-vocab −4.91%**, **corpus-match
−6.66%**. Per-source Δ vs shipped ranges −17.7% (code) to −7.3% (FineWeb-Edu,
the largest slice; `TOKENIZER-FINALMIX.md:65-69`). Cost: +4,193,024 factored
embed params, +2.19% total at the 191M base (`TOKENIZER-64K-DECISION.md:144-152`).

Three facts the headline hides:

1. The shipped 32k was trained on an older corpus. Retraining at 32k already
   banks −6.66%. The vocab-size claim is only the −4.91% row.
2. Distinct ids on heldout rise 18,709 → 43,875 (`TOKENIZER-64K-DECISION.md:81-82`):
   the extra merges are rare tokens, each trained on fewer occurrences.
3. RU slice: shipped wins only because it alone trained on that text; same-sample
   64k beats same-sample 32k by −13.33% there (`TOKENIZER-64K-DECISION.md:119-127`).
   Production retrain must carry RU at final-mix scale.

## 2. Thesis audit: fertility → BPB

### 2.1 The identity that breaks the thesis

BPB = (tokens/byte) × (bits/token). Fertility improvement cuts the first factor.
It transfers to BPB **iff** bits/token does not rise proportionally. It usually
rises: each token carries more bytes, the output class count doubles, rare ids
get fewer updates, and at fixed token-step budget the model makes fewer
predictions per byte. `TOKENIZER-64K-DECISION.md:159-179` already states the
honest range: BPB gain ∈ [0, ~fertility gain], sign not guaranteed at fixed
params/compute. This audit confirms that range against primaries and narrows
what the −11.25% can mean:

- Best case licensed by fertility alone: the pure-vocab −4.91% composes with
  corpus-match −6.66% **only if** the control32 twin also shows the
  corpus-match part transfers to BPB. Unmeasured.
- The −0.086 / ~0.18 BPB estimates previously in circulation have no in-repo
  artifact and stay unverified (`TOKENIZER-64K-DECISION.md:166-169`).

### 2.2 Primaries, both directions

**Against "fewer tokens = better":**

- Schmidt et al., *Tokenization Is More Than Compression* (arXiv:2402.18376,
  EMNLP 2024): PathPiece segments into the **minimum possible** token count for
  a given vocab, directly maximising compression. Finding: corpus token count
  vs downstream accuracy Pearson r = 0.241, an inverted-U, "not inherently
  beneficial to use fewer tokens". Top-5 tokenizers (PathPieceL-BPE, Unigram,
  BPE, BPE-Greedy, WordPiece) are pairwise **not significantly different**;
  vocab size 32,768→49,152 had little impact at 350M–2.4B; pre-tokenization
  and BPE-initialised vocab mattered more than compression. 64 models trained.
- Tao et al., *Scaling Laws with Vocabulary* (arXiv:2407.13623, NeurIPS 2024):
  there **is** an optimal V per FLOP budget (33M–3B, up to 500B chars). Loss
  first falls then rises with V at fixed FLOPs. Validated point: 32K→43K
  improves ARC-Challenge 29.1→32.0 at 2.3e21 FLOPs with a 3B model. At our
  191M scale the optimum is far below 43K by their fit — 64k cannot be assumed
  optimal, it must be measured (§5).
- Over-tokenized Transformer (arXiv:2501.16975, 2025): large **input** vocab
  helps at all sizes; large **output** vocab helps large models, hurts small
  ones. Our head is tied/factored (`embed_rank=128`), so input/output effects
  are coupled — a point for the twin run, not against 64k per se.
- Uzan et al., *Greed Is All You Need* (arXiv:2403.01289, ACL 2024): inference
  method matters as much as vocab construction. SaGe wins morphology
  alignment (0.9606 vs BPE 0.8584, longest-prefix, 40k) while using 1.94
  tokens/word vs BPE's 1.43 — morphological quality is **bought with**
  fertility. Intrinsic quality and compression trade off; neither alone
  predicts the other.

**For compression mattering (the reconciliation):**

- Goldman et al., *Unpacking Tokenization* (arXiv:2403.06265, Findings ACL
  2024): varying BPE support from 1M docs down to char-level (+323% tokens)
  degrades downstream monotonically, Pearson ≈ −0.95 token-length vs
  generation quality, stronger for small models and generation tasks.
  Reconciliation with Schmidt: compression predicts quality across
  **catastrophic** tokenizer failure (char, 1-doc support), not across the
  marginal −5% band between two sane, same-corpus BPE vocabularies. Our
  comparison lives entirely in the marginal band. Goldman licenses "don't
  ship a starved tokenizer" (our RU-slice lesson, §1 fact 3), not "64k beats
  32k".

**On BPB itself as the arbiter:**

- *Tokenizer Myths and Where To Find Them* (arXiv:2611.04215, 2026): BPB is
  **not** tokenizer-agnostic; untrained models already get different BPB by
  vocab (minimum near ~24K), and BPB correlates weakly with downstream
  (r = +0.02 BLiMP, −0.22 MBPP, −0.30 GSM8K). Consequence for §5: BPB is the
  right primary for "which tokenizer compresses signal per byte at fixed
  bytes", but a BPB win is not automatically a downstream win. The gate in
  §6 therefore requires both BPB and a generation-side check, never BPB alone.

### 2.3 Audit conclusion

| claim | status |
|---|---|
| 64k compresses better than shipped 32k (−11.25%) | MEASURED, final-mix heldout |
| 64k compresses better than same-corpus 32k (−4.91%) | MEASURED |
| corpus-match (−6.66%) is a vocab-size effect | FALSE — control32 captures it |
| −11.25% fertility ⇒ comparable BPB gain | UNSUPPORTED — primaries contradict marginal-band transfer; ranges overlap 0 |
| 64k is near compute-optimal V at 191M | UNKNOWN — Tao fit suggests optimum rises with scale; 191M unmeasured |
| BPB win ⇒ downstream win | WEAK — Myths 2026: r ∈ [−0.30, +0.02] in their suite |

## 3. Beyond-BPE options, graded for this codebase

Engine constraints that bind every option: uint16 bins cap vocab at 65,536;
factored tied embed (`a[vocab,128]`); imported boundary `model/` must not
import `train/`; one public class per module. Options needing a new
architecture are marked as such — they are not tokenizer swaps.

### 3.1 Unigram (SentencePiece) — Kudo 2018 (arXiv:1804.10959; 1808.06226)

Top-down pruning maximising unigram likelihood; segmentation by Viterbi.
Schmidt et al.: rank 2 of 18, statistically tied with BPE at the top; but
Unigram + PathPiece segmentation collapses (rank 17) — vocab and segmentation
must match. HF-tokenizers Unigram also shows **higher** CTC than BPE in their
suite (implementation-dependent, §17 of search record). Lesson for us: Unigram
is a same-cost alternative worth one twin arm only after 32k-vs-64k is settled;
it is not a fertility rescue. Drop-in cost: medium (new trainer + encoder path,
uint16 cap respected).

### 3.2 SaGe — Yehezkel & Pinter (arXiv:2210.07095, EACL 2023)

Contextual (SkipGram) pruning from a BPE/Unigram overshoot vocab; keeps tokens
whose contexts are cohesive. Downstream: +1.3–8 pts on GLUE NLI, NER F1
0.7142→0.7502 (EN) / 0.4660→0.5475 (TR) at 16k BERT. In Schmidt's 350M suite
SaGe-BPE ranks 6th, barely worse than the best (p = 0.047). Cost: ~10× BPE
training time, implementation and hyperparameter surface large. Lesson: the
only primary with consistent **downstream** (not intrinsic) wins over BPE at
matched vocab — but at BERT/16k scale, English+Turkish, and it spends
fertility to buy it (1.94 tok/word). Candidate for a later arm at 32k if the
twin run shows segmentation quality, not size, is the binding term.

### 3.3 PathPiece — Schmidt et al. (arXiv:2402.18376)

Shortest-path (min-token) segmentation over a BPE-initialised vocab;
PathPieceL-BPE ranks 1st overall but tied with 4 others. Vocab-construction
finding that transfers directly: **BPE-initialised top-down pruning > n-gram
initialisation**, and pre-tokenization (FirstSpace) matters more than the
segmentation rule. For us the actionable piece is not PathPiece itself (new
segmentation path in the data pipeline, O(nL) per doc) but its negative
result: min-token segmentation of the **existing** 64k vocab is available
cheaply (greedy longest-token ≈ shortest-path on BPE vocabs per Uzan et al.)
and predicts ≈0 quality change. Do not spend a run on it.

### 3.4 Byte / patch models — MegaByte (arXiv:2305.07185), BLT (arXiv:2412.09871)

- MegaByte (Yu et al., NeurIPS 2023): fixed patches (size 8) + global/local
  multiscale transformer; BPB 1.000 vs byte-transformer 1.057 on PG-19 at
  matched compute, competitive with subword models at 400B bytes.
- BLT (Pagnoni et al., ACL 2025): entropy-based dynamic patches, FLOP-controlled
  to 8B params / 4T bytes; matches or beats BPE at compute-optimal budgets;
  patch-8 starts **worse** at 1B, ends **better** at 7B; crossover ≈2.5–3×
  compute-optimal bytes; inference FLOPs scale as 1/patch-size. Fixed-inference
  framing: larger patch + larger model beats token steps.

Lesson for a 191M engine: both primaries win only at scales ≥1B and only with
a new local/byte-encoder+decoder architecture. At 191M, BLT's own curves say
patch-BPE loses early. A byte-patch arm in §5 is therefore a **falsification
arm** (expected: BPB worse, compute/byte worse) that bounds the decision, not
a contender — unless it surprises. Fixed-stride patch=4 keeps global steps per
byte ≈ 64k-BPE (4.08 B/tok), isolating "learned merges vs fixed grouping" as
the single variable. True MegaByte/BLT (local module, entropy patching) is a
separate architecture project, explicitly out of span for this run.

### 3.5 MANTa (arXiv:2212.07284) and Mantis-50M — the two real "MANTIS"

- MANTa: differentiable soft segmentation trained end-to-end with the LM;
  comparable GLUE, better noise/OOD robustness, much faster than pure byte
  models. Requires training-loop surgery (frontier predictor + soft pooling);
  no drop-in path here. Park.
- Mantis-50M (model card + training blog, 2026): 49.3M model, own byte-level
  BPE at **16,384** vocab chosen because at 49k vocab embeddings would eat 38%
  of params vs 12.8% at 16k ("vocabulary is a budget line"); prose fertility
  3.7–4.9 B/tok at 16k. This is the small-scale echo of Tao et al.: at small N,
  embed mass spent on vocab is body mass lost. Our factored embed (rank 128,
  +2.19% for 64k) softens this by ~an order of magnitude vs tied-full, which
  is precisely why 64k is plausible for us where it was impossible for them.

## 4. Spec sheet: the three arms

All arms: final-mix byte corpus, identical bytes, identical byte order,
identical heldout bytes. Primary control is **fixed bytes** (BPB's denominator);
secondary read is fixed FLOPs. Context is fixed in **bytes** (8,192 B window),
not tokens — a token-fixed window would hand 64k/patch a free +12% context.

| | A: BPE-32k control | B: BPE-64k | C: byte-patch-4 |
|---|---|---|---|
| tokenizer | control32 same-sample retrain (32,768+markers) | candidate B shape (65,524+12) | vocab 256 bytes; fixed patch 4 B; local byte decoder, 2 layers |
| bytes/tok (measured/expected) | 3.8811 | 4.0815 | 4.0 by construction |
| tokens per 4B bytes seen | 1.031B | 0.980B | 1.000B patches |
| embed params Δ | baseline | +4.19M (+2.19% total) | −4.1M vs A (256 rows) |
| arch change | none | none | new local module — the flagged cost |
| batching | by bytes: 8,388,608 B/step | same | same |
| steps (4B bytes) | ≈477 | ≈477 | ≈477 |

Notes: (a) Arm A is the **retrained** control, never the shipped 32k — shipped
confounds corpus-match into the vocab comparison (§1). (b) 4B bytes ≈
calibration-scale: large enough that BPB differences ≥1% resolve on a 22MB+
heldout, small enough to run three arms. Scale-up rule in §6. (c) Same seed
for all non-embedding init; embed init scaled by vocab fan-in identically.
(d) LR schedule keyed to byte fraction consumed, identical across arms.
(e) Patch arm C at patch 4: global-model steps/byte match arm B within 2%, so
the fixed-bytes primary is also ≈fixed-FLOPs here — deliberate.

## 5. Twin-run protocol (decisive experiment)

1. **Freeze bytes.** One final-mix byte stream file; arms read the same bytes
   in the same order. Heldout: the existing 22.3MB final-mix heldout bytes,
   never encoded by any arm's tokenizer training beyond existing gate samples.
2. **Train** arms A, B, C to 4B bytes seen. Log BPB on heldout every 250M bytes
   (BPB computed from each arm's own tokenisation of the **same heldout bytes**;
   denominator = heldout bytes, per slice: web-EN, RU, code, math, chat).
3. **Report three reads per arm:** (i) BPB at fixed bytes [PRIMARY],
   (ii) BPB at fixed FLOPs via the logged curves [SECONDARY],
   (iii) bytes/sec and tokens/sec throughput [systems].
4. **Statistics:** paired per-document BPB differences on heldout docs;
   bootstrap 95% CI over documents. Minimum effect of interest: 1% relative
   BPB. Two seeds for arms A/B (init + data-order jitter within same bytes?
   No — data order is frozen; seeds vary init only). Arm C one seed
   (falsification arm, §3.4).
5. **Generation sanity (BPB is not downstream, §2.2):** 200 fixed prompts,
   exact-match short continuations scored per byte-normalised logprob. Not a
   benchmark claim; a tripwire against pathological BPB-only wins.

## 6. Fertility → BPB transfer gate (pre-registered)

Adopt 64k over control32 **iff all** hold; any failure routes as stated:

| gate | criterion | on failure |
|---|---|---|
| G0 fertility (already met) | same-sample pure-vocab ≥4% fewer tokens | reopen vocab size entirely |
| G1 BPB transfer | B BPB < A BPB by ≥1% relative, paired-doc 95% CI excludes 0, at 4B bytes | claim downgraded to "compute saving only": adopt only if throughput/byte gain ≥5% at BPB parity (CI within ±0.5%) |
| G2 slice safety | no heldout slice (EN/RU/code/math) regresses >1% BPB | fix slice in tokenizer retrain (RU at scale) and rerun B only |
| G3 patch falsification | C BPB worse than B BPB (expected) | if C wins: halt BPE line, scope MegaByte-style arch as new plan |
| G4 scale check | winner confirmed at 4B bytes before any 10B+ commitment | do not extrapolate 191M result to larger N (Tao/BLT both warn) |

Transfer ratio to publish with the result: `BPB_gain% / pure_vocab_fertility_gain%`
(−4.91% denominator). Ratio ≥0.5 = fertility transfers; 0–0.5 = partial
(compute claim only); <0 = fertility is anti-correlated here, keep control32
and bank the corpus-match retrain (it is free at either size).

## 7. Risks and honest unknowns

- BPB at 4B bytes / 191M may not resolve a true 1% effect; the paired-doc CI
  (§5.4) is the guard, and G1 failure at marginal significance reads as
  "unresolved", not "32k wins".
- Arm C is the expensive arm (new local module). If schedule forces a cut,
  cut C first: A-vs-B is the decision; C is the bound.
- SaGe/Unigram arms are deferred, not rejected: if G1 shows segmentation
  quality dominating size (ratio <0 with sane fertility), the next arm is
  SaGe-32k, accepting its fertility cost (§3.2).
- All 2026-dated primaries (Myths, Mantis-50M) are in-environment sources;
  flagged where used. load-bearing claims rest on 2023–2025 primaries.

## 8. Sources

In-repo: `TOKENIZER-FINALMIX.md`, `TOKENIZER-64K-DECISION.md`,
`tools/tokenizer_finalmix_gate.py`, `tools/train_tokenizer64k.py`.
Primaries: Sennrich et al. 2016 (BPE); Kudo 2018 arXiv:1804.10959, Kudo &
Richardson 2018 arXiv:1808.06226 (Unigram/SentencePiece); Yehezkel & Pinter
2023 arXiv:2210.07095 (SaGe); Yu et al. 2023 arXiv:2305.07185 (MegaByte);
Schmidt et al. 2024 arXiv:2402.18376 (PathPiece / more-than-compression);
Goldman et al. 2024 arXiv:2403.06265 (unpacking compression); Uzan et al.
2024 arXiv:2403.01289 (inference methods); Tao et al. 2024 arXiv:2407.13623
(scaling laws with vocabulary); Pagnoni et al. 2025 arXiv:2412.09871 (BLT);
over-tokenized transformer 2025 arXiv:2501.16975; MANTa 2022 arXiv:2212.07284;
Tokenizer Myths 2026 arXiv:2611.04215; Mantis-50M model card 2026.
