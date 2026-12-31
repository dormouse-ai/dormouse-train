# JEPA paragraph segmentation on pretrain text: does not pass the gate

Verdict: **negative by the pre-stated gate.** Raw paragraph segments on
plain pretrain text separate better than every other segmentation measured
here, but consecutive slot cosine distance is 0.0277, below the 0.04 gate
(2.11x the turn-pooled baseline 0.0131, short of the 3x / 0.0393 line).
The D5 production variant (merge to at least 32 tokens, cap 512) is worse:
0.0151, only 1.16x the turn baseline. JEPA on pretrain paragraphs, as
specified in NEXT-MODEL-ARCH.md D5, also fails the separation test.

All runs CPU (`CUDA_VISIBLE_DEVICES=`), no production code touched, nothing
committed. New files only: `tools/jepa_para_diag.py`, this report.

## 1. Protocol

Backbone `runs/cont_v1_init.pt` (pre-JEPA, exact path used; loaded into the
`step_jepa_b2_arm.toml` config with `step_jepa_weight=0`, missing keys on
load: 3 `head.*`, unused by `_hidden`), tokenizer
`tokenizer32k_special.json`, one freshly seeded production `StepJepaHead`
(`torch.manual_seed(20261211)`, K=2 slots x 64 dims, per-vector LayerNorm),
mean-pool of `model._hidden` per segment. Identical head/pooling/statistics
definitions to `tools/step_jepa_seg_proto.py --mode real`
(`research/JEPA-SEG-FIX.md`), so the turn baseline (consecutive slot
cosdist mean 0.0131, median 0.0055, slot std 0.134, identity MSE 0.0263) is
directly comparable.

Corpus: `data-pretrain-bound/train.bin` (319,775,678 uint16 tokens, decoded
with the tokenizer above). Windows: `TokenBin.batch(step, 4, 1024, seed=7)`
(the training-distribution sampler, random starts over the full file, not a
file prefix), 60 windows until the rarest segmentation (fixed256) reached
240 segments. All segmentations are derived from the token ids of the same
rows and pooled from the same hidden states.

Segment rules:

- **paragraph**: maximal newline-token runs with total newline count >= 2
  are blank-line separators (covers token 683 for `\n\n`, runs such as
  `[683, 201]`, and tokens carrying text plus `\n\n`). Pieces between
  separators, split at `<|end|>` (32770); consecutive pairs never cross
  `<|end|>`. Separator tokens are excluded from the pooled span.
  Row-edge pieces are kept, as turn runs were in the seg proto.
- **paragraph_d5**: NEXT-MODEL-ARCH D5 as specified: pieces merged into a
  contiguous span (internal separators included in the pool) until
  >= 32 tokens, pieces longer than 512 split at 512, short tail emitted
  as-is. The task gate is applied to raw paragraph; this arm is the
  production proposal.
- **sentence3**: 3 consecutive sentences. Sentence end = token whose stored
  text, stripped of trailing newline/quote/bracket characters, ends in
  `. ! ?` (or CJK equivalents; 86 such token ids). Groups reset at
  `<|end|>`; a leftover of 1-2 sentences is dropped.
- **fixed256** (control): contiguous 256-token chunks of the window.

Gate (pre-stated in the task): viable iff paragraph consecutive slot
cosdist (mean) >= 0.04 AND slot std (mean per dim) >= 0.10.

## 2. Paragraph length distribution (1053 pieces, 60 windows)

| Quantity | Value |
|---|---|
| pieces per 1024-token row (mean) | 17.6 |
| rows with < 2 pieces | 3 / 60 (5.0%) |
| length mean / median (tokens) | 57.4 / 33 |
| length p10 / p90 | 5 / 121 |
| fraction < 8 tokens | 15.8% |
| fraction < 32 tokens | 49.4% |
| fraction > 512 tokens | 0.8% |

Paragraphs are not rare on this corpus: the segmenter-inert risk (R5 in
NEXT-MODEL-ARCH) does not materialise. Half of all pieces are under the D5
merge threshold of 32 tokens, mostly headings and list items.

## 3. Quoted paragraphs (first measured consecutive pair)

From `TokenBin.batch(step=0, 4, 1024, seed=7)`, row 1, spans `[0, 61)` and
`[62, 70)` (separator token at position 61). Span 1 starts at the window
edge, so it begins mid-word. First 200 chars each, verbatim:

> ille made of black plastic. In 1986, after 19 years of production, van
> and truck bodies were replaced by the second generation T2, buses
> continued in production for a little extra while. The total num

> Second generation (1986–1996

The second piece is an 8-token heading. Short heading/list pieces like
this are 49% of the raw paragraph population (see section 5).

## 4. Results

Consecutive pairs are within-row, same `<|end|>` run. Random-pair cosdist
uses 1000 random segment pairs (seed 99), as in the seg proto.

| Segmentation | Segs / pairs | Len mean/med | Slot std | Consec. slot cosdist mean/med | Random slot cosdist | Identity MSE |
|---|---|---|---|---|---|---|
| paragraph | 1053 / 931 | 57.4 / 33 | 0.248 | 0.0277 / 0.0088 | 0.0749 | 0.0554 |
| paragraph_d5 | 682 / 560 | 89.2 / 63 | 0.230 | 0.0151 / 0.0036 | 0.0651 | 0.0303 |
| sentence3 | 666 / 567 | 81.3 / 65.5 | 0.198 | 0.0076 / 0.0021 | 0.0500 | 0.0151 |
| fixed256 (control) | 240 / 180 | 256 / 256 | 0.205 | 0.0118 / 0.0024 | 0.0523 | 0.0236 |
| turn baseline (SEG-FIX) | 242 / 170 | 121.7 / 60.5 | 0.134 | 0.0131 / 0.0055 | 0.0224 | 0.0263 |

Ratios of consecutive slot cosdist to the turn baseline: paragraph 2.11x,
paragraph_d5 1.16x, sentence3 0.58x, fixed256 0.90x. Consecutive raw
paragraphs sit at 0.37x the random-pair distance (0.0277 vs 0.0749):
same-document continuity keeps neighbours much closer than chance pairs.

## 5. Verdict

- **paragraph (task gate): FAIL.** 0.0277 < 0.04 (1.44x short) and
  2.11x < 3x the turn baseline. The slot-std clause passes (0.248 >= 0.10),
  but it passes for every segmentation measured, including the turn
  baseline (0.134), so the cosdist clause is the deciding test.
- **paragraph_d5 (production proposal): FAIL by more.** 0.0151 is 2.64x
  below the gate and barely above turn segmentation. Merging short pieces
  to >= 32 tokens removes most of the separation: raw-paragraph separation
  is carried disproportionately by short pieces (49% < 32 tokens, 16%
  < 8 tokens), whose mean-pooled latents are noisier simply because fewer
  hidden states are averaged. The median consecutive pair is near-identical
  under every segmentation (paragraph median 0.0088, D5 median 0.0036);
  the mean is pulled up by a minority of well-separated pairs.
- **sentence3: worst measured** (0.0076, below the turn baseline). Three
  consecutive sentences sit inside one topic and pool to near-identical
  latents. (The heuristic sentence splitter has false splits at
  abbreviations and decimals; a 5x margin to the gate cannot be explained
  by splitter noise alone.)
- **fixed256 control:** 0.0118, at the turn-baseline level. Paragraph
  structure beats arbitrary chunking by 2.35x, so the signal is real, just
  insufficient against the gate.

Maximum separation among the tasked segmentations: **raw paragraph**
(0.0277). No measured segmentation passes.

## 6. Caveats

- Fresh seeded head on a frozen backbone, measuring encoder geometry at
  init, exactly as the SEG-FIX real baseline did. A trained JEPA objective
  moves the encoder (contrastive negatives in D5 could in principle push
  segments apart); this test measures whether the segmentation starts with
  separable latents, which is the precondition that failed for turns.
- Row-edge pieces are included (seg-proto comparable). D5 production would
  drop window-edge spans; removing truncated pieces would most likely move
  raw paragraph toward the D5 number, not away from it.
- Separator-run tokens (e.g. a token carrying `.` plus `\n\n`) are excluded
  from raw pooled spans; D5 merged spans include internal separators.
  Effect is 1-2 tokens per boundary.
- One corpus (`data-pretrain-bound`), one backbone, one head seed. The
  corpus is English web/Q&A/code text with dense blank lines; a corpus
  with longer prose paragraphs would shift the length distribution toward
  the D5 regime, whose measured separation is lower.

## 7. Reproduction

```
cd /home/sehaxe/dormouse2/train
CUDA_VISIBLE_DEVICES= .venv/bin/python tools/jepa_para_diag.py
```

Wall: 102.8 s total shell time (96.2 s in-script measurement window, 60
windows x 1024 tokens, 10 CPU threads). Output: one `DIAG_JSON` line with
every number above, the paragraph distribution, and the quoted spans.
