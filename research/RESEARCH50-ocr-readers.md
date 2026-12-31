# RESEARCH50 R44: OCR reader shootout design

Question: at our measured scale (about 2M params, 512x64 line images, strip8
tokens, 16k train lines), which reader architecture beats tesseract on
unseen fonts: prefix-causal shared backbone (v1), cross-attention with
CTC-primary (v2), cross-attention with renderer char-span supervision (v3),
or a redesigned reader borrowing the conv-stem + local/global mixing of
PP-OCR/SVTR, the synthetic pretraining of TrOCR/Donut, and the guided
CTC training of GTC?

Short answer: v3 (span-supervised cross-attention) is the best measured
native reader and the span auxiliary is proven to kill the CTC saddle.
It still fails the tesseract bar on unseen fonts (10.9% exact, CER 0.430
vs tesseract 38.7%, CER 0.213). The binding constraint is no longer the
saddle or capacity. It is unseen-font generalisation: strip classification
accuracy is 91.05% seen vs 79.12% unseen at 3200 steps, and the v4 attempt
to fix that by widening to 58 fonts plus 5 transform dimensions at fixed
budget made unseen exact worse (6.1% at 6400 steps). The proposed reader
(Section 4) keeps v3's proven span supervision, adds the two things every
small winning OCR system has and ours lacks (a weight-sharing conv stem
for stroke features, and local-before-global encoder mixing), keeps CTC
as the pre-registered headline decode with AR as a reranking partner, and
pairs it with a phased font-diversity curriculum that widens fonts only
after the narrow pool is learned. Section 6 specifies the decisive
experiment, including the control that separates architecture from steps
and the sub-experiment that separates font diversity from dilution.

All "our" numbers below are from `train/research/OCR-SPECIALIST.md`
(v1-v4 appended arms) and `train/tools/ocr_specialist_proto.py`. External
numbers are from the primaries in References, cited inline.

## 1. What we measured

Setup, common to all arms: 16,000 train lines + 512 seen-font eval +
512 unseen-font eval, each 512x64 greyscale, one line per image (no
detector in scope). Train fonts 26 families (v1-v3) vs 9 held-out unseen
families (PT Serif, Nunito, Press Start 2P, Caveat, Bungee, Playfair
Display, Instrument Serif, Prata, Podkova), disjoint strings per split,
95/95 printable ASCII coverage verified per font. Text mix 30% prose-like
word salad / 30% code-like templates / 40% random strings. Sizes 10-32px,
three difficulty stages, curriculum easy then easy+medium then all.
Batch 64, AdamW lr 2e-3, 15% decoder-input corruption (targets intact),
vocab 98 chars. Image path: 64 strip tokens, 8px wide by full height,
linear 512 to 192 (`ocr_specialist_proto.py:661`, `:849`).

| arm | arch | params | steps | seen exact/CER | unseen exact/CER | notes |
|---|---|---|---|---|---|---|
| v1 shuffled | prefix-causal shared stack, AR only | 1,959,940 | 1600 | 0.0% / 0.901 | 0.0% / 0.913 | CPU |
| v1 curriculum | prefix-causal, AR only | 1,959,940 | 1600 | 0.0% / 0.831 | 0.0% / 0.874 | curriculum beats shuffled by ~0.07 CER |
| v1 cont | prefix-causal, AR only | 1,959,940 | 3200 | 3.7% / 0.537 | 3.1% / 0.685 | warm restart |
| v2 xattn | bidir encoder 2L + causal/cross-attn decoder 2L, CTC 1.0 + AR 0.5 | 2,060,804 | 1600 | 0.0% / 0.781 (CTC) | 0.0% / 0.810 (CTC) | CTC loss flat ~3.1 for 1600 steps (blank saddle) |
| v2 cont | same | 2,060,804 | 3200 | 5.3% / 0.341 (CTC); 10.6% / 0.455 (AR) | 2.0% / 0.533 (CTC); 6.1% / 0.610 (AR) | escape happens in restart, steps 1850-3100 |
| v3 span-aux | v2 + strip head, losses stripCE 1.0 + CTC 1.0 + AR 0.5 | 2,079,718 | 1600 | 14.8% / 0.275 (CTC); 23.1% / 0.331 (AR) | 5.5% / 0.481 (CTC); 11.7% / 0.515 (AR) | saddle gone by step 400 |
| v3 cont | same | 2,079,718 | 3200 | 29.1% / 0.221 (CTC); 43.8% / 0.205 (AR) | 10.9% / 0.430 (CTC); 18.8% / 0.424 (AR) | stripCE acc 91.05% seen / 79.12% unseen |
| v4 diversity | v3 arch, 58 fonts + shear/stroke/blur/contrast | 2,079,718 | 6400 | 19.7% / 0.275 (CTC) | 6.1% / 0.455 (CTC); 16.2% / 0.486 (AR) | stripCE 88.2% / 78.0%, gap unchanged ~10pts |
| tesseract | psm 7, n=256/split (baseline only) | - | - | 57.8% / 0.121 | 38.7% / 0.213 | bar to beat |

Three facts drive everything below.

1. Capacity and resolution are ruled out. The same strip8 model overfits
   64 held-out easy lines to 64/64 exact by step 150 (v1 pilot 3), and the
   v2 AR head memorises 64 easy lines by step 50. The deficit is
   generalisation across fonts and sample efficiency, not expressivity.
2. Supervised alignment kills the saddle by construction. v2 CTC loss
   sits at the blank-collapse plateau (~3.1 to 4.2) for 1600 steps; v3
   with renderer-known per-strip char labels (max pixel overlap of the
   true char span, `ocr_specialist_proto.py:218` strip labels, head at
   `:842`) departs between steps 300 and 400 (CTC 4.04@100 to 1.98@400
   to 0.51@1000). Headline CTC exact improves x5.5 seen and unseen at
   matched 3200 steps. This is the GTC idea with an oracle teacher:
   GTC [Hu et al. 2020] guides CTC with a learned attention teacher;
   a renderer gives the true alignment for free on synthetic data.
3. The remaining gap is font generalisation, measured three ways:
   stripCE accuracy 91.05% seen vs 79.12% unseen (v3 @3200); unseen CER
   exponent 0.27 vs seen 0.47 in the post-escape refit (v3), collapsing
   to 0.067 for unseen/CTC in v4's 3200-to-6400 segment; and v4's fixed-
   budget widening (26 to 58 families, 102k to 410k samples over roughly
   4x the conditions, clean-anchor fraction down to about 23% under
   independent transforms) leaving the seen-unseen strip gap at ~10pts
   while absolute unseen exact fell from 10.9% to 6.1%. Diversity at
   fixed budget diluted per-condition samples. It did not teach style
   invariance.

Note on the bar arithmetic. Tesseract unseen CER 0.213 with 38.7% exact
is not consistent with independent per-char errors (that would give
near-zero exact on ~25-char lines). Errors cluster by line: hard
fonts/sizes fail whole lines, easy lines are perfect. Beating the bar
therefore requires eliminating bad lines (tail reduction), not only
lowering mean CER. The experiment in Section 6 reports per-family exact
for this reason; a pooled number can hide one dead family.

## 2. Primaries: the shootout field and what each actually teaches

### 2.1 TrOCR (Li et al., AAAI 2023, arXiv:2109.10282)

Encoder-decoder transformer: DeiT/BEiT-pretrained vision encoder,
RoBERTa-pretrained text decoder, cross-attention randomly initialised.
Pretrain on large-scale synthetic data, fine-tune on labelled sets;
SOTA on printed, handwritten and scene benchmarks at release.

Usable lesson: cross-attention decoding is sample-efficient when the
encoder already represents strokes/shapes. The cross-attention layers
in TrOCR start random but sit between two pretrained towers.
Anti-lesson for us: we have neither tower. Our v2 cross-attention from
scratch plateaued near LM entropy for 1600 steps (AR loss 1.8-2.2),
exactly the missing-pretraining symptom. Also the RoBERTa decoder is a
strong LM prior: good for natural text, harmful for the 40% random
strings in our eval and a repetition of the v1 pilot2 LM-shortcut
failure (every image decoded to the same memorised template). Borrow
the architecture and the synthetic-pretrain-then-finetune shape. Do
not borrow a pretrained LM decoder. If anything, pretrain our encoder
self-supervised on rendered glyphs (masked-strip prediction); that is
cheap because rendering is free supervision.

### 2.2 Donut (Kim et al., ECCV 2022, arXiv:2111.15664) and SynthDoG

Swin encoder (hierarchical local windows) + BART decoder, end-to-end
OCR-free document understanding, pretrained on IIT-CDIP (11M pages)
plus SynthDoG synthetic documents (0.5M per language x4); the reading
task itself (image to plain text) is the pretraining task, in a
curriculum from synthetic to real.

Usable lessons, both scale down cleanly. (a) Hierarchical local
processing first: Swin's windowed stages learn local stroke features
before global mixing, which is the missing inductive bias in our v2/v3
encoder (global attention over strips from step 0, no local stage).
(b) Synthetic readout pretraining is the curriculum: Donut's gains come
from millions of synthetic reading examples before any downstream task,
not from the BART decoder. Anti-lesson: page-level input
(2560x1920), a large BART LM, and parsing supervision are all out of
scope and out of budget here. Scale down to line level, drop BART,
keep local-first encoding and synthetic-first training.

### 2.3 PP-OCR / PP-OCRv3 (Du et al. 2020, arXiv:2009.09941; SVTR, Du et al. 2022, arXiv:2205.00159)

The most relevant primary because it is our scale. PP-OCR's recogniser
is 1.6M params for 63 alphanumeric symbols (2.8M total system): a light
CNN backbone (MobileNetV3/PP-LCNet class) feeding a sequence model with
CTC. PP-OCRv3 replaces the RNN with SVTR: a single visual transformer
whose blocks alternate local mixing (neighbourhood attention, conv-like,
within-component stroke patterns) and global mixing (across components).
PP-OCRv3 also adopts GTC-style guided training (attention guides CTC
during training; CTC-only or joint decode at inference).

Usable lessons. (a) A CNN stem is non-negotiable at this scale: shared
3x3 kernels give vertical/horizontal jitter invariance for free. Our
strip linear (512 to 192 per token, `ocr_specialist_proto.py:837`)
bakes absolute y-position into the token vector: a glyph shifted up a
few pixels in an unseen font is a wholly new pattern. This is a
concrete candidate mechanism for the 79-vs-91 strip gap. (b) SVTR's
local-then-global mixing order. (c) Training data scale: PP-OCR-class
systems train on millions of synthetic (MJSynth/SynthText-derived) plus
real lines. We train on 16k lines seen 6.4 epochs. Data scale, not
architecture exotica, is most of their accuracy. (d) CTC inference is
the deployment default; attention heads are training-time guidance
(GTC) or a reranking partner.

### 2.4 CRNN (Shi et al., TPAMI 2016, arXiv:1507.05717)

CNN feature extractor + bidirectional LSTM over columns + CTC, trained
end-to-end, originally on synthetic MJSynth/SynthText at million scale.
Lesson: bidirectional column context matters (our bidirectional encoder
is the transformer analogue; v2 pre-flight confirmed strip-0 output
moves when strip 63 changes) and CTC needs data scale to escape its
alignment saddle. Our v3 span supervision is a stronger alignment
teacher than CRNN ever had, which is why v3 escapes in 400 steps where
CRNN-class training needs orders of magnitude more samples. Keep span
supervision while training on synthetic renders; use GTC-style learned
guidance only if a future real-scan fine-tune has no spans.

### 2.5 Guided CTC (Hu et al., AAAI 2020, arXiv:2002.01276)

CTC and attention are the two classical decoders; GTC trains both
jointly so the attention branch's learned alignment guides the CTC
branch, then decodes CTC-only at inference with most of the attention
accuracy at CTC speed. Directly maps to our v2/v3 situation, with one
upgrade: on rendered data the attention teacher can be replaced by the
true renderer alignment (spanCE), which is strictly better. The
deployable-inference lesson stands: train with every supervision
available, decode with the head that is pre-registered, and treat
CTC+AR joint scoring as a measured reranking option, not a post-hoc
headline switch.

### 2.6 LM-shortcut guardrails: PARSeq (Bautista and Atienza, ECCV 2022, arXiv:2207.06966), ABINet (Fang et al., CVPR 2021, arXiv:2103.06495)

PARSeq trains shared-weight AR models over permuted orders, unifying
context-free (visual-only) and context-aware decoding, and shows the
AR decoder's LM prior both helps natural words and actively corrupts
correct visual reads. ABINet makes the same point from the other side:
an explicit LM that can override the visual model needs noise-trained
inputs and iterative correction to stay honest. Our v1 already hit the
failure (pilot2: fixed template output regardless of image) and the
v1/v2/v3 arms already carry the standard countermeasures (15% input
corruption, 40% random strings). The proposal adds PARSeq's
context-free branch explicitly: on 10% of examples the decoder input is
all PAD except BOS, forcing a visual-only read through the same AR
head. Cheap, and it protects the random-string slice where an LM prior
can only hurt.

### 2.7 Synthetic-data primaries: Jaderberg et al. (ECCV 2014), Gupta et al. (CVPR 2016, arXiv:1604.06646)

MJSynth: 9M synthetic word images rendered across many fonts/backgrounds,
training recognisers with no human labels. SynthText: 800k images, text
rendered into natural backgrounds with geometry-aware placement.
Lesson for the font plan: font diversity worked at 9M-image scale in
2014 because per-font sample counts stayed large. At 16k lines it
dilutes (our v4). Any diversity widening must be bought with steps or
with new renders, never funded by slicing the same 102k samples thinner.
Our renderer already emits exact spans, which neither primary had;
that is an asset to keep.

### 2.8 Tesseract (Smith 2007; LSTM recogniser since 4.0)

The bar: 57.8% seen / 38.7% unseen exact, CER 0.121/0.213, psm 7 on the
same held-out images (n=256/split). It benefits from crop-given
single-line mode here (no detection errors charged to it) and from
training across very many fonts. It is a legitimate deployment bar but
a soft one in one respect: its errors cluster (Section 1), so beating
pooled exact while losing whole families would be a hollow win. The
decisive experiment therefore charges per-family exact against both
systems.

## 3. Shootout verdict before the new experiment

On measured evidence at matched budget:

- Prefix-causal shared backbone (v1) loses. At 3200 steps its unseen
  CER (0.685) is worse than v2 CTC (0.533) and v3 (0.430), and its
  conditioning path (text attending back through 64 prefix tokens) is
  the documented weak-gradient bottleneck. Its one advantage is
  integration: a shared causal stack with KV cache drops into the main
  model unchanged, and its decode reuses the main LM. That advantage
  does not overcome a 2.5x CER deficit at our scale. Keep v1 as the
  integration fallback, not the reader.
- Cross-attention / CTC-primary (v2) beats v1 on CER but the CTC
  saddle eats the first 1600 steps. Cross-attention alone did not fix
  emergence; the AR head plateaued near LM entropy too.
- Span-supervised cross-attention (v3) is the current champion. It is
  also a training-only trick: span labels exist only because we render.
  For the deployed reader that is fine (training data is rendered;
  inference needs no spans), and it is the strongest sample-efficiency
  lever we have measured (x5.5 exact at matched steps).
- The open question the shootout must answer is whether the conv stem
  + local mixing + phased diversity (Section 4/5) steepens the unseen
  slope enough to get past tesseract, or whether at this scale the
  remaining lever is raw synthetic data volume (the PP-OCR/Jaderberg
  lesson). Both hypotheses are cheap to test (Section 6); neither
  requires new infrastructure.

## 4. Proposed reader (arm D): v3 plus stem, local mixing, scheduled span loss

Design rule: minimal edits to the existing `ReaderX`
(`ocr_specialist_proto.py:833`); every change maps to a named primary
lesson or a measured failure. Param budget stays within plus or minus
10% of v3's 2,079,718 so the shootout is architecture, not size.

1. Conv stem replaces the strip linear projection (`:837`, `:849`).
   Input (B,1,64,512):
   - Conv2d 1 to 24, k3, stride (1,2), pad 1, GroupNorm, GELU: output 24x64x256
   - Conv2d 24 to 48, k3, stride (2,2), pad 1, GroupNorm, GELU: output 48x32x128
   - Conv2d 48 to 32, k3, stride (2,2), pad 1, GroupNorm, GELU: output 32x16x64
   - Reshape to 64 tokens of 32x16=512, Linear 512 to 192 (same shape and
     cost as today's in_proj, weight-shared stroke features instead of
     absolute-position patterns; T=64 axis preserved so CTC, span labels
     and the 64-strip eval remain comparable to v2/v3).
   Stem params: about 24k (216 + 10,368 + 13,824), proj unchanged at
   98,304. Source: PP-OCR CNN stem + CRNN lesson (2.4/2.3).
2. Local-before-global encoder mixing (SVTR lesson 2.3, Donut lesson
   2.2): inside each `EncBlock` (`:787`), before global attention, add a
   residual depthwise Conv1d over the strip axis (d192, kernel 5,
   groups=192) plus pointwise Linear 192 to 192. Cost about 38k per
   block, 76k total; fund it by ff 640 to 608 in the encoder blocks
   (saves about 25k) and accept a net of roughly plus 50k (2.4% over
   v3). Exact count is whatever the code prints; assert within plus or
   minus 10% before training, same discipline as the v2 ff768 deviation
   was handled (re-run at ff640, deviation artifacts excluded).
3. Heads and losses unchanged in form: stripCE (span, from
   `strip_labels_for`, `:218`) + CTC 1.0 + AR CE 0.5, encoder outputs
   feeding all three (`:841` ctc_head, `:842` strip_head, cross-attention
   decoder `:802`). One change: span weight schedule. v3 shows span
   supervision does its work by step 400 (saddle escape); holding it at
   1.0 forever anchors the encoder to one max-overlap labelling rule
   (ties and rotated-span approximations included). Arm D1 schedules
   stripCE 1.0 for the first 25% of steps, then 0.3. Arm D2 holds 1.0
   constant. D2 is the control; C (v3) already measures constant-span
   without the stem.
4. Context-free decoder examples (PARSeq lesson 2.6): with probability
   0.10 per example, replace decoder input ids after BOS with PAD
   (targets and CTC/span targets untouched). On top of the existing 15%
   corruption (`:1029`).
5. Decode, pre-registered: headline = CTC greedy (comparable to v2/v3
   tables). Secondary = AR greedy. Tertiary candidate = joint rerank:
   candidates {CTC greedy string, AR beam-4 strings}, scored by
   CTC logprob + AR logprob (GTC joint scoring, lesson 2.5). Report the
   oracle-of-three as a diagnostic only. No post-hoc headline switching:
   in v2/v3 AR exact beat CTC exact in most cells, which is exactly the
   temptation pre-registration exists to block.

Kept deliberately out (ponytail): strip4 tokens (T=128) are the obvious
next probe (finer CTC frames, PP-OCR uses width/4) but they change the
span-label grid and break comparability with v2/v3 strip accuracy.
Named follow-up if D wins, with its own falsifier. Encoder
self-supervised pretraining (masked strips, TrOCR lesson) is also
deferred: span supervision already provides dense per-token labels on
synthetic data, so masked prediction adds little until real-scan
fine-tuning. Per-line style latent conditioning is skipped: the
bidirectional encoder can already infer style from line context, and
the pseudo-font data plan (Section 5) tests style invariance where it
belongs, in the data.

## 5. Font-diversity plan (fixing v4, not repeating it)

V4's failure mode, stated as rules for the new plan:

- R1. Never widen and slice at the same time. Diversity is bought with
  steps or new renders. Per-condition samples must not fall.
- R2. Width before depth is backwards. Learn the narrow pool first
  (v3 recipe), then widen. This mirrors the already-validated
  easy-to-hard curriculum (v1: curriculum beat shuffled by ~0.07 CER).
- R3. Keep a clean anchor. At least 50% of samples in every phase are
  clean, untransformed renders like the eval distribution. V4's
  independent transforms left about 23% clean.
- R4. Dedupe near-identical families. 15 of v4's 58 families are Meslo
  Nerd Font spacing variants: same glyph shapes, different advancement.
  Collapse spacing-variant families to one representative each (group
  by family stem after stripping variant suffixes) before counting
  "58". Effective shape diversity in v4 was materially below 58.
- R5. Style must be consistent within a line and reused across lines.
  An unseen font is one consistent style shift applied to every glyph
  in the line, shared by all lines in that font. Per-row independent
  jitter teaches noise invariance. Per-family morph parameters teach
  style invariance, and let the bidirectional encoder use line context
  to infer and normalise style. This is the mechanism v4 lacked.

Phased schedule for arm E (D arch, diversity curriculum), fractions of
total steps:

- Phase A (0-40%): v3 pool exactly (26 families, no transforms, clean
  anchor 100%). Exit criterion measured, not assumed: stripCE seen
  accuracy and CTC loss on the v3 trajectory (saddle gone by ~400
  steps at this scale; if not, the stem broke something, stop).
- Phase B (40-75%): widen to the deduped pool (real families with
  >=90/95 ASCII coverage from `build_font_pool_v4`, `:353`, minus Meslo
  variant duplicates, minus the held-out 9 by name and file as today).
  Transforms at half v4 rates: shear 15% (span-exact recomputation as
  in `:478`), stroke dilate/erode 10% each, blur 10%, contrast 15%.
  Clean anchor: 50% of each batch drawn from Phase-A distribution.
- Phase C (75-100%): pseudo-fonts enter. For each of the 26 base
  families create 2 morph variants with a fixed parameter vector per
  pseudo-family (weight: dilate or erode level; shear in
  U(-0.10, 0.10);x-scale via horizontal squeeze 0.85-1.15 applied to
  spans; size offset), reused for at least 400 lines each in the pool.
  Span policy: shear and squeeze recompute spans exactly (same
  parallelogram method as `:482`); stroke morphs leave spans unchanged
  (ink edge shift at most 1px, same approximation as v4, labelled).
  Pseudo-families are excluded from eval. Held-out real families stay
  held out in all phases.

Data volumes. Phase A/B reuse the existing 16k-line pools at more
steps (Section 6 budgets 6400-25600 steps, i.e. 410k-1.6M samples seen,
15-100x the distinct lines: repetition is fine, v3 already runs 12.8
epochs at 3200 steps). Pseudo-fonts need new renders only for Phase C
rows. Render cost measured: 117-219 img/s. A 64k-line Phase-C pool is
about 5-9 minutes of rendering. There is no infrastructure excuse for
16k lines; the binding cost is training steps, and v3 walls are
92s/1600 steps on GPU1, so 25.6k steps is about 25 minutes.

Measuring diversity itself (sub-experiment DIV, Section 6): train on
N in {8, 26, deduped-all} families under (i) fixed total samples and
(ii) fixed per-family samples. Plot unseen exact and stripCE gap vs N.
Prediction, stated in advance: (i) is non-monotonic (v4 replicated),
(ii) is monotonic improving with diminishing returns past about
26-40 real shape families, because shared stroke primitives saturate.
If (ii) is flat, the diversity hypothesis is dead at this scale and
the remaining lever is raw volume plus the stem; say so and stop
widening.

## 6. Decisive unseen-font experiment

### 6.1 Arms (all matched: data v3 pool unless stated, batch 64, lr 2e-3
cosine/warmup 100, curriculum, corruption 15%, params within plus or
minus 10% of 2.08M, same seeds)

| arm | arch | purpose |
|---|---|---|
| A | v1 prefix-causal (existing `build_model`, `:588`) | integration fallback baseline, rerun on GPU at matched steps for a complete table |
| B | v2 xattn CTC+AR (existing) | saddle reference |
| C | v3 xattn + span constant (existing) | champion to beat |
| D1 | Section 4 reader, span scheduled 1.0 to 0.3 | stem+local+schedule |
| D2 | Section 4 reader, span constant 1.0 | isolates schedule |
| E | D1 schedule + Section 5 phased diversity | arch x diversity |
| F | C arch, 8x steps of the others | steps-only control: separates architecture from budget |

Shootout phase budget: 3200 steps per arm (the v3 comparison point,
about 200s GPU per arm for B-E, more for A on CPU rules or GPU if free
under the same poll discipline v2/v3 used). Two seeds for C vs the
winner only; one seed for screening arms A/B/D2/F.

Continuation phase: the shootout winner and C both continue warm-restart
to 12800 steps; E continues its phase schedule across the full run.
Report the segment exponent (log CER vs log steps, post-step-400 probes,
same method as v2/v3 refits) for 1600-to-6400 and 6400-to-12800 segments.
The gate for scaling further is unseen exponent at least 0.30 on the
last segment (v3 managed 0.27 unseen, v4 collapsed to 0.067; a reader
whose slope is flattening toward 0.07 will not reach tesseract by
steps, and Section 6.4 says what to do then).

### 6.2 Eval protocol (the part that makes it decisive)

- Primary unseen set: the original held-out 9 families, n=512, byte-
  identical images to v2/v3/v4 and to the tesseract measurement.
  Comparability is preserved; per-family exact is reported for all 9
  (the harness already computes it, `eval_split_xattn` per-family
  dict, `:936`). Tesseract per-family exact on the same 512 is measured
  in the same run (psm 7, plus psm 6 as a sensitivity check, labelled
  secondary).
- Secondary unseen sets (leave-family-out): partition the 26 train
  families into 5 folds stratified by class (serif / sans / mono /
  display), about 5 families per fold. For the winner vs C only: train
  on 4 folds, eval 512 lines on the held fold, same render attrs.
  Report median fold exact and worst fold. Rationale: the original 9
  contain extreme outliers (a pixel font, a handwriting font, a display
  font) and may be systematically harder or easier than a typical
  unseen family. A reader that beats tesseract only on the original 9,
  or only on LOFO folds, has not beaten tesseract on unseen fonts.
  Tesseract is measured on every LOFO eval set too.
- Seen-font eval (n=512) reported throughout as the memorisation
  control. Gate 2 from v1 (unseen <50% while seen >=90% implies font
  memorisation) is checked on every arm.
- Negative control: one arm evaluated on blank/noise images must give
  near-zero exact. Any arm that "reads" blank images has an LM shortcut
  and is disqualified regardless of headline numbers (the v1 pilot2
  failure, institutionalised as a gate).
- Metrics per arm per split: CTC exact/CER (headline), AR exact/CER,
  rerank exact/CER, stripCE accuracy (seen/unseen gap in points),
  per-family exact, saddle-escape step (first step CTC loss < 2.0),
  wall, params. Headline decode is CTC greedy, pre-registered in
  Section 4 item 5.
- Statistics: n=512 unseen. Unpaired SE at p=0.39 is about 2.2pp, so a
  38.7% to 42% "win" is noise. Decision rule uses the paired comparison
  on identical images (McNemar on discordant lines vs tesseract).
  Pre-registered win condition: unseen exact at least 48% on the primary
  set (38.7% + about 9pp, beyond paired noise at any plausible
  discordance rate) AND unseen CER below 0.213 AND McNemar p < 0.05,
  with no primary family at 0% exact where tesseract exceeds 20%.
  Median LOFO fold must also beat tesseract's median LOFO fold. Anything
  less is "promising, scale it", not "beats tesseract".
- No peeking: model selection (which arm scales, rerank on/off, span
  schedule) uses seen-font eval plus one LOFO fold designated
  validation. The primary 9-family set is read once per arm at its
  budgeted endpoint. This mirrors the v1 convention (eval splits are
  the test; curves are probes).

### 6.3 Scale-up recipe if the shootout winner clears its gates

Arithmetic, labelled as extrapolation from measured slopes (v3 unseen
exponent 0.27, seen 0.47; v4 unseen 0.067 warns slopes flatten):

- Beating tesseract needs unseen CER 0.430 (v3) to below 0.213: a 2x
  error reduction. At exponent 0.27 that is a 13x step increase over
  3200 (about 42k steps, 2.7M samples, about 40 min GPU at v3's
  92s/1600 steps). At exponent 0.47 it is 4.4x (about 14k steps).
  If D/E steepens the unseen exponent to at least 0.35, the requirement
  drops to about 7x (22k steps, about 22 min). All of these are cheap;
  the risk is slope flattening, which is why the continuation phase
  measures the 6400-to-12800 segment before committing.
- The 80% gate from v1/v2/v3 (unseen exact >=80%, CER proxy about
  0.02) needs a 20x CER reduction from v3: at exponent 0.27 that is
  not a steps plan (the v3 refit already said so). It requires the
  exponent itself to change (stem + diversity + data volume), measured
  over at least two doublings before believing any extrapolation.
- Data volume for the scale-up: keep the 16k-line pool and buy samples
  with epochs (v3 already does 12.8 epochs at 3200 steps), adding the
  Phase-C pseudo-font renders (Section 5) for style diversity. Render
  once (minutes), train many epochs. Revisit pool size only if epochs
  saturate, measured as train-set strip accuracy hitting ceiling while
  unseen stalls (memorisation signature, gate 2).

### 6.4 Falsifiers and pivots (decided in advance)

1. If D1/D2 do not beat C on unseen CER at matched 3200 steps, the
   conv-stem/local hypothesis is dead at strip8. Pivot: strip4 probe
   (T=128) as arm G, otherwise to data volume only (arm F result
   becomes the plan). Do not iterate stem shapes; one shot was the deal.
2. If D beats C but E (diversity phases) does not beat D, and DIV(ii)
   is flat in N, font diversity is dead at this scale. Pivot: volume
   (PP-OCR lesson) plus pseudo-fonts only. Stop widening real families.
3. If the winner's unseen exponent on 6400-to-12800 is below 0.15, steps
   scaling is dead regardless of endpoint exact. Pivot decision is
   data: 10x synthetic volume (160k lines, about 20 min render,
   trained 2-3 epochs) following Jaderberg/Gupta scale, keeping span
   supervision. If that still flattens, the honest conclusion is that
   2M params from scratch does not beat tesseract unseen, and the
   remaining option is test-time style adaptation: fine-tune only the
   strip head on 16 labelled lines of the target font (oracle diagnostic
   in the shootout: report adapted stripCE gap as a measurement, not a
   shipped feature).
4. If AR/rerank keeps beating CTC exact at scale by more than 5pp, the
   pre-registered headline is revisited once, on validation folds only,
   with the rerank rule frozen before the primary set is next read.
   GTC's premise is that CTC-only inference loses little; if our data
   contradicts it, that is a measured finding, not a silent switch.

### 6.5 Implementation notes (no new files beyond arms in the proto)

- D arch lives in `build_model_xattn` as a `conv_stem=True, local_mix=True`
  option, reusing `ReaderX.encode/decode` (`:854`, `:861`) and the
  training loop (`do_train_xattn`, `:946`) with two added args:
  span schedule (constant vs step-decayed) and context-free probability.
  Tests before any training run, same bar as v2/v3 pre-flights: decoder
  causality delta exactly 0.0 (future char change), encoder
  bidirectionality (strip-0 moves when strip 63 changes), stem output
  shape (B,64,192), synthetic span-label case exact, CTC collapse unit
  correct, blank-image negative control near zero exact.
- E phases live in the render/sample layer, not the model: Phase A is
  data_v3 unchanged; Phase B pool from `build_font_pool_v4` with the
  dedupe filter and clean-anchor sampling in `do_train_xattn` pool
  selection (`:1000`); Phase C pseudo-families recorded in `meta.json`
  like v4 transforms (`:520`), spans recomputed where the transform is
  geometric. Eval splits stay byte-identical to v3 in all phases
  (assert sha256, as v4 did).
- Every arm writes the same result JSON shape (`:1095`): arch string,
  params, steps, losses, per-family exact, strip accuracy, wall. The
  shootout table is then a read of result files, not a transcription.

## 7. What we are explicitly not doing

- No pretrained TrOCR/Donut/PaddleOCR weights, no external OCR in the
  model path (tesseract stays baseline-only, as in v1-v4). Borrowed are
  architectures and training shapes, verified against primaries.
- No detector, no page/block reading. Line reading is still the
  isolated gate; the block arm remains the named follow-up gated on it.
- No headline shopping across CTC/AR/rerank, no widening fonts at fixed
  steps again, no capacity increases beyond the plus or minus 10%
  param band without a new measured justification.
- No claim that beating 38.7% pooled exact equals the v1 gate (80%
  unseen). Beating tesseract is the milestone that proves the reader;
  the gate is the deployment bar. Conflating them is how v1's
  "generalisation is nearly free" read (true only because nothing had
  been learned yet) survived into planning.

## References

- Graves, A., et al. Connectionist Temporal Classification: Labelling
  Unsegmented Sequence Data with Recurrent Neural Networks. ICML 2006.
  (CTC loss, blank/collapse, the saddle we measured in v2.)
- Shi, B., et al. An End-to-End Trainable Neural Network for
  Image-based Sequence Recognition and Its Application to Scene Text
  Recognition (CRNN). IEEE TPAMI 2016. arXiv:1507.05717.
  (CNN + bidirectional sequence model + CTC at synthetic scale.)
- Jaderberg, M., et al. Reading Text in the Wild with Convolutional
  Neural Networks. ICCV 2014; and Synthetic Data and Artificial Neural
  Networks for Natural Scene Text Recognition. 2014 (MJSynth, 9M
  synthetic word images). (Synthetic scale makes font diversity work.)
- Gupta, A., Vedaldi, A., Zisserman, A. Synthetic Data for Text
  Localisation in Natural Images (SynthText). CVPR 2016.
  arXiv:1604.06646.
- Li, M., et al. TrOCR: Transformer-Based Optical Character Recognition
  with Pre-trained Models. AAAI 2023. arXiv:2109.10282.
  (DeiT/BEiT encoder + RoBERTa decoder, synthetic pretrain then
  fine-tune; cross-attention with pretrained towers.)
- Kim, G., et al. OCR-Free Document Understanding Transformer (Donut).
  ECCV 2022. arXiv:2111.15664. (Swin encoder + BART decoder; SynthDoG
  synthetic reading pretraining curriculum.)
- Du, Y., et al. PP-OCR: A Practical Ultra Lightweight OCR System.
  2020. arXiv:2009.09941. (1.6M-param recogniser for 63 symbols; light
  CNN backbone + CTC; our scale anchor.)
- Hu, W., et al. GTC: Guided Training of CTC Towards Efficient and
  Accurate Scene Text Recognition. AAAI 2020. arXiv:2002.01276.
  (Attention-guided CTC training, CTC-grade inference.)
- Du, Y., et al. SVTR: Scene Text Recognition with a Single Visual
  Model. 2022. arXiv:2205.00159. (Local mixing for intra-character
  strokes, global mixing for inter-character context; PP-OCRv3
  recogniser.)
- Fang, S., et al. Read Like Humans: Autonomous, Bidirectional and
  Iterative Language Modeling for Scene Text Recognition (ABINet).
  CVPR 2021. arXiv:2103.06495. (Explicit LM must be noise-trained or
  it overrides the visual model.)
- Bautista, D., Atienza, R. Scene Text Recognition with Permuted
  Autoregressive Sequence Models (PARSeq). ECCV 2022.
  arXiv:2207.06966. (Context-free visual-only decoding as a first-
  class training mode.)
- Smith, R. An Overview of the Tesseract OCR Engine. ICDAR 2007.
  (Baseline system; LSTM recogniser in current releases.)
- Local measurements: `train/research/OCR-SPECIALIST.md` (v1-v4 arms,
  tesseract bars, saddle and stripCE diagnostics);
  `train/tools/ocr_specialist_proto.py` (Reader `:643`, ReaderX `:833`,
  span labels `:218`, v4 pool builder `:353`, training loops `:946`
  and `:1116`).
