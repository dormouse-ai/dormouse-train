# RESEARCH50: native image tokens that learn copy in ≤2000 steps

Question: the 1024 tok/img encoder mechanism passes (grads flow, counters fire)
but in-model OCR fails: exact@128 = 0 at 2000 steps, and still 0/500 at 8000
steps (`VISION-SMOKE2.md:126-128`). The norm-fix probe then refuted the scale
diagnosis (below). Design a tower/readout that learns highlighted-line copy
within a 2000-step budget, with a decisive probe and an exact-line gate.

Verdict up front: output scale is not binding (proven, section 1). The binding
set is (1) no direct supervision on encoder tokens, (2) a 1024-token span the
answer must search through 8 decaying KDA layers and 4 raster-RoPE GQA layers,
(3) square 16px patches that cut 9.64px-advance mono glyphs across patch
borders. The spec in section 4 fixes all three with measured levers only:
2x2 merge to 256 tokens, renderer span supervision (the v3 specialist lever,
5.5x exact at matched steps), post-merge 2D position embeddings, token-RMS
marker/format init. Cross-attention (TrOCR/Donut form) is the pre-registered
fallback arm, not the primary, because it is the only invasive change.

## 1. Measured evidence (all local)

| run | setup | result | source |
|---|---|---|---|
| vision smoke B | 512px, patch16, 1024 tok, 2L mixer @256, ckpt-init, curriculum, 8000 steps | exact@128 0.000 (best 1/128 @1000), full-val 0/500, loss plateau ~0.95 | `VISION-SMOKE2.md:74-96,126-128` |
| same, diagnosis | teacher-forced val128 | real 6.42, shuffled 6.43, blank 6.65 nats: image identity worth 0.01 nat; greedy output = 2 template lines | `VISION-SMOKE2.md:100-105` |
| same, encoder state | after 8000 steps | grad > 0 every eval, out_proj std 0.043 vs init 0.02, output norm ~181 vs text tokens 5-15, highlighted band not distinguished in magnitude | `VISION-SMOKE2.md:106-109` |
| norm-fix probe | per-token RMSNorm + per-channel gain to token RMS (0.6532 measured), marker rescaled to token RMS, else identical to B | gate (ii) PASS (out RMS 1.164, band 0.327-1.306); gate (i) FAIL: shuffled-real delta 0.007 nat vs >=1.0 required; exact curve matched B cell for cell; stopped at 2000 | `VISION-SMOKE2.md:168-197` |
| format rows | specials in ckpt are exactly zero rows; after 8000 steps user 0.088, assistant 0.071, marker row norm 12.2 (vec 30.8) | prefix carried by near-zero vectors, marker is a spike; marker grad <=0.0015 | `VISION-SMOKE2.md:22-24,96,110-114` |
| overfit probe | 400 steps on 256 shortest train rows (8-12 chars) | train exact 49.2%, val128 1/128: path carries memorized copy, generalization through this readout does not | `VISION-SMOKE2.md:41-43,121-123` |
| OCR specialist v1 | strip8 (64 tok), prefix-causal shared stack, d192 4L, CTC aux, 15% corruption | 0.0%/0.0% exact @1600; cont @3200: 3.7% seen / 3.1% unseen, CER 0.537/0.685 | `OCR-SPECIALIST.md:80-90` |
| specialist v2 | bidirectional strip encoder + cross-attn decoder + CTC primary | @3200: AR decode 10.6%/6.1% exact (best native arm), CTC decode CER 0.341/0.533; CTC blank-collapse saddle flat ~3.1 for 1600 steps | `OCR-SPECIALIST.md:177-215` |
| specialist v3 | v2 + renderer char-span supervision (stripCE 1.0 + CTC 1.0 + AR 0.5) | saddle gone (CTC departs plateau steps 300-400); @3200 CTC exact 29.1%/10.9%, AR 43.8%/18.8%: 5.5x v2 at matched steps; stripCE acc 91.1% seen / 79.1% unseen | `OCR-SPECIALIST.md:236-259` |
| specialist v4 | v3 + 58 fonts x 5 transform dims | @6400 unseen exact 6.1%, worse than v3 @3200: diversity dilution at fixed budget | `OCR-SPECIALIST.md:311-338` |
| capacity control | strip8 model, 64 fixed easy lines, 300 steps | 64/64 exact by step 150: resolution/capacity ruled out; conditioning emergence is the wall | `OCR-SPECIALIST.md:69-72,105-107` |

Reading of the table:

1. **Scale is exonerated.** Putting encoder output at exactly token RMS and
   the marker at token RMS changed neither the TF identity delta (0.007 vs
   0.01 nat) nor a single exact-match cell through 2000 steps
   (`VISION-SMOKE2.md:186-197`). Do not spend another probe on norms.
2. **The encoder is alive but unsupervised.** It receives gradient only
   through answer CE, diluted across a 1024-token search problem. The one
   intervention that supervises encoder tokens directly (v3 span labels)
   produced the largest measured gain in this program (5.5x exact, saddle
   killed at steps 300-400 instead of 1600+).
3. **Prefix-causal readout is the weak path.** At matched steps, AR with
   cross-attention (v2/v3) beats prefix AR (v1) on CER and exact
   (10.6% vs 3.7% @3200). In the main model the same weakness is worse:
   8 of 12 layers are KDA with per-channel decay alpha ~0.982/token at init
   (half-life ~38 tokens, `kda.py:70-73`), so raster-early patches are
   attenuated by ~0.982^1024 ~ 1e-8 in KDA state before the answer reads
   them; only the 4 GQA layers can retrieve, with 1D RoPE where vertical
   neighbours sit 32 positions apart (`NATIVE-MULTIMODAL.md:182-210`).
4. **Geometry is anisotropic in reality, square in the encoder.** Mono
   advance at font 16 is 9.64px/char; line height 24px
   (`NATIVE-MULTIMODAL.md:257-259`, `gen_ocr_smoke.py:26-30`). A 16x16 patch
   spans 1.66 chars and 0.67 lines. The specialist's 8px strip (0.83 char
   advance, full line height) is the measured-good tokenization for copy;
   patch16 was never probe-validated for glyphs.

## 2. Primaries: what each one actually teaches here

- **SigLIP** (Zhai et al., arXiv:2303.15343) and **SigLIP 2**
  (Tschannen et al., arXiv:2502.14786; repo ledger `research/vision/NOTES.md:20-25`):
  sigmoid contrastive loss, locked-image tuning works with a *pretrained*
  encoder trained on 40B examples. Lesson, inverted for us: our encoder is
  fresh (1,989,376 params, `vision_encoder.py:64-70`), so there is no
  alignment to borrow. SigLIP's recipe cannot be copied at 2000 steps; its
  resolution result can: So400m DocVQA 35.4 @224px to 65.9 @384px
  (`research/vision/REPORT.md:55`). Spend tokens on resolution where the
  target lives, not on uniform coverage.
- **NaViT** (Dehghani et al., arXiv:2307.06304, "Patch n' Pack"): patchify
  at native aspect/resolution, pack multiple images into one sequence with
  block-diagonal attention, no resize-to-square. Lesson: token budget
  should follow content. For the probe, the block image is still square,
  but the *inserted span* should be packed to the merged content grid
  (section 4), and the line-crop staging arm (section 5) is the NaViT form:
  native 512x64 aspect, no padding waste.
- **AnyRes / slice encoding** (LLaVA-NeXT/InternVL family; measured in repo
  ledger: slice-based encoding beats global encoding, early intra-ViT
  compression cuts FLOPs 55.8%, `research/vision/NOTES.md:96-98`): cut the
  page into tiles at native resolution plus a global view. Lesson for the
  block task: the highlighted band is a tile-level fact. Span supervision
  (below) teaches the encoder to gate on the band, which is the cheap,
  learned version of slicing; explicit slicing is the fallback if gating
  does not emerge (section 6).
- **TrOCR** (Li et al., arXiv:2109.10282): pretrained ViT encoder +
  pretrained text decoder, cross-attention at every decoder layer,
  synthetic pretraining then fine-tune. Two of its three ingredients exist
  here (text-pretrained backbone; synthetic renderer data). The missing
  one is per-layer cross-attention to encoder outputs. Local measurement
  prices this ingredient at ~3x exact over prefix at matched steps
  (section 1, rows v1 vs v2). It is real surgery in this stack, so it is
  arm C, gated by failure of arm B2, not bundled into the primary.
- **Donut** (Kim et al., arXiv:2111.15664): Swin encoder + BART decoder,
  OCR-free, cross-entropy only, synthetic pretraining. Same readout
  lesson as TrOCR, plus locality: hierarchical windowed attention keeps
  glyphs separable before any global mixing. Our 2-layer bidirectional
  mixer @256 is the minimal version; the merge must happen *after* mixing
  (glyphs already separated into channels), never as raw-pixel pooling.
- **Qwen2-VL** (arXiv:2409.12191; repo ledger `research/vision/NOTES.md:70-74`):
  2D-RoPE + 2x2 MLP merge after the ViT: 256 patches to 66 tokens, locality
  preserved, span cut 4x. This is the direct precedent for the merge in
  section 4 and for 2D position handling in the GQA layers.

## 3. Diagnosis, ranked

1. **Readout/supervision (binding).** Encoder tokens get no direct loss;
   the answer must retrieve ~1 highlighted row from 1024 tokens through
   decaying KDA state and raster-RoPE GQA. TF identity delta 0.01 nat says
   the backbone learned to ignore which image is present
   (`VISION-SMOKE2.md:100-102`).
2. **Span geometry (binding, coupled).** 1024 inserted tokens for a
   ~35-char target; 95% of the span is distractor lines. Every step pays
   prefill and decay over the full span.
3. **Patch anisotropy (contributing).** 16x16 cuts glyphs; strip8 is the
   measured-good copy tokenization (`OCR-SPECIALIST.md:36-42,69-72`).
4. **Scale/marker (exonerated as binding, kept as hygiene).** Norm-fix
   probe: gate (ii) pass, gate (i) fail by 140x. Marker/format init at
   token RMS is still specified because zero rows are a needless handicap
   (format rows moved <=0.09 in norm over 8000 steps), but no gain is
   claimed for it.

## 4. Spec sheet: tower + readout v2

Budget held fixed: ckpt-init backbone (d768, 12L, 8 KDA + 4 GQA), batch 16,
2000 steps, backbone lr 1e-4 /encoder lr 1e-3 (5e-4 backbone explodes in 5
steps, `VISION-SMOKE2.md:36-40`). All changes are in `vision_encoder.py`
plus renderer labels and smoke-script flags; backbone blocks untouched in
arm B2.

### 4.1 Token geometry

- Input unchanged: `[B, 1024, 768]` patch16 raster in [-1,1]
  (`vision_encoder.py:33-46`), greyscale replicated to RGB.
- Encoder internal unchanged: in_proj 768x256, factorised row/col @256,
  2-layer bidirectional mixer @256/ff1024, RMSNorm(256), out to 256
  (existing 1,989,376 params; final norm stays *inside* the encoder at
  width 256, `vision_encoder.py:105,129-130`).
- **New: 2x2 merge after the mixer.** Reshape grid 32x32 to 16x16 macro
  cells; concat each 2x2 neighbourhood (4x256=1024 ch), `Linear(1024->768,
  bias=False)` (786,432 params, Qwen2-VL form). Inserted span: **256
  tokens** (16x16 macro grid), each covering 32x32px. Glyph identity
  survives because mixing/separation already happened at patch16 in
  channel space before spatial merge (Donut locality argument, section 2).
- Seq len: prompt ~12 + marker 1 + 256 + assistant 1 + answer <~25 BPE +
  end 1 = ~296, padded to **384** (multiple of KDA chunk 64,
  `vision_smoke.py:234-235` precedent). Prefill span cost down 4x vs the
  1152 window; measured B arm ran ~1.6 s/step at 1152
  (`VISION-SMOKE2.md:32-33`), norm-fix arm wall 3431 s / 2000 steps at 1152
  (`VISION-SMOKE2.md:178`): probe wall estimate 15-25 min/arm at 384,
  labelled estimate, measure at step 50 and abort/re-plan if >3 h/arm
  (rule from `NATIVE-MULTIMODAL.md:450-455`).

### 4.2 Norm placement

- Backbone stays pre-norm RMSNorm per sublayer (`block.py:1-12`): no new
  norm at stream insertion. This is why the norm-fix probe could not move
  the needle: block entry already normalises a copy.
- Encoder output hygiene kept from the norm-fix probe (proven harmless,
  gate (ii) passed): per-token RMSNorm without affine + learned
  per-channel gain, init `token_rms / pre_norm_rms_c` calibrated on
  val[:16] (`vision_smoke.py:108-130,354-380`). Measured init values:
  token_rms 0.6532, gain mean/min/max 0.982/0.202/2.417
  (`VISION-SMOKE2.md:156-160`). Labelled hygiene, not a claimed fix.
- No norm inside the merge input beyond the encoder's own RMSNorm(256).

### 4.3 Marker and format scale

- `<|image|>` marker row (id 32773): drawn at table std, then rescaled so
  `a_row @ b` RMS = token_rms exactly (norm-fix method; measured rescale
  factor 0.586, RMS 1.116 -> 0.6532, `VISION-SMOKE2.md:154-159`).
- `<|user|>`, `<|assistant|>`, `<|end|>` (ids 32768-32770): same treatment
  instead of the current zero rows (`VISION-SMOKE2.md:22-24`). Rationale:
  rows starting at exact zero under lr 1e-4 moved only 0.07-0.09 in norm
  over 8000 steps; RMS init removes that dead start. No exact-match gain
  claimed; this unblocks the prefix format so the probe measures readout,
  not embedding wake-up.

### 4.4 Positions and readout (arm B2)

- Insert merged 256 tokens at the marker span via the existing
  `insert_vision_encoder` scatter (`loops.py:672-724`); marker keeps its
  own embedding.
- **Post-merge 2D embeddings:** learned row+col tables @768 on the 16x16
  macro grid (2x16x768 = 24,576 params), init `N(0, INIT_STD)` following
  the existing row/col precedent (`vision_encoder.py:91-95`), added after
  the merge linear. This gives GQA a true 2D address on top of the encoder's
  pre-mixer row/col signal, without touching RoPE plumbing in pretrained
  blocks (full 2D-RoPE is section 6 fallback).
- KDA layers unchanged: they will decay over the 256-token span
  (0.982^256 ~ 0.01 at init alpha); retrieval is assigned to the 4 GQA
  layers, whose KV now spans 256 addressable macro tokens instead of 1024
  raster ones. This is the probe's central bet; the TF identity gate
  (section 5) tests it directly.
- Loss mask unchanged: answer tokens only (`vision_smoke.py:244`;
  marker+span masked in `model_loss.py` per `vision_encoder.py:5-6`), plus
  the two aux losses below.

### 4.5 Span supervision (the v3 transplant)

Renderer labels, train-time only, zero inference cost. `gen_ocr_smoke.py`
already knows `highlight_line` and per-line text
(`gen_ocr_smoke.py:72-106`); char x-spans come from PIL prefix advances,
the exact v3 method (`ocr_specialist_proto.py:203-215`: max-overlap strip
label rule). Per macro token (32x32 cell):

- **Char head:** classes = 95 printable ASCII + blank (96). Label = the
  non-space char of the highlighted line with max pixel overlap with the
  cell, else blank. CE weight **1.0** steps 1-1000, **0.3** steps
  1001-2000. Head: `Linear(768->96)`, 73,728 params, encoder LR group.
- **Highlight head:** binary, 1 iff cell row intersects the highlight
  band. CE weight **0.5** throughout. Head: `Linear(768->2)`, 1,536 params.
- Expected effect, from v3: direct per-token gradient kills the
  alignment/conditioning saddle within ~300-400 steps instead of >1600
  (`OCR-SPECIALIST.md:236-242`), and teaches band gating (the learned
  AnyRes slice) instead of hoping the mixer discovers it from answer CE.

### 4.6 Curriculum and optimisation (2000 steps, batch 16 = 32k samples)

Reuse the existing length pools (`vision_smoke.py:401-407`; measured pool
sizes 570 / 2,288 / 6,000, `VISION-SMOKE2.md:25-28`):

| phase | steps | target pool | corruption | span-aux |
|---|---|---|---|---|
| 1 | 1-667 | <=15 chars | 15% of input chars (`OCR-SPECIALIST.md:47-48`) | char 1.0, hl 0.5 |
| 2 | 668-1333 | <=30 chars | 15% | char 1.0, hl 0.5 |
| 3 | 1334-2000 | all (mean 35.6) | 10% | char 0.3, hl 0.5 |

Fonts stay narrow (the 3 rendered mono families + extras from
`gen_ocr_smoke.py:34-47`) for the whole probe: v4 showed widening to 58
families x transforms *hurts* at fixed budget (`OCR-SPECIALIST.md:327-338`),
and seen/unseen CER tracked within 0.04 throughout v1-v3, so font
diversity is a post-gate lever, not a probe ingredient. Optimiser: AdamW
wd 0.01, clip 1.0, backbone lr 1e-4, encoder+merge+aux+2D-emb lr 1e-3
(`VISION-SMOKE2.md:30-33,36-40`). Grad-checkpoint on (required at d768).

### 4.7 Parameter and token arithmetic

| component | params | source |
|---|---:|---|
| existing encoder (patch16+mixer) | 1,989,376 | measured, `vision_encoder.py:67-69` |
| 2x2 merge Linear(1024->768) | 786,432 | 1024x768 |
| post-merge 2D emb (row+col @768) | 24,576 | 2x16x768 |
| char head 768x96 + highlight head 768x2 | 75,264 | shapes |
| norm-fix gain @768 | 768 | `vision_smoke.py:119` |
| **tower total** | **2,876,416** | sum |

Inserted tokens/image: **256** (was 1024). At the 4096 multimodal window
this is 6.25% of context vs 25% (`NATIVE-MULTIMODAL.md:212-227` table
recomputed). Tower params are 1.5% of the 191M backbone; no budget issue.

## 5. Decisive probe spec (pre-registered)

Same task, data, init, and eval as vision smoke B (comparability is the
point): 512x512 block, highlighted line, ckpt-init
`runs/cont_v1_init.pt`, val[:128] probe + full val 500 file-disjoint,
greedy answer-span decode (`vision_smoke.py:249-296`).

Arms, in order, one change-set per arm:

- **B2 (primary):** section 4 in full (merge, span-aux, 2D emb, RMS
  hygiene, format-row init), prefix readout. Script: B command plus
  `--merge2x2 --span-aux --format-rms` (new flags; `--norm-fix` machinery
  reused for the gain wrapper).
- **C (fallback, only if B2 mechanism gate fails):** B2 + cross-attention.
  Two cross-attn sublayers grafted into the last two blocks (encoder
  merged outputs as K/V, block hidden state as Q), TrOCR/Donut form.
  Same gates. Never run C and B2 concurrently; C starts from B2's init,
  not its checkpoint (no confound from 2000 steps of B2 training).

Controls each arm: **A** blank image (gate <=2% exact), **B-shuffled**
images permuted by one (gate <=5% exact), same protocol as
`NATIVE-MULTIMODAL.md:434-440` and `vision_smoke.py:552-557`.

Gates at step 2000 (abort-rule form, stated pre-run; TF protocol reused
from the norm-fix probe, `vision_smoke.py:474-494`):

1. **Mechanism gate (binding):** val128 teacher-forced loss,
   shuffled - real >= **1.0 nat** AND blank - real >= 1.0 nat. Reference
   failures: 0.01 nat (B run), 0.007 nat (norm-fix). Reference plausibility:
   the overfit probe reached train TF 0.84 vs blank 1.10 on memorized rows
   (`VISION-SMOKE2.md:101-102`), so a working readout clears 1.0 on val
   only if pixels truly drive the answer.
2. **Exact-line gate:** exact@128 >= **30%** = partial pass (continue to
   full-val), >= **80%** on full val500 greedy = pass
   (`NATIVE-MULTIMODAL.md:457-460` form). Report exact by length bucket
   (<=25 / 26-40 / >40) as in `vision_smoke.py:516-518`.
3. **Survival counters:** `vision_tokens` > 0 and encoder grad > 0 at
   every eval; span-aux strip accuracy reported (v3 reference: 91% seen
   @3200; probe expectation >=70% by step 2000 if gating emerged).

Decision tree:

- B2 passes 1+2(partial): extend B2 in-run to 8000 under original gates;
  C not needed. Ship tower v2 spec to production design.
- B2 fails gate 1 at 2000: STOP B2 (no extension; norm-fix precedent
  `VISION-SMOKE2.md:173-174`). Run arm C at 2000 steps, same gates.
- C fails gate 1: STOP. Conclusion: prefix *and* grafted cross-attn
  readouts cannot condition this backbone on pixels in 2000 steps;
  escalate to section 6 (explicit slicing / strip tokenization /
  2D-RoPE), do not extend steps on either arm.
- Any arm passes gate 1 but fails exact: readout works, copy fidelity is
  the limit; next lever is token geometry (strip8 line tokens), not steps.

Command form (B2; arm A/C by flag):

```
DORMOUSE_TRAIN_FUSED=off CUDA_VISIBLE_DEVICES=0 .venv/bin/python tools/vision_smoke.py \
  --init-from runs/cont_v1_init.pt --grad-checkpoint --curriculum \
  --lr 1e-4 --encoder-lr 1e-3 --steps 2000 --batch 16 --eval-every 500 \
  --arms B --device cuda --merge2x2 --span-aux --format-rms --norm-fix \
  --out runs/vision-smoke2/results-B2.json
```

Artifacts: `results-B2.json` (curve + TF diagnostics + by-length buckets),
log, wall time, span-aux accuracies. No checkpoints saved (disk guard
precedent, `VISION-SMOKE2.md:175-176`). Success requires the JSON curve
fields, not the printed table alone.

## 6. Risks and named fallbacks

- **Merge blurs glyphs.** If exact fails while TF delta passes, 32px macro
  tokens are too coarse: fallback is strip geometry on line crops
  (512x64, 64 strip8 tokens, NaViT packing) as a staged probe, then AnyRes
  slicing of the block by encoder-predicted band rows.
- **Span-aux teaches shortcut gating** (band position only, no chars):
  char-head accuracy vs highlight-head accuracy separates this; v3 stripCE
  reached 91% seen, so the head is learnable when labels are dense.
- **Backbone lr 1e-4 too low to rewire GQA retrieval** (frozen-backbone
  probe reached only 6.57 vs 5.15 TF loss, `VISION-SMOKE2.md:39-40`):
  backbone must move, but 5e-4 explodes. If B2 mechanism gate fails with
  span-aux accuracy high, the encoder learned and the backbone did not:
  one retry at backbone lr 2e-4 with warmup 100 is the named lever, then stop.
- **2D-RoPE** (Qwen2-VL form in GQA layers) replaces additive 2D emb if
  arm C also fails: positions plumbing exists for compacted sequences
  (`block.py:242-249` via `NATIVE-MULTIMODAL.md:182-187`); cost is moderate,
  benefit unproven locally, hence last.

## Sources

Local (measured): `train/research/VISION-SMOKE2.md`,
`train/research/OCR-SPECIALIST.md`, `train/research/NATIVE-MULTIMODAL.md`,
`research/vision/REPORT.md`, `research/vision/NOTES.md`,
`train/tools/vision_smoke.py`, `train/tools/gen_ocr_smoke.py`,
`train/tools/ocr_specialist_proto.py`,
`train/src/dormouse_train/model/vision_encoder.py`,
`train/src/dormouse_train/model/loops.py`,
`train/src/dormouse_train/model/block.py`,
`train/src/dormouse_train/model/kda.py`.

Primaries: SigLIP arXiv:2303.15343; SigLIP 2 arXiv:2502.14786; NaViT
arXiv:2307.06304; TrOCR arXiv:2109.10282; Donut arXiv:2111.15664;
Qwen2-VL arXiv:2409.12191. AnyRes/slice claims from repo ledger
(`research/vision/NOTES.md:96-98`), no arXiv id asserted.

## R41 tower-v2

Arm B2 implemented in `tools/vision_smoke.py` only (`--tower-v2`, aliases
`--merge2x2 --span-aux --format-rms`); no src edits, no commit. Wrapper taps the
intact encoder after mixer+RMNorm(256) (out_proj dropped unused; inner-used params
1,792,768), 2x2 merge Linear(1024->768, no bias, INIT_STD init) 786,432 params,
post-merge 2D row/col emb @768 on 16x16 macro grid 24,576, char head 768x96 and
highlight head 768x2 (75,362 incl biases), gain 768. Encoder-group total measured
2,679,906. Inserted span 256 tok/img; Data placeholders and loss mask follow
`num_patches=256`. Spec deviation, labelled: merge taps pre-out_proj @256 (spec
4.1 concat width) rather than stacking on the full 1,989,376-param encoder output,
whose 4x768 concat would need Linear(3072->768); spec 4.7 double-counts out_proj.

Measured RMS (this build, val[:16] calib): ckpt token RMS 0.65316 (spec 0.6532
verified, not copied); tap256 output RMS 1.0000 (encoder RMSNorm by construction);
merged pre-gain RMS 0.6359; gain init mean/min/max 0.985/0.240/2.144; post-gain
calib RMS 0.65316. Marker row rescaled 1.116 -> 0.653 (factor 0.586, matches
norm-fix probe). Format rows 32768/32769/32770 were exactly zero, redrawn at table
std and rescaled to RMS 0.653 (factors 0.730/0.668/0.595).

Span supervision: NOT blocked. The smoke manifest has no char spans, but they are
exact derivations (`Data.span_labels`): text + highlight_line + theme from the
jsonl, mono advance 9.640625px/char measured with system PIL on the data font
(DejaVuSansMono @16, constant per char), x0=8; highlight band located in each image
itself (rows dominated by the theme band grey), exact despite unknown render
jitter. Char label = non-space char with max x-overlap (v3 rule), id ord-32+1,
blank=0 (id 1 unused); 19/6000 train rows hold non-ASCII chars (em-dash, Cyrillic)
which cannot win a label. Highlight label = cell row intersects band. Char CE 1.0
steps 1-1000, 0.3 after; highlight CE 0.5. Curriculum thirds over 2000 steps
(<=15 / <=30 / all chars), answer-input corruption 15% phases 1-2, 10% phase 3
(targets intact), backbone lr 1e-4 / encoder lr 1e-3, batch 16, grad-checkpoint.

Run: GPU0 pinned after verified-free poll (others 1,180-1,402 MiB < 2 GiB, 0-11%
util; never killed); `DORMOUSE_TRAIN_FUSED=off`, 2000 steps, eval every 500.
First launch crashed at step ~1407 on a non-ASCII char label >=96 (CE device
assert); label rule fixed at source and the full run repeated from the same seed
(rc=0). Wall 1,595 s for the completed run (crashed attempt 1,022 s; task wall
cap exceeded by the rerun, stated honestly). Loadavg stayed <40.

Results at step 2000 (val128): teacher-forced real 3.807, blank 3.808, shuffled
3.807 nats. Mechanism gate: shuffled-real = -0.00003 nat, blank-real = +0.0004 nat
— FAIL vs >=1.0 nat required (both deltas ~0; worse than norm-fix 0.007). Exact@128
= 0.000 at 500/1000/1500/2000 — FAIL vs >=30% partial. Controls (eval-only on the
trained model, val128): blank exact 0.000 <=2% PASS, shuffled exact 0.000 <=5%
PASS (trivially: the backbone ignores the image). Survival: encoder grad >0 at
every eval (2.51 at 2000), output RMS 0.569 within 2x token RMS. Span-aux
accuracies since last eval: char (non-blank cells) 0.0004/0.0000/0.0008/0.0023 at
500/1000/1500/2000; highlight 0.903/0.895/0.897/0.915 (all-zero baseline 0.875, so
band gating is marginal and char readout from 32px macro tokens did not emerge).
Full-val 500 not run: mechanism gate failed, per decision tree B2 stops here.

Verdict: B2 FAILS gate 1 (mechanism) and gate 2 (exact). Decision tree branch:
arm C (cross-attention graft into last two blocks, TrOCR/Donut form) is named as
the next arm and was NOT run in this task. Extend-8000 readiness: no. Note the
spec section 6 retry condition (span-aux high but backbone lr too low) does not
apply: char span accuracy stayed ~0, so the encoder side of the transplant also
failed at 32px macro granularity — strip-geometry readout (section 6) is the
other named candidate if arm C fails.

Artifacts: `runs/vision_smoke2/B_tower2.log`, `runs/vision_smoke2/results-B_tower2.json`
(rc=0), overwritten crashed first-attempt log replaced by the completed run; no
checkpoints saved.
