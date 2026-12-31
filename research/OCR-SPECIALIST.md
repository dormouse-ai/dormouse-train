# Native OCR specialist — can a small transformer learn to read rendered lines?

Question: isolated from the main vision smoke (`research/VISION-SMOKE2.md`, 2000 steps
from scratch, 0/128 exact), can a small native reader — no tesseract or any external
OCR in the model path — learn rendered text lines to high exact-match, and what does
it take (data scale, fonts, resolution, steps)?

## Setup (all numbers from this run)

- Tool: `tools/ocr_specialist_proto.py` (new file; `tools/gen_ocr_smoke.py` untouched,
  its PIL rendering pattern reused and expanded). Render phase runs under system
  python3 (PIL lives there), train phase under `train/.venv` (torch lives there);
  a train invocation auto-spawns the render if data is missing.
- Data (`runs/ocr_specialist/data/`, 542MB total, budget 1GB): 16,000 train lines +
  512 seen-font eval + 512 unseen-font eval, each a 512x64 greyscale line image
  (line crop by construction — the renderer draws one line, so no detector/cropper
  is involved; this is the "height-only crop" the brief allows, stated here).
  Rendered at ~117-219 img/s (149s for 17,024 images first render, 80s second).
- Text mix: prose-like word salad (module word list), code-like templates, and
  random strings — final mix 30/30/40 (random share raised after pilot2, see below).
  Strings are length-fitted to <=480px at the chosen font size.
- Fonts: **26 train families** (DejaVu Sans/Mono/Serif, Liberation Sans/Mono/Serif,
  Noto Sans/Mono/Serif, Nimbus Sans/Mono/Roman, Carlito, Cantarell, Adwaita
  Sans/Mono, JetBrains Mono, Roboto Mono, Space Grotesk, Geist, URW Bookman, C059,
  URW Gothic, NewCM10, NewCM Mono10, P052) vs **9 unseen families** held out at
  family level (PT Serif, Nunito, Press Start 2P, Caveat, Bungee, Playfair Display,
  Instrument Serif, Prata, Podkova). Coverage checked with fontTools cmap before
  rendering; rendered pool uses only glyphs each font actually has (all rendered
  fonts cover 95/95 printable ASCII — verified in render log).
- Rendering variation: sizes 10–32px; white/dark/grey backgrounds; gaussian noise
  (sigma 0/10/15/25); rotation 0 (easy) to +/-3deg (hard). Difficulty stages:
  easy = 22–32px clean, medium = 16–26px mild, hard = 10–20px noisy/rotated
  (pool sizes 5,331 / 5,245 / 5,424).
- Eval splits: seen-font = train families with strings disjoint from train;
  unseen-font = held-out families with disjoint strings. Exact-line % and CER.
- Model (`--mode strip`): image -> 64 strip tokens (8px wide x full 64px height,
  linear 512->192) -> **one shared causal transformer stack** over
  `[image tokens; BOS text...]` (prefix style of `tools/vision_smoke.py`, no
  cross-attention) -> char head (vocab 98 = PAD/BOS/EOS + printable ASCII).
  d=192, 4 layers, 8 heads, ff=768, pre-norm manual SDPA blocks.
  **Params: 1,959,940** (incl. the CTC aux head below). Greedy decode via KV cache
  (verified bit-identical to full-forward greedy on a test model).
  Training-only addition (labelled deviation, both arms): an auxiliary CTC head on
  the 64 image-token positions (`--ctc-aux 1.0`, blank=PAD), added after the
  prefix-only pilot plateaued (pilot evidence below). The AR decoder and shared
  backbone are unchanged; CTC only supervises image tokens during training.
- Training: AdamW lr 2e-3, warmup 100, cosine to 5%; batch 64; input-char
  corruption 15% (targets intact — anti-LM-shortcut, both arms); CPU only,
  threads=4. GPU poll (twice): GPU0 15.5GiB used 88–99% util, GPU1 5.2GiB used
  89–100% util — never verifiably free, so no GPU arm (device label: cpu).
- Arms (matched steps/init/batch/LR/corruption/CTC; only sampling pool differs):
  `shuffled` = all stages from step 0; `curriculum` = easy -> easy+medium -> all
  in thirds. Steps: 1,600/arm (102,400 samples/arm, 6.4 epochs over the pool).
  One continuation probe after the arms: curriculum +1,600 steps warm-restart
  from its checkpoint (3,200 total) to test slope continuation.

## Bugs/pilots that shaped the run (evidence, not decoration)

1. **Causal-mask leak (pilot1).** First pilot: train loss 10.8->0.016 by step 200
   but greedy exact 0/128, CER ~0.99. Cause: in `Block.full`, passing a pad mask
   to SDPA silently dropped `is_causal`, so text positions peeked at the next
   ground-truth input token. Fixed (causal AND not-pad mask); leak test after fix:
   changing a future input token changes past logits by exactly 0.0.
2. **LM shortcut (pilot2, old 40/40/20 mix).** Fixed-mask pilot, 150 steps: loss
   3.44->2.23 but every eval image decoded to the same memorized template
   (`if not seight: raise KeyEror('core')`) — the decoder learned the text prior
   and ignored the image. Countermeasures (both arms): random-string share
   20%->40% and 15% input-char corruption. Data re-rendered (80s).
3. **Image path is sound (overfit probe).** 64 fixed easy lines, 300 steps:
   train exact 0/64 -> 4/64 (step 50) -> 50/64 (100) -> **64/64 (150)**, including
   a random string. So strips->transformer->chars can read; the open question is
   sample efficiency/generalization across fonts, which the arms measure.
4. **CPU contention.** During pilots the box ran at load 73–98 (other agents'
   CPU protos); step time swung 1.9s->10.8s for the same config. Threads=2 beat
   threads=8 under load (9.3 vs 5.9 samples/s). Final arms ran at load ~25–35.
   Wall times below are therefore environment-dependent; steps/samples are not.

## Results

| arm | steps (samples) | seen-font exact / CER (n=512) | unseen-font exact / CER (n=512) | wall |
|---|---|---|---|---|
| shuffled | 1600 (102k) | **0.0%** / 0.901 | **0.0%** / 0.913 | 2029s |
| curriculum | 1600 (102k) | **0.0%** / 0.831 | **0.0%** / 0.874 | 1267s |
| curriculum-cont (warm restart) | 3200 total (205k) | **3.7%** / 0.537 | **3.1%** / 0.685 | +2335s |
| tesseract baseline (n=256/split, psm 7) | — | 57.8% / 0.121 | 38.7% / 0.213 | — |

Curves (CER on seen128 probes): shuffled 1.38@250 -> 0.87@1000 -> 0.86@1500;
curriculum 1.28@250 -> 0.82@1000 -> 0.82@1500, then continuation
0.78 -> 0.55 over steps 3200. Curriculum beats shuffled by ~0.07 CER at matched
1600 steps — a real but small effect; neither arm reaches nonzero exact at 1600.
Per-family unseen exact is 0.0% for every held-out family in both 1600-step arms
(no family is singled out; the deficit is uniform, not font-specific).

## Verdict — gates FAILED at this budget; binding constraint named

- Gate 1 (seen >=95% AND unseen >=80%): **fail** (0%/0% at 1600 steps; 3.7%/3.1%
  at 3200). The external bar is also not beaten: tesseract gets 57.8%/38.7% exact
  on the same held-out images.
- Gate 2 (font memorization: unseen <50% while seen >=90%): not triggered — seen
  is equally bad, so this is not font memorization. Seen/unseen CER gap is small
  (0.83 vs 0.87 curriculum), i.e. generalisation across fonts is nearly free once
  reading happens at all; the model simply has not learned to read yet.
- Gate 3 (exact <50% seen): binding constraint = **training steps / conditioning
  emergence in the prefix-causal shared backbone**, evidence:
  1. Resolution/capacity ruled out: the same strip8 model overfits 64 held-out
     easy lines to 64/64 exact by step 150 (pilot 3 above). Patch16 would be
     coarser, not finer, than strip8 — a patch probe cannot fix this.
  2. Loss plateaus at LM entropy (~2.14 AR loss prefix-only shuffled @550 steps,
     outputs identical across images), then escapes only slowly: CER falls
     monotonically but shallowly (power-law-ish, exponent ~-0.34 on seen CER from
     step 250 to 3200). Image conditioning must compete with local LM attention
     through 64 prefix tokens; the gradient path is weak.
  3. Anti-shortcut measures (15% input corruption, 40% random strings, CTC aux on
     image tokens) each helped measurably (prefix-only CER 1.24@500 -> CTC arms
     0.83-0.90@1600) but did not produce reading at this budget.

Scale recipe (estimate, labelled as such): exact>=95% on ~25-char lines needs
CER <= ~0.002-0.02, i.e. 25-250x below the 0.54 reached at 3200 steps. At the
observed shallow slope that is not a 2x-steps fix. The sample-efficient recipe
is architectural: a cross-attention encoder-decoder (TrOCR-style) or CTC-primary
column model, where each output position attends directly to image tokens by
construction — expected to reach high exact in the same 100-200k sample budget
that here only reaches CER ~0.5. If the prefix shared backbone is mandatory
(main-model integration), budget >=16k steps at batch 64 (>=1M samples, ~3-6h
CPU uncontended) as a lower bound and re-measure the slope; do not expect the
gate from 2-3k steps. Data scale is not the lever: 16k lines / 26 fonts already
cover the variation (unseen-font CER tracks seen-font CER throughout).

## Full-block arm

Skipped (wall): the brief allows labelled skip; line-arm results plus the
curriculum/shuffled ablation answer the isolated question first. A highlighted-line
block arm (gen_ocr_smoke style) is the named follow-up if line reading passes gates.

## Tesseract barrier

Tesseract is used ONLY as the external baseline on saved eval PNGs
(`--tesseract`, psm 7, first 256/split), never in the model path.
On the pre-re-render eval mix (20% random strings): seen 62.9% exact / CER 0.124,
unseen 43.0% / CER 0.209. On the shipped eval set (40% random strings, harder):
seen **57.8%** / CER 0.121, unseen **38.7%** / CER 0.213 (n=256/split). This is
the bar a native reader must beat; the specialist arms reach 0-3.7% exact here.

## OCR v2 — cross-attention / CTC-primary reader (appended)

Arm spec (exactly as briefed): strip8 image tokens -> **bidirectional
(non-causal) encoder** over the 64 strips (2 layers) -> **CTC primary loss**
(weight 1.0) on encoder outputs over the strip-time axis: monotonic
left-to-right alignment, chars as contiguous strip spans, blanks/repeats
collapsed (same strip->char mapping as the v1 CTC aux). Char decoder (2 layers):
causal self-attention over chars + **cross-attention to all encoder outputs at
every layer**, AR CE secondary (weight 0.5). Curriculum easy->medium->all (v1
best arm), corruption 15% (decoder inputs; CTC targets clean), batch 64,
lr 2e-3 cosine/warmup 100, steps 1600 then +1600 continuation (CER still falling
at 1600: CTC seen128 CER 0.878@250 -> 0.772@1500). Params **2,060,804**
(d192, enc2/dec2, ff640; +5.2% vs v1 1,959,940, inside ±10%). One deviation,
preserved: the first GPU run used CLI-default ff768 (2,257,924 params, +15%);
its artifacts are kept as `*-ff768dev.*` and excluded from headline numbers; the
headline arm was re-run at ff640. Reused dataset unchanged: 16,000 train /
512 seen / 512 unseen (542MB, no regeneration).

Device: GPU1 pinned (`--device cuda --gpu-index 1`). Polls at launch and before
each run: GPU1 30MiB used / 0% util (free window, <2GiB), GPU0 15.3–15.8GiB /
91–100% (busy, never touched). CPU load1 was 21–39 throughout (would have passed
the <40 CPU rule, but GPU was verified free). Walls: 1600 steps in 131s,
continuation 142s (GPU, ~12–20 steps/s after warmup).

Pre-flight tests (all green): decoder causality delta exactly 0.0 (future-char
change does not move past logits — v1 leak test stays green: re-run on the
prefix model, delta 0.0); encoder bidirectionality: changing strip 63 moves
strip-0 encoder output by 2.5e-2 (non-causal confirmed); CTC collapse unit
correct. Overfit probes: AR head memorises 64 easy lines fast (CE 4.72->0.16 by
step 50), but CTC-only training sits in the blank-collapse saddle (loss ~3.93
flat to step 300, escapes 3.61@350 -> 2.47@400, first chars only) — this saddle
dominates the full run below.

### Results (headline decode = CTC greedy; AR greedy secondary)

| arm | steps | CTC seen exact/CER | CTC unseen exact/CER | AR seen exact/CER | AR unseen exact/CER |
|---|---|---|---|---|---|
| v2 xattn curriculum | 1600 | 0.0% / 0.781 | 0.0% / 0.810 | 0.0% / 0.833 | 0.0% / 0.879 |
| v2 xattn-cont (warm restart) | 3200 total | **5.3% / 0.341** | **2.0% / 0.533** | 10.6% / 0.455 | 6.1% / 0.610 |
| v1 curriculum (AR only) | 1600 | — | — | 0.0% / 0.831 | 0.0% / 0.874 |
| v1 curriculum-cont (AR only) | 3200 | — | — | 3.7% / 0.537 | 3.1% / 0.685 |
| tesseract psm7 (n=256) | — | 57.8% / 0.121 | 38.7% / 0.213 | — | — |

Vs v1 at matched 3200 steps: CTC decode beats v1 AR on CER (seen 0.341 vs 0.537,
unseen 0.533 vs 0.685) but not on unseen exact (2.0% vs 3.1%); v2 AR decode has
the best exact of any native arm (seen 10.6%, unseen 6.1%) yet still trails
tesseract by ~9x/6x. In the first 1600 steps the CTC loss barely moves
(4.22 -> ~3.1, blank-dominated sparse predictions); almost all CTC progress
happens in the continuation restart (seen128 CTC CER 0.762@1850 -> 0.350@3100).

### Gate verdict — FAIL (<80% unseen exact, by a wide margin)

Headline unseen-font exact = **2.0%** (CTC greedy, 3200 steps) vs the ≥80% gate;
distance in CER: 0.533 vs the ~0.02 proxy (~27x). Exponent refit (log CER vs
log steps): full-curve fits are useless (blank-saddle plateau drags the exponent
to 0.2–0.34, implying ×10^3–10^7 steps). Post-escape segment only (steps ≥1850,
6 probes/run): unseen/CTC exponent a=0.93 -> ×34 ≈ **108k steps** (6.9M samples)
to CER 0.02 at the current slope; seen/CTC a=1.70 -> ×5.3 ≈ 17k steps. Treat as
order-of-magnitude only — the post-escape slope is steepened by saddle escape
and will shallow as CER falls.

Binding constraint now: **alignment optimisation, specifically the CTC
blank-collapse saddle** (CTC loss flat at ~3.1 for 1600 steps, then escape in
the restart), compounded by the same general sample-efficiency wall as v1
(AR cross-attention also plateaus near LM entropy: AR loss ~1.8–2.2 through
1600 steps; cross-attention alone did not fix emergence). Capacity/resolution
remain ruled out (overfit probes). Next lever: supervise alignment directly —
the renderer knows every char's pixel span, so add a per-strip char-classification
auxiliary with known spans (kills the CTC saddle by construction), and/or a local
conv stem before the bidirectional encoder so CTC frames start locally separable.

## v3 — renderer-known char-span supervision (appended)

Dataset: v1/v2 manifests saved no char boxes, so the dataset was regenerated
into `runs/ocr_specialist/data_v3/` with the same seeds (1234/1335/1436),
fonts and splits, recording per-char pixel spans (pre-rotation prefix-advance
intervals) in each jsonl row. Regeneration is verified identical: sha256 of all
three `*_images.npy` matches `data/` exactly, texts row-identical; counts
16,000/512/512 unchanged. Strip labels precomputed as `{split}_strip_labels.npy`
(int16 vocab ids, blank=PAD).

Arm: v2 cross-attention reader unchanged (bidirectional strip encoder 2L,
causal+cross-attention decoder 2L, d192 ff640) + separate strip head trained
with renderer char-span supervision. Label rule: per strip, the non-space char
with max pixel overlap (rotated spans about image centre) wins; strips with no
non-space overlap are blank. Losses: **stripCE 1.0 + CTC 1.0 + AR CE 0.5**.
Params **2,079,718** (strip head +18,914 vs v2). Curriculum, corruption 15%
(decoder inputs only), batch64, lr2e-3 as v2. Tests before training, all green:
strip-label alignment on a synthetic case exact (`ab cd` spans -> labels
[68,69,69,69,70,71,71,71,0...]); decoder causality delta 0.0; encoder
bidirectional (strip-0 output moves 3.1e-2 when strip 63 changes).

Saddle diagnostic — STRIP SUPERVISION KILLS THE SADDLE: CTC loss 4.04@100 ->
3.42@250 -> 3.17@300 -> **1.98@400** -> 1.26@500 -> 0.51@1000, i.e. it departs
the v2 ~3.1 plateau between steps 300–400 (vs still ~3.1 at v2 step 1600).
StripCE accuracy (eval strips): seen 46.6%@250 -> 86.96%@1600 -> **91.05%@3200**;
unseen 48.0% -> 75.51% -> **79.12%**. Conv stem (contingent B): **NOT BUILT** —
arm A left the plateau at 1600 (CTC loss ~1.0–1.3, not within 10% of 3.1), so
the contingency did not trigger.

Device: GPU1 pinned, re-polled free at each launch (30MiB/0%; GPU0 15.3–15.8GiB
busy). Walls: 1600 steps 92s, +1600 continuation 103s (CER still falling at
1600, so the allowed continuation ran; 3200 total).

### Results (headline = CTC greedy; AR secondary)

| arm | steps | CTC seen exact/CER | CTC unseen exact/CER | AR seen exact/CER | AR unseen exact/CER |
|---|---|---|---|---|---|
| v3 span-aux | 1600 | 14.8% / 0.275 | 5.5% / 0.481 | 23.1% / 0.331 | 11.7% / 0.515 |
| v3 span-aux cont | 3200 total | **29.1% / 0.221** | **10.9% / 0.430** | 43.8% / 0.205 | 18.8% / 0.424 |
| v2 xattn-cont | 3200 | 5.3% / 0.341 | 2.0% / 0.533 | 10.6% / 0.455 | 6.1% / 0.610 |
| tesseract psm7 (n=256) | — | 57.8% / 0.121 | 38.7% / 0.213 | — | — |

Char-span supervision is a large win at matched steps: headline CTC exact
×5.5 seen / ×5.5 unseen vs v2 @3200, CER 0.221/0.430 vs 0.341/0.533 — but the
gate still fails by a wide margin.

### Gate verdict — FAIL, binding updated

Headline unseen exact **10.9%** vs ≥80% gate (AR secondary 18.8%); CER 0.430 vs
~0.02 proxy. Exponent refit (logCER vs logsteps, probe128 series; post-escape =
steps ≥500, same method as v2): seen/CTC a=0.47 -> ×165 to CER 0.02; unseen/CTC
a=0.27 -> ×84,000 (not credible as a steps plan — the unseen curve is flattening:
doubling steps buys only ~×0.83 CER). Saddle is gone; binding constraint is now
**unseen-font generalisation + remaining sample efficiency** (stripCE acc
91% seen vs 79% unseen; unseen CER exponent 0.27 vs seen 0.47). Next lever:
font-diversity augmentation (more families / synthetic stroke jitter) targeted
at the unseen gap, plus simply more steps — GPU cost is ~100s/1600 steps, so a
10–20k-step span-aux run is cheap; the refit says steps alone with the current
unseen slope do not reach CER 0.02, so measure whether the slope steepens past
3200 before believing either extrapolation.

## v4 — font diversity + longer span-aux run (appended)

Font inventory (fc-list reality): `fc-list` reports 1,029 font files / 660
family strings, but most are non-Latin scripts. Filtering by fontTools cmap
(>=90/95 printable ASCII), one representative file per family (non-italic,
weight closest to 400), excluding symbol/emoji/CJK/script families and the
dingbat D050000L, leaves **58 usable train families** (incl. 15 MesloLGS/LGD/
LGM Nerd Font spacing variants and Z003 script). The v1 held-out 9 families
(PT Serif, Nunito, Press Start 2P, Caveat, Bungee, Playfair Display,
Instrument Serif, Prata, Podkova) stay excluded — verified by family name AND
source file in the pool builder (asserts), and 0/16,000 train rows use them.

`data_v4/` regenerated from `data_v3/` row-by-row: same texts (15,600/16,000
row-identical; 400 texts shortened by width-fit under wider new fonts), same
per-row size/bg/rotation/noise/stage attrs, same splits/counts (16,000/512/512).
Train fonts resampled uniformly from the 58-family pool (all 58 actually used)
plus transforms; eval splits copied byte-identical from v3 (sha256 verified),
so eval remains comparable to v3/v2/tesseract. Train images sha differ (new
fonts/transforms). Strip labels recomputed with the same max-overlap rule.

Transforms (train only) with span policy, applied independently per row:
horizontal shear 30% (k in U(-0.12,0.12), 4,730 rows; spans recomputed exactly
as parallelogram x-ranges, composed before rotation) — span-exact;
stroke dilate 3,181 / erode 3,213 rows (PIL Min/MaxFilter 3, direction by bg
polarity; spans unchanged, ink edge shift <=1px, approx);
Gaussian blur 20% (3,194 rows, radius 0.4–1.2; spans unchanged, ink spread
<=radius, approx); contrast 30% (4,777 rows, 0.6–1.5; spans unchanged, exact).
Tests pre-train: shear-aware alignment synthetic exact, plain alignment exact,
decoder causality delta 0.0, encoder bidirectional — all pass.

Training: v3 arm unchanged (stripCE1+CTC1+AR0.5, ff640, 2,079,718 params),
1600-step blocks chained warm-restart to 6400 total (unconditional per brief).
Device: GPU1 pinned (30MiB used/0% at launch polls; GPU0 busy/partial, never
used). Walls: 140s + 95s + 98s + 81s.

### Checkpoints (headline CTC greedy; eval = v3 byte-identical sets)

| steps | CTC seen exact/CER | CTC unseen exact/CER | AR unseen exact/CER | stripCE acc seen/unseen |
|---|---|---|---|---|
| 1600 | 3.9% / 0.401 | 0.2% / 0.561 | 3.1% / 0.688 | 79.1% / 70.9% |
| 3200 | 13.7% / 0.298 | 4.1% / 0.476 | 11.5% / 0.558 | 86.2% / 76.3% |
| 4800 | 18.8% / 0.279 | 4.9% / 0.460 | 15.6% / 0.497 | 87.9% / 77.8% |
| 6400 | 19.7% / 0.275 | **6.1% / 0.455** | 16.2% / 0.486 | 88.2% / 78.0% |
| v3 @3200 (26 fonts, no transforms) | 29.1% / 0.221 | 10.9% / 0.430 | 18.8% / 0.424 | 91.1% / 79.1% |
| tesseract unseen bar | — | 38.7% / 0.213 | — | — |

Segment exponent 3200->6400 (endpoint logCER/logsteps, final512): unseen/CTC
**0.067** (vs v3 post-escape 0.27 — slope flattened further, did NOT steepen);
seen/CTC 0.116; unseen/AR 0.198. StripCE acc gap (seen-unseen) stayed ~10pts
(88.2 vs 78.0), essentially the v3 gap (91.1 vs 79.1) shifted down.

### Gate verdict — FAIL, and diversity at fixed budget made it worse

Headline unseen exact **6.1%** @6400 vs ≥80% gate — worse than v3's 10.9%
@3200 despite 2x steps. Binding updated: **diversity dilution** — spreading
102k→410k samples over 58 fonts × 5 transform dims cuts per-condition samples
~4x vs v3, and the augmented train distribution mismatches the clean eval;
the run is still on the shallow part of the curve for every condition.
Font diversity per se did not close the unseen gap (strip acc gap unchanged,
unseen exponent collapsed to 0.067). Next lever: diversity curriculum
(narrow v3-like pool first, widen fonts/transforms late — mirroring the
size/noise curriculum that already helps), or hold v4 diversity fixed for
~4x steps (25.6k steps ≈ 25min GPU) before judging it; do not widen further.

## v5 — diversity curriculum narrow->wide at fixed 6400 (appended)

Schedule (only change vs v4): 4x1600 warm-restart blocks, same arm/losses/
params (2,079,718). Blocks 1–2 train on `data_v3` (26 fonts, clean); blocks
3–4 on `data_v4` (58 fonts + transforms). No code change needed beyond the
existing `--data-dirname`/`--variant` flags. Construction: `data_v4` was built
row-by-row from `data_v3` (same texts/attrs per row, 400 fit-truncated), so
the wide phase sees the same underlying strings under new fonts/transforms.
Eval is the v3 clean held-out sets in both halves (byte-identical copies in
`data_v4`, sha256-verified in v4). Within-block size/noise curriculum thirds
repeat per block, exactly as v4. Device: GPU1 pinned (27MiB used/0% at launch
poll, <2GiB window; GPU0 also near-empty and untouched). Disk guard: 73GiB
free at launch. Walls per block: 65s/87s/83s/108s.

### Checkpoints (headline CTC greedy, unseen unless stated)

| steps | v5 CTC unseen exact/CER | v4 CTC unseen exact/CER | v5 stripCE acc seen/unseen |
|---|---|---|---|
| 1600 (narrow) | 5.47% / 0.481 | 0.2% / 0.561 | 87.0% / 75.5% |
| 3200 (narrow) | 9.96% / 0.432 | 4.1% / 0.476 | 91.0% / 79.2% |
| 4800 (wide) | 11.91% / 0.415 | 4.9% / 0.460 | 90.1% / 79.9% |
| 6400 (wide) | 10.35% / 0.417 | 6.1% / 0.455 | 90.2% / 80.1% |
| v3 @3200 (narrow only) | 10.94% / 0.430 | — | 91.1% / 79.1% |

Sanity: v5 block1 reproduces v3@1600 exactly (unseen CTC 5.47%/0.481, strip
75.51%) — same seed/data/params. Segment exponent 3200->6400 unseen/CTC:
v5 **0.049** (flat), seen/CTC negative (CER 0.219 -> 0.237).

### Decisive answers + gate verdict — FAIL, schedule fixed dilution, plateau remains

Q1 (narrow-first preserves v3@3200 level?): YES — @3200 unseen CTC 9.96%/0.432
vs v3 10.94%/0.430, strip unseen 79.2% vs 79.1% (within run noise).
Q2 (wide-second improves beyond it?): only marginally and transiently — peak
11.91%/0.415 @4800, back to 10.35%/0.417 @6400. No dilution collapse: v5 beats
the v4 curve at every checkpoint cell (exact ×1.7–27, CER lower throughout),
so the v4 failure mode was wide-from-step-0 dilution, which narrow-first
prevents. But wide training adds ~nothing beyond the narrow plateau itself:
unseen CER stuck at 0.415–0.432 from step 3200 onward under both schedules,
stripCE unseen acc stuck ~79–80% vs ~90% seen.

Gate: headline unseen exact 10.4% (peak 11.9%) vs ≥80% — FAIL. Binding
updated: schedule/dilution is fixed by narrow->wide; the remaining wall is
unseen-font generalisation plateau (exponent ~0.05–0.1 at 3200–6400 in both
v4 and v5) — neither more wide steps at this slope nor the curriculum moves
it. Next lever (not run): hold-wide-long (~25k steps total, ~25min GPU) to
test whether the plateau breaks at larger scale, and/or targeted unseen-style
augmentation (script/display/handwriting-like stroke jitter) since strip acc
gap (~10pts) is font-style-conditional, not size/noise-conditional.

## v6 — hold-wide-long plateau-break test (appended)

Schedule arithmetic (exact): 16 blocks x 1600 steps = **25,600 total**
(2 narrow blocks on data_v3 + 14 wide blocks on data_v4). Blocks 1–4 are the
v5 chain reused verbatim (same flags/seeds; v5 block2 reproduced v3 exactly);
v6 continues from `ckpt-xattn-curriculum_v5_6400-cont.pt` with 12 further wide
1600-blocks (cumulative 8,000 -> 25,600), each warm-restart init-from the
previous block ckpt, variant tags `v6_8000`...`v6_25600`. No code change.
Eval at every block boundary on the v3 clean held-out sets (byte-identical).
Device: GPU1 pinned (30MiB used/0% at launch poll; GPU0 4GiB partial, unused).
Wall: v6 blocks sum 1,179s (~20min GPU, 76–141s/block). Final checkpoint:
`runs/ocr_specialist/ckpt-xattn-curriculum_v6_25600-cont.pt` (8.3MB; disk
69GiB free at end, guard satisfied).

### Curve (headline CTC greedy, unseen-font; stripCE acc seen/unseen)

| cumulative steps | CTC unseen exact / CER | AR unseen exact / CER | stripCE seen / unseen |
|---|---|---|---|
| 3200 (v5, narrow end) | 9.96% / 0.432 | 19.7% / 0.423 | 91.0% / 79.2% |
| 6400 (v5, wide end) | 10.35% / 0.417 | 20.5% / 0.427 | 90.2% / 80.1% |
| 12800 | 8.79% / 0.426 | 22.1% / 0.418 | 90.3% / 80.2% |
| 19200 | 10.55% / 0.429 | 21.5% / 0.417 | 90.3% / 80.1% |
| 25600 (final) | 9.57% / 0.434 | 20.7% / 0.413 | 90.1% / 80.2% |

All 12 intermediate blocks lie in CER 0.419–0.434 (unseen CTC). Segment
exponent 6400->25600 (endpoint logCER/logsteps): **-0.028** (CER slightly
worsened 0.4173 -> 0.4336). StripCE accuracy is frozen from 6400 onward
(seen ~90.2%, unseen ~80.1%, gap ~10pts) across 19,200 additional steps.

### Verdict — plateau CONFIRMED (both pre-registered criteria)

Not broken: CER_unseen never dropped below 0.40 (min over v6 blocks 0.419,
vs break threshold <0.40 by 12,800 — at 12,800 it was 0.426), and the
6400->final exponent is -0.028 (≤0.05, vs break threshold >0.15). Gate
(≥80% unseen exact, headline now 9.6%) remains failed, but the decisive read
is the plateau: quadrupling wide training (6,400 -> 25,600 steps) moved
nothing. Binding: **steps do not fix unseen-font generalisation at this
capacity/recipe** — the ~80% unseen strip-acc ceiling (vs ~90% seen) is a
representation/font-style generalisation limit of the strip8 linear-projection
encoder at 2.08M params, invariant to schedule (v3/v4/v5/v6 all converge to
CER ~0.42–0.43 unseen). Named next lever (not run): R41 tower-v2 capacity/
architecture change (the brief's designation), i.e. a larger encoder with
local conv stem for stroke-style invariance — not more steps, not more data
diversity of the same kind.
