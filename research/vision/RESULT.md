# Vision screen result (OCR recognition, CPU fallback)

Device: CPU (16 threads); shared GPU lock was held by another job for the whole window,
so the 224/16 full-image screen could not complete. Same `VisionLanguageModel` design.

Setup: `ocr_screen.py`, OCR crops from `target_bbox` (+10% margin) resized to 96x96 ->
6x6=36 visual tokens (patch 16) + prompt `ocr:` + char-level target (vocab 109).
Model 25.15M params: d_model 384, 6 heads, 8 layers, d_ffn 2176, tied head, max_text_len 64.
Train: 12,304 rows (12,310 before dropping 6 labels >24 chars) over 1,079 images; eval: 315 stride-sampled
rows (from 1,257) over 165 held-out images; batch 64, AdamW lr 3e-4 cosine (warmup 50),
800 steps (51.2k samples), weight decay 0.05, 553s training.

| step | train loss | eval loss | eval char-token acc (teacher-forced) |
|---|---|---|---|
| 200 | 2.82 | 2.48 | 30.2% |
| 400 | 2.09 | 1.95 | 46.2% |
| 600 | 1.46 | 1.73 | 53.5% |
| 800 | 1.01 | 1.68 | 56.5% |

Greedy generation on 315 eval rows:

| metric | model | positional-majority baseline | mode baseline ("for") |
|---|---|---|---|
| exact match | **0.1302** | 0.0000 | 0.0063 |
| char accuracy | **0.2593** | 0.1329 | 0.0682 |

Samples: `using -> using`, `facebook -> facebook`, `Share -> come`, `margins, -> Podcastive,`.
Loss falls monotonically, char accuracy ~2x best baseline, exact match ~20x mode baseline.
Caveat: generation char accuracy (25.9%) < teacher-forced token accuracy (56.5%) —
exposure bias; more steps/beam or scheduled sampling would close it.

Grounding/bbox text screen (`screen.py`, 224/16=196 patches, 31.9M params): partial GPU
log (1500 steps) showed loss 10.9 -> 1.04 but grounding eval loss ~2.2, and a CPU
fallback (800 steps, 112/16) produced parseable text with mean IoU 0.0089 vs mean-box
0.0054 / center-box 0.0014, center accuracy 1.6% vs 3.9% baseline (below baseline).
Diagnosis: from-scratch patch-linear model does not learn spatial grounding in ~1-3
epochs; needs more steps (5-10k+), finer patch grid at higher resolution, or a learned
ViT encoder before the trunk.
