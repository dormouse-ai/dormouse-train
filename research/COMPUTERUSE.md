# Computer-use grounding prototype: screenshot -> click target

Games teach rules+planning in closed worlds. Computer use is the open-world rung:
perception (the native 1024-token screenshot path in `model/vision_encoder.py`)
-> grounding (which pixel) -> action sequence with checker-verified effects
(file/form state): the agent tool loop, with eyes. This prototype tests rung 2 only.

Throwaway code: `tools/computeruse_proto.py` (no src edits, no commit). Data and
results in `runs/computeruse_proto/` (130 MB total, limit 1 GB).

## Generator

512x512 PIL scenes: desktop background, window chrome (title bar, traffic lights),
toolbar with 4-6 shape icons, content area with buttons (6 colors x 12 labels) and
text fields (6 labels) placed in a jittered 3x3 slot grid (slots guarantee no overlap).
Three categories, equal thirds (`category = i % 3`):

- `color`: "click the purple button" — 4 buttons, distinct colors.
- `label`: button subcase "click the red Delete button" with a same-color/different-label
  and a same-label/different-color distractor both present; field subcase
  "click the field labelled Email" among 3 fields.
- `relational`: "click the third icon from the left in the toolbar".

Ground truth: target bbox + center. Perfect-OCR dump (text arm input): elements in
reading order as `kind:label:color:zone3x3` tokens — labels/colors/zones but no exact
coordinates, by design (see Arms).

Splits (disjoint seed streams): train seeds 100000+i (n=20000), val 300000+i (n=2000),
test 500000+i (n=2000). Rendered by the system python3 (3.14, PIL 12.3.0 — the train
venv has torch but no PIL, same split as `tools/gen_ocr_smoke.py`) at 79-97 img/s,
296 s total. Fonts actually used: DejaVuSans-Bold (buttons) and DejaVuSans (fields,
title) — first match in the font search list; LiberationSans/NotoSansMono exist on
this box but go unused. Stored form: BOX-downscaled 256x256 RGB, zlib blobs
(~4.3 KB/img; 103 MB for 24k) + JSONL manifests. Training decodes with stdlib zlib
in the venv (no PIL/cv2/imageio there).

## Arms (CPU, batch 32, AdamW lr 2e-3, warmup 30 + cosine, seed 0, <=8 threads)

GPU poll first: 4 checks 40 s apart — GPU0 15.5/16.3 GiB used, GPU1 5189 MiB used
stable (it was 30 MiB minutes earlier, then claimed). Not verifiably free (<2 GiB),
so CPU per spec. The box was heavily loaded (load avg ~50/20 cores, sibling agents),
which inflates all wall times below.

1. **Vision** (~2.07M params at pilot vocab): imports the real `VisionEncoder` +
   `patchify` from `src/dormouse_train/model/vision_encoder.py`, at the reduced
   design point image 256 / patch 16 = 256 tokens, encoder_dim 256, 2 layers, ff 1024
   (the 512/16 1024-token point, and patch8 at 256, were CPU-infeasible here).
   Coordinate head: mean-pooled instruction embedding queries patch tokens ->
   16x16 heatmap -> row/col logsumexp marginals -> linear heads to 32 bins/axis
   (16 px/bin at 512). Bins over regression: the metric is exact bbox hit, and bin
   CE trains sharp spatial posteriors. Aux heatmap CE (target patch cell) added.
2. **Text-only** (1,995,072 params, vocab 853): instruction + OCR dump tokens,
   embedding + position, 2-layer transformer d256, masked mean-pool, MLP -> 32+32 bin
   logits. Matched size/steps class. This is the Astra-pipeline question locally:
   a perfect text dump with 3x3 zones but no coordinates.
3. **Center prior**: always (256,256).

Vision was stopped at step 500 of a planned 2000 by the stall rule (below); its
checkpoint was not persisted (prototype flaw), so vision numbers are val512 at
steps 250/500 from the training log, with no test or distance numbers. Text ran
1000 steps to completion and was evaluated on full val/test.

## Results

Hit = predicted point inside GT bbox. Distance = px to GT center at 512 scale.

| arm | split | steps | overall | color | label | relational | dist px |
|---|---|---|---|---|---|---|---|
| vision | val512 | 250 | .453 | .971 | .211 | .177 | n/r |
| vision | val512 | 500 | .461 | .988 | .187 | .206 | n/r |
| text | val2000 | 1000 | .095 | .072 | .065 | .149 | 173.5 |
| text | test2000 | 1000 | .094 | .077 | .066 | .138 | 172.6 |
| center | test2000 | — | .011 | .015 | .017 | .000 | 154.6 |

Vision wall: 1383 s to step 500 (loaded box, ~2.6 s/step). Text wall: 1811 s/1000 steps.
Vision-vs-text overall (val): +36.6 pts, almost all from color.

## Gates

- Vision hit >= 0.80 overall: **FAIL** (.461 at step 500, label flat 250->500).
- Vision >= text + 10 pts on label/distractor categories: label .187 vs text-val .065
  = **+12.2 pts PASS** (val512 vs val2000, ±~3 pt noise); relational .206 vs .149
  = +5.7 pts **FAIL** if relational counts as a distractor category.
- Overall <= 0.5 => grounding as configured fails; diagnose (next section).

## Diagnosis: binding constraint

Color binding works (.988 by step 250): encoder + pointer heatmap + bin heads are
sound. Label does not (.21 -> .19, 250->500 steps, while loss still fell — the color
shortcut absorbs the gradient; aux heatmap CE is color-solvable on 1/3 of tasks).

Probe (`probe` subcommand, 600 fresh label scenes, seeds 900000+, oracle button crops,
ridge classifier n_test=312): label accuracy 1.000 at native 512 and 1.000 via the 256
downscale (color sanity: .875/.833). Glyph identity survives 256 linearly — pixel
information is not the binding constraint.

The binding constraint is **patch footprint vs glyph size at the 256/patch16 design
point, compounded by the shallow pointer binding**: glyphs are 21 px tall at 512 =
10.5 px at 256, inside a 16 px token (32 px at 512 scale); each word spans 2-3 tokens,
each token vector mixing a few glyphs with the dominant fill color (~70% of button
pixels). A shared linear patch projection + 2 mixer layers must demix that, and a
single mean-pooled instruction query must then select on {kind, color, label}
conjunction. For relational the pooled query cannot express ordinal rank at all —
rank would have to be precomputed into patch features by the 2-layer encoder — and
even perfect counting faces a geometry ceiling: icon bbox is 34 px ≈ one 32 px token,
so correct-icon selection still misses the bbox unless the head regresses a
within-token offset. (Text arm's relational .138-.149 > its color/label: reading
order makes counting a sequence operation, easier than counting in a patch grid.)

Upgrade path, in order: (1) train at 512/patch16 (the 1024-token design point; glyph
21 px > token 16 px) — needs the free GPU or patience; (2) patch8 at 256 (token =
16 px orig, 1024 tokens); (3) within-token offset regression for small targets.
Render/downscale need no change per the probe. Not proven: label might still emerge
given 1500 more steps; the stall rule stopped it rather than spend ~70 loaded minutes
to find out, per spec.

## Sequence honesty (paper design only, no implementation)

Extension: the generator becomes a stateful GUI — fields hold text, buttons have
effects, focus/caret state persists across screenshots. A task is a sequence of
(screenshot, instruction) -> action in {click(x,y), type(text), key(Enter)}.
Reward is not model-judged: the final file/form state must satisfy a checker
predicate, exactly the `tools/agentic` pattern (`tasks.jsonl` rows carry expected
values; `oracle.py` proves each checker fails untouched and passes on the intended
state — reuse that untouched-fail/oracle-pass validation for every GUI task).
Intermediate predicates (field == typed value after the type step) give per-step
machine-checked credit. Data generation: extend `gen_scene` with form state +
an oracle solver per template emitting the ground-truth action sequence (the
`oracle.solve` analogue); render after each oracle action to get step pairs.

Five hand tasks (instruction -> checker on final state):

1. "Click the Email field, type a@b.c, click Submit" -> `form.json` email == "a@b.c", submitted.
2. "Click the red Save button" -> `saved.txt` exists, content records color red.
3. "Click the Name field, type Ada, press Enter" -> `doc.txt` contains "Ada".
4. "Click the third toolbar icon, then click the blue Apply button" -> state filter == icon3, applied.
5. "Click the Password field, type secret, click the blue Submit button" (red Cancel present)
   -> submitted == true, cancelled == false.

## Reproduce

```
/usr/bin/python3 tools/computeruse_proto.py gen --out runs/computeruse_proto
CUDA_VISIBLE_DEVICES= .venv/bin/python tools/computeruse_proto.py train --steps 2000 --batch 32 --eval-every 250 --threads 8 --device cpu --arms vision,text
/usr/bin/python3 tools/computeruse_proto.py probe --n 600
```

(CUDA_VISIBLE_DEVICES= is needed on this box: torch 2.15's optimizer health check
tries to init CUDA on GPU0 even for CPU training and OOMs.)

## Honest limitations

Single seed; vision stopped at 500 steps with no persisted checkpoint (val-only,
no distance); text arm was still creeping up at step 1000 (.088 -> .098 val512,
750->1000) so its plateau is not established; all walls measured under load ~50;
fonts effectively 1 family x 2 weights; positions from a 3x3 slot grid (real GUIs
are not slot-gridded); OCR dump zones (3x3) are a design choice that decides the
text arm's ceiling — exact-coordinate dumps would trivialize text-only, absent
zones would zero it.
