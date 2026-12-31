# RESEARCH50 — Computer-use grounding: fixing the tokenization wall

Researcher R45. Inputs: `train/research/COMPUTERUSE.md` (R-probe, read in full),
`train/src/dormouse_train/model/vision_encoder.py`, `train/tools/computeruse_proto.py`.
Primaries: OSWorld (arXiv:2404.07972), SeeClick/ScreenSpot (arXiv:2401.10935),
ScreenSpot-Pro (arXiv:2504.07981). On "UIGuard": no arXiv primary under that name was
located (discovery returned the 2026 guard/verifier line instead: Safety Gates
2612.14401, ClickWise 2612.11116, "What Makes a Wrong Click?" 2612.06972). This doc
therefore operationalizes UIGuard as a *guard gate* (abstention + wrong-click bound,
§5 G5) and does not attribute unverified claims to it.

## 1. What the R-probe proved, and what it did not

Verified facts from COMPUTERUSE.md (256px image / patch16 = 256 tokens, old head):
vision hit .461 @ step500 (color .988, label .187, relational .206); perfect-OCR
zone-only text arm .094 test; center prior .011. Oracle-crop ridge probe: label
accuracy 1.000 at native 512 and at the 256 downscale — glyph identity survives
sampling linearly, so pixels are not the binding constraint.

Binding constraint per the diagnosis: glyph 21px @512 = 10.5px @256 inside a 16px
token (32px @512 scale); ~70% of button pixels are fill color; a shared linear patch
projection + 2 mixer layers must demix glyphs from fill, then a *single mean-pooled*
instruction query must select on {kind, color, label} conjunction, and row/col
logsumexp marginals can legally produce a chimera point (row of button A, column of
button B). For relational tasks the pooled query cannot express ordinal rank at all.
Icon bbox 34px ≈ one 32px token: even correct-cell selection misses without a
within-token offset.

Not proven (stop-rule artifacts): vision stopped at step 500/2000, no checkpoint
persisted, no test/distance numbers; text plateau not established. Any rerun must
fix checkpointing and the stall rule before it starts (§4).

## 2. What the primaries say

- OSWorld (2404.07972): 369 real computer tasks, execution-based scoring; human
  72.36% vs best agent 12.24%; failures attributed primarily to GUI grounding and
  operational knowledge; feeding higher resolution and more history could roughly
  double performance. Observations may include screenshot + accessibility tree;
  Set-of-Mark/a11y help is model-dependent and can misguide. Lesson: grounding is
  the bottleneck rung, and structured-text side channels are a real competitor,
  not a strawman.
- SeeClick (2401.10935): screenshot-only grounding to point coordinates, improved
  by large-scale GUI grounding pretraining (web HTML-derived + mobile UI data,
  ~300k web pages); ScreenSpot (>1200 instructions, mobile/desktop/web, text and
  widget/icon targets) shows grounding gains transfer to downstream agent tasks
  (MiniWob/AITW/Mind2Web). Lesson: point-in-element hit is the standard metric
  (same as our probe), and text targets are the hard half.
- ScreenSpot-Pro (2504.07981): authentic 2560–5120px professional screenshots;
  best single-pass grounder 18.9%; accuracy falls universally as relative target
  size shrinks; cascaded visual search (crop toward likely regions, re-ground)
  lifts OS-Atlas-7B 18.9% → 48.1% with no training. Lesson: when effective
  per-target resolution is too low, coarse-to-fine crop is a proven remedy —
  it is our escalation arm (§6), not our first move.

## 3. Design choice: 512px / patch16 first; patch8@512 only on trigger

Token-footprint arithmetic (glyph height 21px at 512, icon bbox 34px):

| config | tokens | token (orig px) | glyph/token | status |
|---|---|---|---|---|
| 256 / p16 (R-probe) | 256 | 32 | 0.66 | label .187 — failed |
| 256 / p8 | 1024 | 16 | 1.31 | dominated: same footprint as 512/p16, half the samples per glyph |
| **512 / p16** | **1024** | **16** | **1.31** | **primary: native design point** |
| 512 / p8 | 4096 | 8 | 2.6 | escalation only: 16x self-attention matrices vs 1024 tokens |

512/p16 is the existing pinned design point (`vision_encoder.py:67-68`: 1024 tokens,
encoder_dim 256, 2 layers, ff 1024, 1,989,376 params) — no new encoder shape, no new
tests to pin, and glyph exceeds token size for the first time. Storage/compute are
4x the R-probe per image in pixels but token count (the cost driver) equals the
design point already budgeted. Data must be regenerated at native 512 (same seed
streams 100000+/300000+/500000+, same generator/fonts); do not upscale the stored
256 BOX blobs — the ridge probe says information survives downscale, but the probe
is exactly what we stop relying on.

## 4. Pointer head redesign (the other half of the wall)

Replace, do not tune, the old head (`computeruse_proto.py:345-346` marginals,
mean-pooled query). New head, applied at the patch grid:

1. Per-token instruction conditioning, no pooling: patch tokens (queries) cross-attend
   to the full instruction token sequence (keys/values) — 2 cross-attention blocks,
   d256, 4 heads, residual + FFN. Patch features become label/color/kind-aware before
   scoring; {kind,color,label} conjunction is computed where the glyphs are.
2. Direct 2D score heatmap: linear score per patch → [B,32,32]. No row/col
   marginalization, no chimera points, no separate bin heads (32+32 bin CE deleted).
3. Within-token offset: per-patch linear head → (dx,dy) = tanh(·)·0.5 token units.
   Inference point = argmax-cell center + offset·16px. This is what makes a 34px
   icon in a 16px-token grid hittable.
4. Coordinate channels: append normalized (row, col) to score-head inputs so
   "third icon from the left" is learnable as rank within a row band after the
   existing 2-layer mixer + row/col embeddings. (If relational still fails, ordinal
   structure — not resolution — is the next binding constraint; see G3.)
5. Losses (all on the 2D heatmap): target-cell CE (Gaussian splat σ=0.7 cell);
   offset SmoothL1 on the GT cell only; distractor contrastive margin — hardest
   negative = same-color/different-label or same-label/different-color patch
   (generator metadata already records distractors). This directly attacks the
   color-shortcut that absorbed the gradient in the R-probe (label flat .21→.19
   while loss fell). Per-category CE weights pre-registered: color 0.5, label 1.0,
   relational 1.0.

Guard outputs (trained for free, read at inference): heatmap softmax max-prob,
entropy, and top1−top2 margin over non-adjacent cells (§5 G5).

## 5. Decisive probe spec

Arms (same 20k train / 2k val / 2k test scenes, disjoint seed streams; regen @512):

- **V16-new** (candidate): 512/p16 encoder + §4 head.
- **V16-old** (head ablation): identical encoder/data/steps, R-probe pooled+marginal head.
- **T1** (OCR upper bound, element-pointer form): perfect-OCR dump with exact centers
  as 32-bin (xbin,ybin) per element, reading order; instruction scores dump elements,
  argmax element's bins are the prediction. This is the a11y/OCR pipeline at its best
  (OSWorld's side channel) — matched 16px bin resolution, no free exact pixels.
- T0 zone-only text (.094 test) and center prior (.011): carried over, not rerun.

Protocol: batch 32, AdamW lr 2e-3, warmup 30 + cosine, seed 0 (comparable to R-probe);
2000 steps; eval on val512 every 250 steps, full val2000 at 1000/2000; **checkpoint
every eval** (fixes the R-probe's lost-checkpoint flaw); one pre-registered +1000-step
extension iff label is still rising at 2000 — no mid-run stall stop. Test2000 is run
once, on the selected arm only. Compute precondition: verified-free GPU (<2 GiB used,
the R-probe's own poll rule); on CPU, 1024-token steps under load are hours-scale —
acceptable only if stated, never "solved" by shrinking tokens (that is the bug).
Per-category n≈667 in val2000 → SE ≈1.9pt at p=.5; claims need >5pt margins.

Gates (val2000 unless stated; all pre-registered):

| gate | criterion | meaning |
|---|---|---|
| G1 demix | V16-new label ≥ .65 | token footprint was binding; .187 → ≥.65 is the repair |
| G2 head | V16-new label − V16-old label ≥ 15pt @ matched steps | pooled/marginal head was binding (if G1 pass, G2 fail: resolution alone fixed it — keep new head anyway, it is strictly more general) |
| G3 ship pure vision | overall ≥ .80, label ≥ .75, relational ≥ .60, color ≥ .90 | carries over the R-probe's failed 0.80 gate |
| G4 vs OCR | overall ≥ T1 − 2pt, and relational ≥ T1 relational | if G3 passes but label trails T1 by >10pt while icons/relational win: ship hybrid (OCR boxes for text, vision pointer for icons), not pure vision |
| G5 guard | at coverage ≥ .80 (threshold tuned on val): covered hit ≥ .90, executed wrong-click (point in no bbox) ≤ .05, reported on test | UIGuard operationalization: abstain-and-escalate beats a confident wrong click |

## 6. Escalation tree (triggered, not speculative)

- **G1 fail with G2 pass** (head helps, still ≪.65): footprint still binding →
  zoom arm first (ScreenSpot-Pro remedy): V16 heatmap peak → crop 128px @512 →
  re-encode crop at patch8 (16×16=256 tokens) → offset head. Cheap, proven shape.
- **Zoom fail or context loss dominates**: global hierarchical patch8@512 — patch8
  stem (3·64→64 per token, 4096 tokens) → 2×2 pool to the existing 1024-token mixer →
  pointer head at 64×64 over fused (upsampled mixer + stem skip) features. Never full
  4096-token self-attention (16.8M attn entries/sample/head vs 1.05M at 1024).
- **G3 relational fail alone**: ordinal binding, not resolution — add explicit
  rank features (per-row-band sorted-position embedding) before touching pixels.
- **G4 hybrid outcome**: no escalation; OCR-pointer for text + V16 for icons is the
  architecture, and the sequence/checker rung of COMPUTERUSE.md proceeds on that.

## 7. Honest limits

Synthetic only: 1 font family × 2 weights, 3×3 slot grid, 12 button labels — passing
G1–G5 proves demix+pointer on this generator, not real GUIs. External validity check
(ScreenSpot-style screenshots or OSWorld checker tasks) is the next rung, gated on
G3/G4, and inherits COMPUTERUSE.md's untouched-fail/oracle-pass checker discipline.
Single seed as in the R-probe; a second seed is required before any ship claim beyond
this probe. Text-arm T1 uses perfect OCR; real OCR errors will move T1 down, which
only widens a hybrid's margin — state this direction whenever G4 is quoted.
