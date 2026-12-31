# Native vision tokens (first step)

Isolated implementation of `image -> patch embedding` as tokens in the same sequence as
text. Model: `src/dormouse_train/model/vision.py`; desktop-use loader: 
`src/dormouse_train/data/desktop_use.py`; tests: `tests/test_vision.py`.

## Token design

| item | choice |
|---|---|
| resize | `R x R` RGB (default `224 x 224`, bilinear squash); screen uses `96 x 96` on CPU |
| patch | `P x P = 16 x 16` -> `14 x 14 = 196` visual tokens at 224 (`6 x 6 = 36` at 96); optional class token (`cls_token=True`, +1) |
| embedding | `Conv2d(3, d_model, kernel=stride=P)` = per-patch linear projection + learned `[1, Nv, d_model]` position embedding |
| sequence | prefix `<image> <text>`: `[Nv visual tokens, prompt + answer text tokens]`; visual tokens have no vocab rows |
| positions | visual tokens get learned patch positions; text tokens get a learned text-position embedding starting at 0 |
| mask | visual->visual all open (bidirectional); visual->text closed (patches never see future text); text->visual all open; text->text causal; padded text keys closed |
| loss | text answer tokens only (`loss_mask`); visual and prompt positions never scored |
| vision off | `images=None` or `use_vision=False` runs the text-only causal path; text modules are built before the encoder so vision-on/off twins at the same seed have bitwise-identical text weights and logits |

Encoder params at `d_model=384`: patch conv `3*16*16*384 + 384 = 295,296`, pos emb
`196*384 = 75,264` (224) or `36*384 = 13,824` (96); +`384` if `cls_token`. No ViT stack
before the trunk: the trunk's bidirectional visual block mask mixes patches.

## Hookup into `DormouseModel` (not applied; model.py/block.py/gqa.py were busy)

1. `_hidden`: prepend `VisionEncoder(images)` rows before `self.embed(x)`; text ids hold
   no visual placeholder; skip the encoder entirely when `images is None`.
2. Thread the additive visual/text block mask into `Block`/`GQA` (`sdpa` takes
   `attn_mask`); KDA has no visual-token path yet, so a multimodal batch must force
   full-attention layers or keep KDA text-only.
3. Extend `LossMixin.loss` mask to `[B, Nv + Lt]` with zeros on the `Nv` visual rows
   (the existing SFT mask already supports per-token weights).
4. Vision-off invariant: when no images are passed, the original path runs untouched
   (no new offset, no mask) -> bitwise identical to pre-vision behavior.

## Data

`desktop_use.jsonl`: 68,218 rows; only `ocr` (52,971) and `grounding` (14,667) carry
`target_bbox`; `click` (580) has none. No separate OCR recognition field exists: every
OCR instruction is `locate the text "<label>"`, so the quoted string is the dataset's
annotation of the text in that bbox, and the bbox rendered as text
`"0.94,0.14,0.99,0.21"` (2 decimals) is the grounding coordinate target.

`split_desktop_use`: grounding eval is provided `split == "eval"` (ScreenSpot v2, 1,271
rows); ~12.5% of zexanima images held out by sha256 -> OCR eval rows, their grounding
rows dropped from train; caps per image. `split_ocr_rows`: image-disjoint OCR train/eval
with quoted labels, capped per image (12 train, 8 eval) -> 12,310 train / 1,257 eval
rows over 1,079 / 165 images.

## Screens

* `ocr_screen.py` (completed on CPU, see `RESULT.md`): cropped bbox region resized to
  96x96 -> 36 visual tokens -> char-level label (vocab 109: pad/eos/unk + chars);
  25.15M params; 800 steps batch 64 on 12,304 train rows (12,310 before dropping 6 labels >24 chars); char accuracy 25.9% vs 13.3%
  positional-majority / 6.8% mode baseline; exact match 13.0% vs 0.6% / 0.0%.
* `screen.py` (grounding/OCR bbox coordinate text, default 224/16=196 tokens, 31.9M
  params): full script with deterministic split, metrics and baselines. Shared GPU
  queue was occupied by a long job, so only a short CPU fallback at 112/16 was run:
  loss fell 10.9 -> 1.14 and format was learned, but coordinates did not localize above
  baseline in 800 steps (outputs near-constant; 12.8k samples = 0.8 epoch). GPU run is
  queued but more steps (5-10k+) / finer patches / pretrained vision features are needed
  for grounding; OCR crop recognition is the working screen.
