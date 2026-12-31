# Proposal

## Why

Step-JEPA segmentation by whole assistant turns collapsed the latents. With
turn-pooled segments the predictor's optimal solution is the identity: the
measured MSE fell to 0.002 while consecutive segment latents barely moved, so
the auxiliary loss taught "predict the same latent again". The synthetic
prototype (`tools/step_jepa_proto.py`, chained arithmetic) works with
per-step segments (depth 6 exact 0.852 vs token-loop 0.033), and the
real-model integration exists default-off (`src/dormouse_train/model/step_jepa.py`,
see `research/JEPA-INTEGRATION.md`), but it still segments by whole turns.
Its 800-step GPU A/B was inconclusive-to-negative: held-out 1.3207 (JEPA) vs
1.2898 (control), 0/3 greedy tasks in both arms.

## What Changes

- Segment by per-`<tool_call>`-block spans inside an assistant turn (fallback:
  the supervised runs inside the turn), not by whole turns. Turns with one
  call keep today's behaviour.
- Add contrastive negatives to the segment loss: in-batch negative segments
  (other rows / later segments) scored with an InfoNCE-style term next to the
  MSE + VICReg terms, so predicting a constant latent is no longer optimal.
- Journal the new decomposition (MSE / var / cov / contrastive, pairs,
  new-segment count) every step, same pattern as `last_parts`.

## Capabilities

### New Capabilities

- `step-jepa`: per-tool_call-block StepJEPA segments with contrastive
  negatives, default-off.

### Modified Capabilities

## Flag, counter, rollback

- Flags (default-off): existing `model.step_jepa_weight` (0.0, builds
  nothing) stays the master gate; new `model.step_jepa_segment_mode`
  (`"turn"` default, `"tool_call"` enables block segments) and
  `model.step_jepa_contrastive_weight` (0.0) gate the new behaviour.
- Counters (MissingReport-armed when `step_jepa_weight > 0`): existing
  `step_jepa_loss` counted by scored pairs; new `step_jepa_contrastive`
  counted by negative pairs scored in the contrastive term.
- Rollback: set `step_jepa_weight = 0`. The head is not built, no counter is
  enabled, and the loss path is untouched (state dict has no `step_jepa.*`
  keys, as today).

## What NOT built

- No tokenizer change: `<tool_call>` is 6 ordinary BPE tokens under
  `tokenizer32k_special.json`, not one special id, so block spans must come
  from the data layer (where the SFT mask is built) or a token-id-sequence
  scan. Deciding the span source is task 2.1 below, not assumed here.
- No free-rollout training, no decoder grounding head, no halting head, no
  conditioning segment (tool result between turns still not encoded).
- No GPU run in this change's gate; the A/B gate is a stated criterion for
  the follow-up run, not claimed here.

## Impact

- Files touched (planned): `src/dormouse_train/model/step_jepa.py`,
  `src/dormouse_train/model/model_loss.py`, `src/dormouse_train/config.py`,
  `src/dormouse_train/config_load.py` (loader pass-through),
  `src/dormouse_train/config_validate.py`, `src/dormouse_train/train/wiring.py`
  (counter arming), `tests/test_step_jepa.py`, `tools/step_jepa_seg_proto.py`,
  new `configs/step_jepa_*` A/B pair.
- Evidence: `research/JEPA-STEP-PROTO.md` (synthetic depth-6 0.852),
  `research/JEPA-INTEGRATION.md` (turn-pooled integration and its A/B),
  `tools/step_jepa_proto.py`, `tools/step_jepa_seg_proto.py`.
