# Design

## Context

`StepJepaHead.segment_loss` (model/step_jepa.py:115) takes maximal runs of
the SFT supervision mask. Each run is one `<|assistant|>` turn, so in agentic
data a segment is a whole turn holding usually one tool call plus surrounding
text. Mean-pooling a whole turn makes consecutive latents near-identical
(measured MSE 0.002), and the zero-init residual predictor already starts at
"predict unchanged", so collapse is the optimum the loss can reach.

## Goals / Non-Goals

**Goals:**

- Segments at tool-call granularity so consecutive latents actually differ.
- A contrastive term with a stated negative source, so a constant latent
  scores badly even if per-segment MSE is small.
- The existing unit-sphere slots (`_unit`), VICReg terms and journalled
  decomposition stay; only segmentation and one loss term change.

**Non-Goals:**

- Tokenizer special-token work, free rollout, halting, decoder head.

## Decisions

- Master gate stays `step_jepa_weight > 0`; segmentation and contrastive
  behaviour are sub-flags defaulting to today's behaviour, so rollback is
  one config value.
- Negatives are in-batch segments from other rows first (no extra data
  plumbing). Same-row later segments are the fallback if in-batch negatives
  are too easy; the choice is recorded in the run journal with the weights.
- Span source: the data layer builds the SFT mask from `<|assistant|>` /
  `<|end|>` markers (`data/sft.py`); tool-call block spans are produced
  there and handed to the head as an additive mask argument. A BPE
  id-sequence scan in the model is the fallback, named in the proposal
  because `<tool_call>` has no special id.

## Risks / Trade-offs

- [Block spans from text are unavailable at model time] -> Span source is
  decided and tested in task 2.1 before the loss change lands.
- [Contrastive term dominates and hurts the LM loss] -> Weight defaults to
  0.0; the A/B gate requires held-out not worse than control.
- [Single-call turns produce no extra pairs] -> Pairs still come from
  consecutive blocks within a turn and from the turn fallback; the
  `step_jepa_loss` counter proves pairs were scored.

## Migration Plan

Land behind `step_jepa_segment_mode = "turn"` (today's behaviour), flip to
`"tool_call"` only in the A/B configs. Archive this change after the A/B
gate is recorded; if the gate fails, the flags stay at their defaults and
this change is closed as not adopted.
