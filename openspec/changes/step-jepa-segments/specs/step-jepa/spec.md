# Spec Delta

## Purpose

Per-tool_call-block StepJEPA segments with contrastive negatives, behind the
default-off `step_jepa_weight` gate. Whole-turn pooling measured MSE 0.002
with an identity-optimal predictor; this spec requires consecutive block
latents to differ measurably.

## ADDED Requirements

### Requirement: Default-off gate

The head SHALL NOT be built and no `step_jepa.*` state-dict key SHALL exist
when `model.step_jepa_weight = 0`. Segmentation mode
`model.step_jepa_segment_mode` SHALL default to `"turn"` and
`model.step_jepa_contrastive_weight` SHALL default to 0.0.

#### Scenario: Weight zero builds nothing

- **WHEN** a model is built with `step_jepa_weight = 0`
- **THEN** `model.step_jepa` is None and one forward+backward step touches
  no JEPA code path

### Requirement: Counters fire when enabled

When `step_jepa_weight > 0`, the `step_jepa_loss` counter SHALL be counted
by scored segment pairs and, when `step_jepa_contrastive_weight > 0`, the
`step_jepa_contrastive` counter SHALL be counted by scored negatives. Both
SHALL be armed in the MissingReport set so a run that enables the head but
scores no pair refuses to start.

#### Scenario: Enabled head with no pairs refuses

- **WHEN** `step_jepa_weight > 0` and a window holds no segment pair
- **THEN** the run start is refused by MissingReport naming the counter

### Requirement: Block latents differ from turn latents

On a held-out fixture of rows with >= 2 tool-call blocks per turn, the mean
consecutive-segment latent distance `||z_{i+1} - z_i||` under
`"tool_call"` segmentation SHALL exceed the whole-turn-pooled baseline
distance (same checkpoint, `"turn"` mode) by a factor >= 2.0. NOT-YET-MEASURED
for the real model: the synthetic prototype reaches depth-6 exact 0.852
(`research/JEPA-STEP-PROTO.md`); real-model block segmentation is not built.

#### Scenario: Consecutive block latents are separated

- **WHEN** the fixture is encoded in both modes
- **THEN** mean `||z_{i+1} - z_i||` in `"tool_call"` mode is >= 2.0x the
  `"turn"` mode value on the same weights

### Requirement: Turn fallback

A turn with fewer than two tool-call blocks SHALL fall back to whole-turn
segmentation, and `"turn"` mode SHALL be unchanged from current behaviour.

#### Scenario: Single-call turn

- **WHEN** a row's turn contains one tool-call block
- **THEN** segmentation returns the turn run and the loss equals the
  pre-change value for that row

### Requirement: A/B held-out gate

A follow-up A/B (control vs tool_call + contrastive, same seed, steps and
data order) SHALL show held-out loss not worse than control and greedy
valid-call count >= control before the mode is enabled in any shipped
config. NOT-YET-MEASURED: the only recorded A/B is the turn-pooled one
(held-out 1.3207 vs 1.2898, `research/JEPA-INTEGRATION.md`).

#### Scenario: A/B decides promotion

- **WHEN** the follow-up A/B completes with the same seed, steps and data
  order in both arms
- **THEN** held-out loss in the tool_call+contrastive arm is <= control
  and greedy valid-call count is >= control, both numbers recorded in
  `research/JEPA-INTEGRATION.md`
