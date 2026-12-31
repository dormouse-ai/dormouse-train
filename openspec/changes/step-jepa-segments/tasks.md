# Tasks

## 1. Flag + counter first

- [ ] 1.1 Add `model.step_jepa_segment_mode` (default `"turn"`) and
  `model.step_jepa_contrastive_weight` (default 0.0) to `config.py`,
  `config_load.py` (loader pass-through; a missing key MUST NOT silently
  replace the TOML value, the bug found in the first A/B) and validate ranges
  in `config_validate.py`; verify `uv run --no-sync python -m pytest tests/test_step_jepa.py -q` passes with the defaults on.
- [ ] 1.2 Arm `step_jepa_contrastive` in `train/wiring.py` alongside
  `step_jepa_loss` (enabled only when `step_jepa_weight > 0`); verify a run
  with `step_jepa_weight > 0` and `step_jepa_contrastive_weight > 0` but no
  scored pair refuses to start (MissingReport).

## 2. Segmentation

- [ ] 2.1 Decide and pin the tool-call span source: spans from the data
  layer where the SFT mask is built, or a BPE id-sequence scan for
  `<tool_call>` (6 BPE tokens, no special id); record the decision in
  `research/JEPA-INTEGRATION.md` follow-up notes. Verify a fixture row with
  two calls in one turn yields two block spans (`tests/test_step_jepa.py`).
- [ ] 2.2 `segment_loss` accepts block spans under
  `step_jepa_segment_mode = "tool_call"` and falls back to turn runs when a
  turn has fewer than two blocks; verify pooled segments differ
  (`||z2 - z1|| > 0` on the fixture) and `"turn"` mode is bit-identical to
  before.

## 3. Contrastive negatives

- [ ] 3.1 Add the in-batch-negative term to `segment_loss` under
  `step_jepa_contrastive_weight`, keep MSE + VICReg, journal all four parts;
  verify `step_jepa_contrastive` counter grows by the negative count and a
  collapsed (constant) latent batch scores strictly worse than a spread one.

## 4. Tests and A/B gate

- [ ] 4.1 CPU tests: segmentation fixture (2.1), mode fallback (2.2),
  collapsed-vs-spread contrastive ordering (3.1), loader pass-through (1.1).
- [ ] 4.2 A/B (GPU run, follow-up approval): control vs
  `step_jepa_segment_mode = "tool_call"` + contrastive weight, same
  seed/steps/data. Gate: held-out loss not worse than control and valid-call
  count >= control; record both numbers in `research/JEPA-INTEGRATION.md`.
  NOT-YET-MEASURED until that run exists.
