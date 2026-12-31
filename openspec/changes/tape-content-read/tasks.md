# Tasks

## 1. Flag + counter first

- [ ] 1.1 Add `model.tape_address_mode` (default `"shift"`) to `config.py`,
  `config_load.py` (loader pass-through) and `config_validate.py` (refuse
  `"content"` with `tape_cells = 0`); verify a shift-mode config is
  bit-identical (same one-step loss, same state-dict keys).
- [ ] 1.2 Count `tape_content_read` once per content-addressed read in
  `apply_tape` and arm it in `train/wiring.py` when the mode is `"content"`
  (MissingReport); verify content mode with zero content reads refuses.

## 2. Mechanism

- [ ] 2.1 In `apply_tape`, when `tape_address_mode = "content"`, take read
  weights from `Tape.content_address(state, query)` and count
  `tape_content_read`; keep `visible` scaling and the write path unchanged.
  Verify on the copy smoke (`python -m dormouse_train.model.tape`, CPU).

## 3. Tests

- [ ] 3.1 Synthetic copy/reverse probe at length 32 (CPU): exact-match
  rates for shift vs content addressing on the same seed set.
- [ ] 3.2 Counter-growth test: `tape_read` and `tape_content_read` counts
  per sequence are non-decreasing in sequence length (probe at lengths
  8/16/32) and > 0 in content mode.

## 4. A/B gate

- [ ] 4.1 Gate: reverse32 exact >= 0.50 AND copy32 exact >= 0.80 in content
  mode (shift baseline measured reverse32 0/200). NOT-YET-MEASURED: the
  content-read prototype is running, no verdict file has landed.
- [ ] 4.2 Record the probe numbers in a new research note and only then
  consider a real-model A/B (follow-up approval).
