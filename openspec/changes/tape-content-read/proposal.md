# Proposal

## Why

Tape addressing is shift-based: `Tape.move` (model/tape.py:117) shifts the
head left/right/stay and only then falls back to content addressing through
a learned gate, so position is carried by locomotion. Measured behaviour:
copy generalises partially, reverse scores 0/200 exact at length 32 — a
shift-only head cannot jump to the cell whose content it needs, it must
walk there, and walking 32 cells backwards from the end is exactly the
failure. The fix is a content-addressable read over tape cells: read by
querying cell content (cosine key, `Tape.content_address` tape.py:59
already exists) instead of by head position.

## What Changes

- `apply_tape` (model/loops.py:671) gets a content-read path: the read
  weights come from `Tape.content_address(state, query)` over all cells,
  selected by the new addressing flag; the shift path stays the default.
- The read is journalled (content-read count, and in probes the count per
  sequence length) so addressing activity is visible per run.
- Synthetic copy/reverse gates at length 32 become the acceptance test.

## Capabilities

### New Capabilities

- `tape-content-read`: content-addressable tape read inside the loop.

### Modified Capabilities

## Flag, counter, rollback

- Flags (default-off): existing `model.tape_cells` (0 = tape off) stays the
  master gate; new `model.tape_address_mode` (`"shift"` default, today's
  behaviour; `"content"` enables the content read) selects addressing.
  `model.tape_read_mode` (scaling: add/unit/learned/clip) is unchanged and
  orthogonal.
- Counters (MissingReport-armed when `tape_cells > 0`): existing
  `tape_read` / `tape_write` from `apply_tape`; new `tape_content_read`
  counted once per content-addressed read and armed when
  `tape_address_mode = "content"`.
- Rollback: `tape_address_mode = "shift"` (or `tape_cells = 0`). No new
  parameters: `content_address` reuses the existing `key` projection.

## What NOT built

- No change to tape write (erase/add), cell count, or the `visible`
  scaling modes.
- No hard/one-hot inference read (`Tape(hard=True)`) promotion; soft read
  first, hard read stays an option.
- No length-generalisation claim: copy/reverse prototypes are running; no
  tape content-read verdict file has landed (`research/INFINITE-CONTEXT-AS-TAPE.md`
  and `research/TAPE-TURING-TRUTH.md` cover the machine-class argument, not
  this fix). Criteria below are NOT-YET-MEASURED.

## Impact

- Files touched (planned): `src/dormouse_train/model/tape.py`,
  `src/dormouse_train/model/loops.py` (`apply_tape`),
  `src/dormouse_train/model/model.py`,
  `src/dormouse_train/config.py`, `src/dormouse_train/config_load.py`,
  `src/dormouse_train/config_validate.py`, `src/dormouse_train/train/wiring.py`
  (counter arming), tape tests under `tests/`, tools probe for copy/reverse.
- Evidence: `research/INFINITE-CONTEXT-AS-TAPE.md`,
  `research/TAPE-TURING-TRUTH.md`; content-read prototype verdict PENDING
  (no research file yet — noted, not invented).
