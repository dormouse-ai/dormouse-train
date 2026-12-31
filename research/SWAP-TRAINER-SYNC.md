# SWAP blocker inventory: sync census for pair `trainer`

Read-only inventory. No code was edited.

- Method: the harness census in `train/tools/compare_engines.py` (`SYNC_PATTERNS`,
  lines 90-95): regex occurrences over the whole file text for
  `\bfloat\s*\(`, `\.item\s*\(`, `torch\.cuda\.synchronize`, `\.to\(\s*['"]cpu['"]`.
  The count is text hits, not device syncs -- comments are counted too.
- Old side (frozen oracle `f9c22f5`): `/tmp/compare-old-f9c22f5/src/dormouse_train/train/trainer.py` (963 lines).
- New side: `wt-v3/src/dormouse_train/train/trainer.py` at HEAD `b8e79d1` (1041 lines),
  read via `git show HEAD:...` because the working tree was dirty at inventory time
  (`M src/dormouse_train/train/trainer.py`, another agent editing for DDP T2).
  All line numbers below refer to HEAD `b8e79d1`, not the dirty tree.
- Harness resolution for the pair: `v3/engine/trainer.py` and `v3/trainer.py` do not
  exist under wt-v3, so the pair resolves to `src/dormouse_train/train/trainer.py`
  on both sides.

## Census result

Old: 3 hits. New: 6 hits. The delta is entirely the new boundary-values block.

| # | side | file:line | pattern | enclosing function | class | verdict |
|---|---|---|---|---|---|---|
| N1 | new | trainer.py:71 | `.item()` | `_graph_optimizer` (67-81) | (c) | keep -- comment text, not a read; same comment old:56 |
| N2 | new | trainer.py:724 | `float(` #1 | `_run_loop` (268-1041) | (a) | REMOVE -- redundant cast after `.tolist()` |
| N3 | new | trainer.py:724 | `float(` #2 | `_run_loop` | (a) | REMOVE -- redundant cast after `.tolist()` |
| N4 | new | trainer.py:725 | `float(` | `_run_loop` | (a) | REMOVE -- redundant cast after `.tolist()` |
| N5 | new | trainer.py:733 | `float(` | `_run_loop` | (b) | keep -- only when `keystore_bits != 0` (default 0) |
| N6 | new | trainer.py:937 | `float(` | `_run_loop` | (b) | keep -- eval boundary only; host value needed for the JSON journal |
| O1 | old | trainer.py:56 | `.item()` | `_graph_optimizer` (52-66) | -- | maps to N1 |
| O2 | old | trainer.py:663 | `float(` | `run` (238-963) | -- | maps to N5 |
| O3 | old | trainer.py:862 | `float(` | `run` (238-963) | -- | maps to N6 |

Class key: (a) removable now with an exact replacement and no behavior change;
(b) needed only on a rare path, condition proven below; (c) deliberate/required,
keep and document as allowed.

Only 2 of the 6 new hits are real tensor-to-host reads (N5, N6). N2-N4 cast
Python floats that `.tolist()` already produced, and N1 is prose.

## Per-site detail

### N1 -- trainer.py:71, `.item()` in a comment -- class (c), keep

`_graph_optimizer` explains why `capturable=True` and a tensor lr are used:
"capturable=True keeps AdamW's step counter in a tensor; `.item()` during
capture synchronises, which capture refuses." Identical text to old:56.
No runtime cost; the regex just matches the quoted token. Rewording to dodge
the census would hide the rationale. Keep.

### N2-N4 -- trainer.py:724 (x2), 725 -- class (a), remove all three

Path: only at an eval boundary, and only in the non-graph fallback.
- `is_boundary = done % config.train.eval_every == 0 or done == total` (line 696)
- `elif isinstance(result.loss, torch.Tensor):` (line 710) -- graph is None
- `if is_boundary:` (line 714)
- lines 721-723 already do `torch.stack([...]).tolist()`; `.tolist()` returns
  Python floats, so `float(values[i])` is a no-op host cast, not a sync.

Exact patch (smallest diff, preserves the single `.tolist()` sync):

```python
# wt-v3/src/dormouse_train/train/trainer.py:724-725 at HEAD b8e79d1
-                    boundary_loss, boundary_norm = float(values[0]), float(values[1])
-                    nan_delta = round(float(values[2]))
+                    boundary_loss, boundary_norm = values[0], values[1]
+                    nan_delta = round(values[2])
```

`values` is not used elsewhere in `_run_loop`, and `nan_delta` stays an int.
This mirrors the graph path exactly: `graph.py:405-420` (`boundary_values`)
already unpacks `values[0], values[1], round(values[2])` with no casts.
Removal count: 3 census hits.

Note: the actual device sync at this site is `.tolist()` on line 723, which no
census pattern matches. This patch does not remove that sync (it is one batched
copy at the boundary, same as the graph path); it removes the three redundant
casts that the census counts.

### N5 -- trainer.py:733, `float(model.keystore.last_gate_grad)` -- class (b), keep

- Condition proven: `model.keystore` exists only `if config.keystore_bits:`
  (`wt-v3/src/dormouse_train/model/model.py:285-307`); `keystore_bits: int = 0`
  by default (`wt-v3/src/dormouse_train/config.py:168`). With the default config
  this site never executes.
- `last_gate_grad` is a 0-dim device tensor buffer
  (`model/keystore.py:119-120, 151`), written by a backward hook; `float()` on it
  is a real per-step sync when the keystore is on.
- The read is deliberate: `model/keystore.py:114-119` says the eager code did
  `float(values.sum())` inside the forward (a capture failure) and "the trainer
  reads this once per step, after the replay". The value feeds the per-step
  journal field `keystore_gate_grad` (trainer.py:800).
- Not removable device-side: the journal is JSON and needs a host number every
  step. Deferring it to the eval boundary would change the journal contract
  (field null off-boundary); not recommended in this fix. Old side has the same
  site (old:663), so it is parity, not a regression.

### N6 -- trainer.py:937, `float(clip.worst)` -- class (b), keep

- Condition proven: inside `if done % config.train.eval_every == 0 or done == total:`
  (line 804), i.e. the eval boundary only. `clip` is not None because
  `param_clip: float = 4.0` by default (`config.py:278`, built at trainer.py:235-243).
- `clip.worst` is a 0-dim device tensor maintained device-side
  (`train/gradclip.py:65, 162`); the read is needed once per eval to journal
  `param_clip_worst` (JSON needs a host value).
- Old side has the same site (old:862). Keep; it is one boundary read per eval.

## Graph/step interplay

- `cuda_graph: bool = True` is the default (`config.py:276`). In the graph path
  the boundary scalars come from `graph.boundary_values()` -- one stacked
  `.tolist()` (graph.py:414-416) with no `float()` casts. N2-N4 are the non-graph
  fallback duplicating that logic with extra casts; after the patch both paths
  have the same shape.
- N5 reads a tensor that could stay on device (the keystore keeps `gate_grad` as
  a buffer precisely so capture never syncs), but the per-step journal needs the
  number. If the gate is ever allowed to report it only at boundaries, this is
  the site to batch; today it is a keystore-only cost.
- N6 reads a tensor that does stay on device for the whole step and is read only
  at eval -- the correct pattern, not a per-step sync.

## Expected result after the patch

New census: 3 hits (71 comment, 733 keystore-only, 937 eval-only) == old 3.
Pair `trainer`: sync 3<=3 PASS, and the swap-gate pair row stops being a blocker.
No behavior change: N2-N4 only delete conversions of already-host Python floats.
