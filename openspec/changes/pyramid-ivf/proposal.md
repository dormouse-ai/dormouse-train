# Proposal

## Why

The max-merge key pyramid bound is useless for pruning: exact best-first
descent on it examined 221,414 of 262,144 keys (84.5% scan) to guarantee
top-1 on the same checkpoint, because a max-pooled parent stitches the best
coordinate of different children into a key that does not exist, so its
score ranks blocks wrongly (`research/PYRAMID-IVF.md`). IVF replacement is
already proven offline on real KDA keys: at k=1024 centroids probing p=64
clusters, recall@1 = 1.000 (256/256) at 3.79% mean scanned fraction
(`tools/pyramid_ivf.py`). The model-side index also exists
(`src/dormouse_train/model/ivf.py`, `TwoLevelIndex`); what is NOT built is
wiring IVF search into the model retrieval path behind a flag.

## What Changes

- Retrieval over long-context keys uses the two-level IVF index
  (k-means centroids + probed inverted lists, exact rescore inside probed
  lists) instead of pyramid descent, behind a probes flag.
- Scanned fraction and recall-vs-exact are journalled/counted per search,
  so the 84.5%-scan failure mode is visible if it returns.
- The pyramid path stays available behind its current default for A/B.

## Capabilities

### New Capabilities

- `pyramid-ivf`: IVF retrieval over KDA keys replacing max-merge pyramid
  descent.

### Modified Capabilities

## Flag, counter, rollback

- Flag (default-off): new `ivf_probes: int = 0` (0 = IVF off, current
  behaviour). Probe counts in the gate are p=64 at k=1024.
- Counters (MissingReport-armed when `ivf_probes > 0`): `ivf_search`
  counted per search batch, `ivf_scanned` journalled as scanned keys per
  query (the scanned-fraction numerator).
- Rollback: `ivf_probes = 0`. Exact/pyramid path unchanged; no index is
  built when off.

## What NOT built

- No in-model wiring yet: `KeyPyramid` has no model-path caller today and
  `TwoLevelIndex` is standalone (task 2.1 pins the integration point).
- No wall-time claim: at p=64 the NumPy IVF took 1.518s vs 0.240s for the
  exact GEMM scan on 256 queries — the gate passes on scanned fraction,
  not speed, in this implementation.
- No synthetic claim: isotropic Gaussian keys reach only 0.766 recall@1 at
  p=64. The acceptance scope is real KDA keys, which cluster.

## Impact

- Files touched (planned): `src/dormouse_train/model/ivf.py`,
  `src/dormouse_train/model/pyramid.py`, the retrieval callsite pinned in
  task 2.1, `src/dormouse_train/config.py`, `src/dormouse_train/config_load.py`,
  `src/dormouse_train/config_validate.py`, `src/dormouse_train/train/wiring.py`
  (counter arming), `tests/test_ivf.py`, `tools/pyramid_ivf.py`.
- Evidence: `research/PYRAMID-IVF.md` (gate pass: recall@1 1.000 at
  3.79% scan, p=64, k=1024 on real KDA keys), `research/KEY-PYRAMID.md`,
  `research/PYRAMID-DEAD.md`, `tools/pyramid_ivf.py`.
