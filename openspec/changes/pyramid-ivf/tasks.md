# Tasks

## 1. Flag + counter first

- [ ] 1.1 Add `ivf_probes: int = 0` to `config.py`, `config_load.py`
  (loader pass-through) and `config_validate.py` (refuse negative probes);
  verify with `ivf_probes = 0` no index is built and retrieval is unchanged.
- [ ] 1.2 Count `ivf_search` per search batch and journal `ivf_scanned`
  in `model/ivf.py`; arm `ivf_search` in `train/wiring.py` when
  `ivf_probes > 0` (MissingReport); verify probes-on with no search
  refuses at run start.

## 2. Mechanism

- [ ] 2.1 Pin the integration point: find the retrieval callsite that
  would call `KeyPyramid.search` in the model path (none exists today —
  confirm by callgraph, then record the chosen callsite here before
  editing). Wire `TwoLevelIndex.search(probes=ivf_probes)` behind the flag;
  fall back to exact scan when `ivf_probes = 0`.

## 3. Tests

- [ ] 3.1 `tests/test_ivf.py`: inverted-list assignment invariants, empty
  cluster handling, exact rescore inside probed lists equals brute force
  restricted to those lists.
- [ ] 3.2 Counter test: one search increments `ivf_search` and
  `ivf_scanned` equals the summed probed-list sizes.

## 4. A/B gate

- [ ] 4.1 Real KDA keys (262144, head 0), k=1024, p in {1,4,16,64}: gate
  recall@1 >= 0.95 at mean scanned fraction <= 0.10. ALREADY MET offline
  by `tools/pyramid_ivf.py` (p=64: 1.000 at 3.79%,
  `research/PYRAMID-IVF.md`); this task reproduces it through the model
  index + counters. Record wall time next to recall (known caveat:
  1.518s vs 0.240s exact at p=64 in the tool).
- [ ] 4.2 Synthetic Gaussian control labelled as such (expected to miss
  the gate, measured 0.766 at p=64); record, do not tune to it.
