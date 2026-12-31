# Spec Delta

## Purpose

IVF (inverted-file) retrieval over real KDA keys replacing max-merge
pyramid descent, which scanned 84.5% of keys for an exact top-1. Probing
p nearest centroids and rescoring exactly inside those lists reaches
recall@1 1.000 at 3.79% scan (measured).

## ADDED Requirements

### Requirement: Default-off gate

`ivf_probes = 0` SHALL build no index and retrieval SHALL be unchanged
(current exact/pyramid path). `ivf_probes` SHALL be a non-negative
integer config value, refused when negative.

#### Scenario: Probes zero is the old path

- **WHEN** `ivf_probes = 0`
- **THEN** no `TwoLevelIndex` is built and search results equal the
  pre-change path

### Requirement: Counters fire when enabled

When `ivf_probes > 0`, `ivf_search` SHALL be counted per search batch and
armed in MissingReport, and `ivf_scanned` SHALL record the number of keys
examined per query so scanned fraction is measured, not inferred.

#### Scenario: Search is counted with its scan

- **WHEN** one search batch runs with probes on
- **THEN** `ivf_search` grows by one batch and `ivf_scanned` equals the
  summed sizes of the probed lists

### Requirement: Recall at bounded scan on real KDA keys

On real KDA keys (262144 keys, head 0, d=64; 256 queries), k=1024
centroids and p=64 probes SHALL give recall@1 >= 0.95 at mean scanned
fraction <= 0.10 against exact-scan argmax. ACHIEVED offline by
`tools/pyramid_ivf.py`: recall@1 1.000 (256/256) at 3.79% scan
(`research/PYRAMID-IVF.md`); in-model reproduction is task 4.1.

#### Scenario: Gate numbers reproduce in-model

- **WHEN** the model index runs the same 256 queries at p=64, k=1024
- **THEN** recall@1 >= 0.95 and mean scanned fraction <= 0.10

### Requirement: Scope is clustered keys

The recall gate SHALL apply to real KDA keys. Isotropic Gaussian keys are
a labelled control and MAY miss the gate (measured 0.766 at p=64); no
config SHALL claim the gate from synthetic keys alone.

#### Scenario: Synthetic control is labelled

- **WHEN** the Gaussian control runs
- **THEN** its output is marked synthetic and is not used as gate evidence
