# Design

## Context

`KeyPyramid.search` descends a max-pooled tree; measured exact descent
scanned 84.5% of keys because the pooled parent is a loose, mis-ranking
bound. `TwoLevelIndex` (model/ivf.py) instead assigns keys to k-means
centroids (Forgy init, Lloyd iterations), probes the p nearest lists for a
query and rescores those leaves exactly. Offline on real KDA keys
(262144 keys, head 0, d=64) this reaches the gate at p=64.

## Goals / Non-Goals

**Goals:**

- Recall@1 >= 0.95 at scanned fraction <= 0.10 on real KDA keys, in-model
  as well as in the tool.
- Scanned fraction counted per search, never inferred after the fact.

**Non-Goals:**

- Beating the exact GEMM scan on wall time at p=64 (measured slower);
  a faster probe path is a later optimisation, not this change.
- Guaranteeing recall on non-clustering (Gaussian) keys.

## Decisions

- IVF replaces pyramid descent at the retrieval callsite; the pyramid code
  stays for A/B and as the rollback path.
- Probe count is a config integer (`ivf_probes`), mirroring the tool's p,
  so sweeps need no code change. k=1024 centroids as measured.
- Empty clusters keep their centre during Lloyd and are dropped at the
  end (tool behaviour, 0 empty in every measured run); the model index
  follows the same rule so tool and model numbers stay comparable.

## Risks / Trade-offs

- [Wall time worse than exact scan at the passing p] -> Accept for now;
  gate is scanned fraction. Revisit when the index sits in a hot path
  (task 4.2 records wall time alongside recall).
- [Key distribution shifts during training] -> Index rebuild cadence is a
  task-2.1 decision at the pinned callsite; the scanned-fraction counter
  makes degradation visible.

## Migration Plan

Land flag-off (`ivf_probes = 0`). Enable in A/B configs only; the pyramid
path remains the shipped default until the in-model gate (tasks 4.1)
reproduces the tool numbers.
