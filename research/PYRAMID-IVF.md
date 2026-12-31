# Key pyramid replaced by IVF: gate passes on real KDA keys, fails on isotropic Gaussian

Verdict: **PASS on real keys, FAIL on synthetic**. At k=1024 centroids, probing the
64 nearest clusters gives recall@1 = 1.000 (256/256 queries) at a mean scanned
fraction of 3.79% on real KDA keys. The same index on isotropic Gaussian keys reaches
only 0.766 overall (0.531 on non-planted queries) at p=64. IVF works when the keys
cluster; Gaussian keys do not cluster, and there the index degrades as expected.

## Why the pyramid bound fails (3 lines)

> q=(1,1); block A keys (5,0),(0,5) pool to (5,5): pooled score 10, best leaf 5.
> Block B key (4,4): pooled score 8, best leaf 8, the exact winner.
> A keep-1 beam on pooled scores keeps A and drops the winner B.

The pooled parent stitches the best coordinate of different children into a key that
does not exist, so its dot product is a valid upper bound with the wrong ranking.
Prior measurement on the same checkpoint (`runs/pyramid/REPORT.md`): exact
best-first descent on that bound scored 221,414 of 262,144 keys (84.5%) to
guarantee the top-1.

## Data

- Real (primary): `runs/pyramid/qk_262144.pt`, fp16 KDA layer-1 q/k extracted from
  `runs/long256k/niah_sft.pt` by `runs/pyramid/extract.py`. The checkpoint file
  itself holds weights only; the extracted q/k file is the readily available
  activation pair. Keys used: head 0, shape (262144, 64), unit-norm rows.
  Queries: head 0, 256 rows evenly spaced over the 262144 positions. The tool
  reads the .pt with a stdlib zip/pickle loader (NumPy only); elementwise equality
  with the torch load was verified.
- Synthetic (secondary, labelled synthetic in all output): Gaussian keys
  (262144, 64); 256 queries, half independent from the same distribution, half
  exact copies of a random key ("planted"). Planted queries are trivial for IVF
  (the copy sits in the nearest cluster), so the planted/independent split is
  reported everywhere below.

## Method

Forgy-init k-means (initial centroids are random keys, seed 0), 10 Lloyd
iterations, Euclidean assignment in chunks of 8192, empty clusters keep their old
centre during Lloyd and are dropped at the end (0 empty in every run below).
Probe ranking: nearest centroid to the query in Euclidean distance (primary);
ranking by q.centroid is reported as a secondary mode. Leaves in probed clusters
are rescored with the exact inner product. Recall@1 is agreement with the exact
scan argmax over all keys. Gate: recall@1 >= 0.95 at mean scanned fraction <= 0.10.

## Real keys, k=1024 (sizes min/median/max 37/235/897, build 37.0s)

Exact scan wall for the same 256 queries: 0.240s (one GEMM).

| p | recall@1 | scanned | IVF time | comparisons/query |
|---:|---:|---:|---:|---:|
| 1 | 0.207 | 0.04% | 0.020s | 1135 |
| 4 | 0.434 | 0.17% | 0.046s | 1457 |
| 16 | 0.910 | 0.75% | 0.044s | 2999 |
| 64 | 1.000 | 3.79% | 1.518s | 10963 |

Gate: first satisfied at p=64 in this sweep grid (recall 1.000 at 3.79% scanned).
The curve degrades gracefully: 0.207, 0.434, 0.910, 1.000 as p grows 1, 4, 16, 64.
256/256 successes still only bounds the miss rate below about 1.2% at 95%
confidence, so read the pass as recall >= ~0.99, not exactly 1.

Secondary probe mode (rank clusters by q.centroid): p=1/4/16/64 recall
0.121/0.473/0.926/1.000 at scanned 0.04%/0.18%/0.84%/4.23%. Same pass at p=64.

Wall-time caveat: at p=64 the IVF search took 1.518s, 6.3x slower than the exact
0.240s scan, despite reading 3.79% of the leaves. The exact scan is one large
GEMM; this NumPy IVF does 256 gathers plus small GEMVs. At p=16 (recall 0.910,
below gate) IVF took 0.044s, 5.4x faster than exact. So the gate passes on scanned
fraction, not on wall time, in this implementation. Small-p timings are single-run
and noisy (p=16 measured faster than p=4).

## Synthetic Gaussian keys, k=1024 (sizes 1/262/314, build 32.9s, exact 0.172s)

| p | recall@1 overall | planted | independent | scanned |
|---:|---:|---:|---:|---:|
| 1 | 0.516 | 1.000 | 0.031 | 0.10% |
| 4 | 0.562 | 1.000 | 0.125 | 0.40% |
| 16 | 0.668 | 1.000 | 0.336 | 1.60% |
| 64 | 0.766 | 1.000 | 0.531 | 6.41% |

Gate: FAIL. The one allowed centroid-count retry, k=256 (build 7.4s, exact 0.148s):
p=16 gives overall 0.723 (independent 0.445) at 6.27% scanned; p=64 gives 0.887
(independent 0.773) but at 25.10% scanned, over the 10% limit. Still FAIL, and no
further tuning was done.

## Commands (from repo root `/home/sehaxe/dormouse2/train`)

```
.venv/bin/python tools/pyramid_ivf.py --mode real --queries 256 --k 1024 --iters 10 --probes 1,4,16,64 --probe-mode both
.venv/bin/python tools/pyramid_ivf.py --mode synthetic --n 262144 --d 64 --queries 256 --k 1024 --iters 10 --probes 1,4,16,64 --probe-mode both
.venv/bin/python tools/pyramid_ivf.py --mode synthetic --n 262144 --d 64 --queries 256 --k 256 --iters 10 --probes 1,4,16,64
```

Wall times of the three runs above: 42.3s, 39.1s, 15.6s (k-means build dominates).
Default with no `--mode` uses real keys if the qk file exists, else synthetic.
Lint: `ruff check` and `ruff format --check` pass on `tools/pyramid_ivf.py`.

## Limits and not done

- One head (k head 0, q head 0), one layer, 256 queries. Other heads/layers and
  the 8-query-head to 2-key-head mapping were not measured.
- No production code changed and none of the existing torch index
  (`src/dormouse_train/model/ivf.py`) was used or touched; this file is a
  standalone NumPy measurement of the same idea at the specified scale.
- No wall-time optimisation (sorted-key layout, batched gathers) and no
  HNSW/quantisation arms. The p=16-to-64 gap was not narrowed; the sweep grid is
  exactly the specified 1/4/16/64.
- Build cost (37.0s at k=1024, rebuilt here from scratch) is not amortised in the
  search times above.
