# GQA sharpness: block-sparse attention on real GQA q/k/v (arm B rerun)

Date: 2026-12-12. Measurement only. No `src/` edits, no commit, no training.
Prototype: `tools/gqa_sharp_proto.py`. This is the decisive follow-up named in
`research/INFINITE-CONTEXT.md` section 5: arm B there ran on KDA q/k only
(logit std 0.05 to 0.07, best mass 0.359 at 8.95% scan). Here the same
question is run on real GQA q/k/v from a trained checkpoint. All numbers
below are MEASURED by the commands in section 6 unless labelled arithmetic.

## 0. Verdict

**Gate fails: 0 of 4 GQA layers pass, under both RoPE continuations tested.**
Gate: mass >= 0.99 AND relerr <= 0.01 at scanned <= 10% of past tokens with a
non-oracle selector, on >= 3 of 4 GQA layers. Best non-oracle config at
<= 10% scan captures mass 0.325 (layer 2, tiled) to 0.940 (layer 11, global).
Even the oracle selector (blocks ranked by true softmax mass, computed from
the full logits) fails layers 2, 5 and 8 at every m up to 512: mass at most
0.911, 0.959 and 0.955 at 35.95% scan.

The failure has two distinct shapes, and both matter for the 4M design:

1. Layers 2, 5, 8 are moderately sharp inside the trained 1024-token window
   (within-window top-64-token mass 0.94 to 0.98) but diffuse over a
   131k-token past (top-64 mass 0.46 to 0.62, effective participation
   255 to 1,200 tokens). Mass is spread over thousands of tokens, so no
   block selection at <= 10% scan can capture 99% of it. This is dilution,
   not a selector problem: the oracle ceiling shows it directly.
2. Layer 11 is extreme: logit std 25 to 30, effective participation about
   1.6 tokens, top-64 mass 1.000. Its mass sits in a handful of blocks and
   the oracle captures 0.997 at m=8 (7.66% scan). But the deployable
   selectors miss those blocks: mean-pooled scoring captures only 0.473 at
   m=32 under tiled RoPE (relerr 0.260). A single hot token inside a block
   does not move the block mean key enough. Under global RoPE the same
   selector reaches 0.940 at m=32 and 0.991 at m=128, but m=128 scans
   14.40% and relerr at m=32 is 0.031, so layer 11 still fails the gate.

Scoped claim: sparse selection over GQA layers at <= 10% scan is not ideal
retrieval on this checkpoint. Layers 2/5/8 need either a much larger scan
budget or acceptance of relerr 0.2 to 0.5 from missing distant evidence;
layer 11 needs a selector that can find single-token spikes (for example
max-pooled or per-token-max block scores), which no tested selector here
provides at index cost.

## 1. Extraction (method, paths, seams)

- Checkpoint: `runs/sft_posttrain_full_r2/ckpt.pt` (step 3584), config
  `configs/sft_posttrain_full.toml`. Model: 12 layers, pattern
  kda,kda,gqa tiled, so GQA layers are 2, 5, 8, 11. d_model 768, 12 query
  heads, 2 kv heads, head_dim 64, seq_len 1024, vocab 32773. State dict
  loaded strict (0 missing, 0 unexpected, verified in-script).
- Stream: `data-pretrain-bound/train.bin` (uint16 memmap, 319,775,678
  tokens), byte offset for token 200,000,000, length 131,072 tokens
  (exact source and offset; token ids verified < vocab). The sibling
  `data-pretrain-bound/heldout.bin` is 0 bytes, so there is no pretrain-bound
  held-out stream to use; the segment may overlap replay draws from SFT
  training. It is a contiguous natural stream either way.
- Forward: the 131,072 tokens ran as 128 consecutive 1,024-token windows
  through `model._hidden` on CPU (the model cannot forward longer:
  `GQA.max_seq = 1024`, `src/dormouse_train/model/gqa.py:146-151`; forward
  entry `src/dormouse_train/model/model.py:414`). KDA state resets each
  window, which is the trained regime. No model surgery: each GQA module's
  `_project` (`src/dormouse_train/model/gqa.py:189-207`, called from
  forward at `gqa.py:154`) was wrapped to record, per token, the raw
  pre-RoPE k projection and v for all tokens, and the raw q projection at
  256 sampled query positions (seed 20261212, uniform in [98304, 131072),
  actual range 98338 to 131049). Re-rotating the raw projections with the
  module's own tables reproduced `_project`'s rotated q/k with max abs diff
  0.00e+00 on the first window of every GQA layer (asserted in-script;
  call counts asserted = 128 windows per layer).
- RoPE past 1024 tokens does not exist in this model, so long-past logits
  need a stated continuation. Two are reported separately, never averaged:
  `tiled` (position mod 1024: the literal as-captured rotations concatenated
  across windows) and `global` (the same RoPE formula at absolute positions
  0 to 131071; positions past 1023 are untrained extrapolation). Logits are
  `q.k / sqrt(64)` over rotated captured projections (`gqa.py:102` scale),
  causal over the concatenated past. Captures stored as fp16 raw tensors in
  `/tmp/opencode/gqa_qkv_131k.pt` (258 MB).
- Extraction wall: 289.0 s of the first full run (843.2 s total, CPU,
  12 threads). See section 6.

## 2. Sharpness per GQA layer

Per query head, averaged over the 256 sampled queries (past 98k to 131k
tokens). Ranges are over the 12 query heads. `wt_` columns restrict the past
to the query's own 1024-token window (identical under both continuations;
this is the trained regime).

Tiled continuation (primary):

| layer | logit std | perplexity frac | eff. participation | top-64 mass | top-1% block mass | wt top-64 | wt ppl frac |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 2.852 [2.268, 3.322] | 0.045 [0.004, 0.122] | 1200 [46, 3636] | 0.466 [0.148, 0.740] | 0.419 [0.144, 0.664] | 0.940 | 0.090 |
| 5 | 4.797 [3.020, 6.949] | 0.011 [0.005, 0.025] | 255 [157, 510] | 0.464 [0.405, 0.524] | 0.405 [0.267, 0.536] | 0.981 | 0.046 |
| 8 | 3.124 [2.930, 3.371] | 0.018 [0.004, 0.034] | 342 [53, 726] | 0.621 [0.506, 0.725] | 0.592 [0.505, 0.668] | 0.962 | 0.060 |
| 11 | 25.251 [19.749, 29.822] | 0.00002 | 1.6 [1.3, 2.2] | 1.000 | 0.994 [0.986, 1.000] | 1.000 | 0.011 |

Global continuation (logit std / top-64 / top-1% block mass only; within-window
columns are continuation-invariant): layer 2: 2.709 / 0.474 / 0.496.
Layer 5: 4.531 / 0.695 / 0.623. Layer 8: 2.946 / 0.577 / 0.512.
Layer 11: 29.524 / 1.000 / 0.958 [0.766, 1.000].

Definitions: perplexity frac = exp(entropy of the full softmax weights over
the past) / past tokens. Eff. participation = 1 / sum(p^2). Top-1% block mass
= softmax mass of the top 1% of complete 64-token blocks by true block mass.
Full per-head values (48 heads x 2 continuations) are in the results JSON
(section 6). Layer 11 is not one outlier head: all 12 heads have logit std
19.7 to 29.8 (tiled) and top-64 mass 1.000.

## 3. Arm B: block-sparse vs full attention

Protocol per query head: full causal softmax over all past tokens is the
reference. Sparse attends exactly to the last 8192 tokens (window start
rounded down to a block boundary) plus the top-m distant complete 64-token
blocks, m in {0, 8, 32, 128, 512}, renormalised softmax over the attended
set. Selectors: `mean` (block score = q dot mean-pooled rotated key, exact
scan of pooled keys), `ivf` (k=128 clusters over pooled block keys per kv
head, 32 probed, candidates rescored by mean score; candidate pool is
22% to 46% of distant blocks depending on layer and continuation, scored on
top of the token scan in the table), `oracle` (blocks ranked by true softmax
block mass; ceiling only, its scoring cost is a full scan). Scanned fraction
= (window tokens + selected block tokens) / past tokens, averaged over
queries and heads. Mean scan by m: m=0: 7.21%, m=8: 7.66%, m=32: 9.01%,
m=128: 14.40%, m=512: 35.95%. Values below are mass captured / output relerr.

Tiled continuation:

| layer | selector | m=0 | m=8 | m=32 | m=128 | m=512 |
|---:|---|---:|---:|---:|---:|---:|
| 2 | mean | 0.078/0.745 | 0.179/0.587 | 0.325/0.463 | 0.586/0.266 | 0.869/0.084 |
| 2 | ivf | 0.078/0.745 | 0.176/0.589 | 0.314/0.461 | 0.549/0.291 | 0.721/0.218 |
| 2 | oracle | 0.078/0.745 | 0.383/0.566 | 0.548/0.404 | 0.728/0.216 | 0.911/0.063 |
| 5 | mean | 0.113/0.926 | 0.243/0.701 | 0.390/0.505 | 0.600/0.293 | 0.842/0.108 |
| 5 | ivf | 0.113/0.926 | 0.173/0.783 | 0.241/0.647 | 0.339/0.518 | 0.435/0.446 |
| 5 | oracle | 0.113/0.926 | 0.384/0.588 | 0.564/0.329 | 0.790/0.140 | 0.959/0.030 |
| 8 | mean | 0.111/0.902 | 0.287/0.720 | 0.486/0.486 | 0.736/0.224 | 0.927/0.058 |
| 8 | ivf | 0.111/0.902 | 0.263/0.666 | 0.405/0.506 | 0.559/0.379 | 0.632/0.339 |
| 8 | oracle | 0.111/0.902 | 0.557/0.412 | 0.715/0.243 | 0.851/0.117 | 0.955/0.033 |
| 11 | mean | 0.068/0.566 | 0.270/0.352 | 0.473/0.260 | 0.798/0.096 | 0.977/0.013 |
| 11 | ivf | 0.068/0.566 | 0.275/0.331 | 0.488/0.219 | 0.808/0.066 | 0.885/0.033 |
| 11 | oracle | 0.068/0.566 | 0.997/0.000 | 1.000/0.000 | 1.000/0.000 | 1.000/0.000 |

Global continuation, m=32 and m=128 only (mass/relerr @ scan 9.01% / 14.40%):

| layer | mean | ivf | oracle |
|---:|---:|---:|---:|
| 2 | 0.504/0.528, 0.740/0.232 | 0.490/0.544, 0.698/0.278 | 0.615/0.420, 0.799/0.184 |
| 5 | 0.378/0.815, 0.597/0.472 | 0.259/1.003, 0.391/0.746 | 0.753/0.276, 0.886/0.107 |
| 8 | 0.585/0.500, 0.780/0.224 | 0.499/0.589, 0.629/0.411 | 0.704/0.301, 0.849/0.130 |
| 11 | 0.940/0.031, 0.991/0.008 | 0.925/0.033, 0.965/0.015 | 1.000/0.000, 1.000/0.000 |

(m=0, 8, 512 rows for global are in the results JSON; gate-relevant rows are
m=32 at 9.01% and the m=128 rows already exceed the 10% scan budget.)

Notes on the numbers:

- IVF never beats exact mean-pooled scan in this measurement and is far
  behind on layers 5 and 8 at m=512, where the probed candidate pool
  (22% to 46% of distant blocks) does not contain the top-m blocks.
- Layer 11 tiled is the dissociation case: oracle mass 0.997 at m=8 proves
  the mass is block-concentrated; mean and IVF selectors reach only 0.270
  and 0.275 at m=8. Selector choice, not block granularity, is the binding
  constraint there. No max-pooled or max-sim selector was run here (task
  scope: mean/IVF/oracle); max-sim scoring is a full scan by construction.
- Relerr tracks mass closely except where values are near-uniform over the
  attended set (global m=0 rows reach relerr 1.41 to 1.58 on layers 2 and 5:
  renormalised window-only output is farther from full than the zero vector).

## 4. Gate evaluation (per layer, no averaging across layers)

| layer | tiled, best non-oracle at scan <= 10% | global, best non-oracle at scan <= 10% | oracle at scan <= 10% |
|---:|---:|---:|---:|
| 2 | mean m=32: mass 0.325, relerr 0.463 | mean m=32: 0.504, 0.528 | 0.548 / 0.615 |
| 5 | mean m=32: 0.390, 0.505 | mean m=32: 0.378, 0.815 | 0.564 / 0.753 |
| 8 | mean m=32: 0.486, 0.486 | mean m=32: 0.585, 0.500 | 0.715 / 0.704 |
| 11 | ivf m=32: 0.488, 0.219 | mean m=32: 0.940, 0.031 | 1.000 / 1.000 |

Worst layer: layer 2 under tiled continuation (best deployable mass 0.325,
relerr 0.463 at 9.01% scan). Layers passing (mass >= 0.99, relerr <= 0.01,
scan <= 10%, non-oracle): tiled 0/4, global 0/4. Required: >= 3/4.
Oracle-only passes exist for layer 11 at m=8 under both continuations
(mass 0.997 tiled, 1.000 global); oracle fails layers 2, 5, 8 at every m
tested, including m=512 at 35.95% scan. Sparse attention over GQA layers is
therefore not viable as ideal retrieval for the 4M design on this checkpoint
at a 10% scan budget. The design consequence matches
`INFINITE-CONTEXT.md` section 5: distant evidence beyond the window must be
carried by the KDA gist and/or compressed representatives with an accepted
output-error budget, not by exact block selection at <= 10% scan; and any
future selector work should target layer-11-style single-token spikes with
max-based block scores, measured against the oracle ceiling reported here.

## 5. Caveats and limits

- One checkpoint, one 131,072-token stream segment, 256 sampled queries per
  layer (same positions across layers, heads and continuations). No
  confidence intervals; per-head JSON rows allow a bootstrap if needed.
- Past range is 98k to 131k tokens by construction (query floor 98304), so
  the 8192 window alone scans 7.21% on average and m=32 sits at 9.01%: the
  gate budget is nearly spent by the window. At shorter pasts every scan
  fraction here would be larger.
- Both continuations past 1024 tokens are counterfactual (tiled concatenates
  independently rotated windows; global extrapolates RoPE). The conclusion
  does not depend on the choice: 0/4 layers pass under either, and within-window
  sharpness (continuation-free) already shows layers 2/5/8 spread mass over
  46 to 168 effective tokens inside a single 1024 window (wt ppl frac
  0.046 to 0.090), which dilutes further over a 100x longer past.
- Captures are fp16 raw projections; logits computed in fp32. Renormalised
  sparse outputs use per-block aggregates of the full softmax weights with a
  float64 stable-softmax fallback for configurations whose selected mass
  underflows float32 (layer 11, m=0 only; verified against the direct
  computation on the 16k-token smoke configuration, identical to 4 decimals).
- The stream is pretrain-bound `train.bin`, not a held-out split (the
  heldout file is empty, section 1). SFT replay may have included this
  segment; sharpness statistics are properties of the trained projections,
  not of memorisation, but a fully held-out rerun would need a real heldout
  bin of >= 131k tokens.

## 6. Commands and artifacts

From `/home/sehaxe/dormouse2/train`, CPU only (GPU hidden):

```
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=12 OPENBLAS_NUM_THREADS=12 MKL_NUM_THREADS=12 \
  .venv/bin/python tools/gqa_sharp_proto.py \
  --out /tmp/opencode/gqa_sharp_results.json \
  --save-qkv /tmp/opencode/gqa_qkv_131k.pt
.venv/bin/ruff check tools/gqa_sharp_proto.py && .venv/bin/ruff format --check tools/gqa_sharp_proto.py
```

First full run: exit 0, wall 843.2 s (extraction 289.0 s; analysis about
554 s). It produced NaN relerr on layer-11 m=0 rows only (15 of 1,560 aggregated
rows) from float32 underflow of the block-aggregate identity.
After adding a stable fallback, the analysis was rerun from the saved
capture (no re-extraction):

```
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=12 OPENBLAS_NUM_THREADS=12 MKL_NUM_THREADS=12 \
  .venv/bin/python tools/gqa_sharp_proto.py \
  --load-qkv /tmp/opencode/gqa_qkv_131k.pt \
  --out /tmp/opencode/gqa_sharp_results2.json
```

Rerun: exit 0, wall 772.6 s (slower than run 1 analysis under machine load
from other agents; wall is load-dependent). Every finite row of run 1
reproduced exactly (max abs diff 0.0 over layer rows); the 6 changed layer
rows are the previously-NaN layer-11 m=0 rows (relerr 0.566 tiled, 0.251
global). Final numbers above are from `gqa_sharp_results2.json` (0 NaN rows).
Smoke configuration (16,384 tokens, 16 queries) runs in about 50 s and was
used to validate the aggregate identity against direct sparse softmax.

Artifacts: `tools/gqa_sharp_proto.py` (new), this file (new),
`/tmp/opencode/gqa_sharp_results.json` (run 1, superseded),
`/tmp/opencode/gqa_sharp_results2.json` (final, per-head rows included),
`/tmp/opencode/gqa_qkv_131k.pt` (fp16 raw q/k/v capture, 258 MB),
`/tmp/opencode/gqa_full.log` and `gqa_full2.log` (run logs).
No `src/` files modified, nothing committed.
