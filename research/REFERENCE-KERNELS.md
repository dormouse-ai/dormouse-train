# Reference kernels

2026-12-08. Every kernel this project publishes gets a reference written from the
formula, not from a previous run of the same kernel. A golden hash of our own output is
a regression test, not a reference: it proves the kernel still does what it did, not that
what it does is the mathematics.

The references live in `tests/test_reference_kernels.py`. GPU rows skip on a CPU host.
`make check` runs the CPU rows; the GPU rows need a card and Triton.

## What each row measures

| kernel | reference, written from | tolerance | measured max deviation | state |
|---|---|---|---:|---|
| KDA chunk scan | `S_t = (I - β_t k_t k_tᵀ) diag(α_t) S_{t-1} + β_t k_t v_tᵀ`, `o_t = S_tᵀ q_t`, plain loop in numpy fp64 | 1e-5 rel | **3.7e-16** (output), **4.7e-16** (state) | pass |
| ternary matmul | `x @ (scale · code)ᵀ` in fp64, code unpacked to `{-1,0,+1}` | 1e-5 rel | **1.1e-7** | pass |
| nvfp4 quantise | E2M1 grid enumerated as midpoints `(l_i + l_{i+1})/2`, e4m3 `amax/6` scale with the `2^-9` floor | exact code, 1e-5 value | **0 code mismatches**, **0.0 value error** | pass |
| fused Adam | `torch.optim.AdamW(fused=False)` stepped on the same fp32 parameters | 1e-4 rel | **2.9e-7** | pass |
| pyramid descent | exhaustive top-1 in fp64 | exact position, 1e-5 score | **8/8 exact** (dense 4096 × 64); score error **1.1e-16** | fixed |
| RMSNorm | `x / sqrt(mean(x²) + eps) · g` in fp64 | 1e-6 rel | **1.2e-7** | pass |
| RoPE | `cos/sin(pos · base^(-2i/d))` and the pair rotation in fp64 | 1e-6 rel | **6.7e-8** (cos), **3.7e-8** (sin), **0.0** (rotate) | pass |
| KV cache | one cached token at position t against a full forward over `0..t` | 1e-5 rel | **9.2e-8** after fix; **3.3e-3** before | fixed |

## Which tests failed before the fix

Only two kernels were wrong on this checkout. The other six rows are reference coverage,
not bug catchers: their kernels already matched the formula, and the tests are there to
catch a future regression. The nvfp4 row first failed on a test-side indexing bug
(`torch.index_select` was handed a uint8 index); once the harness was corrected, the
kernel's nibbles matched the grid exactly on the unmodified kernel. That is recorded
here rather than claimed as a kernel failure.

1. `test_pyramid_dense_descent_matches_exhaustive_top1` — **0/8** top-1 before the fix.
2. `test_pyramid_eight_leaf_descent_matches_exhaustive` — the beam returned leaf 5
   (score 1.60); the exhaustive top-1 is leaf 0 (score 2.00).
3. `test_kv_cache_step_rebuilds_the_full_attention` — first step off by **3.3e-3**
   relative (**1.55e-2** absolute) before the fix.

The nvfp4 test first failed on a test-side indexing bug (`torch.index_select` was handed
a uint8 index), not on the kernel; after the harness was corrected the nibbles matched
exactly. That is recorded here rather than claimed as a kernel failure.

## The pyramid: the exact line

Pre-fix `model/pyramid.py`:

```
113        keep = min(self.fanout, scores.shape[1])
114        _, positions = scores.topk(keep, dim=-1)
...
131            keep = min(self.fanout, child_scores.shape[1])
132            _, picked = child_scores.topk(keep, dim=-1)
```

The descent kept `fanout` candidates at every level, chosen by the max-pooled dot
product. That number is only an **upper bound** on each child's leaf score. Dropping a
node because `fanout` other nodes have a larger bound is not justified: the dropped
node's leaves can still be the best leaves. Line 132 is where it happens for the
eight-leaf case; line 114 is the same truncation at the coarsest level.

Trace, 8 leaves, fanout 2, spans 2/4/8, query `(1,1)`:

| span-2 parent | leaves | pooled score (bound) | best leaf below |
|---|---|---|---:|---:|
| 0 | `[1,1]`, `[0,0]` | 2.0 | **2.0** |
| 1 | `[1.5,0]`, `[0,1.5]` | 3.0 | 1.5 |
| 2 | `[1.6,0]`, `[0,1.6]` | **3.2** | 1.6 |
| 3 | `[1.55,0]`, `[0,1.55]` | 3.1 | 1.55 |

The level-1 beam keeps parents 2 and 3 (bounds 3.2, 3.1) and drops parent 0, whose
*leaf* 0 is the exhaustive winner at 2.0. The child scores at that level are
`[p0=2.0, p1=3.0, p2=3.2, p3=3.1]`; `topk(2)` at line 132 returns indices 2 and 3.

The same thing happens at the coarsest level on dense keys: 64 top blocks, `keep=4`,
and the best leaf's block is usually not in the top four bounds. Measured on the
4096 × 64 dense case: 0/8. This is the 0.6% in the verification framework, from the
beam, not from the sign transform.

### The fix

`search` is now best-first branch-and-bound over the same tree. A node is expanded only
while its pooled bound can still beat the k-th leaf already found; a leaf's bound is its
exact dot product. That makes the top-k exact by construction. The heap is keyed on
`(-bound, level, index)` and the comparison count is reported in `stats`.

Cost is now data-dependent, and the honest number matters:

| input | exact search scores | exhaustive leaf scores |
|---|---:|---:|
| 65,536 keys, one planted peak (16 dims) | **1,036** | 65,536 |
| 4,096 dense keys × 64 dims, 8 queries | **43,480** (5,435/query) | 32,768 |

On a planted peak the max bound prunes 98% of the tree. On dense Gaussian keys the bound
is loose: the exact walk costs about 1.3× a leaf scan, because it also scores the
internal nodes. The pyramid is therefore correct but **not** the 40-comparison mechanism
the class docstring claimed; `TwoLevelIndex` (`model/ivf.py`) remains the cheap
approximate index. The docstrings in `pyramid.py` were corrected to say this.

The existing test `tests/test_pyramid.py::test_leaf_rescoring_recovers_a_leaf_the_last_pool_dropped`
asserted that the default descent *drops* the needle and `rescore_leaves=True` recovers
it. With an exact descent that assertion encodes the bug, so it was replaced by
`test_the_exact_descent_recovers_a_leaf_the_beam_dropped`, which asserts the needle is
returned with its exact score. `rescore_leaves` was removed: with an exact search it has
no meaning.

## The KV cache: the off-by-one

Pre-fix `model/decode.py:351`:

```
self.pos.fill_(seq - 1)
```

`prefill` has consumed positions `0..seq-1`, so the first `step` writes the newly
sampled token at `seq`, not at `seq-1`. Writing at `seq-1` overwrote the prompt's last
key and attention saw `prefix[:-1] + token` instead of `prefix + token`. Fixed to
`self.pos.fill_(seq)`. `tools/decode_bench.py::verify` compares the step to the full
history and was measuring this gap; `tools/decode_regress.py` was not, because it only
compares decode against decode.

## What the references do not cover

- **KDA**: the eager chunk core (`_chunks`). The FLA Triton backend is covered by
  `tests/test_kda_fla_parity.py`, which skips here because `dormouse_kernels` and `fla`
  are not installed. This row is the chunk form's algebra, not the fused kernel.
- **fused Adam**: this checkout has no project fused Adam. The row tests PyTorch's
  `AdamW(fused=True)` against its unfused path, which is the only fused Adam present.
  The project's own fused optimizer is `AdamW8Bit(mode="triton")`, a different algorithm
  (int8 moments), covered by `tests/test_eightbit_arms.py`.
- **nvfp4**: the forward activation quantiser (`lowbit_mm.quantise`). The gradient shift
  path in `fp4_bwd.py` and the `weight_pack` layout are not referenced here.
- **RMSNorm**: the eager `fused.norm` path, because `dormouse_kernels` is not installed.
  The Triton `rmsnorm` kernel has its own GPU parity tests in `tests/test_fused.py`,
  skipped for the same reason.
- **ternary**: `packed.ternary_matmul` (the packed GEMV). The dense `ternary_linear`
  `_scaled_mm` path is a different kernel and is not referenced here.

## Run

```
cd train
PYTHONPATH=src uv run --no-sync python -m pytest tests/test_reference_kernels.py -q
```

GPU rows need `torch.cuda.is_available()` and Triton; they skip otherwise.

The targeted run is green (16 tests). The full suite in this working tree is not: it
has pre-existing failures unrelated to these rows (`MoDBlock` has no `mlp` in
`test_adaptive.py`, several tests request `DORMOUSE_KDA_FLA=1` without
`dormouse_kernels`, and a CUDA illegal access in `test_graph.py` poisons the context for
the GPU tests that follow). Those need their own fix; they are not evidence about the
kernels in this file.
