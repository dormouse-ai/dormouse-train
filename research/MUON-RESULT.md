# Muon fused fp32 kernel and BPB gate

2026-12-27, `wt-v3`, RTX 5070 Ti 16 GB, torch 2.15.0+cu132, Triton 3.9.
Config `configs/650m_moe_latent_gqa.toml`, 200 steps, seed 7, 16 heldout eval batches.
Gate runs use a frozen source snapshot (`/tmp/opencode/muon_gate/snap/src`) so other
agents' concurrent edits cannot move the baseline between arms.

## Fused kernel

`src/dormouse_train/optim/muon_triton.py` batches Muon matrices by original `(r, c)`
shape and processes chunks through one fixed set of fp32 Triton kernels:

- momentum update + spectral-bound row-norm reduction in one fused pass;
- block power iteration (`NS_BLOCK=4`, 3 iterations) with the block stored `[4, c]`;
- Newton-Schulz on the short side `m=min(r,c)`: symmetric rank-k Gram (`G=A A^T`,
  upper triangle computed and mirrored), symmetric `P=bG+cG^2`, and `A'=aA+PA` in
  the epilogue; tall original `[n,m]` matrices read/write without a transpose copy;
- spectral scaling is one reciprocal `scale_copy` kernel (division in the matmul
  epilogue was ~19x slower on the wide expert shape);
- `colrow` and the decayed parameter write are two passes over a chunk-sized work
  buffer. Chunk workspaces are bounded (~0.19-0.28 GiB total) and reused.

Parity: two-step GPU parity test in `tests/test_muon.py` (2-D small shapes + 3-D
experts) and a wider real-shape suite pass at relative error ≤1e-5 (worst observed
6.6e-8); CPU fallback keeps the reference path.

## BPB gate

Gate runs use the frozen snapshot; the same-snapshot `adamw8bit` bf16 graph baseline
is **2.6837 BPB** (the 2.658-2.665 reference predates other agents' concurrent edits).
Aligned shadow control (`adamw8bit`, fp32 shadow, eager) is **2.6920 BPB**.

| arm | lr_muon | shadow | betas (Muon AdamW) | BPB | Δ vs bf16 base | Δ vs fp32 base | step med, s | peak GiB |
|---|---:|---|---|---:|---:|---:|---:|---:|
| adamw8bit, bf16, graph | - | bf16 | (0.9, 0.999) | 2.6837 | 0 | +0.0083 | 0.194 | 7.34 |
| adamw8bit, fp32, eager | - | fp32 | (0.9, 0.999) | 2.6920 | +0.0083 | 0 | 0.455 | 11.58 |
| muon, seed 7 | 4e-6 | fp32 | (0.9, 0.95) | 3.0061 | +0.3224 | +0.3141 | 0.764 | 13.05 |
| muon, seed 7 | 1e-5 | fp32 | (0.9, 0.95) | 2.9346 | +0.2509 | +0.2426 | 0.807 | 13.05 |
| muon, seed 7 | 2.5e-5 | fp32 | (0.9, 0.95) | 2.8875 | +0.2038 | +0.1955 | 0.760 | 13.05 |
| muon, seed 7 | 5e-5 | fp32 | (0.9, 0.95) | 2.8728 | +0.1891 | +0.1808 | 0.754 | 13.05 |
| muon, seed 7 | 1e-4 | fp32 | (0.9, 0.95) | 2.8667 | +0.1830 | +0.1747 | 0.754 | 13.05 |
| muon, seed 7 | 2.5e-4 | fp32 | (0.9, 0.95) | 2.8652 | +0.1815 | +0.1732 | 0.757 | 13.05 |
| muon, seed 7, betas aligned | 2.5e-4 | fp32 | (0.9, 0.999) | 2.8530 | +0.1693 | +0.1610 | 0.754 | 13.05 |

The sweep is monotone improving up to the upper edge 2.5e-4; aligned AdamW-arm betas
(0.999) recover 0.0122 BPB but leave the arm +0.169 BPB behind the fp32 baseline.
Shadow confound is +0.0083 BPB (fp32 vs bf16 baseline), an order of magnitude smaller
than the Muon gap. 3D-experts-to-AdamW ablation OOMs on this card: full fp32 AdamW
moments for 566M expert elements add 4.5 GiB over Muon's fp32 momentum; the first
attempt failed inside backward with 21.6 MiB free, and a retry with halved chunk
workspaces still OOM'd (73.5 MiB free, 40 MiB requested) inside FLA backward.

Seeds 8 and 9 at best lr 2.5e-4 (default betas): **2.8430** and **2.8729** BPB
(seed 7 2.8652). Mean over three seeds **2.8604 BPB** (sample σ ≈ 0.0155,
range 2.8430-2.8729). Δ vs same-snapshot fp32 baseline = **+0.1684 BPB**;
vs bf16 baseline = **+0.1767 BPB**.

## spectral_bound vs SVD on real momentum

After 3 real training steps (`/tmp/opencode/muon_gate/bound_check.py`, 16 experts):
`spectral_bound` is an accurate σ_max lower estimate; 5-step Newton-Schulz is not the
thin SVD polar on these rank-rich momentum matrices (parity is against the reference
Muon, not exact SVD):

| momentum slice | n | σ_max / bound median | bound / σ_max max | polar rel err | polar cos |
|---|---:|---:|---:|---:|---:|
| 2D (1280,1280) | 1 | 1.00497 | 0.99505 | 0.945 | 0.328 |
| 2D (1280,192) tall | 1 | 1.00059 | 0.99941 | 0.279 | 0.972 |
| 2D (192,1280) wide | 1 | 0.99999 | 1.00001 | 0.644 | 0.784 |
| 2D (20,1280) | 1 | 1.00020 | 0.99980 | 4.5e-6 | 1.000 |
| 3D (64,1024,192) experts | 16 | 0.999978 | 1.00005 | 0.818 | 0.590 |
| 3D (64,192,1024) experts | 16 | 0.999972 | 1.00004 | 0.787 | 0.627 |

Bound error is ≤0.5% (fp32 roundoff can put `bound/smax` at 1.00005).

## Profile

Same-session benchmark on the 650M Muon model (random grads, median of 3):

| part | old torch, ms | fused, ms |
|---|---:|---:|
| NS matmuls + poly elementwise (old) / `_syrk`+`_ns_apply`+`_poly` (new) | 331.0 + 81.2 = 412.2 | 163.7 + 133.1 + 33.0 = 329.8 |
| transpose `.contiguous()` | 7.7 | 0 (read/write tall layout in place) |
| spectral bound family | 61.3 | 65.7 (`_sb_y` 56.6, `_sb_bt` 8.3, rest 0.8) |
| momentum + decay + update | 32.8 | 14.0 (`_momentum_row_norms`) + 5.0 (`_scale_copy`) + 16.4 (`_col_norms` 2.9 + `_row_update` 13.5) |
| AdamW arm | 11.2 | 8.4 |
| host gaps / launches | ~49.8 (22k launches) | small, ~1.5k launches (31 per chunk × 50 chunks) |
| **optimizer step** | **584.95 ms** (profile) / 676.8 ms same-session wall | **449.7 ms profile / 425.7 ms same-session wall** |
| gate full training step (200-step median) | 0.892 s (prior gate) | 0.754-0.780 s (seed 7/8) |

Same-session speedup old→fused was 1.59x (676.8→425.7 ms); against the earlier
585 ms optimizer profile it is 1.30x (585→449.7 ms). `_syrk` is the slowest kernel
(5.3 TFLOP/s vs 13.1 TFLOP/s for `_ns_apply`) because `tl.trans` on the Gram
operand converts layout; fixing that is the main remaining win. Peak allocated VRAM
is 13.05 GiB in the Muon fp32 gate (workspaces are bounded ~0.2-0.3 GiB total).

## Verdict and risks

**Verdict: FAIL.** Best default-betas lr in the grid is 2.5e-4 (upper edge):
3-seed mean **2.8604 BPB**, Δ **+0.1684** vs the aligned fp32-shadow AdamW8bit
baseline (2.6920) and **+0.1767** vs bf16 graph baseline (2.6837). Aligning
AdamW-arm betas to 0.999 recovers 0.0122 BPB (2.8530, seed 7) but still misses the
gate by >0.16 BPB. The fused kernel gives a real optimizer speedup (1.3-1.6x vs old
Muon, 0.892→0.75-0.78 s full step) but not enough to license a +0.005 BPB exception:
Muon is still slower than adamw8bit graph (0.194 s/step), has higher peak VRAM
(13.05 vs 7.34 GiB), and the BPB gap is 30x the +0.005 allowance.

Risks / limits:
- 200-step heldout gate only; best lr sits at the sweep's upper edge, so >2.5e-4 is
  untested here (prior gate's 0.01/0.02 were worse, but a nearby optimum could exist).
- 3D-expert ablation (experts -> AdamW arm) could not run: fp32 AdamW moments for
  566M expert elements add 4.5 GiB and OOM on the 16 GB card even with halved
  workspace; no 2D-only BPB number exists.
- Muon bf16 shadow is refused by `config_validate`; shadow alignment was done by the
  fp32-shadow AdamW8bit control (+0.0083 BPB confound, much smaller than +0.17).
- Same-snapshot baseline is 2.6837, not the 2.658-2.665 reference from the earlier
  tree: other agents edited model code concurrently, so comparisons use this frozen
  snapshot across all arms.
- `spectral_bound` is accurate (≤0.5% vs SVD) but real momentum polar deviates
  strongly from thin SVD polar (cos 0.33-0.97); parity is with the existing Muon
  reference (≤1e-5), not with an exact polar.
- Fused path handles fp32 contiguous CUDA matrices with dimensions ≤2048; other
  dtypes/layouts fall back to the torch path. Workspaces stay cached on the optimizer.

Files: `src/dormouse_train/optim/muon_triton.py:50-505` kernels,
`muon_triton.py:576-790` plan/run, `src/dormouse_train/optim/muon.py:226-320` wiring,
`tests/test_muon.py:337-398` tests, `pyproject.toml:92` mypy override.
