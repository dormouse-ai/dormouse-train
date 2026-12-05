# Correction: the measured "contraction" was under-sampling

2026-12-05, after `tools/jacobian_norm.py` gained power iteration.

## What we claimed

That the skip-free loop has a one-pass Jacobian norm of 1.001, and that contraction is why
extra passes help.

## What a power iteration says

On the live 25.8M checkpoint (`runs/v2_sparse`), 256 tokens, block map over the loop window:

| measurement | value |
|---|---|
| random finite-difference probe, 12 directions | 1.000 |
| power iteration on JVP, block map alone | **2.770** |
| power iteration on JVP, with the gate write | **1.194** |

Power iteration on Jacobian-vector products converges to the top singular value, which is the
operator norm. The random probe under-samples that direction by a factor of 2.8, almost exactly
the 2.6x under-estimate reported independently in 2607.10681 for finite-difference Lipschitz
probes.

So the skip-free pass is **not** contractive by operator norm. The gate damps the block map
from 2.77 to 1.19, which is the real effect we were seeing, and it stops short of one.

## What still stands

The pass curve on a 12k-step skip-free model: cross-entropy 5.2319 / 5.0165 / 4.8815 / 4.8424
at 1 / 2 / 4 / 8 passes, against a residual model that regresses from two passes to four. The
quality result is measured and unchanged.

## What is now unexplained

Why it improves. Candidates:

1. The spectral radius is below one even though the norm is above it, which is possible for
   non-normal matrices and is the explanation offered by 2607.10681. We have not measured the
   eigenvalues; power iteration on JVP cannot.
2. Per-pass supervision, not the loop form, is what makes extra passes useful. The decisive
   A/B is the skip-free form with and without `loop_loss_weight`, which we have not run.
3. The gate write itself acts as a damping schedule that the optimiser tunes.

Until one of these is ruled out, the honest claim is empirical: skip-free passes help at this
scale, and the contraction explanation is not established.
