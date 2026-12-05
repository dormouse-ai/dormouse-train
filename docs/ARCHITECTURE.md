# Architecture

Every number here was measured in this repository. A result is stated with the run that
produced it, and claims that were retracted stay visible.

## The released model

`configs/masterpiece.toml` is the model this release documents.

| property | value |
|---|---|
| blocks | 3 shared: KDA, KDA, GQA, `d_model=768`, `head_dim=64` |
| loop | 12 passes over the whole stack, `loop_no_skip=true` |
| supervision | every pass carries the next-token loss, `loop_loss_weight=0.5` |
| capacity | 32 delta experts, rank 32, top-1 routing |
| storage | ternary weights at 2 bits, FFN rank 256, token table rank 128 |
| parameters | 17,787,075 stored |
| file | 7.44 MB at 2 bits, including 3% for scales and container headers |
| context | 2,048 tokens |
| vocabulary | 32,768 tokens |

The loop is the capacity. The same three blocks run 12 times, so one token sees 36 block
applications while the file holds one copy of each block. Delta experts are low-rank
corrections on the shared weights, not a separate FFN per expert. `Block.run_pure` drops
the residual identity inside the looped window, so the repeated map is
`mlp(norm2(attn(norm1(x))))` rather than `x + branch(x)`.

`python -m dormouse_train.model.bits configs/masterpiece.toml` prints the parameter buckets
and the file size for any config, before training starts.

## Why share depth

36 block applications per token, 1200 steps, same data:

| config | parameters | file | held-out loss |
|---|---|---|---|
| 18 blocks x 2 passes | 46.6M | 11.7 MB | 7.33 |
| 6 blocks x 6 passes | 23.9M | 6.0 MB | 6.369 |
| 3 blocks x 12 passes | 18.3M | 4.6 MB | 6.290 |
| 1 block x 36 passes | 14.5M | 3.6 MB | 6.50 |
| 3 x 12 + 32 delta experts | 19.1M | 4.8 MB | 6.126 |

Sharing depth wins at equal block applications, and adding delta experts buys capacity for
about 4% more bytes at the same compute. Caveat: 1200 steps measures convergence speed as
much as final quality. The released model uses a wider block than this sweep.

## The pass curve

A 12-layer skip-free run with per-pass supervision, 12k steps. Held-out cross-entropy in
nats per token:

| passes | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| CE | 5.2319 | 5.0165 | 4.8815 | 4.8424 |

Monotone, with diminishing returns after two passes. The earlier residual loop did not show
this: it got worse from two passes to four (5.3001 to 5.3393 on a 62k-step model). The
difference between the two curves is the result the loop work was after.

## Ternary against FP4 at equal file

At a 32 MB file budget:

| weights | parameters at 32 MB | held-out BPB |
|---|---|---|
| ternary, 2 bits | 2x | **1.3423** |
| FP4 (E2M1), 4 bits | 1x | **1.4648** |

The 2-bit arm stores twice as many parameters in the same file and wins by 0.12 BPB. This
is one comparison at one budget, not a scaling law. It says that at a fixed byte budget,
more ternary parameters beat fewer 4-bit parameters for this model and corpus.

## The contraction claim, retracted

We claimed that one pass had operator norm 1.001 and that contraction explained the pass
curve. The 1.001 came from a random finite-difference probe over 12 directions. Power
iteration on Jacobian-vector products tells a different story, measured on the live 25.8M
checkpoint (`runs/v2_sparse`), 256 tokens:

| measurement | value |
|---|---|
| random finite-difference probe, 12 directions | 1.000 |
| power iteration on JVP, block map alone | **2.770** |
| power iteration on JVP, with the gate write | **1.194** |

Power iteration converges to the top singular value, which is the operator norm. The random
probe under-sampled that direction by a factor of 2.8, close to the 2.6x under-estimate
reported independently in 2607.10681 for finite-difference Lipschitz probes.

So the skip-free pass is not contractive by operator norm. The gate damps the block map
from 2.77 to 1.19, and stops short of one. The 1.001 operator-norm claim is retracted.

The pass curve above still stands. Why it improves is open. A spectral radius below one
without a norm below one is possible for non-normal maps, and power iteration on JVPs
cannot measure eigenvalues. Per-pass supervision rather than the loop form may be the cause.
The decisive A/B, the same skip-free model with and without `loop_loss_weight`, has not
been run.

## Equal FLOPs

A 12-layer skip-free loop at 8 passes against a 96-layer dense stack at one pass, same
data, same tokens, same steps:

| steps | loop, 8 passes | dense, 96 layers | winner |
|---|---|---|---|
| 1999 | 2.09 | **1.987** | dense |
| 3999 | 1.79 | **1.761** | dense |
| 5999 | 1.507 | **1.487** | dense |

At equal compute the parameters win by about 0.02 BPB. The loop is not a way to beat a
larger model at equal FLOPs. Its case is equal file size: eight passes cost no extra bytes,
while eight times the layers cost eight times the file. A 26 MB loop and an 8x larger dense
model have the same compute per token, and only one of them fits the byte budget.

## What these numbers do not support

- No capability claim. The last SFT checkpoint scored at chance on MMLU, ARC-Easy,
  HellaSwag, and OpenBookQA, and 2% on GSM8K. It did not emit EOS. SFT on a checkpoint that
  has seen 4.7 tokens per parameter shapes behaviour; it does not create knowledge.
- The depth table is a 1200-step comparison. It shows convergence speed at that budget.
- The pass curve is one model at one scale. It is not a scaling law.
- The equal-file ternary result is one comparison. The damage from 2-bit weights is
  concentrated, not uniform: 74% of it sits in the top fifth of the sensitivity map and
  48% in block 0. A different allocation could change the comparison.
- The loop's advantage at equal bytes is measured at small scale. The largest loop run is
  25.8M parameters and 25% through its token budget.

Source notes: `research/STATE.md`, `research/loops/CORRECTION.md`,
`research/tsct2/09-contractive-loop.md`, and `research/night-2026-12-05.md`.
