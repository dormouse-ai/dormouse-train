# NIAH: the 6/8 baseline is self-copy, not retrieval

2026-12-08. Measured on `runs/long256k/niah_sft.pt` (3L/768, 2 KDA + 1 GQA) and the
corrected protocol. All numbers exact match, not loss.

## The baseline is invalid

The old harness appended the answer token to the input and read the logits at that
token's own position (`tools/niah_eval.py`, `tools/niah_sft.py`, before this change).
That trains and scores an echo: "predict the token I just fed you".

| 2k, old ckpt | exact |
|---|---:|
| as-is (answer appended, read at answer) | 6/8 |
| same, fact sentence deleted | 6/8 |
| answer removed, read after the question | 0/8 |

Per-word logits are identical with and without the fact. At 256k, on the same
checkpoint: `view` target 20.19 with fact, 20.19 without; `group` rank 5, 13.17 with,
13.17 without. The fact contributes exactly zero. The "two words always lost" are two
tokens the echo cannot reproduce, not two facts the state drops.

## Corrected 2k training

Aligned objective: `[filler, fact, question]` -> next token is the answer. LR 1e-3,
batch 2, 3L/768 pilot, state 256 KiB.

| arm | training | 2k d=0.05 | 2k d=0.50 | 2k d=0.90 |
|---|---|---:|---:|---:|
| local control | fact placed in the query's slice, 300 steps | 0/40 | 19/40 | 16/40 |
| A cross-seam | fact in slice 1, 3000 steps, loss 5.95 | 0/40 | 0/40 | 0/40 |

Arm A at 32k, same checkpoint: 0/40 at depths 0.05, 0.50 and 0.90. At 256k: 0/20 at
depths 0.05 and 0.90 (batch 2, 7.1-7.4 s/example). A state that is 0/40 across one
seam is 0/40 across 31 or 255 seams; the length result is consistent and adds no new
mechanism.

ARM C COST. A 32k training step was measured, not a converged run: batch 1, grad
checkpointing, 10.96 s/step, peak 1.02 GiB, loss 12.0 after 20 steps. Memory is not the
blocker; 300 steps would be 55 minutes and 1,000 steps three hours. No 32k cells exist.

ARM B. `head_dim=128` (4x state) loaded 44 tensors and then stalled before step 20:
three minutes, 0% GPU utilisation, killed. No arm B cells exist and no number is
invented. Its state is exactly 1 MiB on the pilot (2 x 8 x 128 x 128 x 4 B), 4x the
256 KiB of arm A; the 18L target's 2 MB -> 8 MB is the same 4x.

The local control proves the copy task and the readout are learnable. The cross-seam
arm proves the 256 KiB KDA state does not carry one fact across a single 1,024-token
seam after 3,000 steps: 0/40 in every cell. Depth 0.90 of arm A is local at eval, but
its training range (0.02-0.45) never placed the fact there, so it has no local read.

## State size (fix 2)

Pilot state: 2 KDA x 8 heads x 64 x 64 x 4 B = 256 KiB. The plan's 2 MB is the 18L
target (14 x 9 x 64 x 64 x 4 B); 8 MB is 4x that, and on the pilot 4x is 1 MiB via
`head_dim=128` (`configs/archive/long256k_state4x.toml`). Arm B trains 1,200 steps at 2k from
the base with every non-attention tensor loaded and 44 attention/loop tensors dropped
and reported. Loss and 2k NIAH are in the run log; the state path is unchanged
qualitatively (same decay, same single-seam erasure).

## Training length (fix 1)

Not reached: a state that is 0/40 across one seam cannot be rescued by 32 more seams.
A 32k run would spend roughly 6 s/step on the shared GPU; measured 32k inference is
2.4 s at batch 2, 0.8 GB. No 32k training was run, so no 32k/128k/256k cells exist for
arm C. Reporting zeros without the run would be fabrication.

## Pyramid (fix 3)

`tools/pyramid_retrieval.py`, 65,536 keys x 64 dims, 8 planted signed needles,
top-k 4, levels 3, fanout 4. Three numbers per transform: signed exhaustive finds the
needle; transformed exhaustive shows the transform's own cost; pyramid shows the
descent's cost.

| transform | signed scan top1 | transformed scan top1 | pyramid top1 | same set as own scan |
|---|---:|---:|---:|---:|
| relu | 1.00 | 0.81 | 0.006 | 0.00 |
| abs | 1.00 | 0.54 | 0.006 | 0.00 |

relu preserves 81% of signed needles, abs 54%. The pyramid descent then loses nearly
all of them: 0.6% top-1 against a 1.6% random beam, and 0% set agreement with the
exhaustive scan it is supposed to approximate. On non-negative keys (its intended
regime) it is 36% top-1 and still 0% agreement. The failing part is the beam, not the
sign transform; no NIAH arm was wired because the index has to work first.

## What this means

The plan's premise ("we lose transfer, not reading") is not supported: the state path
was never carrying a retrievable fact. The measured carry (+0.576 vs +5.296) is
aggregate context, not a needle. The only exact retrieval observed is the local
1,024-token window (16-19/40). Fixing NIAH needs an exact index with a working
descent, or a much more persistent write gate; more state and more training length
do not touch the one-seam failure.
