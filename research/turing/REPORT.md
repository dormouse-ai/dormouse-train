# A one-layer tape machine generalises beyond its training length

2026-12-05. The controller is a single GRU cell (one layer), the memory is a 256-cell tape
with read/write heads, and the task is copying a random string.

## Results

Trained on a curriculum of lengths 4-16, evaluated greedy on exact match:

| length | exact match |
|---|---|
| 8 | 100% |
| 16 | 100% |
| 32 | 100% |
| 64 | 82.4% |

Without the curriculum, trained only on length 8: 100% / 39.5% / 0% at 8 / 16 / 32.
The curriculum moved the horizon from 2x to 4x, and the 32 result is exact.

## Why this matters

A transformer with fixed depth and a fixed window cannot copy a string longer than its
window at any parameter count: the computation is bounded. A tape removes the bound, and
this is the first measurement on our stack where a one-layer model beats what depth alone
can do.

It is also the smallest model in the project: one GRU cell, a 256-cell tape, about 200k
parameters in total.

## What is not shown

- One task (copy), one seed. Sort, reverse and arithmetic are untested.
- The controller is a GRU, not a block from our stack; nothing here says the tape helps
  language modelling.
- 64 is 4x the largest training length, not unbounded.

## Negative results, same protocol

| task | 8 | 16 | 32 | 64 |
|---|---|---|---|---|
| copy | 100% | 100% | 100% | 82.4% |
| **reverse** | **0%** | **0%** | **0%** | **0%** |

Reversal needs the controller to find the separator, then walk the tape backwards, a direction
switch the copy task never requires. 4000 CPU steps were not enough for it to learn the
switch at all, so the length-generalisation result is **task-specific**, not a general
capability of the tape.

This matters for the claim: what generalised in the copy run is a scan-and-emit loop, not
"reasoning on a tape". A reverse or sort result is required before the mechanism can be
described as general.
