# Where the revolution actually is

Written 2026-12-05, after a day of measurements. Six ideas, each with the evidence we already
have and the one experiment that decides it. Nothing here is a promise.

## The metric we can win

Not MMLU. Not general knowledge. **Intelligence per byte and per FLOP.** Every competitor
optimises for capability at any cost; we are forced to optimise for capability per
megabyte, and that pressure produces mechanisms they never build.

| axis | their cost | our cost |
|---|---|---|
| weights | 150 GB (400B at 3 bit) | 26 MB (106M at 2 bit) |
| knowledge | inside the weights, millions of GPU-hours | a file, hundreds of dollars |
| depth | fixed, paid in parameters | adaptive, paid per token |
| state | KV cache, linear in context | constant (KDA) + tape |

## The six ideas

### 1. Depth as computation, not parameters

**Claim.** A residual loop cannot contract (`J = I + J_branch`), so every published looped
model gains at 2-3 passes and loses beyond. A skip-free window can contract, and then extra
passes keep improving.

**Evidence.** `||J||` 1.135 -> 1.001 by removing the identity term; held-out CE
6.6031 -> 6.5499 -> 6.5410 -> 6.5390 at 1/2/4/8 passes, where the residual loop reversed
(5.3393 at 4 passes against 5.3001 at 2).

**Decides it.** A 12k-step run showing a monotone pass curve at 106M, plus a multi-step
task where pass@1 rises with passes.

### 2. A tape, because a fixed state is a finite automaton

**Claim.** No amount of looping over 576 numbers computes an algorithm whose length grows;
a tape does, with no new parameters.

**Evidence.** One GRU controller plus a 256-cell tape: 100% exact copy at length 8, 39.5% at
16, 0% at 32, trained only on 8.

**Decides it.** Generalisation to 4x the trained length on copy, sort and addition.

### 3. Interference, not bits, is the capacity limit

**Claim.** 106M parameters at 2 bits hold 26.5 MB = 26 500 kbit; a fact costs ~32 bits, so
the theoretical ceiling is 6.6M facts. Dense superposition reaches 10-30% of it (the Hopfield
bound); routing raises the fraction by giving different data different weights.

**Evidence.** Not yet measured on our model; the arithmetic and the bound are standard.

**Decides it.** A synthetic fact-recall curve: train on N facts, measure recall against N,
for a dense base and for 32 rank-32 delta experts at equal file size (+5.6% bytes). If the
knee moves 3x, the claim holds.

### 4. Knowledge is a file we produce

**Claim.** A 32 MB model cannot hold a million facts; a 32 MB model plus a 64 MB library can,
and the library costs $120-800 to generate, not millions of GPU-hours.

**Evidence.** Arithmetic only: 1M pairs at 400 tokens = 400M tokens; index at 64 B/pair is
64 MB.

**Decides it.** Retention on 10k generated facts after retrieval-SFT: if the model answers
60-80% with a citation, the mechanism works and scales.

### 5. The model teaches itself across passes

**Claim.** The settled pass is a teacher for the earlier ones, with no external model: same
weights, a KL between passes. Inference can then stop earlier for the same quality.

**Evidence.** Implemented (`loop_self_distill`), not yet trained.

**Decides it.** Same pass-sweep quality at half the passes.

### 6. Throughput is a research lever, not housekeeping

**Claim.** 23k tok/s is 2B tokens/day = 19 tokens per parameter. With batch 2, fused
elementwise and no Python in the step, 35-55k tok/s is 3-5B/day, which turns a 2B pilot into
a 20B run in a week.

**Evidence.** Batch 6 gave 28.9k tok/s on the dense arm; the fused kernels exist unwired;
the step profile shows 30% elementwise and 38% host time.

**Decides it.** A 12-point benchmark of batch x width x length, then a measured step.

## Order

1. **Speed first** (batch, fused norm, host overhead): it multiplies every other result.
2. **Delta experts**: the cheapest capacity lever, +5.6% bytes for 32 specialisations.
3. **Fact-recall experiment**: decides whether interference is the real wall.
4. **Knowledge file**: 10k facts, index, retrieval-SFT, retention measured.
5. **Loop at 12k steps**: the monotone curve at a real budget.
6. **Tape at 4x length**: the algorithmic claim.

## What would make us wrong

- Pass curve flat at 12k steps: idea 1 loses its product value, keeps its explanation.
- Fact-recall knee does not move: interference is not the lever, capacity per byte is fixed.
- Retention below 40%: the library does not work at 100M, and knowledge stays out of reach.
- MFU stuck at 25%: the 20B run takes three weeks and the whole plan stretches.
