# Two mechanisms that sit next to the loop

The loop gave depth without parameters and the tape gave state that grows. These two are the
same kind of move on two other axes: time, and what deserves to be stored.

## A. Multi-timescale state: time without parameters

A decay `alpha` remembers about `1/(1-alpha)` tokens. One `alpha` is one horizon; four
alphas are four horizons at once.

| alpha | horizon |
|---|---|
| 0.9 | 10 tokens |
| 0.99 | 100 |
| 0.999 | 1 000 |
| 0.9999 | 10 000 |

Cost: four copies of the state instead of one, and no extra FLOPs, because each copy is a
decay and an add over data already computed. This is the cheap half of long context: the
KV cache disappears, and the model still sees ten thousand tokens.

What it does not do: exact recall of a specific earlier token. A decayed state is a summary,
not an index. That is the tape's job.

## B. Surprise-gated writes: store what you cannot predict

Every token currently writes to the state. But 95% of tokens are predictable, and a
predictable token carries almost no information: storing it overwrites something that was
hard to learn with something that was free.

The gate is one scalar:

    write = sigmoid((surprise - tau) / T)

with `surprise` the model's own loss on the token it just predicted. Large surprise writes,
small surprise does not.

Why this is a capacity mechanism and not a trick: interference comes from overwriting. A
store that only writes on surprise keeps its stable content stable, which raises how much
distinct information the same state holds. This is the same argument as routing, applied to
time instead of parameters.

The honest complication: surprise is known only after the prediction, so the gate is causal
but sequential. Inside a chunk it cannot be computed without breaking the parallel forward.
The place it fits without that cost is the chunk-level memory: the loss over a chunk is
known at the boundary, and the write happens there anyway.

## How they compose

    state_fast   (alpha 0.9)    last few tokens, cheap local continuity
    state_slow   (alpha 0.9999) document-level summary
    tape                        exact cells, written on demand
    loop                        passes over the state, adaptive depth

The tape is what makes this different from a stack of decays: decays summarise, the tape
recalls.

## What would refute each

- Multi-timescale: if four horizons do not beat one at equal parameters on a long-context
  probe, the extra state is decoration.
- Surprise gating: if recall of facts learned early does not improve when the gate is on,
  overwriting was not the problem.
