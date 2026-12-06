# Self-distillation with loops: what the passes can teach each other

A loop gives one model several chances at the same token. That is a free teacher: the later pass
has seen more computation than the earlier one, and the difference between them is a signal the
model can learn from without any external model, label, or reward.

This note sets out what is already in the code, what is worth building, and what would count as
evidence.

## What exists

`loop_self_distill` is a coefficient on the model. When it is non-zero, the last pass's output is
treated as a target for the earlier passes: the earlier pass is trained to match the settled
judgement of the last one. It is implemented, tested, and **never measured**. In every run so far
the coefficient was zero, and until commit `09a664e` the field was not even parsed from the
configuration file.

## Three forms, in order of how much they cost

### 1. Last pass teaches earlier passes (already written)

The final pass produces a distribution; earlier passes are trained toward it with a temperature.
The intuition: pass 1 is a fast guess and pass 12 is a considered answer, and the gap is the
lesson.

**Cost.** One extra cross-entropy per supervised pass. No new parameters.

**What could go wrong.** If the last pass is worse than the first, the model is taught its own
mistakes. That is measurable: on our loop, heldout cross-entropy at 1 pass is 5.2319 and at 8
passes 4.8424, so the later pass is better on average, but not necessarily on every token.

### 2. The model teaches itself on data it chose

The model samples answers on unlabelled text, keeps the ones it is confident about, and trains on
them. With loops there is a cheaper version: run the same document at 8 passes and at 2 passes,
keep the tokens where the 8-pass answer is much more confident, and train the 2-pass model to
match. That is distillation from a more expensive version of itself, and it needs no teacher.

**Cost.** Two forwards per batch, one of them at the higher pass count.

**Why it might pay.** At inference we want to run the cheap configuration. If the expensive one
is reliably better on some tokens, the cheap one can learn those tokens instead of paying for
them at inference.

### 3. The model writes the training data it is missing

The version with the most upside and the most risk: the model generates questions from a document,
answers them at high pass count, keeps the answers it can verify against the document text, and
trains on those pairs. Verification is free here because the answer must appear in the passage.

**Cost.** Generation is the expensive part: 8 samples per prompt at 35k tokens/s is minutes per
thousand prompts, not hours.

**The risk.** Collapse. A model trained on its own output narrows: diversity falls, the same
phrases reappear, and the measured failure mode is a rise in repetition rather than a fall in
loss. The guard is a fixed heldout set the model never generates from, plus a repetition rate
tracked every round.

## What the loops specifically add

Without loops, self-distillation needs two models or two checkpoints. With loops it needs one
model and two pass counts, which is a knob. That is the whole advantage, and it is real: the
teacher and the student share every parameter, so there is no capacity gap to explain away and no
extra memory.

It also gives a clean way to measure whether depth is doing anything. If the 8-pass answer is not
better than the 2-pass answer on a token, self-distillation from it teaches nothing, and the
experiment fails for a reason we can see.

## The decisive experiment

Train three arms from one checkpoint on the same data:

| arm | objective |
|---|---|
| A | plain next-token, 12 passes |
| B | plain next-token plus last-pass distillation at 0.1 |
| C | plain next-token plus distillation from an 8-pass forward into a 2-pass forward |

Measure: heldout BPB at 2 and 12 passes, the repetition rate on a fixed prompt set, and whether B
and C beat A at *equal inference cost*. The last column is the only one that matters: if arm C
matches arm A while running 2 passes instead of 12, that is a 6× inference saving from self-
distillation alone.

## What would refute it

- B or C worse than A on heldout BPB at every pass count.
- C matching A but only because both are equally bad, i.e. the 8-pass forward was not better to
  begin with.
- Repetition rising while BPB falls: the classic collapse, and a stop signal.

## Status

Design. Nothing in this note has been measured; `loop_self_distill` exists and is off. The
experiment above is the cheapest version that could be believed.
