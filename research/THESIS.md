# The one experiment worth running, and why it is ours

2026-12-05. Written after the contraction claim failed a power iteration and five 2026 papers
turned out to own the loop-mechanism space.

## What went wrong with the first framing

We claimed that a residual loop cannot contract. Rotate the Loop (2610.14030) says the
transition operator must contract. LayerNorm as Gain Control (2607.10681) says the operator
norm can exceed one while the spectral radius stays below it, and that finite-difference probes
under-estimate the norm by about 2.6x, which our own measurement then reproduced at 2.8x. On
that terrain we are fifth, at a small scale, with an unverified mechanism.

## What is actually uncontested

The field compares loops at equal FLOPs or equal tokens. It does not compare them at equal
**file size**, because nobody ships a 6.5 MB model as the product. We do.

At equal FLOPs a loop loses: 1.507 against 1.487 BPB for a 96-layer stack at 5999 steps. At
equal bytes it should win by construction, since passes cost no parameters. The interesting
question is not whether that is true but **how far it goes**: at what size and token budget
does shared depth stop beating stacked depth per byte.

## The experiment

One axis, three sizes, three seeds, equal compute per token and equal tokens:

| arm | blocks | passes | applications | file at 2 bits |
|---|---|---|---|---|
| A | 18 | 2 | 28 | 11.7 MB |
| B | 6 | 6 | 36 | 6.0 MB |
| C | 3 | 12 | 36 | 4.6 MB |
| D | 1 | 36 | 36 | 3.6 MB |

Measured on: held-out BPB, the same BPB divided by file size, and a downstream probe set.
Three seeds each. Report the curve per byte, not per parameter.

The one-seed, 1200-step version already says C beats A by 1.04 loss at 2.5x fewer parameters.
If that survives three seeds and 10k steps, the result is a measured crossover with a rule
attached: **at a fixed byte budget, spend depth on passes before width or block count.**

## Why this is defensible

- It does not claim a new mechanism. Nobody has to be wrong for it to be true.
- It is a comparison the field has not published, on an axis the field does not optimise.
- It survives the boring checks: three seeds, equal tokens, equal compute, published negative
  results, an honest note that the contraction explanation is unresolved.
- It composes with the other measurements we already have: ternary against FP4 at equal file
  size (0.12 BPB), delta experts at +4% bytes (-0.164 loss), and the sensitivity map that puts
  half the quantisation damage in block 0.

## What we will not claim

That our loop is more stable than theirs, that our mechanism is novel, that 6.5 MB beats
SmolLM2 on knowledge, or that any of this is a revolution. The claim is one sentence: **per
byte, depth sharing beats depth stacking, and here is where it stops.**
