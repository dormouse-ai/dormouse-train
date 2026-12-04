# The five ideas worth chasing, ranked by what they would change

Written after two measurements: the loop pass has `||J|| = 1.13` (expansive), and the 2-bit
penalty is concentrated (top fifth of layers carries 74%, block 0 alone 48%). Both are
falsifiable claims with numbers; the ideas below either extend them or stand on their own.

## 1. Bits follow amplification, not importance

**Principle.** A layer's quantisation noise reaches the output multiplied by the gain
between that layer and the output. Total damage is therefore

    L ≈ sum_i A_i * delta_i(b_i)^2,   delta_i(b)^2 ∝ 2^(-2b)

where `A_i` is the squared amplification from layer `i` to the loss and `b_i` the bits
spent on it. Minimising under a byte budget `sum n_i b_i = B` gives, by Lagrange,

    b_i = 0.5 * log2(2 ln2 * A_i / lambda)

so **bits grow with the logarithm of amplification**, not with layer "importance" in the
abstract. A layer that amplifies error needs bits; a layer that damps error can go to one
bit without cost.

**Why it is new.** Uniform widths ignore amplification. Sensitivity-only allocation ignores
`J`. Nobody allocates bits by measured error gain through the stack, and we now have both
numbers on our own model.

**Test.** Measure `A_i` by perturbing one layer and reading the held-out loss change (the
same instrument as the sensitivity map); allocate at a fixed 32 MB by the formula; compare
three arms: uniform, sensitivity-only, amplification-aware. 3000 steps each.

**What it changes.** A law instead of a table: "put bits where the error is amplified".

## 2. Contraction as an architecture invariant

**Principle.** Bound `||J||` of the looped pass below one by construction, so repeated
passes become a contraction. Then a per-pass noise `delta` satisfies
`||e_L|| <= delta * (1 - c^L) / (1 - c)`: bounded, and monotone in `L`, instead of growing
as `c^L` with `c > 1`.

**Why it is new.** BitNet v2 has no loops; Huginn and Gecko have no quantisation; nobody
ties loop stability to quantisation error growth. The claim is that 2-bit weights and deep
recurrence are compatible **only** when the pass map contracts.

**Test.** Fine-tune with `loop_contract` at 0.7-0.9, measure `||J||`, then CE at 1/2/4/8
passes. Prediction: CE decreases monotonically in passes, which it does not today.

**What it changes.** Depth becomes an inference dial: one 32 MB file runs 1 pass on a phone
and 8 on a GPU, with a proof that the extra passes cannot amplify noise.

## 3. Quantisation error as a carried signal, not garbage

**Principle.** Layer `i` knows the residual `w - Q(w)` it discarded. Passing that residual
forward (delta-sigma style, `x_{i+1} = x W + r_i`) cancels first-order error instead of
accumulating it. In a loop, the residual of pass `p` becomes an input to pass `p+1`.

**Why it is new.** Error feedback is standard in fixed-point DSP and rare in LLM training;
nobody combines it with a recurrent stack, where the residual has a natural place to go.

**Test.** 3000 steps with and without; prediction `-0.02` to `-0.05` BPB at 2 bits.

## 4. A codebook embedding instead of a matrix

**Principle.** The embedding is 25% of our parameters. Storing a codebook of `K` vectors
plus one index per token turns `V*d` parameters into `K*d + V*log2(K)/8` bytes. At
`V=32768, d=576, K=1024`: 18.9M parameters (9.4 MB at 4 bits) become 0.6M parameters plus
64 KB of indices.

**Test.** Train with the codebook from step 0, compare BPB per byte on held-out text; watch
rare-token loss, which is where the approximation bites.

**What it changes.** The embedding stops being the floor of the file size, which is what
blocks anything below 2 bits per parameter today.

## 5. One file, many budgets

**Principle.** If bits follow amplification (1) and depth is a dial (2), then a single
training run can ship several products: 1-bit for the smallest, 2-bit for the default,
4-bit for the sensitive layers, 2 passes for latency and 8 for quality. The weights are the
same; only the reading changes.

**Why it is the real product idea.** Everyone else ships one model per size. A model whose
quality is a function of runtime compute, with bounded degradation, is a different object.

**Test.** Ship one checkpoint, evaluate at (1, 2, 4, 8) bits times (1, 2, 4, 8) passes, and
check that every rung is monotone in quality.

## Order

1. Contraction fine-tune (running now, 3000 steps).
2. Measure `A_i` and test the allocation formula.
3. Error feedback, 20 lines.
4. Codebook embedding, one training run.
5. The multi-budget evaluation across the winning design.

## What none of this fixes

World knowledge. A 32 MB file with a 2B-token corpus cannot answer trivia it never read;
retrieval or a bigger corpus does that, not quantisation. These ideas buy capability **per
byte and per FLOP**, not facts.
