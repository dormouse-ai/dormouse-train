# The technologies, each one explained

Everything below is either **measured** (a number from a run in this repository), **implemented**
(the code runs and a test covers it, but no quality number exists), or **design** (an idea with
no code). Nothing is described as better than it has been measured to be.

---

## 1. Depth sharing — three blocks, twelve passes

**What it does.** The stack is three transformer blocks. Instead of adding layers, the same three
blocks run twelve times over the hidden state. Parameters stay at three blocks; compute is twelve
passes.

**Why it matters.** The file stays small while the number of sequential operations per token
grows. At 2 bits a block costs bytes; a pass costs nothing but time.

**Measured.** Heldout cross-entropy at 1/2/4/8 passes: 5.2319 / 5.0165 / 4.8815 / 4.8424, i.e.
−4.1% / −6.7% / −7.4% against one pass. This was measured before the configuration bug in §8, so
it describes the residual form.

**Cost.** Twelve passes cost about twelve times the compute of one. Measured throughput: 12 176
tok/s for twelve passes against 24 253 tok/s for one.

**The honest limitation.** At equal FLOPs, stacking 96 distinct layers beat 12 layers × 8 passes,
1.487 against 1.507 BPB. Looping is an economy of *bytes*, not of *compute*.

---

## 2. Per-pass supervision

**What it does.** Every pass is asked to predict the token itself, not just the last pass. The
loss is the mean over passes, not the sum.

**Why it matters.** Through a deep loop the gradient to the early passes decays; a direct loss on
each pass gives every pass its own signal, so no pass can hide.

**Measured.** Before the fix in commit `545066e` the pass losses were summed, which made them
weigh six times the main objective: the run's loss started at 96 and heldout BPB did not move
for 96M tokens. After averaging, the loss starts at 13 and falls normally.

**Cost.** One extra head call per supervised pass, no parameters.

---

## 3. Staggered targets (implemented, unmeasured)

**What it does.** Pass `p` is asked for the token `p` steps ahead instead of the same next token.

**Why it matters.** Without it every pass solves the identical problem and the second pass
re-derives what the first already answered.

**Status.** Implemented with a ramp (the horizon grows over training) and a weight that grows for
later passes. One 3000-step attempt made learning worse, so it ships **off**. No quality number
exists.

---

## 4. Scan — a pass per slice, carrying the state

**What it does.** The window is cut into `loop_passes` slices. Pass `p` reads slice `p` and the
KDA state is carried forward. Each token is still seen once, so the cost stays one pass per
token, while the model's memory of the document is constant in its length.

**Why it matters.** This is the only mechanism here that gives something stacking layers cannot:
a document longer than the window, at O(1) memory.

**Measured.** BPB 1.663 at step 3000 against 1.647 for one pass and 1.662 for twelve identical
passes, so quality is at parity on short windows. Throughput **32 150 tok/s**, which is 1.33× the
one-pass model and 2.6× the twelve-pass loop, because shorter slices suit the KDA kernel.

**Carry probe.** Replacing the first slice with noise moves the later-slice loss by +0.576 on the
scan and +5.296 on the one-pass control: the carry is real, and it is partial.

**Cost.** No parameters. One pass of compute per token.

---

## 5. Factored token table

**What it does.** The 32 768 × 768 table is replaced by 32 768 × 128 plus 128 × 768.

**Measured.** The table falls from 16.78M parameters to 4.29M, and the freed parameters went into
the body: 9.1M to 17.8M at a *smaller* file (8.56 MB to 7.44 MB). The model with the larger body
was 0.112 BPB ahead of the old one at 19k steps.

**Why it matters.** The table was 65% of the parameters and learned one vector per token. This is
the cheapest capacity move in the project.

---

## 6. Ternary weights from scratch

**Measured.** At equal file size and equal tokens, dense ternary beat FP4 by 0.12 BPB (1.3423
against 1.4648) because two bits buy about twice the parameters. Ternary SQNR is 6.45 dB with an
MSE-optimal threshold against 5.03 dB with BitNet's mean-absolute-value threshold, and the
Lloyd-optimal bound is 6.53 dB, so the threshold is within 0.08 dB of optimal.

**What it does not do.** It does not make the model smaller per parameter than two bits, and it
does not recover bf16 quality on its own.

---

## 7. Delta experts

**What it does.** Thirty-two rank-32 corrections to a shared base, chosen per token.

**Measured.** At equal compute, 3 blocks × 12 passes with 32 experts: loss 6.126 against 6.290
without, −0.164 for +4% bytes. One seed only.

---

## 8. The defect that invalidated the earlier numbers

Thirteen `ModelConfig` fields had no parser. The configuration asked for the skip-free loop,
per-pass supervision, the spectral cap, self-distillation, the contract, residual stopping, the
Lipschitz probe, stagger, its ramp, late weighting, the agreement stop, the scan and the Krylov
step; the model trained without them. On top of that, the extra passes called the residual block,
so `loop_form = "pure"` never applied to passes 2..K.

**Consequence.** Every measurement taken before commit `09a664e` describes the residual loop
without per-pass supervision. The skip-free claim was never tested until the fix.

**The guard.** `tests/test_config_keys.py` writes a TOML, loads it, and compares every field
against the value it asked for.

---

## 9. What the skip-free form does when it is finally on

**Measured.** It collapses. On the checkpoint at step 48 000 the hidden state was constant across
positions (cross-token std ≈ 0.0), passes 2..12 differed by 6e-8, and one token won every
position. The one-traversal input gain was 0.0017.

**Fix and result.** Normalising the state between passes keeps it alive (std 0.35) and the model
then learns, but four times slower: BPB 2.295 against 1.662 for the residual form at the same
steps. The gap did not close.

**Conclusion.** A map with no identity path either collapses or is trained too slowly to pay.

---

## 10. Krylov loop (implemented, measured once)

**What it does.** `h ← h + γ·(B(h) − ⟨B(h), ĥ⟩·ĥ)`: the component of the update along the state is
removed, so a pass cannot re-derive a direction the state already has. The norm is preserved.

**Measured.** BPB 2.122 at step 3000 against 1.647 for one pass. Better than both skip-free forms,
worse than the residual.

---

## 11. Tape

**What it does.** A bank of cells written and read by content between passes, so intermediate
results do not have to live in the `d_model` numbers of the state.

**Measured separately.** A one-GRU controller with a 256-cell tape copies strings to four times
its trained length: 100% exact at 32, 82.4% at 64, after a 4–16 length curriculum. Reverse fails
at 0% at every length, so the skill is scan-and-emit, not general tape reasoning.

**In the model.** Wired and off by default. No quality number.

---

## 12. Adaptive computation

**What it does.** The number of passes becomes a decision rather than a constant: a learned
halting head, a residual-norm stop, and an agreement stop on the cosine between consecutive
passes.

**Status.** Implemented, inference-only, all off by default. No quality number. The agreement
stop is validated to be in (0, 1] because a smaller value exits on the first pass.

---

## The optimal recipe

The measurements point at one arrangement, and it is not "loop more":

| use | form | why |
|---|---|---|
| short context, training and inference | **one pass** | best BPB per unit of compute: 1.647 at 24 253 tok/s |
| documents longer than the window | **scan** | parity BPB at 32 150 tok/s, and memory constant in length |
| long documents plus recall | **scan + tape** | the tape holds what the state cannot |
| adaptive depth | **off until measured** | every form that added passes lost to one pass at 3000 steps |

Twelve identical passes are not in the recipe. They cost 2.6× the scan for the same quality.

## What this buys against a model five times larger

The claim that is defensible: **quality per megabyte**, not quality overall. 17.8M parameters in
7.44 MB is 2.4M parameters per MB; SmolLM2-135M at bf16 is 0.5M per MB. On heldout BPB on our own
corpus we are far behind a model trained on 2T tokens, and saying otherwise would be a lie. What
is measurable is where the same file size lands, and that is the comparison worth publishing.

## What must be measured next

1. The pass curve on a converged model, after the fixes: 1/2/4/8/12 passes.
2. Recall on 16k documents: a fact at the start, the question at the end, scan against one pass.
3. The same heldout BPB per megabyte against SmolLM2-135M and Qwen2.5-0.5B on one shared corpus.
