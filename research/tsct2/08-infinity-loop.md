# The infinite loop, and where knowledge actually lives

Two questions, one document: can depth become unbounded for free, and can facts stop
competing with reasoning for the same parameters.

## Part 1. Depth

### What was measured

| checkpoint | `||J||` of one pass |
|---|---|
| ternary, 62k steps | 1.135 |
| bf16 flagship | 1.191 |
| ternary after 3000 steps with `loop_contract=0.7` | 1.102 |

The pass map is expansive: a perturbation grows 10-19% per pass, so a second pass buys
almost nothing (`loop2` gave +1% CE), a fourth is worse than a second, and no gate setting
fixes it. The `loop_contract` experiment is the proof: multiplying a **learned** gate by 0.7
let the optimizer grow the gate by the inverse factor, and the norm moved by 0.03.

### What depth buys

A model with `L` effective layers can perform about `L` sequential operations per token.
That, not knowledge, is what separates a model that computes from one that pattern-matches:

| task | sequential steps | 20 layers (today) | 80 layers (8 passes) |
|---|---|---|---|
| two-digit addition | 4-8 | enough | enough |
| three-digit multiplication | 20-40 | **not enough** | enough |
| sort ten numbers | 25-40 | **not enough** | enough |
| ten-hop question | 20-30 | **not enough** | enough |
| 50-step algorithm trace | 80-120 | not enough | not enough |

Our model sits at 20 effective layers. Arithmetic and multi-hop are out of reach by
construction, which is the honest explanation for GSM8K near zero at this size.

### What convergence means

If the pass map contracts with constant `c`, the residual after `L` passes decays as `c^L`:

| `c` | passes to 1% residual | steady-state noise amplification |
|---|---|---|
| 0.9 | 44 | 10x |
| 0.8 | 21 | 5x |
| 0.7 | 13 | 3.3x |
| 0.5 | 7 | 2x |

So "128 passes" is not 128 units of intelligence: after `log(0.01)/log(c)` passes the state
stops changing. The resource is **adaptive** compute, not unbounded repetition: easy tokens
converge early and pay nothing, hard tokens pay until the residual is small.

### What is implemented

- `model/quant.py`, `model/lowbit.py` - ternary, binary and FP4 weight arms.
- `model/hbit.py` - BitNet v2 activation path (Hadamard + INT4) with a counter.
- `train/spectral.py` - per-matrix spectral cap on the looped blocks, applied after each
  optimizer step, which is the precondition for contraction.
- `tools/jacobian_norm.py` - the measuring instrument, forward-only because the backward
  through the KDA scan is non-finite even where the training loss stays finite.
- `configs/archive/train_tsct_spectral.toml` - the run that tests whether the cap moves `||J||`
  below one on a real checkpoint.

### What comes next

1. Measure `||J||` after the spectral run; the target is <= 0.95.
2. If it holds, replace the fixed two passes with a fixed-point solver (Anderson
   acceleration) and a residual-based stop; the model then decides its own depth.
3. Backward through the fixed point by the implicit function theorem, or the cheaper
   phantom gradient over the last few steps, which already removes the activation memory
   (16.6 GB for 30 layers becomes 0.07 GB for the point itself).

## Part 2. Knowledge

### The information floor

Weights at 2 bits hold `8B` parameters for a file of `B` bytes. At 32 MB that is 128M
numbers. A fact needs at least an address and a value; even at two bytes per fact the whole
file could hold 16M facts with no room for the model that uses them. There is no quantiser,
distillation or architecture that beats that accounting: knowledge is not compressible into
a fixed file beyond a small constant.

The measured version of the same statement: our 2B-token corpus is 9.1 GB of text. We
store it in 32 MB. That is 284x compression, and it works only because most of the corpus is
redundant. A new fact, with no redundancy, costs its own bytes.

### The split that works

| what | where | size | why |
|---|---|---|---|
| how to reason, format, refuse, call tools | weights | 32 MB | reused on every token, needs to be fast |
| what is true | index | 1-4 GB | grows with the corpus, read once per query |

Arithmetic: a passage of 100 tokens compressed to 64 bytes means a 1.3 GB index recalls the
whole 2B corpus, and a 4 GB index recalls 6.25B tokens. The index is 40x the file and holds
200x the text, and it lives in RAM, not in the download.

### What the model must learn

Retrieval at 100M fails when the model cannot use a passage it is given (naive RAG failed in
85-100% of cases for small models in our earlier survey). So the training objective changes:
the model learns to **read and cite**, not to memorise. That is a smaller capability than
world knowledge and a much cheaper one.

### What is not a solution

- more tokens at fixed parameters: helps up to a point, then the file is the limit;
- distillation from a larger teacher: moves style and procedure, not facts, into 128M
  numbers;
- bigger vocabulary or embeddings: changes the constant, not the order.

## The two together

Depth gives sequential computation (reasoning steps) without parameters. An index gives
facts without parameters. Neither competes with the other for the same bytes, which is why
the combination is the honest route to a useful 32 MB model:

```
weights 32 MB   reasoning, format, tools
index   1-4 GB  facts, quoted with a source
depth   2-44 passes  as many sequential steps as the token needs
```
