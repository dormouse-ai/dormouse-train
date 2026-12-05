# Contractive loops: the result, and what would refute it

Written 2026-12-05, after four attempts to make the loop contractive and one to make it
monotone. Numbers are from our own checkpoints, not from papers.

## The claim

> A residual loop cannot be made contractive, because its pass map is `I + J_branch`. A
> loop whose window is a pure map (`mlp(norm2(attn(norm1(x))))`) can, and once it does,
> held-out loss falls monotonically with the number of passes.

If that holds on a long run, it explains why every published looped model reports a gain at
two or three passes and a loss beyond: they are all residual.

## Evidence so far

### Contraction attempts

| what was changed | `||J||` of one pass | verdict |
|---|---|---|---|
| baseline, residual window, 2 passes | 1.135 | expansive |
| `loop_contract = 0.7` on the learned gate, 3000 steps | 1.102 | the optimiser absorbs a constant |
| spectral cap 0.95 on every looped weight, 2000 steps | 1.106 | weights are bounded, the map is not |
| pure outer write (`h = block(h)`), cap 0.9, 1500 steps | 1.099 | the blocks still carry identity |
| **skip-free window** (`run_pure`), cap 0.9, 1500 steps | **1.001** | at the boundary |

The last row is the only one that moved the number, and it moved it by removing the
identity term, not by damping.

### Depth scaling

Same checkpoint, held-out windows, `tools/pass_sweep.py`:

| passes | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| skip-free loop | 6.6031 | 6.5499 | 6.5410 | **6.5390** |
| residual loop (earlier, 62k-step model) | — | 5.3001 | 5.3393 | — |

The residual loop gets *worse* from 2 to 4 passes; the skip-free loop keeps improving, with
diminishing returns after two.

## What is still weak

- The monotone run is 1500 steps of a 12-layer, 384-wide model: the total gain is 0.064 CE,
  about 1%. It must hold at 10k+ steps and at 106M parameters.
- `1.001` is not `< 1`. Tightening the cap to 0.8, or normalising the block's output by a
  measured Lipschitz constant, is the next step.
- The tape result (100% at 8 symbols, 39.5% at 16, 0% at 32) is one task, one seed.

## How to refute it

- If a long skip-free run shows a flat or rising pass curve, the monotone claim dies.
- If `||J||` cannot be pushed below one by any weight-level means, the "contractive" part is
  aspirational and only the monotone part survives.
- If a residual loop matches the skip-free one at 8 passes, the mechanism is not the form.

Each of these is one run. That is the point of writing it down.

## The equal-FLOPs answer, and it is not flattering

A 12-layer skip-free loop at 8 passes was run against a 96-layer dense stack with one pass,
same data, same tokens, same step count. The dense arm has eight times the parameters and
the same per-token compute; the loop arm has eight times the iterations.

| steps | loop, 8 passes | dense, 96 layers | winner |
|---|---|---|---|
| 1999 | 2.09 (interpolated) | **1.987** | dense |
| 3999 | 1.79 | **1.761** | dense |
| 5999 | 1.507 | **1.487** | dense |

At equal compute the parameters win, by about 0.02 BPB. That is the honest result and it
matches the literature: loops lose at iso-FLOPs.

What survives is the other comparison, which is the one that matters for our product: at
equal **file size** eight passes cost nothing extra, while eight times the layers cost eight
times the bytes. A 26 MB loop and an 8x larger dense model are the same compute per token,
but only one of them fits the constraint we chose.

So the loop is not a way to beat a bigger model at equal compute. It is a way to spend a
fixed byte budget on computation instead of on weights. The equal-parameter result already
showed that (loop2 beat dense by 0.06 BPB at equal tokens), and the depth curve shows passes
keep paying while the map stays contractive.
