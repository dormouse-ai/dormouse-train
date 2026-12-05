# State of the project, 2026-12-05

Everything below is measured on our own runs. No citation stands in for a number.

## The architecture we are actually training

```
3 shared blocks (d=512, KDA/KDA/GQA) x 12 passes, skip-free window
+ 32 delta experts (rank 32)
+ per-pass supervision, Lipschitz calibration 0.9
+ ternary weights, factored FFN rank 256
= 25.8M params, 6.5 MB at 2 bits, ~1.0 GFLOP/token
```

Run: `runs/v2_sparse`, 2B tokens, 20k tok/s, ~24 hours.

## Measured results

### Depth sharing at equal compute

36 block applications per token, 1200 steps, same data:

| config | params | file | loss |
|---|---|---|---|
| 18 blocks x 2 passes | 46.6M | 11.7 MB | 7.33 |
| 6 blocks x 6 passes | 23.9M | 6.0 MB | 6.369 |
| 3 blocks x 12 passes | 18.3M | 4.6 MB | 6.290 |
| 1 block x 36 passes | 14.5M | 3.6 MB | 6.50 |
| 3x12 + 32 delta experts | 19.1M | 4.8 MB | 6.126 |

Sharing depth wins early, and one block at 36 passes is within 0.2 of the best at a third
of the parameters. Caveat: 1200 steps measures convergence speed as much as final quality.

### v2 against the 106M flagship at equal compute and equal tokens

| | 106M | v2 25.8M |
|---|---|---|
| block applications/token | 28 | 36 |
| param-applications/token | 111M | 113M |
| file | 26 MB | 6.5 MB |
| BPB at ~63M tokens | **1.383** | **0.877** |
| BPB at ~70M tokens | — | 0.839 |

The smaller model is half a BPB better at equal compute, and its context is shorter (2048
against 8192), which makes the comparison conservative. It is 27% through its budget.

### Contractive loop

| attempt | norm of one pass |
|---|---|
| residual, baseline | 1.135 |
| learned gate x0.7 | 1.102 |
| per-weight spectral cap | 1.106 |
| pure outer write | 1.099 |
| skip-free window, cap 0.9 | **1.001** |

Held-out CE by pass count on a 12k-step model: 5.2319 / 5.0165 / 4.8815 / 4.8424 at
1 / 2 / 4 / 8 passes. Monotone, diminishing after two.

At equal FLOPs a 96-layer dense stack beat 8 passes: 1.487 against 1.507 BPB at 5999 steps.
The loop's case is equal bytes, not equal compute.

### Tape

One GRU cell plus a 256-cell tape, copying random strings:

| training | length 8 | 16 | 32 | 64 |
|---|---|---|---|---|
| length 8 only | 100% | 39.5% | 0% | — |
| curriculum 4-16 | 100% | 100% | **100%** | **82.4%** |

A fixed-depth model cannot copy a string longer than its window at any parameter count.

### Sparsity

32 delta experts at rank 32: +4% bytes, same compute, loss 6.290 -> 6.126 at 1200 steps.
At 10x capacity ratio the same active compute would buy 1B total parameters.

### Ternary against FP4 at equal file

1.3423 against 1.4648 BPB at 32 MB: 2-bit weights with twice the parameters beat 4-bit
weights with half.

## What is implemented but not measured

- Pass attention (our AttnRes): a pass reads the whole trajectory.
- Random depth per step: the model learns every budget from 1 to 12.
- Loop self-distillation: the settled pass teaches the earlier ones.
- Lipschitz calibration: keeps the measured map at or below the target.

## What is proposed

- Our mHC analog: doubly-stochastic mixing across passes.
- Cheap width: dense blocks only where the sensitivity map says the damage lives, low-rank
  elsewhere (4x cheaper than dense at d=2048, 5x dearer than Monarch).
- Evolution on post-training: rejection sampling with exact checks, plus evolving the
  compute policy (which pass count solves the task).

## Loop mechanisms, measured at 3000 steps (baseline 1.8854)

| arm | BPB | speed | verdict |
|---|---|---|---|
| pass attention | 1.8692 | -19% | better per step, loses per second |
| pass mixing (mHC, 144 numbers) | 1.9015 | ~0% | worse |
| per-pass scale and bias | 1.8981 | ~0% | worse |
| mixing + modulation | 1.8880 | ~0% | level, within noise |

At equal wall-clock the baseline wins: 714 extra steps at its slope reach 1.8145 against
1.8692 for pass attention. None of the four per-pass mechanisms pays for itself at this
scale. The plain skip-free loop with per-pass supervision remains the best form.

That is a useful null: the loop's weakness was contraction, not missing per-pass machinery.
