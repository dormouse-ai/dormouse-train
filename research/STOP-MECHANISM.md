# Stop mechanism: the tied row can pass the rank gate, but not cleanly

10.12, answers the demo's blocking question. Script: `tools/stop_mechanism.py`. Runs:
`runs/stop_mech/`. Base `runs/train138m/ckpt.pt`, corpus `data-merged/{train,heldout}.bin`,
`tokenizer32k_special.json`, id 32770 = `<|end|>`. No commit. `train/checkpoint.py` was
being edited by another agent during these runs, so the tool loads the weights directly
with `torch.load(..., weights_only=True)` instead of `train.checkpoint.load`.

## 1. Is the end of a turn in the frozen base?

Every assistant turn (1,803 train / 138 heldout) measured with a 256-token window ending
at the stop position; h is after the final norm. Logistic probe, standardised on train,
heldout accuracy:

| probe | vs random positions | vs user/system ends (same token, masked) |
|---|---:|---:|
| linear on h (768 dims) | **99.64%** | **99.69%** |
| linear on `h @ b.T` (128 dims, the exact `embed.a` row class) | **98.91%** | **99.69%** |
| nearest centroid | 5.8% | -- |

The base sees a *random* row for ids 32768-32770 (they did not exist at pretraining), and
still carries the turn-end direction in b's row space. Information is there.

## 2. Training the five rows

Frozen body, only `embed.a[32768:32773]` trainable, AdamW, cosine 1e-2 -> 1e-4 over 3,000
steps, batch 2 x 256, eval every 100 on all 138 held ends. `rank` below is competitors
above 32770 over all 32,773 ids, so rank 0 = rank 1; `top1` is the fraction of ends won.

Seed 0 (`runs/stop_mech/seed0.jsonl`, best `seed0_best.pt` step 700):

| step | 0 | 100 | 200 | 400 | **700** | 1000 | 1500 | 2000 | 2500 | 3000 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mean rank | 1536.9 | 1.71 | 0.71 | 0.27 | **0.072** | 0.12 | 0.12 | 0.09 | 0.10 | 0.10 |
| top1 | 0 | .529 | .580 | .732 | **.928** | .884 | .877 | .913 | .899 | .899 |
| row norm | 1.00 | 2.34 | 3.23 | 4.74 | **6.16** | 7.11 | 7.96 | 8.30 | 8.42 | 8.44 |

Seed 1 (`seed1.jsonl`; shared card, stopped after step 1,100/3,000): 3117 -> 2.86 (100) ->
0.54 (200) -> 0.40 (400) -> **0.217 at 700 (top1 .783)** -> 0.42 (1,100). Same shape:
fast rise, then oscillation, no 138/138. The gate is **not met** by the specified training
in either seed. The persisted `seed1_best.pt` is step 400 (rank 0.399); the step-700
weights were lost when the run was stopped.

## 3. Why it stalls

Seed-0 best, held ends: base max logit median 9.04, p90 13.47, max 13.84. Trained 32770
logit median 14.12, max 16.52. Ten of 138 ends lose to base id 93; the worst margin is
-2.65 nats. The correct ceiling is `||a_row|| * ||h @ b.T||` (a row lives in b's 128-dim
row space; `||a||*||h||` is not reachable): median 182.8 at `||a||=6.16`, max 247.3, above
the base max at 100% of ends. Scale is not the cap; direction is.

Scaling the trained row:

| scale | row norm | ends won | content false stops (500 held pos) |
|---:|---:|---:|---:|
| 1.00 | 6.16 | 128/138 | 2.0% |
| 1.25 | 7.70 | 136/138 | 6.6% |
| **1.50** | **9.24** | **138/138** (min margin +2.35) | **13.8%** |
| 2.00 | 12.32 | 138/138 | 28.4% |

A direction fitted directly to separate ends from content (logistic on the 128-dim
projection) reaches 138/138 only at row norm ~177 with 3.8% content false stops; at norm
118 it gets 137/138 and 2.0%.

## Verdict

The mechanism is the tied 32770 row of `embed.a`. It can pass the rank gate: same learned
direction, row norm 9.24, 138/138 held ends. But at that norm it emits 32770 above the
base max at 13.8% of heldout content positions; the CE optimum (norm 6.16) is 128/138 at
2.0%. One fixed 128-dim direction cannot both clear every turn-end threshold and stay
silent mid-turn. Not a scale or information limit. Untested alternative: a free 768-dim
head, where the unconstrained probe is 99.6%.
