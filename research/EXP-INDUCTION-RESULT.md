# EXP-INDUCTION-RESULT (induction-bias attention prior)

Date 2026-12-22. Verdict: **KILL** (copy-accuracy gate passes, BPB gate misses by 0.0064 bits at 4000 steps; gate is AND).

## Mechanism

In every attention head, additive logit bias:

```
score(t, j) += beta_h * 1[j < t and x_{j-1} == x_t]
```

`beta_h` is a learnable scalar per layer x head (8 layers x 8 heads = 64 extra params), initialized at 1.0, trained with the rest of the model. Bonus is strictly `j < t`; normal causal attention remains `j <= t`. `x_{j-1}` comes from the shifted input tokens; `j = 0` has no predecessor and never receives a bonus. Assertion checks in selftest cover strict causality, AR causality with the bias, beta gradient, and that beta changes logits.

## Artifacts / commands

```bash
cd /home/sehaxe/dormouse2/wt-v3
.venv/bin/python tools/induction_screen.py --selftest
.venv/bin/python tools/induction_screen.py --arms baseline,induction --steps 4000 \
  --batch 32 --seed 0 --beta_init 1.0 --log_every 500 \
  --json_out research/EXP-INDUCTION.json
```

- `wt-v3/tools/induction_screen.py` -- reuses `blockdiff_screen.py` AR skeleton, data loader, optimizer schedule, eval; adds `InductionLM`/`InductionLayer`, copy probe, selftest.
- `wt-v3/research/EXP-INDUCTION.json` -- full results (3.5 KB).
- Selftest output: `selftest OK: strict causal indicator, AR causality, beta grad, bias effect`.
- No checkpoints written; no commits.

## Setup

- Data: `train/data-bytes-v3/train.bytes`; heldout `eval-contract-heldout.bytes`,
  601,600 scored bytes (2350 windows x 256 target bytes, 128 B context).
- Model: byte vocab 257, 8 layers, d=512, 8 heads, ff=2048, K=16; AR 383-token
  windows (128+256-1). Baseline 25,445,888 params; induction 25,445,952 (+64 beta).
- Training: batch 32, 4000 steps both arms (equal steps and equal FLOPs apart from
  the negligible O(B*H*L^2) bias add), AdamW lr 1.5e-3, warmup 100, cosine to
  1.5e-4, wd 0.05, grad clip 1.0, bf16 autocast, seed 0, same windows/order.
- GPU protocol: 402 MiB used before start, one process, 683 s total wall for both arms.
- Copy/induction probe: 128 sequences, each `W W` with K=64 unique random bytes
  (uniform permutation), input length 127; scored positions i=K..2K-2 in the second
  copy (8064 positions), top-1 accuracy and CE. Chance accuracy = 1/256 = 0.0039.

## Results

| arm | params | train_s | heldout nats/B | heldout BPB | probe acc | probe nats/B | probe BPB |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 25,445,888 | 234.2 | 1.196983 | **1.726882** | 19.37% | 6.6472 | 9.5899 |
| induction-bias | 25,445,952 | 441.0 | 1.187571 | **1.713303** | 34.97% | 5.0130 | 7.2322 |
| delta (ind - base) | +64 | +1.88x | -0.009412 | **-0.013579** | **+15.60 pp** | -1.6342 | -2.3577 |

Recorded AR baseline in `EXP-BLOCKDIFF-ar.json` is 1.727364 BPB; this rerun got
1.726882 (0.00048 bit lower). Against the recorded baseline the induction delta is
-0.01406 bits, still short of the gate.

Learnable beta after 4000 steps: min 0.521, max 2.110, mean 1.106. Layer means
(range 0.87-1.63) show the bias was retained and strengthened in middle layers
rather than optimized away.

## Gate

Required: `BPB <= baseline - 0.02` AND copy accuracy > baseline.

- BPB gate: threshold 1.706882 (vs rerun baseline); induction 1.713303 ->
  **MISS by 0.006421 bits** (delta -0.013579, not <= -0.02).
- Copy-accuracy gate: 19.37% -> 34.97% (+15.60 pp) -> **PASS**.

Combined AND gate -> **KILL**.

## Not done / caveats

- Only one beta initialization (1.0) tested; no sweep over beta_init, frozen-beta
  control, zero-beta ablation, or per-head vs single-shared-head distinction.
- Single seed (0); no other heldout sets, no second training length to see whether
  the BPB gap closes with more steps.
- Probe is synthetic unique-byte `W W` sequences only; no natural-text copy or
  NIAH-style probe, no attention-mass measurement of which heads used the bias.
- Equal training **steps/FLOPs**, but induction arm wall time is 1.88x baseline
  because attention is materialized manually instead of SDPA; no speed optimization
  of the bias path.
- No checkpoints saved, per protocol; no BPE-level test.
