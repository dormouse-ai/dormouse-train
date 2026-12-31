# EXP-BLOCKDIFF-RESULT (L3 Block-diffusion screen)

Date 2026-12-21. Verdict: **FAIL / DROP** (BPB gate missed by a wide margin at equal training FLOPs).

## Files

- `wt-v3/tools/blockdiff_screen.py` — standalone prototype (torch only):
  - `ar` mode: causal LM next-token CE.
  - `bd` mode: BD3-LM-style block diffusion. 128-byte clean context + 256-byte
    target, block-causal clean pass -> per-layer K/V; noisy pass predicts masked
    targets attending to clean blocks before own block + noisy own block.
    Boundary-aware learned position-within-block embedding (`bpos_emb`),
    RoPE, RMSNorm, MASK id 256, vocab 257. Loss per BD3-LM Eq. 8
    (linear schedule, weight `1/t`): `sum(CE * mask / t) / L_tgt`.
    ELBO eval: 8-point Gauss-Legendre quadrature over `t in [0,1]` with weight
    `1/t`; `BPB = nats / ln 2`.
  - `--selftest`: checks AR causality + BD clean-prefix/no-leak invariants
    (clean future, noisy future/previous leak == 0; clean previous and noisy own
    block are used). Output: `selftest OK: AR causal, BD clean-prefix/no-leak invariants, K=1 elbo sample 6.009521007537842`.
  - No checkpoints written; only small JSON result files.
- `wt-v3/research/EXP-BLOCKDIFF-ar.json`
- `wt-v3/research/EXP-BLOCKDIFF-bd-k16.json`
- `wt-v3/research/EXP-BLOCKDIFF-bd-k1-diag.json`

Script was later extended with `--t_min/--t_max/--antithetic` options (BD3
clipped Latin-hypercube schedule); those options were not used for the recorded
runs because the GPU stayed occupied by foreign jobs (<2500 MiB rule).

## Data / compute setup

- Data: byte-level `train/data-bytes-v3/train.bytes` (1,191,499,615 B).
- Heldout: `train/data-bytes-v3/eval-contract-heldout.bytes` (601,884 B);
  scored 601,600 B = 2350 windows of 256 target bytes (each with 128 B context).
- Model (identical both arms): 8 layers, d=512, 8 heads, ff=2048, seq layout
  128 context + 256 target, byte vocab 257. Params: 25,445,888 (AR and BD K=16;
  K=1 has 25,438,208 due to 1-row `bpos_emb`).
- Optimizer: AdamW lr 1.5e-3, warmup 100, cosine to 1.5e-4, wd 0.05, grad clip
  1.0, bf16 autocast, batch 32, seed 0, same data windows.
- Equal training FLOPs: AR step processes 383 token passes; BD step processes
  384 (clean pass) + 256 (noisy pass) = 640 token passes (linear layers dominate;
  analytic BD/AR FLOPs ratio ≈1.69 including attention). 4000 AR steps vs 2400 BD
  steps: passes 1.532M vs 1.536M (0.2% diff); wall 65.6 vs 119.3 ms/step.
- BD training used one shared `t ~ U[0.02, 1]` per sequence, i.i.d. per-token
  masking, ELBO weight 1/t (linear schedule).
- Sampling NFE/token: AR = 1. BD = `(T+1)/K` (T denoising forwards + 1 KV-cache
  forward per K tokens). For K=16, T=4: 5/16 = 0.3125 -> 3.2x fewer sequential
  steps than AR (satisfies >=2x).

## Commands

```bash
cd /home/sehaxe/dormouse2/wt-v3
.venv/bin/python tools/blockdiff_screen.py --selftest
.venv/bin/python tools/blockdiff_screen.py --mode bd --K 16 --T 4 --steps 2400 \
  --batch 32 --seed 0 --log_every 200 --json_out research/EXP-BLOCKDIFF-bd-k16.json
.venv/bin/python tools/blockdiff_screen.py --mode ar --steps 4000 \
  --batch 32 --seed 0 --log_every 200 --json_out research/EXP-BLOCKDIFF-ar.json
.venv/bin/python tools/blockdiff_screen.py --mode bd --K 1 --T 4 --steps 2400 \
  --batch 32 --seed 0 --log_every 300 --json_out research/EXP-BLOCKDIFF-bd-k1-diag.json
```

## Results (heldout, 601,600 scored bytes)

| arm | steps | train_s | heldout nats/B | heldout BPB | NFE/token | seq-step speedup |
|---|---:|---:|---:|---:|---:|---:|
| AR baseline | 4000 | 261.5 | 1.1973 | **1.7274** | 1.0 | 1x |
| BD K=16, T=4 | 2400 | 337.8 | 1.9749 (ELBO) | **2.8492** | 0.3125 | 3.2x |
| BD K=1 diag | 2400 | 507.5 | 1.3709 (ELBO) | 1.9778 | 5.0 | 0.2x |

- BD K=16 delta BPB vs AR: **+1.1218 bits** (gate allows <= +0.02).
- K=1 diagnostic: objective equals AR next-token CE in expectation; per-t eval
  breakdown is flat (loss 1.368–1.384 nats across t=0.02..0.98), confirming the
  ELBO quadrature and mask/no-leak implementation. Its +0.250 bit gap vs AR is
  purely equal-FLOPs training overhead: BD pays ~1.7x train FLOPs/token
  (clean+noisy passes), so at equal FLOPs it gets fewer optimizer steps, plus the
  MASK-token readout parameterization.
- Gate: BPB <= 1.7474 required. BD K=16 = 2.8492 -> **BPB fails by 1.102 bits**
  beyond allowance, despite satisfying 3.2x fewer sequential steps.
- Note on generation compute: NFE/token (sequential steps) is 3.2x lower, but
  total parallel token-forward FLOPs/token is ~T=4x higher than AR (the
  latency/compute tradeoff of parallel block decoding).

## Interpretation and risks

- Even the K=1 limit (mathematically equivalent conditional to AR) is +0.25 bits
  at equal training FLOPs; the K=16 block denoiser adds another +0.87 bits at
  this budget. The gate is missed for both the block objective and the
  training-overhead floor, so DROP is robust to minor tuning.
- Caveats: very small training budget (2400 BD steps vs BD3-LM's ~850K+
  steps), no clipped-schedule/antithetic/Latin-hypercube training, no EMA,
  byte-level blocks (K=16 bytes is shorter semantically than K=16 BPE tokens),
  no K=8 run, and equal-FLOPs counted analytically (wall-time ratio was 1.82x,
  which would give BD even fewer steps if equalized on wall time).
- GPU protocol respected: waited for foreign GPU memory <2500 MiB before each
  run; no foreign processes touched; no checkpoints saved.


## Retry (antithetic/clipped)

Follow-up check for an incomplete implementation: re-ran BD with the BD3-LM
training recipe (per-block clipped mask-rate interval, antithetic Latin-hypercube
sampling across batch x blocks, loss weight `1/t`), 2.5x more BD steps, and a
fresh AR baseline at equal training FLOPs. Same model (8L/d=512/ff=2048,
25.44M params), data, heldout, batch 32, seed 0, lr 1.5e-3 cosine. No
checkpoints written. GPU usage for this retry: 587 + 963 + 664 = 2214 s
(36.9 min).

Commands:

```bash
cd /home/sehaxe/dormouse2/wt-v3
.venv/bin/python tools/blockdiff_screen.py --mode ar --steps 10100 --batch 32 \
  --seed 0 --log_every 1000 --json_out research/EXP-BLOCKDIFF-ar-10k.json
.venv/bin/python tools/blockdiff_screen.py --mode bd --K 16 --T 4 --steps 6000 \
  --batch 32 --seed 0 --t_min 0.3 --t_max 0.8 --antithetic --log_every 500 \
  --json_out research/EXP-BLOCKDIFF-bd-k16-clipped.json
.venv/bin/python tools/blockdiff_screen.py --mode bd --K 8 --T 3 --steps 6000 \
  --batch 32 --seed 0 --t_min 0.4 --t_max 0.9 --antithetic --log_every 500 \
  --json_out research/EXP-BLOCKDIFF-bd-k8-clipped.json
```

Equal training FLOPs: AR 10100 x 383 = 3.868M token-passes vs BD 6000 x
(384 clean + 256 noisy) = 3.840M token-passes (0.7% diff; analytic FLOPs
ratio including attention ≈1.69 vs step ratio 1.683). K=16 uses t in
[0.3, 0.8] (BD3-LM best for L'=16), K=8 uses t in [0.4, 0.9] (interpolated
from L'=4 [0.45,0.95] and L'=16 [0.3,0.8]). Eval remains full linear-schedule
ELBO (8-point Gauss-Legendre over t in [0,1], weight 1/t), as in BD3-LM.
For K=8, T=3 gives NFE/token = (3+1)/8 = 0.5 -> 2.0x fewer sequential steps;
for K=16, T=4 gives 5/16 = 0.3125 -> 3.2x fewer.

Results (heldout, 601,600 scored bytes):

| arm | steps | t range | heldout nats/B | heldout BPB | delta vs AR | NFE/token | seq. speedup |
|---|---:|---|---:|---:|---:|---:|---:|
| AR baseline (10k) | 10100 | n/a | 1.1160 | **1.6101** | 0 | 1.0 | 1x |
| BD K=16 clipped+antithetic | 6000 | [0.3, 0.8] | 1.6196 (ELBO) | **2.3365** | **+0.7264** | 0.3125 | 3.2x |
| BD K=8 clipped+antithetic | 6000 | [0.4, 0.9] | 1.5103 (ELBO) | **2.1789** | **+0.5688** | 0.5 | 2.0x |

Gate: BPB <= 1.6301 required. Both retry arms pass the >=2x NFE criterion but
miss BPB by +0.706 bits (K=16) and +0.549 bits (K=8) beyond allowance ->
**FAIL / DROP confirmed**.

Per-t heldout CE (nats) shows the block denoiser is weakest at heavy masking
(the regime that sets generation quality): K=16 loss rises 0.594 (t=0.02) ->
2.870 (t=0.98); K=8 0.674 -> 2.552. AR heldout CE is 1.116 nats average.

What changed vs the first run: the full BD3 recipe plus 2.5x steps improved BD
K=16 BPB from 2.8492 to 2.3365 (-0.513 bits) and cut the AR gap from +1.122 to
+0.726 bits; K=8 is better still (+0.569). But the gap is ~28-35x the +0.02
gate, and the earlier K=1 equal-FLOPs diagnostic floor was already +0.250 bits.
Conclusion: the initial FAIL was not caused by the linear schedule, lack of
antithetic sampling, or 2400-step under-training alone; block diffusion remains
far worse in BPB at equal training FLOPs on this screen while offering 2-3.2x
fewer sequential decoding steps.

Artifacts: `research/EXP-BLOCKDIFF-ar-10k.json`,
`research/EXP-BLOCKDIFF-bd-k16-clipped.json`,
`research/EXP-BLOCKDIFF-bd-k8-clipped.json`,
`research/EXP-BLOCKDIFF-retry-summary.json`.
