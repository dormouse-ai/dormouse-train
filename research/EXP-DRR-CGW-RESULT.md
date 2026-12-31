# EXP-DRR-CGW-RESULT - DRR oracle (GPU) + CGW step 0 (CPU)

Date: 2026-12-21. Subagent research engineer. No git commits, no checkpoints written.
Checkpoint: `wt-phase0-snap/runs/lr2e5/attnres_2e5n/ckpt.pt` (step 4000,
15L d1280 d_ffn 5120, KDA:GQA 2:1, attnres=true, loop_passes=1, weight_qat=ternary_native,
lowbit=nvfp4, block 0 is int4 E2M1). Note: actual checkpoint is MoEFFN with `moe_experts=1,
moe_shared=1`, so each layer has two SwiGLU FFNs (shared + routed expert 0), 2 x 5120 hidden
units; state dict has 659,547,023 elements (anchor 649,638,543 differs).

## A) CGW step 0 (CPU, 0 GPU-h) - verdict: GO (screen passes)

### Data and exact PPM k=4

- `train/data-pretrain-bound/train.bin`: 319,775,678 uint16 tokens.
- `train/data-eval-contract/heldout.bin`: 64 windows x 2049 tokens (131,072 scored tokens,
  601,572 B, 4.589630127 B/token).
- Method: exact suffix array over all train.bin tokens (SA-IS, 103.9 s, ~5 GB RAM); unique
  heldout context queries of length 1..4 ending at every scored position (325,948 unique
  contexts); follower count maps from SA intervals; exact interpolated Witten-Bell PPM:
  `P_l(y|c) = (N_c(y) + V_c P_{l-1}(y)) / (n_c + V_c)`, base `P_0` = train unigram with
  add-0.5 / vocab 32773. Entropy `H(q_c)` computed exactly via recursion
  `H_l(c) = b H_{l-1}(c') - b log b + sum_{y in S} [b p_{l-1}(y)(log b + log p_{l-1}(y)) - p_l(y) log p_l(y)]`,
  `b = V_c/(n_c+V_c)`, validated against brute-force distributions on synthetic data to 1e-9.
- Validation: PPM-4 NLL on all 131,072 tokens = 5.751473687 nats/token = **1.807906593 BPB**
  (total 753,857.159129 nats), matches prior `EXP-CPU-GATES-RESULT.md` 5.751474 / 1.807907
  exactly. Mean H(q_c) over all 131,072 heldout tokens = **3.338775464 nats/token**
  (4.816 bits/token).
- Code: `/tmp/opencode/cgw_ppm.cpp` (copy of `wt-v3/tools/exponent_cpu_gates.cpp` prefix plus
  new CGW mode); output `/tmp/opencode/cgw_ppm_tokens.bin`, `/tmp/opencode/cgw_ppm_stats.json`.
  Wall 106.9 s CPU, max RSS within host 50 GB available.

### Model CE on 16 windows (CPU)

- `m._hidden` + tied head, model eval, autocast off, fp32 params loaded from bf16 state dict;
  CPU dense ternary path (no NVFP4 activation quantisation). 16 windows = 32,768 tokens,
  wall 79.2 s on ~8 threads, 0 GPU-h.
- Result: mean CE = **6.179933 nats/token**, BPB = **1.942587** (window mean 1.9426,
  SE across 16 windows 0.0196). Per-token CE saved in `/tmp/opencode/cgw_ce_16w.npy`.
- Arithmetic check: default NVFP4 GPU path vs dense ternary: 2-window BPB 1.961120 vs
  1.964655 (diff +0.0035 BPB), CPU dense 2-window 1.960686; arithmetic choice does not
  change the step-0 conclusion.

### Correlations and quartiles (16 windows, 32,768 tokens)

- Pearson r(CE, H) = **+0.27055**; Spearman rho(CE, H) = **+0.27763**
  (per-window Spearman mean 0.278, min 0.105, max 0.332; p << 1e-3).
- Spearman(CE, s) = +0.6672 where `s = -log q_c(y_t)` is PPM-4 NLL; mean H=3.327158,
  mean s=5.745459, mean CE=6.179933 nats/token.
- `r_t = max(0, CE_t - H_t)`: mean = **3.1387 nats/token** (SE across windows 0.0675;
  ~1.0 BPB equivalent); 22.6% tokens have CE < H (raw diff min -5.73 nats, max +49.15).

Quartiles by H_t (equal-count rank quartiles):

| H quartile | H mean (nats) | CE mean (nats) | max(0,CE-H) mean | raw CE-H mean | CE share | excess share | seen ctx | n_c>=2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Q1 (low H) | 1.425 | 4.995 | 3.701 | 3.570 | 20.2% | 29.5% | 47.8% | 29.4% |
| Q2 | 2.907 | 5.883 | 3.236 | 2.976 | 23.8% | 25.8% | 36.3% | 27.2% |
| Q3 | 3.810 | 6.519 | 3.056 | 2.709 | 26.4% | 24.3% | 22.2% | 20.1% |
| Q4 (high H) | 5.167 | 7.323 | 2.562 | 2.156 | 29.6% | 20.4% | 14.2% | 14.1% |

Per-window SE of q excess: [0.142, 0.075, 0.057, 0.046] nats; Q4-Q1 = -1.14 nats
(~-0.36 BPB, >7 sigma) so excess is NOT flat. CE increases with H (+2.33 nats Q4-Q1),
while excess decreases with H (-1.14 nats); the excess weight and the 1/(eps+H) variance
weight both upweight low-H / high-seen-context tokens and downweight Q4, which carries
29.6% of CE but only 20.4% of excess.

### Gate and verdict

- KILL criterion (`|rho| < 0.1` or excess flat across H quartiles): not triggered.
- **CGW verdict: GO** to GPU step 1 (both excess-weight and variance-weight arms are
  motivated; screen does not prove >=x10).
- Caveat: PPM prior is built on train.bin while eval-contract is the archived 8-source
  holdout; context coverage at k=4 is 30.1% (Q1 47.8% down to Q4 14.2%). Only 16 of 64
  windows were scored on CPU; did not run the 1 GPU-h training arm.

## B) DRR oracle (GPU) - verdict: NO-GO (borderline; not KILL; fails GO bar)

### Method (honest description)

- Checkpoint FFN is MoEFFN E=1 shared+routed expert0: `y_ffn(x) = shared_swiglu(x) +
  expert0_swiglu(x)`. Rank r (r in {32..5120}) is applied to **both** SwiGLU FFNs in every
  one of the 15 layers; FLOP fraction is r/5120 of dense FFN (total 2 x 5120 hidden units
  truncated to 2 x r). Dense ternary arithmetic used everywhere (`lowbit_mm` mode off) for
  consistent truncation; block 0 uses its exact int4 E2M1 quantised weights; blocks 1-14 use
  `scale * ternary_codes(weight)`.
- Unit ordering per SwiGLU module: static importance
  `score_j = RMS_tokens(hidden_j) * ||W_down[:,j]||_2`, computed on 8 random windows
  (16,384 tokens) from `train.bin` (starts in `/tmp/opencode/drr_perms.json`), hidden from
  `silu(gate(x))*up(x)` on the dense model. Units sorted descending once, then prefix rank r
  keeps first r units. Energy captured by top f of sorted units (mean over 30 modules):
  f=1%: 16.6%, f=3%: 24.0%, f=6%: 31.3%, f=12.5%: 42.9%, f=25%: 58.7%, f=50%: 79.8%.
- Uniform-rank forward: for each r in grid, run 64 eval-contract windows (131,072 tokens) on
  GPU, get per-token CE_t(r), compare to dense r=5120. 13 ranks x ~3-5 s + 5.5 s default
  baseline; GPU wall ~60 s total (~0.017 GPU-h), model bf16 CUDA. Dense baseline BPB
  (64 windows, dense ternary) = **1.939465** (default NVFP4 16 windows = 1.928490; 2-window
  direct comparison +0.0035 BPB for dense arithmetic).
- Per-token oracle allocation ("diagonal oracle"): using CE_t(r) curves as if each token's
  rank were independent, solve `min mean(r_t/F)` s.t. `mean(CE_t(r_t)) - mean(CE_t(F)) <=
  target * ln2 * 4.58963` by Lagrangian sweep lambda: for each lambda pick
  `argmin_r [r/F + lambda * (CE_t(r)-CE_t(F))]`. This is optimistic/approximate because
  CE_t(r) was measured with all tokens at rank r; it ignores cross-token state coupling and
  selects per-token noise (40% of tokens choose a rank with negative delta). Also report a
  conservative sensitivity with negative deltas clipped to 0 (no credit for pruning gains).
- Additional causal activation/contribution oracle (no y_t peek) was prepared but NOT
  run: per layer per token choose the smallest prefix rank capturing fraction theta of
  energy `sum_j (silu(g_j)*u_j * ||W_down[:,j]||_2)^2`, apply the mask, measure actual BPB
  and mean rank fraction (`/tmp/opencode/drr_act.py`, first attempt hit a mask-broadcast OOM
  that was fixed; GPU then stayed occupied by other subagents' jobs (>5.5 GB used for 6+
  minutes, nvidia-smi gate requires <2.5 GB).

### Uniform-rank curve (64 windows, dense BPB 1.939465)

| r | r/F | BPB | dBPB |
|---:|---:|---:|---:|
| 32 | 0.00625 | 2.777012 | +0.8375 |
| 64 | 0.01250 | 2.703389 | +0.7639 |
| 128 | 0.02500 | 2.611697 | +0.6722 |
| 256 | 0.05000 | 2.491712 | +0.5522 |
| 384 | 0.07500 | 2.421106 | +0.4816 |
| 512 | 0.10000 | 2.346629 | +0.4072 |
| 768 | 0.15000 | 2.233924 | +0.2945 |
| 1024 | 0.20000 | 2.150733 | +0.2113 |
| 1536 | 0.30000 | 2.051210 | +0.1117 |
| 2048 | 0.40000 | 1.995406 | +0.0559 |
| 3072 | 0.60000 | 1.950995 | +0.0115 |
| 4096 | 0.80000 | 1.940365 | +0.0009 |
| 5120 | 1.00000 | 1.939465 | 0.0000 |

Uniform rank needed: dBPB<=0.01 -> fraction ~0.629 (r~3220); dBPB<=0.05 -> fraction ~0.427
(r~2185). That alone exceeds kill threshold 0.5 at 0.01.

### Per-token diagonal oracle

- Raw signed delta:
  - dBPB<=0.01: mean fraction **0.1751** (best grid; actual dBPB +0.00980; interpolation
    0.1750). Rank histogram fractions: [32:10.0%, 64:5.9%, 128:7.9%, 256:8.7%, 384:7.1%,
    512:8.9%, 768:10.1%, 1024:13.8%, 1536:13.1%, 2048:9.6%, 3072:3.9%, 4096:1.0%,
    5120:0.15%].
  - dBPB<=0.05: mean fraction **0.1547** (best grid dBPB +0.0401); interpolation at exactly
    0.05 = **0.1488**.
- Conservative positive-clipped delta (no credit for CE improvements):
  - dBPB<=0.01: mean fraction **0.3775** (dBPB +0.00973).
  - dBPB<=0.05: mean fraction **0.2625** (dBPB +0.04845).
- Raw oracle exploits per-token selection: 40.3% chosen tokens have negative delta
  (p10 -1.36 nats, p90 +1.18 nats; mean chosen delta +0.031); negative-delta tokens get
  mean fraction 0.097, positive-delta tokens 0.228; this is an in-sample oracle artifact,
  so clipped values are the more trustworthy bound.
- Activation/contribution causal oracle (theta energy threshold): not run (GPU occupied; see above). The reported oracle selects r_t by per-token loss curves; ordering uses activation RMS x down-column norm.

Files: `/tmp/opencode/drr_curves.npz`, `/tmp/opencode/drr_analysis.json`,
`/tmp/opencode/drr_gpu.log`, `/tmp/opencode/drr_perms.json`.

### Gate and verdict

- Stated KILL threshold: mean fraction > 0.5 at dBPB<=0.01 -> uniform forward crosses it
  (0.629), per-token oracle does not (raw 0.175, clipped 0.378).
- Stated GO threshold: mean fraction <= 0.10 at dBPB<=0.05 -> raw oracle 0.149, clipped
  oracle 0.262; both fail. The causal activation-threshold oracle was not run.
- **DRR verdict: NO-GO** (do not spend the 1 GPU-h training arm). KILL not formally triggered
  by oracle, but headroom is <10x even with optimistic diagonal oracle and ~<4x
  conservative; no evidence for >=10x. Could revisit only with a causal router that beats
  the activation/contribution selection or with a checkpoint whose FFN units are more
  heavy-tailed.

## What was not done / caveats

- CGW: only 16/64 eval windows scored on CPU; no GPU lowbit arithmetic in CE (diff ~0.0035
  BPB); no CGW training arm (1 GPU-h) run; quartiles are over 16 windows (SE from 16-window
  variance, not token bootstrap).
- DRR: diagonal oracle assumes per-token CE curves from uniform rank forwards are
  independent and is selected in-sample on the same 64 eval windows; no learned router, no
  nested-supernet training, no per-layer independent rank allocation (same r_t for all 15
  layers and both SwiGLUs), no ragged GEMM cost measurement; dense ternary arithmetic vs
  training NVFP4 activation quant differs by ~0.0035 BPB on 2 windows. Ordering computed on
  8 train windows only; no sweep of ordering (activation-only, column-norm-only, SVD);
  causal activation-threshold oracle not run (GPU contended); one extra caveat is that the
  raw per-token oracle picks negative-delta ranks for 40% of tokens, so its 0.149-0.175
  fractions are optimistic and the clipped 0.262-0.378 numbers are the conservative bound.
- No git commits; no checkpoints or large dumps on disk (temporary files in /tmp/opencode
  only). GPU was checked via nvidia-smi; concurrent subagent processes occupied the card
  during part of the window; actual DRR GPU compute ~60 s (~0.017 GPU-h) plus ~40 s
  contention wait; CPU CGW ~186 s total.
