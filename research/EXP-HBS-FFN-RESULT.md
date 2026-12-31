# EXP-HBS-FFN-RESULT (Hash-Balanced Static Router-Free FFN screen)

Date 2026-12-22. Verdict: **PASS-SCREEN on the GPU gate** for HBS-FFN E=16
(ΔBPB −0.0745 at equal FLOP, iso-BPB FLOP multiplier ≈1.81x) and E=32
(ΔBPB −0.1095, ≈2.39x). **CPU step-0 balance gate FAILS**: byte-level LPT
cannot get load_max_ratio ≤1.10 for E≥8 because the space byte alone is 15.66%
of train.bytes; the frequency-LPT map buys almost nothing over a shuffled map
(+0.0044 BPB), so the GPU win comes from static conditional capacity, not from
frequency balancing.

## Files

- `wt-v3/tools/hbs_screen.py` — standalone prototype reusing
  `blockdiff_screen.py` (data, AR loss, AdamW/cosine schedule, heldout eval).
  - `lpt_map` / `shuffled_map`; `HBSLayer`/`HBSLM` with E experts of width
    `ff_e`, routed by `g(input token at position i)` (= previous token of the
    predicted target), grouped by expert with one sort per forward and
    `torch.nn.functional.grouped_mm` (bf16) per layer; no router parameters,
    no aux loss, no capacity/drop.
  - `--selftest`: manual per-token expert equivalence, AR causality (routing
    uses current input token only), bucket sizes preserved by shuffle, param
    counts. Output:
    `selftest OK: equiv_err=5.96e-07 causal_leak=2.38e-07 dense_params=25,445,888 hbs16_params=142,886,400`.
  - No checkpoints written; only small JSON results.
- `wt-v3/research/EXP-HBS-dense.json`, `EXP-HBS-hbs16.json`,
  `EXP-HBS-hbs32.json`, `EXP-HBS-hbs16_shuf.json`, `EXP-HBS-dense_small.json`.

## Step 0 (CPU): LPT on train.bytes

Data: `train/data-bytes-v3/train.bytes` = 1,191,499,615 B; 225 nonzero byte
values. Top byte frequencies: space 0.1566, `e` 0.0728, `t` 0.0543,
`a` 0.0483, `i` 0.0461.

| E | train load_max_ratio | heldout load_max_ratio | dead | min bucket |
|---:|---:|---:|---:|---:|
| 2 | 1.0000 | 1.0386 | 0 | 0.5000 |
| 4 | 1.0000 | 1.1076 | 0 | 0.2500 |
| 8 | 1.2526 | 1.2583 | 0 | 0.1205 |
| 16 | 2.5052 | 2.5166 | 0 | 0.0550 |
| 32 | 5.0104 | 5.0331 | 0 | 0.0183 |
| 64 | 10.0208 | 10.0662 | 0 | 0.0047 |

No bucket is empty and the map is deterministic, but for E≥8 the single most
frequent byte (space, 0.1566) exceeds the mean bucket load 1/E, so
load_max_ratio ≥ E·0.1566 (2.505 at E=16, 5.010 at E=32). The idea's step-0
KILL condition (`load_max_ratio > 1.10 при E<=64`) is therefore met on the byte
screen. GPU screen was still run per task instruction: grouped dispatch has no
capacity limit/drops, so load imbalance does not change active FLOPs, it only
makes one expert slice larger.

## GPU screen setup

- Data: `train.bytes`; heldout `eval-contract-heldout.bytes`, 601,600 scored
  bytes = 2350 windows × 256 target bytes with 128 B context.
- Model: byte vocab 257, 8 layers, d=512, 8 heads, K=16, AR input length 383
  (128 context + 256 target − 1), batch 32, seed 0. Dense FFN = GELU
  2-matrix MLP ff=2048 (25,445,888 params, matches EXP-BLOCKDIFF baseline).
  HBS replaces each FFN with E experts of width `ff_e`; E=16/ff_e=1024 and
  E=32/ff_e=512 both give 8× FFN parameters (total 142,886,400 params).
- Training: AdamW lr 1.5e-3, warmup 100, cosine to 1.5e-4, wd 0.05, grad clip
  1.0, bf16 autocast, same data windows/order per arm.
- Forward FLOPs per input token (MAC=2, includes attention qkv/proj, causal
  scores, FFN, output head):
  dense ff=2048: 53,740,544; HBS16 ff_e=1024: 36,963,328 (1.4539x less);
  HBS32 ff_e=512: 28,574,720 (1.8807x less). Equal-FLOP steps from 4000 dense
  steps: 5816 (HBS16/dense_small/shuffled), 7523 (HBS32); total train FLOPs
  match within 0.01% (2.6346e15–2.6348e15 token-FLOPs).

## Results (heldout, 601,600 scored bytes)

| arm | E, ff_e | params | steps | FLOP/tok | total FLOP | train_s | heldout BPB | ΔBPB vs dense |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| dense | 1, 2048 | 25,445,888 | 4000 | 53.74M | 2.6346e15 | 234.0 | **1.726768** | 0 |
| dense_small (control) | 1, 1024 | 17,057,280 | 5816 | 36.96M | 2.6348e15 | 283.2 | **1.701828** | −0.024940 |
| HBS16 LPT | 16, 1024 | 142,886,400 | 5816 | 36.96M | 2.6348e15 | 425.5 | **1.652287** | **−0.074481** |
| HBS16 shuffled map (control) | 16, 1024 | 142,886,400 | 5816 | 36.96M | 2.6348e15 | 430.4 | **1.656736** | **−0.070032** |
| HBS32 LPT | 32, 512 | 142,886,400 | 7523 | 28.57M | 2.6346e15 | 583.7 | **1.617259** | **−0.109509** |

Route stats: HBS16 LPT load_max_ratio 2.5052, dead 0; HBS32 LPT 5.0104, dead 0;
HBS16 shuffled 3.8717, dead 0. Eval ~1.4 s per arm.

## Gate

Required: `BPB_arm <= BPB_dense + 0.02` at equal FLOPs AND iso-BPB FLOP
advantage ≥1.3x.

- Equal-FLOP BPB: HBS16 1.652287 (threshold 1.746768) → PASS, Δ −0.0745;
  HBS32 1.617259 → PASS, Δ −0.1095. (Shuffled control also passes at −0.0700.)
- Iso-BPB FLOP multiplier: estimated from dense scaling slope on the same
  architecture/data, 4000 steps 1.726768 → 10100 steps 1.610103
  (`EXP-BLOCKDIFF-ar-10k.json`), slope 0.290 bits/decade:
  HBS16 `10^(0.07448/0.290)` = **1.81x** (equiv ~0.55x FLOP to dense BPB);
  HBS32 `10^(0.10951/0.290)` = **2.39x**. Both ≥1.3x. Sensitivity: with a
  steeper 0.5 bits/decade slope they are still 1.41x / 1.66x; a 0.35 slope
  gives 1.63x / 2.05x. Caveat: slope is borrowed from dense runs, not fitted
  to HBS learning curves; single seed, no intermediate heldout evals.
- Verdict on the task's GPU gate: **PASS-SCREEN** (HBS16 and HBS32).
  Caveat: the idea's separate CPU step-0 gate (`load_max_ratio <=1.10`) fails
  on byte vocab; the "balance by construction" premise is not satisfied here.

## Controls / interpretation

- Shuffled map vs LPT map: 1.656736 vs 1.652287 (+0.0044 bits worse) — nearly
  identical. Frequency-aware LPT routing is not the source of the gain; any
  static per-token expert map of the same bucket sizes gives the same result.
- Dense small width (ff=1024, 5816 steps, same active FLOPs and step count as
  HBS16) reaches 1.701828: narrower FFN + 1.45x more steps already beats dense
  by −0.0249. HBS16 adds −0.0495 bits over dense_small via 8× FFN capacity
  (E×ff_e=16384 vs 1024); HBS32 adds −0.0846 bits. So the mechanism is static
  conditional capacity at fixed active FLOP, not frequency balancing.
- HBS16 and HBS32 have identical total parameters (142,886,400); HBS32's
  narrower experts (512) with 1.88x fewer active FLOP/token and 7523 steps
  beat HBS16 by −0.0350 bits. Both are 8× FFN parameters vs dense.

## Caveats

- Single seed (0), one heldout, one screen scale (25.4M dense baseline;
  HBS arms have 143M total params).
- Byte vocabulary 257 has a 15.66% space byte, so ideal LPT balance is
  impossible for E≥8; the screen tests static routing under imbalance, not
  the balanced-tokenizer regime. At 32k BPE where max token frequency may be
  below 1/E, load ratios could be near 1 and the LPT-vs-shuffled gap might
  change.
- No BPE/191M/650M confirm, no 2-seed paired bootstrap, no intermediate
  heldout curve for direct iso-BPB measurement.
- GPU protocol: waited for GPU memory 402 MiB (<2500 MiB) before start, one
  process at a time, no checkpoints written, disk untouched (~3.5 GB free),
  no git commits. Total GPU time ≈1964 s for the five arms + ~15 s timing
  benchmarks = **≈0.55 GPU-h** (≤0.6 GPU-h budget).

## Commands

```bash
cd /home/sehaxe/dormouse2/wt-v3
.venv/bin/python tools/hbs_screen.py --selftest
# per arm, sequentially, detached; results in research/EXP-HBS-<arm>.json:
.venv/bin/python tools/hbs_screen.py --arms dense        --log_every 500 --json_dir research
.venv/bin/python tools/hbs_screen.py --arms hbs16        --log_every 500 --json_dir research
.venv/bin/python tools/hbs_screen.py --arms hbs32        --log_every 500 --json_dir research
.venv/bin/python tools/hbs_screen.py --arms hbs16_shuf   --log_every 500 --json_dir research
.venv/bin/python tools/hbs_screen.py --arms dense_small  --log_every 500 --json_dir research
```


## Confirm (token-level BPE 32773, 191M-class, 2 seeds)

Date 2026-12-22. Verdict: **PASS-CONFIRM**. On the real `DormouseModel` /
`Trainer` 191M-class stack with BPE vocab 32773, HBS-FFN E=16 and E=32 beat
dense at equal FLOP on both seeds: mean paired ΔBPB **−0.1882 (E16)** and
**−0.3313 (E32)**; shuffled-map control is close to LPT (+0.0153 bits), so the
gain is the 8× FFN capacity / static conditional compute, not frequency
balancing. Token-level LPT balance now passes (load_max_ratio 1.000000 for
E=16 and E=32).

### Step 1 (CPU): token frequencies and LPT on train.bin

Data: `train/data-pretrain-bound/train.bin` = 319,775,678 uint16 tokens,
32,727 nonzero token ids. Top unigram frequencies: id 14 2.791%, 275 2.138%,
223 2.081%, 16 1.965%, 2099 1.367%. Max token frequency 2.791% is below 1/32
(3.125%), so greedy LPT reaches exact bucket balance:

| E | load_max_ratio | min load | max load | dead |
|---:|---:|---:|---:|---:|
| 8 | 1.000000 | 0.125000 | 0.125000 | 0 |
| 16 | 1.000000 | 0.062500 | 0.062500 | 0 |
| 32 | 1.000000 | 0.031250 | 0.031250 | 0 |
| 64 | 1.786433 | 0.015171 | 0.027913 | 0 |

Shuffled E16 map (same bucket sizes, bytes/ids permuted, seed 0): global
load_max_ratio 1.6833, min 0.5794, max 2.631 (x mean), dead 0. Per-window
local skew is larger than global unigram: over training windows the observed
expert hit max/mean ratio was 1.071/1.106 (LPT16 s0/s1), 1.412/1.296 (LPT32),
1.602 (shuffled16); dead 0 everywhere. A fixed-capacity dispatch with slots
624 (E16) or 336 (E32) dropped tokens on local skew (one 8k window had an
LPT16 bucket at 847/512), so all HBS arms use eager exact-row dispatch
(`moe_dispatch="eager"`, dropped=0, no padding). This matches the byte screen's
grouped exact gather.

### Setup (191M-class, real trainer, no checkpoints)

- Config: 12 layers, d=768, 12 heads / 2 KV, KDA/KDA/GQA pattern, d_ffn=3072,
  vocab 32773, seq_len 2048, pack_docs=4 => 8192 tokens/step, batch=1,
  ternary_native weights, nvfp4 read, hi_precision_blocks=1, factor_bits=2,
  embed_rank=128, ffn_tsct_rank=0, grad_checkpoint, bf16 shadow, AdamW8Bit,
  lr 1e-5, WSD warmup 0.02, min_lr_ratio 0.1, grad_clip 1.0,
  weight_average=0.0, param_clip=0.0, seed 0/1.
- Dense baseline: legacy E=1/k=1 pair (shared + expert SwiGLU width 3072
  each), capacity=8192 exact, cuda_graph=true, **191,351,932 params**.
- HBS: `moe_hbs=true` static route `g(x_i)` by the input token at each position
  (= previous token of the predicted target), no router parameters, no shared
  expert, no aux loss. E16: 16 experts width 3072 (8× FFN params; total
  **1,380,428,351** = 7.21× dense total); E32: 32 experts width 1536 (8× FFN
  params; total **1,380,428,879**). HBS arms use eager dispatch (no graph: graph
  capture OOMs at 15.5 GiB; peak eager 13.0–13.7 GiB).
- Heldout: `train/data-eval-contract/heldout.bin`, 64 windows × 2048 scored
  tokens = 131,072 tokens, manifest bytes_per_token 4.589769; BPB from the
  trainer's final eval. Train tokens: dense 5.73M (700 steps), HBS16 10.04M
  (1226 steps), HBS32 16.08M (1963 steps), shuffled16 10.04M (1226 steps).
- Equal FLOP (forward FLOP/token = linear active params + attention scores):
  dense 395.95M; HBS16 226.08M (1.751× less); HBS32 141.15M (2.805× less).
  Steps chosen so total training FLOPs (fwd+bwd ≈3× fwd) are 6.81e15 per arm
  within 0.03%. Measured `lowbit_flops/token` counter cross-check: dense
  685.24M, HBS16/shuffled 373.82M, HBS32 218.10M (counter includes 2×
  grad-checkpoint forward over 11/12 lowbit blocks).

### Results (heldout BPB, 131,072 scored tokens)

| arm | seed 0 BPB | seed 1 BPB | mean BPB | paired Δ vs dense (s0 / s1 / mean) |
|---|---:|---:|---:|---|
| dense | 2.410414 | 2.450319 | 2.430367 | 0 |
| HBS16 LPT | 2.240204 | 2.244041 | 2.242123 | −0.170210 / −0.206278 / **−0.188244** |
| HBS32 LPT | 2.093630 | 2.104527 | 2.099079 | −0.316784 / −0.345792 / **−0.331288** |
| HBS16 shuffled | 2.255552 | — | 2.255552 | −0.154862 (s0; +0.015348 vs HBS16 LPT) |

- Both seeds pass the equal-FLOP BPB gate by a wide margin (gate allows
  +0.02; observed −0.17…−0.35 bits).
- Iso-BPB FLOP multiplier using the byte-screen dense slope 0.290 bits/decade:
  HBS16 mean `10^(0.18824/0.290)` = **4.45×**; HBS32 `10^(0.33129/0.290)` =
  **13.9×**. Conservative sensitivity: slope 0.5 bits/decade -> 2.38× / 4.60×;
  even slope 1.0 -> 1.54× / 2.14× (both still ≥1.3×). Slope is borrowed from
  the byte screen (no intermediate heldout evals at 191M).
- Counters: dropped=0 on every arm; dead experts=0; global LPT load ratio
  1.000000; peak GiB 2.72 (dense) / 13.0–13.02 (HBS16) / 13.65 (HBS32) /
  13.03 (shuffled16).
- Wall: dense ~222 s for 700 steps (~0.32 s/step, graph); HBS16 ~1513–1602 s
  for 1226 steps (~1.23–1.31 s/step); HBS32 ~5877–6062 s for 1963 steps
  (~3.0–3.1 s/step, GPU util ~39%, launch-bound eager expert loop). Equal-FLOP
  wall is slower for HBS despite lower FLOPs; the gate here is FLOPs.
- Total GPU time for confirm: 17,078 s for the seven completed runs (4.74 h)
  + ~0.04 h smoke tests = **≈4.78 GPU-h** (≤5 GPU-h budget). No checkpoints;
  disk ~3.5 GB free; no git commits.

### Controls / interpretation

- Shuffled vs LPT at E16: 2.255552 vs 2.240204 (+0.0153 bits worse for
  shuffled; still −0.1549 vs dense). Frequency-aware LPT routing contributes
  only ~0.015 bits; the bulk of the equal-FLOP gain is static conditional
  capacity (8× FFN params, 1.38B total vs 191M dense, same active FLOP).
- HBS16 and HBS32 have the same total parameters (~1.38B); HBS32's narrower
  experts (1536) with 2.805× fewer FLOP/token and 1963 steps beat HBS16 by
  ~0.143 bits mean.
- Token-level balance fixes the byte-space problem (LPT ratio 2.505 at E16 on
  bytes due to space 15.66%; tokens have max 2.79% < 1/32 and exact 1.000000
  balance). Local window skew still exists (hit max ratio up to 1.41), but
  eager dispatch handles it with no drops or padding.
- Caveats: single heldout (eval-contract), short 700-step dense budget
  (5.73M tokens), 2 seeds only for dense/HBS16/HBS32, shuffled control seed 0
  only (no shuffled32), no dense-small width control at 191M, iso-BPB slope
  borrowed from the 25.4M byte screen, no intermediate heldout curve.
- Files added/changed: `research/hbs_confirm.py`,
  `research/EXP-HBS-confirm-{dense,hbs16,hbs32,hbs16_shuf}-s{0,1}.json`;
  static-route support in `src/dormouse_train/config.py`,
  `config_validate.py`, `model/moe.py`, `model/block.py`, `model/model.py`,
  `train/resume.py` (uncommitted).

### Commands

```bash
cd /home/sehaxe/dormouse2/wt-v3
# map cache /tmp/opencode/hbs_maps.npz built from token_freqs.npy
# per run (detached sequentially; run dirs under /tmp/opencode/hbs_confirm/runs):
.venv/bin/python research/hbs_confirm.py --arm dense      --seed 0 --steps 700  --eval_batches 64
.venv/bin/python research/hbs_confirm.py --arm hbs16      --seed 0 --steps 1226 --eval_batches 64
.venv/bin/python research/hbs_confirm.py --arm hbs32      --seed 0 --steps 1963 --eval_batches 64
.venv/bin/python research/hbs_confirm.py --arm hbs16_shuf --seed 0 --steps 1226 --eval_batches 64
.venv/bin/python research/hbs_confirm.py --arm dense      --seed 1 --steps 700  --eval_batches 64
.venv/bin/python research/hbs_confirm.py --arm hbs16      --seed 1 --steps 1226 --eval_batches 64
.venv/bin/python research/hbs_confirm.py --arm hbs32      --seed 1 --steps 1963 --eval_batches 64
```


## Fair dense-small control (191M-class, equal FLOP)

Date 2026-12-22. Verdict: **FAIL-CONFIRM-FAIR** (both fair gates missed).
The original dense baseline was the legacy E=1/k=1 pair (shared + expert
SwiGLU, two FFNs width 3072 each). A single SwiGLU of width 3072 at equal
FLOP (dense_small16) already captures most of the HBS16 gain, and width 1536
(dense_small32) captures most of the HBS32 gain: narrowing the active FFN +
running more steps at equal FLOP is 78–84% of the total ΔBPB; 8× expert
capacity adds only ~16% (E16) / ~22% (E32).

### Setup

- dense_small16: `moe_experts=0`, plain single SwiGLU `d_ffn=3072` (half the
  legacy two-FFN width), 106,408,016 params, 1226 steps (same as HBS16).
- dense_small32: `moe_experts=0`, single SwiGLU `d_ffn=1536`, 63,940,688
  params, 1963 steps (same as HBS32).
- Same 191M-class stack/data/schedule as the confirm: 12L d=768 KDA/KDA/GQA,
  ternary_native/nvfp4, vocab 32773, seq_len 2048 pack_docs=4, lr 1e-5 WSD
  warmup 0.02 min_lr_ratio 0.1, bf16 shadow + AdamW8Bit, grad_checkpoint,
  weight_average=0, param_clip=0, cuda_graph=true, no checkpoints.
  Heldout: `data-eval-contract/heldout.bin`, 64×2048 = 131,072 scored tokens.
- Equal FLOP verified by the model's measured `lowbit_flops/token` counter:
  dense_small16 = 373,817,344 (exactly HBS16), dense_small32 = 218,103,808
  (exactly HBS32); dense baseline = 685,244,416.
- Seeds: both 0 and 1 for dense_small16 and dense_small32.

### Results (heldout BPB, 131,072 scored tokens)

| arm | params | steps | seed 0 | seed 1 | mean |
|---|---:|---:|---:|---:|---:|
| dense (legacy 2×SwiGLU 3072) | 191,351,932 | 700 | 2.410414 | 2.450319 | 2.430367 |
| dense_small16 (1×SwiGLU 3072) | 106,408,016 | 1226 | 2.272588 | 2.271054 | 2.271821 |
| dense_small32 (1×SwiGLU 1536) | 63,940,688 | 1963 | 2.174668 | 2.171445 | 2.173056 |
| HBS16 LPT | 1,380,428,351 | 1226 | 2.240204 | 2.244041 | 2.242122 |
| HBS32 LPT | 1,380,428,879 | 1963 | 2.093630 | 2.104527 | 2.099079 |
| HBS16 shuffled | 1,380,428,351 | 1226 | 2.255552 | — | 2.255552 |
| HBS32 shuffled | 1,380,428,879 | 1963 | 2.097927 | 2.114503 | 2.106215 |

### Fair paired ΔBPB (HBS − dense_small)

| comparison | seed 0 | seed 1 | mean | gate | verdict |
|---|---:|---:|---:|---|---|
| HBS16 − dense_small16 | −0.032384 | −0.027013 | **−0.029698** | ≤ −0.05 | **MISS** |
| HBS32 − dense_small32 | −0.081038 | −0.066918 | **−0.073978** | ≤ −0.10 | **MISS** |
| HBS32 shuffled − dense_small32 | −0.076741 | −0.056942 | **−0.066842** | ≤ −0.10 | **MISS** |

### Decomposition of the equal-FLOP gain

| arm | total vs dense | narrowing (dense→dense_small) | capacity (HBS−dense_small) |
|---|---:|---:|---:|
| HBS16 | −0.188244 (100%) | −0.158546 (**84.2%**) | −0.029698 (**15.8%**) |
| HBS32 | −0.331288 (100%) | −0.257310 (**77.7%**) | −0.073978 (**22.3%**) |

Per-seed narrowing/capacity split: E16 81.0%/19.0% (s0), 86.9%/13.1% (s1);
E32 74.4%/25.6% (s0), 80.7%/19.3% (s1). HBS still beats dense_small on every
seed and both deltas are negative, but neither reaches the requested −0.05 /
−0.10 thresholds. The honest conclusion: on the 191M token model, most of the
original PASS-CONFIRM gain came from narrowing the active FFN (half/quarter
width) and taking more optimizer steps at equal FLOP, not from the 8× expert
capacity. Capacity contributes a real but smaller gain (−0.030 bits E16,
−0.074 bits E32), growing with E.

### Shuffled-map controls / budget

- HBS16 shuffled vs LPT16: +0.015348 bits (2.255552 vs 2.240204, seed 0);
  shuffled16 vs dense_small16 (s0): −0.017036.
- HBS32 shuffled vs LPT32: mean 2.106215 vs 2.099079 = **+0.007136 bits**
  worse for shuffled (seed 0 +0.004297, seed 1 +0.009976); shuffled32 vs dense
  mean −0.324152, vs dense_small32 mean −0.066842 (still MISS ≤ −0.10).
  Shuffled32 global load_max_ratio 2.6287, observed expert hit max/mean
  2.17/2.21, dead 0, dropped 0, peak 13.41/13.82 GiB, wall 5212.68/6136.21 s.
- GPU time for this control task: dense-small runs 1237.2 s + smoke 15.5 s +
  HBS32 shuffled s0/s1 5212.7+6136.2 s = **12,601.7 s = 3.50 GPU-h**
  (≤4 GPU-h budget). No checkpoints; disk ~3.5 GB free; git not committed.
- Files added: `research/EXP-HBS-confirm-dense_small16-s{0,1}.json`,
  `research/EXP-HBS-confirm-dense_small32-s{0,1}.json`,
  `research/EXP-HBS-confirm-hbs32_shuf-s{0,1}.json`; `research/hbs_confirm.py`
  extended for dense_small16/32 and hbs32_shuf; static-route source changes
  from the confirm remain uncommitted.


## E=64 (fair dense_small64 control, capacity-trend point)

Date 2026-12-22. Verdict: **NO-GO / borderline (diminishing returns)**. HBS64
capacity gain over fair dense_small64 is **−0.096386 BPB** on the paired seed
(2.001081 vs 2.097467), just short of the −0.10 GO threshold (misses by
0.0036 bits); E32→E64 growth is **1.30×** (0.0964/0.0740), below the 1.5× GO
criterion. Neither strict plateau cutoff is triggered either (magnitude is
above 0.08, growth above 1.2×), so this is a near-threshold deceleration, not a
clean GO.

### Setup

- HBS64: 64 experts × width 768, 8× legacy FFN parameters (E·ff_e = 49152 =
  8 × dense 6144); total params 1,380,429,935; active FFN width 768 (same as
  dense_small64); 2809 steps = equal FLOP to the dense-700 anchor
  (FLOP/token ≈98.68M, 4.0126× less than dense 395.95M).
- dense_small64: plain single SwiGLU width 768, 42,707,024 params, 2809 steps,
  same 191M-class stack/data/schedule/heldout (64×2048 = 131,072 scored
  tokens), seeds 0 and 1.
- Arithmetic deviation: both E64 arms use `lowbit_mode="off"` (dense ternary
  read) instead of nvfp4. With nvfp4 the eager 64-expert HBS64 loop measured
  ~5.9 s/step → 2809 steps = 4.6 GPU-h for one seed alone, over the 4 GPU-h
  budget; `off` gives ~4.45 s/step (peak 8.75 GiB vs 12.9 GiB). Both arms use
  the same arithmetic, so the paired fair delta is internally valid, but
  absolute BPB is not directly comparable to the nvfp4 E16/E32 points.
- LPT E=64 balance: global load_max_ratio 1.7864 (min 0.9709 × mean, max
  1.7864 × mean), dead 0; observed expert hit max/mean 1.834, dead 0,
  dropped 0 (eager exact rows). Exact 1.0 balance is impossible at E=64
  because max token frequency 2.791% > 1/64 = 1.5625%.

### Results (heldout BPB, 131,072 scored tokens)

| arm | params | steps | seed 0 | seed 1 | mean |
|---|---:|---:|---:|---:|---:|
| dense (nvfp4, reference) | 191,351,932 | 700 | 2.410414 | 2.450319 | 2.430367 |
| dense_small64 (off) | 42,707,024 | 2809 | 2.097467 | 2.111587 | 2.104527 |
| HBS64 LPT (off) | 1,380,429,935 | 2809 | **2.001081** | — | — |
| HBS64 shuffled | — | — | not run (budget) | — | — |

Fair paired ΔBPB: HBS64 − dense_small64 (seed 0) = 2.001081 − 2.097467 =
**−0.096386**. (Against dense_small64 mean: −0.103446; against seed 1:
−0.110506; paired seed 0 is the primary number.) HBS64 vs original dense
seed 0: −0.409333.

### Capacity trend (fair Δ = HBS − dense_small, same E/width/steps)

| E | ff_e | fair ΔBPB | vs previous E | GO rule |
|---:|---:|---:|---:|---|
| 16 | 3072 | −0.029698 (2 seeds) | — | — |
| 32 | 1536 | −0.073978 (2 seeds) | 2.49× | — |
| 64 | 768 | **−0.096386** (seed 0) | **1.30×** | **NO-GO** (misses ≥0.10 and ≥1.5×; above plateau <0.08 and >1.2×) |

Capacity gain does continue to grow in absolute terms (0.0297 → 0.0740 →
0.0964 bits), but growth decelerated sharply from 2.49× (E16→E32) to 1.30×
(E32→E64). Since neither GO condition (≥0.10 or ≥1.5×) is met, the line should
be treated as closed/no further scale-confirm by default; the value is only
near-threshold, not a clean plateau.

### Budget / caveats

- GPU time this task: dense_small64 458.85+452.62 s + HBS64 12,512.23 s +
  smoke/tests ~180 s = **≈13,600 s = 3.78 GPU-h** (≤4 GPU-h). No checkpoints;
  disk ~3.5 GB free; git not committed.
- 1 seed for HBS64 (2 seeds would be ~7 h); dense_small64 has 2 seeds.
  Shuffled-map HBS64 not run (would add ~3.5 h; budget exhausted). E64 pair
  uses `lowbit_mode="off"` (disclosed above); no intermediate heldout evals.
- Static-route eager path in `model.py`/`moe.py` was optimized for this run
  (route slices precomputed once per forward, in-place scatter); results are
  from the optimized path. Files added:
  `research/EXP-HBS-confirm-dense_small64-s{0,1}.json`,
  `research/EXP-HBS-confirm-hbs64-s0.json`; `research/hbs_confirm.py` extended
  for E64/dense_small64 and `--lowbit_off`/`--no_ckpt` flags.
