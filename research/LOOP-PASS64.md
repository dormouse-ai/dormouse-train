# Loop pass curve extended to 64 passes (2026-12-11)

Existing checkpoints only. No training, no code changes. Raw JSON and driver scripts are in
`/tmp/opencode/pass64/` (`p1_pass64.json`, `sft_r2_pass64_gpu.json`, `sft_full_curves.json`,
`sft_diag.json`, `p1_divergence.json`, `sft_divergence.json`, `divergence.py`, `diag_sft.py`,
`sft_full_curves.py`).

## Checkpoints checked

| checkpoint | exists | config used | notes |
|---|---|---|---|
| `runs/passsup/p1/ckpt.pt` (272 MB, step 3000) | yes | `configs/archive/passsup_p1.toml` (3L/768, `loop_passes=6`, pure) | audit numbers reproduced exactly (see below) |
| `runs/sft_posttrain_loop_r2/ckpt.pt` (773 MB, step 3584) | yes | `configs/sft_posttrain_loop.toml` (12L/768, `loop_passes=2`, residual) | tool-path anomaly reproduced and explained below |
| `runs/eyes/` | no checkpoint file | n/a | only `ckpt.step`, `run.jsonl`, and `pass_curve_newest.json` from another tool. No `.pt` to load, so no P64 re-measurement was possible. The pre-existing artifact reads (weights "newest", missing 4): loss 10.294 @1, 6.790 @2/4/8. |

Saved checkpoint config vs current config file: for SFT r2 the only differences are
Path-vs-string and `None` defaults for fields added after training. No model-relevant drift.

## Method (exact commands)

p1 main curve, CPU (GPU had another agent's python using 1.6 GiB, 20% util; CPU was used as instructed):

```
.venv/bin/python tools/pass_curve.py --config configs/archive/passsup_p1.toml \
  --ckpt runs/passsup/p1/ckpt.pt \
  --passes 1,2,3,4,6,8,12,16,24,32,48,64 --batches 2 --weights live --device cpu \
  --out /tmp/opencode/pass64/p1_pass64.json
```

Result: 4m21s wall under load (20 cores, load average ~31 from other agents).

SFT r2 main curve: first attempted on CPU with identical flags; killed by the 1200 s timeout with no
output (CPU load 31/20 cores, other agents CPU-bound). `nvidia-smi` then showed 2967/16303 MiB used,
14% util, so no queue wait was needed and nothing was killed. Rerun on GPU, batches unchanged:

```
.venv/bin/python tools/pass_curve.py --config configs/sft_posttrain_loop.toml \
  --ckpt runs/sft_posttrain_loop_r2/ckpt.pt \
  --passes 1,2,3,4,6,8,12,16,24,32,48,64 --batches 2 --weights live --device cuda \
  --out /tmp/opencode/pass64/sft_r2_pass64_gpu.json
```

70 s wall. Device check for SFT: CPU live P1/P2 twice reproduced the GPU numbers
(42.877 vs 42.871 nats @1), so device is not the anomaly's cause.

All pass_curve runs: `--batches 2`, `--batch 1` (tool default), `--weights live`. Passes past the
trained budget use the tool's `extend()`: last trained gate repeated, last omega/anchor repeated,
pass signals extended (`tools/pass_curve.py:27-57`).

Divergence/norm script (`/tmp/opencode/pass64/divergence.py`): loads live weights the same way,
calls `extend(model, 32)`, takes held-out windows 0 and 1 in one batch of 2, autocast off (same as
`heldout_pass_curve`), captures per-pass loop states through the `_hidden(on_pass=...)` callback
(extra pass `i` = overall pass `i+2`; the initial traversal is not captured), and compares the two
rows of the final `_hidden` output (post `_finish` norm). Metrics: `rms_diff` is
`sqrt(mean((a-b)^2))` over tokens and dims; cosine is per-token, averaged.

```
.venv/bin/python /tmp/opencode/pass64/divergence.py --label p1 \
  --config configs/archive/passsup_p1.toml --ckpt runs/passsup/p1/ckpt.pt \
  --device cpu --heldout-kind tokenbin --out /tmp/opencode/pass64/p1_divergence.json

.venv/bin/python /tmp/opencode/pass64/divergence.py --label sft_r2 \
  --config configs/sft_posttrain_loop.toml --ckpt runs/sft_posttrain_loop_r2/ckpt.pt \
  --device cuda --heldout-kind sftbin --out /tmp/opencode/pass64/sft_divergence.json
```

SFT divergence uses SFTBin supervised windows (see anomaly section); p1 uses TokenBin windows.
Window token disagreement: p1 99.51%, SFT 98.05%.

## 1. p1: pass curve (CPU, batches=2, live)

Reproduces the audit values at P1/P2/P4/P8 exactly (BPB 3.79585, then 2.76517), and extends flat:

| P | loss (nats) | BPB |
|---:|---:|---:|
| 1 | 9.566037 | 3.795850 |
| 2 | 6.968589 | 2.765170 |
| 3 | 6.968589 | 2.765170 |
| 4 | 6.968589 | 2.765170 |
| 6 | 6.968589 | 2.765170 |
| 8 | 6.968589 | 2.765170 |
| 12 | 6.968589 | 2.765170 |
| 16 | 6.968589 | 2.765170 |
| 24 | 6.968589 | 2.765170 |
| 32 | 6.968589 | 2.765170 |
| 48 | 6.968589 | 2.765170 |
| 64 | 6.968589 | 2.765170 |

### p1 divergence and state norm

All requested passes actually ran (captured extra passes = P-1 at both P=8 and P=32; no early stop).

| quantity | P=8 | P=32 |
|---|---:|---:|
| final hidden `rms_diff` (window0 vs window1) | 8.14e-08 | 8.20e-08 |
| final hidden mean per-token cosine | 1.000000 | 1.000000 |
| final hidden rel. L2 vs mean norm | 7.31e-08 | 7.42e-08 |
| final hidden RMS (both rows) | 0.996157 | 0.996157 |

Loop state norm by overall pass (pre-`_finish` stream): RMS 0.0969762 @2, then 0.0969757 at every
pass 3..32; absmax 0.127962 constant; RMS delta vs previous pass 5.0e-07 @3, then about 1.4e-08
per pass. The state reaches an exact fixed point at pass 2, and that fixed point is the same vector
for every token and every window (row RMS and absmax identical to 7+ digits). This is the constant
collapse the pure form is documented to risk (`src/dormouse_train/model/loops.py:332-336`).

**Verdict p1: saturates at P=2.** Not "still gaining at 32": passes 3..64 execute the blocks but
change the state by ~1e-8 RMS, and input dependence does not survive even one extra pass
(rms_diff ~1e-7 between two windows that disagree on 99.5% of tokens).

## 2. SFT r2: pass curve

### 2a. Tool path as requested (`tools/pass_curve.py --weights live`, batches=2, GPU)

| P | loss (nats) | BPB |
|---:|---:|---:|
| 1 | 42.870501 | 21.240957 |
| 2 | 42.989744 | 21.300039 |
| 3 | 43.104269 | 21.356782 |
| 4 | 43.214222 | 21.411260 |
| 6 | 43.422335 | 21.514373 |
| 8 | 43.625704 | 21.615136 |
| 12 | 44.030390 | 21.815645 |
| 16 | 44.455730 | 22.026388 |
| 24 | 45.204979 | 22.397616 |
| 32 | 45.734806 | 22.660129 |
| 48 | 47.013811 | 23.293835 |
| 64 | 48.652960 | 24.105980 |

### 2b. Anomaly: reproduced, and explained (it is not the weights)

The garbage magnitude was reproduced (42.9 nats live; 19.66 nats @1 with `--weights average`, close
to the previously reported ~20.8). Same live weights, same batches=2/batch=1, scored three ways
(`/tmp/opencode/pass64/diag_sft.py`, GPU):

| held-out scorer | P1 | P2 | P8 |
|---|---:|---:|---:|
| TokenBin on base held-out (pretrain stream) | 5.033018 | 5.113214 | 5.623311 |
| SFTBin supervised (the trainer's eval type) | 3.084287 | 3.108597 | 3.272589 |
| TokenBin on SFT held-out (the tool's path) | 42.870501 | 42.989744 | 43.625704 |

Mechanism, measured per-token at P=2 on the tool's windows: targets `>= 32768` (the format/special
tokens) are only 25-27 of 1024 positions (2.5%), but they cost 1699 and 1386 nats on average
(max NLL 4703, logit absmax 4737), while ordinary targets on the same windows cost 3.81 and 4.35
nats. `tools/pass_curve.py:94` always builds a `TokenBin`, so it scores special tokens as targets;
the trainer's eval uses `SFTBin` (`trainer.py:476-478`), which masks to supervised tokens and never
scores those positions. The live weights are not corrupt after reload: they score 3.08 nats on the
correct scorer and 5.03 on the base stream, CPU and GPU agree to 0.006 nats at P1, and checkpoint
tensors are all finite. One pre-existing oddity does exist in the loop state itself (next section),
and it was already present during training (final journal eval row: `state_absmax` 2932736.0 with
loss 2.46351).

Note: absolute SFTBin losses here (batches=2, batch=1, 2 windows) are not comparable to the journal
eval (batches=8, batch=4, 32 windows, loss 2.46351). The pass ordering within this run is the signal.

### 2c. Corrected curves to P=64 (GPU, batches=2, batch=1, live)

`/tmp/opencode/pass64/sft_full_curves.py`, using `heldout_pass_curve` with each bin type:

SFTBin supervised held-out:

| P | loss | BPB | | P | loss | BPB |
|---:|---:|---:|---|---:|---:|---:|
| 1 | 3.084287 | 1.928693 | | 12 | 3.416364 | 2.136350 |
| 2 | 3.108597 | 1.943895 | | 16 | 3.587275 | 2.243226 |
| 3 | 3.131257 | 1.958065 | | 24 | 4.030827 | 2.520592 |
| 4 | 3.155887 | 1.973467 | | 32 | 4.541828 | 2.840135 |
| 6 | 3.210723 | 2.007757 | | 48 | 5.797425 | 3.625296 |
| 8 | 3.272589 | 2.046444 | | 64 | 7.312617 | 4.572789 |

Base held-out (TokenBin, pretrain stream):

| P | loss | BPB | | P | loss | BPB |
|---:|---:|---:|---|---:|---:|---:|
| 1 | 5.033018 | 1.997126 | | 12 | 5.950166 | 2.361055 |
| 2 | 5.113214 | 2.028948 | | 16 | 6.276432 | 2.490519 |
| 3 | 5.193683 | 2.060878 | | 24 | 6.948540 | 2.757214 |
| 4 | 5.282002 | 2.095924 | | 32 | 7.630487 | 3.027814 |
| 6 | 5.456386 | 2.165120 | | 48 | 8.976811 | 3.562042 |
| 8 | 5.623311 | 2.231357 | | 64 | 10.309609 | 4.090903 |

Both correct scorers degrade monotonically from P=1, slowly to P=8 (+0.19/+0.59 nats), then faster
(+1.46/+2.60 nats by P=32, +4.23/+5.28 by P=64). This checkpoint was trained with depth sampled in
[1, 2]; every pass past 2 is extrapolation with a repeated gate.

### 2d. SFT divergence and state norm

| quantity | P=8 | P=32 |
|---|---:|---:|
| final hidden `rms_diff` | 0.473087 | 0.515928 |
| final hidden mean cosine | 0.881193 | 0.857993 |
| final hidden rel. L2 | 0.434878 | 0.466434 |
| final hidden RMS (post-norm) | 0.973352 | 0.970351 |

Input dependence survives many passes: two SFTBin windows stay well separated through P=32.
The loop state norm (pre-`_finish`) is the unusual part: RMS is already 548162 at pass 2
(absmax 4.39e06) and grows roughly linearly, +8k to +16k RMS per pass, reaching 815929 @32
(absmax 7.92e06). The final norm hides this scale in the output. Selected passes (full series in
`sft_divergence.json`): RMS @2 548162, @8 607119, @16 679359, @32 815929; per-pass delta RMS
16111 @3 declining to 9437 @32 (about 1.2-2.9% of state RMS per pass). All passes ran (no early stop).

**Verdict SFT r2: degrades.** On the tool path and on both correct scorers, loss rises monotonically
from P=1; by P=32 it is already worse than P=1 by 1.46 nats (SFTBin) / 2.60 nats (base). The state
still carries input-specific information at P=32 (cosine 0.86 between windows), so this is drift in a
useful direction turned wrong past the trained depth, not collapse to a constant.

## Summary

| checkpoint | curve to P=64 | divergence @8 / @32 (final hidden) | verdict |
|---|---|---|---|
| p1 (3L pure, trained 6) | 3.79585 BPB @1, 2.76517 @2, identical to @64 | rms_diff 8.1e-08 / 8.2e-08, cosine 1.0 / 1.0 | saturates at P=2 (degenerate fixed point, input-independent) |
| sft_posttrain_loop_r2 (12L residual, trained [1,2]) | tool path 42.87→48.65 nats; corrected SFTBin 3.084→7.313, base 5.033→10.310 | rms_diff 0.473 / 0.516, cosine 0.881 / 0.858 | degrades from P=1 onward |
| eyes | no checkpoint file present | n/a | not measurable |

Nothing on either existing checkpoint is still gaining at 32 passes. p1 gains only at the first extra
pass and then is an exact constant; SFT r2 was never gaining past P=1 on any correct scorer.
