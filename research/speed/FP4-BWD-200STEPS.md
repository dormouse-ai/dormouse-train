# FP4 backward 200-step quality gate (batch 2)

Date: 2026-12-25. Host: single GPU (`nvidia-smi` ~1.6 GiB baseline before run).
Config: `/home/sehaxe/dormouse2/train/configs/pretrain_v3_650m.toml`.
Worktree: `wt-v3` (src unchanged; `research/bench_fp4_bwd.py` got one added output field `losses` to dump the per-step loss curve).
Raw JSONL: `/tmp/opencode/fp4_bwd200.jsonl`.

## Method

- Command (under `flock /tmp/opencode/gpu_opt.lock`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`):
  `uv run --no-sync python research/bench_fp4_bwd.py steps --config .../pretrain_v3_650m.toml --steps 200 --arms off,dw,both --step-code-cache 1 --out /tmp/opencode/fp4_bwd200.jsonl`
- Identical synthetic token batches for every arm (`seed=7`, generator `seed+1000`), 3 warmup steps then 200 measured steps, `graph=true`, `step_code_cache=true`.
- Per-step loss series captured from `result.loss` after each measured step.

## Results (200 steps)

| arm | median_ms | Δtime vs off | Δloss mean | Δloss last | max abs Δloss (step) | peak_alloc GiB | peak_reserved GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| off | 977.184 | - | - | - | - | 8.657 | 11.178 |
| dw | 910.538 | -66.65 ms (-6.8%) | -0.005222 | -0.002159 | 0.102867 (s7) | 8.676 | 11.184 |
| both | 827.667 | -149.52 ms (-15.3%) | +0.015241 | +0.044411 | 0.116150 (s5) | 9.056 | 12.129 |

Peak is `peak_alloc_gib` / `peak_reserved_gib`; `both` costs +0.40 / +0.95 GiB over off.
p90 ms: off 1002.802, dw 936.020, both 840.725. Tokens/s: off 8342.5, dw 8925.0, both 9865.2.

## Loss trajectory (cancellation check)

Δ = arm_loss - off_loss at the same step. 20-step block means of Δ:

| steps | dw | both |
|---|---:|---:|
| 1-20 | -0.0312 | -0.0531 |
| 21-40 | -0.0092 | -0.0155 |
| 41-60 | -0.0022 | -0.0024 |
| 61-80 | +0.0023 | +0.0157 |
| 81-100 | -0.0019 | +0.0368 |
| 101-120 | -0.0024 | +0.0385 |
| 121-140 | -0.0027 | +0.0318 |
| 141-160 | -0.0020 | +0.0309 |
| 161-180 | -0.0007 | +0.0387 |
| 181-200 | -0.0021 | +0.0309 |

- `dw`: early transient (-0.043 first, max |Δ| 0.103 at step 7) decays to a stable bias around -0.002. Steps 80-200 mean Δ -0.0019, mixed sign (35/121 positive), max |Δ| 0.0162; slope over all steps +9.7e-5/step is transient decay, not growth. Last 50 mean -0.0014, last 10 mean -0.0025.
- `both`: after the shared early transient, Δ crosses zero near step 65 and drifts positive to ~+0.03 to +0.039 per 20-step block. Steps 80-200: all 121/121 steps positive, mean +0.0346, max |Δ| 0.0574, last 50 mean +0.0345, last 10 mean +0.0349, last +0.0444. Linear fit slope +4.15e-4/step. This is the `cheap_dscale = sum(dt_fp4*code)` cancellation signature: systematic quality loss that grows with training and does not decay.

## Verdict

- `dw` (66.7 ms saved, 6.8%): quality gate PASS. Use as the safe fp4 backward arm default.
- `both` (149.5 ms saved, 15.3%): quality gate FAIL. Systematic loss degradation ~+0.035 (late window) / +0.044 last, all late steps positive, growing with training. Do not enable as default while it uses approximate `cheap_dscale`.
- Fix path if `both` is wanted: make dscale exact (`identity_dscale` without dense dx: dense identity `sum(g*(x@code^T))` or equivalent) and re-run this 200-step gate; cheap cancellation is not acceptable without a correction.

## Risks / caveats

- Synthetic random tokens, 650M config, 200 steps: relative loss gap is meaningful (consistent sign/drift), absolute BPB on real corpus may differ; final promotion of `dw` should still ride the normal 600M/650M config regression.
- `both` peak reserved 12.129 GiB vs 11.178 (off), 11.184 (dw): safe on 16 GiB card here, but tighter long-run margin.
- `dw` early transient (Δ first -0.043, max 0.103) is same-order as fp4 rounding noise and washes out by step 60; keep an eye on longer runs if strict early-loss parity matters.
