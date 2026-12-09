# Numerical anomaly audit, 2026-12-09

Scope: `src/dormouse_train/`, the ternary training path, held-out reporting.
Method: static audit against the ten known defect classes, one 100-step
`torch.autograd.set_detect_anomaly(True)` run, and independent recomputation of
the reported held-out numbers. No git, no commit.

## Findings, ranked by severity

| location | class | symptom if triggered | severity | found by |
|---|---|---|---|---|
| `model/lowbit_mm.py:158-191` | precision at a boundary (e4m3 scale) | `sf` is clamped to `2^-9` for the codes (line 160), but the GEMM scale buffer stores the unclamped `s8` (line 186). When `amax/6` rounds to zero (`amax < 0.00586`) the stored scale is 0, so that row's whole projection is multiplied by zero. Reproduced on CPU: `amax=0.005` stores `0.0`, dequantised max `0.0` against `0.005`. | **high** | static + failing test |
| `model/slots.py:144-151`, `train/checkpoint.py:116` | `state_dict` completeness | `codes`, `scales`, `keys`, `tokens` are registered `persistent=False`. `save()` writes `model.state_dict()`, so every written slot is absent from the checkpoint and a reload misses. Test: two written facts, `state_dict` round trip, both lookups miss. | **high** | failing test |
| `model/fp4_bwd.py:236-258` + `model/lowbit_mm.py:462-467` | scale double-update | `quantise_transposed` already runs `_step_shift_kernel` (line 257); the caller then `unscale`s with the new factor and calls `step()` again on a cleared ROWMAX, moving the shift to `2^24`. The next dW quantisation uses `2^24` while unscaling by an unrelated power of two. The whole `_BWD` path is unreachable: `set_backward` has no caller and no config field, so `_BWD` stays `off`. | **high (latent)** | static |
| `train/trainer.py:454-466` | ordering / state mismatch | `average.update()` runs before `bound.step()`. The saved and evaluated weight average is pre-spectral-rescale; the live checkpoint is post-rescale. `bpb_avg` therefore measures weights that may sit outside `loop_spectral`. | medium | static |
| `eval/sft.py:50`, `train/trainer.py:658`, `tools/build_sft_merged.py:183-200`, `tools/build_sft_mix.py:413` | denominator mismatch | SFT loss is nats per assistant token (`mask.sum()`); BPB divides it by `bytes_per_token` measured over every stream token, prompts included. Test: reported `7.4257` against `8.8061` bits per assistant byte (18.6% low). Whole-stream measurement on shipped data: 3.13 against 2.96 bytes/supervised token (chat), 2.82 against 2.29 (merged). | medium | failing test + measurement |
| `train/gradclip.py:90-99` | reference from a different stream | A parameter whose first gradient is exactly zero stores `reference=0`; every later `ceiling` is 0, `factor` is 0, and the gradient is zeroed forever. Test: zero first grad, then ones; final grad max is `0.0`. Not hit in the 100-step run (all first gradients nonzero). | medium | failing test |
| `train/trainer.py:133`, `train/checkpoint.py:52-75` | checkpoint completeness (RNG) | The build re-seeds from `train.seed` on every start; the checkpoint has no CPU/CUDA RNG state. A resume restarts stochastic rounding (`optim/eightbit.py:83,431`), patch dropout (`model/local.py:33-38,64-69`), loop-depth sampling (`trainer.py:377`) and slot sampling, so it is not the uninterrupted trajectory. | medium | static |
| `model/moe.py:185-194` | reduction order | Capacity dispatch `out.index_add_` on CUDA adds repeated token rows atomically, so the same seed and batch can sum in a different order. This is the class of the earlier 0.548-nat dispatch discrepancy. Not measured here: no CUDA device. | medium (unverified) | static |
| `model/moe.py:71-76` | `state_dict` completeness | `balance_bias`, `pending_hits`, `dropped` are non-persistent. A resume restarts the load-balancing bias at zero; routing differs for many steps. The module docstring names this omission explicitly. | low | static + `state_dict` check |
| `model/patch.py:236-239` | objective contamination | `patch_loss` adds `model._aux` without the `self.training` guard the dense path has. The `byte_p4*` configs have `delta_experts=32`, so their eval BPB includes the delta load-balance term. Measured on a small patch+delta model: `1.24e-5` nats of 4.19, negligible numerically. | low | runtime check |
| `eval/bpb.py:44-53`, `train/trainer.py:88`, `data/manifest.py:157` | denominator from another stream | A missing heldout manifest silently falls back to the training stream's `bytes_per_token`; `heldout_bytes_per_token` only checks `>0`, and `Trainer` never calls `check_manifest`, so a stale manifest with the wrong token count is accepted. Not tied to a shipped run. | low (unverified) | static |
| `model/hbit.py:82-95` | dead flag | `HBit(bits=8)` is accepted but `forward` only branches on `bits == 4` for the rotation and always calls the 4-bit `quantize_int4`; an 8-bit config runs four bits. No config uses 8. | low | static |

No config field is read nowhere: every `ModelConfig`/`TrainConfig` field has at
least one attribute read outside `config.py`. The only dead mechanism found is
the `set_backward` four-bit backward path.

## Runtime check

100 steps, `layers=2 d_model=32 d_ffn=64 vocab=256 seq=16`,
`weight_qat=ternary_native`, `ffn_tsct_rank=8`, `loop_passes=2`,
`AdamW(lr=1e-3)`, `torch.autograd.set_detect_anomaly(True)`, CPU, 14.9 s.

Loss `6.605869 -> 5.821619`; non-finite losses: none; activation layers: 20;
parameters: 48; optimizer state tensors: 96.

| stream | max | min |
|---|---|---|
| activation (all 20 layers) | `7.527e0` (head) | `7.276e-10` (block 0 mlp.down) |
| gradient (48 params) | `7.463e-1` (block 1 o_proj.scale) | `6.007e-11` (block 1 q_proj.weight) |
| Adam moments (96 tensors) | `6.012e-1` | `5.799e-18` |

No layer exceeded `1e4`, none went below `1e-30`; no NaN/Inf. Per-block:
block 0 attention weights `0.148 / 2.51e-10`, FFN factors `3.20e-3 / 3.04e-9`,
scales `0.663 / 1.57e-6`, norms `3.63e-2 / 5.12e-8`; block 1 attention
`0.0964 / 6.01e-11`, FFN `5.85e-3 / 1.11e-9`, scales `0.746 / 4.60e-5`, norms
`2.15e-2 / 3.09e-8`; embed `0.158 / 3.12e-10`; loop gates `2.49e-3 / 2.14e-5`;
final norm `0.107 / 1.38e-5`.

## Reported-number verification

- Plain held-out: `heldout_loss` `5.016177972157796` against a manual
  `F.cross_entropy(model(x), y).mean()` over the same windows,
  `5.016177972157796`, difference `0.0`. `bpb` used the heldout manifest's
  `4.2`, giving `1.7230512106305975`, exact.
- SFT: the denominator is the mismatch in the table. The synthetic test in
  `research/audit_cases.py` is the failing proof.

## Tests

`PYTHONPATH=src .venv/bin/python -m pytest research/audit_cases.py -q`

Four tests were written and failed before any fix:

1. `test_a_written_slot_survives_state_dict_round_trip`: both written facts lost.
2. `test_the_per_parameter_clip_recovers_from_a_zero_first_gradient`: gradient
   stays `0.0`.
3. `test_the_fp4_forward_scale_is_not_zero_below_the_e4m3_floor`: stored scale
   `0.0` at `amax=0.005`, decoded max `0.0`.
4. `test_sft_bpb_divides_assistant_nats_by_assistant_bytes`: `7.4257` reported
   against `8.8061` correct.

The fp4 and slot tests fail on the first assertion, so they test the defect,
not a guard added after it. The other tests pass in the repository's own suite
only because no test exercises these paths.

## Unverified

- CUDA-only: capacity-dispatch atomic order (`moe.py:194`), the fp4 forward bug
  on a real card (the arithmetic is reproduced on CPU, the Triton kernel was not
  executed), and the fp4 dW path (unreachable).
- Magnitude of the pre-spectral weight average; the ordering is proven, the
  divergence was not measured on a run with `loop_spectral` active.
- RNG-resume divergence: the missing state is proven, the numerical gap is not
  measured.
