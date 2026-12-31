# Joint замер после батчей 1-5, exact-dscale both, KDA bf16

Дата: 2026-12-25 04:53-04:55 MSK. GPU: RTX 5070 Ti 16 GB, torch 2.15.0+cu132.
Все GPU-прогоны под `flock /tmp/opencode/gpu_opt.lock`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
`wt-v3/src` не редактировался. `git diff | sha256sum` = `38badbfbfe2401653decd4271f2da87ee7c1f138ea616683c82f36e974e29760`.
Перед стартом `nvidia-smi` = 1704 MiB used (<2 GiB).

Артефакты под `runs/speed_window_20261224_222428/`:
- `07_dense_after_batch5.jsonl`, `07_dense_after_batch5_det_off.jsonl`
- `configs/650m_moe_after_batch5_{off,both}.toml`, `configs/650m_moe_latent_after_batch5_{off,both}.toml`
- `runs/650m_moe_after_batch5_{off,both}`, `runs/650m_moe_latent_after_batch5_{off,both}`
- `06_profile_after_all/{summary.json,top_ops.txt}`, `06_profile_moe_after_all/{summary.json,top_ops.txt}`
- `logs/07_*.log`, `logs/06_profile_*.log`

## 1. Dense 650M, 50 steps, cache=1, graph

`bench_fp4_bwd.py steps --config /home/sehaxe/dormouse2/train/configs/pretrain_v3_650m.toml --steps 50 --arms off,dw,both --step-code-cache 1`

| arm | median_ms | mean_ms | p90_ms | tok/s | peak alloc/reserved GiB | loss first | loss last | loss mean | ratio vs off | lowbit bwd counter |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| off | 622.859 | 628.078 | 658.843 | 13043.0 | 7.872 / 10.254 | 15.131416 | 10.540258 | 10.970357 | 1.000 | dw_dense 176, dx_dense 176 |
| dw | 567.949 | 567.153 | 586.054 | 14444.1 | 7.944 / 10.297 | 15.127162 | 10.524859 | 10.963037 | 0.912 | dw_fp4 176, dw_fused 176, dx_dense 176 |
| both | 509.449 | 515.269 | 549.780 | 15898.5 | 8.290 / 11.209 | 15.051098 | 10.502247 | 10.948487 | 0.818 | dw_fp4 176, dw_fused 176, dx_fp4 176 |

Все три arm: `graph=true`, `graph_fallback=None`, `step_code_cache=true`, `lowbit quantise_pair=276` у dw/both, `quantise_fp4=212` у off. both: -18.2% median, +21.9% tok/s к off.

Детерминизм: повторный отдельный прогон off (`07_dense_after_batch5_det_off.jsonl`) дал побитово одинаковый список 50 loss (max diff 0.0, loss_first/last/mean совпали). Тайминг плавает: median 622.859 -> 606.814 ms (-2.6%), mean 628.078 -> 629.363, tok/s 13043.0 -> 13016.3.

## 2. MoE, 50 steps, graph

`sgtop1_run_audit.py --config <config> --steps 50 --device cuda`. Поле `lowbit_backward` находится в `[model]` (`src/dormouse_train/config.py:53`). В копиях конфигов добавлено явно `off`/`both`, `[train] out` заменён на новые каталоги.

| model | arm | median_ms | mean_ms | tok/s median | peak GiB | dropped_total | dead_zero | train load ratio | audit load ratio | bias_sat |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 650m_moe (Fe160) | off | 405.9 | 411.6 | 20182.3 | 7.635 | 0 | 0 | 1.3879 | 2.7812 | 0.0469 |
| 650m_moe (Fe160) | both | 409.4 | 405.0 | 20008.8 | 7.788 | n/a | n/a | n/a | n/a | n/a |
| 650m_moe_latent | off | 353.9 | 347.6 | 23149.4 | 7.439 | 0 | 0 | 1.3478 | 2.5625 | 0.0156 |
| 650m_moe_latent | both | 363.9 | 366.2 | 22511.8 | 7.594 | 0 | 0 | 1.4596 | 2.4375 | 0.0156 |

Дополнительно: `dropped_before_audit` = 54950 (moe off), 66778 (latent off), 63342 (latent both); `train_dead_frac_max=0.0`, `train_entropy_norm_min` = 0.9986/0.9987/0.9986; `controller_fp32_after_bf16_train=true` у всех, где аудит дошёл. Eval bpb (шаг 49): moe off 3.121023, moe both 3.129553, latent off 3.167951, latent both 3.164566. Lowbit counters подтверждают ветку: moe off dw_dense/dx_dense 6700/6700; moe both dw_fp4/dx_fp4 6700/6700, quantise_pair 11000; latent off 8100/8100 dense; latent both 8100/8100 fp4, quantise_pair 13800. graph_replay=50 везде.

Блокер: `650m_moe_after_batch5_both` прошёл 50 шагов и записал `end` (peak 7.788 GiB, median 409.4 ms), но упал в liveness-аудите до записи `liveness.json`:
`RuntimeError: one of the variables needed for gradient computation has been modified by an inplace operation: [CUDABFloat16Type [512, 1280]], output 0 of _LowBitLinear, is at version 1; expected version 0` в `src/dormouse_train/model/lowbit_mm.py:524` (`saved = ctx.saved_tensors`), вызов из `research/sgtop1_audit.py:127` (`model.loss(...).backward()` в eager). В `lowbit_mm.py:497-507` при `both` сохраняется `out` для `output_dscale`/`both_dscale` (`:593-628`). Латентный both с тем же путём аудит проходит. Для full-width moe both dropped/liveness не получены (n/a).

Вывод по MoE: `both` не ускоряет MoE: full-width 409.4 vs 405.9 ms (+0.9%, в пределах шума), latent 363.9 vs 353.9 ms (+2.8% медленнее). Причина видна в профиле: lowbit GEMM share всего 3.3-3.4%, экспертный GEMM идёт через stacked bmm, а fp4-путь добавляет квантование/подготовку.

## 3. Профиль v4 (eager, 5 шагов, top-15 user ops, self CUDA)

Dense: `profile_650m.py --steps 5 --device cuda --out runs/speed_window_20261224_222428/06_profile_after_all`.
Флаги: `lowbit_backward=off`, `step_code_cache=true`, KDA bf16 путь. Wall 600.5 ms/step (total 599.5); forward 98.3, backward 463.4, prepare 7.4, optimizer 10.7, clip_norm 5.3, param_clip 4.9, scrub 3.3, scale_grads 3.2, finite 1.6, zero_grad 1.8. Memory peak 7.794 alloc / 7.977 reserved GiB. Доля = % от wall 600.5 ms.

| # | dense user op | ms/step | доля |
|---:|---|---:|---:|
| 1 | `aten::mm` | 276.78 | 46.1% |
| 2 | `aten::_scaled_mm` | 38.32 | 6.4% |
| 3 | `ChunkKDAFunction` | 25.68 | 4.3% |
| 4 | `aten::mul` | 23.36 | 3.9% |
| 5 | `ChunkKDAFunctionBackward` | 21.39 | 3.6% |
| 6 | `_Glu` | 20.25 | 3.4% |
| 7 | `_LowBitLinear` | 18.59 | 3.1% |
| 8 | `_GluBackward` | 16.88 | 2.8% |
| 9 | `aten::add_` | 14.04 | 2.3% |
| 10 | `ParallelAttentionFunctionBackward` | 13.30 | 2.2% |
| 11 | `aten::copy_` | 12.90 | 2.1% |
| 12 | `Optimizer.step#AdamW8Bit.step` | 9.89 | 1.6% |
| 13 | `_MixFnBackward` | 9.62 | 1.6% |
| 14 | `_KdaPackFast` | 9.37 | 1.6% |
| 15 | `_KdaPackFastBackward` | 9.26 | 1.5% |

Kernel-строки (cutlass*, glu_kernel, `_quant_fp4_kernel`, `_mix_bwd_kernel`, `_update` и т.п.) исключены как дубли родителей. KDA суммарно (fwd+bwd) 47.07 ms = 7.8%; GQA 8.13+13.30=21.43 ms = 3.6%.

MoE latent: `profile_650m.py --config runs/speed_window_20261224_222428/configs/650m_moe_latent.toml --steps 5 --device cuda --topk 60 --out runs/speed_window_20261224_222428/06_profile_moe_after_all`.
Флаги: `lowbit_backward=off`, `step_code_cache=true`. Два прогона: wall 390.1 ms (topk 30) и 408.8 ms (topk 60, run variance ~5%); таблица по второму. Phases (2-й прогон): forward 89.6, backward 259.7, prepare 16.6, optimizer 11.9, clip_norm 9.3, param_clip 5.9, scrub 3.8, finite 2.1, zero_grad 2.0, scale_grads 1.3, total 405.6. Memory peak 7.347 alloc / 7.477 reserved GiB. Доля = % от wall 408.8 ms.

| # | MoE latent user op | ms/step | доля |
|---:|---|---:|---:|
| 1 | `aten::mm` | 57.09 | 14.0% |
| 2 | `aten::bmm` | 33.42 | 8.2% |
| 3 | `ChunkKDAFunction` | 28.54 | 7.0% |
| 4 | `aten::add_` | 27.39 | 6.7% |
| 5 | `ChunkKDAFunctionBackward` | 23.00 | 5.6% |
| 6 | `aten::mul` | 22.96 | 5.6% |
| 7 | `ParallelAttentionFunctionBackward` | 16.11 | 3.9% |
| 8 | `Optimizer.step#AdamW8Bit.step` | 13.35 | 3.3% |
| 9 | `aten::copy_` | 13.06 | 3.2% |
| 10 | `_KdaPackFast` | 11.73 | 2.9% |
| 11 | `_MixFnBackward` | 9.07 | 2.2% |
| 12 | `_KdaPackFastBackward` | 8.68 | 2.1% |
| 13 | `ParallelAttentionFunction` | 8.15 | 2.0% |
| 14 | `aten::_scaled_mm` | 6.89 | 1.7% |
| 15 | `aten::mul_` | 6.72 | 1.6% |

KDA суммарно 51.54 ms = 12.6%; GQA 8.15+16.11=24.26 ms = 5.9%. `_Glu`/`_LowBitLinear` ниже top-15 (rank 18/20: 4.93/4.69 ms).

## 4. Короткий вывод

Dense 650M: top-3 обжоры: `aten::mm` 276.8 ms (46.1% шага), `aten::_scaled_mm` 38.3 ms (6.4%), `ChunkKDAFunction` fwd 25.7 ms (4.3%); если группировать KDA fwd+bwd, то 47.1 ms (7.8%) выходят на 2-е место после mm. Остаток шага уже размазан: mul 23.4, Glu 20.3+16.9, LowBitLinear 18.6, add_ 14.0, copy_ 12.9. Текущий tok/s на 50 шагах: off 13043, dw 14444, both 15899 (median 509.4 ms; off median 606.8-622.9 ms).

MoE: top-3 по строкам: `aten::mm` 57.1 ms (14.0%), `aten::bmm` 33.4 ms (8.2%), `ChunkKDAFunction` fwd 28.5 ms (7.0%); KDA fwd+bwd 51.5 ms (12.6%). Текущий tok/s: 650m_moe off 20182, both 20009; latent off 23149, both 22512. `both` на MoE выигрыша не даёт; на full-width moe both ломается eager backward в liveness-аудите (`lowbit_mm.py:524`, saved `out` version 1).
