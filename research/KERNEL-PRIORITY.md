# KERNEL-PRIORITY: 650M MoE-latent train, decode, Muon

2026-12-27, `wt-v3`, RTX 5070 Ti 16 GB, torch 2.15.0+cu132, CUDA graph on, config
`configs/650m_moe_latent_gqa.toml` (15 слоёв, KDA/KDA/GQA, E64 latent 192, stacked ternary,
lowbit `nvfp4`, `lowbit_backward="both"`, SG-Top1, AttnRes, shadow bf16, optimizer adamw8bit).
Профили сняты из снимка `src` при `HEAD=ed9e76dc`, `git diff | sha256 =
8bbdb76288fd7b497757df28bf4896a55a6186d146949e04eee88893fd8425fa` (снимок
`/tmp/opencode/kernel_priority/snap/src`; после снятия другой агент менял только `rotquant.py`).
Все GPU-команды под `flock /tmp/opencode/gpu_opt.lock`. Код не менялся, git не коммитил.

Артефакты:
- `research/KERNEL-PRIORITY.json` - сводный профиль (eager, graph, decode, muon, top_ops).
- `research/speed/runs/kernel_priority/{eager,graph,decode,muon}.json` и `*_top_ops.txt` - сырые профили.
- Скрипт: `research/speed/profile_kernel_priority.py` (50 шагов train/decode, 3 шага Muon; `record_shapes` в eager).

Протокол: train eager = 3 warmup + 50 измеренных шагов + 1 шаг под profiler; train graph =
реальный `GraphStep` (body_only для adamw8bit, optimizer вне графа), 2 warmup + 50 шагов с
CUDA events + 1 шаг profiler. Decode = B=1, `DecodeSession`, `max_seq=2048`, prefill 1984
(chunk-aligned; пул 2048 читается целиком, 50 шагов graph заканчиваются на позиции 2036), eager
шаг отдельным снимком сессии для цепочек. Muon = fp32 shadow (иначе config_validate отказывает),
`optimizer.step()` на тех же весах с random grads `1e-3`, 1 warmup + 3 шага; отдельно
изолированные замеры частей на реальных формах.

## 0. Итог в три строки

- Train graph: **192.95 ms/шаг** (42.5k tok/s), из них 75.5 ms (39%) - уже наши Triton-ядра, 55.5 ms (29%) - внешние FLA-ядра KDA/GQA, 35.1 ms (18%) - GEMM/linear (cuBLAS/cutlass), 24.4 ms (12.6%) - ATen elementwise/copy/reduce, 9.4 ms - AdamW8Bit. Главные не-GEMM цели: AttnRes mix 11.7 ms, KDA-обвязка 13.1 ms, MoE grouped/ternary 11.2 ms, fp4 quant/bwd 11.4 ms, router+liveness 5.4 ms, bf16 residual-add цепочка 9.7 ms.
- Decode graph: **2.152 ms/токен** (~465 tok/s) против eager 40.7 ms (19x). В графе всё ещё **~1094 kernel launch/токен** (~2 мкс на запуск): 29.8% - наши lowbit GEMV (204 запуска), 30.7% - 567 ATen elementwise/copy, 14.9% - прочие наши Triton, 10.4% - cuBLAS gemv/bmm. Главные цели: block0 nvfp4 dequant 0.16 ms (7.4%), слияние lowbit GEMV (0.48 ms, 144 вызова), fused KDA decode cell, fused GQA decode attention, fused MoE decode.
- Muon: `optimizer.step()` **585 ms** (медиана; 581/585/611), из них 535 ms GPU-ядер и ~50 ms хост-щелей; NS-матмулы 331 ms (4.33 TFLOP, 13.1 TFLOP/s эффективно), NS elementwise 81 ms, spectral bound 61 ms, momentum/decay/update 33 ms. Fused fp32 NS-ядро (batched, native Gram/SYRK, без transpose-копий) оценивается в **130-220 ms NS + 60-80 ms остального = 190-300 ms/шаг** (экономия 285-395 ms, 49-68%); ниже 100 ms без TF32/уменьшения числа NS-итераций упор в 44 TFLOP/s fp32 (пол 98 ms).

## 1. Train step 650M MoE-latent

### 1.1 Фазы и память

Eager 50 шагов: total median **330.62 ms**, wall 347.16 ms. Graph 50 шагов: median **192.95**,
mean 197.63, min 191.28, p95 217.32, wall 197.64 ms; peak allocated **6.634 GiB**, reserved
7.723 GiB. Graph убирает ~137 ms хост-щелей; eager kernel rows дают 221 ms GPU-времени.

| фаза eager | median ms | доля |
|---|---:|---:|
| backward (recompute включён) | 172.49 | 52.2% |
| forward | 95.10 | 28.8% |
| prepare (ternary/fp4 codes) | 19.97 | 6.0% |
| scale_grads | 13.27 | 4.0% |
| optimizer | 9.66 | 2.9% |
| clip_norm | 8.03 | 2.4% |
| param_clip | 4.34 | 1.3% |
| scrub | 3.33 | 1.0% |
| finite | 2.38 | 0.7% |
| zero_grad | 1.80 | 0.5% |

Модули forward (recompute в backward включён, ms/step): ffn 43.55, attn_gqa 6.69,
norms 2.92, head 2.07, embed 0.17; forward_other (AttnRes mixes, residual, CE, KDA) 39.71.
lowbit eager/шаг: calls 396, quantise_fp4 238, quantise_pair 56, bwd_dx_dw_dense 134/134,
bwd_dx_dw_fp4 28/28, flops 2.134e12.

### 1.2 Категории graph-шага (сумма строк профиля 193.23 ms)

| категория | ms | % | calls/шаг | источник |
|---|---:|---:|---:|---|
| наши Triton-ядра (все `_*_kernel` кроме grouped/pointwise, вкл. AdamW `_update`) | 57.35 | 29.7 | 2031 | см. 1.3 |
| FLA attention (внешняя библиотека) | 55.53 | 28.8 | 225 | `kda.py:1206`, `gqa.py:216` |
| GEMM/linear (cutlass/cuBLAS, `_scaled_mm`, bf16 `aten::mm`) | 35.13 | 18.2 | 938 | `lowbit_mm.py:818`, `moe.py:1440` |
| ATen elementwise/copy | 21.46 | 11.1 | 3351 | см. 1.4 |
| MoE grouped/ternary (наши) | 11.31 | 5.9 | 261 | `moe.py:713,774,667,831,483` |
| fused pointwise (наши: rmsnorm/glu) | 6.82 | 3.5 | 227 | `fused.py:153,174,194` |
| ATen reduce/conv/softmax/прочее | 2.92 | 1.5 | 324 | `aten::*` |
| memset/memcpy | 2.72 | 1.4 | 1331 | `Memset`, `memcpy*` |

Внутри «наших Triton» 57.35 ms: KDA own 13.12 (120 вызовов), AttnRes mix 11.67 (62), fp4
quant/bwd 11.41 (842), AdamW8Bit `_update` 9.43 (231), router+liveness 4.08 (195),
CE fused 3.11 (12), tail clip 2.62 (4), ternary prepare 0.87 (514), GQA rope 0.66 (30),
nvfp4 dequant 0.39 (21). Роутер+liveness с ATen `gatherKthValue/gatherTopK/bitonicSort`
= 5.44 ms (2.8%).

### 1.3 Топ kernels/ops train graph (share от 192.95 ms)

| # | kernel / op | ms | % | calls | file:line | тип |
|---:|---|---:|---:|---:|---|---|
| 1 | `bf16 add` (`vectorized_elementwise_kernel<4, CUDAFunctor_add<BFloat16>>`) | 9.672 | 5.01 | 526 | `model.py:1019,1034` residual adds; прочие glue | torch/eager |
| 2 | `_update` (AdamW8Bit; аннотация `Optimizer.step#AdamW8Bit.step` 9.566 - дубль) | 9.401 | 4.87 | 228 | `optim/eightbit_triton.py:41`, `eightbit.py:1198` | наше, memory-bound |
| 3 | `_mix_bwd_1p_kernel` | 8.258 | 4.28 | 31 | `attnres_mix.py:523` (launch 784) | наше |
| 4 | `cutlass3x_sm120_..._block_scaled_...` (fp4 fwd `_scaled_mm`) | 7.819 | 4.05 | 388 | `lowbit_mm.py:478,818` | GEMM |
| 5 | `chunk_kda_bwd_kernel_wy_dqkg` | 6.968 | 3.61 | 10 | `kda.py:939` -> `fla/ops/kda/chunk_bwd_wy.py:66` | FLA |
| 6 | `chunk_kda_bwd_kernel_intra` | 6.236 | 3.23 | 10 | `kda.py:939` -> `fla/ops/kda/chunk_bwd_intra.py:38` | FLA |
| 7 | `chunk_kda_fwd_kernel_wy` | 5.364 | 2.78 | 20 | `kda.py:862` -> `fla/ops/kda/chunk_fwd_wy.py:60` | FLA |
| 8 | `parallel_attn_fwd_kernel` | 5.172 | 2.68 | 10 | `gqa.py:240` -> `fla/ops/attn/parallel.py:28` | FLA |
| 9 | `parallel_attn_bwd_kernel_dkv` | 4.957 | 2.57 | 5 | `gqa.py:334` -> `fla/ops/attn/parallel.py:360` | FLA |
| 10 | `parallel_attn_bwd_kernel_dq` | 4.122 | 2.14 | 5 | `gqa.py:307` -> `fla/ops/attn/parallel.py:212` | FLA |
| 11 | `_quant_fp4_kernel` | 3.722 | 1.93 | 238 | `lowbit_mm.py:172` (launch 478) | наше |
| 12 | `_mix_fwd_1p_kernel` | 3.409 | 1.77 | 31 | `attnres_mix.py:401` (launch 729) | наше |
| 13 | `_grouped_dx_ternary_kernel` | 3.193 | 1.65 | 42 | `moe.py:774` | наше |
| 14 | `_grouped_fwd_ternary_kernel` | 2.619 | 1.36 | 42 | `moe.py:713` | наше |
| 15 | `rmsnorm_kernel` | 2.555 | 1.32 | 91 | `dormouse_kernels/fused.py:147`, `fused.py:174` | наше |
| 16 | `_quant_pair_kernel` | 2.483 | 1.29 | 56 | `fp4_bwd.py:171` (launch 486) | наше |
| 17 | `_peak_sq_kernel` + `_peak_sq_reduce_kernel` | 2.615 | 1.36 | 4 | `train/gradclip.py:154,199` (launch 741,755) | наше |
| 18 | `_bias_clamp_kernel` + `_bias_clamp_bwd_kernel` | 3.817 | 1.98 | 30 | `kda.py:308,332` (486,515) | наше |
| 19 | `_rms_gate_fwd_kernel` + `_rms_gate_bwd_kernel` | 3.654 | 1.89 | 30 | `kda.py:348,383` (537,570) | наше |
| 20 | `_kda_pack_fwd_norm` + bwd dy/dx/w/wreduce | 5.649 | 2.93 | 60 | `kda.py:91,179,237,261,435` | наше |
| 21 | `_grouped_dw_kernel` | 2.224 | 1.15 | 45 | `moe.py:667` | наше |
| 22 | `_dscale_xdx_kernel` + `_ternary_part_kernel` | 2.838 | 1.47 | 84 | `moe.py:831,483` | наше |
| 23 | fp4 bwd helpers (`_quant_rows/_amax_col/_amax_row/_pack_t/_dot_row/_reduce_sum/_step_shift`) | 5.204 | 2.70 | 548 | `fp4_bwd.py:74,263,252,117,288,349,232` | наше |
| 24 | `_ce_fwd_kernel` + `_ce_bwd_kernel` | 3.110 | 1.61 | 12 | `ce_fused.py:30,56` (95,118) | наше |
| 25 | router+liveness (`_prefix_center/ln_*`, `_router_*`, `gatherKthValue`, `gatherTopK`, `_counts_hist`, `_bucket_sort`) | 5.439 | 2.82 | 255 | `moe.py:128,172,197,222,268,334,385,439,863,882,902,3100-3124` | наше + ATen |

Полный список 160 строк: `research/speed/runs/kernel_priority/graph_top_ops.txt`.

### 1.4 Что здесь не-GEMM и что из этого torch/eager-цепочки

- **FLA 55.53 ms (28.8%)**: KDA 40.55 (fwd+bwd `chunk_kda_*`, `chunk_gla_fwd_o_gk`,
  `chunk_gated_delta_rule_fwd_kernel_h`, `chunk_gate_cumsum_*`, `l2norm_bwd`) и GQA 14.98
  (`parallel_attn_*`). Это Triton, но не наши ядра; менять только через FLA-обёртки или
  собственный fused-заменитель с parity-тестом.
- **Наши ядра вокруг attention (13.8 ms, 7.1%)**: KDA `_kda_pack_*` 5.65, `_bias_clamp` 3.82,
  `_rms_gate` 3.65 (`kda.py:91-435`), GQA rope `_rope_kernel` 0.66 (`gqa.py:78`).
- **AttnRes (11.67 ms, 6.0%)**: `_mix_fwd_1p` 3.41 + `_mix_bwd_1p` 8.26 (`attnres_mix.py:401,523`);
  31 вызов каждый = 2 mix на блок + final. Это память: fwd читает кандидатов дважды, bwd
  читает строки/градиент и пишет 4-5 общих буферов; уже fused, но не one-pass.
- **MoE (16.7 ms non-GEMM)**: grouped/ternary 11.23 (наши `_grouped_*`, `_dscale_xdx`,
  `_ternary_part`), router+liveness 5.44 (наши `_prefix_*`, `_router_*` + ATen `topk/kthvalue`
  в `moe.py:3100-3124,3316-3357`), плюс `glu`/`glu_bwd` 2.59. GEMM экспертов уже не cuBLAS: ternary
  идёт через `_TernaryGroupedGemm` (`moe.py:1300+`), block0 nvfp4 через `_StackedNvfp4`
  (`moe.py:1871`) и cutlass.
- **Lowbit/fp4 (11.41 ms, 5.9%)**: `_quant_fp4_kernel` 3.72 (238 вызовов активаций),
  `_quant_pair_kernel` 2.48 + `_quant_rows/_amax_*/_pack_t/_dot_row/_step_shift` 5.21
  (`fp4_bwd.py`), `_fill_scale` 0.17, `_prepare_ternary` + `_abs_sum` 0.70 (`lowbit_mm.py`).
  Плюс `_nvfp4_dequant_kernel` 0.39.
- **Torch/eager-цепочки, не наши ядра (24.4 ms ATen + 2.7 ms memset/memcpy = 14.0%)**:
  bf16 add 9.67 ms/526 вызовов - это residual-сложения AttnRes (`model.py:1019,1034`: 30 fwd
  add + ~31 autograd add_ grad [4,2048,1280], ~6.8 ms) и прочие glue; casts
  `converting_copy` 2.68 ms/981 вызов + `direct_copy` 1.13/301 (bf16<->fp32 в KDA/LowBit);
  `CatArrayBatchedCopy` 0.53/30 (`torch.cat` в KDA layout); scatter/gather ~1.4;
  `Memset/memset32/memcpy` 2.72 ms/1331 (зануления и копии буферов); reduce/argmax/softmax 2.92.
  Это прямой кандидат на слияние с соседними kernel/epilogue или на custom autograd
  накопление, а не на отдельные Triton-ядра того же объёма.
- **Tail/AdamW**: `_peak_sq_kernel` 2.35 + reduce 0.27; `_update` 9.43 ms/228 вызовов (8-bit
  память 2.62 GiB состояния; 650M параметров bf16+2 int8 момента = ~4-5 GB трафика на шаг,
  9.4 ms близко к HBM-полу). `_scale_clip/_scrub_check` в graph не запускаются: body_only
  откладывает clip в `_update` через `_grad_scale` (`graph.py:343-358`, `eightbit.py:1082-1195`).

## 2. Decode B=1, ctx 2048, graph

### 2.1 Итог и категории

Graph 50 шагов: median **2.152 ms/токен** (mean 2.169, min 2.144, p95 2.314; ~465 tok/s).
Eager один шаг: **40.714 ms** (mean 40.896) - 19x медленнее, CPU total 46.7 ms против 2.1 ms
GPU; graph убирает хост-щели, но не число ядер: **~1094 kernel launch/токен**, средний слот
~2 мкс. Память: peak allocated не снят отдельно в decode-режиме (модель та же, 6.6 GiB в train);
decode-сессия добавляет KV/KDA состояния ~65 MiB.

| категория | ms | % от 2.152 | calls |
|---|---:|---:|---:|
| ATen elementwise/copy (eager-цепочки) | 0.661 | 30.7 | 567 |
| lowbit/ternary GEMV (наши) | 0.642 | 29.8 | 204 |
| прочие наши Triton (`_mix`, router, nvfp4 dequant, dispatch) | 0.321 | 14.9 | 92 |
| cuBLAS GEMM/GEMV (`gemmSN_*`, `gemvx`, `gemvNSP`) | 0.224 | 10.4 | 56 |
| ATen reduce/conv/softmax | 0.127 | 5.9 | 71 |
| fused pointwise (`rmsnorm_kernel`, `glu_kernel`) | 0.083 | 3.9 | 76 |
| memset/memcpy | 0.028 | 1.3 | 40 |
| MoE grouped (`_grouped_fwd_kernel`) | 0.021 | 1.0 | 3 |

### 2.2 Топ kernels/ops decode graph

| # | kernel / op | ms | % | calls | file:line | что это |
|---:|---|---:|---:|---:|---|---|
| 1 | `_fp4_ternary_gemv_kernel` | 0.4755 | 22.1 | 144 | `lowbit_mm.py:216` (launch 450; fast path 616-629) | наши lowbit linear GEMV, 3.3 мкс/вызов |
| 2 | `_nvfp4_dequant_kernel` | 0.1598 | 7.4 | 3 | `lowbit.py:123` (launch 174); `moe.py:1876,1936` | block0: де-квантует все 64 эксперта на токен |
| 3 | `_moe_ternary_gemv_kernel` | 0.1277 | 5.9 | 42 | `moe.py:960` (launch 2162; `decode_gemv` 2152, `decode_expert` 2192) | 14 ternary слоёв x gate/up/down |
| 4 | `gemmSN_NN_kernel` + `gemmSN_TN_kernel` (fp32) | 0.1031 | 4.8 | 10 | `decode.py:650,655` | GQA scores и P@V по пулу 2048 |
| 5 | `converting_copy_kernel` bf16<->f32 | 0.0945 | 4.4 | 97 | `decode.py:600,650,655` | касты q/k/v, пула K/V, state |
| 6 | `_mix_fwd_1p_kernel` | 0.0668 | 3.1 | 31 | `attnres_mix.py:401` (launch 729) | AttnRes depth mix на токен |
| 7 | `rmsnorm_kernel` | 0.0574 | 2.7 | 46 | `dormouse_kernels/fused.py:147`, `fused.py:174` | norm1/norm2/latent norm/финальный |
| 8 | bf16 add (`CUDAFunctor_add<BFloat16>`) | 0.0574 | 2.7 | 65 | `decode.py:710,715` | residual/stream сложения |
| 9 | `aten::elementwise` direct_copy/binary | 0.155 | 7.2 | 165 | `decode.py:580-657` | fp32/bool цепочки KDA/GQA |
| 10 | `_router_gemv_kernel` + `_router_decode_norm_kernel` | 0.0707 | 3.3 | 30 | `moe.py:268,301` (launch 1612, 2958) | роутер SG-Top1 |
| 11 | `_ternary_gemv_kernel` | 0.0389 | 1.8 | 18 | `packed.py:205,293` | packed ternary GEMV (мелкие проекции) |
| 12 | `gemvNSP_kernel<float>` + `internal::gemvx` (bf16) | 0.0904 | 4.2 | 38 | `decode.py:598-601` (KDA decay MLP), `decode.py:610-612` | cuBLAS GEMV для плотных/biased linear |
| 13 | `aten::bmm` [20,1,64]x[20,64,64] | 0.030 | 1.4 | 20 | `decode.py:598-606` | KDA delta-rule state update |
| 14 | `aten::argmax` reduce | 0.036 | 1.7 | 16 | `moe.py:3120` (`_pick`), `decode.py:805-809` | выбор эксперта и токена |
| 15 | `glu_kernel` | 0.0260 | 1.2 | 30 | `fused.py:194` -> `fused.py:169` | 15 routed + 15 shared |
| 16 | `conv_depthwise2d_forward` | 0.0236 | 1.1 | 10 | `decode.py:584` | KDA short conv |
| 17 | `softmax_warp_forward` + mask fill/masked_fill | 0.0257 | 1.2 | 15 | `decode.py:652-654` | GQA causal mask+softmax |
| 18 | `_grouped_fwd_kernel` | 0.0208 | 1.0 | 3 | `moe.py:567` (launch 1127) | block0 nvfp4 experts после dequant |
| 19 | `aten::cat` / `CatArrayBatchedCopy` | 0.0206 | 1.0 | 20 | `decode.py:582` | склейка conv-окна KDA |
| 20 | `aten::index_select`/`index_copy_`/scatter | 0.045 | 2.1 | 48 | `decode.py:614-617,192-193` | cos/sin gather, KV write, роутинг |
| 21 | `_rms_gate_fwd_kernel` | 0.0096 | 0.4 | 10 | `kda.py:348` (launch 537) | KDA write RMSNorm+gate |
| 22 | `_counts_hist` + `_dispatch_offsets` + `_bucket_sort` | 0.0143 | 0.7 | 18 | `moe.py:863,882,902` | счётчики/диспатч |
| 23 | `aten::addmm` + `silu` + `softplus`/`exp`/`sigmoid`/`clamp` (fp32) | 0.15 | 7.0 | 120 | `decode.py:598-604` | KDA decay/beta/alpha eager-цепочка |
| 24 | head `gemvx` + ArgMax | 0.0238 | 1.1 | 2 | `decode.py:805-809` | head [1,128]x[128,32773] + argmax |

Полный список: `decode_top_ops.txt` (некоторые строки таблицы 2.2 сгруппированы по семейству kernel). Eager-цепочки в graph видны как 567 ATen
elementwise/copy + 71 reduce/conv/softmax = 0.79 ms (36.6%): это главным образом KDA
`_kda_step` (`decode.py:580-606`: cat, copy_ conv state, transpose, normalize, repeat_interleave,
каст в fp32, decay MLP, softplus/exp/sigmoid/clamp, state update, copy_, einsum), GQA `_gqa_step`
(`decode.py:608-657`: 3 проекции, cos/sin gather, eager rope `gqa._rotate_pairs` в `gqa.py:55,516`
= 4 mul + stack на слой, index_copy, cast пула в fp32, mask fill/masked_fill, softmax, два matmul,
cast обратно) и residual-add AttnRes (`decode.py:710,715`). Top-последовательность
lowbit GEMV 144 вызова: 4.75 ms суммарно на 10 KDA + 5 GQA + 15 MoE проекций; почти всё время
- это 3.3 мкс на запуск, а не арифметика.

## 3. Приоритетный список «что нужно нашим ядром»

Оценки выигрыша - ожидаемые ms/шаг (не измерено; вероятность и риск мои). Ранг =
`ms * P / risk`, risk: low=1, med=2, high=3. Для train доля от 192.95 ms, для decode от 2.152 ms.

| ранг | цель | текущий ms (доля) | предлагаемое ядро / фьюжн | ожидаемый выигрыш | P | риск | score | file:line |
|---:|---|---:|---|---:|---:|---:|---:|---|
| 1 | AttnRes mix train | 11.67 (6.0%) | one-pass `_mix_fwd/bwd`: читать C кандидатов один раз в SRAM/регистры (C<=5, D=1280), убрать второй проход; либо fused `mix+RMSNorm` для выхода depth_input | 2.5-3.5 ms (1.3-1.8%) | 0.65 | med | 0.98 | `attnres_mix.py:401,523`; `loops.py:268` |
| 2 | KDA own train | 13.12 (6.8%) | слить `_bias_clamp` в epilogue decay-MLP/в `_kda_pack`; слить `_rms_gate` с fp4-квантом `proj`; bwd pack dy+dx/wreduce одним запуском | 2.5-4 ms (1.3-2.1%) | 0.60 | med | 0.90 | `kda.py:91-435,486-732,1469-1502` |
| 3 | MoE grouped ternary train | 11.23 (5.8%) | gate+up одним grouped kernel (общий routed_in/offsets), GLU в epilogue, `_dscale_xdx`/`_ternary_part` в epilogue dw/dx; то же для bwd | 2-3 ms (1.0-1.6%) | 0.60 | med | 0.75 | `moe.py:483,667,713,774,831` |
| 4 | Router+liveness train | 5.44 (2.8%) | слить `_prefix_center`+`_prefix_ln_stats` в один fwd; router bwd x/w/reduce в один; `kthvalue/topk` margins в один kernel или liveness раз в 2-4 шага | 1.2-1.8 ms (0.6-0.9%) | 0.70 | med | 0.53 | `moe.py:128,172,197,222,268,334,385,439,3100-3124` |
| 5 | fp4 quant + bwd helpers train | 11.41 (5.9%) | слить `_quant_rows`+`_amax_*`+`_pack_t` в один проход; `_quant_fp4` в epilogue rmsnorm/lowbit для общих активаций; `_reduce_sum` в `_dot_row` | 1.5-2.5 ms (0.8-1.3%) | 0.50 | med | 0.50 | `lowbit_mm.py:172,279-301`; `fp4_bwd.py:74-349` |
| 6 | bf16 add/residual train | 9.67 (5.0%) | `running` как `SharedCandidate` в mix (убрать autograd `add_` град-аккумуляции), inline add в producer epilogue; убрать `cat`/casts в KDA layout | 1.5-2.5 ms (0.8-1.3%) | 0.50 | med-high | 0.40 | `model.py:1019,1034`; `attnres_mix.py:701+`; `kda.py:1310` |
| 7 | AdamW8Bit update train | 9.43 (4.9%) | все 228 `_update` в `_update_batched` (мелкие параметры уже батчатся: 3 вызова); одна/две launch-группы вместо 228 | 0.8-1.2 ms (0.4-0.6%) | 0.60 | low-med | 0.30 | `eightbit_triton.py:41,119`; `eightbit.py:1082-1195` |
| 8 | Decode block0 nvfp4 dequant | 0.160+0.021 (8.4%) | не де-квантовать все 64 эксперта на токен: кэш bf16-стека block0 один раз (75 MiB) или nvfp4/int4 pack + выборочный GEMV выбранного эксперта; убрать `_grouped_fwd` | 0.13-0.16 ms (6-7.4%) | 0.90 | low | 0.14 | `lowbit.py:123,174`; `moe.py:1876,1936,2382,3672` |
| 9 | Decode lowbit GEMV fusion | 0.4755 (22.1%, 144 запуска) | multi-output GEMV: q_lat+kv_lat (общий x), q_up+kv_up, shared gate+up+GLU, GQA q/k/v одним kernel; сократить 144 -> ~80 запусков, читать x один раз | 0.14-0.20 ms (6.5-9.3%) | 0.85 | low-med | 0.10 | `lowbit_mm.py:216,442-450,616-629`; `decode.py:580,610-612` |
| 10 | Decode KDA fused cell | ~0.5-0.6 (23-28%) | один Triton на слой: conv update+silu+split+l2norm+decay/beta+fp32 state update+output RMS gate; оставить только gemv проекций | 0.25-0.35 ms (12-16%) | 0.55 | high | 0.055 | `decode.py:580-606`; `kda.py:1469-1502` |
| 11 | Decode GQA fused decode attn | ~0.25 (11-12%) | RoPE+KV write+flash-decode online softmax по bf16 пулу 2048+выход, без fp32 каста пула и mask fill каждый шаг | 0.10-0.15 ms (5-7%) | 0.65 | med-high | 0.034 | `decode.py:608-657`; `gqa.py:55,516` |
| 12 | Decode MoE router/expert | 0.128+0.071+0.026+0.015 (11%) | fused router norm+gemv+top1/sigmoid; gate+up+GLU одним kernel; down+combine одним; fused dispatch для block0 | 0.06-0.10 ms (3-5%) | 0.65 | med | 0.026 | `moe.py:268,301,960,2152,2192,3440,3478` |
| 13 | Decode mix+norm fusion | 0.067+0.057 (5.8%) | объединить `_mix_fwd_1p` с последующим RMSNorm norm1/norm2; fused residual_norm там где ещё 2 ядра | 0.03-0.04 ms (1.5-2%) | 0.60 | med | 0.011 | `attnres_mix.py:401`; `block.py:120`; `fused.py:153,174` |
| - | **Muon fused NS (отдельно, вне прод-пути)** | **585 ms** весь Muon.step; NS 412 | batched fp32 native-Gram/SYRK NS + fused momentum/SB/colrow/update (см. §4) | **285-395 ms** на Muon.step (49-68%), полный eager шаг 892 -> ~500-600 ms | 0.55 | high | 60.5* | `optim/muon.py:53-100,224-242` |

\* Muon масштабируется абсолютными ms, но не активен в прод-конфиге (`optimizer=adamw8bit`);
если Muon проходит BPB-гейт - это приоритет #1 по формуле. Для train/decode выше ранг дан
по абсолютному выигрышу в ms; по доле decode-цели 8-12 дают 25-40% decode-шага при риске
в 3-10 раз меньшем, чем train-фьюжн.

### 3.1 Что фьюзить (кратко по механике)

- **gate+up+GLU** уже частично: train dense SwiGLU идёт через `glu_kernel`/`_GluPacked`
  (`fused.py:194,321`), но MoE ternary fwd делает два отдельных `_grouped_fwd_ternary_kernel`
  для gate/up и отдельный `glu_kernel` 60 вызовов; fwd-слияние читает routed_in и offsets один раз.
  В decode shared/routed делают `_fp4_ternary_gemv`/`_moe_ternary_gemv` парами + `glu_kernel`.
- **RMSNorm+quant**: `rmsnorm_kernel` 2.56 ms train / 0.057 ms decode и `_quant_fp4_kernel`
  3.72 ms train; оба читают/пишут один и тот же `[8192,1280]` bf16. Эмитить fp4 codes/scale
  из epilogue нормы, когда норма потребляется только lowbit-проекцией, и переиспользовать
  их для q/k/v (норма одна, потребителей 2-4).
- **RoPE**: в train `_rope_kernel` 0.66 ms (30 вызовов) уже ок; в decode `_gqa_step` использует
  eager `_rotate_pairs` (4 mul + stack на слой, `gqa.py:55,516`), а не `_rope_kernel`; fused
  decode attention убирает его целиком.
- **KDA pack**: `_kda_pack` уже fused (5.65 ms), но bwd разбит на dy/dx/w/wreduce (4 запуска);
  `_write` `_rms_gate` (3.65 ms) + `proj` lowbit quant - кандидат на epilogue.
- **MoE dispatch**: train `_forward_compact` (dropless, `moe.py:3609`) уже на наших
  `_counts_hist/_dispatch_offsets/_bucket_sort` (0.46 ms) + scatter 1.25 ms; decode fast path
  ternary `decode_expert` не использует dispatch, но block0 nvfp4 идёт через
  `_stacked_experts_compact` и де-квант всего стека (0.16 ms).
- **Adam/optimizer**: train `_update` 228 запусков, 9.4 ms - memory-bound; батчинг даст
  ~1 ms, не главный приоритет. Muon AdamW-плечо (321 тензор, 14.4M элементов) входит в
  50 ms хост-щелей - батчить вместе с Muon-ядром.
- **Tail**: в graph body_only clip уже отложен в `_update`; `_peak_sq` 2.35 ms - чтение всех
  градиентов (~650M bf16) для per-param cap; меньше уже не сделать без смены семантики.

## 4. Muon

### 4.1 Профиль Muon.step

Стенд: `optimizer="muon"`, `shadow_dtype="fp32"` (config_validate требует `adamw8bit` для bf16
shadow), `grad_checkpoint=False`, 255 Muon-тензоров 637.5M элементов + 321 AdamW-тензор 14.4M;
state momentum fp32 2.48 GiB, peak 7.44 GiB. Медиана `optimizer.step()` = **584.95 ms**
(581.0 / 585.0 / 611.1; mean 592.35).

| часть | ms GPU | % шага | примечание |
|---|---:|---:|---|
| Newton-Schulz matmuls (5 итераций: 3 matmul/итер) | 331.0 | 56.6 | 3D эксперты bmm 225.2 (225.2 = 990 bmm вызовов: 675 NS + 315 SB; 3D NS 123.88+81.20+20.09), 2D `1280x1280` 87.8 (450 mm), малые 2D ~18 |
| Newton-Schulz elementwise (`add`/`mul` полинома) | 81.2 | 13.9 | 3D ~80, 2D ~12; всего `aten::add` 53.8 + `aten::mul` 36.4 = 90.1, остаток add ~9 - AdamW/прочее |
| spectral bound + нормировка | 61.3 | 10.5 | 3 power-итерации: matmuls 30.3 bmm + 9.1 mm; norms/div/clamp/topk/gather/max 22.2; SB FLOPs 0.036 TFLOP |
| momentum + decay + param add | 32.8 | 5.6 | `buffer.mul_(0.95).add_(g,0.05)` + `param.mul_`/`add_(dir,-lr*sqrt(n))`; ~30.5 на 637M, остаток AdamW |
| colrow (2 norm + 2 div pass) | 10.0 | 1.7 | 3D/2D norms 3.15 + div_ ~6.8 |
| transpose `.contiguous()` | 7.7 | 1.3 | 45 3D-тензоров (30 x [64,1024,192] -> [64,192,1024]) |
| AdamW-плечо (321 тензор) + прочее GPU | 11.2 | 1.9 | embed/head/vectors, ~4-11 ms GPU + часть хост-вызовов |
| **GPU-ядра итого** | **535.2** | 91.5 | сумма строк profiler |
| хост-щели/запуск | ~49.8 | 8.5 | 16,628 `cudaLaunchKernel` + 5,610 `cuLaunchKernel` + 3,420 `cudaLaunchKernelExC` за шаг |

3D-эксперты ([64,1024,192] x30 и [64,192,1024] x15, 2880 матриц, 566M из 637.5M элементов)
дают 225.2 ms (68% NS-матмулов) и 2.38 из 4.33 TFLOP; 30 матриц `1280x1280` дают 87.8 ms
(1.89 TFLOP). `aten::bmm` 990 = 315 SB + 675 NS, `aten::mm` 4620 = 1470 SB + 3150 NS (255
Muon тензоров: 45 3D + 210 2D). Изолированные замеры (median 3) дают `polar([64,1024,192])`
7.51 ms x30 = 225.3 ms, `polar([64,192,1024])` 7.63 x15 = 114.5 ms,
`polar([1280,1280])` 3.51 x30 = 105.3 ms; они завышены латентностью запуска на вызов (сумма
684 ms > шаг 585 ms), но подтверждают порядок: NS 514/684 = 75% bear, SB 146/684, colrow 40/684.
Пиковая fp32-производительность 5070 Ti ~44 TFLOP/s даёт жёсткий пол **98 ms** только на
NS-матмулы при текущих 4.33 TFLOP (наши фактические 13.1 TFLOP/s = 30% пика).

### 4.2 Дизайн fused-ядра Newton-Schulz

Цель: один-два Triton-запуска на стадию на все 2880 матриц, fp32, без transpose-копий и без
255 Python-итераций.

1. **Native Gram SYRK вместо `work@work.T`**: для `W [r,c]` с m=min(r,c), n=max(r,c) и
   `m<=n` (эксперты 1024x192 -> m=192) считать `G = W^T W [m,m]` симметричным (только верхний
   треугольник, `n*m*(m+1)/2` FLOPs вместо `2*n*m^2`: для m=192,n=1024 грам 75.5 -> 37.9M
   FLOPs/итер); `P = b*G + c*G^2` (m x m, симметрично, `m^3`/2); затем `W' = a*W + W@P`.
   Это убирает `.contiguous()` transpose на 30 3D-тензорах (7.7 ms) и сокращает NS FLOPs
   с 4.33 до ~3.3 TFLOP (на 24%; для 3D 27%, для квадрата 17%).
2. **Батч по всем матрицам через таблицу указателей**: один kernel-стадия на итерацию, grid по
   (matrix_id, tile_m, tile_n), метаданные `(ptr, rows, cols, stride)` в int64 тензоре;
   эксперты `[64,1024,192]` уже contiguous, 2D-классы складывать в workspace по форме
   (`30 x 1280x1280` = 196 MB, копия ~0.5 ms) или тоже через указатели. 5 итераций x 2-3
   стадии (syrk / poly / apply) = 10-15 запусков вместо ~22k.
3. **Слияние epilogue**: `apply` пишет сразу `a*W + W@P` (убирает отдельные NS add/mul 81 ms);
   `colrow` (2 нормы+дел) и `param.mul_(1-lr*decay); param.add_(dir, -lr*sqrt(n))` свести в
   2 прохода (норм-редукция + scale/update) вместо 4+2; momentum `buf = mu*buf+(1-mu)*g`
   объединить с подсчётом row-norms для spectral bound (один проход по буферу).
4. **Spectral bound**: fusing 3 итераций block-power в один kernel на матрицу (читает x из L2;
   для 50 MB экспертного тензора L2 48 MB почти покрывает набор) - 61.3 ms -> ~20-30 ms;
   либо для 2D-классов оставить batched. Точность偏低 (lower bound) сохранить как сейчас,
   иначе сломается parity/BPB; параметр `NS_BLOCK=4, NS_POWER_ITERS=3`.
5. **Опции второй фазы** (после fp32-ядра): TF32 tensor cores в `tl.dot` (2-4x throughput,
   но polar error ~1e-3 против 1e-6 в тесте `test_polar_matches_the_svd_factor`; нужен флаг и
   отдельный BPB/update-cosine гейт) и Polar Express / 3-4 итерации с новыми коэффициентами
   (минус 20-40% FLOPs; gate: `polar` error <=1e-4 на спектре реальных градиентов + BPB).

Оценка ms (5070 Ti, fp32):
- NS matmul: 3.3 TFLOP при 15-25 TFLOP/s эффективно (текущие 13.1) = 132-220 ms; с учётом
  fused epilogue и батчинга без elementwise 81 ms -> **130-220 ms** против 412 ms сейчас.
- SB fused: 20-30 ms против 61 ms; colrow+momentum+update fused: 25-35 ms против 50.7 ms
  (память 637M x 4B x ~10 проходов ~25 GB / ~700 GB/s = 36 ms пол).
- AdamW-плечо + хост-щели: 10-15 ms против ~60 ms (11 GPU + 50 хост).
- **Итого optimizer.step() 190-300 ms** (медиана ~230), экономия **285-395 ms (49-68%)**,
  ускорение 2.0-3.1x. Полный шаг Muon: 892 ms (замер прошлого гейта) -> ~500-600 ms;
  если разрешить body_only CUDA graph с Muon вне графа (сейчас trainer.py:350-354 запрещает
  cuda_graph для muon) - ~350-450 ms. Ниже ~100 ms без TF32/сокращения итераций не уйти.

### 4.3 BPB-гейт Muon: что перепроверить

Прошлый прогон (`/tmp/opencode/muon_eval`, 2026-12-26, 200 шагов, seed 7, 8192 ток/шаг,
base200 = 2.6619 BPB):

| arm | lr_muon | BPB | Δ BPB | step ms |
|---|---:|---:|---:|---:|
| adamw8bit, bf16 shadow, graph | - | 2.6619 | 0 | 193 |
| muon, fp32 shadow, eager | 2.5e-4 | 2.8518 | +0.1899 | 892 |
| muon, fp32 shadow, eager | 0.01 | 2.9199 | +0.2580 | 892 |
| muon, fp32 shadow, eager | 0.02 | 2.9288 | +0.2669 | 892 |

Гейт `tools/bpb_gate.py`: максимальная дельта +0.01 BPB, по умолчанию 3 seed. Прошлый - один
seed, один прогон без тюнинга, и три конфаунда:

1. **lr не калиброван**. При равном lr первый шаг Muon и AdamW дают одинаковый RMS
   (`tests/test_muon.py:136`), но установившийся вес Muon ~5x горячее при том же lr
   (`research/LR-MUON.md`: AdamW RMS 0.19*lr, Muon 1.0*lr). База - `lr=2e-5`; минимальный
   Muon lr 2.5e-4 = 12.5x базы (~60x по установившемуся RMS), 0.01/0.02 - 500-1000x. Ниже
   2.5e-4 не пробовали. Сетка для перепроверки: `lr_muon ∈ {4e-6, 1e-5, 2.5e-5, 5e-5, 1e-4,
   2.5e-4}` (нижний край = RMS-match 0.19*2e-5 ≈ 3.8e-6), сначала 50-шаговый loss-пробник,
   затем 200 шагов x 3 seed; отдельно проверить `lr_adamw` плеча (в гейте 2e-5, дефолт
   `config.py:243` = 2e-4) и что `peak_lr` групп масштабируется расписанием одинаково.
2. **Разная точность shadow**: base - bf16 shadow + стохастическое округление AdamW8Bit,
   Muon - legacy fp32 (config_validate запрещает bf16 shadow с muon, `config_validate.py:220-224`;
   `config_load.py:87-96` разрешает fp32 только при отсутствии ключа). Нужен контроль
   adamw8bit с fp32 shadow (или adamw fp32) на том же 200-шаговом окне, либо разрешить bf16
   shadow для Muon с fp32 momentum и SR-округлением в fused update; иначе дельта BPB
   смешивает оптимизатор и точность мастера.
3. **Разные гиперпараметры AdamW-плеча**: baseline AdamW8Bit betas `(0.9, 0.999)`
   (`eightbit.py:1301`), Muon AdamW-плечо betas `(0.9, 0.95)` (`muon.py:40-41`); выровнять
   betas или прогнать контроль. Warmup 2% от 200 = 4 шага при горячем lr; grad_norm последнего
   шага 11.9-22.3 против 7.6 у базы - признак перегрева.

Дополнительно к проверке (не только lr):
- **Точность polar**: `spectral_bound` заменён (в рабочем дереве и в прогоне 26.12) на нижнюю
  оценку `||x@block||_max` с 3 степенными итерациями вместо QR+eigvalsh; тест допускает
  отношение sigma_max/bound <=1.5 и polar error <=1e-3 на патологических спектрах, но не
  проверяет реальные градиенты. Если bound занижен, sigma_max/bound >1, квинтика 5 шагов может
  не сойтись; измерить `cos(polar(m), svd_polar(m))` и ошибку на реальных momentum-матрицах
  (2D и 3D эксперты) до/после смены `spectral_bound`.
- **3D эксперты как Muon-матрицы**: 45 стеков x64 эксперта = 88.8% элементов; у эксперта
  ~128 токенов/шаг на 64 эксперта, ранг градиента мал, ортогонализация всех 192 направлений
  может усиливать шум. Абляция: Muon только 2D (эксперты в AdamW) против 2D+3D; отдельно
  проверить, что мелкие 2D `(20,64)/(256,64)/(20,1280)` не лучше в AdamW.
- **Nesterov/калибровка**: в `muon.py:239-242` моментум простой
  `buf=mu*buf+(1-mu)*g`, без Nesterov-формы KJ; `tools/muon_calibrate.py` меряет RMS шага по
  формам, но не покрывает 3D. Проверить Nesterov и `sqrt(n)` vs `max(1,m/n)**0.5`.
- **Горизонт**: 200 шагов = 1.64M токенов; data-efficiency Muon может требовать 1000-2000
  шагов. Для честного вывода: 3 seed x 200 шагов для гейта и отдельный 1000-2000-шаговый
  прогон лучшего lr против AdamW; bf16/fp32 shadow и betas держать одинаковыми между руками.

Минимальный следующий эксперимент: (a) 50-шаговый пробник lr_muon {4e-6,1e-5,2.5e-5,5e-5,1e-4,2.5e-4}
на fp32 shadow; (b) 3-seed 200-шаговый гейт лучшего lr с контрольным adamw8bit на fp32 shadow и
выровненными betas; (c) параллельно проверить `spectral_bound` vs SVD на реальных momentum.

## 5. Риски и ограничения измерений

- Профили сняты на текущем дереве с `lowbit_backward="both"` и `moe_dispatch="stacked"` (при
  `_MOE_COMPACT=1` реально идёт `_forward_compact`/`_TernaryGroupedGemm`; см. `moe.py:1081,3609`).
  После правок других агентов (`rotquant.py` и др.) доли могут сдвинуться на 1-3 ms.
- Eager train wall 347 ms против graph 193 ms: eager profiler завышает время kernel-строк из-за
  хост-щелей; доли в таблицах train взяты из graph-профиля (сумма строк 193.23 ms совпадает с
  median 192.95). Eager-таблица фаз нужна для проверки порядка и tail-фаз.
- Decode профиль: prefill 1984, max_seq 2048; attention читает весь пул 2048, state KDA нёс
  1984-2036 токенов; при другом prefill длины время GQA softmax/матмулов изменится
  пропорционально пулу, но launch-count (~1094) и низкие доли останутся.
- Оценки выигрыша в §3/§4 - аналитические/из микро-профиля, не проверены реализацией.
  Каждый пункт требует parity-теста против текущего выхода и BPB-гейта (особенно KDA/GQA
  decode, fp4 bwd, AttnRes one-pass, Muon).
- Muon измерен на random grads; реальные градиенты могут дать другую эффективную
  производительность (и другую точность polar). Muon `optimizer.step()` здесь 585 ms, в
  прошлом гейте полный eager шаг 892 ms (вычитание ~307 ms forward/backward + tail даёт
  оценку optimizer ~525 ms; разница из-за random grads/клока/профиля).
