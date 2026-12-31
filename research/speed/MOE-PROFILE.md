# MOE-PROFILE — 650M MoE шаг после батчей 1–2

2026-12-25, `wt-v3`, RTX 5070 Ti 16 GB, torch 2.15.0+cu132. Все GPU-запуски под `flock /tmp/opencode/gpu_opt.lock`; `wt-v3/src` не менялся.
Конфиги-копии с новым `out`: `runs/moe_after_batch/configs/{650m_moe,650m_moe_latent}.toml` (старые run-каталоги не перезаписаны).
Артефакты: `runs/speed_window_20261224_222428/03_profile_moe/` (summary.json, top_ops.txt), `runs/moe_after_batch/` (runs, liveness.json, profile_moe.log, 03_profile_shapes.json, 03_moe_layer_profile.json, layer_profile.log).

## 1. Итог 50-шагового замера (current code)

| прогон | было median ms | стало median ms | Δ | tok/s | peak GiB | dropped/50 шагов | dropped % | load_max_ratio (audit / train cum) | bias_sat |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `650m_moe` E64 Fe160 cap256 | 926.75 | **750.70** | −176.1 (−19.0%) | **10912.5** | 7.549 | 55035 | **13.44%** | 2.8125 / 1.455 | 0.0312 |
| `650m_moe_latent` E64 ell192 Fe1024 cap256 | 890.40 | **718.40** | −172.0 (−19.3%) | **11403.1** | 7.375 | 61620 | **15.04%** | 2.5625 / 1.4049 | 0.0156 |

Старые значения — `runs/speed_window_20261224_222428/05_{moe,latent}_summary.json`; старый latent dropped 60062 (15.0%) — то есть capacity-дропы не изменились, это не регрессия, а свойство cap256 + текущего контроллера.
Оба прогона: `graph_replay=50` (CUDA graph реально работает), loss_last 9.9308 / 10.1748, `controller_fp32_after_bf16_train=true`, `train_dead_zero_max=0`.
**Внимание:** `dropped_before_audit` — сумма за 50 шагов; 55035/50 = 1101.7 назначений/шаг = **13.4% токенов** (latent 1232/шаг = 15.0%) выпадают из routed-пути при cap256. Audit `dead_zero_max=1`, `load_max_ratio_max=2.81` при среднем 1.455. Это качественный блокер для длинного запуска, не только скорость.

## 2. Профиль eager-шага (`profile_650m.py --steps 5 --device cuda --graph`)

`--graph` в `profile_650m._graph_bench` упал `RuntimeError: ... AccumulateGrad has a stale reference to the default stream (stream 0) from warmup` — тот же harness-артефакт, что у dense после батча 1 (не OOM); продовый `GraphStep` в 50-шаговом прогоне захватывается и реплеится (50/50). Ниже — eager-разбивка (1 шаг, 8192 ток, grad_checkpoint=true).

Фазы, median ms/step (total **832.69**; wall 835.34):
- backward 526.55 (63.2%), forward 190.47 (22.9%), prepare 42.98 (5.2%), finite 21.08 (2.5%), param_clip 13.57 (1.6%), optimizer 12.61 (1.5%), scale_grads 9.03 (1.1%), scrub 8.48 (1.0%), clip_norm 8.00 (1.0%), zero_grad 1.85 (0.2%).
- peak allocated/reserved: 7.47 / 8.11 GiB; static after warmup 4.62 GiB.
- lowbit per step: calls 268 (fp4 268, quantise_fp4 184), bwd_dx_dense 134, bwd_dw_dense 134, code_slots_prepared 176, flops 2.13e12.
  Для сравнения dense 650M (01_profile_after_batch1): calls 352, code_slots_prepared 176, forward FFN bucket 78.4 ms (15 вызовов) против 65.4 ms у MoE.

Модули forward (recompute в backward включён, ms/step): forward/ffn 65.44 (15), forward/attn_gqa 7.12 (5), forward/head 2.07, forward/norms 1.13, forward/embed 0.15; forward_other ≈114.57. (backward/head 2.06, backward/norms 1.65). Модульный хук не различает sub-part MoE и не видит backward внутри MoE — ниже анатомия по top-ops + изолированный профиль слоя.

Top-ops MoE (torch.profiler, self CUDA ms/step, полный список в `03_profile_moe/top_ops.txt`):
1. `aten::copy_` 111.27 ms (2867 вызовов)
2. `aten::bmm` 68.50 ms (334) — из них 154 вызова/31.5 ms KDA-база, ровно **180 вызовов / 37.0 ms = expert bmm**
3. `aten::mul` 66.88 (1411)
4. `aten::mm` 60.63 (427)
5. elementwise kernel<128,2> 54.26 (319)
6. `aten::mul_` 41.70 (1516)
7. ChunkKDAFunction 37.16 (20) + ChunkKDAFunctionBackward 34.87 (10)
8. `aten::add_` 32.84 (690)
9. `aten::add` 25.66 (335)
10. `aten::cumsum` 22.17 (60) — **весь MoE `_router_input`**
11. `Optimizer.step#AdamW8Bit.step` 21.74 (1)
12. `aten::div` 17.80 (773), `aten::addmv_` 16.47 (92), `aten::linalg_vector_norm` 15.79 (102).

## 3. Анатомия MoE (оценка ms/step; ±10%, eager)

Метод: shape-attributed профиль шага (`03_profile_shapes.json`, 458 групп) + изолированный профиль одного MoE-слоя fwd×2+bwd (12.4 ms op-строк, 12.1 ms kernels на слой, `03_moe_layer_profile.json`) ×15, сверено с фазами. Списание: op-строки и kernel-строки в profiler дублируют одну и ту же CUDA-работу; доли брались по op-строкам с shape, суммарный бюджет 833 ms.

| категория | ms/step | доля | что внутри (формы/вызовы) |
|---|---:|---:|---|
| (a) routed experts | **~118** | 14.2% | bf16 bmm **40.7** (180 вызовов: `[64,256,1280]×[64,1280,160]` 75×15.86; `[64,256,160]×[64,160,1280]` 60×12.19; `[64,1280,256]×[64,256,160]` 30×8.37; `[64,160,256]×[64,256,1280]` 15×4.25); материализация `scale*code` + `code.to(bf16)` fwd/recompute/bwd 26.6 (`copy_` 9.0 + scale-broadcast `mul` 4.0 + backward `grad*code` dscale 12.5 + sum 0.8 + glu 0.7); block0 int4 dequant каждый forward **20.8** (`_StackedInt4`: argmin [409600,32,8] 10.24 + abs/sub/amax/gather/div/mul/sign 10.6); prepare ternary codes **13.5** (abs/div/round/clamp/mean + int8 `.to`); grad accumulation `add_` **15.3** (45 вызовов на 590M параметров экспертов). |
| (b) dispatch/gather/scatter/индексы | **~36** | 4.3% | contribution weighting 19.7 (`mul [64,256,1]×[64,256,1280]` 5.27, `mul` full 5.47, `mul [64,256,1280]×[64,256,1]` 3.45, add_ 2.10, copy 2.01, sum 1.38); `copy_ [16384,1280]` 7.53 + `_index_put_impl_ [8192,1280]` 2.56 + `scatter_add_` 1.84 + `gather` 1.25 = 13.2; `argsort [8192]` 1.65 + sort/cub/`_index_put_impl_ [8192]` 0.53 + `scatter_add_ [8192,64]` 0.91. 16384 слота на 8192 назначений = **2× паддинг**. |
| (c) liveness-контроллер | **~6** | 0.7% | `update_balance` quantile (`torch.sort [64,8192]` 1.41 + gather/mean/clamp ~0.5), margins (`topk [8192,64]` 1.20 + gatherTopK 0.86 + sub/copy ~0.5), pending_hits counts (`zeros+index_add_`), pending_router_mean (`mean [8192,1280]` 0.98); steady-state `torch.quantile` на CUDA 0.257 ms/слой × 15 ≈ 3.9 ms (первый вызов в процессе — 46 ms холодного kernel setup, в warmup/profile не входит). Контроллер graph-safe и не меняет forward-shape. |
| (d) shared expert + latent | **~34** | 4.1% | shared SwiGLU (d_ffn=256) идёт через fp4 lowbit `_scaled_mm` (`[8192,640]×[640,256]` и `[640,1280]`): fwd×2 ≈ 19.7 + bwd dense mm ≈ 5.8 + misc/quant ≈ 1 + доля lowbit prepare ≈ 7–9. В latent: shared d_ffn=128 (вдвое дешевле) + W_down/W_up (`1280×192`, `192×1280`, 2 lowbit-слоя/слой); суммарно latent быстрее на 32.3 ms. |
| (e) routing/router | **~56** | 6.7% | `_router_input`: `cumsum [4,2047,1280]` **23.35** + sub [4,2048,1280] 4.29 + div 2.44 + layer_norm fwd/bwd 3.24+2.01 + copy [4,2047] 3.25 + cat ~3 + copy [4,2048] share ~2.5 + mean/mul ~1.5 ≈ **42**; `_router_logits` fp32 mm `[8192,1280]×[1280,64]` 6.25 + bwd `[64,8192]×[8192,1280]` 3.47 + dgrad `[8192,64]×[64,1280]` 2.70 + `[1280,8192]×[8192,64]` 0.73 ≈ **13.2**; sigmoid/argmax/gather ~0.5. |
| (f) шаговая обработка 590M весов экспертов | **~22** | 2.6% | finite/scrub/clip/zero на градсах экспертов: `nan_to_num` 5.87, `mul_` 11.17, `zero_` 1.40, isfinite eq/ne/all ~3.4. Плюс доля param_clip/optimizer (как у dense ~пропорционально 590/675 параметров). |

Итого MoE-специфичной работы (a)+(b)+(c)+(d)+(e) ≈ **250 ms/шаг** (30% шага); с (f) и prepare-долей ≈ 270 ms. Остальное — attention/KDA/GQA, AttnRes, embedding/head/CE, clip/optimizer.
Фактические формы: эксперты **bf16** (bmm `cutlass_80_wmma_tensorop_bf16_s161616gemm`), не fp4; block0 (`hi_precision_blocks=1`) — **int4 bf16-dequant**; shared expert — **fp4** (`_scaled_mm`, `cutlass3x_sm120_..._block_scaled_ue4m3xe2m1`). Кэш `_ternary_codes` (step cache) работает: коды строятся 1 раз за replay в `quant.prepare`; но bf16-тензор `scale*code` материализуется на каждый forward/recompute и backward.

Горячие места в коде:
- `src/dormouse_train/model/moe.py:78` — `_StackedTernary.forward`: `scale.to(dtype)*code.to(dtype)` (материализация bf16 всего стека на каждый вызов).
- `moe.py:89` — `_StackedTernary.backward`: `code.to(grad.dtype)` + `grad*code` (dscale).
- `moe.py:106-107` — `_StackedInt4.forward`: полная квантизация (argmin по 8 уровням) на каждый forward; block0 int4.
- `moe.py:288-300` — `_build_ternary_code` / `_prepare_ternary_codes` (prepare-коды 14 ternary слоёв).
- `moe.py:664-727` — `_router_input`: `torch.cumsum` по dim -2 fp32 (строка 719), `centered = xf - prefix` (724), `F.layer_norm` (727); `moe.py:739` — fp32 `F.linear` роутера.
- `moe.py:927-948` — liveness-статистика в forward: `pending_hits.add_`, `pending_router_mean.copy_`, `topk(top_k+1)` для margins; `moe.py:843` — `torch.quantile` в `update_balance` (вызов из `model.py:202-207`, раз в forward, `model.py:359`).
- `moe.py:1081` — `_stacked_experts`: `effective_weights` + 3 `torch.bmm` на слой; `moe.py:1097-1122` — `_stacked_pass` dispatch (argsort/gather/index_add); `moe.py:1124-1160` — `_forward_stacked` (cap256, overflow-ветка, dropped).
- `moe.py:970-992` — shared expert fp4 + latent `down_proj`/`up_proj`; `moe.py:970` `self.shared(flat)`.
- `src/dormouse_train/model/model.py:119` — `wide = replace(config, weight_qat="int4_native")` для block0; `src/dormouse_train/model/block.py:293-333` — сборка MoEFFN; `lowbit_mm.py:321-348` — prepare/repack fp4 (эксперты MoE в него не попадают).

## 4. Где лишнее против dense и 7 целей

Dense 650M (`pretrain_v3_650m.toml`, E=1, moe_shared=1, d_ffn=5120, capacity) держит те же 590M FFN-параметров, но read идёт через fp4 `lowbit_mm` (`_scaled_mm`) и без SG-роутера/liveness: `lowbit_calls=352` против 268 у MoE, expert bmm bf16 нет. У MoE добавка = bf16-материализация/bmm экспертов + int4 block0 + dispatch + SG router/liveness + capacity. Цели для «MoE primary»:

1. **Эксперты в fp4 / убрать bf16-материализацию** (`moe.py:78,89,1081`): bmm 40.7 ms + `code.to`/`scale*code`/dscale 26.6 ms = 67 ms. Перевод стека `[E,Fe,D]` в `_scaled_mm`-подобный fp4 (packed 3D + батч) или хотя бы кэш одного bf16-чтения на шаг в prepare: оценка **−40…−50 ms** (fp4) / −10…−15 ms (кэш bf16, +~1.2 GiB). Риск: точность/код для batched fp4; кэш bf16 влезает в 16 GiB (peak 7.55 GiB).
2. **Block0 int4: кэшировать коды/уровни в prepare** (`moe.py:93-114`, `model.py:119`): сейчас 20.8 ms dequant каждый forward/recompute. Кэш как у ternary или fp4 для block0 экспертов → **−18…−20 ms**.
3. **Router prefix scan** (`moe.py:664-727`): 42 ms, из них cumsum 23.35 ms. Заменить outer-dim fp32 cumsum на chunked/transposed inner-dim (microbench: 0.149 ms vs 0.692 ms/call, 4.6×) + убрать лишние fp32 `to`/`cat`/`div`: **−25…−30 ms**.
4. **Router GEMM fp32 → bf16/accumulate fp32** (`moe.py:737-739`): 13.2 ms fwd+bwd в fp32; bf16-вход/вес с fp32-выходом ≈2–3 ms → **−8…−10 ms** (проверить качество роутинга/детерминизм tie-break).
5. **Dispatch/паддинг и dropped**: cap256 = 16384 слота на 8192 назначений (2× bmm/gather), при этом 13.4% назначений дропаются (latent 15.0%). Dropless compact/grouped GEMM (или двухпроходный `overflow` как временный фикс качества): оценка **−20…−25 ms** на bmm/gather/scatter + устранение 13.4% потерь токенов; временно `overflow`/cap384+ даёт качество ценой +~20 ms — сейчас это главный quality-риск MoE.
6. **Liveness-контроллер** (`moe.py:771-860`, `843`, `927-948`): ~6 ms GPU + host. `torch.quantile` заменить на `kthvalue` по транспонированному `[64,8192]` (microbench 0.021 ms vs 0.257 ms) или `moe_qb_every=4/8`; margins topk(2) и pending counts свести к меньшим тензорам → **−4…−6 ms**.
7. **Латентный путь как primary + обвязка shared** (`650m_moe_latent.toml`): уже измерено **718.4 vs 750.7 ms (−32.3 ms)**, peak 7.375 GiB; выигрыш даёт ell192 (события dispatch на ширине 192 вместо 1280, в 6.7× меньше copy/gather) и shared d_ffn=128. Дополнительно в shared/lowbit prepare снять лишние копии/перепаковку (доля lowbit prepare ~29 ms, shared ~1/3) → ещё **−5…−10 ms**.
