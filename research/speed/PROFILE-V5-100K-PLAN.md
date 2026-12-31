# PROFILE-V5 и план к 100k ток/с (650m_moe_latent, wt-v3)

Дата: 2026-12-25. GPU: RTX 5070 Ti 16 GB (15.53 GiB), torch 2.15.0+cu132.
Все GPU-кампании под `flock /tmp/opencode/gpu_opt.lock`, `wt-v3/src` не редактировался,
git не трогался.

## 1. Текущие замеры

50 шагов (`run.jsonl`, шаг 1..49):
- `runs/speed_window_20261224_222428/runs/650m_moe_latent_after_batch6_off` (21:34):
  **median 365.3 ms, mean 358.2 ms, 22 425 tok/s, peak 7.439 GiB**, graph_replay=50.
- Свежий повтор в `runs/speed_window_20261224_222428/runs/650m_moe_latent_v5_50`
  (22:57, `650m_moe_latent_v5_50.toml`, audit прошёл):
  **median 393.0 ms, mean 386.8 ms, 20 845 tok/s, peak 7.439 GiB**. GPU в это время
  делил `/app/bin/sober` (1.4-1.7 GiB, PID 755679, 99% CPU) + loadavg ~10; это шумный
  сосед, не регрессия кода. Контрактный ориентир — 365.3 ms / 22.4k.
- dropped_before_audit 51 538 за 50 шагов = 1031/шаг = **12.6% назначений**; liveness:
  `train_dead_zero_max=0`, `load_max_ratio_max=2.8125`, `train_load_max_ratio_max=1.448`,
  `controller_fp32_after_bf16_train=true`, `dead_frac_max=0.0312`, `dead_zero_max=1`.

Профиль eager, 5 шагов, topk 60 (`research/speed/profile_650m.py`, артефакты
`07_profile_moe_v5/{summary.json,top_ops.txt,shapes.json}`):
- wall **420.3 ms**, total 419.2 ms; GPU self CUDA 386.4 ms (eager теряет ~33 ms на
  host-gap между ~3000 запусками; graph replay 365.3).
- Фазы (median ms): backward 278.46 (66.4%), forward 91.76 (21.9%), prepare 12.01 (2.9%),
  optimizer 10.53 (2.5%), clip_norm 9.83, param_clip 6.04, scrub 3.59, scale_grads 2.51,
  zero_grad 1.79, finite 1.62. Eager tail 22.87 суммарно; в production `GraphStep`
  (`train/graph.py:299-336`) нет дублирующих `_grads_finite`/`_scrub`/`_foreach_norm`,
  поэтому graph-tail ~14.5 ms.
- Память: static 5.44, peak allocated 7.347, peak reserved 7.535 GiB.
- lowbit: calls 324 (fwd+recompute), quantise_fp4 212, bwd_dx_dense 162, bwd_dw_dense 162,
  flops 2.13 TFLOP (fwd), lowbit_backward=off.
- Модули forward (recompute в backward включён): ffn 35.0 (15), attn_gqa 8.81 (5), norms
  1.11, head 2.11, embed 0.09; forward_other 44.65 (AttnRes/KDA/CE/т.п.).

## 2. Топ-15 user-опов (self CUDA, ms/step, % от 419.2)

| # | op | ms | calls | кто ест (file:line) |
|---:|---|---:|---:|---|
| 1 | `aten::mm` | 56.52 | 491 | ~31 dense bwd lowbit (`lowbit_mm.py:575-601`: `dg=g@code`, `dt=g.t()@xf`); ~14.3 router fp32 (`moe.py:1229`: `F.linear(routed_in.float(), weight.float())` + его dx/dW); ~6.7 head+CE (`loss.py:123`, `model.py:173`); ~4 прочее (KDA/GQA latent bwd) |
| 2 | `aten::cumsum` | 33.98 | 75 | **регрессия батча 6: 45 вызовов `[4,2048,1280]` fp32 = 33.92 ms** в `_PrefixLayerNorm` (`moe.py:260` fwd, `moe.py:292` bwd; 15 fwd + 15 recompute + 15 bwd); плюс 30 мелких `[64]` 0.06 |
| 3 | `aten::bmm` | 30.00 | 180 | 100% stacked experts `[64,256,{192,1024}]` (`moe.py:1625-1634`): fwd+recompute 3/12 вызовов на слой, bwd 6/12; cap256 = 16 384 строки на 8 192 токена |
| 4 | `aten::add_` | 26.85 | 666 | 14.19 — AccumulateGrad 45 shadow экспертов `[64,1024,192]`x30 + `[64,192,1024]`x15 (`moe.py:1625-1634`, `zero_grad(set_to_none=False)` `graph.py:301`); 7.94 — 107 add_ `[4,2048,1280]` AttnRes-кандидаты (`attnres_mix.py:400-433`); 0.83 residual; остальное мелочь |
| 5 | `ChunkKDAFunction` | 26.37 | 20 | FLA `chunk_kda` fwd+recompute, 10 KDA-слоёв (`kda.py:651-703, 905-930`) |
| 6 | `ChunkKDAFunctionBackward` | 23.05 | 10 | FLA bwd (`kda.py:905-930`) |
| 7 | `aten::mul` | 19.77 | 597 | 12.46 — **fallback `_StackedTernary.backward`** `grad * code.to(bf16)` 42 проекции (`moe.py:362-379`, grad non-contiguous → fast dot не срабатывает); 3.82 — `dx=dg*scale` dense lowbit (`lowbit_mm.py:576-577`, 107 вызовов); 1.9 — KDA decay broadcast (`kda.py:633-649`); остальное |
| 8 | `ParallelAttentionFunctionBackward` | 13.62 | 5 | GQA FLA bwd (`gqa.py:68-85, 250-252`); внутри dkv 8.28 + dq 4.66 |
| 9 | `aten::copy_` | 12.55 | 907 | 4.33 — 75 копий `[4,2048,1280]` AttnRes (`attnres_mix.py:377,409` + contiguous); 3.39 — касты `code.to(bf16)` в fallback экспертов (`moe.py:379`); 1.75 — KDA transpose/to(bf16) (`kda.py:679-682,702`); 0.88 — gather `routed_in=flat[read_at]` (`moe.py:1671`) |
| 10 | `_KdaPackFast` | 11.08 | 20 | conv+SiLU+gates fwd+recompute (`kda.py:43-90, 482-527, 984-1005`) |
| 11 | `_MixFnBackward` | 10.34 | 31 | AttnRes fused bwd (`attnres_mix.py:174-352, 399-433`) |
| 12 | `_KdaPackFastBackward` | 8.92 | 10 | conv/SiLU bwd (`kda.py:91-250, 528-610`) |
| 13 | `Optimizer.step#AdamW8Bit.step` | 8.80 | 1 | 228 запусков `_update` (`eightbit.py:624-668`, `eightbit_triton.py:41-99`), память-важно ~566M экспертных весов |
| 14 | `ParallelAttentionFunction` | 7.78 | 10 | GQA FLA fwd+recompute (`gqa.py:68-85,221-289`) |
| 15 | `aten::_scaled_mm` | 7.49 | 324 | forward lowbit GEMMs (fp4 × fp4 на sm120, cutlass3x_sm120_bstensorop) (`lowbit_mm.py:692-705`) |

Дополнительно вне top-15: `_MixFn` 5.58, `_LowBitLinear`/`_quant_fp4_kernel` 4.90,
`_RmsGate` 1.91 + `_RmsGateBackward` 3.17, `_RmsGate` fwd+bwd 5.08, `_Glu` 3.41 +
`_GluBackward` 3.72, `_PrefixLayerNorm` fwd 3.42 + bwd 1.90, `_tail_kernel` 3.33,
`_scrub_check_kernel` 3.26, `_foreach_norm` 4.71, `_update` 8.63, `_ternary_quant_kernel` 4.00
+ `_ternary_part_kernel` 1.59 (prepare), `_LowBitLinear` dense bwd `mul`/`mul_`.

## 3. Агрегированные стоки (eager ms, с поправкой на graph где указано)

| сток | ms | file:line |
|---|---:|---|
| Router: prefix cumsum 33.92 + `_PrefixLayerNorm` 5.32 + fp32 router mm ~14.3 + QB/topk/margins ~4 | **~57** | `moe.py:250-312, 1139-1230, 1281-1379, 1460-1490` |
| Dense lowbit bwd: mm ~31 + `dx*scale` mul 3.82 + forward `_scaled_mm` 7.49 | **~42** | `lowbit_mm.py:488-610, 692-705`; `quant.py:438-470` |
| Experts bmm (cap256, 2× padding) | **28.5** | `moe.py:1625-1634, 1650-1723` |
| Experts ternary grad fallback (`mul` 12.46 + `copy_` 3.39 + `sum` 0.76) | **16.6** | `moe.py:362-379`; fast dot `fp4_bwd.py:483` |
| Expert grad accumulation `add_` + zero_grad | **~16** | `moe.py:1625-1634`; `graph.py:301` |
| KDA: FLA fwd+bwd 49.42 + pack 20.00 + RmsGate 5.08 | **74.5** | `kda.py:43-250,394-480,482-610,651-703,905-930,1037-1073` |
| GQA: fwd 7.78 + bwd 13.62 | **21.4** | `gqa.py:68-85, 221-289` |
| AttnRes: `_MixFn` 15.92 + add_ 7.94 + copy_ 4.33 | **~28** | `attnres_mix.py:174-352,368-433`; `loops.py:152-164,266-274` |
| Tail (eager 22.9; graph ~14.5): param_clip 6.04, clip_norm 9.83, scrub 3.59, finite 1.62, zero 1.79 | **22.9 / 14.5** | `gradclip.py:53-153,446-530`; `step.py:82-104`; `graph.py:299-336` |
| Prepare (lowbit+fused ternary) | **12.0** | `lowbit_mm.py:406-486`; `moe.py:639-682`; `quant.py:263-286` |
| Optimizer | **10.5** | `eightbit.py:616-668`; `eightbit_triton.py:41-99,196-260` |
| Recompute (checkpoint, оценка по вызовам) | **~45-55** | `model.py:614,625` (attn/mpl sites; read_segment для pass1 не чекпоинтится: `model.py:577-584`) |
| Head/CE + embed | **~8-10** | `loss.py:110-181`; `ce_fused.py`; `model.py:173` |
| Прочее pointwise/GPU | ~25 | residual add 6.65, scale_grads, norms, dispatch argsort/sort ~3.2, memsets |

Проверка recompute: `DORMOUSE_UNCKPT_MLP=all` (без правок кода, `model.py:79-80`) —
peak **9.88 / 9.99 GiB** (+2.53 GiB), снято 45 bmm-вызовов и 15 больших cumsum
(cumsum 34→28.7 из-за шума; в чистом замере ~-11 ms), lowbit fwd 324→254; суммарно
ожидаемо ~20-25 ms. `DORMOUSE_UNCKPT_ATTN=all` и `ATTN=all + MLP=all` на общем 16 GiB
падают OOM (`>12.3 GiB allocated` при 1.7 GiB, занятых sober); на чистой карте
оба снятия могут влезть (~13-13.5 GiB), на общей — только частично k≈5-6 слоёв.

## 4. План к 100k ток/с (82 ms/шаг при M=8192 = 100k)

Разрезы ниже — по убыванию отношения выигрыш/риск. Оценки — graph ms, если не сказано.
Целевой бюджет 82 ms требует убрать ~283 ms из 365; один KDA сейчас 74.5 ms eager
(~60 graph), поэтому без fused KDA и fp4 expert 100k недостижим.

### Разрез 1 — Router: fused prefix-scan + bf16/fused logits (сохранить bitwise опц.)
- `moe.py:260,292`: заменить `torch.cumsum` на Triton-скан по колонкам (программа на
  (row, 64-128 колонок), последовательный проход S=2048, порядок суммирования как у
  torch.cumsum → bitwise); 45 больших вызовов 33.9 ms → ~1.5-2 ms. **−32 ms**, риск низкий.
- `moe.py:1229`: убрать fp32 `F.linear(routed_in.float(), weight.float())` (~14.3 ms с
  градиентами) → bf16×bf16 GEMM с fp32-накоплением (Triton на 64 выхода, либо bf16
  `_scaled_mm`/matmul с fp32 выходом); можно слить с prefix-LN в один kernel (читает x
  один раз, веса роутера 80k в L2). **−10…−12 ms**, риск средний (routing tie/BPB).
- Гейт: unit-тест `moe.py` prefix/ln vs torch (bitwise для скана); 50-step
  `sgtop1_run_audit --steps 50` + liveness (router_grad_nnz, load_max_ratio, bias_sat),
  loss step 50 vs baseline (≤1e-6 для скана, ≤1e-4 для bf16-роутера); 200-step BPB для
  bf16-роутера.

### Разрез 2 — Expert stack: fast ternary bwd + прямой grad + dropless compact (+ fp4)
- `moe.py:362-379`: fast path `dot_bf16_rows` не срабатывает, потому что grad от bmm
  non-contiguous (`grad.is_contiguous()` false) → fallback `grad*code.to(bf16)` + sum:
  `mul` 12.46 + `copy_` 3.39 + `sum` 0.76 = 16.6 ms. Либо принимать strides в
  `fp4_bwd.dot_bf16_rows` (`fp4_bwd.py:483`), либо сделать grad contiguous/поменять
  layout весов `[E,in,ffn]`, чтобы он был contiguous. **−13 ms**, риск низкий.
- `graph.py:301` + `moe.py:1625-1634`: писать grad экспертных shadow напрямую в `.grad`
  вместо `zero_grad(set_to_none=False)` + AccumulateGrad `add_` (14.19 ms) — на графе
  нужны стабильные адреса (буферы града создаются при capture и переиспользуются).
  **−13…−15 ms**, риск средний (semantics графа/версии). Гейт: grad parity всех
  параметров на 1 шаге vs reference, `test_gradclip/test_graph_moe`, liveness.
- Dropless/compact dispatch (`moe.py:1677-1723,1650-1675`): вместо cap256 (16 384
  строки, 12.6% дропов) — grouped GEMM по фактическим counts через device prefix-offsets
  (бинарный поиск как `eightbit_triton.py:100-195`), фиксированный grid на 8192 строк
  + partial tile на эксперта, без host sync (CUDA-graph-safe). Оценка: bmm 28.5 → ~17-18
  ms (10k padded строк), **−11 ms** + `dropped=0` (убирает 12.6% потерь качества).
  Риск высокий (новый grouped Triton-кернел, фиксированный grid). Гейт: dropped=0,
  по-токенный expert set и выход/град ≤1e-3 vs текущего, 50-step liveness, graph_replay.
- **fp4 expert bmm (sm120)**: путь реален — cutlass3x_sm120 block-scaled fp4 уже
  работает в `_scaled_mm` (`07_profile_moe_v5`: 288 вызовов, 6.66 ms, ~320 TF/s), а
  ternary-коды {-1,0,1} точно представимы в E2M1 (масштаб эксперта выносится в
  epilogue); активации квантуются в E2M1 group-32/E4M3. `torch._scaled_mm` — только 2D,
  64 эксперта × 3 × 15 = 2880 вызовов → нужен свой Triton grouped GEMM с `tl.dot_scaled`
  (mma sm120) либо fp8-группировка; `tl.dot_scaled` на sm120 в Triton 3.9 — главный
  риск, реалистичный fallback — fp8 e4m3 + собственный grouped GEMM. Инкремент после
  compact: bmm 17.5 → ~7-9 + активационный quant 2-3 ms, **−8…−10 ms** (итого эксперты
  28.5 → ~7-9 ms, −20). Риск высокий. Гейт: per-token выход/град rel err, grad cosine
  ≥0.999, 200-step BPB (не 10!), liveness, graph replay.

### Разрез 3 — Dense lowbit backward: shape-selective fp4 + fuse dx*scale
- `lowbit_mm.py:560,763-781`, `model.py:88-89`: порог `in*out>=1.5M` уже есть (batch6),
  но `lowbit_backward=off`. Прогнать A/B `off/dw/both` на MoE latent: 30 весов
  1280×1280 (22.1 ms mm) получат fp4 dx/dw (dense 650M: both −18% на 176 модулях);
  узкие 64-256×1280 остаются bf16. Оценка **−10…−13 ms**, риск низкий-средний
  (quality: dense 200-step gate `FP4-BWD-200STEPS.md` уже пройден; нужен MoE 200-step BPB).
- `lowbit_mm.py:576-577`: fused epilogue для `dx=dg*scale` (**−3 ms**), либо перенос
  scale в tail/optimizer (см. разрез 6).
- Гейт: config-only 50-step (loss/median/peak), затем 200-step BPB + liveness.

### Разрез 4 — Recompute (checkpoint): MLP off + частичный attention
- `model.py:625` `checkpoint(mlp_write)`: снять для всех 15 MoE-слоёв
  (`DORMOUSE_UNCKPT_MLP=all` уже поддержан). Замер: peak 7.35 → **9.88 GiB** (+2.53),
  влезает даже на общем 16 GiB; снимает 45 bmm, 15 big cumsum, 70 lowbit fwd, Glu/router
  → **−20…−25 ms** (на графике ~−20). Семантика битово идентична (recompute нет).
- `model.py:614` `checkpoint(attn_write)`: `ATTN=all` OOM на общей карте (>12.3 GiB);
  частично k=5-6 слоёв (сначала KDA: ~2.2 ms/слой) при +1.7-2 GiB (пик ~11.6-12 GiB),
  **−11…−13 ms**. На чистой карте (без 1.7 GiB соседа) можно попробовать все 15
  (оценка пика 13.0-13.5 GiB) → **−30…−33 ms** суммарно attention.
- Гейт: 50-step graph + liveness + peak ≤12.5 GiB (общая карта), loss bitwise vs baseline;
  graph capture отдельно (`--graph`/audit) на пик.

### Разрез 5 — KDA: fused bwd, pack/layout, RmsGate (главный оставшийся сток)
- `kda.py:43-250,482-610`: `_KdaPackFast` fwd 11.08 + bwd 8.92 = 20.0 ms; bf16 путь
  делает лишние transpose/to(bf16) копии (`kda.py:679-682,702`, copy_ 1.75 ms):
  писать q/k/v сразу в FLA layout, слить bwd dy/dx/wreduce в один/два кернела.
  **−6…−8 ms** сейчас (−10 после снятия recompute).
- `kda.py:394-480,1037-1073`: `_RmsGate` fwd+bwd 5.08 ms слить с `_write`/proj cast.
  **−2…−3 ms**.
- `kda.py:905-930` FLA `ChunkKDAFunction` fwd 26.4 + bwd 23.1 = 49.5 ms
  (`chunk_kda_bwd_kernel_wy_dqkg` 7.7, `intra` 7.7, `dhu_dv` 3.5, `fwd` 6.5+5.5+3.6):
  fused KDA bwd (объединить intra+wy_dqkg, убрать лишние состояния/записи) —
  **−5…−10 ms** (свой Triton-кернел, FLA не правим). Риск высокий: fp32 state parity,
  BPB. Гейт: `tests/test_kda.py`, `test_kda_fla_parity.py`, 200-step BPB, loss step 50.
- Итого KDA: 74.5 → ~45-50 ms достижимо; для 100k нужно ≤20-25 ms (см. этап 5).

### Разрез 6 — Tail одним проходом + optimizer + prepare
- Сейчас graph-tail ~14.5 ms: `PerParamClip.__call__` (`gradclip.py:446-530`) делает
  `_foreach_norm(inf)` (пики, строка 494), затем `_tail_kernel` (scale+scrub+sumsq,
  `gradclip.py:351-396`), затем `_clip_grads_` (`step.py:82-104`) ещё `_foreach_mul_`
  (6.45 ms `mul_`). Сделать ОДИН проход: kernel читает grad, считает maxabs+sumsq,
  scrubs/flag; reduce даёт per-param factor и global coef; `coef*factor` применяется
  **внутри `_update`/`_update_batched`** при чтении grad (без `_foreach_mul_` и без
  отдельного zero для экспертных grad). **−9…−10 ms**, риск средний (finite/clip
  семантика, graph-буферы). Гейт: `tests/test_gradclip.py`, `test_graph.py`,
  инъекция inf/nan, liveness bad_steps=0, clip parity.
- `eightbit.py:624-668`,`eightbit_triton.py:100-260`: сейчас `launch_batched` только
  для параметров <16 блоков, 228 `_update` запусков = 8.63 ms. Батчить все (включая
  экспертные shadow) по группам dtype → **−2…−3 ms**; память-bound пол ~5-6 ms.
- `lowbit_mm.py:406-486`, `moe.py:639-682`: prepare 12.0 ms: `_ternary_part_kernel` 1.59
  + `_ternary_quant_kernel` 4.0 + `_abs_sum`/`_prepare`+zero. Слить частичный abs-sum
  экспертов в эпок optimizer-обновления (один читает shadow) → **−3…−4 ms**.
- Гейт: 50-step liveness (optimizer moments/seed parity), bitwise loss for prepare,
  graph capture.

### Разрез 7 — AttnRes + fused pointwise + GQA
- `attnres_mix.py:399-433`: `_MixFn.backward` возвращает отдельные gx для общих
  кандидатов v0/v1, autograd делает 107 `add_` `[4,2048,1280]` (7.94 ms) + 75 копий
  `[4,2048,1280]` (4.33 ms, contiguous в forward/backward). Суммировать общие
  кандидаты до autograd / в backward-ядре и не копировать уже contiguous тензоры:
  **−8…−10 ms**, риск средне-высокий (custom autograd parity).
- `model.py:620,632`, `block.py:413-421`: residual add (add 6.65) и копии слить с
  norm/mix: **−4…−5 ms**.
- `gqa.py:68-85,221-289`: `ParallelAttention` fwd 7.78 + bwd 13.62 = 21.4 ms (5 слоёв,
  FLA Triton). Свой fused/настроенный causal GQA-кернел (или лучший layout) даёт
  **−4…−6 ms**; риск средний (parity/BPB).
- Гейт: `tests/test_model.py`, parity `_MixFn` grad (cos≥0.9999), 50-step loss,
  liveness, BPB.

### Разрез 8 — M=16384 (pack_docs=8, seq 16384)
- Не снижает ms/step, но удваивает токены/шаг: фиксированные prepare ~9-12,
  optimizer ~8-10, tail ~5-14 ms амортизируются на 2× токенов; плюс GEMM M=16384
  эффективнее на ~10-15%. Прикидка: 365 ms/8192 → ~616 ms/16384 = **26.6k tok/s
  (+19%)**, эквивалент ~308 ms/8192.
- Память: активации (чекпоинт) ~2× (с 7.35 → ориентир ~9.3-10 GiB); **конфликтует с
  полным uncheckpoint** (MLP+attn at 16384 не влезут), возможен только частичный
  uncheckpoint (k≈6-8 MLP-слоёв, ~+2.5 GiB → ~12 GiB) либо fp8/fp4 activation storage
  (риск качества, нужен 200-step BPB).
- Гейт: 50-step аудит при `seq_len=16384/pack_docs=8` (либо `config.model.seq_len`
  2048 pack_docs 8), peak ≤12.5 GiB, liveness, loss step 50 bitwise vs M=8192 при том
  же числе токенов (два шага 8192), graph_replay=50.

## 5. Этапы (M=8192, graph, если не указано)

| этап | разрез | ms/step | tok/s | ключевые риски/условия |
|---:|---|---:|---:|---|
| сейчас | — | 365.3 | 22 425 | peak 7.44 GiB; 12.6% dropped |
| **30k** | 1 (router −42) + 2a/b/c (ternary fast −13, direct grad −14, compact −11) + 3 (lowbit fp4 −13) | **~272** | **~30 100** | peak ~7.4 GiB; dropped=0 после compact; 200-step BPB для fp4/bwd |
| **40k** | +4 (MLP uncheckpt −22, attn k=5 −11) +5 (KDA pack/write −9) +6 (tail/optim/prep −14) +7 (AttnRes −9, GQA −5) | **~202** | **~40 500** | peak ~11.5-12 GiB; нужен чистый тест graph peak; KDA/AttnRes parity |
| **60k** | +2d (fp4 expert grouped −10) +5b (KDA fused bwd −10) +7b (fused pointwise −8) +7c (GQA custom −4, AttnRes −4) +4b (полный attention uncheckpoint −20 на чистой карте ИЛИ M=16384-ветка) | **~137-145** | **~56-60k** | 60k условно: на общей карте лимит памяти не даёт снять attention целиком; нужен либо чистый 16 GiB, либо M=16384 + частичный uncheckpoint (пик ≤12.5 GiB) |
| **80k** | +5c (KDA свой fused fwd/bwd −12) +7d (GQA/AttnRes полная фузия −8) +3b (head/dense fp4 −5) +8 (M=16384 +15-19% tok/s ≈ −14 экв. ms) | **~102-110** | **~75-80k** | stretch; M=16384 требует освободить память (fp8/fp4 act store или меньше uncheckpoint), 200-step BPB |
| **100k** | +5d (KDA ≤20-25 ms: один fused kernel на pack+fwd/bwd) +2e (fp4 expert с fused activation quant → эксперты ~5-6 ms) +tail/opt/prepare ≤8 ms + pointwise ≤8 ms | **82** | **100k** | фронтир: сумма нижних полов KDA 25 + GQA 10 + AttnRes 6 + experts 6 + dense 10 + tail/opt/prep 8 + pointwise 8 + CE 5 ≈ 78-88 ms; без fused KDA ≤20 ms 100k не достигается, потолок ~55-70k |

## 6. Приоритеты на ближайший батч (без изменения модели)
1. Fix `torch.cumsum` в `_PrefixLayerNorm` (`moe.py:260,292`) — 33 ms, bitwise, только код
   скана; это возвращает потерю батча 6.
2. Роутер bf16/fused (`moe.py:1229`) — 10-12 ms.
3. `_StackedTernary.backward` fast path (`moe.py:362-379`) — 13 ms.
4. Config A/B `lowbit_backward=dw`/`both` при пороге 1.5M — 10-13 ms, ноль кода.
5. `DORMOUSE_UNCKPT_MLP=all` (`model.py:625`) — 20-25 ms, пик 9.88 GiB уже измерен.
6. Direct grad write экспертов + tail one pass (`graph.py:299-336`, `gradclip.py:446-530`) —
   ещё 25-30 ms.

Артефакты: `07_profile_moe_v5/{summary.json,top_ops.txt,shapes.json}`,
`07_profile_uncpt_mlp/{summary.json,top_ops.txt}`, `runs/650m_moe_latent_v5_50/`,
`runs/650m_moe_latent_after_batch6_off/`.
