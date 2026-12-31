# SPEED-FP4-MOE-PLAN (2026-12-24, wt-v3, только CPU-анализ)

Журнал 650M: `/home/sehaxe/dormouse2/train/runs/pretrain_v3_650m/run.jsonl` (шаг 43697: 1.0927 с, 8192 ток/шаг; eval-step 1000: `lowbit_calls` 352/шаг, `lowbit_quantise` 240/шаг, `lowbit_gemm_share=0.3203`). GPU не запускался.

## 1. Инвентарь fp4 в 650M
`weight_qat=ternary_native`, `lowbit_mode=nvfp4`: в 14 слоях (кроме блока 0) `quant.native_ternarize` меняет `nn.Linear` на `NativeTernaryLinear` (`quant.py:349-380`), forward -> `lowbit_mm.ternary_linear` (`lowbit_mm.py:514-564`) -> `torch._scaled_mm` с `float4_e2m1fn_x2`+E4M3 (`:448-459`). Проходят формы `k%64=0`, `out%64=0` (или `out>=128`), без bias.

Счёт по коду на один forward pass (14 ternary-слоёв):
- KDA (9 слоёв): 8 fp4-проекций (`q_lat,q_up,kv_lat,kv_up,a_down,a_up,gate,proj`) + 6 FFN (`shared` SwiGLU и routed E=1 SwiGLU: gate/up/down) = 14 вызовов. GQA (5 слоёв): 4 проекции (`q,k,v,o`) + 6 FFN = 10.
- Итого 9*14+5*10 = **176 вызовов**; `grad_checkpoint=true` даёт второй forward в backward: **352 lowbit_calls**. Уникальных активаций на квантизацию: KDA 6 (x на q_lat/kv_lat/gate; q_up; kv_up; work_x fp32 на a_down; silu на a_up; gated на proj), GQA 2 (x на q/k/v; выход attention на o), MLP 4 (x на gate/up shared и expert; hidden на down). 9*10+5*6=120/pass; x2 = **240**. Совпадает с журналом точно. `quantise_pair` не работает: guard `K>1024` (`fp4_bwd.py:318-340`) отключает его для K=1280/5120; K=64 не проходит `%128`.

НЕ fp4 (bf16/fp32):
- Блок 0: `hi_precision_blocks=1` -> `weight_qat=int4_native`, `NativeInt4Linear` (`lowbit.py:64-92`) не зовёт `lowbit_mm`: dense bf16 GEMM по dequant-коду каждый fwd/recompute; 0 fp4-вызовов, ~6.7% линейных параметров.
- Весь backward при `off`: оба `dx`/`dw` dense bf16 по bf16-коду (`lowbit_mm.py:390-414`).
- Внимание: FLA KDA (`kda_fla.py`, env по умолчанию on) и GQA `parallel_attn`; ядро KDA (alpha/exp/cumsum/solve/einsum) и SDPA не fp4; alpha/beta в fp32 autocast-off (`kda.py:242-256`).
- `beta` KDA (`out=20`, bias) и router `[1,1280]` не проходят форму -> dense (`lowbit_mm.py:529-533`); conv1d, нормы, residual, GLU/softmax/CE, AttnRes (raw `nn.Parameter`, fp32 `_mix`/gate), embedding/head (FactoredEmbedding, bf16), AdamW8Bit (body-only граф: optimizer вне графа), data-копия.

### FLOP-доли (8192 ток/шаг; 2*N*ток; causal GQA)
Один forward = 11.24 TFLOP; с recompute исполнено за шаг 44.97 TFLOP (2 fwd + 2 bwd; fwd 49.8% / bwd 50.2%; без recompute алгоритмически 33% / 67%).

| категория | 1 fwd, TFLOP | доля fwd | исполнено/шаг, TFLOP | доля |
|---|---:|---:|---:|---:|
| lowbit FFN (14 слоёв) | 9.319 | 82.9% | 37.28 | 82.9% |
| lowbit проекции attention | 0.841 | 7.5% | 3.37 | 7.5% |
| блок 0 dense FFN | 0.666 | 5.9% | 2.66 | 5.9% |
| блок 0 dense attention | 0.061 | 0.5% | 0.24 | 0.5% |
| dense beta/router | 0.006 | 0.1% | 0.02 | 0.1% |
| ядро KDA (10 слоёв) | 0.060 | 0.5% | 0.24 | 0.5% |
| ядро GQA (5 слоёв, causal) | 0.215 | 1.9% | 0.86 | 1.9% |
| head+embed (factored) | 0.074 | 0.7% | 0.29 | 0.6% |
| **итого** | **11.24** | | **44.97** | |

Группы: **FFN 88.8%** (39.94T), **attention с проекциями и ядром 10.5%** (4.74T), **прочее (head/embed) 0.65%**; AttnRes/нормы/pointwise/CE <1%. Если GQA уйдёт в MATH SDPA (без FLA), ядро GQA вдвое больше (0.43T fwd, +0.9T/шаг). fp4-путь: 20.32T forward fp4 + 20.32T backward dense = 90.4% всех исполненных FLOP. Линейных параметров 645.13M: FFN 589.82M (91.4%), attention 55.31M (8.6%).

### Скрытая цена кэша кодов
`GraphStep` body-only (`optimizer=adamw8bit`: trainer.py:241-243, graph.py:359) держит `_code_cache=False`, `DORMOUSE_STEP_CODE_CACHE` не задан (env процесса пуст, `quant.py:45`). `quant.cached_read` при обоих false возвращает `build()` без записи в кэш (`quant.py:187-207`): `prepare` внутри графа строит коды 176 слотов (`graph.py:298-299`), но каждый forward/recompute-вызов `_int8_codes/_packed/_dtype_codes/_weight_scale` пересобирает вес заново. Это гипотеза №1 для профиля; `code_builds=176/step` видит только `prepare`. Тест: `DORMOUSE_STEP_CODE_CACHE=1` (кэш ~2.1 GiB: int8 602 MiB + fp4 301 MiB + bf16 1.2 GiB + scales ~38 MiB; текущий peak 8.64 GiB, в 16 GiB влезает, проверить peak). Дешевле кэш без bf16-копии (~0.94 GiB) или только dx-пары (~0.34 GiB).

## 2. lowbit_backward: dx vs dw и починка графа
- `ModelConfig.lowbit_backward="off"` (`config.py:53`); в pretrain-конфиге не задан -> **off**. Под `cuda_graph` разрешён только `dw`; `dx/both` отказ (`graph.py:132-141`, `config_validate.py:74-78`): segfault `cuGraphLaunch` на replay при 12+ слоях, >=3584 токенов, grad_checkpoint.
- Код dx: `_dx_pair` в forward строит `dx_pack` (`weight_pack(t)`, [K,N/2]) и `dx_scale` (`_weight_scale(tag="sbdx")`) (`lowbit_mm.py:500-511,545-547`); backward: `quantise_rows(g,module,"dx")` -> `_seed` amax -> `_step_shift_kernel` -> `_scaled_mm(gp, dx_pack.t(), ...)` -> `unscale` -> `step` (`lowbit_mm.py:381-389`, `fp4_bwd.py:255-288`). Host sync в dx/dw нет: все решения по shape/флагам Python, данные на device (`_seed` без `.item()`).
- Отличие dx, вероятнее всего lifetime, не арифметика: при `_code_cache=False` `_dx_pair`/`_weight_scale` не кладут `dx_pack`/`dx_scale` в module cache (`cached_read` early-return `build()`), их держит только `ctx.dx_pack/dx_scale`; после capture ctx умирает, `torch.cuda.empty_cache()` (`graph.py:418`) может отдать/размапить сегменты. `dx_scale` всех проекций 0.1-0.41 МиБ (<1 МиБ), dx_pack attention <1 МиБ. `_reachable_cuda_tensors` (`graph.py:67-106`) снимается ДО capture и новые тензоры не видит. `_fp4_shift` состояния `"dx"` тоже создаются в захваченном backward после снимка pinned. У dw долгоживущих weight-pack/scale нет: он пакует градиенты внутри replay. Это объясняет плавающий segfault без kernel fault под sanitizer.
- Fix-кандидат: module-owned буферы `dx_pack`/`dx_scale` аллоцировать на warmup/prepare ДО capture и перезаписывать captured kernel'ами каждый replay (не создавать только в ctx); включить их в pinned-снимок; быстрый эксперимент - `DORMOUSE_STEP_CODE_CACHE=1`. Проверка: 12+ слоёв, >=3584 токенов, grad_checkpoint, 100 replay, compute-sanitizer, сверка dx с dense/eager. Если не поможет - dx только с `cuda_graph=false`.

### Оценка выигрыша и поправка на dense-identity
При `deferred_scale` (всегда в train_step/graph) ветка `dw_fp4` считает scale-grad через **полный dense bf16 GEMM** `sum(g*(xf @ code.T))` (`lowbit_mm.py:415-429`): `[M,K]x[K,N]`, ровно столько же FLOP, как dense dw. Плюс `quantise_pair` off для K>1024 -> 2 отдельных pack_transposed на вызов. Поэтому в текущем коде:
- `dw`: dense dx + fp4 dw + **dense identity GEMM** + pack'и. На старых замерах (6144x1536, `PARAM-COUNT-CORRECTED.md`) dense пара dx+dw=3.205 мс; fp4 dw=0.186 GEMM +0.787 pack; dense identity 1.6 мс -> ~4.18 мс, то есть **хуже off на ~20-30%** по lowbit-bwd части, пока identity не убрана.
- `dx`: dense dw + fp4 dx + pack: 1.605+0.720=2.325 против 3.205 -> **-27%** по lowbit-bwd GEMM (старый изолированный dx 2.22x; шаг +9-10% в `FP4-BACKWARD.md` вместе с dw, но там другая ревизия и нет identity). Оценочно шаг 650M: если backward ~50-60% стены и lowbit-dense GEMM ~80% backward, dx один даст **~10-20%** step time.
- `both`: dense identity остаётся -> 1.6(dense id)+0.458(fp4 GEMM)+1.235(pack) ~3.29 мс против 3.205 -> около нуля/хуже; убрать identity (dscale из fp4-dt или дешёвый int8/approx) и проверить quality -> потенциал 1.5-1.9x на bwd-проекциях (шаг +10-20%). Риск: cancellation `|sum|/sum|t|=0.028` (`DTYPE-LEDGER.md:151`), bf16 accumulation ломает точность; без quality-гейта не включать.
**Вывод:** `dw` как первый шаг не включать вслепую (ожидаемо медленнее off). Приоритет: (1) микро+профиль, (2) починка graph-lifetime для dx (или `DORMOUSE_STEP_CODE_CACHE=1`), (3) решение по identity для dw/both. Если нужен конфиг без кода сейчас - оставить `off` и проверить env кэша кодов.

## 3. План бенчей после освобождения GPU (не запускать сейчас)
1. **(a) Микро fp4 vs bf16**: формы M=8192/8736/512/64, (K,N)=(1280,5120),(1280,1280),(5120,1280),(64,1280); fwd `_scaled_mm` fp4 vs bf16, отдельно w_pack dx/dw, quantise_rows/transposed, `_seed`+`step`. Цель: TFLOPS и pack us; проверить M=64/K=64 и реальную цену identity.
2. **(b) 650M 50-100 шагов** на свободной карте, temp out, без чекпоинтов: `off` vs `off + DORMOUSE_STEP_CODE_CACHE=1` vs `dw` (dx/both после фикса). Мерить median step_s, peak GiB, `lowbit_*`, loss/BPB на одних батчах (паритет с off). 650M out не трогать.
3. **(c) Профиль шага 650M**: torch.profiler CUDA/events по фазам (forward / recompute / backward / clip / optimizer / data); разложить kernels: GEMM fp4/bf16, pack/code, pointwise, norms, KDA/GQA, AdamW8Bit, zero_grad/memcpy. Проверить число весовых репаков и время `prepare`.
4. **(d) dx-фикс**: ветка с persistent dx buffers или env step-cache; 12L/>=3584 ток/grad_checkpoint/100 replay + compute-sanitizer; затем 50-100 шагов 650M `dx`/`both` vs `off`, BPB/parity/loss. Только после зелёного - в следующий рестарт.

## 4. MoE-экономия для «650M total / ~80M active»
### Факты
- 191M класс: SG-Top1 E128 F46, 31.0M active: stacked median **0.332-0.343 с/шаг** (`research/latentmoe/runs/sgtop1_e128_f46_stacked_fixed/run.jsonl`); dense191 legacy **0.663 с** в старом прогоне (`research/sgtop1/runs/dense`, wa=.995) и **0.337 с** в post-fix Q3 (`research/latentmoe/runs/dense191_q64_4332`). Итог: относительно того же total stacked не даёт 2x; относительно dense с тем же active (31M, dense_small 0.17 с) MoE в 2x медленнее.
- Latent e64_l192 (202.6M total / 35.3M active) stacked **0.266-0.280 с/шаг** против dense_small 0.165-0.172 (1.6-1.68x медленнее); capacity был 0.718 с (2.56-2.8x хуже stacked). Профиль stacked (269 мс device): pointwise/glu 100.7 (37.4%), attention/KDA 53.1 (19.7%), matmul/bmm 50.6 (18.8%), gather/scatter/sort 17.5 (6.5%), norm 9.9, loss/head 5.3, optimizer 3.8, quant 2.4, other 25.7. В pointwise доминирует тернаризация/деквант ВСЕХ E*Fe*d весов на каждый forward/recompute (`_StackedExperts.effective_weights`, `moe.py:281-311`).
- Причины перерасхода: fixed slots `moe_capacity=512` -> строк на слой E*512; при mean=T/E это 4x у E64 и **8x у E128** (T=8192). `_forward_stacked` (`moe.py:1053-1088`) гоняет bmm/gather/glu/weight по всем E*512 строкам. `torch.nn.functional.grouped_mm` не путь: fallback делает `offs.cpu()` и падает с CUDA graph (`MOE-SPEED.md`).

### Кандидаты и оценка
- Готовые мета-сборки без AttnRes (`research/sgtop1_s0.py`): A E64 Fs256 Fe156: 650.85M / 84.76M active; B E128 Fs256 Fe78: 652.08M / 81.49M; C E256 Fs256 Fe39: 654.55M / 81.70M.
- Latent-вариант (лучшая ветка e64_l192, нужен мета-билд): 15L d1280, E128 ell192 Fe512 Fs128 -> **643.2M / 81.4M active** (E64 ell192 Fe1024 Fs128 -> 643M / 83.4M, mean 128 строк, меньше gather). С AttnRes P1: +9.91M total (+~9.9M nominal active; FLOP-активны только depth_q/final_q ~0.04M при loop_passes=1).
- 650M dense сейчас 1.09 с. Оценка stacked для B (E128, cap512) от 191M E128: total x3.4, active x2.6, padded bmm x3.5 -> **~0.8-1.0 с/шаг** (1.1-1.4x), не 2x: 8x padding + тернаризация 590M весов съедают выигрыш active-FLOPs. E64 Fe156 меньше gather/контроллера, bmm при том же cap512 по FLOP тот же (E*Fe~const).

### Что доделать по порядку
1. **Слотовый бюджет без ядра (сразу):** для E64 (mean 128) снизить capacity 512 -> 256 (2x mean; sweep 10 шагов: dropped 0.177% против 0.307% у e64_l192 при 512 за 1000 шагов; 192/1.5x даёт 0.827% >0.5%, 160/1.25x 3.04%). 1.2x mean без dropless невозможен: load_max_ratio 4.3-4.6; нужен либо контроллер ≤1.2 (не решено), либо dropless. E128 (mean64) cap256 = 4x mean, всё равно много.
2. **Убрать повторную тернаризацию/деквант:** кэшировать code/scale экспертов один раз за replay (в prepare), переиспользовать в forward/recompute; убрать fp32-промежуток в `_StackedTernary.forward` (`scale(fp32)*code(int8)` -> cast bf16). Память под int8 коды ~0.58 GiB на 650M FFN, влезает в peak 8.6 GiB. Ожидаемо -50-100 мс.
3. **Fused gather/scatter + compact (dropless):** вместо `argsort/order/token_ids/slots_at/read_at/index_add` и E*slots паддинга паковка `[T*topk,d]` по device-counts и обратный scatter одним Triton ядром; static grid для CUDA graph, без `.cpu()` и host reads.
4. **Grouped GEMM для экспертов:** `torch` grouped_mm не graph-safe; нужен Triton/CUTLASS persistent grouped GEMM по device-счётчикам (фиксированный grid, ранний выход по count) либо bmm над фиксированными слотами до ядра. Dropless убирает 4-8x padding и dropped. После этого оценка B: **~0.45-0.55 с/шаг** (1.8-2.4x к dense 1.09); E64 latent похоже; без grouped/dropless промежуточно ~0.6-0.75 с. Ниже 0.4 с без отказа от bf16-декванта и/или fp4-экспертных GEMM не выйти: attention/KDA, нормы, optimizer и тернаризация total-весов остаются.

### Качество (наши замеры) и риски
- Latent e64_l192 vs matched dense: short 1000 шагов -0.072 BPB (но +10% active, не равный FLOP), equal-FLOPs 4332 шага -0.0134 (ниже гейта -0.02, в шуме); на 2x токенах +0.0312 в пользу dense; equal-token против dense191 +0.0785 (dense лучше, потратив 5.4x FLOPs). Вывод: durable equal-token выигрыша нет, short/FLOP-паритет есть.
- SG-Top1 full-width E128 F46 stacked: short 1000 шагов ~parity (-0.010..-0.015 BPB, шум), но на полном 4938-шаге +0.297 BPB к matched dense F320 (fixed code). `paired_init` меняет seed-реализацию на ~0.2-0.35 BPB: один seed не окончательный; 650M нужен matched dense control.
- Liveness SG/Latent до сих пор fail: load_max_ratio 4.3-4.7 (>3), dropped 0.1-0.9% (>0.1% на длинном горизонте), bias saturation 0.25-0.46; без dropless и/или баланса 650M MoE запускать нельзя (потеря токенов).
- Latent-кандидат 650M не проверен мета-билдом/GPUs; E64/E128/E256 SG на 650M не запускались. VRAM 650M+AttnRes+code cache ~11-12 GiB peak: тестить peak коротким прогоном до длинного.
