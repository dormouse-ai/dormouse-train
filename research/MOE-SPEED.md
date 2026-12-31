# MOE-SPEED — LatentMoE e64_l192

2026-12-23, `wt-v3`, RTX 5070 Ti 16 GB, torch 2.15.0+cu132, e64_l192 config
(`research/latentmoe/e64_l192.toml`), 8192 tokens/step, 12 layers, 64 experts,
top-1, capacity 512, latent 192, F_e 384, shared 256, bf16 shadow, cuGraph replay.

## Итог

| путь | с/шаг (10 шагов) | × dense_small | dropped % |
|---|---:|---:|---:|
| dense_small (35.3M active) | 0.1667 | 1.00 | — |
| LatentMoE capacity 512 (до) | 0.7176 | 4.30 | 0.000 (10 шагов; 0.307% за 1000 шагов в liveness) |
| LatentMoE `moe_dispatch="stacked"` | **0.2798** | **1.68** | **0.000 (10 шагов)** |

Скорость: **0.718 → 0.280 с/шаг (2.56× быстрее)**, разрыв с dense_small сокращён с 4.30× до 1.68×.
Цель ≤0.25–0.30 с/шаг выполнена; 0.280 ближе к верхней границе полосы.

## Профиль (torch.profiler, CUDA graph replay, device ms/шаг)

Профайлер немного завышает сумму (269 мс против 280 мс wall у stacked; 806 мс против 718 мс wall
у capacity), поэтому доли важнее абсолютов.

| категория | capacity 512 | stacked |
|---|---:|---:|
| pointwise/glu (clip, quant, ternarize, glu, copy) | 344.2 мс (42.7%) | 100.7 мс (37.4%) |
| optimizer / clip | 149.0 мс (18.5%) | 3.8 мс (1.4%) |
| other | 147.1 мс (18.2%) | 25.7 мс (9.5%) |
| matmul/gemm (включая bmm) | 77.2 мс (9.6%) | 50.6 мс (18.8%) |
| attention/KDA | 51.5 мс (6.4%) | 53.1 мс (19.7%) |
| gather/scatter/sort | 16.3 мс (2.0%) | 17.5 мс (6.5%) |
| norm | 10.0 мс (1.2%) | 9.9 мс (3.7%) |
| quant/code | 6.3 мс (0.8%) | 2.4 мс (0.9%) |
| loss/head | 5.1 мс (0.6%) | 5.3 мс (2.0%) |
| **device total** | **806.5 мс** | **269.0 мс** |

Для сравнения, dense_small профиль: device 198.1 мс — pointwise 68.6, matmul 49.6,
attention/KDA 43.0, other 14.5, norm 8.8, loss/head 5.7, gather 5.1, optimizer 1.4.

Что доминировало в capacity 512 (по числу вызовов и времени):
- 4800 отдельных параметров (2304 матрицы экспертов + 2304 скалярных `scale`) → `Optimizer.step`
  149 мс (один Triton-launch на параметр), `PerParamClip` и finite/scrub-циклы — десятки тысяч
  мелких kernels за шаг (`AbsFunctor` 9912/шаг, `MeanOps` 4494/шаг, `where`/`nan_to_num`/`where`
  ~9600/шаг и т.д.).
- 4478 вызовов `lowbit_mm` за шаг: 64 эксперта × 3 линейных × 12 слоёв × recompute, плюс
  переупаковка fp4-кодов/весов на каждый replay; gather/scatter с 4× паддингом (32 768 слотов
  против 8192 назначений).
- `matmul/gemm` в capacity был всего 77 мс: экспертные GEMM не были главным временем, главным
  был launch/clip/optimizer overhead на фрагментированных параметрах.

Stacked после переноса весов в единые параметры (453 параметра вместо 4800):
- optimizer 149 → 3.8 мс, `PerParamClip` и finite-циклы упали пропорционально числу параметров;
- `matmul/gemm` 50.6 мс — ровно уровень dense_small (49.6 мс): три bmm на слой на фиксированных
  слотах дешевле, чем выигрыш от суженного shared-эксперта;
- оставшаяся цена MoE над dense — pointwise/glu (+32 мс: ternarize весов экспертов, clip, glu,
  маршрутизация), gather/scatter (+12 мс), прочие (+11 мс), плюс шум/запуски.

## Гипотезы и эксперименты

### a) capacity sweep (capacity dispatch, 10 шагов, без обучения)

| capacity | с/шаг | dropped назначений | dropped % | max_load_ratio |
|---:|---:|---:|---:|---:|
| 512 | 0.765 | 0 | 0.0000 | 1.902 |
| 256 | 0.715 | 1736 | 0.1766 | 1.918 |
| 192 | 0.742 | 8134 | 0.8274 | 2.059 |
| 160 | 0.789 | 29908 | 3.0424 | 1.749 |
| 128 | 0.767 | 150184 | 15.2775 | 1.824 |

Вывод: capacity-путь launch-bound — уменьшение слотов не ускоряет шаг (разница в шуме), а
dropped% при ≤192 превышает цель 0.5% уже на необученном роутере; в 1000-шаговом прогоне
e64_l192 при 512 было 0.307% dropped. Поэтому 512 оставлен, auto 1.1–1.2×mean не подходит
без dropless-ядра.

### b) grouped GEMM / stacked bmm

- `torch.nn.functional.grouped_mm` на sm120 (RTX 5070 Ti) уходит в `_grouped_mm_fallback`:
  внутри `offs.cpu()` + цикл `aten::mm` по 64 группам. Замер: 7.3 мс на слой fwd+bwd (192 mm),
  и CUDA graph захват падает с `Cannot copy between CPU and CUDA tensors during CUDA graph
  capture` (offs.cpu() внутри op). Не graph-safe на этой карте/torch.
- Stacked веса `[E, F_e, ℓ]` + `torch.bmm` по `[E, slots, width]` на фиксированных слотах:
  graph-safe, 1–3 bmm на слой. Первый вариант (stack на каждый forward поверх 64 мелких
  `SwiGLU`) дал только 0.500 с/шаг: остались 4800 параметров в optimizer/clip.
- Решающим оказался **stacked storage**: один Parameter на проекцию (`[E,F_e,ℓ]`), векторы
  `scale[E]`, `state_dict`-хуки сохраняют старые ключи `experts_list.{e}.{gate,up,down}.{weight,scale}`
  (round-trip с capacity-чекпоинтами). 4800 → 453 параметра. Шаг 0.718 → 0.280 с.
- STE сохранён: `_StackedTernary`/`_StackedInt4` возвращают плотные градиенты и scale-грады,
  `ternary_ste_bwd` считается; int4-блок 0 (`hi_precision_blocks=1`) поддержан.

### c) выравнивание F_e

F_e=384 уже кратно 128 и 64; менять не нужно. Паддинг 4× (512 слотов при mean=128) внутри bmm
не доминирует: весь matmul/gemm модуля 50.6 мс ≈ dense_small 49.6 мс; снижать слоты нельзя
из-за dropped% (пункт a).

### d) CUDA graph

Stacked-путь захвачен и 10 раз воспроизведён как единый граф (`GraphStep`, body_only AdamW8Bit):
шота нет, dropped=0, потеря/логиты совпадают с eager (GPU-тест `test_graph_moe.py`).

## Эквивалентность / BPB parity

Одинаковые bf16 веса (capacity state_dict → stacked), один батч 8192 токенов, eval forward:

| режим | capacity loss | stacked loss | Δ loss | max Δ logits |
|---|---:|---:|---:|---:|
| `lowbit_mode=off` | 10.9812164 | 10.9812164 | **0.00e+00** | **0.0000** |
| `lowbit_mode=nvfp4` (прод) | 10.9808426 | 10.9689827 | 1.19e-02 (≈0.006 BPB) | 2.98 |

Прод-разница — только из-за того, что capacity читает экспертов через nvfp4-квантование
активаций, а stacked — bf16 (точнее на 0.012 nat на этом батче). CPU-тесты: E=1 capacity vs
stacked совпадают по loss/градиентам; ternary и int4 ручные проверки дали Δ=0; state_dict
round-trip проверен.

100-шаговая тренировка (один seed/батчи, eval 8 батчей; одинаковый бюджет 819,200 токенов):

| путь | мс/шаг | dropped | loss | BPB |
|---|---:|---:|---:|---:|
| capacity 512 | 761.3 | 10 944 (0.1113%) | 9.523438 | 4.718558 |
| stacked 512 | **268.9** | 11 224 (0.1142%) | **9.507812** | **4.710816** |

Скорость на реальном trainer-цикле 2.83×; dropped 0.114% ≤0.5%; качество не хуже
(ΔBPB −0.0077 в пользу stacked, в пределах bf16-vs-fp4 разницы); число параметров и active FLOPs не изменились.

## Изменения в коде

- `src/dormouse_train/model/moe.py`: `dispatch="stacked"` (`_StackedExperts`, `_StackedTernary`,
  `_StackedInt4`, `_forward_stacked`); дефолтные `eager`/`capacity` не изменены.
- `src/dormouse_train/model/block.py`: передаёт `weight_qat` в `MoEFFN`.
- `src/dormouse_train/config_validate.py`: `moe_dispatch="stacked"` разрешён с `cuda_graph`;
  `weight_bits_schedule` с stacked отклоняется (ширина читается как ternary).
- Тесты: `tests/test_moe_dispatch.py` (E=1 эквивалентность, state_dict round-trip, форма/
  детерминизм/no-dropped), `tests/test_latent_moe.py` (latent equivalence, validation),
  `tests/test_graph_moe.py` (GPU graph replay two batches).

Включение: в конфиге `moe_dispatch = "stacked"` (capacity=512 как раньше; дефолт прежний).

## Риски

- `PerParamClip` теперь видит один stacked-тензор на проекцию: один clip-фактор на все эксперты
  матрицы вместо отдельного на эксперта. Блочная 8-бит квантизация AdamW8Bit остаётся выровненной
  по экспертам (F_e*ℓ = 73728 = 36×2048), но `scale[E]` — один блок.
- `named_parameters()` в stacked-режиме именует `experts_list.gate_weight` вместо
  `experts_list.0.gate.weight`; скрипты подсчёта active-параметров по старым именам нужно
  адаптировать (state_dict/чекпоинты старые ключи сохраняют). Resume старого capacity-прогона
  в optimizer-состоянии невозможен (другой набор параметров); warm start через `init_from`
  по state_dict работает.
- Fixed slots 512 сохраняют те же dropped% (~0.3% на длинном обученном роутере), что и capacity.
