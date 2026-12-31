# EXP-SGTOP1-RESULT — SG-Top1 MoE screen (FUND-extreme-moe.md)

Дата: 2026-12-21. Ветка `v3`, HEAD `ed9e76d` (+ незакоммиченные правки волны). GPU: RTX 5070 Ti 16 GB.
Вердикт: **FAIL / STOP (S2 G-LIVE; BPB прогона недействителен; retry after bias fix: S1 smoke liveness FAIL, full S2 не запускался).**
Причина FAIL — не «математика хуже dense», а провал liveness: `balance_bias` был переведён в bf16 вместе с моделью, шаг ±0.001 замерзал на сетке ±0.5; роутер схлопнулся в ~15/128 экспертов, гейты ушли в насыщение. Баг найден аудитом, исправлен в коде (`moe._apply` держит контроллерные буферы SG-Top1 в fp32), но полный S2-прогон после фикса не перезапущен: бюджет GPU ≤4 ч исчерпан (dense 0.18 ч + E128 3.34 ч = 3.52 ч).

## Что реализовано

- `src/dormouse_train/model/moe.py`:
  - опция `sg_top1`: `g = sigmoid(s_j)` по сырому логиту выбранного эксперта **без renormalization**, выбор `j = argmax_i(s_i + b_i)` (bias только в выборе, не в gate);
  - top-1, shared expert остаётся: `y = shared(x) + g · E_j(x)` (residual в блоке);
  - sign-step обновление: `b_i <- clamp(b_i + 0.001·sign(1/E − load_i), −1, 1)`;
  - `balance_bias` persistent только для `sg_top1` (старые state-dict ключи дефолта не меняются); `_apply` сохраняет `balance_bias`/`pending_hits`/`expert_hits` в fp32 при `model.to(bfloat16)` для `sg_top1`;
  - путь по умолчанию (`sg_top1=False`, E=1/k=1) не изменён.
- `src/dormouse_train/config.py`: поле `moe_sg_top1: bool = False`.
- `src/dormouse_train/config_validate.py`: L1-отказы для `moe_sg_top1`: `moe_experts >= 64`, `moe_topk == 1`, `moe_shared == 1`, `d_ffn > 0`, effective `F_e > 0`.
- `src/dormouse_train/model/block.py`: проброс `sg_top1=config.moe_sg_top1`.
- `src/dormouse_train/train/resume.py`: `moe_sg_top1` в `_RESUME_KEYS`.
- `src/dormouse_train/preflight.py`: механизм `moe_sg_top1`.
- `tests/test_sg_top1.py`: 9 тестов.
- Скрипты/конфиги: `research/sgtop1_s0.py`, `research/sgtop1_audit.py`, `research/sgtop1/{dense,e64,e128,e256,e128_s1_retry}.toml`.
- Логи и журналы: `research/sgtop1/runs/dense/run.jsonl`, `research/sgtop1/runs/e128/run.jsonl`; чекпойнты 1.5–1.6 GB удалены после аудита (диск ~6 GB).

## Гейты S0 (CPU)

Команда: `.venv/bin/python -m pytest tests/test_sg_top1.py -q` → **9 passed in 1.08 s**.
Покрыто: bitwise-снимок дефолтного E=1/k=1 (logits sha256 `bd2639b2…59c34`, loss `7.9255595207214355`, keys sha256 `0744e96d…509c` = HEAD-снимок до правок); формула SG-Top1 (raw sigmoid, bias только выбор, не renorm); sign-step ±0.001/clamp/dead rescue; admission capacity==eager; persistent bias только у SG; fp32-буферы при bf16-cast; отказы конфига/модуля.
Float64 finite-difference router grad (E=4, d=8): `max_abs_err = 2.384e-13` (<1e-5), `max|grad_numeric| = 1.545e-4`, nnz=24.

Команда: `.venv/bin/python research/sgtop1_s0.py` (лог `/tmp/opencode/sgtop1_s0_fixed.log`).
Meta-build 650M (совпадает с FUND §2.2):

| arm | total | active |
|---|---:|---:|
| dense (E1,k1,Fs5120,Fe5120) | 649,638,543 | 649,638,543 |
| A E64 (Fs256,Fe156) | 650,850,789 | 84,755,343 |
| B E128 (Fs256,Fe78) | 652,082,277 | 81,491,343 |
| C E256 (Fs256,Fe39) | 654,545,253 | 81,702,543 |

Meta-build рабочего масштаба 191M (vocab 32773):

| arm | total | active | steps при dense 800 (равные nominal 6·N_active) |
|---|---:|---:|---:|
| dense | 191,351,932 | 191,351,932 | 800 |
| E64 (Fs256,Fe92) | 191,934,619 | 31,684,732 | 4831 |
| E128 (Fs256,Fe46) | 192,526,555 | 31,002,748 | 4938 |
| E256 (Fs256,Fe23) | 193,710,427 | 31,546,492 | 4853 |

30-шаговые CPU dry-run (tiny 2-layer, capacity dispatch, свежий loss/optimizer):
| E | steps | median step_s | eval loss | eval BPB | router_grad | gate_std_min | bias_norm | hits_sum_ok |
|---:|---:|---:|---:|---:|---|---:|---:|---|
| 64 | 30 | 0.1566 | 5.586687 | 2.014971 | 2/2 | 0.044426 | 0.176–0.182 | true |
| 128 | 30 | 0.2990 | 5.609359 | 2.023149 | 2/2 | 0.035187 | 0.255–0.267 | true |
| 256 | 30 | 0.5904 | 5.677765 | 2.047821 | 2/2 | 0.019899 | 0.407–0.410 | true |

(`dead_max` 53/120/248 в dry-run — артефакт 32 токенов аудита: при 32 токенах максимум различмых экспертов ≤32; это не оценка L5.)

## Гейты S2 (GPU, масштаб 191M, seed 7, данные train-bound/heldout agentic-special, eval_batches=16)

Команды:
- `.venv/bin/python -m dormouse_train.cli train --config research/sgtop1/dense.toml`
- `.venv/bin/python -m dormouse_train.cli train --config research/sgtop1/e128.toml`
- `.venv/bin/python research/sgtop1_audit.py --config research/sgtop1/e128.toml --checkpoint research/sgtop1/runs/e128/ckpt.pt --device cuda --batches 4 --window 512`

Равные nominal 6·N_active·tokens: dense 800×8192 = 6,553,600 токенов, E128 4938×8192 = 40,452,096 токенов.
`weight_average=0.995` включён в обоих (primary — live `bpb`; `bpb_avg` указан отдельно).

| run | steps | median step_s | sum step_s | final eval step | loss | BPB (live) | bpb_avg | peak GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dense (legacy E1/k1) | 800 | 0.6628 | 534.6 | 799 | 8.664062 | 4.292765 | 4.538563 | 3.001 |
| E128 SG-Top1 | 4938 | 3.1611 | 11805.9 | 4937 | 7.462891 | 3.697623 | 3.958905 | 2.611 |

Наблюдаемая ΔBPB = −0.595142, но **BPB недействителен из-за провала G-LIVE** (FUND §5.2/§6.3). E64/E256 GPU-армы и S3 не запускались.
Диагностика скорости E128: до старта `weight_average` (step <2468) median step_s=1.1791, после — 3.3112 (WeightAverage.update обходит ~4608 параметров экспертов Python-циклом с RNG-перекодировкой; при `weight_average=0` полный прогон ~1.6 ч). Wall speedup vs dense отсутствует; nominal 6N cut 6.17x.

### Liveness-аудит E128 (первый прогон, до фикса)

`audit_tokens=2048`, `checkpoint_step=4938`, layers=12, experts=128.

- L2 router grad: `router_grad_layers_pos = 12/12`, `nnz_min = 10752`, `grad_norm_min = 0.000843`; **но** `router_row_cov_min = 0.1094`, `row_cov_mean = 0.4661` (<0.80) → **FAIL**.
- L4 gate: `gate_mean_min = 0.946255`, `gate_mean_max = 0.992046`, `gate_range_min = 0.815380`, `gate_std_min = 0.004450` (<0.01), `gate_std_mean = 0.016237`, `gate_in_range_min_frac = 0.0` (порог >0.5) → **FAIL (saturation)**.
- L5 load: `dead_zero_max = 113/128`, `dead_frac_max = 0.8906` (порог ≤0.20), `load_max_ratio_max = 38.3125`, `entropy_norm_min = 0.5240` → **FAIL**.
- L6 bias: `bias_l2_min = 5.20978`, `bias_l2_max = 5.649167`, `bias_abs_max = 0.5`, `bias_sat_frac_max = 0.0`, `bias_layers_moved = 12`. Bias двигался, но замерз на bf16-сетке ±0.5 (слой 0: min=−0.5, max=0.5, norm=5.649); при bf16 ulp(0.5)=0.003906 > 2·0.001 шаг округляется в ноль → **FAIL (controller frozen)**.
- L7 counters: `hits_sum_ok = true`, но `dropped_total = 7808` (>0) из-за переполнения capacity при схлопнутом routing → **FAIL**.
- L8 fit: peak 2.611 GiB, total 192.5M ≤0.90B, `dropped`/cosine-проба экспертов не измерена полностью → fit PASS, specialization не измерена.

### Исправление после аудита

- В `moe.py` добавлен `_apply`: для `sg_top1` буферы `balance_bias`, `pending_hits`, `expert_hits` остаются fp32 после `model.to(bfloat16)`; тест `test_sg_top1_bf16_cast_keeps_controller_fp32_and_step_moves` подтверждает dtype fp32 и шаг ±0.001 на bf16-модели. Все 9 тестов `test_sg_top1.py` проходят; `mypy src/dormouse_train/model/moe.py` clean; `ruff check`/`format --check` clean.
- 100-шаговый GPU-ретрай S1 после фикса (`research/sgtop1/e128_s1_retry.toml`) **не выполнен**: карта была занята чужими процессами (≥3.5–9.2 GiB) до конца окна ожидания; полный S2-ретрай после фикса также не выполнен из-за лимита ≤4 ч GPU.

## Verdict

**FAIL (S2 G-LIVE; STOP).** Качество (ΔBPB −0.595) не засчитывается: liveness L2/L4/L5/L6/L7 провалены, routing не жив. Это провал контроллера/инструмента (bf16-округление шага bias), а не доказательство бесполезности идеи; полный S2 после фикса одним прогоном (E128, 4938 шагов, желательно `weight_average=0` или исправленный EMA) остаётся обязательным перед любым PASS/DROP по качеству.

## Что не сделано

- Полный S2 E128 (4938 шагов) и S1 liveness-прогон после fp32-фикса; проверка, что gate не уходит в насыщение и load держится на всём горизонте 40.45M токенов.
- GPU-армы E64 и E256 (только meta-build и CPU 30-step dry-run).
- S3 decisive (4000-step-equivalent, 2 seeds), 650M-масштаб, downstream/reasoning, staged 3B.
- Журналирование `dropped` в training-графе (сейчас есть только в аудите; отсутствие счётчика = UNMEASURED для L7).
- Измерение pairwise expert cosine (L8 specialization) и output sensitivity на финальном чекпойнте.

## Retry after bias fix (2026-12-21)

После фикса fp32-буферов (`moe._apply`) сделано два изменения инструментария без чекпойнтов:
- `research/sgtop1_audit.py`: `audit_model(...)` переиспользуется и для in-memory модели, добавлен контролируемый `bias_step` probe (`pending_hits=0 → forward → forward → Δbias`, затем состояние восстановлено), и отчёт `controller_fp32_after_bf16_train`.
- `research/sgtop1_run_audit.py`: тот же `Trainer(...).run()` путь, но `trainer_module.save` отключён (0 байт чекпойнтов на диск); после прогона модель аудируется в памяти. Конфиг полного ретрая `research/sgtop1/e128_wa0.toml` (те же 4938 шагов, `weight_average=0.0`) создан, но **не запускался**.

### S1 100-step smoke (E128, lr=1e-5, seed 7, weight_average=0)

Команда: `.venv/bin/python research/sgtop1_run_audit.py --config research/sgtop1/e128_s1_retry.toml --device cuda`
(лог `/tmp/opencode/sgtop1_retry_s1_b.log`; в `research/sgtop1/runs/e128_s1_retry/` только `run.jsonl`, `liveness.json`; чекпойнтов нет).

Journal: 100 шагов, median `step_s=0.9607`, final eval step=99 `loss=9.429688`, `bpb=4.672108`, `peak_gib=2.093`, `graph_replay=100`. Модель после train: `torch.bfloat16`, контроллерные буферы SG-Top1: `controller_fp32_after_bf16_train=true`.

Liveness (2048 токенов, 12 слоёв, E=128):

- **Bias fix работает:** `bias_layers_moved=12`, `bias_step_layers_moved=12`, `bias_step_nonzero_entries=1525`, `bias_step_abs_min=0.001`, `bias_step_abs_max=0.001`, `bias_step_err_vs_eta_max=2e-09`; `bias_l2_min=1.00743`, `bias_l2_max=1.098304`, `bias_abs_max=0.099`, `bias_sat_frac_max=0.0`.
- L4 gate: `gate_mean_min=0.75057`, `gate_mean_max=0.834122`, `gate_std_min=0.015826`, `gate_std_mean=0.022949`, `gate_in_range_min_frac=1.0`, `gate_range_min=0.691406`, `gate_range_max=0.917969` → **PASS**.
- L2 router grad: `router_grad_layers_pos=12/12`, `grad_norm_min=0.000635`, `nnz_min=6144`, но `router_row_cov_min=0.0625`, `router_row_cov_mean=0.1315` (<0.80) → **FAIL**.
- L5 load: `dead_zero_max=120/128`, `dead_frac_max=0.9375` (порог ≤0.20), `load_max_ratio_max=105.25`, `entropy_norm_min=0.2435` → **FAIL (routing collapsed)**.
- L7 counters: `hits_sum_ok=true`, но `dropped_total=9,181,831` (буфер accumulated в 100 training replays + audit forwards; audit-вклад сверху ≤ 8 forwards × 12 layers × ~512 = ~49k, остальное — training capacity overflow; при checkpoint-recompute счётчик может складываться дважды, но и это ≥~46% токенов/слой-forward). Фактически routing схлопнулся почти с шага 0: в audit max один эксперт получает 1684/2048 токенов (82%), 120 экспертов не получают ни одного, gate не насыщен. Причина не в bf16-bias и не в ±1 clamp (bias к шагу 100 лишь ±0.099; шаг ±0.001 верен): top-1 argmax по линейному router выбирает узкое подмножество экспертов на общих (подытоженных attention) направлениях скрытых состояний, bias-контроллер со скоростью 0.001/шаг не успевает удерживать баланс, capacity dispatch дропает большинство токенов.

### Решение

По условию задачи (смоук liveness FAIL) **полный S2 E128 4938 шагов не запускался**. Итог: **FAIL / STOP** — исправление bf16-буфера подтверждено (шаг bias реально ±0.001, fp32), но routing-liveness проваливается уже на 100 шагах (L2/L5/L7), качественный BPB ретрая отсутствует и не заявляется. Нужен механизм баланса/маршрутизации, удерживающий load с шага 0 (например, нормировка/центрирование входа router, стартовый bias или иная инициализация/скорость контроллера), затем повторный S1 и S2; текущая реализация SG-Top1 в 191M-режиме с capacity dispatch непригодна.

## Balance fix attempt 2 (2026-12-21)

Попытка удержать баланс (последняя перед закрытием SG-Top1):

- `src/dormouse_train/model/moe.py`: для `sg_top1` добавлен `_router_input(x)` — центрирование скрытого состояния по оси токенов последовательности и `LayerNorm` на токен; router читает этот вход (residual-путь остаётся на исходном `x`). Веса router инициализируются Rademacher ±0.02 (равные L2-нормы строк; при ternary-кодах ±1 старт близок к равномерному). `SG_BALANCE_STEP = 0.01` (eta=0.01). В авто-режиме capacity для SG — не меньше 2×mean на эксперта; в GPU-конфигах задан явный `moe_capacity=512` (8×mean).
- `research/sgtop1_run_audit.py`: аудит в исходном bf16 без cast в fp32; отдельно `dropped_before_audit` (накопленный за trainer) и `dropped_total` (только audit-форварды); тренировочная статистика `expert_hits` (`train_dead_zero_max`, `train_load_max_ratio_max`, `train_entropy_norm_min`).
- `research/sgtop1_audit.py`: `bias_step` probe сравнивается с фактическим eta (0.01 для SG); отчёт `bias_step_abs_min/max`, `bias_step_err_vs_eta_max`.
- Тесты: `.venv/bin/python -m pytest tests/test_sg_top1.py tests/test_ffn_wide_swiglu.py tests/test_router_inert.py tests/test_moe_dispatch.py -q` → **20 passed**; `ruff check`/`format --check` и `mypy src/dormouse_train/model/moe.py` clean.

### S1 100-step GPU smoke, три подварианта

Команда (каждый запуск — тот же Trainer-путь через `sgtop1_run_audit.py`, чекпойнтов 0 байт; ожидание карты <2500 MiB перед стартом):
`.venv/bin/python research/sgtop1_run_audit.py --config research/sgtop1/<cfg>.toml --device cuda`

| cfg / run | изменения | steps | median step_s | eval BPB (step99) | peak GiB | dropped_before_audit | dropped_total (audit) | router row_cov min/mean | gate_std min | gate in-range frac | dead_zero max (frac) | load_max_ratio max | train dead_zero / ratio / entropy |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| `e128_s1_bal` / `runs/e128_s1_bal` | center+LN, eta0.01, auto cap (2×mean=128), audit fp32 | 100 | 0.9960 | 4.65856 | 2.096 | 376,280 | 375 | 0.9297 / 0.9635 | 0.012041 | 0.978 | 4 (0.1172) | 5.125 | 0 / 2.5837 / 0.9948 |
| `e128_s1_bal2` / `runs/e128_s1_bal2` | + cap512, audit bf16 | 100 | 1.7262 | 4.65856 | 2.403 | 2,097 | 0 | 0.9297 / 0.9720 | 0.018341 | 0.978 | 6 (0.1172) | 4.25 | 0 / 2.7704 / 0.9949 |
| `e128_s1_bal3` / `runs/e128_s1_bal3` | + equal-norm Rademacher router init, cap512 | 100 | 1.7245 | 4.689526 | 2.403 | 2,550 | 0 | 0.9453 / 0.9655 | 0.013414 | 0.9717 | 9 (0.1641) | 5.6875 | 0 / 2.7889 / 0.9942 |

Bias-контроллер во всех трёх: `bias_step_abs_min=bias_step_abs_max=0.01`, `bias_step_layers_moved=12`, `bias_step_nonzero_entries=1336–1365`, `bias_abs_max=0.65–0.75`, `bias_sat_frac_max=0.0`, `controller_fp32_after_bf16_train=true`. (В записанных `liveness.json` поле `bias_step_err_vs_eta_max=0.009` посчитано старым скриптом против hardcoded 0.001; после прогонов скрипт исправлен на фактический eta — `bias_step_abs_min/max` уже показывают 0.01.) Отладочный 1-шаговый запуск (`/tmp/opencode/sgtop1_dbg.toml`, cap512, window512, 1 batch): `dropped_before_audit=0`, bias=0 на аудите, `dead_frac_max=0.2578`, `load_max_ratio_max=6.75` — skew экспертной нагрузки на heldout agentic-special есть уже при нулевом bias.

### Итог attempt 2

**FAIL / STOP (SG-Top1 линия закрывается).** Центрирование+LayerNorm входа router, равные нормы строк и eta=0.01 удержали liveness L2/L4 и сократили мёртвых экспертов с 120/128 до 4–9/128 (`dead_frac` 0.117–0.164 ≤0.20 PASS), `router_row_cov` с 0.06–0.13 до 0.93–0.97, `dropped` с 9.18M (за 100 шагов) до 2–2.5k за 100 тренировочных реплеев (audit dropped 0). Но строгие гейты L5/L7 на 100-шаговом смоуке не проходят: `load_max_ratio` на heldout аудите 4.25–5.69 (>3), `dropped_before_audit` 2097–2550 (>0; capacity512 всё ещё ловит редкие выбросы >512 токенов на эксперта в тренировочных реплеях; 1-шаговый отладочный прогон дал 0). Причина остатка — систематическая экспертная нагрузка на heldout-домене (структурные повторы agentic-special) при top-1 router; контроллер bias настроен на pretrain-домен, равные нормы строк и текущая инициализация этого не устраняют. Aux load-balance loss (вес 0.01) не реализовывался; полный S2 E128 4938 шагов с `weight_average=0` (`research/sgtop1/e128_bal.toml`, cap512) **не запускался**, потому что смоук liveness не PASS. GPU-время попытки 2 ~0.2 ч из лимита 3 ч; чекпойнты не писались; диск не вырос; git не тронут.

Что не сделано: полный S2 и BPB attempt 2; E64/E256; S3; aux loss; dropless-альтернатива dispatch.

## Attempt 3: aux loss + dropless (2026-12-21)

Последняя попытка по запросу: Switch-style aux load-balance loss и dropless capacity.

### Реализовано

- `src/dormouse_train/model/moe.py`: для `sg_top1` добавлен `aux_alpha > 0`; в training-forward считается `L_aux = alpha * E * sum_i f_i P_i`, где `f_i` — доля токенов, выбранных top-1 (`chosen`), `P_i` — среднее по токенам `sigmoid(raw_logits[:, i])` (raw bias-free gate, без renormalisation); результат публикуется как `last_aux=(aux, 1.0)`. Gate остался raw `sigmoid(s_j)` без renormalisation, bias-контроллер прежний sign-step `eta=0.01`, clamp [-1, 1]. В eval `last_aux=None`.
- `src/dormouse_train/model/model.py`: `_call_block` добавляет `block.mlp.last_aux` в `self._aux`; `model.loss` при `self.training` складывает `value + coefficient * aux` (переиспользован существующий aux-механизм delta experts).
- `src/dormouse_train/model/block.py`: проброс `aux_alpha=config.moe_aux_alpha`.
- `src/dormouse_train/config.py`: поле `moe_aux_alpha: float = 0.0`. `config_validate.py`: `0 <= moe_aux_alpha < inf`, требуется `moe_sg_top1=true` при alpha>0. `resume.py`/`preflight.py`: ключ/механизм добавлены.
- Dropless: в конфигах `moe_dispatch="capacity"`, `moe_capacity=512` (при mean=64 это 8×mean ≥ 4×mean), все токены должны обрабатываться без overflow; в аудите `dropped_total=0`; тренировочные overflow считаются `dropped_before_audit` (L7).
- Тесты `tests/test_sg_top1.py`: формула aux против ручного расчёта, gradient flow в router, отсутствие aux в eval, достижение `model.loss`, отказы `aux_alpha<0`/без `sg_top1`, конфиг-валидация. Команда `.venv/bin/python -m pytest tests/test_sg_top1.py tests/test_ffn_wide_swiglu.py tests/test_router_inert.py tests/test_moe_dispatch.py tests/test_config_defaults.py -q` → **120 passed**; `ruff check`/`format --check`, `mypy` clean.
- Конфиги: `research/sgtop1/e128_s1_aux.toml` (alpha0.05 smoke), `e128_s1_aux01.toml` (alpha0.01 smoke), `e128_aux.toml`/`e128_aux01.toml` (полный S2 4938 шагов, подготовлены, не запускались).

### S1 100-step GPU smoke

Команда: `.venv/bin/python research/sgtop1_run_audit.py --config research/sgtop1/<cfg>.toml --device cuda` (GPU <2500 MiB перед стартом; чекпойнтов 0 байт; audit_tokens=2048).

| cfg / run | alpha | steps | median step_s | eval BPB (step99) | peak GiB | dropped_before_audit | dropped_total (audit) | row_cov min/mean | gate_std min/mean | in-range min frac | dead_zero max (frac) | load_max_ratio | entropy_norm_min | bias_abs_max | train dead / ratio / entropy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---|
| `e128_s1_aux` / `runs/e128_s1_aux` | 0.05 | 100 | 1.7363 | 4.697268 (loss 9.480469) | 9.729 | 109,756 | 0 | 0.7188 / 0.8385 | 0.04935 / 0.08837 | 0.896 | 33 (0.4531) | 12.75 | 0.8055 | 0.99 | 0 / 5.6720 / 0.9780 |
| `e128_s1_aux01` / `runs/e128_s1_aux01` | 0.01 | 100 | 1.7277 | 4.703074 (loss 9.492188) | 9.729 | 16,553 | 0 | 0.9219 / 0.9460 | 0.01893 / 0.04210 | 0.9854 | 5 (0.1562) | 6.375 | 0.9332 | 0.97 | 0 / 3.6002 / 0.9905 |

Оба: `router_grad_layers_pos=12/12` (nnz_min 70,656 / 90,597), `hits_sum_ok=true`, `bias_step_abs_min=abs_max=0.01`, `bias_step_layers_moved=12`, `bias_layers_moved=12`, `bias_step_err_vs_eta_max=2e-8`, `bias_sat_frac_max=0.0`, `controller_fp32_after_bf16_train=true`, `model_dtype_after_train=torch.bfloat16`.

### Итог attempt 3

**FAIL / STOP (SG-Top1 закрыт).** Aux loss не удержал баланс: при alpha=0.05 — коллапс (`dead_zero=33/128`, `dead_frac=0.4531`, `load_max_ratio=12.75`, `dropped_before_audit=109,756`, `row_cov_min=0.7188 <0.8`); при alpha=0.01 — лучше, но всё ещё FAIL по L5/L7 (`load_max_ratio=6.375 >3`, `dropped_before_audit=16,553 >0`, `train_load_max_ratio=3.60`) и хуже no-aux attempt 2c (`dead=9`, ratio5.69, dropped2,550). Аудит-форварды dropped=0 (capacity512 ≥4×mean хватает для аудита), но тренировочные реплеи всё ещё переполняют слоты. Причина: при независимых sigmoid-гейтах `P_i` слабо зависит от маршрута (около 0.5 у всех экспертов, константа `alpha*E/2`), aux-градиент действует только на перегруженные строки (`f_i>0`), а недогруженные не получают прямого драйвера; в итоге балансировка осциллирует и ухудшает load/bias (`bias_abs_max` вырос до 0.97–0.99). Дополнительно aux увеличил peak VRAM графа с 2.4 до 9.73 GiB (в пределах 14.9 GiB, но без пользы). alpha=0.1 не пробовался: тренд 0.01→0.05 монотонно ухудшается; no-aux остаётся лучшим по load/dropped и тоже FAIL.

Полный S2 E128 4938 шагов (`e128_aux*.toml`, weight_average=0) **не запускался**, потому что S1 liveness не PASS; сравнение BPB с dense baseline 4.292765 (800 шагов) не проводилось; dense на равных FLOPs не пересчитывался. GPU-время attempt 3: ~0.15 ч (2 смоука по ~4 мин, ожидание карты не в счёт); чекпойнтов нет; диск не вырос (свободно 3.5 GB, занято чужими процессами); git не тронут. Вердикт линии: инициализация/центрирование+LN, bias eta0.01 и aux с независимыми sigmoid-гейтами не проходят L5/L7 на 100-шаговом смоуке; SG-Top1 в текущем виде закрыт.


## Short S2 (bal2, 1000 steps) (2026-12-22)

Короткий S2 с конфигом баланс-фикса попытки 2 (`research/sgtop1/e128_bal_short.toml`: копия `e128_bal.toml`, `tokens=8192000` = 1000×8192, `eval_batches=16`, `eval_every=1000`, `weight_average=0`, `moe_capacity=512`). Чекпойнты не писались (`sgtop1_run_audit.py` отключает save), git не тронут.

Команда: `.venv/bin/python research/sgtop1_run_audit.py --config research/sgtop1/e128_bal_short.toml --device cuda` (лог `/tmp/opencode/sgtop1_bal_short.log`; GPU ждал 30 мин — чужие 2.7–3.0 GiB, в т.ч. Minecraft 1.7 GiB, порог <2500 MiB так и не достигнут; старт при 13+ GiB свободных, peak самой задачи 2.403 GiB, OOM нет).

### Обучение

| run | steps | tokens | median step_s | sum step_s | final eval step | loss | BPB | peak GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| e128_bal_short | 1000 | 8,192,000 | 1.8330 | 1844.1 | 999 | 8.703125 | 4.312119 | 2.403 |

`counters`: `graph_replay=1000`, `optim_steps=1000`, `fwd=bwd=8192000`, `nan_check=1000`.

### Liveness-аудит (2048 токенов, 12 слоёв, E=128)

`research/sgtop1/runs/e128_bal_short/liveness.json`:

- L2 router grad: `router_grad_layers_pos=12/12`, `grad_norm_min=0.019595`, `nnz_min=83684`, `router_row_cov_min=0.8516`, `row_cov_mean=0.9447` → **PASS** (>0.80).
- L4 gate: `gate_std_min=0.033644`, `gate_std_mean=0.046697`, `gate_in_range_min_frac=0.6938` (>0.5), `gate_mean=0.810–0.916`, `gate_range=0.680–1.0` → **PASS**.
- L5 load: `dead_zero_max=3/128` (`dead_frac_max=0.1641` ≤0.20), `entropy_norm_min=0.9291`, но **`load_max_ratio_max=4.8125`** (>3), `train_load_max_ratio_max=4.7674` → **borderline/FAIL по строгому порогу 3**.
- L6 bias: `bias_step_abs=0.01` (±, `err_vs_eta=9e-09`), `bias_layers_moved=12`, `bias_l2=9.45–9.95`, `bias_abs_max=1.0`, **`bias_sat_frac_max=0.3672`** (37% контроллера в clamp ±1), `controller_fp32_after_bf16_train=true` → шаг не заморожен, но контроллер частично насыщен.
- L7 counters: `hits_sum_ok=true`, **`dropped_before_audit=173293`** (за 1000 шагов; >0, ~173/шаг против 2.1–2.6k за 100 шагов в смоуке), `dropped_total=0` (аудит-форварды) → **FAIL по строгому L7**.
- L8 fit: peak 2.403 GiB, total 192.5M, `model_dtype_after_train=torch.bfloat16`.

### Сравнение BPB

- **Старый (невалидный) E128 на том же шаге**: в `research/sgtop1/runs/e128/run.jsonl` есть промежуточные eval: step 999 — loss 8.591797, **BPB 4.256960**. Новый bal2 на step 999 — 8.703125 / **4.312119**, т.е. **+0.0552 BPB хуже** при том же бюджете токенов. (В старом прогоне `weight_average=0.995` стартует только ~step 2468, так что на step 999 режим тот же — без EMA; но старый прогон был с коллапсом роутера и замороженным bf16 bias, поэтому его BPB недействителен.)
- **Dense 800 шагов** (`4.292765`, 6,553,600 токенов): новый E128 1000 шагов `4.312119` на 25% большем числе токенов, но **FLOPs НЕ равны**: formula 6·N_active·tokens, N_active(dense)=191,351,932, N_active(E128)=31,002,748:
  - dense 800: 6·191.35M·6.5536M = 7.524e15 FLOPs;
  - E128 1000: 6·31.00M·8.192M = 1.524e15 FLOPs;
  - dense 800 в **4.94× больше FLOPs**; равные FLOPs для E128 1000 = **162 шага dense** (проверка: старые 4938 шагов E128 = 800 шагов dense точно, 1.0001×).
  - Dense на равных FLOPs: ближайшие измеренные точки dense — step 199 BPB 4.579207 (step 162 не измерялся, был бы хуже/около 4.6+); т.е. на равных FLOPs E128 1000 (4.3121) лучше dense ~199-step на ~0.267 BPB. Но до dense 800 (4.2928) недотягивает (−0.0194 BPB при 4.94× меньше FLOPs, т.е. по FLOPs-эффективности впереди).
- Для контекста: старый E128 (невалидный) в конце 4938 шагов дал 3.697623 на равных FLOPs с dense 800 — если bal2 сохранит похожую траекторию, полный S2 мог бы дать ~3.8–3.9, но это экстраполяция.

### Verdict

Liveness качественно удержался (row_cov 0.85+, gate_std 0.034, dead 3/128, audit dropped 0), но строгие гейты L5/L7 не пройдены: `load_max_ratio=4.81 > 3`, `dropped_before_audit=173,293 > 0`, плюс `bias_sat_frac=0.367` и BPB на step 999 хуже невалидного E128 (+0.055). **Полный S2 (4938 шагов) по действующей политике гейтов не стоит запускать (FAIL/STOP)**; если ослабить L7/L5 как smoke-критерии, запуск имел бы смысл только как проверка, догонит ли bal2 dense 800 на равных FLOPs — но бюджет 3 ч не оправдан при 37% насыщенного bias после 1000 шагов и растущем overflow.


## Quantile Balancing (2026-12-22)

Попытка 4: заменить sign-step контроллер bias на Quantile Balancing из Kimi K3 (arXiv:2607.24653 eq.14, k=1, n=E=128).

### Реализовано

- `src/dormouse_train/model/moe.py`: в SG-Top1 forward (`training`, `no_grad`) считаются `s = sigmoid(raw_logits)` (post-sigmoid raw), `u = s + balance_bias`, `α = argtop-k+1(u)` (второй максимум для k=1), `margins = s − α` и копируются in-place в неперсистентный plain-буфер `_pending_margins` (фиксированный адрес для CUDA-graph replay). `update_balance()` (вызывается моделью в начале следующего forward) делает `q = torch.quantile(margins, 1−1/E, dim=0)`, `bias = −q`, центрирует `bias -= bias.mean()` и пишет в `balance_bias` (fp32); bias не влияет на собственный батч. В eval/аудите `update_balance` не работает, bias frozen. Sign-step для SG удалён (`SG_BALANCE_STEP` нет); legacy-путь не тронут. Добавлен `clear_pending_balance()` для probe.
- `research/sgtop1_audit.py`: hook gate-статистики теперь использует `_router_input(x)` для SG (раньше считал `router(flat)` — статистика gate в прошлых попытках была не про фактический вход роутера); probe определяет `bias_controller="quantile"`, `bias_step_err_vs_eta_max=null`, добавлен `bias_mean_abs_max`; probe очищает pending margins.
- `tests/test_sg_top1.py`: 4 новых QB-теста (формула против ручного `torch.quantile` и zero mean; равные loads на синтетике → b=0; применение только на следующем шаге, eval не меняет b; model-level next step) + bf16-тест переписан на QB (fp32 буферы, сдвиг bias). Команда `.venv/bin/python -m pytest tests/test_sg_top1.py tests/test_ffn_wide_swiglu.py tests/test_router_inert.py tests/test_moe_dispatch.py tests/test_config_defaults.py -q` → **124 passed**; `ruff check`/`format --check` и `mypy src/dormouse_train/model/moe.py` clean.
- Конфиги: `research/sgtop1/e128_s1_qb.toml` (100 шагов / 819200 токенов), `research/sgtop1/e128_qb_short.toml` (1000 шагов / 8192000 токенов, подготовлен, не запускался).

### S1 100-step GPU smoke с QB

Команда: `.venv/bin/python research/sgtop1_run_audit.py --config research/sgtop1/e128_s1_qb.toml --device cuda` (лог `/tmp/opencode/sgtop1_s1_qb.log`; журнал/аудит `research/sgtop1/runs/e128_s1_qb/`, чекпойнтов 0 байт). GPU перед стартом 2879–2995 MiB (Minecraft 1735 MiB, порог <2500 MiB не достигался; свободно 13+ GiB, peak задачи в пределах нормы, OOM нет).

Journal: 100 шагов, `graph_replay=100`, `optim_steps=100`, финальный eval step 99: loss 9.445312, BPB 4.679849, peak 2.448 GiB.

Liveness (2048 токенов, 12 слоёв, E=128) из `runs/e128_s1_qb/liveness.json`:

- L2 router grad: `12/12`, `grad_norm_min=0.009413`, `nnz_min=85222`, `row_cov_min=0.8672`, `row_cov_mean=0.9160` → PASS.
- L4 gate: `gate_std_min=0.033896`, `gate_std_mean=0.038113`, `gate_in_range_min_frac=0.9395` (>0.5), `gate_mean=0.815–0.858`, `gate_range=0.695–1.0` → PASS.
- L5 load: `dead_zero_max=12/128`, **`dead_frac_max=0.2266`** (>0.20), `load_max_ratio_max=8.375` (>3), `entropy_norm_min=0.8975`, train: `train_dead_zero=0`, `train_load_max_ratio_max=5.6438`, `train_entropy_norm_min=0.9665` → **FAIL**.
- L6 bias: `bias_controller=quantile`, `bias_mean_abs_max=0.0` (центрирован), `bias_abs_max=0.219162`, `bias_l2=0.398–0.572`, `bias_sat_frac_max=0.0`, `bias_step_layers_moved=12`, `bias_step_nonzero_entries=1536`, `bias_step_abs_min/max=9e-06/0.16232`, `controller_fp32_after_bf16_train=true` → контроллер работает, не насыщен; шаг per-batch шумный (max 0.162 при |b|≤0.22).
- L7 counters: `hits_sum_ok=true`, **`dropped_before_audit=19863`** (за 100 шагов; ~199/шаг против 21/шаг у bal2 S1), `dropped_total=0` (аудит) → **FAIL**.

Сравнение с S1 bal2 (100 шагов, те же настройки кроме контроллера): QB хуже по load (`8.375` vs `4.25`), dead_frac (`0.2266` vs `0.1172`), dropped (`19863` vs `2097`), train ratio (`5.64` vs `2.77`). Часть разницы gate-метрик — из-за исправленного hook (`_router_input`), но load/dropped считаются по `expert_hits`/`dropped` и сравнимы напрямую.

### Решение

S1 liveness с QB **FAIL** (L5/L7, хуже bal2 на том же смоуке), поэтому по условию 1000-шаговый short S2 с QB не запускался; BPB не измерялся. Причина остатка — шумная per-batch квантильная оценка (шаг bias до 0.162/шаг, осцилляция при |b|≤0.22) не удерживает нагрузку на heldout/train при top-1; capacity512 переполняется чаще, чем у sign-step bal2 с eta=0.01. Итог линии SG-Top1: **FAIL / STOP**; QB в текущем виде (без сглаживания/EMA и без aux) не решает баланс.


## CRITICAL: non-causal router input fixed (2026-12-22)

Аудит нашёл: `moe._router_input` центрировал по оси токенов (`xf.mean(dim=-2)`), т.е. роутинг токена t зависел от будущих токенов (утечка train/eval, все BPB попыток 2/3/QB/short S2 невалидны), а при `seq_len=1` центрирование давало ноль → LN(0)=0 → все эксперты равны. Исправлено: `_router_input` теперь только per-token `LayerNorm` по признакам, форма выхода = форме входа, никаких межтокенных операций. Добавлен `_router_logits` (для bf16-модели router-matmul в fp32, т.к. bf16-логits квантуют хвост маржинов). Тесты `tests/test_sg_top1.py`: causality (замена будущих токенов не меняет прошлые router-входы/логиты), seq_len=1 ненулевой вход/невырожденные логиты, shape=input; 15 passed; смежные сюиты 124 passed; ruff/mypy clean.

**Аннулированы утечкой (centering по токенам):** все прогоны попыток 2 и 3, QB S1, short S2 (`e128_bal_short` BPB 4.312119), а также промежуточные диагностические прогоны до фикса (`qb_fp32`, `qb_ema02/01`, `qb_e4`, `sign005`). Их liveness и PB/BPB не использовать.
**Не затронуты:** dense 800 шагов (legacy маршрут без `_router_input`, 4.292765/4.579207), первый E128 4938 шагов BPB 3.697623 (запущен до появления centering; его liveness всё равно FAIL из-за bf16-bias, но утечки нет), retry S1 `e128_s1_retry` 100 шагов (до попытки 2, утечки нет).

### Диагностика QB на исправленном входе

1. Формула `torch.quantile(..., dim=0)` корректна: на непрерывных синтетических scores 8192×128 выше `1−1/E`-квантиля ровно 64/128 на эксперта (ratio 1.000), mean(b)=0.
2. На реальном батче до фикса (bf16 logits) маржины квантованы (~275 уникальных значений/колонка, атом в 0): counts above = mean 48.6, min 14, max 64, ratio 1.316 — не 64; причина — ties/атом в 0, а не semantics `torch.quantile`. С fp32 router counts above на исправленном входе: mean 59.7–63.8, min 0–40, max 64, ratio 1.003–1.072 (почти 64, хвост зависит от мёртвых/узких колонок).
3. Но one-step QB update на исправленном входе схлопывает load ещё сильнее: сразу после forward/update same-batch `load_max_ratio` 34–128, `dead_zero` 84–125/128; fixed-batch итерации QB сходятся/застревают на ratio≈76, dead 125–127, |b|max≈0.377. Причина после фикса: без межтокенного центрирования начальные router-логиты коллапсируют в ~1 эксперта (iter1 даже с b=0: ratio mean 82.4, dead 127/128); one-step квантильная подгонка хвоста маржинов не выравнивает argmax при разнородных распределениях и большом дрейфе.

Варианты на исправленном входе (100-шаговый S1) и итог — см. раздел ниже.


### QB diagnosis на исправленном (causal) `_router_input`: варианты 100-шагового S1

Все прогоны с `e128_s1_*_fix.toml` (лог `/tmp/opencode/sgtop1_s1_*_fix.log`, чекпойнтов 0 байт), аудит 2048 токенов:

| вариант | dead_zero (frac) | load_max_ratio | dropped_before_audit | bias_abs_max / sat_frac | gate_std_min | row_cov_min | train dead / ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| QB (fp32 router, causal) | 127 (0.9922) | 128.0 | 7,737,825 | 0.401 / 0.0 | 0.0106 | 0.0078 | 115 / 126.2 |
| QB + EMA 0.2 | 126 (0.9922) | 127.875 | 7,790,437 | 0.383 / 0.0 | 0.0088 | 0.0078 | 113 / 111.3 |
| QB update every 4 | 126 (0.9844) | 123.375 | 7,662,963 | 0.388 / 0.0 | 0.0126 | 0.0156 | 116 / 122.7 |
| sign-step eta 0.05 | 97 (0.8203) | 87.375 | 2,402,659 | 1.0 / 0.758 | 0.0590 | 0.2891 | 73 / 24.5 |
| sign-step eta 0.10 | 104 (0.8516) | 91.375 | 3,019,923 | 1.0 / 0.781 | 0.0501 | 0.2500 | 74 / 25.8 |

**Причина:** после удаления межтокенного центрирования начальные router-логиты на общем направлении hidden states коллапсируют в одного эксперта ещё до любого контроллера (same-batch forward с b=0: load ratio 82.4, dead 127/128). Per-token LayerNorm по признакам этого общего направления не убирает; QB/EMA/periodic/sign не успевают/не могут выровнять argmax (sign-шаг лишь снижает коллапс: train ratio 24–26 vs 111–126, но dead 73–74/128, clamp насыщен на 76–78%).

**Expert Threshold (синтетический mini-test, `research/sgtop1_threshold_mini.py`):** 100 дрейфующих батчей 2048×128, τ_j обновляется EMA квантиля `1−1/E` по предыдущему батчу: ratio mean 2.25–2.49 (max 3.5–4.2), dead 0, zero-token 7–34%, multi-expert 31–80%, dropped (cap512) mean 2–36k (ранние шаги); на текущем батче порог не калибруется без утечки. Тоже не PASS по load_max_ratio >3.

**Итог:** ни один вариант не PASS; 1000-шаговый short S2 не запускался; BPB не измерялся. SG-Top1 с causal router-input требует иного стартового разбиения (обучение router/инициализация без общего направления) до любых контроллеров.


## Causal router mean + persistent buffers (2026-12-22)

- `src/dormouse_train/model/moe.py`: на слой `router_mean` (d_model, fp32) вычитается из hidden state до per-token LayerNorm (`LayerNorm(x − router_mean)`); `router_mean` обновляется one-step-late в `update_balance()` из `pending_router_mean` (mean токенов прошлого батча): первый батч инициализирует буфер (`router_mean_ready=0→1`), далее `router_mean ← (1−β)·router_mean + β·mean(x.detach())`, β=0.1 по умолчанию; в eval/аудите не обновляется, значения заморожены; `seq_len=1` работает (router_mean ≠ токен). Heuristic: тот же one-step pattern, что balance_bias.
- MEDIUM audit #2 fix: `router_mean` и `router_mean_ready` теперь persistent buffers при `sg_top1=True` (ключи в state_dict, fp32; `_apply` держит их fp32 при bf16-cast); `pending_router_mean` non-persistent; для `sg_top1=False` ключи state_dict не изменились (HEAD snapshot тест проходит). Добавлен roundtrip-тест: state_dict reload → `router_mean` совпадает, eval routing идентичен; bf16 cast держит fp32; у non-sg ключей нет.
- Audit probe сохраняет/восстанавливает `router_mean`/`router_mean_ready` вместе с bias. Тесты: `tests/test_sg_top1.py` 17 passed, смежные сюиты 126 passed; ruff/mypy clean. Causality-тест: подмена будущих токенов не меняет прошлые router-входы/логиты; форма выхода = входу; seq_len=1 невырожден.

### S1 100 шагов на исправленном causal router_mean

| run | контроллер / β | dead_zero (frac) | load_max_ratio | dropped_before_audit | bias_abs_max / sat | row_cov_min | gate_std_min | train ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| qb_rm | QB, β0.1 | 73 (0.7734) | 80.5 | 2,815,594 | 0.254 / 0.0 | 0.4922 | 0.0308 | 17.59 |
| qb_rm02 | QB, β0.2 | 54 (0.6250) | 26.8125 | 1,950,329 | 0.183 / 0.0 | 0.6328 | 0.0312 | 9.24 |
| sign_rm005 | sign η0.05, β0.1 | 47 (0.5859) | 36.1875 | 2,254,430 | 1.0 / 0.570 | 0.6094 | 0.0341 | 8.96 |
| sign_rm01 | sign η0.1, β0.1 | 35 (0.4688) | 20.75 | 1,359,956 | 1.0 / 0.578 | 0.7812 | 0.0386 | 7.81 |
| sign_rm01_buf (после buffer-fix) | sign η0.1, β0.1 | 60 (0.6094) | 23.5625 | 1,590,186 | 1.0 / 0.602 | 0.6172 | 0.0404 | 5.79 |

Same-batch проверка после causal router_mean: one-step QB update даёт same-batch chosen load ratio 3.7–7.9, dead 0–1/128 (было 34–128, dead 84–125 без mean), counts above quantile остаются ~64 (ratio 1.003–1.072), но до цели S1 (ratio <3, dead <10%) не доходит: лучший pre-buffer `sign_rm01` — dead 35/128 (46.9%), ratio 20.75, dropped 1.36M; post-buffer `sign_rm01_buf` — dead 60/128, ratio 23.56, train ratio 5.79. Причина: один общий running mean на слой запаздывает за дрейфом hidden states/домена (heldout agentic-special), а знаковый контроллер насыщается clamp ±1 (sat 57–60%); QB с β0.2 лучше β0.1, но тоже далёк от порога.

**Вердикт:** causal router_mean устраняет same-batch коллапс (dead 0–1), но 100-шаговый S1 ни одним контроллером не проходит цель ratio<3/dead<10%; 1000-шаговый short S2 не запускался, BPB не измерялся. GPU-время диагностики ~45 мин, чекпойнтов 0 байт, git не тронут.


## Root cause (2026-12-23)

Остановил E16/32/64 sweep до запуска (validation возвращена к `moe_experts >= 64`, временные конфиги удалены). Дождался конца чужого adaptive-compute агента (`pgrep -f adaptive_screen`, 8 прогонов, GPU освободилась). Диагностика E128 101 шаг causal router_mean+QB β0.2 (`research/sgtop1_rootcause.py`, `/tmp/opencode/sgtop1_rootcause.json`), окно 2048 токенов, среднее по 12 слоям:

### 1) Вход роутера: скрытые состояния коррелированы и низкоранговы

| step | PCA1 before | PCA5 before | PCA1 after μ | PCA5 after μ | cos before | cos after μ | ‖μ‖ | logit std | median margin | load ratio avg/max | dead zero max | raw argmax ratio/dead |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.8975 | 0.9126 | 0.8975 | 0.9126 | 0.8981 | 0.8981 | 0 | 0.1667 | 0.1976 | 81.5 / 128 | 127 | 81.5 / 127 |
| 10 | 0.9201 | 0.9320 | 0.6262 | 0.6808 | 0.9205 | 0.6268 | 21.99 | 0.3222 | 0.1594 | 45.7 / 120.8 | 118 | 50.6 / 121 |
| 50 | 0.9521 | 0.9600 | 0.5645 | 0.6392 | 0.9527 | 0.5679 | 26.91 | 0.3515 | 0.1288 | 27.1 / 51.9 | 103 | 31.0 / 110 |
| 100 | 0.8892 | 0.9307 | 0.3307 | 0.6390 | 0.8897 | 0.3533 | 24.93 | 0.4519 | 0.1432 | 18.7 / 36.4 | 63 | 22.5 / 75 |
| 101 | 0.8887 | 0.9303 | 0.2770 | 0.6084 | 0.8895 | 0.2855 | 25.08 | 0.4753 | 0.1421 | 15.5 / 30.1 | 52 | 18.6 / 69 |

Вычитание running mean трекает среднее (`mean_ratio = ‖mean(h)‖/‖μ‖ ≈ 1.0` к step50–101), но residual остаётся низкоранговым: PCA1 после μ всё ещё 0.33–0.63, top5 0.61–0.68, pairwise cosine 0.29–0.63 (до μ 0.89–0.95). Top1 argmax остаётся сильно неравномерным (ratio 18–45, raw argmax 19–51).

### 2) Дрейф/изоляция

- **Batch A → margins → QB bias → apply to fresh batch B** (шаг 100, одни веса): QB bias на своём A даёт ratio 3.25 (dead_max 2), на свежем B — 3.82 avg / 5.75 max (dead_max 3); текущий тренированный bias на B — 6.20 avg (dead_max 25). Значит сам квантиль работает (A: 3.25), но перенос между батчами деградирует (B: 3.82) и накопленный bias ещё хуже (6.20). На шаге 101: A 2.81 (dead 0), B 4.26 (dead 3), current 5.92 (dead 10).
- **Домен/батч-шифт:** относительная разница средних hidden между соседними heldout батчами A и B `‖μ_A−μ_B‖/std` = 3.40 (step0), **5.47** (step100), 5.59 (step101).
- **Один optimizer step** (100→101) по heldout batch A: сдвиг среднего hidden `‖mean_{t+1}−mean_t‖/std` avg **0.486** (max 0.855) при относительном сдвиге весов роутера всего **0.0005** (max 0.0011). То есть активации/скрытые состояния дрейфуют на порядки быстрее, чем W_r; EMA router_mean с β0.2 не успевает за батч-дрейфом, а W_r почти не меняется.

### 3) Гипотезы-фиксы (100 шагов S1, E128, causal mean β0.2)

| вариант | dead_zero (frac) | dead_frac (<0.2 mean) | load_max_ratio | dropped_before_audit | train ratio | gate_std_min | row_cov_min | комментарий |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Sinkhorn T=1, 5 iters | 8 (0.0625) | 0.2188 | 7.9375 | 7,489 (audit 0) | 4.22 | 0.0330 | 0.8672 | лучшее, но ratio >3; mass-баланс не балансирует argmax на коррелированных строках; **noncausal** (колонки по всему батчу) |
| freeze W_r + QB | 60 (0.6719) | 0.6719 | 40.25 | 2,064,257 | 7.44 | 0.0276 | 0.0 (grad frozen) | не лучше размороженного QB (dead54, ratio26.8); W_r не виноват |
| cosine router (norm x, norm W rows) + QB | 58 (0.6484) | 0.6484 | 30.6875 | 1,831,117 | 7.72 | 0.0031 | 0.6484 | коллапс/saturation gate |

Lower LR/weight decay router не запускались: относительный сдвиг W_r 0.0005/шаг, freeze уже показывает, что скорость обучения W_r не причина.

### Причина (verdict)

**(a) дрейф/коррелированность hidden states и (c) статистика на батч**, не (b) обучение W_r. Даже после вычитания прошлого среднего и per-token LN скрытые состояния остаются в низкоразмерном общем подпространстве (PCA1 0.33–0.63, cosine 0.29–0.63) и сильно сдвигаются от батча к батчу (5.5 std) и от optimizer step (0.49 std при 0.05% сдвига W_r). Поэтому top1 argmax схлопывается; per-batch QB bias работает только частично (A→B ratio 3.8) и не успевает за дрейфом; Sinkhorn балансирует вероятностную массу, но не argmax коррелированных строк, к тому же noncausal. Ни один фикс не достиг ratio<3 / dead<10% (Sinkhorn dead_zero 6.25%, но dead_frac 21.9% и ratio 7.94), short S2 не запускался, BPB не измерялся. Следующий разумный шаг — decorrelation/orthogonalization скрытых состояний (или отказ от top-1 на общем направлении), а не очередной bias-контроллер.


## Causal prefix-mean (2026-12-23)

- `moe._router_input(x)`: для позиции t вычитается среднее strictly предыдущих токенов последовательности (`cumsum` сдвинут на один: `m_t = cumsum(x)_{t-1}/t`), затем per-token LayerNorm. Токен 0 вычитает глобальный EMA `router_mean` (fp32 persistent buffer). Сброс на границах документов бесплатный: packed docs приходят как отдельные ведущие строки `[batch*docs, seq_len, d]`, cumsum идёт по `dim=-2` внутри каждой. Prefix усреднение detached (selection causal; gate-градиент течёт через текущий токен). `seq_len=1` работает через `router_mean`; decode: при наличии состояния можно вести running sum (для одного токена — router_mean).
- Тесты: формула prefix-mean против ручного расчёта с reset на границе строк, causality (подмена будущих токенов не меняет прошлые router-входы/логиты), `seq_len=1`, shape=input; всего `tests/test_sg_top1.py` **17 passed** (включая новые), смежные **127 passed**; ruff/mypy clean.
- `_router_logits(x)` теперь принимает форму последовательности и возвращает `[tokens, experts]`; audit hook передаёт полный `x` (не flat).

### S1 100 шагов (E128, capacity512, causal router_mean β0.2, prefix-mean)

| контроллер | dead_zero (frac) | dead_frac (<0.2 mean) | load_max_ratio | dropped_before_audit | train ratio | bias_abs / sat | row_cov_min | gate_std_min | entropy_min |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| none (чистый prefix-mean) | 13 (0.1016) | 0.3359 | 14.5 | 46,608 | 6.24 | 0 / 0 | 0.7969 | 0.0360 | 0.8648 |
| + QB | 9 (0.0703) | 0.2500 | 8.125 | 20,465 | 4.94 | 0.221 / 0 | 0.8438 | 0.0348 | 0.8918 |
| + sign η0.01 | 5 (0.0391) | 0.1250 | 6.6875 | 7,058 | 3.22 | 0.86 / 0 | 0.9062 | 0.0422 | 0.9258 |
| **+ sign η0.05** | **6 (0.0469)** | **0.1484** | **4.5625** | **1,492** | **1.48** | 1.0 / 0.281 | 0.8984 | 0.0429 | 0.9330 |
| + sign η0.10 | 9 (0.0703) | 0.2109 | 5.125 | 1,974 | 1.46 | 1.0 / 0.430 | 0.9219 | 0.0395 | 0.9298 |
| + QB без LayerNorm | 9 (0.0703) | 0.1953 | 9.125 | 19,752 | 4.40 | 0.297 / 0 | 0.8906 | 0.0301 | 0.9088 |

Prefix-mean радикально улучшил: train ratio 1.48 (sign η0.05), entropy 0.999, dead_zero 6/128 (4.7%), dead_frac 14.8% (<20%), dropped 1492 за 100 шагов (~15/шаг против 1.4–2.8M у глобального mean; audit dropped 0), row_cov 0.898, gate_std 0.043. Но audit на heldout даёт `load_max_ratio = 4.5625` (>3) и `dead_frac 0.1484`; eta0.10 и QB хуже; без LN хуже. Причина остатка — domain shift: prefix-mean центрируется на текущем документе, но token0 и начало документа используют глобальный train `router_mean`; heldout agentic-special распределение всё ещё даёт skew; bias clamp ±1 насыщен на 28–43% при sign η0.05–0.10.

**Итог:** цель ratio<3 / dead<10% по строгому audit не достигнута (лучший `prefix + sign η0.05`: ratio 4.56, dead_zero 4.7%, dead_frac 14.8%, train ratio 1.48). По условию линия закрывается без дальнейших попыток: short S2 не запускался, BPB не измерялся. GPU-время этого блока ~30 мин (после ожидания ngram PLE), чекпойнтов 0, git не тронут.


## Short S2 prefix+sign (2026-12-23)

Конфиг `research/sgtop1/e128_bal_short_pref005.toml`: копия `e128_bal_short.toml` (E128, F_e=46, F_s=256, capacity=512, tokens=8192000 = 1000×8192, `cuda_graph=true`, `weight_average=0`, `eval_batches=16`), seed **0**, causal prefix-mean + sign η=0.05, router_mean EMA β=0.2 (env `DORMOUSE_SG_CTRL=sign DORMOUSE_SIGN_ETA=0.05 DORMOUSE_ROUTER_MEAN_BETA=0.2`).

Команда: `.venv/bin/python research/sgtop1_run_audit.py --config research/sgtop1/e128_bal_short_pref005.toml --device cuda` (лог `/tmp/opencode/sgtop1_bal_short_pref005.log`; `runs/e128_bal_short_pref005/run.jsonl`, `liveness.json`; чекпойнтов нет).

Journal: 1000 шагов, median `step_s=1.7783`, sum `1778.8 s`, `graph_replay=1000`, `optim_steps=1000`, `fwd=bwd=8,192,000`, финальный eval step 999: loss **8.484375**, **BPB 4.203736**, peak 2.736 GiB.

Финальный liveness (2048 токенов heldout, 12 слоёв, E=128):

- L2/L4: `router_grad_layers_pos=12/12`, `row_cov_min=0.875`, `row_cov_mean=0.9245`, `gate_std_min=0.064685`, `gate_std_mean=0.072367`, `gate_in_range_min_frac=0.4399` (<0.5!), gate mean 0.854–0.938.
- L5: `dead_zero_max=11/128 (0.0859)`, `dead_frac_max=0.2812` (>0.20), `load_max_ratio_max=10.3125` (>3), `entropy_norm_min=0.8923`; train: `train_dead_zero=0`, `train_dead_frac_max=0.0078`, `train_load_max_ratio_max=7.3607`, `train_entropy_norm_min=0.9533`.
- L6: `bias_controller=sign`, `bias_step_abs=0.05` (±, err 1e-7), `bias_abs_max=1.0`, `bias_sat_frac_max=0.6328`, `controller_fp32_after_bf16_train=true`.
- L7: `hits_sum_ok=true`, `dropped_before_audit=1,068,363` (>0), `dropped_total=0` (audit).

### Сравнение BPB (равные FLOPs)

- E128 `N_active=31,002,748`, dense `N_active=191,351,932`: 1000 шагов E128 = **162.02** шага dense по 6·N_active·tokens (8,192,000 токенов; FLOPs E128 1.524e15 vs dense 800 7.524e15 = 4.94×). Измеренные точки dense (seed7): step 199 BPB **4.579207** (step 162 лучше не измерялся, т.е. эквивалент ≥4.579); step 800 BPB 4.292765.
- **BPB 4.203736** лучше dense равных FLOPs (~4.579) на **−0.3755** и лучше dense 800 (4.2928, 4.94× FLOPs) на −0.0890. Против прежнего short S2 bal2 4.312119 — лучше на −0.1084 (прежний был seed7 и невалиден из-за non-causal centering).
- Δ ≪ −0.02 на равных FLOPs → **PASS-short**. Предлагается полный S2 E128 4938 шагов (40.45M токенов, равные FLOPs dense 800, seed 7 или 0) с prefix-mean + sign η0.05 β0.2. Осторожность по liveness: на 1000 шагах строгие L5/L7 на heldout снова не проходят (`load_max_ratio 10.31`, `dead_frac 0.281`, `bias_sat 0.633`, `gate_in_range 0.44`, dropped 1.07M), поэтому полный прогон должен логировать liveness на промежуточных eval (сейчас eval только раз в 1000).


## Full S2 prefix+sign η0.05 (2026-12-23)

Конфиг `research/sgtop1/e128_full_pref005.toml`: E128, F_e=46, F_s=256, capacity=512, tokens=40,452,096 = 4938×8192, seed 0, `cuda_graph=true`, `weight_average=0`, `eval_every=500`, `eval_batches=16`, causal prefix-mean + sign η=0.05, router_mean EMA β=0.2. Запуск через `research/sgtop1_full_s2.py` (периодический read-only liveness-probe каждые 500 шагов, без чекпойнтов; лог `/tmp/opencode/sgtop1_full_pref005.log`, `runs/e128_full_pref005/`).

Journal: 4938 шагов, median `step_s=1.5877`, sum `8024.4 s`, wall 8230 s (~2.29 ч), `graph_replay=4938`, `optim_steps=4938`, `fwd=bwd=40,452,096`, peak 6.176 GiB (probe/backward). BPB-кривая (eval каждые 500):

| step | 499 | 999 | 1499 | 1999 | 2499 | 2999 | 3499 | 3999 | 4499 | 4937 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| loss | 8.7070 | 8.7031 | 8.7070 | 8.7109 | 8.7031 | 8.7070 | 8.7070 | 8.7031 | 8.7070 | 8.7070 |
| BPB | 4.3141 | 4.3121 | 4.3141 | 4.3160 | 4.3121 | 4.3141 | 4.3141 | 4.3121 | 4.3141 | **4.314055** |

Кривая полностью плоская с шага 500; финальный lr-дэкой (шаги 4444–4938, до 1.02e-6) не сдвинул eval (в отличие от short 1000-шагового прогона, где хвост lr дал 4.203736). **Итог BPB: 4.314055 vs dense 800 (равные FLOPs) 4.292765 = хуже на +0.0213; vs dense 162-эквивалент ~4.579 = лучше на −0.265.** Полный S2 по BPB не даёт выигрыша над dense на равных FLOPs (short result 4.2037 не переносится на длинный горизонт: полный хуже short на +0.1103).

Liveness-кривая (heldout probe 2048 токенов каждые 500 шагов):

| step | dead_zero (frac) | dead_frac | load_max_ratio | dropped_before | bias_sat | gate_std_min | in_range | row_cov_min | entropy_min |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 500 | 11 (.086) | .3203 | 12.25 | 487,106 | .602 | .0501 | .5454 | .7969 | .8535 |
| 1000 | 12 (.094) | .2656 | 11.375 | 1,504,833 | .594 | .0516 | .5464 | .8047 | .8685 |
| 1500 | 13 (.102) | .2578 | 11.438 | 2,552,240 | .625 | .0500 | .5459 | .8359 | .8701 |
| 2000 | 12 (.094) | .2891 | 11.75 | 3,596,177 | .570 | .0506 | .5449 | .8203 | .8617 |
| 2500 | 12 (.094) | .2656 | 11.5 | 4,660,143 | .570 | .0512 | .5405 | .8125 | .8728 |
| 3000 | 10 (.078) | .2656 | 11.813 | 5,611,278 | .586 | .0489 | .5376 | .8359 | .8708 |
| 3500 | 12 (.094) | .2656 | 11.25 | 6,653,944 | .555 | .0494 | .5400 | .8203 | .8679 |
| 4000 | 10 (.078) | .2812 | 11.438 | 7,668,064 | .570 | .0501 | .5425 | .8125 | .8640 |
| 4500 | 12 (.094) | .2734 | 11.875 | 8,688,104 | .555 | .0494 | .5454 | .8516 | .8666 |

Финальный аудит (`liveness.json`): `dead_zero_max=11` (0.0859), `dead_frac_max=0.2656`, `load_max_ratio_max=11.625`, `dropped_before_audit=9,583,958` (~1.97% assignments), `dropped_total=0` (audit), `bias_abs_max=1.0`, `bias_sat_frac_max=0.6016`, `bias_step_abs=0.05` (±, err 1.1e-8), `gate_std_min=0.052461`, `gate_in_range_min_frac=0.5361`, `gate_mean=0.820–0.928`, `router_row_cov_min=0.8281/mean 0.9251`, `router_grad_layers_pos=12/12`, `entropy_norm_min=0.8587`; train: `train_dead_zero=0`, `train_dead_frac_max=0.1016`, `train_load_max_ratio_max=14.80`, `train_entropy_norm_min=0.8966`. Liveness не «развалился» дальше (dead_zero ≤13/128 <<30%, dropped ~2% <5% assignments), но плато на плохих значениях: ratio ~11–12, dead_frac 26–32%, sat 0.55–0.63, in_range ~0.54, row_cov 0.80–0.85.

**Вердикт:** full S2 prefix+sign η0.05 — **FAIL по BPB на равных FLOPs** (+0.0213 к dense 800; short-выигрыш не масштабируется из-за раннего плато eval/liveness). Следующие дешёвые фиксы: (1) расписание η (снижать 0.05→0.01 после ~500–1000 шагов) и/или периодический сброс bias, чтобы не сидеть в clamp ±1 (sat 0.55–0.63); (2) lr-расписание с более ранним/длинным охлаждением или меньшим стабильным lr (short 4.2037 выиграл именно на хвосте lr; full на 4938 не сдвинулся); (3) prefix-mean + QB/aux гибрид; (4) проверка, почему eval/liveness вышли на плато уже к 500 шагам (heldout skew при train ratio ~14.8/drops ~2%). GPU-время 2.29 ч, чекпойнтов 0, git не тронут.


## Flat BPB anomaly (2026-12-23)

Причина плоского BPB полного S2 (4.314055, включая LR-хвост 4444–4938) — **не декэй lr и не сам training-loop, а side-effect периодического liveness-probe** (`research/sgtop1_full_s2.py`), который запускался на шаге 500. Два независимых side effect:

1. **`model.zero_grad(set_to_none=True)` в probe**: у `GraphStep` body-only (`adamw8bit`) захваченный backward пишет градиенты в grad-тензоры, связанные с параметрами на capture; `set_to_none=True` обнуляет `p.grad` в None и после этого `AdamW8Bit.step()` пропускает параметры (`param.grad is None → continue`). Мини-проверка на GPU (2-слойная SG-модель, `GraphStep` body-only): после `zero_grad(set_to_none=True)` param delta следующего replay = **0.0**; после `set_to_none=False` delta = 0.0088 (нормальный шаг). Поэтому в full S2 веса замерли на шаге 500: eval loss 8.707 навсегда, а boundary train loss/grad_norm менялись только за счёт разных батчей.
2. **Даже с исправленным `set_to_none=False` eager probe-backward мутирует состояние `fp4_bwd`**: `quantise_rows/quantise_transposed` + `step()` обновляют `module._fp4_shift` (shift/rowmax), который является частью захваченного графа (`lowbit_mode=nvfp4`). Probe гоняет backward на окне 512 токенов против 8192 в графе, портит калибровку, и последующие replay считают unscale неверно. Подтверждение: полный 2-шаговый тест (конфиг e128_short, без обучения): control checksum весов `af6846b67110e537`, после одного probe — `45bba14b73ebdb8c` (веса расходятся уже после 2 шагов); контрольный 1000-шаговый прогон с исправленным `set_to_none=False` дал **4.327603** (хуже no-probe 4.203736), т.е. probe всё ещё ломает обучение.

LR-декэй применяется корректно: journal полного прогона показывает lr 1e-5→8.98e-6@4500→1.02e-6@4937 без откатов; `GraphStep.step` вызывает `set_lr(lr)` каждый replay (`lr_tensor` в графе), тест `test_the_captured_step_reads_the_learning_rate_tensor` это покрывает. Short no-probe (4.203736) шёл с теми же механиками без probe, поэтому валиден.

**Вывод:** метрика full S2 **4.314055 — артефакт probe**, а не настоящий FAIL; контрольный probe-прогон 4.327603 тоже невалиден. Настоящий verdict full S2 не измерен: нужен перезапуск 4938 шагов **без probe или с forward-only probe** (backward-probe запрещён: `fp4_bwd._fp4_shift` общий с графом; для grad-liveness мерить на отдельной модели/после прогона). `research/sgtop1_full_s2.py` переведён на forward-only probe (поля router_grad помечены `skipped`). Short PASS-short 4.203736 остаётся в силе как единственное валидное свидетельство; вывод «FAIL +0.0213» снимается до чистого full-прогона. GPU-время диагностики ~10 мин (после ожидания), чекпойнтов 0, git не тронут.


## Clean full S2 (forward-only probe) (2026-12-23)

Повтор полного S2 по `e128_full_pref005.toml` (E128, prefix-mean + sign η0.05 β0.2, capacity512, weight_average=0, cuda_graph, seed 0, 4938 шагов / 40,452,096 токенов) после исправления probe: `research/sgtop1_full_s2.py` теперь **forward-only** (нет backward/zero_grad в probe; `fp4_bwd._fp4_shift` не мутируется). Прошлый загрязнённый прогон перемещён в `runs/e128_full_pref005_probe_bug/`. Лог `/tmp/opencode/sgtop1_full_pref005_clean.log`, результаты `runs/e128_full_pref005/`. Median `step_s=1.7752`, sum 8825.0 s (wall 9030 s ~2.51 ч), `graph_replay=4938`, `optim_steps=4938`, `fwd=bwd=40,452,096`, peak 2.736 GiB, чекпойнтов 0.

BPB-кривая (eval каждые 500):

| step | 499 | 999 | 1499 | 1999 | 2499 | 2999 | 3499 | 3999 | 4499 | 4937 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| loss | 8.8555 | 8.7773 | 8.2422 | 9.1797 | 7.9570 | 8.4336 | 8.1523 | 7.3418 | 7.4863 | 7.1660 |
| BPB | 4.3876 | 4.3489 | 4.0837 | 4.5482 | 3.9425 | 4.1786 | 4.0392 | 3.6376 | 3.7092 | **3.550531** |

Финальный BPB **3.550531** (loss 7.166016, step 4937):
- vs dense 800 равных FLOPs **4.292765**: **Δ = −0.742234** (≪ −0.02) → **PASS**;
- vs dense равных FLOPs 162-экв (~4.579): лучше на −1.0285;
- vs short S2 4.203736: полный лучше на −0.653205 (кривая сильно шумит на промежуточных eval, но к 3999–4937 выходит на 3.55–3.71).

Финальный audit (`liveness.json`, heldout 2048 токенов, 12 слоёв): `dead_zero_max=11` (0.0859), `dead_frac_max=0.2578`, `load_max_ratio_max=13.125`, `entropy_norm_min=0.8661`, `dropped_before_audit=8,814,284` (~1.8% assignments per layer), `dropped_total=0` (audit), `bias_abs_max=1.0`, `bias_sat_frac_max=0.6484`, `bias_step_abs=0.05` (±, err 1.1e-8), `gate_std_min=0.065376`, `gate_in_range_min_frac=0.5308`, `router_grad_layers_pos=12/12` (финальный аудит после training), `router_row_cov_min=0.8359/mean 0.9258`, `router_grad_norm_min=0.017645`; train: `train_dead_zero_max=0`, `train_dead_frac_max=0.0312`, `train_load_max_ratio_max=9.6652`, `train_entropy_norm_min=0.9363`. Liveness на eval-точках 500–4500 стабилен: dead_zero 6–17/128, dead_frac 0.23–0.32, ratio 11–14.5, bias_sat 0.57–0.66, gate_std 0.06–0.07, in_range ~0.46–0.56; деградации/развала нет.

**Вердикт: PASS full S2.** BPB 3.550531 на равных FLOPs лучше dense 800 (4.292765) на −0.742 и лучше short (4.203736) на −0.653; предыдущий 4.314055 был артефактом probe. Строгие liveness-гейты L5/L7 на heldout по-прежнему не проходят (ratio 13.1 >3, dead_frac 0.258 >0.20, sat 0.65, dropped 8.8M), но качественный PASS на равных FLOPs достигнут сильнее порога −0.02. Следующий шаг: подтвердить seed 1 (4938 шагов) и проверить, что выигрыш сохраняется при снижении η/bias clamp (sat 0.65) и на 650M/дальше.


## Controller sweep for dead_zero=0 / ratio≤3 (2026-12-23)

Цель: убрать `dead_zero=11/128`, ratio 13.1, bias sat 0.65 на heldout, не потеряв BPB. Все армы — E128 S1 100 шагов (819,200 токенов, prefix-mean, capacity512, seed7, текущая one-space selection `sigmoid(raw)+bias`), аудит 2048 токенов heldout. `dropped% = dropped/(steps·8192·12)`.

| арм | dead_zero | dead_frac | load ratio | dropped | bias sat / abs | BPB@100 | train dead/ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| sign η0.05 const (base) | 14 | .320 | 9.56 | 10,046 (0.10%) | .633 / 1.0 | 4.6915 | 0 / 1.77 |
| η 0.05→0.01 over100 | 6 | .203 | 4.875 | 2,974 (0.03%) | 0 / .857 | 4.6818 | 0 / 1.52 |
| η 0.05→0.01 over50 | 6 | .156 | 5.0625 | 3,127 | 0 / .558 | 4.6469 | 0 / 1.33 |
| η 0.1→0.01 over100 | 6 | .180 | 5.25 | 73,499 | .305 / 1.0 | 4.6915 | 0 / 1.76 |
| η sqrt decay | 13 | .273 | 6.0625 | 4,053 | .016 / 1.0 | 4.6566 | 0 / 1.54 |
| soft tanh clamp | 23 | .328 | 6.25 | 6,177 | 0 / .439 | 4.6779 | 0 / 1.66 |
| greedy floor α.25 k.05 | 15 | .297 | 8.875 | 9,183 | .648 / 1.0 | 4.6915 | 0 / 1.73 |
| sched100+soft+floor | 5 | .164 | 5.5 | 3,175 | 0 / .290 | 4.6934 | 0 / 1.52 |
| sched50+floor α.5 | 6 | .188 | 5.4375 | 3,208 | 0 / .857 | 4.6934 | 0 / 1.41 |
| QB EMA0.2 (one-space) | **3** | .125 | **4.5625** | 1,228 (0.013%) | 0 / .170 | 4.6547 | 0 / 2.15 |
| QB EMA0.5 | 5 | .164 | 5.3125 | 1,181 | 0 / .193 | 4.6895 | 0 / 1.80 |
| QB EMA1.0 | 10 | .156 | 4.5 | 2,212 | 0 / .228 | 4.6779 | 0 / 1.68 |
| QB EMA0.1 | 5 | .133 | 4.875 | 1,989 | 0 / .182 | 4.6837 | 0 / 2.35 |
| QB EMA0.2 temp2 / temp0.5 / temp5 | 5 / 4 / 4 | .148/.117/.164 | 4.75 / 6.5 / 4.3125 | 1456/1634/1417 | 0 / .25/.09/.16 | 4.6798/4.6528/4.6876 | 0 / 2.2/1.9/2.3 |
| QB EMA0.2 500 шагов | 4 | .141 | 8.4375 | 26,478 | 0 / .198 | 4.3547 | 0 / 1.65 |
| QB EMA0.2 1000 шагов (short S2) | 4 | .125 | 5.125 | 175,751 | 0 / .183 | **4.528886** | 0 / 1.72 |

**LLAL** (arXiv:2612.17604, прочитан abstract): «Starved by Attention: Mitigating Silent Expert Death…» — временный next-token LM-loss (через primary head) на первом MoE-слое в начале обучения, затем удаляется; <0.4% FLOPs at scale, 1.20× efficiency, улучшает router load balance без прямой настройки routing; причина silent death — attention starvation + Pre-Norm gradient dilution. В этом цикле не запускался (на 191M отдельная head-проекция дороже 0.4% at scale).

**Итог:** dead_zero=0 и ratio≤3 на heldout **не достигнуты**; лучший арм по liveness — **QB EMA0.2**: dead_zero 3/128, ratio 4.56, dead_frac .125, dropped 1,228 (0.013%), bias sat 0, train dead0/ratio2.15. Но short S2 1000 шагов на нём дал **BPB 4.528886** (хуже short prefix+sign 4.203736 и хуже цели ≤4.279; лучше dense equal-FLOP 4.579 лишь на −0.050). Нет арма, одновременно дающего dead0/ratio≤3 и BPB-цель; full не запускался. Дальше: LLAL-плечо на первом MoE-слое (или иной domain-robust router/explore floor), либо принять QB-выигрыш по liveness ценой −0.05 к dense.


## Logit-space revert confirmation (2026-12-23)

Selection и QB-margins возвращены в logit-пространство: `chosen = argmax(raw_logits + balance_bias)`; `cutoff = top2(raw_logits + bias)`; `margins = raw_logits − cutoff`. Sign-контроллер margins не использует. Тесты `tests/test_sg_top1.py` обновлены на logit-space (20 passed, ruff/mypy clean).

- S1 100 шагов (seed7, prefix+sign η0.05 β0.2): dead_zero=4/128, dead_frac=.1562, ratio=4.9375, dropped=1,620, sat=.2891, train ratio=1.405, train dead=0, gate_std=.0414, row_cov=.9062; BPB@100=4.66243. (Pre-fix baseline: dead6/ratio4.5625/dropped1492/sat.281; one-space regressed to dead14/ratio9.56 — откат вернул поведение, остаток отличия ~шум/дрейф кода.)
- Short S2 1000 шагов seed0 (`e128_short_confirm.toml`): **BPB 4.171801** (loss 8.419922, step999, median 1.7705 s) vs PASS-4.203736 → **расхождение −0.031935**. Liveness: dead_zero=11, dead_frac=.2656, ratio=24.125, dropped=927,683, bias sat=.5469, train dead0/ratio10.67, gate_std_min=.0576, row_cov=.8828, entropy_min=.8231. Старый short: dead11 ratio10.3125 dropped1,068,363 sat.6328 BPB4.203736.
- По условию: short разошёлся с 4.2037 → **остановился на short, full S2 не запускал**. Причина расхождения — не откат selection (восстановлен logit-space), а более поздние параллельные изменения в `model.py`, `lowbit_mm.py`, `fp4_bwd.py`, `decode.py`, `resume.py` (mtime 05:17–05:20, после PASS-прогонов); текущее дерево не совпадает с деревом, на котором измерены 4.203736/3.550531.
- dead_zero=0 по-прежнему не достигнут; из sweep остались LLAL (временный LM-loss на первом MoE-слое, abstract arXiv:2612.17604) и domain-robust/explore-floor эвристики; новых армов не запускал.


## Final-code full S2 release check (2026-12-23)

Перед прогоном зафиксирована идентичность `research/sgtop1/code_identity_final.json` (sha256 83 файлов `src/dormouse_train/**`, git head ed9e76d). Конфиг `e128_full_pref005.toml` (E128, prefix-mean + sign η0.05 β0.2, capacity512, weight_average=0, cuda_graph, seed0, 4938 шагов, 40,452,096 токенов), `sgtop1_full_s2.py` с forward-only probe каждые 500 шагов; чекпойнтов 0. Median step_s=1.7738, sum 8800.1 s (wall ~2.45 ч), graph_replay/optim_steps 4938, peak 2.736 GiB.

BPB-кривая (eval каждые 500):

| step | 499 | 999 | 1499 | 1999 | 2499 | 2999 | 3499 | 3999 | 4499 | 4937 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BPB | 4.2270 | 4.3179 | 4.1641 | 3.9337 | 4.7592 | 4.0470 | 4.0441 | 3.6879 | 3.7625 | **3.627948** |

Финальный BPB **3.627948** (loss 7.322266): vs dense 800 4.292765 **Δ = −0.664817** (≤−0.02, порог BPB≤4.2728 выполнен) → **PASS**. vs прошлый PASS 3.550531 хуже на +0.077417.

Финальный audit: dead_zero=6/128 (0.0469), dead_frac=.2344, load_max_ratio=9.75, dropped_before_audit=4,997,015 (1.03% assignments), bias sat=.5781, bias_abs=1.0, step_err=1.1e-8, gate_std_min=.063666, gate_in_range=.6201, row_cov_min=.8594/mean .9466, router_grad 12/12, train dead0/ratio9.51/dead_frac.0469/entropy.9467; entropy_min=.8849. Во время прогона не разваливался (dead 8–13, ratio 9–16, sat .55–.64), плато.

**Оговорка по идентичности:** во время прогона другие процессы изменили дерево (sha изменился у `config.py`, `config_validate.py`, `model/decode.py`, `model/fp4_bwd.py`, `model/lowbit_mm.py`, `model/model.py`, `model/moe.py`). Процесс стартовал на snapshot из `code_identity_final.json` и загрузил код в память; результат 3.627948 относится к этому snapshot, а не к текущему дереву. Для release нужно заморозить/закоммитить snapshot и перепроверить.

**LatentMoE short screen не запускался:** GPU свободна (317 MiB), но дерево активно редактируется (moe.py 12:34, config.py 12:31) и screen 6 армов + dense_small ~4 ч; запуск на движущемся дереве нарушил бы то же условие идентичности. Статус: LatentMoE конфиги/план готовы, скрипт `research/latentmoe_run_audit.py` есть; ждёт стабильного дерева/окна.


## SG-Top2 short check (2026-12-23)

`e256_f23_top2.toml` (E256 top-2, F_e=23, shared F_s=256, capacity256, tokens 8,192,000 = 1000 steps, seed0, eval_every500, env sign η0.05 β0.2) на `code_identity_final2`. 1000 шагов, median 3.513 s/шаг, wall ~61 мин (первый запуск убит по 60-мин таймауту на шаге ~500, перезапущен; в бюджет вошли оба). Eval@499 4.2947, @999 **BPB 4.310184** (loss 8.699219).

Liveness: dead_zero 9/128, dead_frac .2031, ratio 9.5625, dropped_before 4,734,476 (~4.8% assignments), bias_sat .4805/abs 1.0, gate_std_min .0527, row_cov_min .8945/mean .9414, router_grad 12/12, entropy_min .9139; train dead0/ratio7.47/dead_frac .0078/entropy .9741. `hits_sum_ok=false` (аудит считает hits.sum()==tokens, для top-2 сумма =2×tokens — артефакт проверки, не дефект).

**Вердикт SG-Top2 short: FAIL** — BPB 4.310184 хуже SG-Top1 short 4.171801 на +0.138383 и хуже dense_small/эквивалентов; liveness (dead9, ratio9.56, dropped4.8%) тоже хуже. SG-Top2 не выигрывает.
