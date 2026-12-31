# EXP-ADAPTIVE-RESULT: per-token halting / early-exit screen

Дата 2026-12-22. GPU: 1 карта (16.3 GiB), прогоны после освобождения GPU от
SG-Top1 smoke (старт 23:17:49, конец 23:58:22). Все армы seed 0 и halt p=0.01
seed 1, 4000 шагов, batch 32, bf16, eval-contract-heldout 601,600 токенов.
Чекпоинты не писались, только JSON. Команды и план: `EXP-ADAPTIVE-SCREEN-PLAN.md`.

## Числа

| arm | seed | BPB | eval mean depth | flop_ratio | speedup | ΔBPB vs dense (same seed) | train_s |
|---|---:|---:|---:|---:|---:|---:|---:|
| dense 8L | 0 | 1.7056 | 8.00 | 1.000 | 0% | 0 | 289.2 |
| dense 8L | 1 | 1.7178 | 8.00 | 1.000 | 0% | 0 | 300.6 |
| dense 6L | 0 | 1.7116 | 6.00 | 1.000 | 25% | +0.0060 vs dense8 s0 | 219.5 |
| halt λ=0.01 | 0 | 1.6999 | 5.99 | 0.7484 | 25.2% | -0.0057 | 332.2 |
| halt λ=0.01 | 1 | 1.6836 | 7.45 | 0.9308 | 6.9% | -0.0342 | 325.0 |
| halt λ=0.02 | 0 | 1.7060 | 4.99 | 0.6236 | 37.6% | +0.0004 | 313.4 |
| halt λ=0.05 | 0 | 1.7325 | 3.94 | 0.4920 | 50.8% | +0.0269 | 318.7 |
| shared λ=0.02 | 0 | 1.8284 | 2.97 | 0.3707 | 62.9% | +0.1228 | 299.3 |

Dense 8L среднее по двум seed: 1.7117 (act_screen swiglu mean 1.7116,
воспроизведено). Разброс dense между seed 0 и 1: 0.0122 BPB.

Halt λ=0.01 среднее по seed 0/1: BPB 1.6917, mean depth 6.72,
flop_ratio 0.840, ΔBPB vs dense mean -0.0200 (ровно на границе -0.02).
Shared: параметров 4,474,887 против 33,834,496 у dense, качество хуже на
+0.117 BPB при mean depth 2.97.

## Гейт

Gate 1: BPB <= dense_equalFLOPs - 0.02 (dense 6L = 1.7116, dense 8L mean =
1.7117; кривая dense по глубине плоская: 6L 1.7116, 8L mean 1.7117).
- halt λ=0.01 s0 (depth 5.99, ~dense 6L): 1.6999 > 1.6916, Δ = -0.0117.
  FAIL (не хватает 0.0083).
- halt λ=0.01 s1 (depth 7.45): 1.6836 <= 1.6916, Δ = -0.028 vs dense curve.
  PASS, но это depth 7.45, а не 5-6, и speedup всего 6.9%.
- halt λ=0.01 mean (depth 6.72): 1.6917 vs порог 1.6916, FAIL на 0.0001.
- halt λ=0.02 s0 (depth 4.99): против dense 6L (более дорогой, 6 слоёв)
  Δ = -0.0056; против экстраполяции dense 5L (~1.717) Δ ~ -0.011. FAIL.
- halt λ=0.05, shared: FAIL.

Gate 2: flop_ratio <= 0.75 (speedup >= 25%) и ΔBPB vs dense8 <= +0.005.
- halt λ=0.01 s0: flop_ratio 0.7484 <= 0.75, Δ -0.0057 <= +0.005. PASS
  (по скорости на границе, 25.2%).
- halt λ=0.01 s1: flop_ratio 0.9308 > 0.75. FAIL (глубина уплыла).
- halt λ=0.02 s0: flop_ratio 0.6236 <= 0.75, Δ +0.0004 <= +0.005. PASS
  (чисто, 37.6% меньше FLOPs при том же BPB).
- halt λ=0.05 s0: Δ +0.0269 > +0.005. FAIL.
- shared λ=0.02 s0: Δ +0.1228 > +0.005. FAIL.

## Verdict

**Условный PASS по gate 2, main hypothesis (equal-FLOPs -0.02 на depth 5-6)
не подтверждена.**

Что реально видно:
1. Per-token halting работает как механизм: halt λ=0.02 s0 даёт 37.6%
   меньше эффективных FLOPs (mean depth 4.99/8) при ΔBPB +0.0004, а halt
   λ=0.01 s0 даёт 25.2% меньше FLOPs при ΔBPB -0.0057. Gate 2 на seed 0
   пройден обоими.
2. Seed-нестабильность: у halt λ=0.01 seed 1 mean depth 7.45 вместо 5.99,
   BPB лучше на 0.034, но speedup падает до 6.9%. Halting-порог eval
   (`cumsum(p) >= 1-eps`) и λ=0.01 дают разную глубину от seed; λ=0.02
   проверен только на seed 0.
3. Сильный gate 1 (BPB <= dense_equalFLOPs - 0.02 при depth 5-6) на seed 0
   не достигнут: лучший Δ против dense 6L -0.0117 (λ=0.01), у λ=0.02 -0.0056.
   Проходит только λ=0.01 seed 1 за счёт глубины 7.45 (Δ -0.028).
4. Shared (1 блок x 8 шагов, 4.47M параметров) провалился: 1.8284 BPB при
   depth 2.97, хуже dense на 0.117 BPB. Weight-tied recurrent depth в этой
   конфигурации мёртв, отдельно от halting.
5. Оговорка eval: скрин выбирает логиты exit-слоя, но реально считает все
   слои; flop_ratio = mean_depth/8, это оценка выигрыша, не замеренное
   ускорение.

Следующий шаг: halt λ=0.02 seed 1 (проверить воспроизводимость 37.6%
speedup), при желании eps/λ сетка для стабилизации глубины и замер реального
skip-вычисления (маска вышедших токенов), а не только выбора логитов.

## Файлы

JSON в `research/`:
`EXP-ADAPT-dense-s0.json`, `EXP-ADAPT-dense-s1.json`,
`EXP-ADAPT-dense-L6-s0.json`, `EXP-ADAPT-halt-p001-s0.json`,
`EXP-ADAPT-halt-p001-s1.json`, `EXP-ADAPT-halt-p002-s0.json`,
`EXP-ADAPT-halt-p005-s0.json`, `EXP-ADAPT-shared-p002-s0.json`.

Логи прогонов: `/tmp/opencode/adaptive_EXP-ADAPT-*.log`,
оркестратор: `/tmp/opencode/adaptive_run_orchestrator.log`.
