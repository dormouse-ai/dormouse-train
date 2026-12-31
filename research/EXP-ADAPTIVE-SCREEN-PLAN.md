# EXP-ADAPTIVE-SCREEN-PLAN: per-token halting / early-exit screen

Дата 2026-12-22. Статус: код готов, CPU-selftest и smoke train/eval пройдены,
GPU-прогон не запускался (GPU занята SG-Top1 smoke). Диск: только JSON, без
чекпоинтов.

## Гипотеза

На байтовом LM (8L d512 8H ff2048 SwiGLU, 25.4M GELU-скелет + FFN, 33.84M
параметров) сложность токенов сильно разная. Если разрешить каждому токену
выходить на своём слое через ACT-голову, то при среднем глубине выхода 5-6
из 8 слоёв (экономия 25-38% FLOPs на токен) качество не должно ухудшаться,
а на равных FLOPs адаптивная модель должна побить dense. Это главный
непроверенный general-механизм; FFN-активации (EXP-ACT-SCREEN) и глубина
(dense L) уже мерились, per-token halting ещё нет.

## Армы (`--arm`)

- `dense`: обычные L слоёв SwiGLU (baseline). При 8L должен воспроизвести
  `EXP-ACT-swiglu.json`: 1.7144 BPB (seed 0) / 1.7087 (seed 1), среднее
  1.7116.
- `halt`: L слоёв + на каждом слое k=1..L-1 голова `h_k(x)` (Linear d->1,
  7x513=3591 параметров, +0.011% к dense: 33,838,087 против 33,834,496).
  Per-token распределение остановки:
  `sigma_k = sigmoid(h_k(x_k))`,
  `p_k = sigma_k * prod_{j<k}(1-sigma_j)` для k<L,
  `p_L = prod_{j<L}(1-sigma_j)` (остаток на последнем слое).
  Train loss: `sum_k p_k * CE_k + lambda * sum_k k * p_k`, где CE_k - CE
  логитов слоя k (общая голова `norm_f`+`head`) на target-позициях 128:384,
  lambda = `--ponder` из сетки {0.01, 0.02, 0.05}. Считаются все слои.
- `shared` (опционально): один блок SwiGLU повторяется T=L=8 раз
  (weight-tied recurrent depth) с обучаемым step embedding (std 0.02) и
  per-step головами halting, тот же ACT-loss. Параметров 4,474,887 против
  33,834,496 у dense (не param-matched, отдельная семья).

Eval для `halt`/`shared`: стандартный ACT-порог: токен выходит на первом
слое k, где `cumsum(p)_k >= 1 - eps` (`--eps`, по умолчанию 0.01), иначе на
последнем; логиты берутся со слоя выхода. В JSON пишутся
`eval_mean_depth`, `eval_flop_ratio = eval_mean_depth / L`, распределение
глубин не пишется (можно добавить при разборе).

## Гейт

Baseline dense 8L: BPB_db = 1.7116 (среднее s0/s1).

PASS, если выполнено хотя бы одно:
1. **Равные FLOPs:** adaptive с `eval_mean_depth` в [5,6] имеет
   `BPB <= BPB_dense_equalFLOPs - 0.02`, где `BPB_dense_equalFLOPs` - dense
   контроль с `--layers 6` (или 5, ближайшим к измеренной глубине).
2. **Скорость:** `eval_flop_ratio <= 0.75` (экономия >=25%) и
   `BPB_adaptive <= BPB_dense8 + 0.005`.

Шум seed по swiglu: 1.7144 vs 1.7087, разброс 0.0057 BPB. Порог 0.02 - это
~3.5 сигмы seed-шума, порог +0.005 - внутри шума, поэтому пограничный
результат по гейту 2 требует второго seed.

## Команды GPU-прогона (когда GPU освободится)

```bash
cd /home/sehaxe/dormouse2/wt-v3
.venv/bin/python research/adaptive_screen.py --arm dense --steps 4000 --batch 32 --seed 0 --log_every 200 --out research/EXP-ADAPTIVE-dense.json
.venv/bin/python research/adaptive_screen.py --arm dense --layers 6 --steps 4000 --batch 32 --seed 0 --log_every 200 --out research/EXP-ADAPTIVE-dense-L6.json
.venv/bin/python research/adaptive_screen.py --arm halt --ponder 0.01 --steps 4000 --batch 32 --seed 0 --log_every 200 --out research/EXP-ADAPTIVE-halt-l001.json
.venv/bin/python research/adaptive_screen.py --arm halt --ponder 0.02 --steps 4000 --batch 32 --seed 0 --log_every 200 --out research/EXP-ADAPTIVE-halt-l002.json
.venv/bin/python research/adaptive_screen.py --arm halt --ponder 0.05 --steps 4000 --batch 32 --seed 0 --log_every 200 --out research/EXP-ADAPTIVE-halt-l005.json
.venv/bin/python research/adaptive_screen.py --arm shared --ponder 0.02 --steps 4000 --batch 32 --seed 0 --log_every 200 --out research/EXP-ADAPTIVE-shared-l002.json
```

## Оценка GPU-ч

По `EXP-BLOCKDIFF-ar.json`: 4000 AR-шагов 8L = 261.5 s train + 1.6 s eval
= 0.073 GPU-ч; намеренный `--arm swiglu` в EXP-ACT занял 304 s train
(~0.085 GPU-ч), беру 0.075-0.085 GPU-ч на 8L-арм. Halt добавляет 7 малых
Linear и 8 промежуточных head-проекций на 256 позициях (<1% FLOPs,
~0.078-0.09 GPU-ч). Shared делает те же 8 шагов, но без 8 копий весов
(~0.075-0.085 GPU-ч).

- dense 8L: 0.075
- dense 6L контроль: 0.058
- halt x3 (lambda 0.01/0.02/0.05): 0.234
- shared x1 (lambda 0.02): 0.080

Итого ~0.45 GPU-ч (~27 мин) на seed 0, в вилке 0.3-0.5. Второй seed для
пограничного случая: +0.075 на halt-арм. Данные трейн 1.19 GB уже на диске,
пишется только JSON (~несколько КБ).

## Selftest (CPU, фактический вывод)

```bash
cd /home/sehaxe/dormouse2/wt-v3
.venv/bin/python research/adaptive_screen.py --selftest
selftest OK: halt_prob_sum_err=5.96e-08 halt_prob_np_err=5.96e-08 causal_leak=0.00e+00 exit_threshold_err=0.00e+00 grad_missing=0 lambda0_exp_depth=3.896/4 last_layer_frac=0.926 params dense/halt/shared=43808/43907/13123
```

Что проверено (малая конфигурация vocab=32/16, d=32, L=4, 4 головы, ff=64,
seq=63/64; число параметров в выводе - для selftest-конфига, не для 8L):
- формы `states` (L,B,T,D), `halts` (L-1,B,T), сумма `p` по слоям = 1,
  сверка с numpy-референсом, включая насыщенные ±20 логиты;
- causal-инвариант всех трёх армов: последние логиты, halt-логиты и
  выбранные exit-логиты не меняются при подмене токенов после позиции 40;
- порог выхода: при заданных sigma (0.8, 0.5, 0.5) и eps=0.06 выход ровно на
  слое 3 (zero-based 2), логиты совпадают с этим слоем;
- градиенты: все параметры halt и shared (включая halt heads и step emb)
  получают ненулевой град;
- lambda->0: backbone (4L) обучен на синтетическом правиле до CE_last=3.8e-4
  (CE по слоям 1.146 / 0.241 / 0.0096 / 0.00038), затем заморожен и обучены
  только halt heads с lambda=0: expected depth 3.896/4, доля выходов на
  последнем слое 0.926; при lambda=0 halting вырождается в dense (глубина
  стремится к L), остаток массы на ранних слоях - токены, где ранний слой
  не хуже последнего.

Smoke train/eval на CPU (d=32, L=2, 2 шага, batch 2): `halt` и `shared`
прошли, eval 601,600 токенов, JSON записан, `eval_mean_depth=2.0`,
`eval_flop_ratio=1.0`.

## Допущения

- **Eval exit и FLOPs.** Скрин не пропускает вычисления реально: на eval
  считаются все слои, но для каждого токена выбираются логиты его exit-слоя
  по порогу `cumsum(p) >= 1-eps`. `eval_flop_ratio = mean_depth/8` - оценка
  выигрыша сверху: в реальном transformer пропуск строк для вышедших токенов
  в attention/FFN даёт меньшее ускорение из-за нерегулярности и общей
  стоимости attention по всем позициям. Halt-головы и промежуточные LM-head
  (<1% FLOPs) в оценку не входят.
- **Train/test halting mismatch.** Train использует мягкое распределение
  `p_k` по всем слоям (стандартный ACT), eval - жёсткий порог. Возможен
  сдвиг eval-depth; поэтому глубина меряется и логируется.
- **Halt head input.** `h_k` применяется к residual state после слоя k без
  дополнительной нормализации (один Linear d->1, bias обучается). Начальный
  sigma ~0.5, поэтому стартовый expected depth ~2, обучение уводит halts
  к поздним слоям или к ранним выходам в зависимости от lambda и CE.
- **Shared.** Один уникальный блок, T=L=8 шагов, step embedding std 0.02;
  параметры не совпадают с dense (4,474,887 vs 33,834,496), это отдельная
  проверка рекуррентной глубины, не участник гейта равных FLOPs по параметрам.
- **Один seed.** Все прогоны seed 0; разброс seed на swiglu 0.0057 BPB
  учтён в гейте.
- **Данные/скелет.** Скопированы из `act_screen.py`: vocab 257 (MASK не
  встречается), WIN=384 (128 контекст + 256 цель), eval-contract-heldout
  601,600 токенов, AdamW lr 1.5e-3, warmup 100, cosine до 1.5e-4, wd 0.05,
  clip 1.0, bf16 autocast на CUDA. Dense-арм структурно совпадает с
  `EXP-ACT-swiglu.json`.
