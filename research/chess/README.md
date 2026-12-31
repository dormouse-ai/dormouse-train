# Chess evolution: Stockfish 19 + fastchess (CPU)

Дата: 2026-12-24. Всё в `train/research/chess/`; GPU/pretrain не тронуты, `src/` не менялся, git не коммитил.

## Собрано и проверено

- Stockfish 19: tag `sf_19`, commit `edb0d9db` (2026-09-05), `make -j 32 ARCH=x86-64-avx2 build` (24 s) в `vendor/Stockfish`; бинарь `bin/stockfish-sf19` (95 MiB). Сеть `nn-1a298aa575a0.nnue` (98.5 MB) скачана скриптом сборки и вшита: бинарь работает без внешнего файла.
- UCI: `id name Stockfish 19`; `go depth 10` → `bestmove f1g1` (40 ms); `bench` → 2,497,923 nodes, 1.188M nps изолированно (2.10 s). Лог: `results/stockfish_verify.txt`.
- fastchess alpha 1.8.3 (Disservin/fastchess, Linux x86-64 release): `bin/fastchess`.
- python-chess 1.11.2: `pydeps/`; книга `openings/random4ply_1000.epd` (случайные 4 ply, seed 20261225): `scripts/gen_openings.py`.
- Скрипты: `scripts/run_match.sh`, `scripts/sprt_calibrate.py`; сырые логи/PGN/JSON в `results/`.

## Калибровка self-play (SF19 vs SF19)

TC 2+0.02, 42 партии параллельно, 1 поток/партия, Hash 16 MB, книга 1000, seed 20261224.

- 1000 партий за 165 s = **21,818 партий/ч** (6.06 партий/с). Короткий прогон 200 партий: 44 s = 16.4k/ч (старт).
- W/D/L = 184/613/203 (ничьи 61.3% по W/D/L; penta-поле fastchess DrawRatio=59.0% не используем), Elo -6.6 ± 11.1 (0 в CI); PGN: медиана 6 s/партия, 138 ply.
- SPRT: `elo0=0, elo1=δ, alpha=beta=0.05`, границы ±2.944, `model=logistic`, `-report penta=false` (триномиальный MLE как в fastchess).
  `sprt_calibrate.py` воспроизводит LLR fastchess (сверено с живым логом `results/sprt_validate_200.log`: -0.07/-0.15/-0.42/-0.28/...).

Монте-Карло (1000 прогонов на строку, точный LLR, ничьи 61.3%, независимые партии; `results/sprt_calibration.json`):

| H1 | правда | принят H1 | принят H0 | медиана партий | среднее | p90 | часы (среднее) |
|---|---|---|---|---|---|---|---|
| +2 | 0 | 6.0% | 94.0% | 50,079 | 62,125 | 118,141 | 2.85 h |
| +2 | +2 | 94.5% | 5.5% | 49,646 | 61,340 | 118,341 | 2.81 h |
| +5 | 0 | 5.2% | 94.8% | 8,162 | 10,054 | 18,425 | 0.46 h |
| +5 | +5 | 95.4% | 4.6% | 7,726 | 9,777 | 18,202 | 0.45 h |
| +10 | 0 | 5.5% | 94.5% | 2,094 | 2,605 | 5,073 | 0.12 h |
| +10 | +10 | 95.5% | 4.5% | 2,167 | 2,625 | 4,877 | 0.12 h |

- Ложные срабатывания: номинал α=5%, факт 5.2–6.0% (SE ~0.7 п.п. на 1000 прогонов); живой null 200 игр: LLR -0.05, ложного H1 нет.
- +2 Elo дорого (~3 ч/решение); +5 ~0.5 ч; +10 ~7 мин (p90 14 мин). Массовые проверки — на [0,+10], финал — [0,+5] и 5+0.05.

## Чувствительность (заведомые модификации)

- Hash 16 (A) vs Hash 64 (B): `results/sprt_hash16_vs_64.log`; 2000 партий (cap), W/D/L 406/1188/406, Elo 0.00 ± 9.70, LLR -2.04 (граница -2.94 не достигнута, H1 не принят), 320 s.
- Positive control: Threads=2 (A) vs Threads=1 (B), concurrency 14 (3 потока/игру = 42): `results/sprt_threads2_vs_1.log`; 192 партии (SPRT остановился), W/D/L 65/109/18, Elo +86.8 ± 32.0, LLR +2.98 ≥ +2.94 → **H1 принят**, 90 s.
- Вывод: раннер видит заведомый плюс (Threads 2 vs 1: +87 Elo, H1 за 192 партии/90 s) и не выдумывает плюс там, где его нет (Hash 16 vs 64: 0.0 ± 9.7 Elo, LLR -2.04). Hash 16 vs 64 при 2+0.02 — плохой позитивный сенсор; для проверки чувствительности к малым Elo использовать Skill/MultiPV или пары параметров с известным знаком.

## План эволюции

База: `bin/stockfish-sf19`; любой кандидат — отдельный бинарь + запись в журнал; против базы, оба цвета, книга 1000, TC 2+0.02 (скрин) → 5+0.05 (подтверждение), SPRT logistic penta=false.

### (a) SPSA/ES по tune-параметрам (`Tune` + EGGROLL-возмущения)

- В SF19 есть `src/tune.h/.cpp` (`TUNE` добавляет UCI-опции и печатает параметры для Fishtest), но активных `TUNE(...)` в коде 0 и цели `make tune` нет: сначала обернуть 20–40 параметров (aspiration, futility/pruning margins, LMR, history, qsearch) в `TUNE(SetRange(...), ...)`, диапазоны ±10–20% от дефолта; сборка 24 s. Альтернатива без пересборки — выставить их UCI-опциями один раз.
- Внутренний цикл: SPSA (2 оценки/шаг, Rademacher Δ, шаг a/c с затуханием) или antithetic ES (λ=8–16, общие openings/seed = CRN, fitness — score на 400–1000 партиях, ~1–3 мин/кандидат). Для матричных блоков (piece-square/таблицы 64×N, срезы NNUE) — EGGROLL: низкоранговое возмущение `θ ± σ·U Vᵀ`, rank r=1..4, antithetic, rank-based отбор; для 20–40 скалярных параметров low-rank не экономит, там SPSA/ES проще.
- Гейт: `fastchess -sprt elo0=0 elo1=5..10` (таблица: [0,+10] ≈ 7 мин, [0,+5] ≈ 30 мин); принят только при LLR ≥ +2.94 на свежих seed/книге, затем 5+0.05.
- Цель: SF19 уже плотно тюнен; реалистично **+2…+8 Elo** на 2+0.02 после 20–50 кандидатов; бюджет **10–30 ч CPU**. Не ждать +50 без NNUE.

### (b) LLM-эволюция поисковых правил/кода

- Популяция 8–16 патчей (малые диффы в `search.cpp`, `movepick.cpp`, `evaluate.cpp`, `history.h`: pruning/extension/LMR/move-ordering); LLM генерирует идеи из окон кода + PGN ошибок; сборка в `bin/candidates/<hash>` (24 s); дедуп по diff hash; UCI-контракт и bench-инварианты не трогать.
- Оценка: stage-1 SPRT [0,+10] (≈7 мин/кандидат; 8–16 кандидатов/поколение ~1 ч), stage-2 [0,+5] и 5+0.05 на новых 1000 openings; accepted только H1; журнал `results/evolution_journal.jsonl` (id, diff, sha256, W/D/L, Elo±CI, LLR, решение, wall, seed).
- MAP-Elites архив по дескрипторам (средняя глубина/узлы, доля ничьих, длина партии, агрессия оценки, размер диффа): элита в каждой корзине, сохранять разнообразие, не только лучший Elo.
- Цель: **+5…+20 Elo** на 2+0.02 за 1–2 недели CPU (растяжимо); большинство патчей H0/регресс. Стоимость: ~1 ч/поколение + подтверждения; 100–200 кандидатов → 20–40 ч CPU. Множественные проверки: α=0.05 на кандидата даёт ~5% ложных; для 100+ кандидатов брать α=0.01 (±4.60) или подтверждать победителей на свежих seed/5+0.05.

### (c) NNUE на GPU (после pretrain)

- Текущая сеть `nn-1a298aa575a0.nnue` вшита; новой сети нужны GPU-тренер, 10–100M позиций (Lichess/self-play) и диск; 15 GB free для большого датасета мало (внешний диск/после очистки). CPU-генерация: 21.8k партий/ч self-play; 1M партий ~2 суток + десятки GB PGN.
- После освобождения GPU: обучить совместимую SF19-архитектуру, прогнать SPRT против базы; реалистично **+20…+50 Elo** при новых данных/архитектуре. Риски: несовместимость архитектуры/формата сети, требования тренера к GPU/диску, подтверждение на длинном TC дороже.

## Команды

```bash
# пересборка SF19
git clone --depth 1 --branch sf_19 https://github.com/official-stockfish/Stockfish vendor/Stockfish
make -C vendor/Stockfish/src -j 32 ARCH=x86-64-avx2 build && cp vendor/Stockfish/src/stockfish bin/stockfish-sf19
# книга
PYTHONPATH=pydeps python3 scripts/gen_openings.py --n 1000 --out openings/random4ply_1000.epd
# матч / SPRT (пример Hash 16 vs 64)
OUT=results/match ROUNDS=500 TC=2+0.02 OPTS_A="option.Hash=16 option.Threads=1" \
  OPTS_B="option.Hash=64 option.Threads=1" SPRT="elo0=0 elo1=10 alpha=0.05 beta=0.05 model=logistic" ./scripts/run_match.sh
# калибровка партий/ч и SPRT
python3 scripts/sprt_calibrate.py --wdl 184,613,203 --games-per-hour 21818 --runs 1000
```

## Риски и границы

- 2+0.02 — прокси: +5 Elo на быстром TC может ≠ +5 на 5+0.05/длинном; подтверждать на 5+0.05.
- 42 партии делят 48 logical CPU (24 physical, SMT) + 1 ядро pretrain; конкуренция меняет wall-clock, не Elo при равных условиях; при 2 потоках/движок concurrency ≤14.
- Ничьи 61.3%: +2 Elo требует ~3 ч/решение — не тратить на рутинный скрин.
- Книга random 4-ply даёт редкие перекошенные позиции; для финала — широкая EPD-книга с eval-фильтром.
- Массовый отбор: α=0.05 на кандидата; нужна поправка/свежие seed, иначе ложные H1 копятся.
- Диск 15 GB: 1000 PGN ~4 MB, бинари/книги малы; NNUE-датасеты не влезут.
- `src/` не изменён, wt-v3 git не тронут; все артефакты в `train/research/chess/`.
