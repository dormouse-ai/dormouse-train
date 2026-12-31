# EXP-VERIFIER-RESULT: test-time search (L2) + verifier self-play 1 cycle (L1)

2026-12-21, wave EXPONENT HUNT. Модель: `train/runs/sft_posttrain_fix3/ckpt.pt`
(193,498,557 параметров), harness `tools/agentic/evaluate.py` train-worktree (точный
checker, без judge; в wt-v3 checkout этот legacy-чекпойнт не грузится: v3 config
validation отвергает `loop_form`/`keystore_bits`, перенесённые в sandbox). Задачи:
`train/data-agentic/tasks/tasks.jsonl` (238 train, 50 heldout), seed 1234, max_steps 8,
max_new 192. Все артефакты: `wt-v3/research/verifier_hunt/`.

## L2: test-time search (verifier-selected best-of-8)

Метод: 50 heldout задач x 8 сэмплов (T=0.8), всего 400 эпизодов. 168 эпизодов по 21
задаче уже измерены CPU (`train/runs/sft_posttrain_fix3/rlvr_step0/fix3_step0_p8_t08_cpu.jsonl`),
232 эпизода по остальным 29 задачам добиты GPU cache-prefill (`l2/p8_rest_gpu.jsonl`,
682 s, 2.94 s/эпизод). Для выбора кандидата запускался настоящий shell-checker задачи;
при точном верификаторе best-of-N = доля задач, где хотя бы один из 8 сэмплов прошёл
checker, то есть pass@N.

| метрика | значение |
|---|---:|
| greedy T=0 (50 задач, существующий `fix3_step0_p1_t0.jsonl`) | **17/50 = 34.0%** |
| verifier-selected best-of-8 (50 задач, 400 эпизодов) | **17/50 = 34.0%** |
| lift к greedy | **1.00x** (гейт 1.5x FAIL) |
| новые задачи, решённые сэмплированием | **0** |
| потерянные greedy-задачи | **0** |
| pass rate отдельного сэмпла | 92/400 = 23.0% |

Прежние 10/21 = 47.6% были подмножеством, где greedy тоже решал 10/21: на полных 50
paired gap = 0, верхняя граница pass@N при N=8 равна 34.0%, а не 47.6%.

По семействам (heldout): create 5 задач greedy 2 / any@8 2, эпизоды 14/40; csv 4/4/4,
16/32; fix_test 4/0/0, 0/32; json 2/1/1, 2/16; regex 5/2/2, 14/40; rename 8/7/7, 40/64;
shell 18/0/0, 0/144; sort 4/1/1, 6/32.

**Verdict L2: FAIL гейта 1.5x, константа 1.0x.** Точный verifier выбирает только среди
уже решаемых задач; на 400 эпизодах нет ни одной новой решённой задачи, а per-episode
pass rate падает 34% -> 23%. Сэмплирование без нового proposal/критика не расширяет
множество решаемых задач; shell 0/144 и fix_test 0/32 систематические.

## L1: verifier self-play, 1 цикл

(а) Пул: 99 train задач стратифицированно из 238 (seed 4242; shell 20, rename 24,
json 10, create/csv/fix_test/regex/sort по 9; `l1_train_ids.txt`), у всех исполняемый
checker.
(б) Решатель: текущий fix3 ckpt, T=0, max_steps 8, GPU cache-prefill (`l1/l1_train_greedy.jsonl`,
378 s, 3.8 s/задача).
(в) Верификатор: исполнение checker. Успешных траекторий 50/99 = 50.5%: rename 23/24,
csv 9/9, regex 8/9, create 6/9, json 3/10, sort 1/9, shell 0/20, fix_test 0/9; 49
неуспешных отброшены.
(г) SFT: 50 принятых траекторий = 29,533 уникальных токена. Собраны в
`cycle1_data/train.bin`: base `data-posttrain-fix3/train.bin` (1,054,420 токенов) +
принятые документы x4 (118,132 токена) = 1,172,552 токена, доля новых 10.07%,
supervised 548,408 = 46.77%; `check_manifest` и `SFTBin.from_tokenizer` прошли
(`cycle1_data/build_report.json`). Warm start от fix3, 1024 шага, 4,194,304
сэмплированных токена, batch 4, seq 1024, lr 1.5e-6 cosine, replay 0.25, seed 7,
adamw8bit/nvfp4/ternary, grad_checkpoint; 925 s шагов, 940 s всего, peak 2.988 GiB
(`cycle1_run/ckpt.pt`, `cycle1_run/run.jsonl`; `cycle1.toml`).
(д) Замороженный замер: те же 50 heldout задач, greedy T=0, тот же harness/seed, GPU
cache-prefill, 170 s (`cycle1_eval/cycle1_heldout_t0.jsonl`).

| метрика | до цикла | после цикла |
|---|---:|---:|
| heldout pass@1 | **17/50 = 34.0%** | **19/50 = 38.0%** |
| relative lift | 1.00x | **1.118x** (гейт 1.5x FAIL) |
| новые решённые | - | 3: regex-003, sort-014, sort-020 |
| потерянные старые | - | 1: sort-001 |
| удержано из 17 старых | - | 16/17 (old-task regression FAIL) |
| shell / fix_test | 0/18, 0/4 | 0/18, 0/4 |

По семействам после цикла: create 2/5, csv 4/4, fix_test 0/4, json 1/2, regex 3/5,
rename 7/8, shell 0/18, sort 2/4.

**Verdict L1: FAIL.** Рост +2 задачи (34.0% -> 38.0%, 1.118x) ниже гейта 1.5x и есть
регрессия на ранее решённой задаче (sort-001). Принятые траектории пришли только из
семейств, где модель уже решает; в shell (0/20 train, 0/18 heldout) и fix_test (0/9
train, 0/4 heldout) самоотбор не даёт ни одной успешной траектории. Self-play
rejection sampling на жадном чекпойнте воспроизводит существующие навыки, а не создаёт
отсутствующие.

## План петли и стоимость

Измеренная стоимость шагов (без учёта простоя из-за чужих GPU-задач): L2 400 эпизодов
= 11.4 мин GPU (29 задач/232 эпизода 682 s, 2.94 s/эпизод); L1 генерация 99 задач =
6.3 мин (3.8 s/задача); L1 SFT 1024 шага = 15.7 мин; L1 heldout eval 50 задач = 2.8
мин (3.4 s/задача). Полный цикл self-play = около 25 мин GPU, L2 best-of-8 на 50 задач
= около 20 мин GPU при cache-prefill. Общий GPU-бюджет этой задачи: 20.5 мин генерации
и оценки + 15.7 мин SFT = 36.2 мин, лимит 3 h не превышен.

Правила петли (если продолжать):

1. Не запускать RL/GRPO: pass@8 - pass@1 = 0 пунктов на 50 задачах, нулевой advantage
   в группах; RL-1 гейт не пройден.
2. Не масштабировать verifier best-of-N как основной рычаг: при точном checker выигрыш
   уже равен pass@N, а он равен 34.0% при N=8. Добавлять N имеет смысл только после
   наблюдаемого pass@N > pass@1 на новых задачах; нужен critic/proposal, который
   отбирает или порождает кандидатов, а не только финальная проверка.
3. Один цикл self-play имеет смысл повторять только с curriculum для провальных
   семейств: генерировать простые задачи shell/fix_test с точными checker'ами (аналог
   oracle-синтетики) до появления >=50 принятых траекторий этих семейств, либо с
   внешним учителем (qwen4 остановлен, недоступен). Без этого цикл 2 повторит тот же
   потолок.
4. Гейт цикла неизменен: heldout pass@1 >= 1.5x относительно предыдущего замера И ноль
   регрессий на ранее решённых задачах. При провале двух циклов подряд механизм
   закрывается; измеренная динамика пока константная (1.0x L2, 1.12x L1), не
   экспоненциальная.
5. Лог каждого цикла: `build_report.json` (принятые/отброшенные, доля новых токенов),
   `run.jsonl` (loss/BPB/eval), `cycle1_eval_summary.json` (до/после, регрессии),
   GPU-секунды и точные команды.

## Риски и оговорки

- L2 pass@8 смешивает 21 задачу CPU (старый артефакт) и 29 задач GPU (новый прогон) при
  одинаковых ckpt/seed/T; решённые множества на обеих половинах совпали с greedy
  (10/21 и 7/29), итоговый paired gap = 0.
- SFT шёл с `--allow-code-drift` (дерево train-worktree изменилось после fix3) и
  `DORMOUSE_KDA_FLA=0` (в train/.venv сломан импорт fla через transformers).
- На момент обучения свободно 4.5-5.4 GB диска, глобальный preflight с порогом 20 GB
  не запускался; чекпойнт 1.16 GB сохранён.
- Во время нашего SFT (старт при 267 MiB, gpulock взят) через 4 s стартовал чужой
  blockdiff screen, не использующий gpulock; он делил карту почти весь прогон. Шаги
  шли 0.88-0.97 s/шаг, результат замера корректен для этого запуска, но при чистой
  карте время может быть меньше.
- Причина резкого замедления чужого e128 (1.2 -> 3.3 s/step) не исследовалась;
  ожидание свободной карты заняло несколько часов и не входит в GPU-бюджет.

## Cycle 2

2026-12-21, последний цикл по лимиту двух циклов. Warm start от `cycle1_run/ckpt.pt`
(компаундинг, не fix3). Все артефакты: `wt-v3/research/verifier_hunt/cycle2_*`.

### Curriculum/oracle задачи shell/fix_test

Собрано 100 задач: 60 shell (10 шаблонов x 6 вариантов: copy/concat/count_lines/
first_line/grep_count/sum_numbers/list_txt/sort_lines/word_count/distinct_count) и 40
fix_test (8 шаблонов x 5: add/mul/sub/const_add/double_vs_square/max_vs_min/offset/
mul_flip). У каждой исполняемый checker и известное oracle-решение; builder проверил:
untouched все падают, oracle все проходят, коллизий identity с существующими задачами и
heldout нет (`cycle2_curriculum/build_report.json`, `tasks.jsonl`,
`oracle_solutions.json`). Дополнительно отрендерены и исполнены 100 oracle-траекторий,
checker прошёл 100/100 (`cycle2_oracle/report.json`), все 100 уникальны.

### Пул и принятые траектории

Решатель = cycle1 ckpt, greedy T=0, max_steps 8, seed 1234, GPU cache-prefill.
Основной пул 259 задач (139 неиспользованных train + 20 известных лёгких cycle1 +
100 curriculum), затем добиты оставшиеся 79 train задач: всего 338 задач = все 238
исходных train + 100 curriculum (`cycle2_generation/cycle2_pool.jsonl`,
`cycle2_pool_extra.jsonl`).

- Принято решателем: **128 траекторий** (96/259 и 32/79), все из исходных train
  семейств: rename 58, csv 22, regex 20, create 15, json 4, sort 5, fix_test 4,
  shell 0.
- Curriculum задачами решатель не решил ни одну: **0/100** (shell 0/60, fix_test 0/40).
  На новых prompt'ах cycle1 модель уходила в повторяющийся мусор или неверный tool-call
  (например, `c2-shell-001`: прочитала input.txt и сгенерировала длинную
  повторяющуюся строку; `c2-fix-001`: 0 шагов, битый `<tool_call>`).
- В SFT-поток включены 128 solver-accepted + 100 oracle curriculum траекторий (итого
  228 документов; oracle-демонстрации помечены отдельно, они не являются
  solver-accepted).

### SFT и замер

`cycle2_data/train.bin`: base = `cycle1_data/train.bin` (1,172,552 токена: fix3 base +
cycle1 accepted x4), добавлено 228 документов = 111,080 уникальных токенов, повтор x2 =
222,160 токенов, доля новых 15.93% от 1,394,712; supervised 625,050 = 44.82%;
`check_manifest` и `SFTBin.from_tokenizer` прошли (`cycle2_data/build_report.json`).
Обучение: init_from `cycle1_run/ckpt.pt`, 2048 шагов, 8,388,608 сэмплированных токенов,
batch 4, seq 1024, lr 1.5e-6 cosine, replay 0.25, seed 7, adamw8bit/nvfp4/ternary,
`DORMOUSE_KDA_FLA=0`, `--allow-code-drift`; 1652 s шагов (1666 s процесс, 27.8 мин),
peak 2.986 GiB; SFT-heldout loss 0.8595 BPB 0.5089 на шаге 2047 (у cycle1 было
0.8473/0.5017, хуже). Замер: те же 50 heldout, greedy T=0, GPU cache-prefill, 118 s
(`cycle2_eval/cycle2_heldout_t0.jsonl`).

| метрика | base fix3 | cycle 1 | cycle 2 |
|---|---:|---:|---:|
| heldout pass@1 | 17/50 = 34.0% | 19/50 = 38.0% | **16/50 = 32.0%** |
| lift vs предыдущего цикла | - | 1.118x | **0.842x** |
| lift vs base fix3 | 1.00x | 1.118x | **0.941x** |
| новые решённые | - | 3 | 1 vs cycle1 (sort-001) |
| потерянные решённые | - | 1 | **4 vs cycle1**, 1 vs base (json-020) |
| shell / fix_test | 0/18, 0/4 | 0/18, 0/4 | 0/18, 0/4 |

Регрессии cycle 2 vs cycle 1: потеряны `json-020`, `regex-003`, `sort-014`, `sort-020`;
из 19 решённых осталось 15. По семействам после cycle 2: create 2/5, csv 4/4,
fix_test 0/4, json 0/2, regex 2/5, rename 7/8, shell 0/18, sort 1/4. Новых решённых
относительно base fix3 нет.

GPU-время cycle 2: генерация 614 s + 201 s, SFT 1666 s, eval 127 s; команды суммарно
около 45 мин, лимит 1 h не превышен (простой в ожидании чужой карты не входит).

**Verdict Cycle 2: FAIL.** Гейт >=1.5x и 0 регрессий не пройден: pass@1 упал 38.0% ->
32.0% (0.842x), потеряно 4 решённых задачи, shell/fix_test остались нулём. Причина:
solver не решил ни одной curriculum-задачи (0/100), а 100 oracle-демонстраций и 128
self-play траекторий при 15.93% доле новых токенов после 2048 шагов дали деградацию,
не перенос на shell/fix_test. Лимит двух циклов исчерпан, план закрыт: линию verifier
self-play в текущем виде дальше не вести без смены механизма (proposal/critic/
масштаб/учитель); экспоненциального эффекта нет (1.0x L2, 1.118x -> 0.842x L1).
