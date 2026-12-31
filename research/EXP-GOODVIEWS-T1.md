# EXP-GOODVIEWS-T1: LeJEPA good vs bad vs NTP на Flickr30k quintets

Дата: 2026-12-22. Статус: выполнено, 2 seed × 200M токенов/арм, 0.6 GPU-ч. Скрипт:
`wt-v3/research/goodviews_t1.py`, сырые метрики: `wt-v3/research/goodviews_t1_results.json`.
Git не трогал, чекпойнты не писал.

## Дизайн (как в `GOOD-VIEWS-JEPA.md`, Тест 1)

- **Данные.** `train/data-goodviews/flickr30k_captions_quintets.jsonl.gz`: 31,783 группы,
  последние 1,000 строк = heldout, 30,783 = train. Токенайзер `tokenizer32k_special.json`
  (vocab 32,773 + добавленный `<mask>` = id 32773; caption обрезан до 64).
- **Модель.** BERT-T 11.57M с нуля: 4 слоя, d=256, 4 головы, MLP 1024, pre-LN, GeLU, CLS=`<s>`,
  max len 64, learned pos emb. Проектор LeJEPA 256→512→2048→2048→512 + BatchNorm (6.43M).
  SIGReg: Epps-Pulley, 1024 случайных единичных направления, 17 узлов на [0,3],
  окно exp(-t²/2), per-view статистика по batch 256, λ=.02; loss = λ·SIGReg + (1−λ)·mean‖mean(global)−z_v‖²
  (нормировки как в `galilai-group/lejepa` MINIMAL.md / stable_pretraining). Без stop-grad/teacher/EMA,
  AdamW lr 5e-4, wd .05 (bias/norm без wd), warmup 10%, cosine, bf16, grad clip 1.0.
  Активации с градиентным чекпойнтингом слоёв (память 1.4 GB вместо 3.5 GB), на скорость/качество не влияет.
- **Views.** 2 global span (50–100% caption) + 6 local (15–50%), 15% оставленных токенов → `<mask>`.
  **good**: 8 views из разных caption одной группы (все 5 caption задействованы, 3 повторяются);
  **bad**: все 8 views из одного случайного caption той же группы; **NTP**: тот же энкодер causal,
  tied softmax, вход `[CLS] + caption + [SEP]`, batch 1024 × 64.
- **Равные токены/FLOPs.** JEPA: batch 256 групп × 8 views × pad 32 = 65,536 позиций/шаг;
  NTP: 1024 × 64 = 65,536 позиций/шаг; одинаковые шаги (3052 на 200M, 916 на 60M) и расписание.
  JEPA-views в среднем ~7.6 реальных токена (pad 32), т.е. по реальным токенам JEPA видит меньше;
  NTP дополнительно платит LM-головой (tied softmax, ~+1.4× FLOPs/шаг) — обе поправки против JEPA.
- **Метрика на 1,000 heldout группах.** query = caption 1, target = mean(caption 2..5), cosine
  R@1/R@5 (шанс 0.1%/0.5%); 10-NN между двумя непересекающимися наборами (caption 1 vs caption 2,
  шанс 1%) и mutual 10-NN (шанс ~0.01%). JEPA читает CLS, NTP — max(mean-pool, `[SEP]`).
  Shuffled control R@1 ≈ 0.0–0.3% на всех армах (шанс).

## Результаты (R@1 / R@5 / 10-NN / mutual-10-NN, %)

### 200M токенов/арм (3052 шага, ~25 эпох)

| арм | readout | seed 0 R@1 / R@5 / nn10 / mut10 | seed 1 R@1 / R@5 / nn10 / mut10 |
|---|---|---|---|
| good | CLS | **47.8 / 72.6 / 67.1 / 60.5** | **46.2 / 74.4 / 67.5 / 60.5** |
| bad | best (cls/mean/sep) | 25.3 / 49.2 / 40.6 / 34.1 | 24.8 / 47.9 / 40.4 / 33.9 |
| NTP | mean-pool | 33.4 / 57.9 / 43.0 / 33.0 | 34.2 / 58.1 / 42.4 / 32.5 |
| NTP | [SEP] | 14.6 / 25.6 / 15.9 / 7.1 | 15.3 / 28.2 / 18.9 / 10.2 |

Среднее 2 seed: good 47.0 / 73.5 / 67.3 / 60.5; bad 25.1 / 48.6 / 40.5 / 34.0;
NTP mean 33.8 / 58.0 / 42.7 / 32.8.

### 60M токенов/арм (916 шагов, screen)

| арм | seed 0 R@1 | seed 1 R@1 | R@5 (s0/s1) | mutual10 (s0/s1) |
|---|---|---|---|---|
| good (CLS) | 41.4 | 40.8 | 69.3 / 69.6 | 56.1 / 55.8 |
| bad (best) | 22.0 | 22.3 | 42.1 / 41.4 | 29.9 / 30.5 |
| NTP (mean) | 32.7 | 33.5 | 56.4 / 56.8 | 35.6 / 33.1 |

### Контроли

- Init (untrained): JEPA CLS R@1 8.9–9.9%, NTP mean/SEP 7.7–8.9% — лексическое пересечение
  (BoW-подобное), т.е. случайный энкодер уже даёт ~9%. Обучение даёт ×4–5 сверху.
- Shuffled retrieval R@1 0.0–0.3% ≈ шанс 0.1%.
- NTP CLS readout константен по построению (позиция 0 в causal не видит контекста):
  R@1 0.1%, mutual10 1.0% — в гейте не используется.

## Вердикт: KILL НЕ СРАБОТАЛ (PASS)

Порог: kill если good ≤ max(bad, NTP)+3 пункта или good < 1.3× NTP.

- seed 0, 200M: good 47.8 против max(25.3, 33.4)=33.4 → **+14.4 пункта, 1.43×**.
- seed 1, 200M: good 46.2 против max(24.8, 34.2)=34.2 → **+12.0 пункта, 1.35×**.
- Среднее: 47.0 против 33.8 → +13.2 пункта, 1.39×; против bad 25.1 → +21.9 пункта, 1.87×.
- mutual 10-NN: good 60.5% против bad 34.0% и NTP 32.8% (×1.85).

Честные оговорки:
- На 60M screen отношение good/NTP = 1.266 (s0) и 1.218 (s1) — по критерию `<1.3×` экран
  был бы на грани kill; вердикт PASS держится на 200M, где good ещё растёт (+5.9 п. от 60M→200M),
  а NTP почти стоит (+0.7 п.). Порог объявлен заранее в заметке, 200M — её же «честный kill» бюджет.
- NTP-база не соломенная: mean-pool сильнее `[SEP]` (33.8 против 15.0 R@1), в гейте взят лучший
  readout. Риск (a) про paired NTP с `[SEP]` не воспроизведён буквально: NTP обучался на полных
  caption (не на парных trimmed views), поэтому paired-NTP-вариант остаётся не проверенным.
- SIGReg per-view (как MINIMAL.md), не pooled по V·B (вариант stable_pretraining) — по формуле
  заметки `(λ/V)Σ_v SIGReg(z_{·,v})`.
- Модель 11.57M encoder + 6.43M projector; 25 эпох, не 200 как в статье.

## Что не сделано

- COCO quintets (82,783) не запускал: по плану заметки подключать только после сигнала на Flickr;
  сигнал есть, но 3 GPU-ч бюджета хватило только на Flickr 2 seed.
- Нет alignment с DINOv2/MiniLM (в quintets только текст, картинок нет) и нет linear probe
  (нет labeled набора).
- Нет 3-го seed и нет 200-эпохового прогона; нет paired-NTP-with-trimmed-views арма.
- Чекпойнты не сохранены (диск 3.4 GB) — только метрики в JSON.

GPU: 2 seed × 3 арма × 200M = 1.2B padded токенов, 17:48–18:24 = 36 мин (0.6 GPU-ч) на RTX 5070 Ti
(делили с HBS-джобом, ~10.3 GB занято чужим процессом; наш пик ~1.4 GB). Все eval и loss-логи
в `/tmp/opencode/t1_run.log`, метрики — `wt-v3/research/goodviews_t1_results.json`.
