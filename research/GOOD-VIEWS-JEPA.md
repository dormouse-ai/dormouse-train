# GOOD VIEWS vs BAD VIEWS (JEPA / PRH) - подготовка эксперимента

Дата: 2026-12-22. Статус: research note, кода не менял, git не трогал, GPU не трогал.
Связано: `train/research/jepa/REPORT.md` (там вердикт defer для BPB-претрейна 17.8M).

## 1. Что в статьях

### arXiv:2610.39302 (Balestriero & LeCun, 29 Oct 2026) - PRH как теорема
- **Platonic Representation Theorem (Thm 1).** M модальностей наблюдают один мир z через инъективные
  рендеры g_m(z). JEPA минимизирует E_{π_m} ℓ(f(g_m(z)), f(g_m(z'))) + Ω(f), где ℓ и Ω инвариантны
  к повороту. Если позитивные пары у всех модальностей это один и тот же закон π (два наблюдения
  одного состояния мира, **good views**), и минимизатор единственен с точностью до поворота, то
  f_m*∘g_m = Q_m h* для Q_m ∈ O(k). Любые две модальности совпадают с точностью до одного поворота
  Q_m Q_m'^T.
- **Prop 1.** Whitened MSE-JEPA учит спектральное вложение графа позитивных пар (топ-k
  собственных векторов); уникальность до поворота при спектральном зазоре μ_k > μ_{k+1}.
- **Thm 2.** Если позитивные пары разные, рассогласование ограничено расхождением ядер:
  min_Q ||Φ1 - Q Φ2|| ≤ (2√2/δ) min(√k ||K1-K2||_2, ||K1-K2||_F).
- **Thm 3 / Prop 3.** Nuisance (слова конкретного caption, ракурс фото) стоит измерений:
  ошибка ≥ 2k(1 - min_m ρ(f_m)), ρ = scene-explained fraction. Good views дают ρ=1; bad views
  тратят направления на nuisance, если корреляция вдоль nuisance β1 > α_k (мир).
- **Good view** = два наблюдения одного world state: два caption одного изображения, два кадра
  одного видео, два фото одной сцены. **Bad view** = две порчи одного наблюдения: два masked span
  одного caption, два crop одного фото. У good views nuisance независим, у bad views общий.
- **NTP = JEPA с bad views.** Позитивы: префикс и продолжение внутри одного документа; anti-collapse
  роль играет softmax log-partition. Документ это nuisance, поэтому LM выравнивается с vision
  только через масштаб.
- **Числа.** Good-view JEPA достигает выравнивания NTP с 42× меньшим числом сэмплов (21.6M против
  900M, WIT 10-NN .109 против .111; 14× меньше текстовых токенов, 435× меньше уникальных картинок).
  109M BERT-B text JEPA на текстах 940M web-изображений (900M сэмплов, 116B токенов) даёт WIT .184,
  выше Qwen2.5-72B (.154) и CLIP text encoder (.124), и выше всех LM до 72B. Одна ортогональная
  линейная карта (DINOv2/DINOv3 -> text JEPA + text-only decoder) даёт captioner с CIDEr .838 на
  COCO. Без пар (Schnaus et al. benchmark): 64% против ≤56% top-5 на ImageNet-100 у zero-shot LM
  до 8B (Qwen3-8B перезапущенный: +17 пунктов).
- **Рецепт text JEPA (Flickr30k, 29k train images × 5 captions = 145k captions).** BERT-S 33M
  (12 слоёв, d=384, 6 голов, MLP 1536, max len 64, CLS token), BERT-T 11M / B 109M / L 335M для
  масштабирования. 8 views: 2 global (непрерывный span 50-100% caption) + 6 local (15-50%), 15%
  оставленных токенов заменяются на [MASK]. Good views: каждый view берётся из другого caption
  того же изображения; bad views: все 8 views из одного caption; NTP: тот же BERT causal с tied
  softmax, mean-pooled эмбеддинг (лучше last token). AdamW lr 5e-4 (1e-4 для длинных/BERT-B),
  wd 0.05, warmup 10 эпох, cosine, batch 256, bf16, 200 эпох, projector
  384→512→2048→2048→512 + BN. Для длинных прогонов gradient clipping 1.0: без него 3 из 36
  прогонов коллапсируют. **Trimming решает больше всего**: целые caption как views теряют 25%
  (R@1 .185 против .246); маскирование, число views, batch, ширина, schedule меняют ≤.016.
  Bad-view JEPA .13, NTP .12 при том же рецепте.
- **Практический вывод.** Ценность дают именно разные наблюдения одной сцены + trimming, а не
  число views/маска/размер модели.

### arXiv:2511.08544 (LeJEPA, v3 14 Nov 2025)
- Изотропный гауссиан это оптимальное распределение эмбеддингов для линейных и нелинейных проб
  (минимизирует худший downstream risk).
- **SIGReg** = среднее по M случайным единичным направлениям a унивариантного теста Epps-Pulley:
  EP = N ∫ |φ_hat_X(t) - φ(t)|² w(t) dt, φ_hat = (1/n)Σ exp(i t a^T z_j), цель N(0,1),
  w(t)=exp(-t²/2), φ(t)=exp(-t²/2); на практике 1024 среза и квадратура ~17 узлов.
- **Loss:** L = (λ/V) Σ_v SIGReg(z_{·,v}) + ((1-λ)/B) Σ_n L_pred,
  L_pred = (1/V) Σ_v ||mean(z_global) - z_v||². Один гиперпараметр λ (в PRH-рецепте λ=.02).
- Свойства: линейные время и память, без stop-gradient, без teacher/EMA, без prototypes и
  расписаний (кроме обычных warmup/cosine), ~50 строк кода. ViT-H/14: 79% ImageNet-1k linear.
- Для текста важно: SIGReg это batch-статистика, поэтому нужны настоящие views; на одном потоке
  токенов без пар она даёт лишь смену геометрии (см. `train/research/jepa/REPORT.md`).

### arXiv:2405.07987 (PRH, Huh et al.) и arXiv:2304.07193 (DINOv2)
- PRH: представления vision и language сближаются с масштабом; метрика mutual kNN / kernel
  alignment на WIT-1024. Доказательства и рецепта нет, 2610.39302 его добавляет.
- DINOv2: student-teacher self-distillation (EMA), multi-crop, iBOT masked patches, KoLeo,
  LVD-142M. В терминах 2610.39302 DINOv2 это **bad-view JEPA** (позитивы = crop одного фото),
  поэтому он и служит замороженной целью для выравнивания. Good image views (кадры видео)
  проверены на MSR-VTT (7k клипов), но 7k клипов слабее DINOv2.

### HazyResearch «Plato's Key» (arXiv:2612.33762, blog 2026-11-25)
- Закрытая аффинная карта между замороженными LLM:
  z_hat_B = μ_B + s R (z_A - μ_A), R = U V^T из thin SVD центрированного Z_B Z_A^T,
  s = ||Z_B||_F / ||Z_A||_F. Только центрирование, полуортогональный Procrustes, общий масштаб.
- 12 LLM (8 семейств, 1.5B-27B), 132 направленные пары, 8,800 фактов: медиана 72.5% от
  within-model transfer (40.3% против 56.5% self-swap); транзитивная композиция 97.9%.
- Выбор слоёв по mKNN даёт 27.5% против 40.3% по transfer accuracy: геометрия не гарантирует
  функциональный перенос. Без пар iKey даёт 97% (по блогу).
- Для нас: поворот ищется одним SVD по k парам (Prop 2), поэтому хорошие пары важны для
  геометрии, а карта между моделями/слоями дешёвая и проверяемая на CPU.

## 2. Инвентарь пар у нас

| источник | объём и формат | пары / good-view статус |
|---|---|---|
| `train/data-agentic` | `tasks.jsonl`: 288 задач (238 train, 50 heldout; 8 семейств), у каждой prompt, files, checker. `trajectories/bonsai-all.jsonl`: 978 rollout, 545 resolved; 134 задачи с ≥2 resolved, 87 с ≥3. SFT bin: 271 doc, 143,076 токенов, 47,753 supervised, 46 heldout doc | task↔checker 288 (это code↔tests); task↔trajectory это задача↔решение, не good view; **два разных resolved rollout одной задачи = good view** (134 задачи), spans одного rollout = bad view. Корпус мал для 100M, годится для дешёвого screen |
| `train/data-chat` | 535 doc, 480,205 токенов, 348,444 supervised (72.6%), 50 heldout doc; smoltalk-all (дистилляция) | 535 пар user↔assistant, по одному ответу на prompt; групп с несколькими наблюдениями нет |
| `train/data-ocr-smoke` | 6000 train + 500 val; images [N,512,512] uint8 (1.57 GB + 131 MB); jsonl {idx,text,source_file,highlight_line,font,theme}; 4463 уникальных target-строк (181 файл) / 464 (75 файлов); картинка = 21 строка кода с подсвеченной строкой, target = эта строка; DejaVuSansMono, themes 0/1 | image↔text пары 6000/500; good views надо досоздать: рендер того же блока другим theme/font (`train/tools/gen_ocr_smoke.py`); bad views = два crop одного рендера |
| `webcam-lab/data` | `screens_ss`: 1272 annot + 1273 jpg, 276 MB (bbox, instruction, data_type text/icon; 1 инструкция на файл). `screens_web`: 89 manifest/91 файл, 35 MB. `screens_web2`: 4826 manifest+ocr строк, 530 MB. `boxes.jsonl`: 8537 строк / 6153 путей (4798 web2, 1272 ss, 83 web), OCR word boxes | OCR text↔box crop это кросс-модальная пара; нескольких наблюдений одного экрана нет. Gaze: `gaze1` 238 MB, `gazenet` 1.1 GB, `gaze_passive` 91 MB (кадры+события); временные кадры = good views для видео, но без текстовых caption |
| ru/en пары | не найдено: в репо только моноязычный RU (`fw2_rus` ~720 MB в research-заметке), параллельного корпуса нет | при необходимости внешний Tatoeba/FLORES (не качал) |

## 3. Скачанный публичный датасет (≤500 MB, text-only)

`train/data-goodviews/` (итого 9,424,916 B = 9.0 MB, диск свободен 3.4 GB):

| файл | размер | sha256 | содержимое |
|---|---:|---|---|
| `coco_captions_quintets.jsonl.gz` | 6,316,394 B | `bf0a7a50a7a43f4f010690bf3f7365ef0ce98afd0ea5747d04d00c8f3917a5f8` | 82,783 группы, 414,010 caption (400,962 уникальных), 10.5 слов/caption; 82,511 групп по 5, 184 по 6, 87 по 4, 1 по 3; карточка MIT, COCO captions |
| `flickr30k_captions_quintets.jsonl.gz` | 3,108,522 B | `d21175287c582f42c97720b74d16ba10ea04b739d4ced85506dcbc2a6bf8dccf` | 31,783 группы, 158,881 caption (158,439 уникальных), 12.3 слов/caption; 31,750 групп по 5, 32 по 4, 1 по 3; карточка MIT, Flickr30k |

Формат: `{"set": [5 captions одного изображения]}`. Это ровно good-view группы: разные человеческие
описания одной сцены. Изображений нет, поэтому alignment с DINOv2 на них не посчитать без
отдельной загрузки картинок; для text-only теста хватает group-retrieval.

## 4. Дешёвые тесты (≤2 GPU-ч на тест, NTP при равных FLOPs)

### Тест 1 (главный): caption quintets, text JEPA good vs bad vs NTP
- **Что обучаем.** BERT-T ~11M с нуля (6-8 слоёв, d=256, CLS, max len 64, наш tokenizer или
  bert-base-uncased; для простоты наш `tokenizer32k_special.json`). Голова-проектор как в LeJEPA
  (d→512→2048→2048→512+BN), SIGReg λ=.02, 1024 среза, AdamW lr 5e-4, wd .05, warmup 10%, cosine,
  bf16, grad clip 1.0.
- **Данные.** Flickr30k quintets: 31,783 группы train, последние 1,000 групп heldout (по строкам,
  без пересечения). COCO quintets (82,783) подключать только после сигнала на Flickr.
- **Пары.** Good: 8 views (2 global span 50-100% + 6 local 15-50%), каждый view из другого caption
  одной группы, 15% mask. Bad: те же 8 views, но все из одного caption (разные span/mask). NTP:
  тот же энкодер causal с tied softmax, mean-pooled эмбеддинг, читает ровно столько же текстовых
  токенов на шаг (JEPA: batch 256 групп × 8 views × ~32 токена = 65.5k токенов/шаг; NTP: batch
  1024 × 64 = 65.5k), одинаковые шаги и параметры, значит равные FLOPs (6·P·tokens).
- **Метрика.** На 1,000 heldout группах: caption 1 это query, цель = средний эмбеддинг caption 2-5;
  cosine R@1/R@5 среди 1,000 групп (шанс 0.1%/0.5%); mutual 10-NN между двумя непересекающимися
  наборами caption (шанс 0.01). Опционально alignment против замороженного MiniLM (~90 MB) или
  линейная проба на 8 классах (если появится маленький labeled набор). Контроль: перемешанные
  views из чужих групп должны быть на уровне шанса.
- **Бюджет.** При консервативных 25k ток/с: 60M токенов/arm ≈ 40 мин, 3 arm (good/bad/NTP) = 2 GPU-ч
  суммарно, это ~7.5 эпох Flickr, только screen. Для честного kill-вердикта нужно 200M токенов/arm
  (~25 эпох, ~2.2 GPU-ч/arm, 3 arm × 2 seed ~13 GPU-ч). Сначала 2 arm (good vs NTP) по 200M, затем
  bad arm и второй seed.
- **Kill-порог.** Good R@1 ≤ max(bad, NTP) + 3 абсолютных пункта или < 1.3× NTP при равных FLOPs
  → kill. Если good ≈ bad → проблема в views/trimming, а не в JEPA. Если good > NTP и bad на ≥3
  пункта стабильно на 2 seed → идти на COCO 50M групп и добавлять DINOv2 alignment (нужны картинки).

### Тест 2 (на наших данных): agentic task↔trajectories
- **Что обучаем.** Тот же BERT-T 11M / LeJEPA (или 17.8M backbone), 3 arm: good, bad, NTP.
- **Пары.** 134 задачи с ≥2 resolved rollout (545 resolved в `bonsai-all.jsonl`). Good: два разных
  resolved rollout одной задачи, каждый trimmed до assistant/tool-сегментов (span 50-100% или
  15-50%), 15% mask. Bad: два span одного rollout. NTP: causal на тех же токенах.
- **Метрика.** Heldout task retrieval R@1: эмбеддинг heldout rollout,retrieve его task prompt среди 50
  heldout задач (шанс 2%); плюс 8-way linear probe по семейству задач (split по задачам).
- **Бюджет.** 143k токенов × 8 views × 30 эпох ≈ 34M токенов/arm, ~25 мин/arm на 25k ток/с;
  3 arm × 3 seed ≈ 4 GPU-ч суммарно, ≤2 GPU-ч на arm.
- **Kill-порог.** Good R@1 ≥ bad + 10 пунктов и ≥ NTP + 10 пунктов на 3 seed; иначе kill.
  Корпус мал, это направленный screen, не доказательство.

### Тест 3 (опционально): OCR good views на image-стороне
- Досоздать `gen_ocr_smoke.py` два рендера одного 21-строчного блока с разными theme/шрифтом
  (2,000 train + 500 val, ~0.5 GB на диске). Tiny ViT ~5M, LeJEPA: good = два рендера одного
  блока, bad = два crop одного рендера. Метрика: image→text retrieval на 500 val через
  ортогональную карту/ridge, обученную на 100 train парах, R@1. NTP-базы для картинок нет,
  поэтому сравниваем good vs bad и с supervised-головой на тех же парах. Бюджет ~0.5 GPU-ч.
  Kill: good R@1 < bad + 5 пунктов.

## 5. Вердикт и план

- Для продукта (decoder, BPB) вердикт `train/research/jepa/REPORT.md` остаётся: **defer**. Статья
  2610.39302 измеряет alignment/retrieval, а не loss per token; JEPA-объектив в 2B-токенный прогон
  не добавлять.
- Для представлений и мультимодальности good views это реальный рычаг: 42× меньше сэмплов на
  alignment и дешёвая карта поворота (Plato's Key, один SVD). Наша гипотеза для проверки: на
  caption quintets good-view JEPA даёт измеримый прирост group-retrieval против bad-view и NTP при
  равных FLOPs уже на 11M модели.
- План: (1) после освобождения GPU реализовать генератор views + BERT-T + SIGReg + NTP-arm
  (~200 строк, без изменений продукта); (2) прогнать Тест 1 screen (2 GPU-ч), затем 200M/arm;
  (3) если сигнал есть, Тест 2 на agentic и масштаб COCO + DINOv2 alignment; (4) если сигнала нет
  на 2 seed, зафиксировать отрицательный результат в `NEGATIVE_RESULTS.md` и закрыть линию.
- Риски: (a) есть single-seed блог-переанализ, где paired NTP с readout по [SEP] почти догоняет
  JEPA на Flickr R@1 (24.5% против 24.6%), поэтому NTP-база должна включать [SEP]/mean-pool и
  парные caption, иначе это соломенное чучело; (b) SIGReg в stable-pretraining масштабируется
  размером per-GPU batch, λ надо фиксировать по эффективному batch; (c) без grad clip возможны
  коллапсы; (d) маленький пилот может быть недотянут по токенам, решение принимать только по
  2 seed и заранее объявленному порогу; (e) диск 3.4 GB, новые рендеры OCR держать ≤0.5 GB.
