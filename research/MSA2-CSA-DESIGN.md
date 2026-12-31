# MSA2-CSA-DESIGN: замена 5 GQA-слоёв и prefix-cache 99.9%

Дата: 2026-12-26. Режим: read-only. `src` не редактировался, git не коммитил, GPU не запускал.
Источники: arXiv:2612.07395v1 (MiniMax Sparse Attention 2, MSA2), arXiv:2609.19969v1
(DeepSeek-V4.1-Flash, CSA2). Локально: `train/configs/pretrain_v6_moe_latent.toml`,
`wt-v3/src/dormouse_train/model/{decode,gqa,kda,block}.py`,
`wt-v3/research/longctx/{STATE-PASSING,RESULT}.md`, `wt-v3/research/ATTENTION-OWN-PLAN.md`.
Все локальные числа - из кода/логов, внешние помечены PAPER.

## 0. Наши факты (якорь для всех расчётов)

- 650M latent MoE: 651.9M всего, ~94.5M активных; 15 слоёв, d_model=1280,
  pattern `["kda","kda","gqa"]` x5 = 10 KDA + 5 GQA (GQA на слоях 3,6,9,12,15).
- GQA: Hq=20, Hkv=2, head_dim=64, d_kv=1280; параметры слоя:
  Q 1.638M + K 0.164M + V 0.164M + O 1.638M = 3.604M; проекции 7.209 MFLOPs/токен.
- Контекст: seq_len 2048; seq 8192 работает (+49 мс/шаг обучения: 197.7 -> 246.7 мс,
  200 шагов heldout BPB -0.0139).
- Декод: 367 ток/с = 2.72 мс/токен; prefill 2048 = 57 мс (27.8 мкс/токен).
- GQA KV: 2 KV-головы x 64 x (K,V) x 2 Б = 512 Б/токен/слой = 2.56 КБ/токен на 5 слоёв.
  2048 ток = 5.24 МБ; 8192 = 21.0 МБ; 32768 = 83.9 МБ; 128k = 335.5 МБ (328 МиБ).
- KDA state: 10 слоёв x (20 x 64 x 64 fp32 = 327,680 Б + conv 3x1536 bf16 = 9,216 Б)
  = 3.37 МБ fp32 (S в bf16 был бы 1.64 МБ + conv 0.09 МБ). В `_KDAState` S всегда fp32.
- MoE router prefix state (`moe.py:2664`): 15 блоков x (1280 fp32 + 1 fp32) = 76,860 Б на снимок.
- AttnRes (P=1) состояния через границы блоков НЕ несёт: `_passes_attnres` считает
  depth-суммы внутри текущего окна на каждый токен (`decode.py:541-601`). Кэшировать нечего.
- В `wt-v3` уже есть `PrefixCache` (`decode.py:237-330`) и `DecodeSession.prefill_cached`
  (`decode.py:798-842`): block=64, ключ = сырые байты всего префикса `ids[:L]`, LRU по байтам,
  снимок = клонированные KDA S/conv + GQA KV `[0:L]` + MoE router prefix на КАЖДОЙ границе 64.

## 1. CSA2 (DeepSeek-V4.1-Flash) vs MSA2 (MiniMax-M4)

Уточнение по CSA2: в конфиге V4.1-Flash сжатие m=2 у 18 encoder-слоёв и m=1 у 20 decoder-слоёв.
Множитель ~4x к V4-Flash даёт связка cross-layer reuse (~4x) и FP4 main KV (~2x); 890 Б/токен -
это global KV (main + indexer K) в HBM. Persistent KV (SSD/host) = 1/8 V4-Flash: убрано
хранение SWA KV (почти половина) + global KV в 4x меньше.

| Ось | CSA2 (DeepSeek-V4.1-Flash, 2609.19969) | MSA2 (MiniMax-M4, 2612.07395) | Что это значит для нас |
|---|---|---|---|
| Гранулярность выбора | token-level Top-512 KV-записей на запрос; иерархический индексер для decoder: кандидаты 2048 блоков x 8 позиций = 16,384 позиций; блоки только для построения пула | block-level: блок 16 токенов, Top-128 блоков = 2048 токенов бюджета; один набор блоков на все 128 query-головок (shared-KV MQA) | token-level точнее, но дороже; block-level 16/64 проще для gather и SSD-страниц; нашему 650M с seq 2048-8192 скорее блок 64 |
| Стоимость индексера | Full-слой скорит весь видимый контекст: O(S) на запрос, O(S^2) на слой; Reindex - по общему KV/пулу; Reuse - 0; hierarchical индексер ограничивает Reindex 16,384 позициями (константа). 32 index-головы, d_I=128 | score блока = max по 16 index-головам и токенам блока от q_I·k_I/sqrt(d_I); только matmul+max-reduce, БЕЗ exp; ключи сжаты 4x learned Softmax Pool; 2-layer lookahead не режет FLOPs, а прячет latency; индексер = 66% prefill на 1008K (268 из 406 мс) | У нас индексер при S=32k всё равно дороже main attention (см. §2): 4x pool и H_I=4-8 обязательны |
| Сжатие KV | cross-layer reuse: Full/Reindex/Reuse; encoder 3 группы по 6 (1 Full + 5 Reuse), decoder 5 групп по 4 (1 Full/Reindex + 3 Reuse); main KV и indexer K шарятся; FP4 E2M1 + E4M3 scale на 16 каналов (4.5 бита/элемент), квантизация после RoPE; SWA KV FP8; top-k 512, query 64x512 | main: shared-KV MQA, один KV-вектор dh=256 (key 256, value = non-rotary 192); FP8 KV; 4x меньше KV/токен/слой чем у MSA (GQA 4x128xK,V -> 1x256 shared); 4x сжатие index-ключей; блок 16 токенов FP8 = ровно 4 КБ = SSD-страница | Цена качества: shared-KV с dh=128 даёт +6.6e-3 loss, dh=256 закрывает до -3e-4; нам нельзя брать dh=64 |
| Offload / персистентность | global KV целиком на SSD/host, LRU, TTL >=72 ч; SWA KV не персистится; Encoder/Decoder SWA Bounded Replay: replay последних n_win=128 токенов вместо L*n_win; приближённо, деградация незаметна; decoder replay почти вдвое режет prefill | 2-layer lookahead: индексер слоя n читает pre-MoE residual слоя n-2 (stopgrad), scoring и префетч блоков уходят с критического пути; полный KV-offload в декоде (host/SSD), 16-токенный блок FP8 = 4 КБ страница | Для нас SSD сейчас не проходное место (13 ГБ на /home); host RAM (60 ГБ свободно) даёт тот же эффект без bounded replay |
| Аппаратная эффективность | FMA/IO растёт за счёт MLA-подобного сжатия и 512-dim голов; decode FLOPs почти константны 4K->1M (+25% на 256x); Reuse-слой 15 ядер prefill / 11 decode; SWA-ветка в каждом слое | shared-KV MQA Hq=128, dh=256: F_MMA/IO ∝ G=128, F_MMA/N_exp=2(dh+dv)=896; exp-free индексер снимает SFU-бутылочное горлышко; 4.48x/8.00x FP8 prefill/decode vs MSA, 3.98x/1.54x BF16 fwd/bwd | MSA2-механика лучше ложится на наш shared-KV MQA-слот; CSA2-механика cross-layer reuse - дешёвый способ резать KV, но не FLOPs |
| Сложность у нас | нужны: режимы Full/Reindex/Reuse по слоям, общий KV/indexer K между слоями, hierarchical indexer, FP4 KV QAT, SWA-ветка с bounded replay. Огромно для 650M, но cross-layer share K/V между GQA-слоями - локальная правка | нужны: shared-KV MQA (Q/K/V/O), rotary-free value, exp-free multi-head indexer + KL-выравнивание (stopgrad, общий LSE-нормализатор), softmax-pool index-ключей, block-sparse gather-ядро, lookahead. Средне-тяжело; у нас уже есть плотный FLA-путь, блочного нет | Сначала инфраструктура KV-кэша, потом архитектура. Прототипы CSA/DSA лежат в `app/src/dormouse/model/attn_variants/`, но engine другой |

## 2. Что заменит 5 GQA-слоёв

### 2.1 Базовый дизайн: MSA2-lite (Lite-A, fidelity-вариант)

Заменяем все 5 GQA-слотов на MSA2-слой, параметры и d_kv=1280 сохраняем:

- Main branch: shared-KV MQA, Hq=5, 1 KV-голова, dh=256, d_R=64, dv=192.
  `c = W_c x` (1280 -> 256), key = `[RoPE(c[:64]); c[64:]]` (256), value = `c[64:]` (192).
  Q: 1280 -> 5x256 = 1280. O: 5x192 = 960 -> 1280. Rotary-free value, как в MSA2.
- Index branch: H_I=8 голов, d_I=64, один index-key head `k_I = W_K x` (1280 -> 64),
  4x learned Softmax Pool (окна по 4 токена, causal), score блока = max по 8 головам и
  pooled-ключам блока; shared LSE-нормализатор по головам в KL-регуляризаторе.
  Обучение: KL к group-averaged распределению main branch на выбранных токенах, вход
  индексора stopgrad. 2-layer lookahead: индексер слоя n читает pre-MoE residual слоя n-2.
- Блок B=64, Top-k k=8 (бюджет 512 токенов) или k=16 (1024 токена на коротком контексте);
  локальный блок всегда включён. Все блоки кроме текущего полностью в прошлом; внутри
  текущего - обычная causal-маска; окна пулинга выровнены по блокам, чтобы не смешивать будущее.
- Lite-B (если KV важнее качества): Hq=10, dh=128, d_R=32, dv=96; параметров на 0.16M/слой
  меньше, FLOPs те же, KV вдвое меньше, но paper даёт +6.6e-3 loss для shared-KV dh=128.
- H_I=4: params слоя ровно как у GQA (3.604M), FLOPs индексера вдвое меньше; H_I=8 даёт лучший
  отбор (по умолчанию 8).

Параметры слоя (млн): GQA 3.604; Lite-A 3.932 (+0.328/слой, +1.64M на 5 слоёв = +0.25% модели);
Lite-B 3.768 (+0.164/слой). В Lite-A Q=1.638, K_shared=0.328, O=1.229, Q_I=0.655, K_I=0.082.

### 2.2 FLOPs/токен: dense GQA vs MSA2-lite

Проекции: GQA 7.209M; Lite-A 7.864M (вкл. Q_I/K_I). Main attention MSA2-lite при бюджете T:
QK 2*5*256*T = 2560T; AV 2*5*192*T = 1920T; итого 4480T. Индексер: Q_I/K_I проекции 1.475M +
score 2*8*64*(S/4) = 256*S. Сравнение на слой (MFLOPs/токен), бюджет T=1024 (k=16 x 64):

| S | dense GQA | MSA2-lite T=1024 | MSA2-lite T=512 | 5 слоёв GQA | 5 слоёв MSA2-lite T=1024 |
|---:|---:|---:|---:|---:|---:|
| 2,048 | 12.45 | 12.98 (+4%) | 10.68 (-14%) | 62.26 | 64.88 |
| 8,192 | 28.18 | 14.55 (-48%) | 12.25 (-57%) | 140.90 | 72.74 |
| 32,768 | 91.10 | 20.84 (-77%, 4.37x) | 18.55 (-80%, 4.91x) | 455.48 | 104.20 |
| 131,072 | 342.75 | 45.95 (-87%, 7.46x) | 43.66 (-87%) | 1713.77 | 229.75 |

Без 4x pool индексер на 32k стоит 33.55M/токен (76% всех FLOPs слоя), поэтому pool не опция.
При seq 2048 MSA2-lite выигрыша в FLOPs нет (+4% при T=1024), выигрыш начинается с 8k.
Гибрид 2 dense GQA + 3 MSA2-lite (T=1024): params +0.98M; FLOPs 2x dense + 3x sparse:
2048 = 63.83M (+2.5%), 8192 = 100.0M (-29%), 32768 = 244.7M (-46%), 128k = 823.4M (-52%).

### 2.3 KV-байты/токен

| Конфиг (5 слоёв) | bf16 | int8 KV* | fp4 KV* | 128k bf16 / int8 / fp4 |
|---|---:|---:|---:|---:|
| текущий GQA | 2,560 Б | 2,880 Б | 1,440 Б | 335.5 / 377 / 189 МБ |
| MSA2-lite Lite-A (dh=256, H_I=8, pool 4) | 2,720 Б | 1,530 Б | 765 Б | 356.5 / 200.5 / 100.3 МБ |
| MSA2-lite Lite-B (dh=128, H_I=8, pool 4) | 1,440 Б | 810 Б | 405 Б | 188.7 / 106.2 / 53.1 МБ |
| Гибрид 2 GQA + 3 Lite-A | 2,656 Б | 1,646 Б | 823 Б | 348.1 / 215.7 / 107.9 МБ |

\* int8 = 1 Б/элемент + fp32 scale на 32 (1.125 Б); fp4 = E2M1 + bf16 scale на 32 (0.5625 Б),
как в `decode.py:_GQAState`. Индексер K входит в цифры: 32 Б/слой bf16 (16 элементов после 4x pool),
9 Б fp4; без pool это +128 Б/слой bf16 и полностью съедает экономию.

Вывод: Lite-A в bf16 KV не сокращает (2.72 vs 2.56 КБ/токен), режут только int8/fp4 KV
(1.7x/3.35x) или cross-layer reuse. Lite-B режет bf16 в 1.78x, fp4 в 6.3x, но с риском качества.
У нас уже есть decode-кодеки int8/fp4, но обучение KV-QAT отсутствует (нужен этап как post-training
QAT у DeepSeek, иначе качество надо мерить отдельно).

### 2.4 Ожидаемый BPB-эффект (по бумаге) и риски

- Общее качество: shared-KV dh=256 против separate-KV на матчевом compute: -3e-4 loss на 15k шагов,
  общие бенчи на уровне, RULER-32K лучше; exp-free max scoring против LSE: MMLU 47.7 vs 47.9,
  BBH 42.1 vs 40.5, GSM8K 36.8 vs 37.4, BigCodeBench 21.5 vs 20.8, 32K PPL без разницы
  (т.е. ожидаемый ΔBPB около 0, в пределах шума малого прогона).
- 4x index-ключи: training-free инициализация softmax-pool probe из calibration query mean
  матчит uncompressed на RULER-24K; но single-token NIAH 128K падает 97.2% -> 68.2% с 4-токенной
  периодичностью. Средний recovery после switch: ~160B токенов по LM loss, ~420B по длинным бенчам.
  Наш бюджет (550M токенов) в 300x меньше: переключаться посреди обучения нельзя, только учить
  сжатый индексер с нуля и гейтовать single-token retrieval пробой.
- Lookahead: качество не теряется (RULER-128K multi-key 99.8% после switch), но на нашем масштабе
  эффект только на latency; для расписания обучения это просто другой вход индексера.
- Гипотеза для нас на 2048: ожидаемо нейтрально/минус (sparse только на длинном контексте);
  риск +0.01..+0.05 BPB, если shared-KV на dh=128 (Lite-B) или бюджет 512 мал для 2k. На 8k+
  paper-ожидание: нейтрально к dense при правильном обучении индексера, но прямого замера
  650M на наших данных нет.
- Риски: (1) короткий контекст 2048: budgeting 512/1024 из 2048 может резать нужные токены,
  спарс-обучение ничем не окупается до 8k; (2) causal-корректность: блоки скорить только
  по прошлому, локальный блок маскировать, pool-окна выравнивать по блокам; (3) обучение
  индексера: KL к group-averaged main, stopgrad входа, общий LSE-нормализатор против дрейфа
  raw logits (в paper без него коллапс на длинных контекстах); (4) ядра: FLA parallel_attn
  блочную выборку не умеет, нужен gather+mask fallback или Triton; (5) fp8/fp4 KV требует QAT
  и rotary-free value для численной устойчивости; (6) параметров/FLOPs на 2048 не выигрываем.

### 2.5 Гейт и альтернатива

- Сначала 191M-class screen (12L d768, pattern kda/kda/gqa x4), paired_init, 4000 шагов,
  seq 8192: 2 dense GQA + 3 MSA2-lite против текущего dense. Gates: eval-contract ΔBPB <= +0.01
  на 2048 и 8192 окнах, single-token retrieval probe не хуже -5 п.п., attention мс >= 1.3x на 8k,
  затем 50-шаговый 650M timing. Kill при ΔBPB > +0.01 или провале retrieval.
- Промежуточный дешёвый шаг без индексера: CSA2-style cross-layer KV reuse между GQA-слоями
  (первый GQA Full, остальные Reuse/Reindex с общим K/V и своими Q). KV падает до 0.5-1 КБ/токен
  bf16, FLOPs не растут, но требует общей проекции K/V и обучения с нуля; paper прямо говорит,
  что cross-layer sharing не поднимает F_MMA/IO и уступает shared-KV MQA по качеству. Делать
  только если KV останется узким местом после Lite-A.

## 3. Prefix-cache 99.9%: дизайн блочного radix-кэша

### 3.1 Что уже есть и где узкое место

- `PrefixCache` (`decode.py:237-330`): `block=64`, ключ `id_bytes[:L*8]` (сырые int64 токены
  всего префикса), поиск идёт с шага `block` вниз; `_snapshot(L)` копирует ВСЕ состояния:
  KDA S/conv (3.37 МБ) + GQA KV `[0:L]` (2.56 КБ x L) + MoE prefix (77 КБ) на КАЖДОЙ границе 64.
  На 2048 это 32 снимка ~197 МБ копий; на 128k - O(S^2) копий и LRU вытесняет старые границы.
- `prefill_cached` (`decode.py:798-842`): холодный промах делает первый блок 64 через
  `_run_window`, а остальной суффикс (до 1984 токенов!) идёт по одному токену через `_step`.
  При декоде 2.72 мс/токен это ~5.4 с против 57 мс у полного `prefill` (95x медленнее).
  Причина: `_block_window` вызывает `KDA.run(normed, None, None)` с нулевым state0, а GQA
  не умеет attend из закэшированного KV; `KDA.run` при `state0 != None` отключает FLA и идёт
  медленным eager `_chunks` (`kda.py:1186-1192`), FLA `initial_state` ещё не прокинут
  (`STATE-PASSING.md` шаг 1).
- 99.9% token-hit на блочном кэше с block=64 недостижим на 8k (округление теряет до 63 токенов
  = 0.8%); нужны точные снимки на конце хода/промпта и/или страницы по 16 токенов.

### 3.2 Структуры

Радикс-дерево (Merklе-подобные хэши блоков):

```
PrefixNode:
  hash: 16 Б (xxh3/blake2b от parent_hash || token_ids блока, uint16)
  block_tokens: 64 x uint16 = 128 Б (верификация при желании)
  parent, children: dict[hash -> PrefixNode]
  gqa_pages[5]: K/V блок-страницы [2, 2(K,V), B, 64] bf16  (B=64 -> 160 КБ; B=16 -> 40 КБ)
  kda_snap: 10 x (S fp32 327,680 Б + conv 9,216 Б) = 3.37 МБ (только на checkpoint-узлах)
  moe_prefix: 15 x (total[1280] fp32 + count) = 77 КБ (на checkpoint-узлах)
  refcount, last_used, hits, bytes
```

- Блок KV-страниц: B=64 (160 КБ, кратно chunk KDA) или B=16 (40 КБ) для тонкой точности.
  Страницы пишутся один раз на уникальный блок и разделяются братьями (system prompt общий).
- KDA checkpoint: НЕ на каждом блоке. Два типа: (а) coarse каждые 1024 токена (16 блоков);
  (б) exact turn-end/prompt-end узел (точная длина промпта) - именно он даёт нулевое округление
  и 99.9% на следующем ходе. Без точного узла откат к coarse + пересчёт суффикса <=1024 токенов.
- AttnRes state не хранить (его нет между токенами). Token/logits хранить как сейчас: `token`
  и `pos=length`; логits на префиксе не нужны, только суффикс.
- Размеры: снимок на длине L = 3.37 МБ + 0.077 МБ + 2.56 КБ x L:
  64=3.61, 2048=8.69, 8192=24.4, 32768=87.3, 128k=338.9 МБ.
  Radix с дедупом: 32k один префикс = 83.9 МБ KV + 32 checkpoint x 3.45 = 194 МБ;
  128k = 335.5 + 128 x 3.45 = 777 МБ fp32 (при bf16 KDA-снимках ~560 МБ).
  При 4 ГБ host RAM помещается ~500k уникальных токенов c coarse-checkpoint 1024 (5.9 КБ/токен)
  или ~1M при checkpoint 2048.

### 3.3 Где хранить и как вытеснять

- GPU HBM: только активная сессия (KDA 3.37 МБ + GQA KV 2.56 КБ/ток x S) и, опционально,
  горячий KDA-снимок; на 128k активный KV 335 МБ (bf16), fp4 189 МБ.
- Host RAM: основное хранилище radix-страниц (60 ГиБ свободно). Закреплённые (pinned) буферы
  под GQA-страницы дают DMA ~8-15 ГБ/с: восстановление 2048 = 8.6 МБ ~0.6-1.1 мс;
  32k = 87 МБ ~6-11 мс против сотен мс prefill.
- SSD: холодный слой только для персистентности между процессами; сейчас /home занят (13 ГБ),
  поэтому на этой машине SSD не использовать. DeepSeek хранит global KV на SSD с LRU/72ч, у нас
  аналог даёт RAM.
- Политика: radix-aware LRU + защита дорогих узлов. Вытеснять листья (refcount=0) первыми;
  внутренние checkpoint-узлы и корень (system prompt) держать по hit_count/LRU-K; cost-aware
  приоритет: KDA-снимок стоит ~28 мс пересчёта (1024 токена prefill), GQA-страница 160 КБ дешевле;
  TTL по сессиям (часы-72ч), инвалидация по `checkpoint_id`/load_state_dict уже есть в bind().
- Метрики: `request_hit_rate` (доля запросов с hit>block), `token_hit_rate = Σhit_tokens / Σprompt_tokens`,
  `recompute_tokens`, `restore_ms` p50/p95, `prefill_ms` p50/p95, `bytes_used/evictions`,
  глубина hit (exact turn-end vs block), detached failures. Цель: token_hit >= 99.9% на степенном
  агентском трейсе (ниже - честная граница), restore+prefill < 10 мс на 2048.

### 3.4 Реальные 99.9%: арифметика

Метрика зависит от определения. Request-level: после первого запроса на уникальный префикс
все повторы дают hit, пока рабочий набор в RAM (может быть ~99.9%+). Token-level:
`hit = P/(P+U)` для префикса P и нового суффикса U. Примеры: P=8k, U=300 -> 96.4%;
P=32k, U=300 -> 99.1%; P=100k, U=100 -> 99.9%. Фан-аут 100 субагентов с общим 8k
system prompt и 200 своими токенами -> 97.6%; с общим 32k -> 99.4%. Т.е. 99.9% token-hit
достижимо на длинных историях (P/U >= 999) и с точным turn-end снимком; на коротком 8k
с новым ходом 300 токенов честное ожидание 96-97%, и это уже экономит 96% prefill.
Block=64 без точного снимка добавляет до 63 пересчитанных токенов (0.8% на 8k); block=16
уменьшает до 0.18%; exact turn-end снимок даёт нулевой округление.

### 3.5 Встраивание в DecodeSession/prefill (шаги)

1. Починить `prefill_cached` cold/suffix: обрабатывать суффикс окнами `_prefill_chunk`
   (64 или 512 токенов) с KDA `state0` и GQA `attend_from(positions=start..start+C)`:
   - прокинуть `initial_state`/`output_final_state` в FLA `chunk_kda` (`kda.py`, `kda_fla.py`)
     плюс conv carry; eager `_chunks` оставить fallback;
   - `_block_window`/`_block_prefill` принимают `state0` (KDA S+conv) и префиксный KV;
     GQA `attend_from` уже умеет causal-маску к переданному KV, нужно конкатенировать
     cached KV + K/V чанка; для `state0=None` путь не меняется;
   - на холодном 2048: один/несколько окон -> ~57 мс, а не 5.4 с.
2. Заменить `_PrefixSnapshot`/`store` на radix-дерево: на границе блока писать GQA-страницы
   в новый/существующий узел (без клонирования всего префикса); KDA-снимок копировать только
   в coarse-узлы (каждые 1024) и в точный конец промпта/хода; router prefix total/count хранить там же.
3. Lookup: потоково считать хэш блоков, идти по детям дерева; найти самый длинный узел с
   точным/coarse KDA-снимком; восстановить S/conv, KV-страницы из узлов предков, router prefix,
   `pos=L`, `token`; суффикс досчитать чанками (если снимок coarse, суффикс может включать
   до 1024 токенов до hit-точки, но KV-страницы за ней можно переиспользовать только после
   пересчёта соответствующих слоёв).
4. Перенести storage в host RAM (pinned staging), GPU-сессия держит активное состояние;
   key-хэши 16 Б вместо байтов префикса; опционально SSD-файл на будущее.
5. Тесты/замеры на 650M 2048 и 8192: (a) hit на точном конце промпта, (b) hit на середине блока
   с coarse-откатом, (c) общий system prompt у 2 разных суффиксов, (d) eviction, (e) метрики;
   замер: cold prefill 2048 57 мс, hit-restore 2048 (8.6 МБ host->GPU), агентский трейс
   system 8k + 20 ходов по 300 токенов (token_hit по ходам).

## 4. Что делать первым

1. Prefix-cache v2 - сейчас, без обучения и без изменения архитектуры: чанковый prefill с KDA
   state0 + GQA prefix KV, radix-страницы, exact turn-end KDA checkpoint, host RAM, метрики.
   Это чинит 95x провал `prefill_cached` и даёт 96-99%+ token-hit на агентском мультитёрне.
2. Контекст 8192: он уже работает (+49 мс/шаг обучения); для агентских промптов >2048 проверить
   качество/скорость decode и при необходимости RoPE-расширение; 32k-цели без этого не имеет смысла.
3. Только потом архитектура: 191M paired-screen 2 dense GQA + 3 MSA2-lite (T=1024, B=64,
   dh=256, H_I=8, 4x pool, lookahead) на seq 8192; gate ΔBPB <= +0.01 на 2048/8192, retrieval
   probe, 50-шаг 650M timing. Если PASS - расширять на все 5 GQA; если KV всё ещё узкое -
   добавить int8/fp4 KV-QAT или cross-layer reuse (CSA2-style) как отдельный шаг.

## Ссылки на локальные факты

- `train/configs/pretrain_v6_moe_latent.toml`: 15L, d1280, 20h/2kv, hd64, pattern kda/kda/gqa,
  seq_len 2048; `wt-v3/research/longctx/RESULT.md`: seq 8192 +49 мс, 197.74 -> 246.73 мс.
- `wt-v3/src/dormouse_train/model/decode.py`: `_KDAState` 64-97, `_GQAState` 100-213,
  `PrefixCache` 237-330, `DecodeSession` 341-865, `prefill_cached` 798-842,
  `_prefix_state` 702-716, `_restore` 737-796, `_passes_attnres` 541-601.
- `wt-v3/src/dormouse_train/model/gqa.py`: GQA init 426-483, `project_kv` 618-620,
  `attend_from` 622-679; `kda.py:1171-1192`: `state0 != None` отключает FLA.
- `wt-v3/research/longctx/STATE-PASSING.md`: KDA state carry, GQA `project_kv/attend_from`,
  ограничения sleep-chunks; `wt-v3/research/ATTENTION-OWN-PLAN.md`: параметры GQA 3.60M,
  FLOPs 12.4M/токен на 2048, KDA 3.74M.
- arXiv:2612.07395v1: Sections 2.2, 3.1-3.4, Appendix A (prefix-cache KV budget), F (4x pool
  single-token NIAH 97.2 -> 68.2%), tables 1-7. arXiv:2609.19969v1: Sections 2.3, 2.4.4, 3.2,
  4.2 (config m=2 encoder / m=1 decoder, 890 B/token, SWA window 128, Reuse=15/11 kernels).
