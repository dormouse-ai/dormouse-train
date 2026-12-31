# NOISE-PROTOCOL — short screens (191M class, 1000 steps)

## Источник шума

1. **Баг: недетерминизм обучения (главный источник).** Два запуска одного и того же
   конфига с одним seed давали разные веса и BPB: до фикса `dense_e64_l192` seed0
   1000 шагов → `4.185349` и `4.279217` (+0.094 BPB), SHA-256 всех параметров разный,
   различались 294 из 303 тензоров. Причина — backward SDPA: Flash/Efficient
   (`F.scaled_dot_product_attention` по умолчанию) копит dQ атомарными сложениями;
   cuDNN-attention тоже не всегда bitwise-повторяем (редкие 1-ulp расхождения в
   `blocks.*.attn.q_proj.weight.grad`). Изолированные KDA (FLA и eager), MLP, RMSNorm,
   linear и lowbit backward повторяются бит-в-бит; полный backward без GQA-шума — 0
   отличных градиентов.
   **Фикс:** `model/gqa.py` использует FLA `fla.ops.attn.parallel_attn` для
   causal GQA на CUDA (bf16/fp16, seq>=128; Triton-ядра без атомиков, скорость как
   у flash), с fallback на `sdpa_kernel([SDPBackend.MATH])` для CPU/малых/нестандартных
   форм и на `attend_from` с маской. Проверено: два процесса 1000 шагов seed0
   после фикса дают одинаковый BPB `4.354698`, loss `8.789062` и одинаковый
   SHA-256 всех параметров (`a1b75687…`); 100-шаговый twin-прогон в одном процессе —
   все градиенты бит-в-бит (до фикса на CUDNN/Flash ловились 1-ulp расхождения
   в `blocks.{2,5,8,11}.attn.q_proj.weight.grad`).
2. **Связывание init через общий RNG-поток.** `Trainer.build` вызывает один
   `torch.manual_seed(seed)`, а `DormouseModel` рисует все параметры
   последовательно: смена `d_ffn`/числа экспертов сдвигает инициализацию всех
   последующих слоёв. **Фикс:** опционален `[train] paired_init = true`
   (`model/name_seed.py`): каждый именованный модуль (embed, blocks.N.attn/mlp,
   shared/experts.j/router/latent, format_head, attnres_loop) получает seed
   `blake2b(seed:name)` и восстанавливает ambient RNG после выхода; дефолт `false`
   не меняет существующее поведение. Параметры с одинаковым именем и формой у разных
   конфигов при одном seed совпадают бит-в-бит; dense `SwiGLU` gate/up/down при
   `paired_init=true` дополнительно берёт prefix-общие потоки (`paired_normal_`), так
   что FFN ширины 523 содержит все веса ширины 501, а не независимый розыгрыш.
3. **Оценка на heldout (выборка окон).** `heldout.bin` = 230,195 токенов; окно
   `eval_batch` = 2049 токенов (`seq_len+1`), максимум 112 неперекрывающихся окон
   (остаток 707 токенов). Окна детерминированы и не зависят от seed/модели;
   `bpb = loss / ln2 / bytes_per_token`, `bytes_per_token=2.911783` из манифеста.
   Измерено на 112 окнах (post-fix `dense_e64_l192` seed0): SD BPB по окнам
   0.1332; SE среднего: `n=16 → 0.0333`, `n=32 → 0.0235`, `n=64 → 0.0167`,
   `n=96 → 0.0136`, `n=112 → 0.0126` BPB. Гейт ±0.02 при 16 окнах внутри
   eval-шума; нужно ≥64, лучше 112. Стоимость 112 окон ≈ 6.5 s (eval_s),
   16 ≈ 0.9 s — пренебрежимо.
4. **Ступенчатая зависимость от ширины FFN (низкоразрядный dispatch).**
   `lowbit_mm.ternary_linear` молча возвращает dense-fallback, если
   `k % 16`, `out_features % 16`, для fp4 `k % 64` или `out<128 and out % 64`.
   Поэтому `d_ffn`, кратный 16/64 (напр. 512, 640), считает FFN через nvfp4
   (квантованные активации), а 501/523/619/918/939 — через dense ternary GEMM;
   у `d_ffn=528` gate/up идут nvfp4, а down — dense. Это не физика ширины, а смена
   арифметики на границе кратности; разные контроли/армы в одном экране могут
   считать FFN по-разному. Измерено: у `dense_e64_l192` F=501/523 `lowbit_calls=144000`,
   `quantiser_kernels=100000`, `gemm_share=0.1675/0.1643` (FFN dense fallback); у F=512
   (`w512_s0`, paired seed0) — `lowbit_calls=210000`, `quantiser_kernels=144000`,
   `gemm_share=0.304` (+66k вызовов, FFN через nvfp4). На той же обученной модели
   принудительно dense FFN в eval меняет BPB лишь на −0.0039 ± 0.0022 (16 окон);
   сам по себе шаг — смена арифметики FFN, а не «физика ширины». В протоколе:
   все FFN-ширины (включая `moe_expert_ffn`/`moe_latent`) в сравнении держать в
   одном классе dispatch (все кратны 64 → nvfp4; либо все нет → dense fallback;
   `528 mod 64 = 16` даёт смешанный gate/up nvfp4 + down dense — не использовать);
   либо чинить padding в `lowbit_mm` (осталось).

## Числа (после фикса, 1000 шагов, dense_small F=501)

- Детерминизм (post-fix): два одинаковых 1000-шаговых прогона seed0 совпали
  бит-в-бит: BPB 4.354698 / loss 8.789062 / SHA-256 параметров `a1b75687b7400481`.
  До фикса те же два прогона дали 4.185349 и 4.279217 (+0.094 BPB) и разные веса.
- 5 сидов 0..4 (BPB): 4.354698 / 4.182446 / 3.974388 / 4.104061 / 4.157285;
  mean 4.154576, sample SD **0.1377 BPB**, range 0.3803. Это остаточный
  seed/init шум (data order + init); eval SE (112 окон) 0.0126 — eval-шум мал.
  Одиночный seed не отличает Δ=0.02 при SD=0.138.
- Пара 501 vs 523 (seed0): default init 4.354698 vs 4.614045 → gap **+0.2593**;
  `paired_init` без prefix-FFN (только attention/embed/norm парные): 4.300507 vs
  4.076965 → gap **−0.2235** (знак перевернулся: ширина не причина, шум FFN-init).
  `paired_init` с prefix-FFN: seed0 4.060514 vs 4.111803 → gap **+0.0513**;
  seed1 4.174704 vs 4.323732 → gap **+0.1490** (mean +0.1001, SD 0.069).
  Prefix-парный init убирает большую часть разброса (±0.22–0.26), но даже
  +0.05..0.15 за 1000 шагов выше гейта 0.02: короткий экран чувствителен к
  самой ширине/оптимизационной траектории даже с CRN; гейт ±0.02 на одном
  сиде всё равно недостижим.
- Ширина 512 + paired (nvfp4 FFN): BPB 4.035354, eval dense-FFN Δ −0.003871 ± 0.002235.

## Протокол короткого экрана

1. Перед экраном убедиться, что код содержит детерминированный SDPA (`gqa.py`),
   и прогнать повтор seed0 (hash весов/BPB должны совпасть бит-в-бит).
2. Конфиг:
   ```toml
   [train]
   paired_init = true     # для сравнений конфигов с разной шириной/числом экспертов
   eval_batches = 112     # максимум для heldout.bin; 64 — минимум для SE <= 0.02
   seed = 0               # затем 1, 2 (3 сида минимум)
   ```
3. Одинаковый seed у arm и dense_small: `TokenBin` берёт окна из
   `default_rng([seed, step])`, поэтому data order парный; `paired_init=true`
   делает парным init (attention/embed/norm/shared/experts.j/router; dense FFN
   prefix-общий по ширине). Остаточный seed-шум всё равно ~0.14 BPB на один seed.
4. Оценка: `eval_batches=112` (SE 0.0126 BPB), одинаковый denominator
   (`bytes_per_token=2.911783`) и одинаковые окна у всех прогонов.
5. Гейт: `Δ = arm − dense_small` по каждому seed; PASS требует
   `mean(Δ) <= -0.02` и `|mean(Δ)| > 2*SE_seed` (SE_seed = SD(Δ)/sqrt(N)).
   Одиночный seed не вердикт; N≥3, и если SD(Δ) остаётся ~0.1–0.2 BPB,
   для различения 0.02 нужно N≈(2*SD/0.02)^2 сидов — такой short-screen
   бессмысленен; уменьшать SD (prefix paired init, длина ≥4000 шагов) или
   принимать только крупные эффекты.
6. Ширины FFN в сравнении держать в одной группе dispatch по `mod 64` (см. п.4
   выше); для dense_small к арму с шириной FFN `%64=0` брать d_ffn кратный 64 (напр.
   512), иначе арифметика FFN у контроля и арма разная.
7. Ретракция: старые результаты short-экранов (EXP-LATENTMOE-RESULT и др.),
   снятые до фикса, содержат недетерминированный шум и подлежат перепрогону;
   PASS/FAIL по одиночному seed с порогом ±0.02 не считать вердиктом.

## Что поменять в коде/конфигах

- Код: `model/gqa.py` (детерминированный FLA parallel_attn + MATH fallback),
  `model/name_seed.py` (`init_seed`, `seeded_init`, prefix `paired_normal_`),
  `train/trainer.py` (проброс `init_seed`/`paired_init`), `model/{model,block,moe}.py`
  (именованные scope, dense FFN prefix), `config.py` (`train.paired_init`), тесты
  `tests/test_paired_init.py`, `tests/test_model.py`.
- Конфиги: добавить `paired_init = true` и `eval_batches = 112` в short-screen TOML;
  по умолчанию `paired_init=false` и существующие конфиги не ломаются.
- Осталось: padding в `lowbit_mm` для произвольных FFN-ширин (либо правило кратности
  и перепрогон контролей); перепрогон всех short-результатов после фикса; 3-сидовая
  таблица для пары 501/523 и всех армов.
