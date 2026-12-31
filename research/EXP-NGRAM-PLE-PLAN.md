# EXP-NGRAM-PLE-PLAN: per-layer hashed n-gram embeddings + per-channel gates (EXPONENT HUNT)

Дата 2026-12-22. Статус: код готов, CPU-selftest и smoke train/eval пройдены,
GPU-прогон не запускался (GPU занята adaptive screen + SG-Top1 диагностикой).
Диск: только JSON (~КБ), без чекпоинтов.

Основа: arXiv:2612.13575 "Many Sites, Rich Gates: Scaling LLMs with Per-Layer
N-gram Embeddings" (David Tarjan; abstract и разделы 4.2/4.4 прочитаны через
arxiv MCP). Заявка статьи: N-gram PLE даёт +5.4 п. downstream над dense 1B
(Engram +0.7); на 1B MoE с 4B таблиц +3.5 (Engram +1.3). Аблации: чтение
таблиц на многих слоях, per-channel гейт по hidden state, n-gram ключи.
Таблицы в статье обучаются Lion с 5x lr backbone без weight decay; read-out
статьи: `RMSNorm(W_o(GELU(W_g h) * (tau + c)/sqrt(2)))`, `h += y`, где tau -
конкатенация unigram+hashed bigram/trigram.

## Гипотеза

Большая таблица n-gram эмбеддингов, читаемая на каждом слое через
контекстный per-channel гейт, даёт ёмкость без пропорционального роста FLOPs
(лукап строки — память, не MACs; таблицы статичны/на SSD). На байтовом LM
8L d512 ff2048 (SwiGLU dense 33.83M параметров) PLE должен снизить BPB
относительно dense при почти тех же активных FLOPs.

## Реализация

`wt-v3/research/ngram_ple_screen.py` — standalone экран на скелете
`act_screen.py` (attention/RoPE/RMSNorm/данные/loss/расписание скопированы).
Dense-арм по инициализации и RNG-потоку точно совпадает с
`act_screen.py --arm swiglu` (проверено: state_dict при seed 0 совпал с
точностью 0.0).

Модель: byte vocab 257 (MASK-слот не встречается), 8 слоёв, d=512, 8 голов,
ff=2048, SwiGLU, K=16 (bpos = pos % 16), RoPE, RMSNorm, без bias, WIN=384
(128 context + 256 target), вход AR 383, скоринг `x[:, 128:384]`. AdamW
lr 1.5e-3, warmup 100, cosine до 1.5e-4, wd 0.05, clip 1.0, bf16 autocast на
CUDA, batch 32, steps 4000, seed 0. Heldout contract: 601,600 target токенов.

Армы:

- `dense`: SwiGLU baseline, 33,834,496 параметров (как `act_screen --arm swiglu`,
  `EXP-ACT-swiglu.json` = 1.7144 BPB, seed 1 = 1.7087).
- `ple`: в каждый слой (после FFN-остатка) добавлен PLE-модуль:
  - ключ: `key_t = hash(tokens[t-n+1..t]) = (...((tok*1_000_003)+tok'...) mod rows)`,
    слева паддинг `PAD_ID=256` (MASK-слот); окно строго из прошлого/текущего,
    ключи считаются один раз на forward и общие для всех слоёв;
  - таблица: `rows x d` на слой (default 65536x512 = 33,554,432 параметров на слой,
    268,435,456 на 8 слоёв), init N(0, `--ple-init-std`=0.02);
  - гейт: `g = sigmoid(W_g * LN(h))` (LayerNorm affine + Linear d->d без bias),
    per-channel, от post-layer hidden `h`;
  - выход: `h += g * table[key]`; при `--gate none`: `h += table[key]`.

Флаги: `--ple-rows` (65536), `--n` (4; рабочий диапазон 3-5), `--gate
{sigmoid,none}`, `--ple-frozen-table`/`--ple-static-table` (таблица
`requires_grad=False`, без обучения), `--ple-shuffle-key` (фиксированная
случайная перестановка hash-бакетов), `--ple-table-lr-mult` (5.0, wd таблицы 0),
`--ple-init-std` (0.02).

Параметры/FLOPs (default): dense 33,834,496 (trainable 33,834,496);
ple 304,375,296 (backbone 33,834,496 + table 268,435,456 + gate 2,105,344 =
8*(512*512 + 2*512)); ple frozen: trainable 35,939,840, static 268,435,456;
ple gate=none: 302,269,952. Активные MACs/token: dense 33,554,432
(qkv+proj+ffn), ple 35,651,584 (+2,097,152 = +6.25% на gate), gate=none
33,554,432. Активные FLOPs ~2*MACs: dense 67.11M, ple 71.30M (attention
O(L^2) и lookup в оценку не входят, одинаковы/0). Чтение таблицы:
8 слоёв * 512 * 4B = 16,384 B/token fp32.

## Гейт

Baseline dense 8L = BPB_dense (ожидание ~1.7144 при seed 0, т.е. совпадение с
`EXP-ACT-swiglu.json`; seed-разброс swiglu 0.0057 BPB).

- **PASS:** `ple_bpb <= dense_bpb - 0.03` (при равных активных FLOPs, которые
  проверяются по `active_macs_per_token`: PLE с sigmoid-гейтом имеет +6.25%
  активных MACs; если нужен строго равный FLOPs — использовать `--gate none`
  или учитывать +6.25%).
- **KILL:** `dBPB = dense_bpb - ple_bpb < 0.03` (т.е. улучшение меньше 0.03;
  порог 0.03 ~ 5 сигм seed-шума 0.0057; пограничный результат 0.02-0.04 —
  повторить на seed 1).

Контроли:
1. `--ple-frozen-table`: случайная таблица без обучения (гейты и backbone
   обучаются) — проверяет, что выигрыш не от случайных признаков/гейтов самих
   по себе. Ожидание: BPB около dense (табличные признаки с std 0.02 малы и
   не подстраиваются).
2. `--ple-shuffle-key`: фиксированная случайная перестановка hash-бакетов.
   Замечание: для обучаемой таблицы фиксированная перестановка строк — это
   relabeling-инвариант (математически эквивалентно переименованию строк,
   ожидание dBPB=0); для случайной i.i.d. таблицы — тоже distribution-инвариант.
   Поэтому содержательный негативный контроль — именно frozen table
   (и опционально `--gate none` как аблация гейта).
3. Опционально `--gate none`: ёмкость без +6.25% FLOPs гейта; если PLE без
   гейта тоже выигрывает, это чистая ёмкость; если гейт нужен — только
   sigmoid-арм проходит.

## Selftest (CPU, фактический вывод)

```
$ cd /home/sehaxe/dormouse2/wt-v3
$ .venv/bin/python research/ngram_ple_screen.py --selftest
selftest OK: ngram_key_err=0 ple_ref_err=2.38e-07 causal_leak=0.00e+00 gate_range=(0.182,0.830) gate_std=0.139 grads=all_trainable_nonzero frozen_table_grad=none params_dense=33834496 params_ple=304375296 params_ple_frozen_static=268435456 params_ple_nogate=302269952 active_macs_dense=33554432 active_macs_ple=35651584 table_bytes_per_tok=16384
```

Что проверено:
- `ngram_keys` vs python-референс для n=3,4,5 и rows=37/65536 (падинг на
  левом краю), смена токена в t меняет ключи только в [t, t+n-1], перестановка
  hash применяется после хеша;
- PLE forward vs numpy-референс для `gate=sigmoid` и `gate=none` (err 2.38e-07),
  гейт в (0,1) и различается по каналам (std 0.139);
- causality: dense и ple (sigmoid/none) — подмена суффикса с позиции 100 не
  меняет логиты <100 (leak 0.0);
- градиенты: у trainable PLE (table/norm/gate/backbone) все град ненулевые,
  table-градиент разреженный; frozen table: `requires_grad=False`, `grad=None`,
  исключена из optimizer, гейты/backbone градятся; table-группа без wd и с
  lr_mult=5;
- парность параметров/активных MACs на default-конфиге: dense 33,834,496;
  ple 304,375,296; frozen static 268,435,456; nogate 302,269,952; active MACs
  33,554,432 vs 35,651,584; table bytes 16,384/token;
- dense state_dict при seed 0 точно совпадает с `act_screen.py --arm swiglu`.

Smoke train/eval на CPU (d=32, L=1, 4 головы, ff=64, rows=64, n=3, 2 шага,
batch 2, device cpu, eval_batch 256; полный heldout 601,600 токенов): dense,
ple и ple-frozen прошли, eval_s 0.7-0.8 c, JSON записаны (в `/tmp/opencode`).
`eval_tokens=601600` подтверждено.

## Команды GPU-прогона (когда GPU освободится)

```bash
cd /home/sehaxe/dormouse2/wt-v3
.venv/bin/python research/ngram_ple_screen.py --arm dense --steps 4000 --batch 32 --seed 0 --log_every 200 --out research/EXP-NGRAM-PLE-dense.json
.venv/bin/python research/ngram_ple_screen.py --arm ple --ple-rows 65536 --n 4 --gate sigmoid --steps 4000 --batch 32 --seed 0 --log_every 200 --out research/EXP-NGRAM-PLE-ple-n4.json
.venv/bin/python research/ngram_ple_screen.py --arm ple --ple-frozen-table --ple-rows 65536 --n 4 --gate sigmoid --steps 4000 --batch 32 --seed 0 --log_every 200 --out research/EXP-NGRAM-PLE-frozen.json
.venv/bin/python research/ngram_ple_screen.py --arm ple --ple-shuffle-key --ple-rows 65536 --n 4 --gate sigmoid --steps 4000 --batch 32 --seed 0 --log_every 200 --out research/EXP-NGRAM-PLE-shuffled.json
```

Опционально (в пределах бюджета/при запасе): `--gate none` (равные FLOPs,
аблация гейта), `--n 3` / `--n 5` (сетка порядка n-грамм), `--seed 1` для
пограничного случая.

## Оценка GPU-ч и памяти

По `EXP-BLOCKDIFF-ar.json` 4000 AR-шагов 8L: 261.5 s train + 1.6 s eval =
0.073 GPU-ч; фактический `EXP-ACT-swiglu` ~304 s ~0.085 GPU-ч. PLE добавляет
лукап + gate GEMM (+6.25% MACs) и, для trainable-таблицы, плотный AdamW по
268M параметров каждый шаг (lazy-обновление не реализовано; в статье lazy-
обновление таблиц в пределах 0.002 BPB).

- dense: 0.075-0.085
- ple (trainable table): 0.09-0.11
- ple frozen table: 0.08-0.09
- ple shuffled key: 0.09-0.11

Итого 4 core-арма ~0.33-0.40 GPU-ч; с `--gate none` и/или `--n 3/5` —
0.42-0.51 GPU-ч, т.е. 0.3-0.5 GPU-ч в рамках задачи. Память trainable PLE:
веса 1.22 GB fp32 + грады 1.22 GB + AdamW состояния ~2.44 GB ≈ 4.9 GB
(плюс активации, little); frozen table: веса 1.22 GB + грады/AdamW для 35.9M
≈ 0.6 GB. Данные `train.bytes` 1.19 GB уже на диске; пишутся только JSON.

## Допущения

- **Упрощение статьи:** один порядок n-грамм (один rolling hash на слой-таблицу)
  вместо конкатенации unigram+bigram+trigram; пер-layer таблицы независимы
  (в статье общий hash и contiguous layout по слоям); read-out упрощён до
  `h += sigma(W_g LN(h)) * E[key]` (без `W_o`, RMSNorm-readout, context path
  `c_t` и точного unigram-слота; гейт sigmoid вместо GELU из статьи).
- **Byte vocab:** токены 0..255 без сжатия словаря; PAD_ID=256 (MASK-слот,
  в байтовых данных не встречается) используется для left padding ключей.
- **Таблица trainable по умолчанию:** AdamW lr 5x backbone, wd 0 (в статье
  Lion 5x, no wd; 0.9x там в пределах 0.002); `--ple-frozen-table` даёт
  static-режим (SSD-подобный, без градиента/AdamW). Вес таблицы не входит
  в clip-норму отдельно (clip по всем trainable параметрам, как обычно).
- **FLOPs:** `active_macs_per_token` = qkv+proj+ffn+ple.gate linear weights
  (1 MAC/param/token), `active_flops_per_token_est = 2*MACs`; attention
  O(L^2), embedding/head и сам lookup не входят. PLE с sigmoid-гейтом дороже
  dense на 6.25% активных MACs; table lookup — память (16 KB/token fp32).
- **Один seed:** seed 0; шум seed для swiglu 0.0057 BPB учтён порогом 0.03.
- **Eval/train contract:** те же данные, окно 128+256, heldout 601,600
  токенов; PLE-таблица не чекпоинтится, JSON содержит train_log и все метрики.
- **Потенциальный риск:** при std=0.02 вклад PLE в начале мал; AdamW
  масштаб-инвариантен, но если PLE не выигрывает, перед вердиктом проверить
  `--ple-init-std 0.1/1.0` и `--gate none` (в рамках retry-политики).
