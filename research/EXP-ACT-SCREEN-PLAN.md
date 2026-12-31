# EXP-ACT-SCREEN-PLAN: FFN activation screen (EXPONENT HUNT)

Дата 2026-12-22. Статус: код готов, CPU-selftest пройден, GPU-прогон не
запускался (GPU занята hbs64).

## Что реализовано

`wt-v3/research/act_screen.py` - standalone AR-экран на скелете
`tools/blockdiff_screen.py` (attention/RoPE/RMSNorm/данные/loss/расписание
скопированы, BD-ветка удалена). Без чекпоинтов, только JSON.

Модель: byte vocab 257 (256 байт + неиспользуемый MASK-слот, как в скелете),
8 слоёв, d=512, 8 голов, K=16 (bpos_emb = pos % 16), RoPE, RMSNorm,
без bias, WIN=384 (128 context + 256 target), вход AR 383 токена, скоринг
`x[:, 128:384]`. AdamW lr 1.5e-3, warmup 100, cosine до 1.5e-4, wd 0.05,
clip 1.0, bf16 autocast на CUDA, batch 32, steps 4000, seed 0.

Армы (`--arm`):

1. `swiglu`: `down(silu(gate(x)) * up(x))`, ширина `ff`.
2. `situ`: Kimi K3 eq. 12 (arXiv:2607.24653), beta1=4, beta2=25:
   `gate = beta1*tanh(g/beta1)*sigmoid(g)`, `up = beta2*tanh(u/beta2)`,
   `down(gate * up)`. Выход ограничен `|act| <= beta1*beta2 = 100`.
3. `parglu`: arXiv:2611.20663 eqs. 1-7, alpha=0.5:
   `S = alpha*H = 1024` (SwiGLU-ветка), `R = 1.5*(1-alpha)*H = 1536`
   (ветка `relu(x)^2`), выходы веток складываются:
   `down_s(silu(g)*u) + down_r(relu(r)^2)`.
   `3*d*S + 2*d*R = 3*d*H` - параметры и MACs совпадают с SwiGLU точно.
4. `softcap`: SwiGLU, softcap только на up: `down(silu(g) * beta2*tanh(u/beta2))`,
   beta2=25.

`--selftest` (CPU): сверка всех 4 формул с numpy-референсом, causal-инвариант
AR и pointwise-независимость FFN по позициям, границы SiTU (<=100) и softcap
up (<=25), точная парность параметров и FFN-MACs на конфиге ff=2048, проверка
сплита ParGLU.

`--out JSON` (алиас `--json_out`): `arm, params, ffn_macs_per_token, steps,
batch, d, layers, heads, ff, beta1, beta2, alpha, lr, wd, warmup, seed,
train_s, eval_s, heldout_nats, heldout_bpb, eval_tokens, parglu_S/R, train_log`.

## Допущения

- **Ширина и параметры.** `ff=2048` трактуется как ширина H SwiGLU-ветки
  (как в статье ParGLU). SwiGLU требует 3 матрицы, поэтому при ff=2048 все
  армы имеют 33,834,496 параметров против 25,445,888 у GELU-скелета
  blockdiff (лишняя `d*ff` проекция на слой, +8,388,608). Парность между
  всеми 4 армами точная: и параметры (33,834,496), и FFN MACs/token
  (25,165,824). AR baseline 1.7269 - это GELU-скелет 25.4M, он не
  param-matched к SwiGLU-арму; основной вывод экрана делать по ΔBPB
  относительно `--arm swiglu` этого же прогона. Для строгого ~25.4M
  прогона есть `--ff 1365`: SwiGLU 25,441,792 параметров, ParGLU S=683,
  R=1023, `3*S+2*R=4095=3*1365` точно (0.016% ниже GELU-скелета).
- **ParGLU split.** Взят точный сплит из статьи (S=H/2, R=3H/4), а не
  наивный "половина d_ffn на SwiGLU, половина на relu2": наивный дал бы
  2*d*H против 3*d*H MACs/параметров и нарушил бы парность. `parglu_widths`
  гарантирует `3*S+2*R=3*H` и для нечётного H.
- **Инициализация.** Стандартная `nn.Linear` (kaiming uniform), как в
  blockdiff-скелете; статья ParGLU использует Normal(0,0.02) для экспертов,
  здесь не менялось ради сопоставимости со скелетом. Все армы стартуют с
  одного `seed=0`; общие слои могут получить разные веса из-за разного числа
  матриц в FFN (ParGLU 5 против 3), это обычный независимый seed-per-arm.
- **Один seed (0)** на арм; шум экрана не оценён, при пограничном результате
  нужен второй seed.
- **Vocab 257**: MASK-токен не встречается в AR-целях, но строки
  embedding/head сохранены как в скелете.

## Selftest (CPU, фактический вывод)

```
$ cd /home/sehaxe/dormouse2/wt-v3
$ .venv/bin/python research/act_screen.py --selftest
selftest OK: numpy_ref_err=2.38e-07 causal_leak=0.00e+00 ffn_pointwise_leak=0.00e+00 situ_bound=100.00 softcap_up_bound=25.00 params_ff2048=33834496 ffn_macs_per_token=25165824 parglu_S_R=1024x1536 parity=exact
```

Smoke-тест train/eval на CPU (1 слой d=32 ff=64, 2 шага) прошёл, eval
601,600 токенов, JSON записан.

## Команды GPU-прогона (запускать, когда GPU освободится)

```bash
cd /home/sehaxe/dormouse2/wt-v3
.venv/bin/python research/act_screen.py --arm swiglu  --steps 4000 --batch 32 --seed 0 --log_every 200 --out research/EXP-ACT-swiglu.json
.venv/bin/python research/act_screen.py --arm situ    --steps 4000 --batch 32 --seed 0 --log_every 200 --out research/EXP-ACT-situ.json
.venv/bin/python research/act_screen.py --arm parglu  --steps 4000 --batch 32 --seed 0 --log_every 200 --out research/EXP-ACT-parglu.json
.venv/bin/python research/act_screen.py --arm softcap --steps 4000 --batch 32 --seed 0 --log_every 200 --out research/EXP-ACT-softcap.json
```

## Ожидаемое время GPU

По замеру `EXP-BLOCKDIFF-ar.json`: 4000 AR-шагов = 261.5 s train + 1.6 s
eval, 65.6 ms/step. Это ~0.073 GPU-ч на арм, 4 арма ~0.29 GPU-ч (~18 мин)
плюс загрузка данных/старт ~1 мин. ParGLU делает 5 GEMM меньшей ширины
вместо 3 при тех же MACs, ожидается близкое время (±10%); при необходимости
перемерить по `train_s` в JSON.
