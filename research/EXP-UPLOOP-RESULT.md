# EXP-UPLOOP-RESULT: слой-локальный UpLoop-upcycle на 650M MoE-latent

Дата 2026-12-27. Один GPU (RTX 5070 Ti 16 GiB) под
`flock /tmp/opencode/gpu_opt.lock`. Git не коммитился. Прогоны шли на
замороженном снапшоте `/tmp/opencode/uploop/snap/src` (wt-v3 HEAD `ed9e76d`,
dirty; running tree sha `9043386522...`); код механизма и скрипт лежат в
`wt-v3` и совпадают со снапшотом (`model/loops.py`, `model/model.py`,
`research/uploop_screen.py`).

**Вердикт: NO GO.** UpLoop R=2 и R=3 хуже контроля R=1 на +0.0316 и +0.0833
BPB при цене 1.52x и 1.72x ms/шаг. Гейт (ΔBPB <= -0.02) не пройден ни одним
армом. В пост-трейн в таком виде не брать.

## Механизм

- `model/loops.py:507` `UpLoop`: hidden-wise гейты на attention и MLP
  residual-ветви для каждого выбранного слоя и каждого доп. локального прохода
  `r = 2..R`: `g^b = sigmoid(8.0 * theta^b)` (вектор длины `d_model`),
  `theta` инициализирован inverse-sigmoid так, что эффективный гейт = 0.3
  (рецепт статьи). Только новые параметры: `theta` `[L_selected, R-1, 2, d]`
  (23,040 для R=2; 46,080 для R=3). Pretrained веса не меняются: грузятся
  копией через `warm_start`, новых ключей кроме `uploop.theta` нет.
- Первый локальный проход `r=1` — исходный блок без гейтов (`D_1 = I`):
  `R=1` бит-в-бит исходная модель (CPU selftest: потеря Δ=0.0, state keys
  идентичны; R=1 не создаёт модуль `uploop`). R=2/3 на шаге 0 — это исходный
  чекпойнт + доп. проходы с гейтом 0.3.
- `model/model.py:237` строит `self.uploop` по env `DORMOUSE_UPLOOP_R`,
  `DORMOUSE_UPLOOP_LAYERS` (default `middle`: первые и последние 3 слоя не
  лупаются, как в статье; для 15L это слои 3..11 = 9 слоёв),
  `DORMOUSE_UPLOOP_GATE_INIT=0.3`. `model/model.py:957` `_attnres_block`
  принимает `gate_attn/gate_mlp` и умножает записи до `residual_add`;
  `model/model.py:1169` `run_block` локально повторяет выбранный физический
  слой R раз, передавая обновлённый running-stream в следующий проход;
  счётчик `uploop_fwd` (`model/model.py:1221`) растёт на каждом доп. проходе.
  `model/block.py` не менялся.
- Ограничения в коде: UpLoop работает только на `attnres=true`,
  `loop_passes=1`, без carry/sleep-чанков и без prelude-слоёв (иначе
  `LoudError`); `moe_sg_top1` не запрещён (см. риски).

## Чекпойнт

Взят `train/runs/pretrain_v6_moe_latent/ckpt.pt` (шаг 8199, 651,914,817
параметров; 15L d1280, KDA/KDA/GQA = 10 KDA + 5 GQA, AttnRes, MoE-latent
E64 top1, `moe_sg_top1`, ternary/nvfp4, `lowbit_backward=dw`). Он
**совместим**: `load_state_dict` в текущем wt-v3 даёт 0 missing / 0
unexpected; `allow_code_drift=True` (дерево чекпойнта `0a0879df...`,
HEAD `ed9e76d`, dirty). Этот же чекпойнт даёт init BPB 2.0576 на
eval-contract, согласуется с журналом обучения (~2.00-2.07 на 8000 шагах).
Dense `pretrain_v3_650m` не понадобился.

## Протокол скрина

- Конфиг: `train/configs/pretrain_v6_moe_latent.toml`, 8192 ток/шаг
  (batch 1 x pack_docs 4 x seq 2048); optimizer `adamw8bit`, shadow bf16,
  grad_checkpoint, param_clip 4.0; `cuda_graph=false` (eager; см. риски).
- Continue-training: 1000 шагов = 8.192M токенов, lr 1e-5 constant
  (как pretrain lr v6; 2% warmup), данные
  `data-corpus-v3/train.interleaved.bin`, seed данных 100 (свежие окна,
  не seed 7 pretrain), replicated seed 0.
- Eval: `data-eval-contract/heldout.bin` (64 окна x 2048 = 131,072 токена,
  `bytes_per_token=4.589769`); промежуточные 16 батчей на 250/500/750/1000,
  финал 64 батча (step 0 тоже 64 батча).
- Цена: выбранные 9 из 15 слоёв, блок-вызовов 15/24/33 → 1.0x/1.6x/2.2x
  номинально; фактически медиана ms/шаг 344.6 / 523.8 / 591.8 (1.52x/1.72x).

## BPB (heldout eval-contract, seed 0)

Init (step 0, 64 батча):

| R | BPB@0 | Δ vs R1 |
|---:|---:|---:|
| 1 | 2.057562 | 0 |
| 2 | 2.066868 | +0.009306 |
| 3 | 2.087242 | +0.029680 |

Continue-training 1000 шагов, lr 1e-5:

| R | @250 (16b) | @500 (16b) | @750 (16b) | финал @1000 (64b) | Δ финал vs R1 | медиана ms/шаг | mean ms/шаг | wall_s | peak GiB | uploop params |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 (контроль) | 2.0064 | 1.9476 | 1.9132 | **1.877870** | 0 | 344.6 | 349.9 | 388.0 | 7.35 | 0 |
| 2 | 2.0913 | 2.0520 | 1.9522 | **1.909463** | **+0.031593** | 523.8 | 533.5 | 553.3 | 8.17 | 23,040 |
| 3 | 2.1508 | 1.9918 | 1.9823 | **1.961134** | **+0.083264** | 591.8 | 609.95 | 662.2 | 9.34 | 46,080 |

Гейт: R=2/3 должны быть лучше контроля на ΔBPB <= -0.02; они хуже на
+0.0316/+0.0833 при 1.5x/1.7x времени. **NO GO.**

Гейты после 1000 шагов практически не сдвинулись с init 0.30:
R=2 `gate_mean_all=0.2986` (attn 0.2932, mlp 0.3040; min 0.0385, max 0.5898),
R=3 `gate_mean_all=0.3012` (attn 0.3003, mlp 0.3022; min 0.0268, max 0.6234),
`theta_mean` -0.1075/-0.1057 против init -0.1060. При lr=1e-5 за 1000 шагов
гейты по сути заморожены на 0.3; модель не может ослабить лишние проходы.

## Риски и почему могло не сработать

1. **Гейты заморожены**: lr 1e-5 x 1000 шагов даёт |Δtheta| ~1e-3,
   эффективный гейт остаётся ~0.3. В статье SFT 3000 шагов, Muon, стадийный
   curriculum R1->2->3->4 (шаги 300/700/1000) и depth-aware loss
   (λ_int=0.3, λ_imp=5.0, margin 0.05, intermediate supervision); в скрине
   этого нет, только финальный CE. R=2/3 уже на шаге 0 хуже на +0.009/+0.030.
2. **SG-Top1 не рассчитан на несколько вызовов слоя за forward**: в
   `model.py` `loop_passes>1` с `moe_sg_top1` прямо запрещён, потому что
   `pending_router_mean`/`_pending_margins` хранят только последний проход
   (а `pending_hits` суммирует все). UpLoop вызывает MoE-блок R раз, и
   роутерный контроллер видит только последний локальный проход; это
   потенциальный конфаундер и отдельный риск для продакшена (нужно либо
   запретить, либо усреднять pending по проходам).
3. **AttnRes семантика**: локальный повтор идёт через AttnRes depth-mix
   (`v0,v1,running`), а не через чистый residual-поток как в статье; на
   начале все слои читают mix, поэтому повтор — это повтор блока в его
   feature space, но не классическая residual-рекурсия. На 650M MoE-latent
   это могло как помочь, так и навредить.
4. **Один сид**: seed 1 не запускался — очередь GPU-lock (~40 мин ожидания
   перед стартом) и явный NO GO на R=2/R=3; отрыв R=2 +0.0316 уже за
   порогом -0.02, но для строгого утверждения нужен второй сид.
5. **Eager без CUDA graph**: ms/шаг включают eager-overhead; для продакшена
   нужны graph-путь и `_report_replay` для счётчика `uploop_fwd`. Относительное
   время R2/R3 выше из-за повторных вызовов блоков; на R=3 измеренное 1.72x
   меньше номинальных 2.2x (latency скрыта в общем шаге).
6. Перед выводами в пост-трейн проверять на dense v3 (без SG-Top1) и/или с
   отдельным lr для `uploop.theta` (напр. 1e-3), curriculum и depth-aware
   loss; текущий результат закрывает только этот рецепт (R fixed, lr 1e-5,
   1000 шагов, v6 MoE-latent).

## Файлы

- Механизм: `wt-v3/src/dormouse_train/model/loops.py:472` (`parse_uploop_layers`),
  `:507` (`UpLoop`); `wt-v3/src/dormouse_train/model/model.py:237` (сборка по
  env), `:957` (`_attnres_block`, гейты `:1096`/`:1123`), `:1169` (`run_block`,
  `:1190` повтор, `:1221` счётчик `uploop_fwd`), `:395` arming счётчика.
- Скрин: `wt-v3/research/uploop_screen.py` (363 строки; `--init-eval-only`,
  `--r`, `--seed`, `--steps`, env `DORMOUSE_UPLOOP_R/LAYERS/GATE_INIT`).
- Результаты: `wt-v3/research/EXP-UPLOOP-R{1,2,3}-s0.json`,
  `EXP-UPLOOP-init-s0.json`, этот отчёт.
- Команда прогона (под lock):
  `PYTHONPATH=/tmp/opencode/uploop/snap/src:../core/src:../dormouse-kernels/src
  /home/sehaxe/dormouse2/wt-v3/.venv/bin/python research/uploop_screen.py
  --r {1,2,3} --seed 0 --steps 1000 --eval-every 250 --eval-batches 16
  --final-eval-batches 64`.
