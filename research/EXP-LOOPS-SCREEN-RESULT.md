# EXP-LOOPS-SCREEN-RESULT: conditioning-loop + per-token halting на 191M-классе

Дата 2026-12-26. Один GPU (RTX 5070 Ti 16 GiB) под
`flock /tmp/opencode/gpu_opt.lock`. 6 прогонов x 4000 шагов, всего ~75 GPU-мин
(плюс ожидание очереди lock). Git не коммитился; `model/loops.py`, `block.py`
не правились. Новый код: `research/loops_screen.py`.

**Вердикт: NO GO.** Ни shared-лупы с conditioning, ни per-token halting не
проходят гейты на 191M-классе. Встраивать в 650M/2B нельзя без нового дизайна.

## Протокол

- База: `research/latentmoe/e64_l192_sign_retest.toml`: 12L, d_model 768,
  12h/2kv, KDA/KDA/GQA x4, `ternary_native` + `nvfp4` (hi_precision block 0),
  LatentMoE E64 ell192 F_e384 stacked, SG-Top1 sign eta 0.05 beta 0.2,
  `attnres=false`, `loop_passes=1`.
- 4000 шагов x 8192 токенов = 32,768,000 токенов; `paired_init=true`, WSD,
  lr 1e-5, warmup 0.02, min_lr_ratio 0.1, AdamW8Bit, bf16 shadow,
  grad_checkpoint, `eval_batches=16` каждые 500 шагов, финал 64 батча.
- Heldout: `/home/sehaxe/dormouse2/train/data-eval-contract/heldout.bin`
  (131,136 токенов, bytes_per_token 4.589769, 64 окна x 2048 = 131,072
  оценённых токенов).
- 2 сида (0, 1). Commands: `research/loops_screen.py` (см. конец отчёта).
- Провенанс: прогоны шли на замороженном снапшоте `/tmp/opencode/loops_screen/snap`
  (HEAD `ed9e76d`, dirty tree). sha256 начала файла:
  model.py `3238c801...`, config.py `04b652f3...`, moe.py `e4466af5...`,
  block.py `c6944a2c...` (block.py совпадает с текущим wt-v3; остальные три
  файла текущего wt-v3 уже изменены параллельными агентами).

## Армы и параметры

| arm | total params | active params (1 проход) | active FLOPs proxy на токен | примечание |
|---|---:|---:|---:|---|
| dense 12L | 202,553,777 | 35,336,594 | 1.000x (35.34M) | контроль e64_l192 |
| shared 3 блока | 202,349,103 (-0.10%) | 12,571,515 | T1 0.356x, T2 0.590x, T4 1.058x, T8 1.995x | 3 уникальных блока `kda,kda,gqa` x E=287 экспертов, T проходов |
| halt (3 блока + головы) | 202,351,410 (+0.10%) | 12,573,822 | T4 1.058x (ideal exit depth/4) | +3 halting Linear(d->1), 2307 параметров |

Shared conditioning: в каждый проход `h <- h + x0_unit * x0_gate[p%4] + step_emb[p%4]`,
где `x0_unit = RMSNorm(x0)` (init gate 0.05), `step_emb` std 0.02, оба параметра
`(4, 768)` / `(4,)` с циклическим индексом `p % 4` (чтобы T=8 был определён одним
чекпойнтом). Per-pass CE: среднее CE по всем выполненным проходам. Depth sampling:
на каждом train-шаге детерминированно равномерно T in {1,2,3,4} (s0: 1:969, 2:1010,
3:1021, 4:1000; s1: 1:989, 2:1034, 3:1001, 4:976). KDA state сбрасывается каждый
проход. Eval T=1,2,4,8 с одного чекпойнта (чекпойнты не писались, eval в памяти).

Halt: 3 головы после проходов 1..3, `sigma=clamp(sigmoid, 1e-4, 1-1e-4)`, soft ACT:
`sum_k p_k CE_k + 0.02 * E[depth]`; CE-градиент в halt-heads идёт через
`_per_token_ce_detached`, градиент в backbone через weights `p_k.detach()` в
`chunked_loss` (точное разложение dL/dp_k = CE_k). Eval: первый проход с
накопленной суммой p >= 1-eps, eps=0.01 (дополнительно 0.05, 0.10).

## BPB (финальный 64-оконный eval, one seed per column)

| arm | seed 0 | seed 1 | mean | Δ seed0 vs dense | Δ seed1 vs dense | Δ mean |
|---|---:|---:|---:|---:|---:|---:|
| dense 12L | 2.078507 | 2.062390 | 2.070449 | 0 | 0 | 0 |
| shared T=4 | 2.139393 | 4.957817 | 3.548605 | +0.060886 | +2.895427 | +1.478157 |
| halt eps=0.01 | 2.217477 | 2.151847 | 2.184662 | +0.138970 | +0.089457 | +0.114213 |

Intermediate 16-батчевые eval в `run.jsonl` согласуются: dense 2.0882/2.0744;
shared 2.1514/4.9371; halt 2.2291/2.1628 на шаге 3999.

## Кривая quality vs T (shared, один чекпойнт)

| T | FLOPs proxy vs dense | seed0 BPB | Δ vs dense s0 | seed1 BPB | Δ vs dense s1 |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.356x | 2.143754 | +0.065247 | 2.124874 | +0.062484 |
| 2 | 0.590x | 2.135578 | +0.057071 | 2.122725 | +0.060335 |
| 4 | 1.058x | 2.139393 | +0.060886 | 4.957817 | +2.895427 |
| 8 | 1.995x | 2.158235 | +0.079728 | 5.003990 | +2.941600 |

Кривая не растёт с T: на seed0 T=2 лучше T=4 и T=8 (T=8 хуже T=2 на
+0.0227 BPB), на seed1 T=1/2 нормальные ~2.12, а T=4/8 коллапсируют до
~4.96/5.00 BPB. Dory-style test-time compute не воспроизводится.

## Halt: глубина и FLOPs

| seed | mean exit depth | depth hist | flop ratio vs T=4 | savings | BPB | Δ vs dense | Δ vs shared T=2 |
|---:|---:|---|---:|---:|---:|---:|---:|
| 0 | 2.000008 | 2: 0.999992, 3: 8e-6, 1/4: 0 | 0.5000 | 50.0% | 2.217477 | +0.138970 | +0.081899 |
| 1 | 2.000053 | 2: 0.999947, 3: 5.3e-5, 1/4: 0 | 0.5000 | 50.0% | 2.151847 | +0.089457 | +0.029122 |

Halting механически работает и стабилен по сидам: почти все токены выходят
ровно на 2-м проходе, savings 50.0% > 30%. При eps=0.05/0.10 BPB и mean depth
те же (распределение уже сосредоточено на 2). Против dense качество хуже на
+0.089..+0.139 BPB; против shared при той же глубине T=2 halt проигрывает
+0.029..+0.082 BPB, то есть сам ACT-objective/вес p добавляет деградацию.

## Гейты

1. **Shared(T) лучше dense на -0.02 BPB при равных параметрах: FAIL.**
   s0 Δ +0.0609 (T=4), s1 Δ +2.8954 (коллапс T=4); лучший T=2 всё равно
   +0.0571/+0.0603. Итог: +1.478 BPB в среднем, NO GO.
2. **Halt: -30%+ FLOPs при ΔBPB <= +0.005: FAIL.** FLOPs-часть PASS (50.0%
   savings, оба сида), качественная часть FAIL: ΔBPB vs dense +0.13897/+0.08946
   (mean +0.11421), vs shared T=4 +0.0781/+...; > +0.005 на обоих сидах.
3. **Кривая T вверх (Dory-style): FAIL.** seed0 плоская с максимумом на T=2,
   T=8 хуже; seed1 ломается на T>=4.

**Итог: NO GO / KILL для обеих гипотез в этой архитектуре.** 25M-условный PASS
из `adaptive_screen` на 191M-классе не воспроизводится: качество shared хуже
dense уже на seed0, а seed1 вскрывает нестабильность deep-pass. Halting даёт
заявленную экономию FLOPs, но ценой +0.09..+0.14 BPB.

## Риски и оговорки

- **Коллапс shared seed1 на T=4/8**: T=1/2 дают 2.1249/2.1227 BPB (норма),
  T=4/8 -> 4.9578/5.0040; промежуточные train-eval на глубине 4 тоже были
  повышены (loss 9.1..9.8 на шаге 2499/2999). Чекпойнты не писались, поэтому
  нельзя разделить (a) переполнение/дрейф conditioning (x0_gate/step_emb),
  (b) дрейф скрытого состояния за 4 прохода, (c) MoE-роутинг. Это прямой
  red flag для длинного 650M/2B прогона.
- **SG-Top1 + loop**: `config_validate.py` запрещает `moe_sg_top1` с
  `loop_passes>1` (pending router mean/margins хранят только последний pass).
  В скрине `loop_passes=1`, а 3 блока x T проходов сделаны subclass-ом
  `LoopScreenModel`. Значит router mean/margins и balance controller видят
  многопроходные данные иначе, чем dense 12L; это известный confound
  (особенно для seed1).
- **Равные параметры, но не равные FLOPs на T=4**: total params -0.10%, но
  active proxy на T=4 +5.8% из-за router E=287. T=1/2/8 отличаются по FLOPs:
  0.356x/0.590x/1.995x. Полностью равные FLOPs не достигнуты; T=4 даже дороже
  dense на 5.8%.
- **Conditioning задан вручную**: x0 gate init 0.05, step emb std 0.02,
  циклический `p % 4` для T=8 (T=8 не обучался, depth sampling только 1..4).
  Это минимальная conditioning-схема, а не Dory-подобный механизм.
- **Halt FLOPs оценка**: `mean_exit_depth / 4` это идеальная оценка сверху;
  реального пропуска вычислений (маска вышедших токенов, разреженный проход
  через attention/FFN) не было; eval считает все 4 прохода и выбирает логиты
  выхода. Halt-головы и промежуточные CE в оценку не входят.
- **Шум 2 сидов**: разброс dense между сидами 0.016 BPB; 2 сида мало для
  тонких различий, но провал shared даже на лучшем T=2 (+0.057) и halt
  (+0.089) далеко за шумом.
- **Потери/аудит**: counters.check() внутри Trainer проходил на eval-границах;
  отдельный `liveness.json` (SG controller dead/dropped/saturation, MoE load)
  для shared/halt не снимался. OOM/NaN не было; peak_gib dense 2.181,
  shared 2.371-2.372, halt 2.372.
- **Скорость скрина**: median step_s last200: dense 0.0862/0.0866 (cuda_graph),
  shared 0.1961/0.1588 (eager), halt 0.3501/0.2902 (eager). Shared медленнее
  dense в 1.8-2.3x, halt в 3.4-4.1x; это не сравнительная скорость инференса,
  а стоимость screen-прогона (eager, grad_checkpoint, 4 прохода + detached CE).

## Файлы

- `research/loops_screen.py`: модель, conditioning, per-pass CE, ACT-loss,
  eval T-кривой, selftest (`--selftest`), CLI.
  Ключевые строки: `LoopScreenModel` :100, `_run_passes` :222, `_halt_probs`
  :261, `_halt_eval_hidden` :274, `_sample_depth` :313, `loss` :330,
  `make_config` :430, `_params_total_active` :474, `run` :520, `selftest` :700.
- JSON: `research/EXP-LOOPS-{dense,shared,halt}-s{0,1}.json`.
- Логи/журналы: `/tmp/opencode/loops_screen/full_screen2.log`,
  `/tmp/opencode/loops_screen/runs/{arm}_s{seed}/run.jsonl`.
- Снапшот исходников: `/tmp/opencode/loops_screen/snap/{src,core_src,kernels_src}`
  (sha256 начала файлов см. выше).

## Команды

```bash
cd /home/sehaxe/dormouse2/wt-v3
export PYTHONPATH=/tmp/opencode/loops_screen/snap/src:/tmp/opencode/loops_screen/snap/core_src:/tmp/opencode/loops_screen/snap/kernels_src
.venv/bin/python research/loops_screen.py --selftest
for seed in 0 1; do for arm in dense shared halt; do
  flock /tmp/opencode/gpu_opt.lock .venv/bin/python research/loops_screen.py \
    --arm "$arm" --seed "$seed" --steps 4000 --final-eval-batches 64 \
    --out-dir "/tmp/opencode/loops_screen/runs/${arm}_s${seed}" --json-dir research
done; done
```
