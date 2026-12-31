# PRETRAIN-V3-PLAN: 650M AttnRes P1 на Corpus v3

**Дата:** 2026-12-22. **Статус:** данные и конфиг готовы, валидация пройдена, запуск блокирован диском (и занятой GPU). GPU не трогал, git не коммитил, ничего не удалял.

## 1. Интерлив-поток (готов)

| что | значение |
|---|---|
| файл | `/home/sehaxe/dormouse2/train/data-corpus-v3/train.interleaved.bin` |
| токены / байты | 550,026,489 / 1,100,052,978 (uint16) |
| sha256 | `3aeeabbcbe015c2b156e005b7e0ecae4977b6dc1ce7205428dd4b6f2061a1e83` |
| манифест | `train.interleaved.bin.json` (721,116 B), sha256 `2fa9d3315adc9746ba4692e721e2a8426d267256c836d10e15aab8d4930238ee` |
| скрипт | `/home/sehaxe/dormouse2/train/tools/build_pretrain_v3_stream.py` |
| seed / block | 7 / 1024 токена, 537,140 блоков, 10 источников |
| sha256 манифеста источника | `source_manifest_sha256` записан в манифесте |

Порядок: все блоки 10 компонентов (source-major, хвостовой блок последний) перемешаны одним `numpy.random.default_rng(7).permutation(537140)`; источник каждого блока лежит в манифесте `block_sources_b64` (base64 uint8, 716 KB). Каждый токен всех 10 bin использован ровно один раз, без wrap и дублей.

Веса (сумма 100): web 15, rus 6, math_openmath 19, math_openr1 9, math_finemath 5, code 16, wiki 12, cosmopedia 10, chat 4, agent 4.
Фактические доли: сумма `1.000000000000`; max |achieved - target| = `1.901e-05` (0.0019 п.п., источник: расхождение фактических размеров компонентов v3 из MANIFEST.json).
Проверки: `check_manifest(..., tokenizer=tokenizer32k_special.json)` → `ok=True`, violations `()`.
Все токены в словаре: max id `32771` < 32773, bad=0; спец-токены совпали с суммой компонентов: 32768=59,619, 32769=78,542, 32770=523,487, 32771=19,899, retired 32772=0.
Спот-чек 113/537,140 блоков (включая первые/последние 3) против источников: exact; все 10 курсоров дошли ровно до конца.

Диск: до записи свободно 2.330 GB (2,279,220 KiB) > 1.100 GB bin + 0.5 GB запас, поэтому полный bin записан. После записи свободно 1.2 GB (`1199684 KiB`). В скрипте есть `--dry-run` и отказ писать при free < размер + 500 MB.
Воспроизведение: `cd /home/sehaxe/dormouse2/train && PYTHONPATH=src:../core/src .venv/bin/python tools/build_pretrain_v3_stream.py --dry-run` (файл уже существует, повторно откажет по overwrite).

## 2. Конфиг (готов)

`/home/sehaxe/dormouse2/train/configs/pretrain_v3_650m.toml`, sha256 `4d5e759e9ad80a902990ed4a5f7516d4b14120c2a1061313212db6a80dcebff4`.

- Архитектура: как `wt-phase0-snap/configs/lr2e5/attnres_2e5n.toml` (L15, d1280, 20/2 голов, d_ffn 5120, vocab 32773, seq_len 2048, kda/kda/gqa, ternary_native, nvfp4, hi_precision_blocks 1, embed_rank 128, moe_experts/shared 1 capacity, loop_passes 1, `attnres=true`, activation_store bf16).
- Параметров: **659,547,023** (`DormouseModel` на meta; AttnRes добавляет 9,908,480 к plain 649,638,543; комментарий 649M в attnres_2e5n устарел).
- Данные: train = `data-corpus-v3/train.interleaved.bin`; heldout = `data-eval-contract/heldout.bin` (131,136 ток, 64 окна, манифест ok); tokenizer = `tokenizer32k_special.json` (32,773).
- Бюджет: `tokens = 550,027,264` = **67,142 шага × 8,192** (batch 1 × seq_len 2048 × pack_docs 4). В корпусе 550,026,489 токенов, т.е. +775 токенов округления до шага (0.00014%); `TokenBin` сэмплит окна с возвращением, так что это полная эпоха. При буквальном 550,026,489 тренер даёт 67,141 шаг.
- LR: 2e-5, warmup 0.02, wsd, min_lr_ratio 0.1, seed 7, grad_clip 1.0, param_clip 4.0/0.99.
- Eval: eval_every 500 (134 эвала), eval_batches 16 (32,784 токена из heldout). BPB берёт bytes_per_token 4.589769 из heldout.bin.json; `train.bytes_per_token = 3.750708939038025` (взвешенный по токенам bpt компонентов v3).
- `cuda_graph = true`: тот же 650M-стек проверен `train600m_run` (cuda_graph=true) и `attnres_2e5n` (4000 шагов, cuda_graph=true, peak 8.596 GiB).
- `weight_average = 0.0` (EMA отключена: в Phase0 650M не влезала вместе с копией весов; экономит ~1.3 GB резидента). Сохранение чекпойнта остаётся: ckpt_every 1000, один rolling ckpt.pt, ~15 мин шагов между сохранениями.
- `max_file_mb = 220` как в attnres_2e5n (та же модель проходила).

## 3. Валидация (без GPU)

Дерево-источник: `wt-phase0-snap/src` (именно оно запускало attnres_2e5n и содержит поле `attnres`), интерпретатор `wt-v3/.venv/bin/python`, как в `run_lr2e5.sh`. В текущем `/home/sehaxe/dormouse2/train/src` поля `attnres` нет: его loader отвергнет ключ. Конфиг провалидирован в phase0-дереве; для запуска из train нужен PYTHONPATH phase0 или порт attnres в train/src.

- `load_config` + `validate`: ok; attnres=True, vocab=32773, lr=2e-05; `Trainer.step_budget()=67142`; weight_average=0.0; cuda_graph=True; params=659,547,023.
- `python -m dormouse_train.cli preflight --config configs/pretrain_v3_650m.toml --yes`: exit 2, единственные отказы:
  - `disk at out has 1.2 GB, under 20 GB`
  - `disk under the data paths has 1.2 GB, under 20 GB`
  В выводе: vocab 32,773 vs tokenizer 32,773 (match), corpus train и heldout manifest ok, gpu claim: `2847890 1797970142 /home/sehaxe/dormouse2/wt-v3/research/sgtop1/runs/e128_s1_qb_rm02` (SG-Top1, GPU не трогал).
- `ruff check` и `ruff format --check` новых файлов: проходят.

## 4. Время

550,026,489 токенов:
- при 9,100 tok/s: 60,442 s = **16.8 ч** (оценка задачи);
- Phase0 `attnres_2e5n` измерено: 32,768,000 ток за 4797.2 s wall = **6,831 tok/s** (включая eval_every=250), последние шаги ~7,354 tok/s → **21-22.4 ч** при eval_every=500. Планировать ~22 ч.

## 5. Диск-блокер и кандидаты на очистку (НЕ удалял)

Сейчас `/home`: avail 1.2 GB (1,199,684 KiB, 100% used). Чекпойнт 650M: файл ~2.6 GB (факт `attnres_2e5n/ckpt.pt` = 2,622,939,915 B), атомарная запись даёт пик ~5.2 GB (оценка `train600m_run.toml`). Нужно минимум ~5.2 GB + запас; preflight-гейт требует 20 GB на out и data. Запуск без очистки невозможен.

Крупные кандидаты (размер, mtime; решение владельца):
- `/home/sehaxe/dormouse2/qwen4` 31 GB (2026-12-20)
- `/home/sehaxe/dormouse2/train/runs` 16 GB: dense2 4.1 GB, sft_agent_clean 2.7 GB, train138m 1.2 GB, sft_posttrain_fix3 1.1 GB, sft_posttrain_full_r2 1.1 GB, verified_value 796 MB, cont_v1_init.pt 731 MB, selfhparams 681 MB, sft_format 404 MB, capacity 348 MB, niah_fix 340 MB, nongemm 268 MB
- `/home/sehaxe/dormouse2/wt-phase0-snap/runs` 4.9 GB (включая attnres_2e5n/ckpt.pt 2.6 GB)
- `/home/sehaxe/dormouse2/train-frozen` 3.7 GB (2026-12-10)
- `/home/sehaxe/dormouse2/webcam-lab` 2.9 GB (2026-12-20)
- `/home/sehaxe/dormouse2/train-rows` 1.1 GB (2026-12-18)
- `/home/sehaxe/.cache`: android-sdk 5.6 GB (11-08), cuda-venv 5.3 GB (11-24), bulb-recipes-wave3 3.5 GB (12-14), bulb-recipes-wave2 3.1 GB (12-14), android-ndk 2.4 GB (11-08)

## 6. Команды запуска (не выполнялись)

```bash
# 0) освободить диск (>=20 GB свободно) и дождаться, пока освободится GPU (сейчас claim SG-Top1)
df --output=avail /home

cd /home/sehaxe/dormouse2/train

# 1) preflight обязан пройти без refusals
PYTHONPATH=/home/sehaxe/dormouse2/wt-phase0-snap/src:/home/sehaxe/dormouse2/core/src \
  /home/sehaxe/dormouse2/wt-v3/.venv/bin/python -m dormouse_train.cli preflight \
  --config configs/pretrain_v3_650m.toml --yes

# 2) полный претрейн (ожидание ~21-22 ч)
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=/home/sehaxe/dormouse2/wt-phase0-snap/src:/home/sehaxe/dormouse2/core/src \
  /home/sehaxe/dormouse2/wt-v3/.venv/bin/python -m dormouse_train.cli train \
  --config configs/pretrain_v3_650m.toml
# resume: добавить --resume; журнал: runs/pretrain_v3_650m/run.jsonl (dorm-train health/status)
```

## 7. Что осталось

1. Освободить диск под чекпойнт (>=20 GB по гейту preflight; минимум ~5.2 GB на пик сохранения). Ничего не удалено.
2. Освободить GPU (SG-Top1 держит claim) и прогнать preflight до exit 0.
3. Запустить по команде выше. GPU-смоук не делал (задача запрещает трогать GPU); первый шаг проверит MissingReport/counters на месте.
4. Учесть: запускать надо кодом `wt-phase0-snap/src` (или сначала перенести поддержку `attnres` в `train/src`); конфиг лежит в `train/configs/pretrain_v3_650m.toml`, артефакты не закоммичены (untracked).
5. Опционально: `dorm-train doctor --config ...` и `eval` после первого чекпойнта; при желании EMA вернуть после освобождения памяти (weight_average > 0, минимум 0.995 с запасом ~1.3 GB).
