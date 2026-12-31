# EXP-ATTENTION-SDA — кандидат C: групповой decay (SDA group-16) в KDA

Дата 2026-12-25. Статус: **FAIL по качеству** (mean paired ΔBPB +0.0221 > +0.01),
KDA-слой быстрее в **1.38×** (graph) / 1.32× (eager). GPU-бюджет: 4 прогона
screen ~1.0 GPU-ч + microbench/smoke ~0.25 GPU-ч.

## Что изменено

- `src/dormouse_train/config.py:132`: `kda_decay_groups: int = 0` (0 = per-channel KDA,
  N>0 = N групп на голову, размер группы `head_dim/N`).
- `src/dormouse_train/config_validate.py:419-426`: `kda_decay_groups >= 0` и делит `head_dim`.
- `src/dormouse_train/model/block.py:266`: проброс `decay_groups=config.kda_decay_groups`.
- `src/dormouse_train/model/kda.py`:
  - `__init__` (494-569): `a_up: head_dim -> n_heads*G`, `a_bias (n_heads, G)`; при
    `gate_width < d_kv` burn RNG-draws, чтобы `paired_init` не сдвигал `beta/gate/proj`.
  - `_decay_work` (773-789): групповые логиты `[b,s,h,G] + bias`, broadcast на каналы.
  - `_BroadcastLogDecay` (401-418): `-softplus` на группу + broadcast; backward суммирует
    каналы группы (вместо generic `repeat_interleave` backward).
  - `_chunk_kda_grouped_fla` (419-487): FLA `chunk_kda` с bf16 `q/k/v/beta`, fp32
    log-decay, `use_gate_in_kernel=False`, `safe_gate=True`, `disable_recompute=True`,
    fp32 state; fallback на `_chunk_kda_fla` для eager/CPU.
  - `run` (641-668): для `decay_groups>0` clamp/softplus на `[b,s,h,G]`, затем broadcast
    log-decay; `_pack_fast` (753-771) отдаёт bf16 q/k/v для групповой ветки.
  - `_write` (804-812): для групповой ветки `gated` bf16 перед `proj` — уводит проекцию
    с fp32 fallback-mm (rms_norm под autocast возвращает fp32) на low-bit bf16 путь.
- `tests/test_kda.py`: 5 тестов (broadcast внутри групп, chunk==recurrent, paired_init
  alignment, отказ не-делителя, gradient `_BroadcastLogDecay`). Итог:
  `pytest tests/test_kda.py tests/test_kda_gamma.py tests/test_config.py
  tests/test_config_keys.py -q` → **157 passed, 1 skipped** (нет
  `runs/masterpiece/ckpt.pt`). ruff/mypy clean.
- Новые файлы: `research/bench_kda_group.py`, `research/attention_sda_screen.py`,
  `research/EXP-ATTENTION-SDA-bench.json`, `research/EXP-ATTENTION-SDA-{control,group16}-s{0,1}.json`.

## Microbench KDA-слоя 650M-формы (fwd+bwd, grad_ckpt, production wrappers)

Форма: d_model 1280, 20h/2kv, head_dim 64, c_lat 64, chunk 64, batch 4 × seq 2048,
bf16 shadow, ternary_native+nvfp4, checkpoint recompute. Медиана 30 репов
(`EXP-ATTENTION-SDA-bench.json`):

| arm | params/layer | eager ms | graph replay ms | speedup eager | speedup graph |
|---|---:|---:|---:|---:|---:|
| per-channel (control) | 3,737,437 | 18.867 | 17.106 | 1.00× | 1.00× |
| group-16 (G=4) | 3,659,437 | 14.302 | 12.375 | **1.319×** | **1.382×** |

Сырое FLA-ядро (без wrapper): fp32 per-channel 5.41 мс → bf16+fp32-g+safe_gate 3.68 мс
(1.47×). Гейт скорости KDA-слоя ≥1.3× выполнен (graph 1.382×; eager 1.319×).

**Важный конфаунд:** чистый групповой decay с fp32 FLA-broadcast даёт ~1.0×; ускорение
получено за счёт bf16-операндов fused FLA-пути, `safe_gate` post-scale и bf16-входа
проекции записи, включённых только для групповой ветки. Вклад самой группировки в
скорость не изолирован (и те же bf16-рычаги, вероятно, ускорят per-channel KDA).

## Screen 191M-класса

Конфиг (`research/attention_sda_screen.py`): 12 слоёв, d_model 768, 12h/2kv, head_dim 64,
d_ffn 3072, pattern `kda,kda,gqa` ×4 (8 KDA + 4 GQA), c_lat 64, chunk 64, vocab 32773,
seq_len 2048, batch 1 × pack_docs 4 = 8192 ток/шаг, ternary_native+nvfp4,
hi_precision_blocks 1, factor_bits 2, embed_rank 128, AttnRes P1 (`attnres=true`),
lr 1e-5 WSD warmup 0.02 min_ratio 0.1, paired_init=true, grad_checkpoint, cuda_graph,
bf16 shadow, AdamW8Bit, weight_average=0, param_clip=0. 4000 шагов = 32,768,000 токенов.
Eval: 16 батчей каждые 500 шагов + финальный 64-оконный heldout
(`train/data-eval-contract/heldout.bin`, 131,072 токенов, bytes_per_token 4.589769 из
манифеста). Params: control 196,108,156; group16 195,733,756 (−374,400 = 8 KDA × 46,800).

### BPB (финальный 64-оконный eval)

| arm | seed 0 | seed 1 | mean |
|---|---:|---:|---:|
| control (per-channel) | 2.769014 | 2.696315 | 2.732664 |
| group16 (G=4) | 2.736781 | 2.772792 | 2.754786 |
| paired Δ (group − control) | −0.032233 | **+0.076477** | **+0.022122** |

Гейт `ΔBPB ≤ +0.01`: **FAIL** (mean +0.0221 > +0.01; seed 0 проходит, seed 1 — нет).
Оба прогона seed 0 и seed 1 пересекают знак; разброс между seed у control 0.073 BPB
(крайне шумный режим/короткий горизонт; промежуточные 16-батчевые eval у обоих arm
после ~1500 шагов растут, финальный 64-оконный eval ниже промежуточного).
NaN/расхождений нет: graph_replay 4000/4000, peak 2.99 GiB (control) / 2.876 GiB
(group16), loss finite.

### Скорость шага screen (median step_s, последние 200 шагов)

| arm | seed 0 | seed 1 | mean |
|---|---:|---:|---:|
| control | 0.2434 с | 0.2407 с | 0.2420 с |
| group16 | 0.2222 с | 0.2271 с | 0.2247 с |
| speedup | 1.095× | 1.060× | 1.077× |

## Вердикт

**FAIL / KILL по плану кандидата C:** качественный гейт не пройден (mean paired
ΔBPB +0.0221 > +0.01); скоростной гейт KDA-слоя пройден (1.382× graph, 1.319× eager;
на шаге screen ускорение 1.08×). Причина FAIL не отнесена к самой группировке: экран
смешивает group-16 decay с bf16 fused-FLA/bf16-write путями и имеет высокий seed-шум
(2 seed, Δ меняет знак); для чистого вывода нужен 3-й seed и/или отдельный контроль
per-channel с теми же bf16-рычагами. Риск длинного контекста (2048 не проверяет 8k/256k)
и качество group-16 против per-channel не закрыты.

## Команды

```bash
cd /home/sehaxe/dormouse2/wt-v3
export PYTHONPATH=src:../core/src:../dormouse-kernels/src
flock /tmp/opencode/gpu_opt.lock bash -c '.venv/bin/python research/bench_kda_group.py --reps 30 --out research/EXP-ATTENTION-SDA-bench.json'
for seed in 0 1; do for arm in control group16; do
  flock /tmp/opencode/gpu_opt.lock bash -c \
    ".venv/bin/python research/attention_sda_screen.py --arm $arm --seed $seed --steps 4000"
done; done
```
