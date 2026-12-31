# EXP-KDA-MIX-RESULT: 191M-класс, замена KDA-слоёв на MSA2-lite

Дата: 2026-12-26/27. Один GPU (RTX 5070 Ti 16 GiB) под `/tmp/opencode/gpu_opt.lock`.
20 train-прогонов: 5 arms x 2 seq x 2 seed. GPU-время ~2.5 ч (с ожиданием lock и
перезапуском handoff). Git не коммитился. Новые файлы:
`research/kda_mix_screen.py` (при прогоне sha256 `b4fa94af704b...`, после
ruff-format `70e41ca5a47d...`; изменения только форматирование),
`research/EXP-KDA-MIX-*.json` (20 файлов), этот отчёт.
`src/dormouse_train/model/msa2.py` дополнен совместимостью с вызовом из
`Block._branch`. Прогоны шли на замороженном снапшоте
`/tmp/opencode/kda_mix_screen/snap` (sha256 `msa2.py` `4252a7eb0d3c...`).
Live `msa2.py` после прогона: sha256 `0a8ad5009f11...`; отличается от снапшота
только чужим изменением `sorted=True` в `_forward_fast` (`msa2.py:1562`), наш
forward-edit на месте.

**Вердикт: KDA остаётся. Ни один MSA2-арм не быстрее и не равен контролю по
ms/step; качество в пределах шума, а `mix_half` на 8192 хуже гейта.**

## Протокол и адаптация армов

База: `research/latentmoe/e64_l192_sign_retest.toml` (12L, d_model 768,
`attn_pattern=["kda","kda","gqa"]` x4 = **8 KDA + 4 GQA**, latent MoE E64 ell192,
ternary_native + nvfp4, paired_init). В 650M-рецепте 15L = 10 KDA + 5 GQA, но
191M-прокси имеет 12L = 8 KDA + 4 GQA. Поэтому армы масштабированы на 12 слотов
(вместо 10+4 из постановки):

| arm | слоты MSA2 | KDA | GQA | MSA2 |
|---|---|---:|---:|---:|
| `control` | [] | 8 | 4 | 0 |
| `gqa_msa2` | 2,5,8,11 | 8 | 0 | 4 |
| `mix_half` | 1,4,7,10 | 4 | 4 | 4 |
| `kda_msa2` | 0,1,3,4,6,7,9,10 | 0 | 4 | 8 |
| `all_msa2` | 0..11 | 0 | 0 | 12 |

Геометрия MSA2-lite (d_model 768): shared-KV MQA Hq=3, head_dim=256, d_rope=64,
dv=192, indexer H_I=8, d_I=64, block 64, pool 4, top_k 16, 2-layer stopgrad
lookahead residual, KL coeff 0.1. Квантование слотов то же, что у базового
блока (`nvfp4` на слое 0, `ternary_native` на остальных). `Block._branch`
вызывает attention с `window` и `attn_mask`; MSA2 теперь принимает эти kwargs
и отказывает при ненулевых значениях (`msa2.py:1671`, `1691`, `1696`).

Обучение: 4000 шагов seq 2048 (`pack_docs=4`, 32.77M токенов) и 2000 шагов
seq 8192 (`pack_docs=1`, 16.38M токенов); batch 1, lr 1e-5 WSD, warmup 0.02,
min_lr_ratio 0.1, AdamW8Bit, bf16 shadow, grad_checkpoint, cuda_graph,
paired_init, eval-contract heldout (131,072 оценённых токенов: 64x2048 или
16x8192). Proof counters: `msa2_fwd` в финальном eval = n_msa2 * 8192 * steps
(напр. 262,144,000 для `kda_msa2` seq2048), `graph_replay` = 4000/2000; NaN/stop
нет.

## BPB, ms/step и FLOPs

BPB: среднее по 2 сидам (`s0/s1`); ΔBPB относительно `control` того же seq/seed.
ms/step: median `step_s` последних 200 шагов (полный train-шаг, fwd+bwd+optim,
с grad_checkpoint и KL). FLOPs/token: только attention-слои, forward,
2*M*N*K-конвенция; KDA = проекции + 4*H*d^2 delta-core, GQA и MSA2 как в
`msa2_screen.py`. State: decode-оценка при bf16 KV и fp32 KDA S; для MSA2
544 Б/токен/слой (shared c 256 + pooled index key 16), для GQA 512 Б/токен/слой,
KDA state 202,752 Б/слой константой.

### seq 2048 (4000 шагов)

| arm | BPB mean (s0/s1) | ΔBPB mean (s0/s1) | ms/step | ×ctrl | FLOPs/tok | state MiB@2048 | peak GiB |
|---|---:|---|---:|---:|---:|---:|---:|
| control | 2.064719 (2.079064/2.050374) | 0 | 89.12 | 1.00× | 61.0M | 5.55 | 2.18 |
| gqa_msa2 | 2.054638 (2.060601/2.048674) | -0.010081 (-0.018463/-0.001700) | 127.47 | 1.43× | 51.3M | 5.80 | 3.44 |
| mix_half | 2.072876 (2.105887/2.039864) | +0.008157 (+0.026823/-0.010510) | 122.28 | 1.37× | 75.1M | 9.02 | 3.43 |
| kda_msa2 | 2.052750 (2.047588/2.057912) | -0.011969 (-0.031476/+0.007538) | 147.82 | 1.66× | 89.1M | 12.50 | 4.57 |
| all_msa2 | 2.055376 (2.053198/2.057553) | -0.009343 (-0.025866/+0.007179) | 193.32 | 2.17× | 79.4M | 12.75 | 5.81 |

### seq 8192 (2000 шагов)

| arm | BPB mean (s0/s1) | ΔBPB mean (s0/s1) | ms/step | ×ctrl | FLOPs/tok | state MiB@8192 | peak GiB |
|---|---:|---|---:|---:|---:|---:|---:|
| control | 2.199657 (2.202472/2.196842) | 0 | 119.80 | 1.00× | 136.5M | 17.55 | 2.18 |
| gqa_msa2 | 2.200026 (2.208411/2.191642) | +0.000369 (+0.005939/-0.005200) | 142.30 | 1.19× | 57.6M | 18.55 | 3.47 |
| mix_half | 2.216343 (2.218283/2.214403) | +0.016686 (+0.015811/+0.017561) | 150.05 | 1.25× | 156.9M | 33.77 | 3.46 |
| kda_msa2 | 2.200366 (2.184905/2.215827) | +0.000709 (-0.017567/+0.018985) | 175.55 | 1.47× | 177.2M | 50.00 | 4.54 |
| all_msa2 | 2.193894 (2.190605/2.197184) | -0.005763 (-0.011867/+0.000342) | 190.12 | 1.59× | 98.3M | 51.00 | 5.79 |

## Гейт и разбор

Гейт: ΔBPB <= +0.01 и быстрее/равно контролю.

- **Скорость: FAIL у всех армов на обоих seq.** MSA2-замена KDA (`mix_half`,
  `kda_msa2`) медленнее на +37..+66% (2048) и +25..+47% (8192). Даже замена
  только GQA (`gqa_msa2`) медленнее на +43%/+19%.
- **Качество:** средние ΔBPB в пределах ±0.012, знак между сидами флипается
  (разброс до 0.05 BPB). `mix_half` на 8192 хуже гейта на обоих сидах
  (+0.0158/+0.0176). `kda_msa2` по среднему проходит (-0.0120/+0.0007), но
  seed1 на 8192 +0.0190; это шум, а не улучшение. `all_msa2` -0.0093/-0.0058.
- **FLOPs:** MSA2 выгоден по FLOPs только при замене GQA на длинном контексте
  (8192: 136.5M -> 57.6M у `gqa_msa2`, 98.3M у `all_msa2`). Замена KDA на MSA2
  FLOPs **увеличивает** (8192: 177.2M у `kda_msa2`, +30%). KDA дешёв по FLOPs
  (3.11M/слой) и лимитирован ядрами/латентностью, но в полном шаге всё равно
  быстрее MSA2.
- **Память:** KDA state O(1): 1.55 MiB на 8 слоёв. MSA2 KV растёт O(seq):
  all_msa2 51.0 MiB на 8192 против 17.55 MiB у контроля (2.9×), а на 32k/128k
  разрыв квадратично/линейно растёт. Пиковый training GiB: 2.18 -> 5.79 (2.65×)
  из-за residual/lookahead и KL-буферов.
- **Почему bench расходится со step:** `msa2_bench.py` мерил `kl_coeff=0` и без
  grad-checkpoint; в train-шаге `kl_coeff=0.1`, KL-луп и recompute входят в
  стоимость. Поэтому 2.15×/4.3-7.1× из bench не переносятся на train-шаг.
  Прежде чем хоронить MSA2, нужно fused/дешёвый KL-путь (или его отключение) и
  повторный замер; для KDA-слотов выигрыша нет и по FLOPs.

## Риски и оговорки

- 2 сида, 16-33M токенов: ±0.02-0.03 BPB; вывод «качество нейтрально» слабый.
- База 12L (8K+4GQA) не равна по глубине 650M (15L, 10K+5GQA); перенос на 650M
  требует отдельного 50-шагового timing.
- MSA2 не поддерживает decode positions/window/attn_mask и не имеет O(1) state;
  замена KDA ломает sleep-chunks/prefix-cache/decode-состояние до реализации
  KV/префикс-кэша.
- NIAH/retrieval проба в этом скрине не гонялась (в прошлом скрине floor 0/20).

## Файлы и строки

- `research/kda_mix_screen.py:77` - ARM_LAYERS; `:107` - residual tap для
  lookahead; `:146` - `KDAMixModel`; `:243` - KDA FLOPs; `:273` - `_layer_flops`;
  `:310` - `_state_bytes`; `:336` - `make_config`; `:412` - `run`;
  `:558` - `selftest`.
- `src/dormouse_train/model/msa2.py:1671` - `forward(x, counters, positions,
  window, attn_mask)`, отказы на `window` (`:1691`) и `attn_mask` (`:1696`).
- JSON: `research/EXP-KDA-MIX-{arm}-s{seed}-seq{seq}.json` (20 шт.).

## Команды

```bash
cd /home/sehaxe/dormouse2/wt-v3
export PYTHONPATH=src:../core/src:../dormouse-kernels/src
.venv/bin/python research/kda_mix_screen.py --selftest
.venv/bin/python -m pytest tests/test_msa2.py -q -m 'not gpu'
flock /tmp/opencode/gpu_opt.lock bash -c \
  'PYTHONPATH=src:../core/src:../dormouse-kernels/src .venv/bin/python \
   research/kda_mix_screen.py --arm kda_msa2 --seed 0 --seq 8192 --steps 2000 \
   --final-eval-batches 64'
```

## Addendum 2026-12-27: fused KL/indexer, unckpt, kl=0, вырез GQA

Новые файлы: `research/msa2_profile.py`, `research/msa2_650m_check.py`,
`configs/train600m_msa2.toml`, `configs/650m_moe_latent_{gqa,msa2}.toml`,
`research/latentmoe/e64_l192_msa2.toml`. JSON: `research/EXP-KDA-MIX-*-opt*.json`,
`*_kl0*.json`, `*_kl0_k8.json`, `*_defaults.json`, `research/EXP-MSA2-650M-*.json` (и профиль
`s /tmp/opencode/msa2_opt/profile.json`). Git не коммитился.

### Профиль train-шага (2048, k16, quantized, bf16, per MSA2 layer)

Baseline snapshot `profile.json`: fwd stages: proj_main 0.45 ms, indexer 0.84 (norm/rope/pool
+ q_i/k_i linear), scores+topk 0.17, sparse fwd+win 0.25, o_proj 0.09, KL fwd 1.02; fwd+bwd
без checkpoint 6.67 ms, с checkpoint 11.66 ms (+5.0 ms/layer, +20 ms/step на 4 слоя).
Изолированно: KL fwd+bwd 1.96 ms, indexer fwd+bwd 3.02 ms, proj fwd+bwd 1.60 ms, sparse
fwd+bwd 1.50 ms. Главные накладные: KL через PyTorch matmul+logsumexp по всем окнам,
eager norm/rope/pool индексора с materialized окнами, и recompute блока при checkpoint.

### Что срезано

- Fused KL: Triton kernels `_kl_fwd_kernel` / `_kl_bwd_dq_kernel` / `_kl_bwd_dk_kernel`
  (`src/dormouse_train/model/msa2.py:786,901,948`), autograd `_KlLossFn` (`:1389`); учитель
  и студент считаются только по выбранным top-k блокам, LSE по головам и окнам fused.
- Fused индексер: `_idx_q_norm_rope_kernel`, `_idx_k_pool_fwd_kernel`, backward dq/dk
  (`msa2.py:284,323,378,419`), `_IndexNormPoolFn` (`:1510`); вызывается из `_forward_fast`
  (`:2270`), `_idx_fast_ok` (`:2143`), `_kl_fast_ok` (`:2116`).
- Train KL select: partial block scores + `_select_blocks` вместо `_block_scores_fast`+torch.topk.
- Recompute: MSA2 attention не checkpointится (`unckpt_attn="all"`/`"msa2"`), опционально
  MLP MSA2-слоёв (`unckpt_mlp="msa2"`): `model.py:497,506,512`, `block.py:534`,
  attnres ветка `model.py:946,1056`; `kda_mix_screen.py` по умолчанию `--unckpt-attn all
  --unckpt-mlp msa2 --kl-coeff 0 --top-k auto` (`top_k=8` при seq<=4096, 16 длиннее: `:406`).
- `WRITE_WIN` теперь пишет нули в неиспользуемые слоты `-1` (`msa2.py:552-568`).
- GQA вырезан из рецептов: `ATTENTION_KINDS`+`msa2_top_k/msa2_kl_coeff` (`config.py:32,146`),
  валидация (`config_validate.py:464-489`), `Block`/`DormouseModel` (`block.py:276`,
  `model.py:182`); тесты `tests/test_msa2.py:277`, `tests/test_model.py:74,89`.

### 191M screen, seq 2048, 4000 шагов (2 сида)

| arm | ms/step s0/s1 | BPB mean (s0/s1) | Δ mean vs control | peak GiB |
|---|---:|---|---:|---:|
| control | 86.95 / 91.30 (89.12) | 2.064719 (2.079064/2.050374) | 0 | 2.18 |
| старый gqa_msa2 k16 kl0.1 | 127.45 / 127.50 | 2.054638 (2.060601/2.048674) | -0.010081 | 3.44 |
| k16 kl0 (old snapshot) | 87.8 / 87.9 | 2.059534 (2.071629/2.047440) | -0.005185 | 2.33 |
| k8 kl0.1 fused+unckpt attn | 94.4 / 93.3 | 2.052559 (2.070135/2.034983) | -0.012160 | 2.83 |
| k8 kl0.1 fused+unckpt attn+mlp | 92.40 / 95.75 | 2.044842 (2.052334/2.037349) | -0.019878 | 3.09 |
| **k8 kl0 fused+unckpt attn+mlp** | **82.40 / 86.70 (84.55)** | **2.053609 (2.057155/2.050062)** | **-0.011111** | 2.68 |

Гейт 2048 PASS на k8 kl0: 84.55 vs 89.12 ms (-5.1%), ΔBPB mean -0.0111, оба сида ≤ control.
Fused KL при 0.1 на 2048 даёт +4.7..7.4% ms (граница +5%), качество лучше (-0.012..-0.020).
kl=0 без деградации BPB на 2 сидах 2048; paper KL учит индексор, без него отбор случайный
фиксированный, долгий контекст/retrieval не проверены. Fused KL-путь оставлен рабочим
(`msa2_kl_coeff=0.1`), дефолт 0.0.

### 191M screen, seq 8192, 2000 шагов

| arm | ms/step s0/s1 | BPB mean (s0/s1) | Δ mean |
|---|---:|---|---:|
| control | 120.8 / 118.8 (119.80) | 2.199657 (2.202472/2.196842) | 0 |
| k16 kl0.1 fused+unckpt attn | 110.4 / 112.4 | 2.205641 (2.197947/2.213334) | +0.005984 |
| k16 kl0 fused+unckpt attn+mlp | 95.2 / 105.85 | 2.205438 (2.211448/2.199428) | +0.005781 |

Оба быстрее контроля (k16 kl0: -16%), BPB mean в пределах +0.01 (s0 +0.00898).

### 650M latent MoE (651.9M GQA / 653.6M MSA2, 15L=10 KDA+5 MSA2, attn_latent 192)

`configs/650m_moe_latent_{gqa,msa2}.toml`, paired_init=true, 200 шагов (lr 2e-5 WSD
на 200 шагов), eval-contract 64 батча; 50-шаговый bench.
Dense 650M `configs/train600m_run.toml` и `train600m_msa2.toml` оба OOM на 16 GiB при
графе (baseline GQA тоже), поэтому 650M проверка на latent MoE рецепте 191M-прокси.

| arm | 200-step BPB | ms/step 200 | 50-step BPB | ms/step 50 | peak GiB |
|---|---:|---:|---:|---:|---:|
| GQA (kl=0.1 baseline) | 2.655631 | 205.5 | 3.184296 | 192.65 | 6.63 |
| MSA2 kl0.1 fused+unckpt | 2.652368 | 196.8 | 3.169070 | 201.55 | 8.03 |
| MSA2 kl0 (shipped config) | 2.661224 | 184.8 | 3.160880 | 182.70 | 7.53 |

ΔBPB 200 шагов: kl0.1 -0.00326, kl0 +0.00559 (≤+0.01); 50 шагов: -0.015/-0.023.
200-шаговый median ms: MSA2 быстрее GQA на 4..10%; 50-шаговый bench шумный.

### Тесты/команды

- `pytest tests/test_msa2.py tests/test_model.py tests/test_config.py tests/test_config_keys.py
  tests/test_batch16_speed.py -q -m 'not gpu'`: 183 passed, 4 deselected.
- GPU parity `pytest tests/test_msa2.py -q -m gpu`: 4 passed (fused KL/indexer vs ref).
- `research/kda_mix_screen.py` defaults: `--arm gqa_msa2 --seed 0 --seq 2048 --steps 100`
  дал 82.35 ms, top_k=8, kl=0; `--seq 8192` дал 90.3 ms, top_k=16, kl=0.
