# EXP-MSA2-RESULT: 191M-класс, замена GQA на MSA2-lite (sparse block attention)

Дата: 2026-12-26. Один GPU (RTX 5070 Ti 16 GiB) под `/tmp/opencode/gpu_opt.lock`.
Прогоны: 12 train + 4 bench. GPU-время: ~75 мин train, ~1 мин bench, остальное
ожидание lock. Git не коммитился. Новые файлы:
`src/dormouse_train/model/msa2.py` (sha256 `b14a98c8e731a5e1...`),
`research/msa2_screen.py` (sha256 `7b53fcbd57a85b1d...`),
JSON `research/EXP-MSA2-*.json`.

**Вердикт: качество на уровне шума, скоростной гейт FAIL.**
Средний paired ΔBPB в пределах +0.01 на 2048 и 8192, но знак меняется между
сидами (seed0 хуже на +0.024/+0.013, seed1 лучше на -0.018/-0.018); на 8192
средний Δ не лучше dense. Скорость attention (eval fwd, bf16): после
оптимизации 0.65× на 8192 (k=16) и 1.62× на 32768 (k=16); ×2+ достигается
только на 32768 при k=8 (2.13×). Retrieval-проба упёрлась в floor 0/20 у всех
армов. Нужны: fused main-attention kernel и больше сидов (или longer run).

## Протокол

- База: `research/latentmoe/e64_l192_sign_retest.toml` (12L, d_model 768,
  KDA/KDA/GQA x4 = 8 KDA + 4 GQA, LatentMoE E64 ell192, ternary_native +
  nvfp4, paired_init).
- В базе 4 GQA-слота, не 5: армы `dense` (4 GQA), `msa2` (4 MSA2-lite),
  `hybrid` (GQA на блоках 2,5 + MSA2-lite на 8,11: 2 dense + 2 sparse вместо
  «2 dense + 3 MSA2-lite»).
- Геометрия MSA2-lite, масштабированная на d_model 768: shared-KV MQA Hq=3
  (d_model/256, аналог Hq=5 при d_model 1280), dh=256, d_R=64, dv=192,
  d_kv=768; Q 768->768, K_shared 768->256 (c), V=c[64:] (192), O 576->768;
  индексер H_I=8, d_I=64, Q_I 768->512, K_I 768->64.
- Индексер: stopgrad(pre-MoE residual слоя n-2) -> RMSNorm -> Q_I/K_I ->
  RMSNorm -> RoPE -> 4x learned Softmax Pool с probe-вектором (окна 4,
  выровнены по блокам 64); score блока = max по головам и pooled-ключам;
  top-k 16 = 1024 токена (+ локальный блок, causal внутри него). Селект
  общий на 64-токенный query block (в paper Top-k на токен; упрощение для
  gather-fallback).
- KL: window-level (paper Eqs. 12, 18), teacher = group-averaged main только
  по выбранным прошлым блокам (локальный исключён), student пулит ключи до
  softmax, общий LSE по H_I головам и окнам; H_I>H_q: индекс-голова h
  дистиллирует main-голову h%3; stopgrad входа и teacher.
- Параметры: dense 202,553,777; msa2 203,733,685 (+1,179,908 = 4 слоя x
  +294,977); hybrid 203,143,731 (+589,954). MSA2-слой 1,671,232 парам.
  против GQA 1,376,256 (+0.295M, +21.4%).
- Обучение: 4000 шагов seq 2048 (pack_docs 4 = 8192 ток/шаг, 32.77M ток) и
  2000 шагов seq 8192 (pack_docs 1 = 8192 ток/шаг, 16.38M ток; при 8192
  бюджет вдвое меньше, абсолютные BPB между seq не сравнивать). lr 1e-5 WSD,
  warmup 0.02, min_lr_ratio 0.1, AdamW8Bit, bf16 shadow, grad_checkpoint,
  cuda_graph, paired_init, eval-contract
  `/home/sehaxe/dormouse2/train/data-eval-contract/heldout.bin`
  (bytes_per_token 4.589769, 131,072 оценённых токенов: 64x2048 или 16x8192).
- Провенанс: train-прогоны шли на замороженном снапшоте
  `/tmp/opencode/msa2_screen/snap` (копия снапшота loops_screen, HEAD
  `ed9e76dc`) с reference-версией `msa2.py` (sha256 `5083a39dc0093db4...`:
  PyTorch gather+mask, без fused-индексера и SDPA). Live `msa2.py` новее:
  fused Triton kernel блочных скоров, F.rms_norm, SDPA в eval no-grad;
  parity vs reference на случайном seq2048: block_scores max diff 0.0078,
  forward max diff 0.0126.

## BPB (финальный eval-contract, 131,072 токенов)

| seq | arm | seed 0 | seed 1 | mean | Δ seed0 vs dense | Δ seed1 vs dense | Δ mean |
|---:|---|---:|---:|---:|---:|---:|---:|
| 2048 | dense | 2.078507 | 2.062390 | 2.070449 | 0 | 0 | 0 |
| 2048 | msa2 | 2.102516 | 2.044156 | 2.073336 | +0.024009 | -0.018234 | **+0.002888** |
| 2048 | hybrid | 2.088813 | 2.043462 | 2.066137 | +0.010306 | -0.018928 | **-0.004311** |
| 8192 | dense | 2.215178 | 2.216304 | 2.215741 | 0 | 0 | 0 |
| 8192 | msa2 | 2.227969 | 2.197844 | 2.212906 | +0.012791 | -0.018460 | **-0.002835** |
| 8192 | hybrid | 2.244112 | 2.189774 | 2.216943 | +0.028934 | -0.026530 | **+0.001202** |

Гейт ΔBPB ≤ +0.01: по среднему PASS на обоих seq для обоих армов; по каждому
сиду FAIL на seed0 у msa2 (2048 +0.024, 8192 +0.0128) и hybrid (8192 +0.0289,
2048 +0.0103). Разброс dense seed0/seed1 0.016 BPB (2048) и 0.001 (8192);
msa2/hybrid seed spread 0.04-0.06 BPB на 2048. «Лучше на 8192»: среднее msa2
-0.0028, hybrid +0.0012, то есть в пределах шума, не улучшение.

Eval-кривые (16 батчей каждые 500 шагов): dense s0 2048 2.570@499 -> 2.126@3999;
msa2 s0 2.611@499 -> 2.135@3999; hybrid s0 2.546@499 -> 2.133@3999.
NaN/расхождений нет, graph_replay 4000/4000 и 2000/2000, peak 2.18 GiB
(dense), 4.42-5.53 GiB (msa2), 3.69-4.04 GiB (hybrid). Proof counter:
`msa2_fwd` в journal = 131,072,000 на шаге 3999 (4 слоя x 8192 ток x 4000)
для msa2, то есть KL/индексер реально исполнялись.

## FLOPs/токен на слой (2*M*N*K, QK и AV оба учтены)

| seq | dense GQA | MSA2 k=16 | MSA2 k=8 | Δ k16 |
|---:|---:|---:|---:|---:|
| 2048 | 9.044M | 6.619M | 5.243M | -26.8% |
| 8192 | 27.918M | 8.192M | 6.816M | -70.7% |
| 32768 | 103.416M | 14.483M | 13.107M | -86.0% |

В `MSA2-CSA-DESIGN.md` колонка dense GQA учитывает одну из двух attention
матриц (половину QK+AV), поэтому там на 2048 получается +4%; при едином
подсчёте обеих матриц MSA2-lite уже на 2048 дешевле по FLOPs, но по ms
проигрывает из-за накладных расходов.

## Скорость attention (eval forward, bf16, batch 1, cuda events)

Один слой attention целиком (проекции + индексер + main attention), без
lowbit-QAT и без backward.

| seq | k | arm | reference ms | opt ms | opt speedup vs GQA |
|---:|---:|---|---:|---:|---:|
| 2048 | 16 | GQA | 0.461 | 0.374 | 1.00× |
| 2048 | 16 | MSA2 | 2.143 | 1.384 | **0.27×** |
| 8192 | 16 | GQA | 1.628 | 1.610 | 1.00× |
| 8192 | 16 | MSA2 | 7.912 | 2.484 | **0.65×** |
| 32768 | 16 | GQA | 19.926 | 19.748 | 1.00× |
| 32768 | 16 | MSA2 | 62.867 | 12.153 | **1.62×** |
| 2048 | 8 | GQA | - | 0.372 | 1.00× |
| 2048 | 8 | MSA2 | - | 1.227 | **0.30×** |
| 8192 | 8 | GQA | 1.621 | 1.617 | 1.00× |
| 8192 | 8 | MSA2 | 5.464 | 1.837 | **0.88×** |
| 32768 | 8 | GQA | 19.353 | 20.003 | 1.00× |
| 32768 | 8 | MSA2 | 55.530 | 9.412 | **2.13×** |

Гейт attention ms ×2+ на 8192/32768: **FAIL**. При k=16: 0.65× на 8192,
1.62× на 32768. При k=8: 0.88× на 8192, 2.13× на 32768 (PASS только 32768).
Стадии opt k=16 на 8192: key_value 0.301 мс, pool/индексер-проекции 0.393,
block_scores (Triton fused) 0.265, o_proj 0.133, main attention+gather ~1.39.
Один только non-main путь 1.09 мс уже больше половины dense GQA (0.805 мс),
поэтому ×2 на 8192 при текущем PyTorch main-attention fallback недостижим.

## Retrieval-проба (NIAH-like, 20 проб: 5 глубин x 4 слова)

Формат: filler из heldout, врезка ` The secret word is {word}.` на глубине
0.1..0.9, запрос ` The secret word is` в конце, argmax следующего токена.

| seq | arm | exact s0/s1 | mean rank s0/s1 | mean NLL s0/s1 |
|---:|---|---:|---:|---:|
| 2048 | dense | 0/20, 0/20 | 4358.6, 5531.1 | 9.943, 9.938 |
| 2048 | msa2 | 0/20, 0/20 | 4037.7, 7269.5 | 9.908, 11.111 |
| 2048 | hybrid | 0/20, 0/20 | 3480.5, 5867.4 | 9.557, 10.661 |
| 8192 | dense | 0/20, 0/20 | 4210.8, 7102.4 | 9.677, 10.483 |
| 8192 | msa2 | 0/20, 0/20 | 4429.6, 6922.1 | 9.926, 10.486 |
| 8192 | hybrid | 0/20, 0/20 | 4070.3, 7506.8 | 9.644, 11.378 |

Гейт «не хуже -5 п.п.» формально PASS (0 vs 0), но проба неинформативна:
модели после 16-33M токенов не выучили zero-shot NIAH, floor у всех армов.
Retrieval-риск 4x Softmax Pool на 8192 этой пробой не закрыт.

## Риски и оговорки

- Селект блоков общий на query block 64, в paper Top-k на токен; на длинных
  контекстах это может терять редкие токены (NIAH-floor это не проверяет).
- Скорость: training-путь (KL) использует PyTorch main attention, eval-путь
  SDPA; замер ×2+ требует fused main-attention/indexer ядер, иначе 32768
  k=16 1.62×, 8192 <1×. Полный слой в train-шаге на reference-коде:
  msa2 0.175-0.184 с/шаг против dense 0.086 (2.0× медленнее), hybrid
  0.131 (1.5× медленнее).
- Шум: 2 сида и 16-33M токенов дают ±0.02-0.03 BPB; знак ΔBPB флипается
  между сидами, вывод «качество на уровне dense» слабый. 8192 обучен на
  половине токенов (2000 шагов), 3-й сид и 4000 шагов на 8192 не гонялись.
- Адаптация H_I=8 > H_q=3: group map h -> main head h%3; в paper H_q/H_I=8.
- Grad-checkpoint recompute хранит detached residual-буферы всех 12 слоёв
  (~150 МБ) для lookahead; при 650M это надо пересчитать/переделать.

## Команды

```bash
cd /home/sehaxe/dormouse2/wt-v3
export PYTHONPATH=/tmp/opencode/msa2_screen/snap/src:/tmp/opencode/msa2_screen/snap/core_src:/tmp/opencode/msa2_screen/snap/kernels_src
.venv/bin/python research/msa2_screen.py --selftest
flock /tmp/opencode/gpu_opt.lock bash -c '
  .venv/bin/python research/msa2_screen.py --bench --top-k 16 --bench-out research/EXP-MSA2-bench-opt.json
  for seq in 2048 8192; do for arm in dense msa2 hybrid; do for seed in 0 1; do
    steps=$([ "$seq" = 2048 ] && echo 4000 || echo 2000)
    .venv/bin/python research/msa2_screen.py --arm $arm --seed $seed --seq $seq --steps $steps \
      --final-eval-batches 64 --out-dir /tmp/opencode/msa2_screen/runs/${arm}_s${seed}_seq${seq} \
      --json-dir /home/sehaxe/dormouse2/wt-v3/research
  done; done; done'
```
