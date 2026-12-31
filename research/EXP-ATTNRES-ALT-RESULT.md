# EXP-ATTNRES-ALT-RESULT: AttnRes P1 vs MSAR vs mHC на 191M-классе

Дата 2026-12-27. Один GPU (RTX 5070 Ti 16 GiB) под
`flock /tmp/opencode/gpu_opt.lock`. Git не коммитился. Новый файл:
`research/attnres_alt_screen.py`; train-прогоны шли на замороженном
снапшоте `/tmp/opencode/attnres_alt/snap` (копия `/tmp/opencode/loops_screen/snap`,
HEAD `ed9e76d`, dirty tree).

**Вердикт: NO GO / KILL обоих кандидатов на 191M-классе.** MSAR: mean paired
ΔBPB = **−0.0053** (оба сида чуть лучше control, но гейт −0.02 не пройден в
3.8×), speed 10.2× медленнее (unfused reference), +811,128 параметров.
mHC: ΔBPB = **+0.0517** (хуже), speed 4.4× медленнее, +1,770,120 параметров
к backbone. Гейт ΔBPB ≤ −0.02: FAIL у обоих.

## 1. Механизмы и бумаги

### MSAR — Multi-Stream Attention Residuals (arXiv 2610.13630, Qin et al., Oct 2026)

AttnRes = одно-головое softmax-внимание по глубине: для каждого residual
sublayer (attention или MLP) вход — взвешенная сумма источников (эмбеддинг +
завершённые block summaries + текущий partial), веса softmax от
`q^T RMSNorm(source)`, ключ — сам источник. MSAR расширяет это до multi-head
depth attention, беря разнообразие голов из контекста последовательности:
каждый источник не материализуется в нескольких копиях, а разворачивается на
месте в m=4 потока: `E_0=Id` и три причинные depthwise-свёртки по времени с
ядрами {4,8,12} (channel-wise веса, независимые банки для эмбеддинга и
sublayer-выходов, инициализация нулями). В каждом потоке r своя depth-query
`q_l^(r)`, свой softmax по источникам и своё retrieved-состояние
`z_l^(r) = Σ_i α_i^(r) E_r[source_i]`. Потоки сливаются mHC-подобным
`H_pre`: `g_l = σ(α_l RMSNorm(Flatten(Z_l)) W_l + b_l)`, `W_l ∈ R^{md×m}`,
`α_l` init 0.01, `h_l = Σ_r g_l[r] z_l^(r)`. Хранится/передаётся только
однопоточный summary (память как у AttnRes), потоки разворачиваются по
запросу и в paper сливаются с depth-attention в fused kernel. Последний выход
в paper не разворачивается: просто residual merge.

- Параметры: `ΔP_MSAR = L[(m²+m+Σκ_r)d + m+1] = L(44d+5)` при m=4,
  κ={4,8,12}; на 18B/28B: +5.204M/+7.209M = 0.31%/0.27% activated params.
- FLOPs: +0.51%/+0.48% тренировочных FLOPs относительно Vanilla (0.5% в
  abstract), в основном свёртки + 4 depth-mix + fusion.
- Результаты paper: 18B MoE train loss 1.750 vs Vanilla 1.799, mHC 1.776,
  AttnRes 1.769; среднее по 12 бенчмаркам 45.7 vs 37.5/41.7/41.8; 28B:
  52.4 vs 44.6/47.4/49.4; iso-loss speedup 1.58× vs Vanilla (AttnRes 1.35×,
  mHC 1.30×). Аблации 10B MoE (Pile loss): Vanilla 1.898, mHC 1.871,
  AttnRes 1.867, AttnRes+mHC 1.861, MSAR 1.847; MSAR без conv 1.862, без
  H_pre (mean) 1.851; m=2 1.850, m=8 1.846; Full MSAR (S=1) 1.843.

### mHC — Manifold-Constrained Hyper-Connections (arXiv 2512.24880, DeepSeek-AI;
single-pass вариант в DeepSeek-V4.1-Flash arXiv 2609.19969 §2.4.1)

Вместо одного residual streams держатся n=4 персистентных потоков
`X_l ∈ R^{n×d}`. Для каждого слоя/sublayer по токенам предсказываются
`A_l ∈ R^{1×n}`, `B_l ∈ R^{n×n}`, `C_l ∈ R^{n×1}` из RMSNorm(flatten(X_l))
общей проекцией `φ ∈ R^{nd×(n²+2n)}` + bias + три скаляра α (init 0.01).
Проекции: `A=σ(logits)`, `C=2σ(logits)`, `B = Sinkhorn-Knopp_20(exp(logits))`
— дважды стохастическая матрица (Birkhoff polytope): нерасширяющая, замкнута
по умножению, сохраняет среднее сигнала, даёт identity mapping и стабильность
в отличие от HC. Обновление:
`X_{l+1} = B_l X_l + C_l F_l(A_l X_l)`, вход слоя `h_l = A_l X_l`. В
DeepSeek-V4.1 single-pass сдвигает `A` на предыдущий блок (`A_{l-1}`), чтобы
убрать зависимость от текущего состояния и слить residual update + predictor
в один kernel Mega-mHC (I/O `(2n+2)d` vs `(4n+4)d`); для pretraining остаётся
multi-kernel путь. В нашем стеке mHC заменяет AttnRes depth-attention, поэтому
AttnRes-параметры (включая неиспользуемые при P=1 gates) не входят.

- Параметры: `ΔP_mHC = L[nd(n²+2n)+n²+2n+3] = L(96d+27)` при n=4; на
  18B/28B: +11.356M/+15.730M = 0.67%/0.58% activated params.
- FLOPs: +0.66%/+0.60% тренировочных FLOPs; время +6.7% при n=4 (paper,
  fused TileLang kernels).
- Результаты paper: 27B final loss −0.021 vs baseline, выше на 8 бенчмарках;
  18B/28B avg 41.7/47.4 vs Vanilla 37.5/44.6 (AttnRes 41.8/49.4, MSAR
  45.7/52.4); iso-loss 1.30× vs Vanilla; стабильность: max gain 3000 (HC)
  → ~1.6 (mHC).

### Delta Attention Residuals (arXiv 2605.18855, Luo et al.) — не гонялся

AttnRes по кумулятивным состояниям страдает routing collapse (max вес ~0.2 на
глубине); Delta AR роутит дельты `v_i = h_{i+1}-h_i` (per-sublayer или block)
с аддитивной формулой `h = h_tilde + Σ α_i v_i` (residual сохраняется,
zero-init безопасен), max вес ~0.6, 220M–7.6B: −1.7…−8.2% PPL vs baseline;
AttnRes на 1044M/7.57B деградирует +6.9%/+6.6%. Block-вариант: +589.8K параметров
на 7.57B, но 35% throughput overhead в их PyTorch реализации. В этом экране
не реализовывался (бюджет GPU: 3 арма × 2 сида); кандидат следующий.

## 2. Протокол экрана

- База: `research/latentmoe/e64_l192_sign_retest.toml` (12L d768, 12h/2kv,
  KDA/KDA/GQA ×4, LatentMoE E64 ell192, ternary_native+nvfp4,
  hi_precision_blocks=1, factor_bits=2, embed_rank=128, paired_init=true) с
  `attnres=true, loop_passes=1` (AttnRes P1).
- 4000 шагов × 8192 токенов (batch 1 × pack_docs 4 × 2048) = 32.77M токенов;
  WSD lr 1e-5, warmup 0.02, min_lr_ratio 0.1, AdamW8Bit, bf16 shadow,
  grad_checkpoint, cuda_graph; eval_batches=16 каждые 500 шагов, финальный
  eval 64×2048 = 131,072 токена на eval-contract heldout
  (`/home/sehaxe/dormouse2/train/data-eval-contract/heldout.bin`,
  bytes_per_token 4.589769 из манифеста). 2 сида (0, 1).
- Армы: control = AttnRes P1 (production); msar = AttnRes P1 + MSAR-разложение
  источников и fusion; mhc = mHC вместо AttnRes.
- Гейт: средний paired ΔBPB (arm − control) ≤ −0.02 ⇒ GO.

## 3. Реализация в `research/attnres_alt_screen.py`

Новый файл только `research/attnres_alt_screen.py`; `src/` не правился.
Snapshot: sha256 начала `model.py 3238c801...`, `loops.py 359c0d2f...`,
`block.py c6944a2c...`, `attnres_mix.py 2df6e1ce...` (как в loops-screen).

- **MSAR** (`MSARBank`, `attnres_alt_screen.py:80`): поверх production
  AttnRes P1 (`loop.attnres_loop` обёрнут в `MSARLoop`, `:194`). Банки: 0..22 —
  выходы sublayer-ов, 23 — эмбеддинг; для completed half-1 summary (`running2`)
  банк 11 (последний sublayer half-1), для partial — банк `site-1`
  (`_banks_for`, `:126`), `v1` (нулевой prelude-sum) без банка. Свёртки хранятся
  компактно (4/8/12) и паддятся нулями до окна 12 для одного grouped-conv на
  кандидата (`_padded_weight`, `:117`). Поток 0 = identity; потоки 1..3 —
  причинные depthwise-свёртки. `depth_q` [24,4,768], `mix_w` [24,3072,4],
  `mix_b` [24,4], `mix_alpha` [24] (init 0.01). Итого ровно 811,128 параметров
  (`24·[(16+4+24)·768+5]`, проверено selftest). Значения источников, как в
  `_mix`/`_MixNorm` нашего стека, RMS-нормируются per (candidate, stream);
  скоры — `q·normed/√d` в fp32, softmax по кандидатам, взвешенная сумма в fp32,
  затем mHC-подобный fusion `σ(α·RMSNorm(flatten(Z))W+b)` (`_mix_impl`, `:137`).
  Init fusion-биаса: логиты `[0.94, 0.02, 0.02, 0.02]` (сумма σ≈1; сверточные
  потоки нулевые, поэтому init ≈ control). Каждый depth-read обёрнут в
  `torch.utils.checkpoint` (`:188`), чтобы не держать fp32-активации всех 24
  сайтов; `attnres_mix.can_accumulate` отключён на MSAR-арме (`:581`), чтобы
  SharedCandidate-аккумулятор не конфликтовал с обычным autograd. Final read —
  унаследованный `final_q` AttnRes (без разворачивания последнего слоя, как в
  paper).
- **mHC** (`MHCBank`, `:225`): n=4, 24 residual sublayer-а (attention и MLP
  каждого блока). `phi` [24,3072,24] (std 0.02), `bias` [24,24], `alpha`
  [24,3] init 0.01 (`:242-244`). `predict` (`:259`): RMSNorm(flatten X) →
  динамические логиты, `A=σ`, `C=2σ`, `B=Sinkhorn_20(exp(logits))` с
  вычитанием max (20 итераций нормализации строк/столбцов в fp32, `:276`).
  Init: `b_pre=log(1/3)` (σ·4=1), `b_post=0` (2σ=1), `b_res`: diag=6/off=−6
  (Sinkhorn≈I); потоки стартуют 4 копиями эмбеддинга; выход — среднее потоков.
  Это multi-kernel путь DeepSeek-V4 (single-pass сдвиг `A_{l-1}` в обучении не
  нужен). `sublayer` (`:281`): `h_in = A X`, write `block.attn_write` или
  `block.mlp_write`, `X ← B X + C·out`; весь блок (2 sublayer-а) чекпоинтится
  (`:406`). Override `_hidden_attnres` (`:365`) строит mHC вместо AttnRes и
  возвращает `_tail(mean(X))`; AttnRes-параметры (включая мёртвые P>1 gates) не
  создаются.
- Selftest (`:483`): форма/причинность/grad всех групп параметров MSAR; mHC
  Sinkhorn doubly-stochastic, init-идентичность, grad; формулы числа параметров.
- Проверено toy-моделью на CPU: все три арма дают конечный loss/градиенты;
  фиксированный MSAR на init совпадает с control по loss (Δ 0.00045).

**Отклонения/оговорки реализации:** (1) в нашем AttnRes P1 глубина — это 2
полублока по 6 слоёв (12 sublayer-ов) + partial, а не блоки S=4 из paper,
поэтому у MSAR 3–4 depth-кандидата; (2) значения MSAR RMS-нормируются как в
control `_mix` (в paper значения — сырые источники); пилот с сырыми значениями
дал BPB +0.071 vs control и в итоговую таблицу не включён; (3) MSAR-свёртки
паддятся до ядра 12 (лишние нули) и вся MSAR-математика — reference PyTorch
fp32 без fused kernel: скорость шага не репрезентативна для paper-реализации;
(4) mHC инициализация bias/потоков не задана в paper явно (только α=0.01,
Sinkhorn 20), выбрана так, чтобы init был identity; скорость mHC — без
fused TileLang Mega-mHC kernel.

## 4. Результаты

Все 6 финальных прогонов прошли 4000/4000 шагов (graph_replay 4000/4000,
loss finite, NaN/расхождений нет). Финальный eval: 64 окна × 2048 =
131,072 токена на eval-contract heldout.

### BPB (финальный 64-оконный eval)

| arm | params total | params мех. | seed 0 | seed 1 | mean | Δ s0 vs control | Δ s1 vs control | Δ mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| control (AttnRes P1) | 207,310,001 | 4,756,224 | 1.999253 | 2.009146 | 2.004200 | 0 | 0 | 0 |
| msar | 208,121,129 | 5,567,352 | 1.998098 | 1.999766 | 1.998932 | −0.001155 | −0.009380 | **−0.005268** |
| mhc | 204,323,897 | 1,770,120 | 2.065152 | 2.046618 | 2.055885 | +0.065899 | +0.037472 | **+0.051686** |

Params: control = backbone 202,553,777 + AttnResLoop 4,756,224 (из них активны
на P=1 только depth_q/final_q = 19,200; остальное мёртвые gates для P>1).
MSAR = control + 811,128 (queries 73,728 + conv banks 442,368 + fusion
294,912 + bias/α 120). mHC = backbone + 1,770,120 (φ 1,769,472 + bias 576 +
α 72), без AttnRes-параметров. К активным параметрам backbone 35.34M это
+2.3% (MSAR) и +5.0% (mHC).

Гейт: **FAIL** у обоих. MSAR лучше control на обоих сидах, но средний
выигрыш −0.0053 в 3.8× меньше порога −0.02 (и меньше seed-шума control
0.0099 BPB). mHC хуже control на обоих сидах (+0.052 в среднем).

### Скорость шага (median step_s, последние 200 шагов; 8192 ток/шаг)

| arm | seed 0 ms/step | seed 1 ms/step | mean ms/step | vs control | peak GiB | wall s (s0/s1) |
|---|---:|---:|---:|---:|---:|---:|
| control | 99.9 | 99.3 | 99.6 | 1.00× | 2.628 | 415 / 412 |
| msar | 1072.8 | 965.5 | 1019.2 | 10.23× | 3.790 | 4366 / 4245 |
| mhc | 438.9 | 440.0 | 439.5 | 4.41× | 3.488 | 1777 / 1781 |

Скорость это свойство reference-реализации на PyTorch, не paper fused
kernels: MSAR делает 24 depth-read-а с grouped-conv (pad to 12), fp32
RMS/score/sum на [8192, K, 4, 768] и checkpoint-recompute (микробенч: один
сайт fwd 8.7 ms, fwd+bwd 36.7 ms, из них 3 свёртки 2.0/4.6 ms); mHC делает
20 итераций Sinkhorn × 24 sublayer-а × checkpoint-recompute + predictor
[3072→24] на sublayer без Mega-mHC fusion. В paper при fused kernels и
больших active params overhead 0.5% (MSAR) / 6.7% (mHC); здесь active params
35M, поэтому доля residual-механизма в FLOPs на порядок больше.

### Кривая intermediate eval (16 батчей, BPB)

| step | control s0 | msar s0 | mhc s0 | control s1 | msar s1 | mhc s1 |
|---:|---:|---:|---:|---:|---:|---:|
| 499 | 2.4845 | 2.4909 | 2.5919 | 2.5474 | 2.5339 | 2.6283 |
| 999 | 2.3302 | 2.3488 | 2.4054 | 2.3644 | 2.3587 | 2.3937 |
| 1499 | 2.2222 | 2.2211 | 2.3038 | 2.2771 | 2.2844 | 2.3228 |
| 1999 | 2.1617 | 2.1651 | 2.2422 | 2.1833 | 2.1852 | 2.2406 |
| 2499 | 2.1140 | 2.1163 | 2.2207 | 2.1354 | 2.1275 | 2.1691 |
| 2999 | 2.0850 | 2.0900 | 2.1646 | 2.1058 | 2.0883 | 2.1373 |
| 3499 | 2.0617 | 2.0613 | 2.1643 | 2.0668 | 2.0575 | 2.1132 |
| 3999 | 2.0057 | 2.0029 | 2.0769 | 2.0149 | 2.0067 | 2.0606 |

## 5. Риски и оговорки

- **Гейт не пройден обоими**: MSAR даёт крошечный выигрыш (mean −0.0053 BPB,
  знак одинаков на 2 сидах), но он не стоит 10× шага и +2.3% active params без
  fused kernel и перепроверки на 3-м сиде/длинном горизонте; mHC на этом
  масштабе/бюджете почти равен plain residual (loops screen dense 12L:
  2.0785/2.0624 BPB), а control AttnRes P1 даёт ~−0.07 BPB, поэтому mHC
  проигрывает.
- **Короткий горизонт**: 4000 шагов = 32.77M токенов (~0.16 ток/параметр на
  total params), без тюнинга lr для новых параметров (общий 1e-5). Paper
  выводы MSAR/Delta AR получены на 18B-28B MoE и десятках млрд токенов;
  ранжирование residual-механизмов на 191M/32.7M токенов может не переноситься.
- **MSAR адаптация**: блоки в нашем P1 это полублоки по 6 слоёв (12 sublayer-ов)
  + partial, а не S=4 sublayer-а paper; значений 3-4 кандидата; значения
  RMS-нормируются как в control `_mix` (пилот с сырыми значениями paper дал
  s0 BPB 2.070548, Δ +0.0713 vs control; бэкап в
  `/tmp/opencode/attnres_alt/EXP-ATTNRES-ALT-msar-s0.keep.json`). Свёртки
  паддятся до ядра 12; fusion bias init выбран ~1 на stream 0 (paper не задаёт).
- **mHC init/final**: bias и инициализация потоков выбраны для identity на
  шаге 0 (проверено toy-тестом: hidden diff 0.0018 vs plain residual); выход
  среднее n потоков. Paper задаёт только α=0.01, n=4, Sinkhorn 20.
- **Скорость**: unfused PyTorch; для честного решения о 650M/2B нужен fused
  MSAR kernel (conv+depth-attn) и Mega-mHC (или отказ от Sinkhorn-цикла в
  eager-режиме). 10×/4.4× замедление на 191M это верхняя граница стоимости
  механизма в этом коде, не бумажный FLOPs overhead.
- **Шум 2 сидов**: control seed spread 0.0099 BPB; MSAR Δ mean −0.0053 внутри
  одной sigma control; для вердикта по порогу −0.02 нужен 3-й сид или
  больший бюджет.
- Следующий кандидат: **Delta Attention Residuals** (аддитивный routing по
  дельтам, zero-init, напрямую адресует routing collapse и дешёвый по
  параметрам; в этом экране не гонялся из-за GPU-бюджета).

## 6. Команды

```bash
cd /home/sehaxe/dormouse2/wt-v3
export PYTHONPATH=/tmp/opencode/attnres_alt/snap/src:/tmp/opencode/attnres_alt/snap/core_src:/tmp/opencode/attnres_alt/snap/kernels_src
.venv/bin/python research/attnres_alt_screen.py --selftest
flock /tmp/opencode/gpu_opt.lock bash -c '
  for seed in 0 1; do for arm in control msar mhc; do
    .venv/bin/python research/attnres_alt_screen.py --arm $arm --seed $seed --steps 4000 \
      --final-eval-batches 64 --out-dir /tmp/opencode/attnres_alt/runs/${arm}_s${seed} \
      --json-dir /home/sehaxe/dormouse2/wt-v3/research
  done; done'
```

JSON артефакты: `research/EXP-ATTNRES-ALT-{control,msar,mhc}-s{0,1}.json`.
Финальные результаты в таблице: control и mhc из `run_all.sh` (снапшот),
msar из detached `run_msar_fixed2.sh` (тот же снапшот и скрипт с
RMS-нормированными значениями; первый pilot с сырыми значениями заменён).
