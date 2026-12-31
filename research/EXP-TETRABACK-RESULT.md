# EXP-TETRABACK-RESULT: nvfp4 activation-scale gradient (TetraBack), 650M, 200 шагов

Дата: 2026-12-31. Один GPU (RTX 5070 Ti 16 GiB) под `/tmp/opencode/gpu_opt.lock`.
Git не коммитился. Изменён `src/dormouse_train/model/lowbit_mm.py`; новые файлы
`research/tetraback_screen.py`, `research/EXP-TETRABACK-650m_moe_latent_gqa-gqa_s7_base.json`,
`research/EXP-TETRABACK-650m_moe_latent_gqa-gqa_s7_tb.json`. `quant.py` не менялся:
per-16 активационная шкала nvfp4 и её STE живут в `lowbit_mm.py` (`quant.py` отвечает
за ternary-веса, их scale и deferred scale_grads).

**Вердикт: FAIL гейта.** 200-шаговый BPB TetraBack хуже baseline на +0.011878
(гейт Δ ≤ −0.005), монитор RMS Pre-FFN норм и амплитуд активаций растёт сильнее у
TetraBack, а не слабее. Второй сид по протоколу не запускался.

## Механизм и реализация

- Forward-шкала: `lowbit_mm.py:149-152` (`_e4m3_scale`, CPU twin) и
  `lowbit_mm.py:185-198` (`_quant_fp4_kernel`, Triton): `amax` по 16 блоку →
  `clamp(amax/6, 1e-8, 448)` → E4M3 → `max(·, 2^-9)`. Тот же расчёт в
  `lowbit_mm.py:576` (`quantise`) вызывается из `_quantised` (`:412`) и
  `_matmul` (`:941-952`); это Triton/torch без autograd.
- STE режет градиент по scale: `_LowBitLinear.forward` сохраняет исходный `x`,
  `_LowBitLinear.backward` считает `dx` как `g @ (code*scale)` (`:804-807`,
  dense) или fp4-dx (`:787-795`), то есть identity через активационный
  квантизатор. Члена `q_i * d(scale)/d(x_i)` нет.
- Добавлено (backward-only, forward не тронут):
  `_tetraback_kernel` (`:229-276`, CUDA), `_tetraback_torch` (`:529-561`, CPU
  twin), `_tetraback_inplace` (`:564-573`), вызов в `_LowBitLinear.backward`
  (`:911-925`) после расчёта `dscale` и до возврата `dx`; флаг
  `DORMOUSE_TETRABACK=1` / `lowbit_mm.set_tetraback(bool)` (`:42,107`); счётчик
  `lowbit_tetraback`.
- Формула: для `argmax` элемента `k` каждого 16-блока
  `dx_k += (1/6) * sign(x_k) * sum_{j in block} dx_j * q_j`,
  где `q_j` восстановлен с той же E4M3-шкалой, что в forward. Производная
  активна при `amax > 6*2^-9` и `amax <= 6*448` (floor/clamp дают 0).
  Округление E4M3 в производной игнорируется (scale = max(amax/6, floor)).

## Паритет forward и проверки

- `research/tetraback_screen.py --selftest`: CPU twin против CUDA-ядра
  max diff < 1e-4; блок ниже floor даёт 0 поправки; forward низкобитного
  ternary-слоя с флагом off/on битвизно равен (`torch.equal`), `tetraback
  selftest OK`.
- CPU-интеграция `_LowBitLinear.backward` с fake fp4: forward равен, `x.grad`
  при TB равен `_tetraback_torch(x, dx_ste)` (max diff 0), норма поправки 287.5.
- `pytest tests/test_lowbit_bwd.py tests/test_lowbit_scale_floor.py
  tests/test_quant_scale_pair.py tests/test_v3_m5_quant.py -q`: 36 passed,
  1 failed вне изменения (`test_construction_chooses_the_configured_arithmetic`,
  нет `/mnt/e43497.../data-token-hard15/train.bin`). `ruff` и `mypy` на
  `lowbit_mm.py` чистые.

## Протокол гейта

`configs/650m_moe_latent_gqa.toml` (15L, d_model 1280, `kda,kda,gqa`,
E64 latent 192, `ternary_native` + `nvfp4`, `lowbit_backward="both"`,
paired_init, grad_checkpoint, cuda_graph, AdamW8Bit, bf16 shadow),
200 шагов, seed 7, 8192 ток/шаг, финальный heldout BPB на 64 батчах
(131072 токена), eval_every/ckpt_every отключены в прогоне. Оба арма: один
код, один сид, один порядок данных; различие только `set_tetraback`.
Монитор на фиксированном heldout-батче: steps 0,25,...,200; RMS `norm2.weight`
по 15 блокам (`norm2_weight_rms_mean`) и RMS входа каждого `block.mlp`
(`pre_ffn_act_rms`, absmax); буферы модели вокруг монитора снимаются и
восстанавливаются. Прогоны шли на текущем рабочем дереве (`wt-v3`), в момент
запуска `src` не менялся (только `lowbit_mm.py` в 00:21).

## Результаты, seed 7

| arm | BPB | loss | ms/step (median last 200) | wall s | peak GiB |
|---|---:|---:|---:|---:|---:|
| baseline | 2.662238 | 8.469607 | 186.2 | 66.41 | 6.813 |
| TetraBack | 2.674116 | 8.507395 | 191.5 | 61.00 | 6.813 |
| Δ (TB − base) | **+0.011878** | +0.037788 | +5.3 ms (+2.8%) | | |

Гейт ΔBPB ≤ −0.005: **FAIL**. Предыдущий baseline того же конфига от 2026-12-27
был 2.655631; текущее дерево содержит чужие незакоммиченные правки, поэтому
сравнение только paired внутри этого прогона (base/TB исполнялись подряд, 00:26–00:28,
`src` между ними не менялся).

Монитор (scalar RMS; initial → final):

| metric | baseline | TetraBack |
|---|---:|---:|
| `norm2_weight_rms_mean` | 1.000000 → 1.000442 | 1.000000 → 1.001307 |
| `norm1_weight_rms_mean` | 1.000000 → 1.000375 | 1.000000 → 0.999029 |
| `pre_ffn_act_rms` | 0.999996 → 1.000424 | 0.999996 → 1.001117 |
| `pre_ffn_act_absmax` | 5.84375 → 8.625 (+47.6%) | 5.84375 → 10.1875 (+74.3%) |

Рост Pre-FFN `norm2` и амплитуд у baseline есть, но малый по RMS (+0.044% вес,
+0.043% RMS активаций) и отчётливый по absmax. TetraBack усиливает оба роста
(вес +0.131%, RMS активаций +0.112%, absmax +74.3%).

Счётчики последнего eval: `graph_replay=200`, `lowbit_calls=72000`,
`ternary_ste_bwd=33600`, `nan_check=200`; у TetraBack `lowbit_tetraback=28800`
(у baseline 0), то есть новая ветка реально исполнялась в каждом backward.

## Риски и замечания

- Один сид, 200 шагов: шум между сидами на этом рецепте не измерен (2-й сид не
  гонялся, так как гейт FAIL). Знак Δ +0.012 заметный, но это короткий прогон.
- Наш формат: per-16 E4M3 scale (не MXFP4 per-32 E8M0 из статьи); производная
  по E4M3-округлению отброшена (scale = max(amax/6, floor)), полка/клэмп дают 0.
- При равных |x| в блоке берётся первый argmax; вклад не делится между ничьими.
- Для больших матриц (`lowbit_backward="both"`) `dx` приближённый fp4-dx,
  поправка строится на нём; для узких слоёв dx dense.
- Поправка усиливает градиент argmax-элемента блока (в пределе q_argmax=±6,
  dscale/dx=±1/6 даёт +1 к STE-градиенту этого элемента плюс вклад остальных
  `dx*q` блока); на 200 шагах это совпало с ускоренным ростом норм и худшим BPB.
- Монитор делает отдельный no-grad forward на фиксированном батче и
  восстанавливает named_buffers; на частоту шагов не влияет (оба арма одинаково).
- Незакоммиченное дерево `wt-v3` содержит правки других агентов; наши изменения
  ограничены `lowbit_mm.py`, `research/tetraback_screen.py` и этим отчётом.

## Команды

```bash
cd /home/sehaxe/dormouse2/wt-v3
export PYTHONPATH=src:../core/src:../dormouse-kernels/src
flock /tmp/opencode/gpu_opt.lock bash -c '
  .venv/bin/python research/tetraback_screen.py --selftest
  .venv/bin/python research/tetraback_screen.py --config configs/650m_moe_latent_gqa.toml \
    --mode baseline --seed 7 --steps 200 --tag gqa_s7_base
  .venv/bin/python research/tetraback_screen.py --config configs/650m_moe_latent_gqa.toml \
    --mode tetraback --seed 7 --steps 200 --tag gqa_s7_tb
'
```
