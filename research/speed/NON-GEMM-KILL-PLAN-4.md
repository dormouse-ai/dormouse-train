# Non-GEMM kill plan 4: MoE latent v4, после батчей 1-5

Дата: 2026-12-25. Данные: `JOINT-AFTER-BATCH5.md`, профили v4
`runs/speed_window_20261224_222428/06_profile_{after_all,moe_after_all}/summary.json`,
shapes для атрибуции: `05_profile_moe_after_batch4/shapes.json` (масштаб на v4: 57.09/60.0).
Eager wall 408.8 ms; graph 50-step: latent off 353.9 / both 363.9, dense off 622.9 / both 509.4.
Цифры ниже - self CUDA ms/step профиля, если не сказано иное.

## 1. Атрибуция MoE latent (v4)

- **`aten::mm` 57.1 (491 вызов)**: ~38 attention - bwd dense lowbit/block0-int4 и int4 fwd
  KDA/GQA проекций (`kda.py:581-583,643,780-821`, `gqa.py:169-172,238-260`, `lowbit_mm.py:552-574`,
  `lowbit.py:233-239`, block0 `model.py:119`); ~7.3 shared/latent низкоразрядные веса
  (`moe.py:806-824`); ~4.5 fp32 router (`moe.py:1077-1088`); ~7.5 head+embed
  (`embed.py:48-54`, `loss.py:123,177`).
- **`aten::bmm` 33.4 (180)**: весь - stacked experts `[64,256,{192,1024}]`
  (`moe.py:1483-1485`, `_StackedExperts` `moe.py:342-344`): fwd (с recompute) ~14.4,
  bwd ~18.9. slots=256 при среднем 128 (`moe.py:1414-1424,1535-1568`), ~50% строк - паддинг,
  15% назначений дропается. AttnRes bmm уже нет (fused `attnres_mix.py`).
- **`aten::add_` 27.4 (681)**: ~13.1 - градаккум 45 shadow экспертов `[64,1024,192]`x30 +
  `[64,192,1024]`x15 (`moe.py:220-242,342-344`; `zero_grad(set_to_none=False)` `train/graph.py:301`,
  zero_ 3.47); ~8.7 - градаккум residual/stream `[4,2048,1280]`x122 из 109 кандидатов
  `_MixFn.backward` (`attnres_mix.py:400-433`); ~5.6 - прочие веса и контроллер (`moe.py:1181-1190,1325`).
- **`aten::mul` 23.0 (637)**: ~6 KDA `_write` gate*normed fwd+bwd (`kda.py:811-821`); ~5 lowbit
  `dx=dg*scale` 107x`[8192,1280]` (`lowbit_mm.py:552-553`); ~2-3 GQA RoPE (`gqa.py:47-55`);
  ~1-2 dispatch `weight*routed` (`moe.py:1520`); остаток - касты/контроллер.
- **`copy_` 13.1 (946)**: KDA pack/layout/контигуальные грады (`kda.py:319-321,453-455`),
  GQA layout/RoPE (`gqa.py:79-81,238-240`), residual/stream касты (`model.py:598-607`,
  `attnres_mix.py:377,409`). Батч 5 убрал 64.8 vs 77.9 (стековые копии и MixNorm).
- **KDA 51.5 FLA + 20.4 pack + 8.8 rmsnorm**: `ChunkKDAFunction` fwd 28.54 (20 = 10 слоёв x
  fwd+recompute) + bwd 23.00 (`kda.py:425-476,858-880`); `_KdaPackFast` fwd 11.73 + bwd 8.68
  (`kda.py:256-375`, ядра 43-250; k/v раскрываются в 20 голов); `_fused_rms_norm` 5.0 + bwd 3.84
  (`kda.py:811-818`).
- **GQA 24.3**: `ParallelAttentionFunction` 8.15 (10 = 5 слоёв x fwd+recompute) + bwd 16.11
  (`parallel_attn_bwd_dkv` 9.96 + `dq` 4.60), `gqa.py:68-84,221-289`.
- **`_MixFn` 14.0**: fwd 4.93 + bwd 9.07 (`attnres_mix.py:174-352,368-433`). Optimizer 13.35
  (572 запуска `_update`, `optim/eightbit_triton.py:39,112`); tail ~35 (clip_norm 9.3,
  param_clip 5.9, scrub 3.8, finite 2.1, zero 2.0, prepare 16.6).

## 2. Почему `both` не помогает MoE

Низкоразрядный fwd (`_scaled_mm` 6.9 + `_LowBitLinear` quant 4.7 = 11.6, 2.8%) - не проблема:
lowbit bwd плотные GEMM спрятаны в `aten::mm` (~45 из 57.1: ~38 attention + ~7.3 MoE
shared/latent, 324 bwd-mm вызова). Теоретически both должен снять ~30-35 ms (2.13 TFLOP при
~60 -> ~400 TFLOP/s). Но в MoE 162 lowbit-модуля, из них только 28 - `1280x1280` (attention
gate/proj/q/o); ~134 узких (64/128/192/256 x 1280). Каждый fp4-bwd модуль платит
`quantise_rows(g)` + `quantise_transposed(g)` + tpack/unscale/dot (`lowbit_mm.py:542-571,601-645`,
`fp4_bwd.py:367-456`): для узкой матрицы два прохода по `g [8192,1280]` стоят ~0.15-0.2 ms при
dense-GEMM ~0.04-0.05 ms. 134 узких модуля теряют ~20 ms и съедают выигрыш 28 больших (~15 ms).
Плюс dw-armed forward режет кэш `_quantised` до одного слота (`lowbit_mm.py:269-308`:
quantise_pair 276 vs 212 quantise_fp4) и сохраняет `out` для `both_dscale`
(`lowbit_mm.py:497-509,601-630` - он же version-1 блокер full-width аудита). У dense 650M все
176 слотов крупные (1280x5120), поэтому both даёт -113 ms. Итог: both для MoE latent = +10 ms;
лечится shape-selectively (ниже).

## 3. План батча 6 (<=100 строк)

Оценки - eager-профиль, в скобках ориентир для graph replay (~0.85-0.95). P0 - делать первым.

| # | цель | file:line | save ms | риск | приоритет |
|---:|---|---|---:|---|---|
| 1 | Снять `checkpoint(attn_write)` на всех блоках; для MoE latent отдельно снять `checkpoint(mlp_write)` (dense MLP не трогать: +~7 GiB). Убирает повторный fwd KDA/GQA и MoE: KDA FLA 14.3, pack 5.9, rmsnorm/gate ~6.5, GQA 4.1, attention lowbit fwd ~2, MLP bmm ~7.2 + scaled_mm ~3.4 + GLU 2.5 + router/dispatch ~2. Память: attention +~1.5-2.5 GiB, MoE MLP +~1.5 GiB (MoE 7.6 -> ~11-12 GiB; dense 8.3 -> ~10.5-11.5). Битово идентично. | `model.py:587-604` | MoE ~37-45 (~30-38), dense ~30-37 (~25-31) | средний: пик/graph capture, 50-step + liveness | **P0** |
| 2 | Shape-selective fp4 bwd: arm dx/dw fp4 только для крупных весов (порог `in*out >= 1.5M`, т.е. 28 `1280x1280`; остальные 134 - dense bwd без quantise/pack/keep_out). Для full-width убрать сохранение `out` или клонировать (version-1 блокер). | `lowbit_mm.py:497-509,542-571,763-781`; `fp4_bwd.py:367-456`; `moe.py:1077-1088` (router не lowbit) | MoE ~12-16 (~10-14) | средний: quality/BPB gate, exact dscale; dense не затронут | **P0** |
| 3 | KDA остатки: fused `_write` rmsnorm+gate+cast одним Triton-ядром вместо `_fused_rms_norm` 5.0+bwd 3.84+mul ~5; в `_KdaPackFast` не раскрывать k/v в 20 голов (или fused bwd dy+dx+wreduce, убрать `.contiguous()` gq/gk/gv). FLA 51.5 не трогать. | `kda.py:811-821`, `kda.py:43-250,256-375,319-321,453-455` | ~8-12 MoE и dense (~7-10) | средний: fp32 KDA parity/BPB | **P1** |
| 4 | Tail/optimizer: один проход zero_grad+finite+scrub+param_clip+clip_norm (сейчас 32.8 ms фаз MoE / 27.8 dense); градаккум экспертов писать прямо в `.grad`/без zero+add (add_ 13.1 + zero части ~3.3); агрегировать 572 `_update` в батч-ядра. | `train/graph.py:301`, `train/step.py:39-108`, `train/gradclip.py`, `optim/eightbit_triton.py:39,112`, `moe.py:220-242,342-344` | MoE ~10-15 (~9-13), dense ~7-10 (~6-9) | средний: graph-буферы, finite/scale семантика, clip parity | **P1** |
| 5 | Router/liveness: fused `_PrefixCenter`+LayerNorm fwd/bwd одним Triton-ядром (layer_norm bwd 4.45 + fwd ~2.6); router GEMM bf16 с fp32 накоплением; упростить margins/topk. | `moe.py:54-77,176-196,1001-1075,1077-1088,1332-1348` | MoE ~6-8 (~5-7) | низкий-средний: routing tie/BPB | **P1** |
| 6 | AttnRes градаккум: в `_MixFn.backward`/обёртке суммировать градиенты общих v0/v1 до autograd (убрать 122 add_ `[4,2048,1280]` ~8.7), не писать 109 полных gx при повторах; опционально fused gq reduce. | `attnres_mix.py:174-352,400-433`, `model.py:598-607` | ~8-12 MoE и dense (~7-10) | высокий: custom autograd/parity | **P2** |
| 7 (stretch) | Expert bmm: compact/grouped проход по фактическим counts вместо cap256 (16384 слота на 8192 токенов, 15% дропов): bmm 33.4 -> ~18-20 + dispatch ~3; убрать 15% потерь. | `moe.py:1414-1424,1508-1568` | MoE ~10-16 + качество | высокий: graph fixed shapes, новый grouped путь | P2 |

Сумма #1-6: MoE graph ~60-85 ms (353.9 -> ~270-295, цель 280-300 достижима консервативно
~285-300), dense both ~45-60 ms (509.4 -> ~450-465, до 450 нужен верх диапазона #1/#3/#4/#6).
Если dense не дотягивает: добавить в #3 fused GQA RoPE (`gqa.py:47-55`) и lowbit `dx*scale`
в epilogue/градаккум (~3-5 ms). M=16384 не снижает ms/step (2x работа), только амортизирует
фиксированный tail ~35 ms в tok/s; в цель по ms/step не входит.
