# Non-GEMM kill plan 3: после батчей 1-4, dense 650M и MoE latent

Дата: 2026-12-25, 01:20-01:34 MSK. Хост: RTX 5070 Ti 16 GB, torch 2.15.0+cu132.
Все GPU-запуски под `flock /tmp/opencode/gpu_opt.lock`; `wt-v3/src` не редактировался.
Состояние кода на момент профилей: `git diff | sha256sum` = `b931449ddf118e701ba6523bdfda2bceb686e3323b644bf18b7206cad50ab952`;
mtime: `loops.py` 01:20:32, `attnres_mix.py` 01:21:27 (позже 01:24:41), `lowbit_mm.py` 00:46:17
(позже 01:26:56, exact dscale WIP), `fp4_bwd.py` 00:56:54, `moe.py` 01:14:08, `quant.py` 00:43:26.

Артефакты (все под `runs/speed_window_20261224_222428/`):
- `05_profile_after_batch4/{summary.json,top_ops.txt,shapes.json}` - dense, 2 прогона 01:22:26 и 01:23:57 (`--steps 5 --device cuda`, eager, `--topk 100`).
- `05_profile_moe_after_batch4/{summary.json,top_ops.txt,shapes.json}` - `configs/650m_moe_latent.toml` (E64, ell192, Fe1024, stacked, cap256, SG-Top1), 2 прогона 01:22:56 и 01:24:32 (eager).
- `shapes.json` - `record_shapes=True` на 1 шаг, суммы по op-строкам (без двойного счёта kernel-строк).

Важно про `attnres_mix`: 01:20:59 и 01:22:02 прямой профиль падал
`RuntimeError: Triton Error [CUDA]: an illegal memory access was encountered` в
`attnres_mix._MixFn.backward` (запуск `_mix_bwd_kernel` на строке 414; `tl.store(GQ + base + i)`
на строке 350 при 1-D `q`/`gq` пишет по `row*D` за пределы буфера). Оба профиля 05 сняты с
runtime-заглушкой `attnres_mix.eligible = lambda q, c: False` (без правки src), то есть это
ветка `loops._MixNorm` после батча 4. В 01:24:41 файл обновлён: после 01:33 probe 1 шага
проходит, шаг ~748 ms (prepare/param_clip холодные 41/24 ms), `_mix_bwd_kernel` 9.2 ms,
`aten::copy_` 73->38 ms, `aten::mul` 45->27 ms; это уже батч 5, не входит в цифры ниже.

## 1. Фазы, median ms/step (в скобках первый прогон, если отличается >2%)

Dense: total 857.3 (833.0); forward 157.2 (153.6); backward 650.7 (629.2); prepare 15.9 (17.8);
scale_grads 3.34 (3.18); param_clip 5.38 (5.73); finite 1.63 (1.87); scrub 3.48 (3.35);
clip_norm 5.92 (5.03); optimizer 10.75 (10.70); zero_grad 1.90 (1.81).
Профилированный шаг: сумма CUDA по user-op строкам 819.8 ms (wall 857, host gaps ~4%).
tok/s: 8192/0.833-0.857 s = 9.6-9.8k.

MoE latent: total 624.8 (617.4; mean 649.7 из-за одного медленного шага); forward 146.5 (144.2);
backward 422.1 (416.0); prepare 22.8 (22.5); scale_grads 1.25; param_clip 5.48 (5.00);
finite 1.74 (1.99); scrub 3.70 (4.28); clip_norm 8.91 (7.54); optimizer 12.21 (11.67);
zero_grad 2.21 (1.79). Сумма user-op CUDA 580.5 ms. tok/s: 8192/0.617-0.625 = 13.1-13.3k.

## 2. Топ-10 user-опов, self CUDA ms/step (run2; скобки = run1/другой шаг)

Kernel-строки (cutlass*, glu_kernel, _quant_fp4_kernel, _mix_bwd_kernel и т.п.) не дублирую:
в profiler они повторяют время родительского aten/autograd-op (`aten::mm` = сумма cutlass-строк,
`_Glu` = `glu_kernel`, `_LowBitLinear` = `_quant_fp4_kernel`).

| # | dense op | ms | MoE latent op | ms |
|---:|---|---:|---|---:|
| 1 | `aten::mm` (bf16 bwd dense linears + head/embed) | 288.0 | `aten::copy_` | 77.9 |
| 2 | `ChunkKDAFunction` + `Backward` (KDA FLA) | 43.2+33.5=76.7 | `aten::mm` | 60.0 |
| 3 | `aten::copy_` | 73.4 | `aten::bmm` (AttnRes 30.4 + expert bmm 27.0) | 57.5 |
| 4 | `aten::mul` | 44.7 | `aten::mul` | 46.2 |
| 5 | `aten::_scaled_mm` (nvfp4 fwd, 352 calls) | 39.1 | `ChunkKDAFunction` + `Backward` | 42.1+28.6=70.7 |
| 6 | `aten::bmm` (весь = `_MixNorm/_mix` bwd dot + alpha@normed) | 31.4 | `aten::mul_` | 27.7 |
| 7 | `aten::mul_` (всё `_MixNorm` stacked.mul_(inv)) | 27.7 | `aten::add_` | 24.6 |
| 8 | `aten::add` (4-D MixNorm 19.0 + residual/glue) | 26.1 | `aten::add` | 24.3 |
| 9 | `_LowBitLinear` = `_quant_fp4_kernel` (активации) | 18.6 | `aten::addcmul_` (MixNorm bwd) | 18.3 |
| 10 | `aten::addcmul_` (MixNorm bwd) | 18.0 | `Optimizer.step#AdamW8Bit` (вкл. `_update`) | 18.2 (phase 12.2) |
| 11 | `_Glu` + `_GluBackward` | 18.3+16.6=34.9 | `aten::bmm` MixNorm / expert | 30.4 / 27.0 |
| 12 | `ParallelAttentionFunction` + `Bwd` (GQA FLA) | 8.3+14.6=22.9 | `aten::addmv_` (MixNorm) | 14.7 |
| 13 | `aten::addmv_` (matmul(normed,qf) fwd/bwd) | 16.5 | `aten::linalg_vector_norm` | 13.2 |
| 14 | `aten::add_` | 15.4 | `ParallelAttentionFunction` + `Bwd` | 7.6+12.6=20.1 |
| 15 | `Optimizer.step` / `_update` | 11.1 / 10.4 | `aten::_scaled_mm` (только shared/latent/KDA) | 7.0 |
| 16 | `aten::linalg_vector_norm` (всё MixNorm) | 13.1 | `_LowBitLinear` = `_quant_fp4_kernel` | 6.1 |
| 17 | head/CE: head mm ~8-10 + `_FusedCE` 1.4 + bwd 2.0 | ~11-12 | `_Glu` + `_GluBackward` | 3.1+3.9=6.9 |
| 18 | `aten::argmin` (block0 int4 refresh) | 6.2 | `aten::argmin` (block0 stacked int4) | 6.0 |

Dense budget (сумма ~820): GEMM 327 (40%; mm 288 + scaled_mm 39); AttnRes depth mix ~190 (23%);
attention KDA+GQA ~155-160 (19%); lowbit quant/prepare/scale ~50 (6%); GLU 34.9 (4.3%);
E=1 router/gate ~7-8; norms/residual/glue ~18; head+CE ~12; tail ~32 (без scale_grads ~29).
MoE budget (сумма ~580): GEMM 94 (16%; mm 60 + scaled_mm 7 + expert bmm 27); AttnRes ~180 (31%);
attention ~146-151 (25%); expert materialise/grad-acc (copy/mul/mul_ 25.1 + add_ 13.1) ~38;
dispatch/gather/scatter/index/sort ~11; router+SG liveness ~20 (из них router mm ~10.9 уже в mm);
GLU 6.9; prepare 22.8 (stacked ternary codes); lowbit quant/scale ~12; head+CE ~12; norms/glue ~15;
tail ~34; block0 stacked int4 dequant ~8 (argmin 5.43 + abs/div).

## 3. Атрибуция остатка по пунктам

(a) KDA/GQA. Dense: FLA/attn kernels 99.6 ms = KDA `ChunkKDAFunction` 43.2 (20 calls = 10 слоёв fwd+recompute)
+ `Backward` 33.5 (10) = 76.7; GQA `ParallelAttention` 8.3 (10) + `Backward` 14.6 (5) = 22.9.
Внутри KDA: `chunk_kda_fwd_kernel_wy` 9.9, `chunk_kda_bwd_kernel_wy_dqkg` 8.8, `chunk_gated_delta_rule_fwd_kernel_h` 6.9,
`chunk_kda_bwd_kernel_intra` 7.7, `chunk_gla_fwd_kernel_o` 6.4, `chunk_gated_delta_rule_bwd_kernel_dhu` 6.4,
`intra_token_parallel` 5.5, `intra_sub_chunk` 4.1, `l2norm_fwd/bwd` 4.6+3.2, `gate_cumsum_fwd/bwd` 2.2+2.0.
Вокруг KDA ещё ~55-60 ms: conv depthwise fwd 5.6 + backward 4.3 (`kda.py:265` `_pack`), `_fused_rms_norm`
fwd 5.0 + bwd 3.2 (`kda.py:301` `_write`), repeat_interleave/transpose copies 23.3
(shapes [4,1536,2048] 10.8 + [4,2048,20,64] 6.1 + [4,2048,2,10,64] 4.1 + [4,20,2048,64] 2.3; `kda.py:226-232`, `kda.py:265`),
silu/silu_bwd 4.7, gate mul 5.1, `clamp_max` 2.6, a_bias add 1.9, where 1.3, cast/prologue остаток ~5-8.
Итого attention dense ~155-160 ms (19%). MoE: KDA 70.7 + GQA 20.1 + окружение ~55 = ~146 (25%);
latent не меняет attention. FLA-ядра - крупнейшая неустранимая статья после GEMM.

(b) copy_/mul/mul_/DtoD. Dense `aten::copy_` 73.4: 45.5 = 485 вызовов `_MixNorm` `stacked[...,i,:].copy_(candidate)`
(bf16->fp32, `loops.py:130-131`); 10.8 = [4,1536,2048] transpose/contiguous перед KDA conv; 6.1+4.1+2.3 KDA
repeat_interleave/раскладка; 1.7 [8192,1280] прочее; DtoD Memcpy всего 0.11 ms (65 calls) - не проблема.
`aten::mul` 44.7: 11.5 = `_MixNorm.backward` `grad.mul(inv)`; 6.2 = lowbit `dx=dg*scale` [8192,5120]; 5.7 [8192,1280]
(там же + KDA); 5.2 E=1 gate*expert; 5.1 KDA gate; 5.2? остальное. `aten::mul_` 27.7 целиком `_MixNorm`
`stacked.mul_(inv)` 61 вызовов (`loops.py:137`). MoE `copy_` 77.9: 39.9 MixNorm + 10.8 stacked expert
`code.to(bf16)`/буферы [64,1024,192] 86 calls и [64,192,1024] 43 calls + 10.1 KDA transpose + 6.6+4.6 KDA repeat;
DtoD 0.37 ms (231). MoE `mul` 46.2: 10.1 stacked `scale*code` ([64,1024,192] 7.0 + [64,192,1024] 3.1),
12.6 MixNorm grad*inv, 6.4 KDA, 5.1 4-D MixNorm, 4.6 lowbit dx scale; `mul_` 27.7 = MixNorm 21.5 + expert
weight refresh 4.2.

(c) index/gather/scatter (MoE dispatch, latent width 192). `aten::topk` 3.0 (30 calls [8192,64], margins topk(2)),
`aten::sort` 1.61 (30 [8192], argsort dispatch), `_index_put_impl_` 2.03 (31 calls), `aten::index` 0.92 (90 [8192,192]/[8192]),
`aten::gather` 0.81 (56), `scatter_add_` 0.89 (105), dispatch mul weights 2.3, copy_ [16384,192] 0.31,
sum [64,256,192] 0.96. Итого dispatch ~11 ms (2%), `getitem` в топ-100 отсутствует. Dense: gather 0.4 (int4),
index_put 0.02; E=1 shortcut убрал sort/gather/scatter.

(d) Optimizer. Dense phase 10.75 ms, MoE 12.21 ms; `Optimizer.step#AdamW8Bit.step` = 499 (dense) / 572 (MoE)
запусков Triton `_update` (по одному на параметр, `optim/eightbit_triton.py:39,112`, `optim/eightbit.py:617-660`);
запуски мелкие, GPU time 10.4/10.2 ms. zero_grad 1.9/2.2 (3.1/3.9 в user-строках). Потолок экономии тут
только агрегация параметров в меньшее число запусков.

(e) quantise/`_quant_fp4_kernel`/prepare. Dense `_quant_fp4_kernel` 18.6 ms / 212 вызовов (активации fp4;
кэш по `x._version` даёт 212 вместо 352, `lowbit_mm.py:264-305`). prepare 15.9-17.8: fused ternary
`_prepare_ternary_kernel` 2.05 + `_abs_sum_kernel` 2.02 + `_fill_scale_kernel` 0.2 = 4.3 (176 слотов,
`lowbit_mm.py:385-458`); block0 int4 `refresh_int4` (`lowbit.py:97-111`): argmin 6.18 + abs 1.88 + gather 0.41
+ div 0.57 ~= 9.0; остаток ~2.5-3.5 scale/copy. MoE prepare 22.5-22.8: fused lowbit prepare всего 0.9 ms
(162 слота, мелкие матрицы), а доминирует `_StackedExperts._prepare_ternary_codes` (`moe.py:390-403`):
45 тензоров / 566M весов заново `abs/mean/div/round/clamp/to int8` + новая аллокация 566 MB каждый шаг.
MoE `_quant_fp4_kernel` 6.1 ms (212 вызовов, узкие матрицы).

(f) GLU. Dense `_Glu` 18.3 (60 вызовов = 30 реальных + 30 recompute) + `_GluBackward` 16.6 (30) = 34.9 ms (4.3%),
один Triton kernel на вызов (`fused.py:194-218`, `block.py:217-218`). MoE: stacked `[64,256,1024]`
`_Glu` 30 calls 3.0 + bwd 15 calls 3.76; shared `[8192,128]` 0.08+0.10; итого 6.9 ms (1.1%).

(g) head/CE. CE уже fused: `_FusedCE` 1.39 (8 calls [2048,32773]) + `_FusedCEBackward` 2.02 (4) = 3.4 dense;
MoE 1.56+1.50=3.1 (`loss.py:110-143`, `ce_fused.py:83-165`). Head mm: dense fwd 3.79 (8 calls
[2048,128]x[128,32773]) + bwd mm 1.58+1.57+1.47+1.42+0.54+0.53+...; head+CE ~11-12 ms (1.4%), MoE ~11 (1.8%).
Модульные бакеты forward/head 2.0 + backward/head 2.3 подтверждают: не цель.

(h) liveness (только MoE SG-Top1). ~20 ms (3.2%): `_PrefixCenter` 2.71 (30 вызовов = 15 слоёв x fwd+recompute,
`moe.py:100-119,836-910`), LayerNorm 2.59 fwd + 2.03 bwd, router logits mm 5.63 fwd (56 вызовов
[8192,1280]x[1280,64]) + bwd mm 2.70+2.53, margins `topk(2)` 2.99 (30 calls), `_column_quantile`
`kthvalue` 0.77 (30), pending_router_mean `mean` ~1-2, pending_hits/expert_hits add_ <0.3,
`update_balance` (`moe.py:974-1070`). Почти всё считается дважды: forward и recompute при grad_checkpoint.

## 4. Батч 5: 5-8 убийств (<=100 строк)

| # | kill | file:line | save ms | риск |
|---:|---|---|---:|---|
| 1 | Довести fused AttnRes `attnres_mix` fwd+bwd (уже починен 01:24:41; нужен parity/BPB-гейт и повторить профиль). Убивает `_MixNorm` copy_ 45.5, mul_ 27.7, vector_norm 13.1, addcmul_ 18.0, bmm 31.4, addmv_ 16.5, add 19.0, mul 17.5. | `model/attnres_mix.py:36-433`, `model/loops.py:152-170`, `model/model.py:530-607` | 160-180 dense / 150-170 MoE | средний: fp32 порядок ~1e-6; backward gq детерминированно; graph-safe |
| 2 | После fused смешивания снять `checkpoint(read_segment)` (уже измерено: -39 ms, +2.8 GiB, пик 11.37 GiB влезает в 16). | `model/model.py:547-569` | ~39 eager (dense) | средний: память/капчур; bit-identical |
| 3 | Fused prepare для stacked экспертов: один/два Triton kernel-прохода bf16 shadow -> int8 code + bf16 weight in-place, предаллокированные буферы; убрать `code.to(bf16)` копии и per-step 566 MB аллокации. | `model/moe.py:383-403,436-480`, `model/quant.py:263-275` | 25-32 MoE (prepare 22.8 + часть copy/mul 25) | средний: exact threshold/tie parity; версии буферов; граф-фиксированные указатели |
| 4 | Exact dscale + включить fp4 backward (`dw` уже проходит 200-step: -66.7 ms, `both` был -149.5 ms, но quality FAIL из-за cheap dscale; сейчас WIP в `output_dscale/both_dscale`). После exact - прогнать 200-step BPB. | `model/lowbit_mm.py:515-650`, `model/fp4_bwd.py:284-460`, config `lowbit_backward` | 65-150 dense (граф; eager mm 288) / 8-15 MoE | средний-высокий: quality gate и graph capture dx/both; падение mm -> fp4 |
| 5 | KDA/GQA обвязка: fused conv+silu fwd/bwd, убрать `repeat_interleave` (broadcast kv в FLA), fused decay clamp+a_bias+casts, fused write rmsnorm+gate. | `model/kda.py:157-241,265-306`, `model/gqa.py:68-85`, `dormouse-kernels/.../kda_fla.py` | 20-30 dense и MoE | средний: fp32 KDA-контракт (bf16 KDA refuted), порядок ассоциации |
| 6 | Block0 int4: fused E2M1 quant kernel (вместо argmin [rows,32,8] + abs/div/gather), in-place refresh; stacked int4 то же. | `model/lowbit.py:31-57,87-116`, `model/moe.py:199-211,405-411` | 8-9 dense / 8 MoE | низкий-средний: tie-break argmin и exact grid |
| 7 | Tail/liveness: `scrub_bf16_` не срабатывает в MoE (nan_to_num fallback 537 calls, 3.6 ms) - metadata по dtype-группам; свернуть `_grads_finite/_clip_grads_` в один проход; в MoE не обновлять liveness в recompute и заменить margins topk(2)/mean на дешёвые. | `train/gradclip.py:110-123,177-230`, `train/step.py:39-108`, `model/moe.py:836-1073,1248-1395` | 4-6 dense / 10-13 MoE | низкий: контроллер/семантика finite-шага, graph-safe fixed shapes |
| 8 | (после #3/#4, quality-риск) MoE dispatch: cap256 = 16384 слота на 8192 токенов (2x bmm/gather), 13-15% дропов; compact/dropless grouped pass или overflow-тюнинг, slots=mean+overflow. | `model/moe.py:1248-1259,1331-1395` | 13-18 MoE (половина expert bmm 27 + gather ~5) + качество | высокий: новый grouped путь, graph fixed shapes; сначала отдельный quality-прогон |

Сумма #1-7 консервативно: dense ~250-300 ms (857 -> ~560-600 eager; с graph replay и #4 на 200 steps ожидаемо ~500-550); MoE ~210-240 ms (625 -> ~385-415).

## 5. Что нужно для 200k ток/с

200k tok/s при 8192 ток/шаг = 40.96 ms/step; текущее: dense 833-857 ms (9.6-9.8k tok/s, нужно x20),
MoE latent 617-625 ms (13.1-13.3k tok/s, нужно x15). Увеличение tokens/step не спасает: фиксированная
часть шага ~40-60 ms только амортизируется, а per-token work (GEMM/attention/pointwise) растёт линейно;
потолок при T->inf = 1/per-token-ms = ~10-11k dense, ~14-15k MoE.

Цифры из профиля:
- Attention (KDA+GQA): dense ~155-160 ms (19%, FLA ядра 99.6: KDA 76.7 + GQA 22.9); MoE ~146-151 ms (25%, KDA 70.7 + GQA 20.1).
  Это в 3.5-3.7x больше всего бюджета 41 ms. Нужно x10-15: fused conv/norm/repeat/gate (пункт 5, -25 ms),
  убрать recompute attentions (-35 ms, но +8.6 GiB не влезает в 16 GB), либо радикально быстрее KDA kernel /
  меньше KDA-слоёв. GQA 20-23 ms на 5 слоёв - уже близко к пределу FLA.
- GEMM: dense 327 ms (40%): `_scaled_mm` fwd 39 ms на 19.7 TFLOP = ~505 TFLOP/s fp4 (79% от 640 TFLOP/s пика 5070 Ti),
  bf16 backward `aten::mm` 288 ms на 19.7 TFLOP = 68.5 TFLOP/s (cutlass_80 64x64 tiles; ~40% bf16 пика). Всего
  lowbit исполняет 39.4 TFLOP/step (forward+recompute+bwd) = 4.8 GFLOP/token; для 200k нужно ~960 TFLOP/s
  только на GEMM при той же математике -> 650M dense на одной 5070 Ti недостижим (даже 100% fp4 даёт ~64-100k tok/s
  ceiling по GEMM). Нужен fp4 backward (both) + отказ от recompute forward (или модель/GPU в ~2-4x меньше).
- MoE GEMM: 94 ms (16%): mm 60 (в основном bf16 backward lowbit-слоёв) + expert bmm 27 (bf16, M=256/эксперт,
  1.16 TFLOP/step = 43 TFLOP/s) + scaled_mm 7. Всего ~6.5-7.5 TFLOP/step = 0.8-0.9 GFLOP/token; 200k требует
  ~160-180 TFLOP/s. Достижимо только если: (i) expert bmm -> fp4 (27->8-10 ms), (ii) lowbit backward -> fp4
  (exact dscale; mm 60->~10), (iii) убрать 2x паддинг cap256 (expert bmm 27->13.5 + dispatch), (iv) prepare
  stacked экспертов 22.8 -> ~2 (fused kernel), (v) tail/optimizer ~34 -> ~8 (агрегация 572 запусков `_update`).
- Pointwise floor: dense ~330 ms (40% без GEMM/attention): AttnRes ~190, GLU 35, lowbit quant/prep/scale 50,
  tail 32, norms/glue 18, E=1 gate 8, head/CE 12. MoE ~335 ms (58% после вычета GEMM/attention; включая router/liveness 20,
  expert materialise 38, dispatch 11, prepare 23, block0 int4 8). После fused AttnRes (190->~20) и fused stacked
  prepare (23->~2) floor падает до ~130 dense / ~170 MoE; этого всё ещё в 3-4x больше бюджета 41 ms. Для 200k
  нужен fused pointwise (AttnRes + KDA prologue + prepare + tail) почти до нуля и fp4 везде.

Вывод: 200k ток/с на одной RTX 5070 Ti недостижимы для dense 650M; для MoE latent это возможно только
как комбинация всех четырёх: fused AttnRes (~-170 ms), fp4 experts+backward с exact dscale (~-60..-80 ms),
compact dropless dispatch (~-20 ms), fused prepare/tail/liveness (~-40 ms) плюс x3-5 ускорение KDA
(или меньше KDA-слоёв). Ближайшая реалистичная цель батча 5: dense ~0.55-0.60 s (14-15k tok/s),
MoE ~0.38-0.42 s (19-21k tok/s); 200k требует уже другого масштаба модели/железа или алгоритмического
сокращения FLOP/token в 3-4x.
