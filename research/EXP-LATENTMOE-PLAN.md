# EXP-LATENTMOE-PLAN - Kimi K3 Stable LatentMoE screen (EXPONENT HUNT)

Дата: 2026-12-23. Статус: код и конфиги готовы, CPU-тесты зелёные, GPU не запускался
(карта занята SG-Top1 full S2). Дизайн: arXiv:2607.24653 §2.3, eq. 11-12, 14.

## Дизайн

K3 eq. 11: `z = W_down x`, `u = sum_{i in T_k} p_i E_i(z)`, `y = shared(x) + W_up RMSNorm(u)`.
Роутер читает полный `x` (d=768), не латент; routed-эксперты работают в `z` ширины `ell`.
В нашем коде: `moe_latent = ell` (0 = старый путь, бит-в-бит не тронут), тот же
SG-Top1/QB контроллер (`balance_bias`, causal prefix-mean router input, raw sigmoid gate,
top-1, capacity dispatch, `moe_capacity=512`). Shared-эксперт полной ширины `d_ffn=256`.
Routed SwiGLU в латенте: hidden `moe_expert_ffn = 2*ell` (384/512/768).
`W_down: 768->ell`, `W_up: ell->768`, `RMSNorm(ell)` перед `W_up`; все три в active FLOPs.
Controller env как в текущем SG-Top1 S2: `DORMOUSE_SG_CTRL=sign`, `DORMOUSE_SIGN_ETA=0.05`,
`DORMOUSE_ROUTER_MEAN_BETA=0.2`. SiTU-GLU и histogram-QB в этот экран не входят.

## Числа (meta-build, ternary_native/nvfp4, 12L d768 KDA/KDA/GQA, vocab 32773)

| arm | E | ell | Fe | total params | active params | active % | steps equal-FLOPs | dense_small F / params |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| e64_l192  | 64  | 192 | 384 | 202,553,777 | 35,336,594 | 17.4% | 4332 | 501 / 35,325,008 |
| e128_l192 | 128 | 192 | 384 | 373,015,025 | 35,926,418 |  9.6% | 4261 | 523 / 35,933,264 |
| e64_l256  | 64  | 256 | 512 | 335,854,769 | 38,581,394 | 11.5% | 3968 | 619 / 38,587,472 |
| e128_l256 | 128 | 256 | 512 | 638,436,593 | 39,171,218 |  6.1% | 3908 | 640 / 39,168,080 |
| e64_l384  | 64  | 384 | 768 | 715,702,961 | 46,840,466 |  6.5% | 3268 | 918 / 46,854,224 |
| e128_l384 | 128 | 384 | 768 | 1,395,772,145 | 47,430,290 | 3.4% | 3228 | 939 / 47,434,832 |

`steps equal-FLOPs` = 800 * 191,351,932 / active_params (legacy dense 800 шагов, nominal
6*N_active*tokens). Short screen: `--steps 1000` (8,192,000 токенов). `active_flops/token =
6*N_active`; `dense_small` = `moe_experts=0`, один SwiGLU ширины F, total=active, те же
steps/tokens, расхождение active params <=0.033%. Конфиги: `research/latentmoe/*.toml`
(6 LatentMoE + 6 dense_small controls), runner: `research/latentmoe_run_audit.py`.

## Что мерим

- params total/active, active fraction, nominal active FLOPs/token и train FLOPs;
  из journal дополнительно `lowbit_flops`, `moe_route`, `graph_replay`.
- liveness (`sgtop1_audit.audit_model`): router grad 12/12, nnz/row_cov, gate std/range,
  dead_zero/dead_frac/load_max_ratio/entropy, dropped_before_audit и audit dropped,
  bias_sat/bias_abs/step_err, controller_fp32, hits_sum_ok; train_hits_total/ratio/entropy.
- BPB: final eval (`eval_batches=16`, eval_every=1000) из `run.jsonl` / `liveness.json`.

## Гейты

S0 (CPU, уже пройдено): `pytest tests/test_latent_moe.py tests/test_sg_top1.py -q` -> 29 passed;
`ruff check`/`format --check` и `mypy` на изменённых файлах clean; 12 конфигов
загружаются и meta-build совпадает с таблицей; default `moe_latent=0` снимок SG-Top1 цел.

S1 liveness (1000-step short, после освобождения карты):
- L1: params/FLOPs в `liveness.json` совпадают с таблицей (<=1%).
- L2: `router_grad_layers_pos=12/12`, `router_grad_nnz_min>0`, finite, `router_row_cov_min>=0.80`.
- L3: loss/BPB finite, `hits_sum_ok=true`, `controller_fp32_after_bf16_train=true`.
- L4: `gate_std_min>0.01`, `gate_in_range_min_frac>0.50`.
- L5: `dead_frac_max<=0.20`, `load_max_ratio_max<=3.0`, `entropy_norm_min>=0.85`.
- L6: `bias_sat_frac_max<=0.50`, `bias_abs_max<=1.0`, `bias_step_layers_moved=12/12`.
- L7: audit `dropped_total=0`; train `dropped_before_audit <= 0.1%` routed assignments
  (1000 steps * 8192 * 12 = 98.3M assignments; 0.1% = 98.3k). Если capacity 512 держит
  ratio<=3, drops должны быть 0.
- S1 PASS = L1-L7 на 1000 шагах; FAIL любой -> arm закрывается, причина пишется в RESULT.

S2 full equal-FLOPs (только S1-PASS arm, один seed 0): BPB <= SG-Top1 equal-FLOPs BPB
ИЛИ BPB <= dense_small equal-FLOPs BPB - 0.02. Сравнение только с тем же steps/tokens
и тем же seed; dense_small контроль запускается на тех же steps, что и arm.

## GPU-часы (оценка от S2: 1000 шагов SG-Top1 = 1844 s = 0.51 ч при 192.5M total/31.0M active)

Оценка: время шага ~ optimizer/scan по total params + active FLOPs, ±30%.

| arm | short 1000 | full equal-FLOPs | dense_small short / full |
|---|---:|---:|---:|
| e64_l192  | 0.55 ч | 2.4 ч | 0.3 / 1.3 ч |
| e128_l192 | 0.70 ч | 3.0 ч | 0.3 / 1.4 ч |
| e64_l256  | 0.65 ч | 2.6 ч | 0.3 / 1.5 ч |
| e128_l256 | 1.00 ч | 3.9 ч | 0.3 / 1.5 ч |
| e64_l384  | 1.10 ч | 3.6 ч | 0.4 / 1.7 ч |
| e128_l384 | 1.70 ч | 5.5 ч | 0.4 / 1.7 ч |

Порядок: (1) 1000-step short 4 лёгких arm (e64/e128 x l192/l256) + их dense_small ~4.2 ч;
(2) при наличии бюджета e64_l384 (+dense) ~1.5 ч short; (3) full equal-FLOPs только
победитель + его dense ~3-5 ч. e128_l384 (1.4B total) на 16 GB карте с чужими процессами
рискован по VRAM и optimizer time: запускать последним/пропустить при <12 GB free.

## Команды (после S2; чекпоинты не пишутся, диск не растёт)

```bash
cd /home/sehaxe/dormouse2/wt-v3
export DORMOUSE_SG_CTRL=sign DORMOUSE_SIGN_ETA=0.05 DORMOUSE_ROUTER_MEAN_BETA=0.2
.venv/bin/python research/latentmoe_run_audit.py --config research/latentmoe/e128_l192.toml --device cuda --steps 1000
.venv/bin/python research/latentmoe_run_audit.py --config research/latentmoe/dense_e128_l192.toml --device cuda --steps 1000
# full equal-FLOPs: убрать --steps, tokens в конфиге уже равны таблице
```

## Риски и оговорки

- Total params растут с ell/E (202M..1.4B): это цена латентной ёмкости; active FLOPs
  контролируются таблицей, total фиксируется в отчёте. e128_l384 почти 7x SG-Top1 total.
- QB баланс остаётся главным риском: S2 sign eta=0.05/beta=0.2 ещё идёт; если он не
  удержит load, LatentMoE наследует тот же контроллер и провалит L5/L7 так же.
- W_down/W_up/RMSNorm добавляют 3.5-7.1M active params (11-20% active): сравнение с
  SG-Top1 и dense_small идёт по равным active FLOPs, не по равным total.
- Эквивалентность E=1 плотному пути не точная (raw sigmoid gate + RMSNorm(u)); точный
  dense-путь = `moe_latent=0`, он закреплён снимком test_sg_top1.
- Capacity dispatch в латенте проверен CPU-паритетом с eager; CUDA-graph replay
  проверить первым GPU-прогоном (test_graph_moe паттерн).
- SiTU-GLU (§2.3.2) и histogram-QB (§2.3.3) не включены; это следующий фактор после
  подтверждения латентного выигрыша.
