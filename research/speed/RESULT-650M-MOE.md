# SPEED-FP4-MOE RESULT (2026-12-24, CPU-only, wt-v3)

GPU не запускался; live 650M pretrain не тронут (`train/*`, `data/*`, `lowbit_mm.py`,
`fp4_bwd.py` не редактировались). Изменения вступят в силу со следующего рестарта.

## 1. Кэш кодов (quant.py)
- `DORMOUSE_STEP_CODE_CACHE` управляет `_step_cache` (quant.py:50). Теперь **по умолчанию ON**
  (`!= "0"`), `set_step_code_cache()` / `step_code_cache_enabled()` — API (quant.py:187-192).
- Что кэшируется: `lowbit_mm` через `quant.cached_read` держит `_int8_codes` (int8),
  `_packed` (fp4), `_dtype_codes` (bf16), `_weight_scale` (e4m3 tile) по слоту модуля,
  ключ `(shadow identity, shadow._version, _step_gen)`. `quant._code_cache` — отдельный
  full-cache для `cached_ternarized`/`quant.prepare`.
- Почему на 650M (body-only graph, adamw8bit) вес «пересобирался на каждый вызов»:
  `GraphStep` ставит `set_code_cache(False)` (graph.py:359), trainer при grad_checkpoint
  тоже (trainer.py:243). При `_step_cache=False` `cached_read` (quant.py:203) делает
  early-return `build()` на каждом не-force вызове: `lowbit_mm.prepare` записывал 176
  build-ядер, а forward/recompute-вызовы `ternary_linear` записывали ещё ~4×176 сборок
  внутри capture-графа (не видны в `code_builds`).
- Исправление: с дефолтным `_step_cache=True` не-force вызовы в том же шаге/gen бьют в
  запись, которую `lowbit_mm.prepare(force=True)` перезаписывает ядрами внутри графа
  на каждом replay. Инвалидация: `_version` при in-place обновлении веса (в т.ч.
  `stochastic_round_bf16_` делает `dest.copy_`, version растёт), `begin_step_code_cache()`
  на новом prepare, `force=True` на prepare. При `DORMOUSE_STEP_CODE_CACHE=0` поведение
  старое (build на каждый вызов).
- `quant.prepare` теперь выполняет `_step_prepare`-хуки модулей даже при `_code_cache=False`
  (quant.py:263-276) — это нужно для кодов stacked-экспертов в body-only графе.
- Память: full-cache ~2.1 GiB (включая bf16 копию), step-cache для 650M dense — без
  bf16-копии (~0.94 GiB по плану), для stacked E64 Fe160 — ~0.59 GiB int8 кодов.
- Тесты: tests/test_quant.py — 3 новых (дефолт ON; reuse/инвалидация по version/step/force;
  hook при `_code_cache=False`).

## 2. 650M-MoE конфиги (research/speed/)
- `650m_moe.toml`: 15L d1280, KDA:KDA:GQA, AttnRes P1, SG-Top1 top-1 E64, Fs=256, Fe=160,
  stacked, capacity=256 (mean 128 => 2× padding). **Fe=156 не собирается при
  hi_precision_blocks=1**: блок 0 становится `int4_native`, а `_StackedInt4` требует
  Fe и in_dim кратны 32 (ошибка meta-build). Fe=160 — ближайшее кратное 32.
- `650m_moe_latent.toml`: E64, latent ell=192, Fe=1024, Fs=128, stacked, capacity=256.
- Meta-build + `config_validate.validate()` + preflight dry-run (`allow_dirty=True`,
  stdin `n`) прошли без refusals. Числа (`research/speed/measure_650m_moe.py`):

| config | total params | active nominal | active FLOP-params | pad | fwd/token | step TFLOP | est @41 TF/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| dense 650M (live) | 659.55M | 659.55M | 645.1M | - | 1.37G | 44.97 | 1.093 s |
| E64 Fe160 cap256 | 675.50M | 94.89M (14.05%) | 84.99M (12.6%) | 2.0× | 222.1M | 7.28 | 0.177 s |
| latent E64 ell192 Fe1024 | 651.91M | 94.53M (14.50%) | 84.62M (12.9%) | 2.0× | 220.6M | 7.23 | 0.176 s |
| E128 Fe96 cap256 | 794.70M | 92.44M (11.6%) | 82.5M | 4.0× | 232.0M | 7.60 | 0.185 s |
| E64 Fe156 hp0 | 660.76M | 94.66M (14.3%) | 84.76M | 2.0× | 221.2M | 7.25 | 0.177 s |

active nominal включает 9.91M AttnRes (FLOP-активны только ~0.04M при P1); FLOP-активный
budget ~85M = 12.6–12.9% total. Оценка 0.177 с — algorithmic floor при текущей
эффективности 41 TF/s; с dispatch/pointwise/optimizer/не-GEMM частями реалистично
0.25–0.35 с после code cache + cap256 (E64). Против dense 1.093 с это 3–4×, не 1.8–2.4×.

## 3. MoE dispatch (moe.py)
- `_StackedExperts`: коды ternary теперь кэшируются `[E,F,in]` int8 один раз в
  `_prepare_ternary_codes` (moe.py:295-303), hook `_step_prepare` (moe.py:155-156);
  forward берёт кэш через `_ternary_code` (moe.py:305-315) с инвалидацией по
  `_version`/`_apply`. `_StackedTernary.forward` (moe.py:68-90) читает в dtype модели
  (`scale.to(dtype) * code.to(dtype)`), без fp32-промежутка; backward scale-grad по-прежнему
  fp32-сумма. Это убирает тернаризацию всех E*Fe*d весов на каждый forward/recompute.
- `_forward_stacked`/`_forward_capacity`: убран `token_ids = arange.repeat_interleave`;
  `read_at = gather` при top_k=1 или `gather // top_k`; `_lane` кэшируется (moe.py:1087);
  общий `_stacked_pass` (moe.py:1097). Host sync/`.cpu()`/`.item()` в dispatch нет
  (`_counts` через `index_add_`).
- Новый `moe_dispatch="overflow"` (config_validate.py:203-226, moe.py:1124-1162): два
  фиксированных прохода `capacity` + `round8(mean)` (graph-safe, без host read), дропы
  считаются по `cap + overflow`. CPU-тесты: эквивалентность capacity(cap+ov) по loss и
  всем градиентам, эквивалентность eager при slack, счёт дропов при tight cap.
- Dropless/grouped оценка: `torch._grouped_mm`/`grouped_mm` на sm120 не graph-safe
  (fallback + `offs.cpu()`), Triton persistent grouped GEMM без GPU-прогона не
  проверяем — оставлено на GPU-окно. Практический выигрыш сейчас даёт capacity=256
  (2× mean у E64) вместо 512 и кэш кодов; `overflow` позволяет tail-буфер ~1×mean.
- Тесты: `tests/test_quant.py tests/test_moe_dispatch.py tests/test_latent_moe.py
  tests/test_config.py` -> **118 passed** (CPU, `CUDA_VISIBLE_DEVICES=""`). Более широкий
  набор: 159 passed, 1 skipped (CUDA), 2 failed — предсуществующая ошибка окружения
  (`/mnt/.../data-token-hard15/train.bin` отсутствует), не связана с правками.
  ruff check/format и mypy по изменённым файлам — чисто.

## 4. «Теоретический максимум» для 650M-MoE
Допущения: текущая эффективность 41 TF/s = 8.5% fp4 peak => fp4 peak ≈ 482 TF/s;
«fp4 fwd+bwd 50% peak» = 241 TF/s; не-GEMM (KDA/GQA ядра, нормы, head/embed) остаются
на 41 TF/s (0.034 с/шаг у MoE).

| сценарий | FLOPs/step | время @41 TF/s | @50% fp4 peak | tok/s @50% |
|---|---:|---:|---:|---:|
| dense 650M (fp4 fwd, bf16 bwd) | 44.97T | 1.093 s (замер) | 0.187 s (all-fp4 floor) | 44k |
| E64 Fe160 cap256 | 7.28T | 0.177 s | 0.058 s | 141k |
| E64 Fe160 dropless (~1.05×) | ~6.8T | ~0.166 s | ~0.054 s | ~152k |

Что осталось для максимума: (1) fp4 backward dx/dw без dense-identity (fp4-bwd агент);
(2) Triton/CUTLASS grouped GEMM по device counts + fused gather/scatter (убрать 2×
padding и argsort/index_add); (3) fp4 для экспертных GEMM (сейчас stacked читает bf16);
(4) KDA/GQA/pointwise/optimizer — предел ~0.03–0.05 с; (5) качество/liveness: SG-Top1
без dropless и с load_max_ratio 4.3–4.6 нельзя запускать длинно; нужен matched dense
control и проверка dropped/bias saturation.

## 5. Проверить на GPU после 21:50 (по порядку)
1. 650M dense: `DORMOUSE_STEP_CODE_CACHE` default on vs `=0`, 50–100 шагов, loss/BPB
   bit-parity, peak GiB, число lowbit kernels/`code_builds`, step_s (ожидание: меньше
   повторов `ternary_codes`/cast, peak не выше).
2. 650M-MoE `650m_moe.toml` 20–50 шагов: peak VRAM (code cache ~0.59 GiB + weights),
   step_s, dropped/load_max_ratio/bias, loss vs dense на тех же батчах.
3. `overflow` vs `capacity` vs `stacked` на одном seed; `moe_capacity` sweep 192/256/320;
   проверить, что capture проходит и replay читает новые коды экспертов.
4. Если включён fp4 dx/dw — отдельный тест graph replay 12+ слоёв, 3584+ токенов,
   compute-sanitizer; не смешивать с MoE-замером.
5. Замерить профиль MoE-шага (CUDA events по фазам): bmm экспертов, gather/scatter,
   router/QB, code prepare, optimizer; от этого решать, писать ли Triton grouped GEMM.
