# TODO Ideal Engine — 350 пунктов (A–T)

Статусы: DONE = сделано и верифицировано дебаггерами/тестами; PARTIAL = сделано частично; TODO = не сделано; NOT_RUN = гейт/замер не гонялся; BLOCKED = нужен вердикт/доступ; REJECTED-MEASURED = измеренно отвергнуто, возврат только новым механизмом.
Обновляется менеджером по ходу волн. Диск-гард: свободное место /home держать ≥3 GiB, чистка только кэшей.

## A. Интеграция и свап (20)
- [TODO] A01 Смержить ветки M2,M3,M4,M5,M6,M7,M8,M9,M10,M1 в локальную v3 по очереди с проверкой PASS
- [TODO] A02 Разрешить конфликты слияний с сохранением обеих семантик, журнал конфликтов
- [TODO] A03 Кросс-модульный CPU сьют по интегрированному дереву (config/checkpoint/trainer/decode/conveyor/quant/data)
- [TODO] A04 Интеграционная проба: 1-step train tiny M1+M7 без round(tensor) краша
- [TODO] A05 M7 float-fallback удаление после M1 (гейт: trainer тесты + tensor проба)
- [TODO] A06 checkpoint_id wiring на верифицированных сайтах (serve/evaluate/chat_eval/M7)
- [TODO] A07 Пуш интегрированной v3 на origin
- [TODO] A08 Проверить автозакрытие PR #7–#16 после пуша v3
- [TODO] A09 SWAP-compare harness: интегрированная v3 против замороженного f9c (39 required rows)
- [NOT_RUN] A10 GPU tok/s обеих сторон в одном окне (бенч-строки SWAP)
- [NOT_RUN] A11 BPB при фиксированных шагах новая против старой
- [TODO] A12 Решение cross-compat чекпоинтов: конвертер или архив (не требовать в SWAP)
- [BLOCKED] A13 Свап main только после зелёного SWAP-гейта и слова пользователя
- [TODO] A14 Branch protection и required checks на ветке v3
- [TODO] A15 Убрать модульные ворктрии после подтверждённого мержа
- [PARTIAL] A16 Архив грязного старого дерева (бандлы есть, инвентарь неполный)
- [TODO] A17 PassSignals 4-arg: подключить loop_pass_rank после M8 без смены семантики по умолчанию
- [TODO] A18 checkpoint_id на продовых лоадерах подтвердить тестом смены чекпоинта
- [TODO] A19 INTEGRATION-REPORT.md с таблицей мерджей/конфликтов/тестов
- [PARTIAL] A20 Диск-гард ≥3 GiB на всех волнах (механизм есть, 22.6 GiB на момент списка)

## B. M1 step/graph/eightbit (25)
- [DONE] B01 Device StepResult: loss/grad_norm/bad_steps тензоры, один stacked boundary read
- [DONE] B02 F1 cap→mask→scrub→clip→step (seeded inf rescue, unseeded bad)
- [DONE] B03 F2 единый bad_steps (loss non-finite OR post-cap grad non-finite)
- [DONE] B04 Eightbit device coeffs без pinned H2D, k=1,2,7,50 бит-бит против oracle
- [DONE] B05 Optimizer pass: masked shares device divisions, zero-mask LoudError
- [DONE] B06 Graph boundary sync 5→1, step 2→1, sync_total 39→27 по harness
- [DONE] B07 Eightbit prepare fp64 scratch out= буферы, prepare −30% CPU proxy
- [DONE] B08 Postopt дебаггеры A/B PASS
- [TODO] B09 GPU paired bench step/graph против старого в одном окне
- [BLOCKED] B10 fp4 dx под CUDA graph сегфолтит: root-fix или оставить load-refusal
- [TODO] B11 int(total_mass) fp32 exactness LOW при >2^24 токенов/шаг: int64 путь
- [TODO] B12 Boundary counters.check только на границах в интегрированном дереве подтвердить
- [TODO] B13 Journal lifetime flush cadence в интегрированном дереве подтвердить
- [TODO] B14 Eager parity loss curve бит-бит при фиксированном сиде (regression)
- [TODO] B15 Graph capture/refusal матрица: dx/both отказ, dw/off разрешены
- [TODO] B16 AdamW8Bit 395→2 launches (bucketed) портировать из грязного дерева в v3 или подтвердить эквивалент
- [TODO] B17 Resume int8 codes cast-back при typed fused pointers (баг грязного дерева)
- [TODO] B18 StepResult null-off-boundary запинить тестом в v3
- [TODO] B19 Bad-step counter accounting при NaN-шагах (optimizer step на нулевых grads) подтвердить документацией
- [TODO] B20 Eager nan_guard семантика равна graph scrub (loss-only против loss+grad)
- [TODO] B21 Sync census интегрированного дерева = 0 per-step на продовых путях
- [TODO] B22 Compile-vs-graph parity на малых формах (compile не быстрее graph; зафиксировать цифрой)
- [TODO] B23 Serve decode CUDA graph capture (отдельный захват вне трейна)
- [TODO] B24 FP4-dw покрытие 117/117 в интегрированном дереве подтвердить
- [TODO] B25 Deferred-dscale stash в v3: consume-once после M5 фикса подтвердить кросс-тестом

## C. M2 data (20)
- [DONE] C01 TokenBin/SFTBin API f9c сохранены, детерминированные window_starts
- [DONE] C02 token_bytes возврат + id_to_token восстановлен, бридж убран
- [DONE] C03 Prefetch LoudError на коротком файле с f9c формулировкой
- [DONE] C04 Slice-copy вместо gather: 64×4096 0.571мс против 1.119мс, bitwise equal
- [DONE] C05 window_starts memo 1-entry: double RNG draw убит, пробы A–D PASS
- [DONE] C06 Postopt дебаггеры A/B PASS
- [TODO] C07 Persistent prefetch worker вместо thread-per-step (очередь #3 аудита)
- [TODO] C08 Pinned pipeline фактическая реализация (сейчас design hook)
- [TODO] C09 Пакет data ≤650: резать manifest/eos/minhash/grounding/replay силами их владельцев
- [TODO] C10 Scope 383 против MINIMAL 330: безопасных удалений нет без потери семантики (решение зафиксировано)
- [TODO] C11 GPU prefetch стенд: host-gap ≈0 на pinned пути
- [TODO] C12 Dedup на сыром не-дедуплицированном пуле: замер мультипликатора при сборке
- [TODO] C13 Quality filter A/B на BEST-DATA (BPB при равных токенах)
- [TODO] C14 SFT eval_bytes_per_token на реальном heldout манифесте подтвердить
- [TODO] C15 Manifest gate: расхождение данных с манифестом = отказ загрузки
- [TODO] C16 EOS-сепарация потоков в продовом миксе подтвердить
- [TODO] C17 Tokenizer train-only по финальному миксу: артефакт и sha в манифесте
- [TODO] C18 Batch при seq>cells tape-гард не ломает data-путь
- [TODO] C19 Async prefetch без изменения стартов (детерминизм при threads>1)
- [TODO] C20 Data conveyor стадии ingest/dedup/tokenize реальные (см. K)

## D. M3 attention/KDA (25)
- [DONE] D01 KDA/GQA API и chunk=64/gamma=32 сохранены, паритет numpy <1e-9/<1e-5/<1e-6
- [DONE] D02 Sync grep 0 float/.item/synchronize в трёх файлах
- [DONE] D03 Примaries Kimi/FLA/vLLM/SGLang сверены, C++ по деревьям посчитаны
- [DONE] D04 LoudError гармонизация _chunkwise T=65/127 (postopt)
- [DONE] D05 Postopt дебаггеры A/B PASS (bool откачен по контракту)
- [BLOCKED] D06 bool() sync kda.py:185: удаление ломает alpha_clamp counter тест — контракт или новый счётчик без host read
- [TODO] D07 FLA shortcut после guard: CUDA-FLA bypass непробит (info LOW)
- [TODO] D08 Fused conv/silu/onorm decode epilogue (Wave-2 гейт, vLLM .cu паттерн)
- [NOT_RUN] D09 Chunk/gamma sweep на GPU (exact-parity safe формы, gain замером)
- [TODO] D10 C++ kernels/kda_decode по спеке того же KDA.run контракта за Wave-2 замером
- [TODO] D11 V-first state только вместе с #1 кернелом
- [REJECTED-MEASURED] D12 A_log перепараметризация (чей чекпоинт-контракт)
- [TODO] D13 State bytes замер GPU при B=1/8 T=8192 против FLA/vLLM бенч-входов
- [TODO] D14 Prefill T=8192/32k на RoPE окне честно (отказ вне обученного окна)
- [TODO] D15 Decode step latency/meta-state при 4M стриме (симуляция состояния)
- [TODO] D16 GQA grouping при kv_heads не делящем heads: отказ на загрузке
- [TODO] D17 KDA decay half-life для 4M: bias −15.6 недостижим при текущихbounds — дизайн фикса
- [TODO] D18 CSA/HCA слои в билдере (сейчас design): типы слоёв period-4
- [TODO] D19 GQA-SHARP повтор на v3 чекпоинте после обучения (спарс-гейт)
- [TODO] D20 MoBA/CSA needle ≥18/20 при 256k как гейт включения
- [TODO] D21 RoPE: не материализовать таблицы на 4M (per-chunk rotation) подтвердить в коде
- [TODO] D22 NTK/rope scaling решение для длин >4096 зафиксировать
- [TODO] D23 AttnVar/KDA conv 3-D отказ в роутинге оптимизатора подтвердить в v3
- [TODO] D24 FLA parity Triton тест на свободной GPU (сейчас env-skip/OOM класс)
- [TODO] D25 Attribution header kda.py поправлен (Moonshot/FLA не смешивать) — LOW

## E. M4 stack (25)
- [DONE] E01 Params production 191,351,292 точно, state-dict идентичен, strict load
- [DONE] E02 Seeded/warm-start logits maxerr 0.0
- [DONE] E03 Якоря RMSNorm/SwiGLU/GQA/factored/wiring в допусках
- [DONE] E04 Wiring precompute флагов (subset Queue#2) + sentinel property fix
- [DONE] E05 Мутации loop_passes 1↔2 maxerr 0.0, deepcopy сентинел
- [BLOCKED] E06 Форк scaffold'ов: сохранить 727 или удалить 0-конфигные до ~460 (слово пользователя)
- [TODO] E07 Balancer precompute (−32 строки, отложен гардом 15)
- [TODO] E08 _call_block threading (−9, отложен)
- [TODO] E09 _branch KDA flag (−3, stub/mypy риск)
- [TODO] E10 TSCT-through-MoE rank в v3 билде подтвердить (фикс старого дерева)
- [TODO] E11 int4 block0 факторы 4 бита без scale_u в v3 билде подтвердить
- [TODO] E12 memory_ffn dense down без TSCT: закрыть или зафиксировать исключением
- [TODO] E13 loop_pass_rank≠4 capability: вернуть или loud-refusal оставить (PASS-A caveat)
- [TODO] E14 TINY_A литеральные дефолты weight_qat расхождение wt/f9c: выровнять или задокументировать
- [TODO] E15 Checkpoint truncate-race 3 фейла: воспроизведены на f9c, env или реальный рейс — разобраться
- [TODO] E16 muP таблица ширин в билдере (lr scaling) по STABLE-SCALE
- [TODO] E17 Fan-in init std ∝ √(768/fan_in) вместо фиксированного 0.02
- [TODO] E18 Post-LN отсутствие как инвариант билдера подтвердить тестом
- [TODO] E19 MoE router liveness тест в v3 (grad>0 при E>1, top-k≥2)
- [TODO] E20 DeltaExperts ternarisation в v3 при delta≠0 (старое дерево: down/up сырые)
- [TODO] E21 Bits accounting block0 int4 факторов по 4 бита (старый недоучёт)
- [TODO] E22 Vision/slots/keystore scaffolds: оставить включёнными по умолчанию где безопасно
- [TODO] E23 3-block против 12-layer повтор на v3 (дивергенция B s2 учтена)
- [TODO] E24 Depth init проверка RMS по глубинам на новых формах
- [TODO] E25 Meta-build счётчик форм 600M/3B/35B сверить с лесенкой

## F. M5 quant (25)
- [DONE] F01 Ternary BitNet bound, NVFP4 spec exact, factor transpose exact (якоря)
- [DONE] F02 F1 гард quantise_pair восстановлен f9c дословно, decline-тест зелён
- [DONE] F03 F2 stash consume-once, gradNone не зануляет, probe relerr 1.8e-08
- [DONE] F04 F4 _e4m3_scale без top, overflow 448 тесты зелёны
- [DONE] F05 register_fused_pack удалён (callerless в скоупе)
- [DONE] F06 Census post-fix bf16 3 / fp16 0 / .float() 9 / host-sync 0
- [TODO] F07 GPU parity packs на свободной карте (env residue перед SWAP тиком)
- [TODO] F08 norm_quantise fusion Q1 как scope-change (оценка +180 LOC, ~630MB/step ESTIMATE)
- [TODO] F09 actstore 1-pass Triton store Q2 (запущен)
- [TODO] F10 packed bucketize-vs-argmin Q3 (build-time only, tie-rule)
- [TODO] F11 int8/fp8 армы: оставить tier-2, не удалять public set_mode
- [TODO] F12 Ceiling 448 branch стоимость замерить на GPU
- [TODO] F13 C++ BitNet GEMV только после same-shape замера (DEFERRED)
- [TODO] F14 FP4-first в интегрированном дереве: bf16 ledger <0.1% подтвердить
- [TODO] F15 Deferred dscale extra GEMM стоимость в шаге (dw путь) замерить
- [TODO] F16 Dx FP4 путь: только eager (graph отказ) — производительность eager против graph dw
- [TODO] F17 Quantise_pair chunking K=3072 тест в v3
- [TODO] F18 Padded fp4 dw формы в v3 подтвердить тестами
- [TODO] F19 Scale floor zero-omics: amax=0 и tiny случаи в v3 тестах
- [TODO] F20 Transposed int4 non-square в v3 билде end-to-end (не только packed)
- [TODO] F21 Actstore checkpoint inputs fp16→fp4 трафик (старый аудит 450→40.1) в v3
- [TODO] F22 BF16 code-cache build 374/step: кэш поколений в v3 подтвердить (env-флаг снят по спеке?)
- [TODO] F23 Shadow export запрещён тестом (STE shadow не функция)
- [TODO] F24 Bits файл-размер vs реальность на int4/ternary миксах
- [TODO] F25 MoE single-expert identity fast path в v3 сохранить

## G. M6 optim (15)
- [DONE] G01 Muon/adana/flip/rowlr реврайт, state keys и decay partition сохранены
- [DONE] G02 Factored embed/head → AdamW (префикс), 3-D conv отказ
- [DONE] G03 Q4/Q5 safe edits: _table_row, общие хелперы, −30 MINIMAL кумулятивно
- [DONE] G04 Postopt A PASS; B LOW доки исправлены (пересчёт + цитата torch)
- [TODO] G05 Fused AdamW через torch API: design gate (tensor step, resume миграция)
- [TODO] G06 NS bf16/KJ вариант: не адоптить без rel-diff гейта на продовой форме
- [TODO] G07 Clip reporting redesign (snapshot_window из грязного дерева) отдельным изменением
- [TODO] G08 PerParamClip fast-release: bounds-only вывод (alpha split не шипить) зафиксировать
- [TODO] G09 Muon route() KDA conv refusal в v3 подтвердить тестом
- [TODO] G10 Global clip ∝√N натяжка при росте N: дизайн per-group критериев
- [TODO] G11 EMA benefit перепроверить на v3 (старый retract)
- [TODO] G12 AdamW8Bit fused bucket 395→2 в v3 дереве (старое дерево, не в M6 скоупе)
- [TODO] G13 RowLR scale_rows sync только на границах подтвердить в v3
- [TODO] G14 Flip take_stats/stats syncs cold-only подтвердить
- [TODO] G15 Optimizer-only parity rel≤1e-6 сьют в v3 зелёный

## H. M7 trainer/checkpoint (25)
- [DONE] H01 Journal lifetime + boundary reads + counters на границах
- [DONE] H02 Dual step API (float + tensor pending_bad + graph boundary)
- [DONE] H03 Warm-start allowances keystore/step_jepa, VERSION=2 неизменен
- [DONE] H04 Stamping matrix (drifted strict refuse / allow warn / no-stamp)
- [DONE] H05 Дебаггеры A/B PASS, trainer безопасен против M1 тензоров
- [TODO] H06 Float-fallback ветки удалить после M1 в интегрированном дереве (в интеграции)
- [TODO] H07 Stop mid-interval: partial counters.check не терять (LOW A)
- [TODO] H08 Graph fallback float() :710 убрать вместе с H06
- [TODO] H09 Replay counters enable (MEDIUM PR0: replay микс не считает при пустом sft)
- [TODO] H10 Resume gate baseline rebase (MEDIUM PR0) — поведение зафиксировать или чинить
- [TODO] H11 Validator replay_fraction=1.0 против ReplayMix (0,1] расхождение (LOW PR0)
- [TODO] H12 Checkpoint flock/truncate hardening (отложено из PR1)
- [TODO] H13 Trainer raw >660 cap: сплит файла при сохранении поведения
- [TODO] H14 Whole-train 1300 бюджет: deletions из step/graph/selfmod/gate/hardening подсчитать в интеграции
- [TODO] H15 Save cost: fsyncs при ckpt_every, pre-save journal flush сохранить
- [TODO] H16 Journal records append unbounded (core lever) дизайн буфера
- [TODO] H17 Resume keys полнота: rope/kda_chunk/factor_bits/delta/moe_dispatch (старый аудит)
- [TODO] H18 Sharded checkpoint реализация Wave-2 (дизайн запущен)
- [TODO] H19 DDP trainer path Wave-2 (дизайн запущен)
- [TODO] H20 1-step smoke в интегрированном дереве как гейт (в интеграции)
- [TODO] H21 Signal handling и journal close на всех выходах подтвердить
- [TODO] H22 Gate constants 1.02x/1.5x/1% в интегрированном дереве подтвердить
- [TODO] H23 Eval forced passes в trainer гейте (scores at max passes) подтвердить
- [TODO] H24 Checkpoint без clip state отказывать (инвариант)
- [TODO] H25 Last-block freeze pattern не должен матчить все блоки (подозрение аудита)

## I. M8 config/cli (20)
- [DONE] I01 Field universe 187 = 173 старых + 14 Phase1, consumer coverage 173/173
- [DONE] I02 Loader fields-driven, verbatim отказы, unknown key/table LoudError
- [DONE] I03 19 конфигов: 11 грузятся, 8 unloadable по env/refusal причинам поименно
- [DONE] I04 Eval drift refusal по умолчанию (PR1 семантика)
- [DONE] I05 Preflight байт-идентичен эталону после restore (sha256 равен)
- [TODO] I06 Lazy CLI imports Q1 (запущен): лёгкие команды без torch, замер до/после
- [TODO] I07 Validate helper compression Q2 (−120…180, 201 raises, 47 message pins)
- [TODO] I08 Table-driven validate Q3 только если 1091 станет хард-гейтом (HIGH риск)
- [TODO] I09 14 CONSUMER_ABSENT полей: потребители по мере ленда модулей (keep/delete политика — keep)
- [TODO] I10 Int4 factor_bits строгое правило: не портировано сознательно (2 oracle теста) — зафиксировать решением
- [TODO] I11 Vocab 65536 валидатор в v3 (старый отказ воспроизведён на грязном дереве)
- [TODO] I12 status/Escape стабы: на базе отсутствуют — решение не изобретать поверхности
- [TODO] I13 Tools bare load() allow_code_drift инвентарь (18 сайтов) закрыть по одному
- [TODO] I14 Loader omitted-divergences 5 исключений: каждое тестом запинено в v3
- [TODO] I15 Preflight meta-build 388ms подтвердить на интегрированном дереве
- [TODO] I16 Hydra-отказ зафиксирован: без интерполяции/composition/multirun
- [TODO] I17 Config round-trip A–C в интегрированном дереве прогнать
- [TODO] I18 uv.lock регенерация в v3 дереве (не копировать грязный)
- [TODO] I19 CLI surface diff против f9c = 0 по сабкомандам подтвердить в интеграции
- [TODO] I20 Unknown-field мутация на продовых конфигах = отказ (fuzz-минимум)

## J. M9 serve/eval/decode (20)
- [DONE] J01 Prefill exact-tail pos==n, 64-token bit-identical
- [DONE] J02 PrefixCache owner (checkpoint_id, weakref), id() ноль, refused-owner miss
- [DONE] J03 Hits только после успешного restore; failed restore = miss
- [DONE] J04 Dropped APIs подтверждены нулём коллеров в wt
- [TODO] J05 checkpoint_id wiring на продовых сайтах (в интеграции)
- [TODO] J06 packed_hist chunk-resume (kda.py) вместо suffix recompute
- [TODO] J07 Block-pool shared KV pages вместо clone дублирования (vLLM дизайн)
- [TODO] J08 Restore zero_() drop: аудит ридеров запущен (очередь #3)
- [TODO] J09 GPU bit-parity prefix cache (сейчас NOT_RUN)
- [TODO] J10 GPU decode tok/s batch1 graph capture (цель ≥500, база 241.8 старая)
- [TODO] J11 Radix mid-block sharing против block64: замер hit-rate на живых транскриптах
- [TODO] J12 Serve CUDA graph capture вне трейна спроектировать и замерить
- [TODO] J13 Snapshot/restore стоимость O(seq²) на больших seq замерить GPU
- [TODO] J14 Eval zero-state каждый ход убрать через префикс-кэш в evaluate
- [TODO] J15 Dirty tools passes= совместимость (evaluate.py:370 старого дерева) в v3 tools решить
- [TODO] J16 OpenAI schema covered/not-covered список актуализировать по коду
- [TODO] J17 TTFT на 2k/8k/32k в v3 окне (сейчас RoPE отказ >1024 старого чекпоинта)
- [TODO] J18 Batch>1 decode поведение и отказ зафиксировать тестами
- [TODO] J19 Eviction byte-LRU под давлением памяти доказать тестом
- [TODO] J20 AgentSession cross-request state: ничего не течёт между запросами доказать

## K. M10 conveyor (20)
- [DONE] K01 Stub-конвейер 10 стадий dry-run 10/10, манифесты ECOSYSTEM 3.1
- [DONE] K02 Run-relative outputs, tamper по sha ловится на копии
- [DONE] K03 F1–F6 семантика супервизора (rc124/rc127/deadline/resume)
- [DONE] K04 Fsync atomic_write + mock тест, пакет 899≤900
- [TODO] K05 Реальная стадия ingest (манифесты данных, sha)
- [TODO] K06 Реальная dedup стадия (exact+MinHash, keep-rate в манифест)
- [TODO] K07 Реальная tokenize стадия (токенизатор sha, fertility в манифест)
- [TODO] K08 Train стадия: конфиг+дерево sha, чекпоинт-пути в манифест
- [TODO] K09 SFT стадия: маска/происхождение данных в манифест
- [TODO] K10 Eval gates реальные пороги (не stub-pass) с evidence путями
- [TODO] K11 RLVR/гейты проверки внешних чекеров в манифест
- [TODO] K12 Serve/publish стадии: артефакт+sha+размер экспорта
- [TODO] K13 poll_fn реальный GPU watcher (~150 LOC ECOSYSTEM 3.3, Wave-2)
- [TODO] K14 parent_manifests верификация цепочки (сейчас не верифицируются)
- [TODO] K15 merged.jsonl stream-write вместо all-in-memory
- [TODO] K16 tree_sha256: package-only против whole-tree решение + docstring правды
- [TODO] K17 deps provenance: dep SHAs в каждом манифесте (pin-matrix)
- [TODO] K18 Dry-run acceptance <10 мин на CPU в интегрированном дереве подтвердить
- [TODO] K19 stages.tsv best-effort падения не ломают resume (тест есть, подтвердить в v3)
- [TODO] K20 No-shell гейт: git ls-files *.sh в v3 = 0 на чистой ветке

## L. Волны идеализации (15)
- [TODO] L01 Волна 1a security аудит (запущен) → фиксы находок
- [TODO] L02 Волна 1a dtype/sync census (запущен) → фиксы
- [TODO] L03 Волна 1a dead-code/дубли (запущен) → удаления по гейтам
- [TODO] L04 Волна 1a claims аудит (запущен) → правки доков/дисклеймеры
- [TODO] L05 Фикс-волна по всем находкам 1a с ре-дебаггерами
- [TODO] L06 Волна 1b: per-module дебаггеры по интегрированному дереву (десятки)
- [TODO] L07 Волна 1b: per-module оптимизаторы по интегрированному дереву с базлайнами
- [TODO] L08 Повторные волны свежими углами до волны с нулём находок и покрытием
- [TODO] L09 Аудит tampering тестов (ослабленные ассерты) на всём диффе v3
- [TODO] L10 Negative/adversarial пробы: каждый механизм flag-on обязан менять выход (counters)
- [TODO] L11 Mutation-style проверки критичных инвариантов (NaN guard, clip, freeze)
- [TODO] L12 Финальный claims sweep по всем PR телам против финального кода
- [TODO] L13 Convergence pack: нулевая волна с покрытиями в research/
- [TODO] L14 Финальный SWAP + полный сьют + typecheck/lint на интегрированной v3
- [TODO] L15 Финальный отчёт пользователю одним сообщением по этому файлу

## M. Скейлеры (20)
- [TODO] M01 DDP дизайн-документ (запущен)
- [TODO] M02 Sharded checkpoint дизайн-документ (запущен)
- [TODO] M03 DDP: loss allreduce хук
- [TODO] M04 DDP: scale-grad allreduce (ternary scales)
- [TODO] M05 DDP: finite MIN-reduce NaN guard
- [TODO] M06 DDP: gpulock per-device, rank0 journal/ckpt
- [TODO] M07 DDP: graph отказ на DDP пути, eager коллективы вне захвата
- [TODO] M08 DDP: counters rank-uniform, SR per-step-param порядок
- [TODO] M09 DDP: collective preflight (топология, P2P замер, fail-fast)
- [TODO] M10 DDP: 2-rank parity tiny vs 1-rank tolerance гейт
- [TODO] M11 Экспертный параллелизм дизайн (MoE all-to-all) — только дизайн
- [TODO] M12 Sharded формат: partitioning + версия + конвертер отказа
- [TODO] M13 Sharded манифест: part list sha256 + tree sha
- [TODO] M14 Sharded atomic commit: tmp→fsync→rename окна краша
- [TODO] M15 Streaming load без полной материализации state_dict
- [TODO] M16 Resume equivalence проба (непрерывный против save/resume)
- [TODO] M17 Kill-rank drill дизайн+прогон на 2 картах
- [TODO] M18 Corrupt-shard probe: 1 байт = отказ по sha
- [TODO] M19 Scaling efficiency ≥70% при N=4 на MTS (после ренты)
- [TODO] M20 Staged sparse обучение 35B-total только после M12–M18

## N. Перфоманс и SWAP (15)
- [NOT_RUN] N01 Ток/с v3 против старого в одном GPU окне (честный парный замер)
- [NOT_RUN] N02 Шаговая декомпозиция v3: GEMM/non-GEMM/Adam/data доли
- [TODO] N03 GLU epilogue fusion (~104мс профиль старого дерева) в v3
- [TODO] N04 KDA _project epilogue fusion (~40мс старый профиль)
- [TODO] N05 Norm+quantise epilogue в v3 дереве (был в старом, коммит 12316c7)
- [TODO] N06 Chunked CE без fp32 logits в v3 (был в старом дереве)
- [TODO] N07 Batch 16384 + без checkpointing пик VRAM в v3 замерить
- [TODO] N08 FP4-dw 2000-шаговый парный гейт чистый (one-sided Δ≤+0.02 + no cliff)
- [TODO] N09 FP4 stack graph+dw+fusion 500 шагов против контроля
- [PARTIAL] N10 100k tok/s: недостижимо на dw-пути (114.8 TFLOP/s > bf16 пик); потолок ~31–33k, dx-graph фикс дал бы 45–55k (зафиксировано)
- [TODO] N11 Compile-only parity: compile-default/reduce против graph на продовой форме
- [TODO] N12 VRAM пик на формах 191M/600M/3B замерить в v3
- [TODO] N13 Стоимость обучения за 1M токенов локально (электричество) пересчитать v3
- [TODO] N14 MTS H100 rent_bench: SM count/MIG/NCCL топология одним днём ренты (нужно слово/бюджет)
- [TODO] N15 Инференс decode batch1 GPU tok/s + TTFT в v3

## O. Dtype и Tier-2 (10)
- [TODO] O01 FP4-first census в интегрированной v3 (волна 1a)
- [TODO] O02 BF16 ledger <0.1% элементов подтвердить пересчётом
- [TODO] O03 FP32 storage = 0 верифицировать (кроме скаляров/аккумуляторов)
- [REJECTED-MEASURED] O04 GaLore r32 loss +0.237 против гейта +0.02 (возврат только фиксом моментов)
- [REJECTED-MEASURED] O05 Codes-only master agreement 76.7% против ≥99% (нужен flip-аккумулятор)
- [PARTIAL] O06 Factored AdamW reference (loss −0.0133 на 200 синтетике) — только референс
- [DONE] O07 Int8 grads SR без EF: rel err 1.16% PASS прототипа (в прод не внедрён)
- [DONE] O08 GaLore eps 1e-4 дефолт в прототипе (eps1e-8 дивергирует)
- [TODO] O09 Tier-2 adopt только после O04/O05 зелёных гейтов на v3
- [TODO] O10 Offload fallback CPU parity бит-бит подтвердить в v3 если Tier-2 оживёт

## P. Данные и токенизатор (10)
- [DONE] P01 BEST-DATA staged на /mnt (349GB), /home не основа
- [DONE] P02 Vocab 64k fertility замер: −11.25% токенов против shipped (гейт ≥10%)
- [TODO] P03 Twin-run 32k против 64k до одинакового BPB (токены ≠ качество автоматически)
- [TODO] P04 Dedup мультипликатор на сыром пуле (на hard15 измерен ×1.0 — пул уже дедуп)
- [TODO] P05 Quality filter A/B (published ×1.5–2 не наш замер)
- [TODO] P06 Heldout манифест: знаменатель токенов и байт по факту токенизации
- [TODO] P07 Compositional splits (невиданные комбинации имя×число×шаблон) в eval
- [TODO] P08 Mix proportions по FIRST-MODEL-RECIPE сверить с фактическим стейджем
- [TODO] P09 RU сегмент: shipped32k выигрывает по корпусу — решение по RU токенизатор отдельно
- [TODO] P10 Data sha в conveyor манифестах реальных стадий (K05–K07)

## Q. Мультимодальность (10)
- [PARTIAL] Q01 Vision encoder 1024 tok/img реализован на старом дереве (механизм PASS, OCR гейт FAIL)
- [TODO] Q02 Порт vision encoder в v3 дерево как модуль (не scaffold-пустышка)
- [TODO] Q03 OCR гейт ≥80% exact на heldout строках в v3 (curriculum+checkpoint-init)
- [TODO] Q04 Audio энкодер дизайн 12.5–50 tok/s: выбрать одну точку (расхождение документов)
- [TODO] Q05 Video tubelet дизайн: 64/frame против 512/frame — выбрать бюджет
- [TODO] Q06 Маркеры 65524/65525/65526 в словаре 65536-B: стоимость +3 токена подтвердить
- [TODO] Q07 AV час в 4M: 1 кадр/с ×1024 = 3.7M — политика прореживания зафиксировать
- [TODO] Q08 Computer-use grounding: patch8@256 или 512px/patch16 (прототип FAIL на label)
- [TODO] Q09 Скриншот-only человекоподобная игра: latency гейт ≤1.5× (RealGame v2)
- [TODO] Q10 Нативные AV токены в одном потоке с текстом: e2e smoke в v3

## R. Исследовательские гейты (10)
- [REJECTED-MEASURED] R01 Loops в претрейн: LOOP 1.753/1.938 против DEEP 1.566, RMS инфляция
- [REJECTED-MEASURED] R02 DEQ: стабилен но бесполезен (acc chance при P64)
- [REJECTED-MEASURED] R03 JEPA weight>0: три реализации FAIL (bolt-on/faithful/v2/v4 rollout)
- [PARTIAL] R04 Tape: работает внутри обученных длин (copy/reverse), экстраполяция 0 — только флаг
- [TODO] R05 IVF block-causal в v3 дереве подтвердить (старое дерево: recall 1.000, Δ=0 причинность)
- [TODO] R06 MTP: синтетика PASS, текст ранее +0.40 BPB хуже — гейт ≥40% acceptance на 191M
- [TODO] R07 Sparse CSA/HCA с нуля: needle гейт перед включением (плагин на старом чекпоинте FAIL)
- [DONE] R08 TTT-Linear как замена KDA отвергнут (recall эрозия, гейты FAIL)
- [REJECTED-MEASURED] R09 Латентная компрессия как замена токенов (реконструкция 10.6% против 30%)
- [REJECTED-MEASURED] R10 Semantic loops/RTI/adaptive router: операционализации FAIL (возврат только новым механизмом)

## S. Игры и логика (10)
- [TODO] S01 Decomp L5 масштаб ×10 (запущен): constant-copy проба
- [TODO] S02 Decomp repair loop только если compile≥0.90 а behaviour≤NN
- [TODO] S03 Cicada v2: shrink tool + factoring-tool + stage-wise (запущен)
- [TODO] S04 RealGame v2: latency clean window + 500 эпизодов + 2048 checker (запущен)
- [TODO] S05 Chess: masked decoding top1 0.343 на 600 — скейл данных ×10–50 или не продолжать
- [REJECTED-MEASURED] S06 Sudoku loops: итерация не включилась (flat с P1) на бюджете
- [PARTIAL] S07 Puzzles emission: sizerank PASS Stage2, movemarker FAIL — rank-head оставить
- [TODO] S08 TextJEPA v5 TF-hop2 прогон в окне (запущен повтор)
- [TODO] S09 World-model планирование/контрфактические пары: прототип по TRAI N-UNDERSTANDING гейтам
- [TODO] S10 Logic задачи с посылками в входе + верифицируемые сертификаты

## T. CI, верификация, доки и финал (10)
- [TODO] T01 CI P0: ratchet split/rebaseline (красный на чистом main — 19 FAIL)
- [TODO] T02 CI P0: nightly make regression таргет добавить или убрать вызов
- [TODO] T03 CI P0: frozen sync везде (main CI ещё sed+uv add на истории)
- [TODO] T04 CI P0: required checks + CODEOWNERS + enforce_admins + review
- [TODO] T05 CI: secrets/SAST на каждый PR, артефакты с хэшами, SBOM
- [TODO] T06 OpenSpec: архив только после evidence + 2 дебаггеров + validate --strict
- [TODO] T07 Lean: расширения L1–L5 (causal mask, softmax, RMSNorm bound, ternary err, KDA chunk≡seq)
- [TODO] T08 verify/ внешний харнесс: references, parity, sync-gate, openspec-gate, import-boundary
- [TODO] T09 Perf/VRAM ratchet в CI по SWAP метрикам
- [TODO] T10 Финальный отчёт пользователю: этот файл построчно + коммиты + счётчики
