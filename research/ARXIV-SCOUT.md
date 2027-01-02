# ARXIV SCOUT

## 2026-12-22 — скан arXiv (окно 2026-11-08..2026-12-22, cs.LG/CL/AI/CV/NE)

Инструмент: arxiv MCP `search_papers` + `get_abstract` (10+ запросов по темам, повтор после таймаутов).
База: `EXPONENT-HUNT.md` (закрытые линии), `wt-v3/research/EXP-GOODVIEWS-T1.md` (PASS), `LOOP-CLOSED.md`
(петли закрыты 2026-12-09: 11 механизмов, итеративной глубины нет).
Итог скана: **ни один кандидат не заявляет подтверждённый ≥×10**. Главный непроверенный рычаг:
capacity-at-fixed-FLOPs (n-gram PLE / PKM); остальное — точечные 1.1–1.2× аддоны или продолжатели
закрытых линий. Ниже 10 кандидатов (лучшие первыми), затем one-line наблюдения и отсев.

Правило множителя: только заявление авторов, без домыслов; если в абстракте чисел нет — так и написано.
Гейты: ≤2 GPU-ч; порог kill указан явно; везде равные train-FLOPs и контроль (shuffled/seed).

## Кандидаты (лучшие сверху)

**1. 2612.13575 — Many Sites, Rich Gates: Scaling LLMs with Per-Layer N-gram Embeddings** (2026-12-08)
- Механизм: per-layer n-gram embedding tables, чтение через зависящие от контекста per-channel гейты; таблицы можно держать на SSD/вне ускорителя (lookup перекрывается с первыми слоями).
- Заявление: +5.4 пункта 11-task average над dense 1B (vs +0.7 у Engram равного размера); на 1B MoE +4B tables: +3.5 vs +1.3 Engram. Это выигрыш capacity при низких FLOPs, не FLOP-множитель.
- Гейт ≤2 GPU-ч: 25–60M token-level LM + hashed n-gram PLE на каждом слое (8–16M rows, d=32–64, sparse SGD/Adagrad, state <1 GiB), 3000 шагов, 2 seed, равные active/train FLOPs vs dense; eval-contract BPB + shuffled n-gram keys.
- Kill: dBPB > -0.03 (GO ≤ -0.05) или shuffled ≈ PLE (артефакт частот/протечки, урок ENA).
- Почему не закрыто: E2/E3 только предложили static Engram/n-gram; прошлые memory-работы (LSH-MEMORY, KEY-PYRAMID, FACTS-IN-WEIGHTS) были fact-level write/read без LM-BPB; ENA был frozen PPM-4 prior через гейт, ECRD — dropout, SurprisePatch — byte patcher.

**2. 2612.17604 — Starved by Attention: Mitigating Silent Expert Death in Sparse MoEs via Transient LM Auxiliary Loss (LLAL)** (2026-12-10)
- Механизм: временный CE-loss следующего токена (через основную голову) на первом MoE-слое в начале обучения, затем удаляется; чинит attention starvation + Pre-Norm gradient dilution, которые тихо убивают нижние routed-expert банки.
- Заявление: ×1.20 compute efficiency по fitted scaling law, лучше router load balance без routing-loss, до 180B; <0.4% доп. FLOPs, 0 параметров/инференс-цены.
- Гейт ≤2 GPU-ч: 191M-класс sparse MoE E=16/32 top-1/2, 1000 шагов, с/без LLAL на первом MoE-слое; liveness (dead, load_max_ratio, in_[.05,.95]) + equal-FLOP BPB.
- Kill: dBPB > -0.02 при равных FLOPs или liveness не улучшился (нужно dead <10%, load ratio <3).
- Почему не закрыто: SG-Top1 закрывали фиксами роутера (sign-step/quantile/aux), роутер не трогали; LLAL меняет ранний обучающий сигнал первого expert-банка. HBS-FFN — static conditional FFN без aux-loss.

**3. 2611.37471 — Scaling Laws for LLM Memory Sparsity** (2026-11-27)
- Механизм/результат: 421 endpoint, 44 конфигурации (dense, PKM, token-indexed STEM, MoE) до 21.9B total / 128B tokens; fitted loss(active params, capacity, tokens). PKM выигрывает при обильной capacity, MoE — в середине, dense — при обильном compute; у PKM выше оптимальная sparsity (больше токенов, меньше FLOPs/токен).
- Множитель: не заявлен; это карта режимов для E2/E3 (capacity-rich).
- Гейт ≤2 GPU-ч: 25–60M PKM-слой (keys 1–4M, k=32, key_dim 64, val_dim 64–128) vs dense_small равные active FLOPs, 3000 шагов, 2 seed, BPB; kill dBPB > -0.03 (GO ≤ -0.05); плюс sweep keys ×4 при фикс. compute (должно улучшаться, иначе режим не достигнут).
- Почему не закрыто: HBS-FFN тестировал MoE-подобную ширину FFN и закрыт на E64; PKM key-value lookup не проходил BPB-скрин; прошлые product-key работы — хранение фактов (99.93% write), не LM-loss.

**4. 2612.24945 — ENGRAM: Associative Recall for Prolonged Test-Time Adaptation** (2026-12-15)
- Механизм: plug-in ассоциативная память хранит общие направления адаптации параметров; style-дескриптор достаёт их линейную комбинацию; error-correcting write + компенсирующий residual сохраняют текущие параметры точно; host objective не меняется.
- Заявление: лучше matched expert-базлайнов в 26/30 сравнений, лучший final error во всех 6 настройках, +2.7 mIoU на ACDC с LoRA, recall через 100 повторов.
- Гейт ≤2 GPU-ч: 25M byte/token LM, 2–3 чередующихся домена (code/wiki/math, ≤100M ток); адаптерные дельты пишутся/достаются по batch-дескриптору vs baseline без recall; L4-гейт dOld ≤ +0.02, dNew ≥ -0.05; kill при промахе или поломке точного retention.
- Почему не закрыто: L4 continual только предложен и не запускался; ENGRAM — память направлений параметров, не replay и не token-memory layers. Оговорка: статья про vision TTA.

**5. 2612.35155 — The Winner's Curse in Recursive Self-Improvement** (2026-12-21)
- Механизм: выбор правки/решения по max observed gain даёт winner's curse; Double-Checked Acceptance выбирает победителя на каждой половине валидационного батча и проверяет на другой половине (требуется согласие).
- Заявление: confirmation bias +3.90–4.37pp → [-0.54,+0.23]pp; held-out solve +6.58–8.80pp (Claude Sonnet 4 / GPT-4o, HumanEval+/Polyglot). На 650M может быть меньше.
- Гейт ≤2 GPU-ч: существующий SFT-агентный ckpt + 50-task heldout; K=8 на 100 train-задач, приём только split-half-согласных траекторий, SFT 1024 шага (~16 мин по замеру), heldout pass@1.
- Kill: подъём <1.15× над baseline 34% (или >1 регрессия). Программный L1-гейт 1.5×; потолок статьи ~1.16×.
- Почему не закрыто: L1 закрыт двумя циклами с accept-all/единым пулом; здесь меняется правило отбора, не число циклов и не curriculum (curriculum уже провалился). Оговорка: frontier-модели, на 650M сигнал может быть нулевым.

**6. 2612.26729 — Compress the Observation, Not the Representation: Context-Level Information Bottleneck for JEPA (CIB-JEPA)** (2026-12-16)
- Механизм: IB-бутылочное горлышко применяется к context observation до representation-learning/EMA-таргета, чтобы view-specific nuisance не попадал в target через EMA; усиливает только cross-view инвариант.
- Заявление: information-theoretic разбор; численных множителей в полученном абстракте нет (текст обрезан).
- Гейт ≤2 GPU-ч: добавить context-IB в goodviews_t1.py (Flickr30k quintets, 11.57M, 200M ток, 2 seed ≈0.2–0.6 GPU-ч/арм); gate good R@1 ≥ 47.0+2pp и gap good−max(bad,NTP) не меньше; kill <+2pp или >1.5× время шага.
- Почему не закрыто: T1 проверил только выбор views (good/bad/NTP); CIB-JEPA меняет objective (context bottleneck), не данные. Оговорка: это representation, не LM-BPB.

**7. 2612.34439 — SelfSCRIBE: Self-Distillation Policy Optimization from Verified Teacher Rollouts** (2026-12-21)
- Механизм: SDPO дистиллирует в student teacher, обусловленного текстовым фидбеком; беда — teacher-стиль ответа дрейфует. SelfSCRIBE: teacher пишет, каждый сэмпл верифицируется, student дистиллирует только верифицированные teacher-токены; hardness-adaptive rollout allocation к нерешённым.
- Заявление: LiveCodeBench v6 55.0 vs 51.5 (Qwen3-8B), 41.5 vs 35.4 (Qwen3-1.7B); меньше forgetting (SDPO теряет 10 IFEval на 8B).
- Гейт ≤2 GPU-ч: 650M SFT-ckpt на 50-task наборе; teacher = та же модель с checker-фидбеком в контексте, верификация сэмплов, дистилляция только verified teacher-токенов 1024 шага (~16 мин/цикл по замеру); heldout pass@1.
- Kill: <1.15× над baseline. Если у teacher pass rate ≈0 — kill сразу.
- Почему не закрыто: прошлые циклы принимали student-написанные траектории и делали plain SFT; teacher-conditioned verified-token objective не пробовали.

**8. 2612.34288 — Isothermal Policy Gradients: Eliminating Cross-Task Mode-Sharpening Collapse in Continual LLM Self-Improvement** (2026-12-21)
- Механизм: последовательный RLVR даёт выравнивание entropy-градиентов между задачами и слоями (cos 0.668 в финальном RMSNorm Qwen2.5-1.5B), отсюда забывание и потеря exploration; L-IPG проецирует layer-wise policy gradient ортогонально entropy-градиенту, сохраняя conditional entropy в первом порядке, без replay и reference policy.
- Заявление: 4 модели Qwen2.5/Llama-3.2 1.5B–7B, Countdown-3/GSM8K/ARC-C; численного множителя в абстракте нет.
- Гейт ≤2 GPU-ч: 25–60M proxy или 650M, 2 последовательных verifiable-RL задания (мелкая математика/счёт), с/без послойной проекции; kill если падение на старой задаче > половины baseline или нет прироста на новой.
- Почему не закрыто: L4 (replay/adapter) не про RLVR; L1 был SFT self-play, не RL-геометрия.

**9. 2612.31670 — StaVER: A Probabilistic Formulation for Stable Routing in Mixture-of-Experts** (2026-12-18)
- Механизм: разрыв hard top-k — источник нестабильности; назначение эксперта — латентная переменная, сэмплируется из постериора; ELBO-цель объединяет LM и load balancing без эвристического aux-loss; ожидаемые частоты меняются непрерывно.
- Заявление: MoE 1.8B–6.6B; стабильнее routing, баланснее эксперты, «consistent gains» на 8 бенчмарках (числа в сниппете обрезаны).
- Гейт ≤2 GPU-ч: 191M MoE E=8/16 top-2, 1000 шагов, 2 seed, StaVER vs hard top-k; liveness (dead, load_ratio) + equal-FLOP BPB; kill dBPB > -0.02 или dead >10% / ratio >3.
- Почему не закрыто: SG-Top1 — hard top-1 с эвристическим балансом (sign-step/quantile/aux); StaVER меняет саму схему выбора на вероятностную. Оговорка: сэмплирование добавляет дисперсию.

**10. 2612.15433 — Can Language Models Learn from Failures Alone at Test Time? (CoRed)** (2026-12-09)
- Механизм: failure-only TTT без скалярной награды; Controlled Redistribution перестраивает token-level предсказание по провальным попыткам; растёт solvability и sample efficiency (countdown, math, code; Qwen3-4B).
- Множитель: не заявлен; в статье до 4096 попыток, это далеко за нашим бюджетом.
- Гейт ≤2 GPU-ч: 650M или 25M math-proxy; test-time обновления только по failure-фидбеку; kill если heldout pass@1 <1.15× или FLOPs/задача выше потолка best-of-N.
- Почему не закрыто: L2 проверял best-of-N без градиентных обновлений; PAL (KILL) — rank-8 префикс окна, не failure-driven TTT.

## Наблюдения / одна строка

- 2612.32628 Beyond Recursion Depth (ReZero-гейты на токен-роутинговые рекурсивные слои): NLL 2.8615/2.8679 vs 2.9163 на 29.7B токенов, depth 3. Идея дешёвая, но линия петель закрыта 2026-12-09 (11 механизмов, итеративной глубины нет) — не открывать без смены формы.
- 2612.35519 OmegaLoop (CLR residual, stochastic loop training, speculative decoding): рецепт для больших looped LLM; наша петля закрыта.
- 2612.35102 Post-Training Loops Work in Hybrid LLMs: 9B/27B, +4.8pp на равных 1024 thinking tokens, 50% меньше токенов; >1B, к тому же петли закрыты.
- 2612.34239 Where Does Capability Go?: Qwen3-4B → recurrent-depth student (−22.6% params), halting policy режет ожидаемые fold-FLOPs на 48.6%, но MMLU −9.2pp от folding; >1B и петли закрыты.
- 2612.33405 When Looping Breaks Benign Overfitting: extra test-time loops вредят, spectral sharpening; теория-предупреждение к закрытой петле.
- 2612.27029 Fast Weight External Memory: pretrained LM + fast-weight external memory возвращает вытесненный контекст без test-time градиентов; абстракт тонкий, long-context — watch.
- 2612.35332 Language-Reasoning JEPA: шаг вывода как action, energy-head через TD, планирование в латентном пространстве; интересно как критик для L2, но дорого (>2 GPU-ч) — watch.
- 2612.26987 Why JEPA/LeJEPA Can Fail at Every Global Optimum: одинаковая loss допускает 990,001 различную accuracy; caution для good-views: держать readout-контроли.
- 2612.29447 S²-JEPA: self-paced sparsification LpJEPA (96% sparsity, +10–14.5pp на vision); текстового/LM-теста нет.
- 2612.29741 JEPA at Two Bits (Leech lattice): 18M world model, 2-bit Tetra 84.5% vs GPTQ 78.9% на PushT, ошибка rollout растёт медленнее; угол E4 (кодбуки), не BPB.
- 2612.19228 Sphota-240M: 240M, 2T токенов (вне бюджета 550M), «meaning-first state», механизм в абстракте не раскрыт.
- 2612.35114 CLS-RSI: fast wake (efficacy+locality на paired probes) / slow sleep (held-out generality) для правок harness; про self-improvement harness, не веса — watch.
- 2612.34832 GroupOT: diversity-награда для verifiable post-training, +6.30pp pitch coverage, structural coverage 19.1→27.1%; узко для кода, не экспонента.
- 2612.35406 Jupiter: frozen base как judge Thinking Pattern для self-distillation; 7B-класс, вне бюджета.
- 2612.35337 Verification Loops in Agentic Workflows: GSM8K — равная accuracy, one-pass дешевле; внешнее подтверждение нашего L1/L2 KILL.
- 2612.32382 Learning to Scale at Test Time: отбор траекторий последней ревизии с accuracy+diversity; Qwen3.5-4B 82.5 IMO-AnswerBench; скорее data-selection, watch.
- 2612.28402 MARINER: нелинейный (сначала падение, потом рост) вред multi-epoch upweight; релевантно 550M-бюджету, но без mixture-search механизма.
- 2612.34421 Mix Merge: weight averaging чекпойнтов с разных data mixtures; нужны параллельные прогоны, >2 GPU-ч на 650M.
- 2612.23584 A Gated MLP Is a Mixture of Rank-1 Experts: gated MLP = MoE с m rank-1 экспертами; рамка для HBS-FFN (narrowing = гранулярность), не механизм.
- 2612.24498 Modular Counting in Fast-Weight Memories with Frozen Gradients: frozen gradients ломают выученный 3-cycle, exact counting требует ≥C+m состояний; ограничение для TTT-памяти.
- 2612.20740 Test-Time Training for Pretrained LLMs: fast-weight апдейты реально не используются моделью; caution для TTT-линии.
- 2612.33353 Pipelining the Loop Lattice: block-speculative decoding для looped LM, только инференс.
- 2611.31790 Byte Patches versus BPE at Matched Data (350M, 10B bytes): local64 проигрывает BPE-8k на 5.2/4.9/9.3/6.1% rel BPB; внешнее подтверждение SurprisePatch S2 FAIL + ловушки оценки (BPT vs BPB, экстраполяция контекста).
- 2612.35311 TOFU: диагностика byte-level покрытия токенизаторов; перестановка Unicode-блоков даёт малый выигрыш маленьким byte-LM; не экспонента.
- 2612.27657 Phase-MoE: expert explosion в block diffusion, scheduling; BD-линия закрыта.
- 2612.27681 NuXS: null-cycling (одна null-строка роутера) для adaptive-compute MoE; ускорение 35–44% latency, но kernels/serving, не train-BPB.
- 2612.30824 Where to Recompute: пересчёт вычислений в reasoning; inference-time, не pretraining.
- 2611.27154 Git History Is a Pangenome: dedup истории кода (19–89 копий, near-dup до ~2); код-корпуса, не текстовый pretraining-гейт.

## Отсев: >16GB VRAM или >1B параметров для проверки (одной строкой)

- 2612.35428 Intellect-4: 284B MoE post-training; out.
- 2611.13607 One Byte, One Token: byteify Qwen3.8-27B, 8×H200, 178.6 ч; out.
- 2612.06223 Scaling Laws for End-to-End LeVJEPA: видео-энкодеры 5.5M–1.01B, 170k ч видео; out.
- 2612.32382 Learning to Scale at Test Time: Qwen3.5-4B; out (только идея отбора данных).
- 2612.21547 BubbleTune: сервинг-система + LoRA-дистилляция опыта агентов; out.
- 2612.35406 Jupiter: 7B-класс reasoning; out.

## 2026-12-23 (скан 2026-12-15..23)

Инструмент: arxiv MCP `search_papers` + `get_abstract` (10+ запросов по темам, фильтр `date_from=2026-12-15`, `date_to=2026-12-23`, cs.LG/CL/AI/CV).
База: `EXPONENT-HUNT.md` (SG-Top1, SurprisePatch, HBS-FFN, block-diffusion, Binder/VSA, ENA/ECRD/CGW/DRR/PAL/SSB, верifier self-play, TTT/JEPA v5 — закрыты/в полёте). Прошлый скан 2026-12-22 не повторяю.
Итог: подтверждённого ≥×10 нет. Лучшие новые рычаги — дешёвые аддоны к нашему стеку (AttnRes, KDA+GQA, ternary/nvfp4) и L4 continual. Ниже 4 кандидата + наблюдения.

### Кондидат 1: Residual Stream Expansion in Practice / ESC (arXiv:2612.36000) — https://arxiv.org/abs/2612.36000
Механизм: сравнивает mHC, Block AttnRes и Gated Residuals на 300M–6B; вводит Embedding Skip Connections (ESC) — нормализованный token embedding прибавляется в каждый слой через один обучаемый скаляр на слой. Несколько строк кода, почти нулевой overhead; ESC сам по себе матчит baseline с ~11% меньшими train-FLOPs, а 2-stream mHC+ESC матчит 4-stream mHC при ~половине step-time overhead и 40% меньше памяти; композится с Gated и Attention Residuals.
Множитель: ×1.12 по заявлению авторов (11% FLOPs), не экспонента; для нас — почти бесплатная константа поверх AttnRes. Оценка ×1.05–1.12.
Гейт у нас: ≤2 GPU-ч. 25.4M byte LM (4000 шагов, 2 seed, AttnRes-базлайн) vs AttnRes+ESC, equal-step dBPB и equal-BPB шаги; kill если dBPB > -0.01 или нет ≥5% сокращения шагов при равном BPB. Затем 191M при подтверждении.
Почему не повтор закрытой линии: AttnRes уже в стеке; ESC — новая дешёвая добавка к residual stream, не block-diffusion/Binder/HBS/SSB/SG-Top1.

### Кондидат 2: Route-Aware FFN (arXiv:2612.37213) — https://arxiv.org/abs/2612.37213
Механизм: при ранге value-матрицы ≤ n-2 разные доминирующие source-токены коллапсируют в одинаковое attention-представление (routing non-identifiability; >97% голов BERT-Base). Route-Aware FFN добавляет 4 компактные routing-статистики в каждый FFN-блок (<1.1% параметров), возвращая >75% oracle-прироста. На 110M улучшает LM и перевод, multi-hop прирост ×6 к single-hop; на 7B (Llama-2-7B, Mistral-7B) превышает parameter-matched rank-32 QLoRA на MuSiQue, HotpotQA, GSM8K.
Множитель: в абстракте числа ×N нет; заявлены quality-гейны при <1.1% параметров. Оценка: ×1.1–1.3 на multi-hop, не экспонента.
Гейт у нас: ≤2 GPU-ч. 25.4M byte/token LM, 4000 шагов, 2 seed, равные FLOPs, + маленький multi-hop/copy-probe; kill если dBPB > -0.02 и probe < +5pp.
Почему не повтор закрытой линии: HBS-FFN — статическая экспертная ёмкость/ширина FFN и закрыт на E64; здесь новый сигнал на входе FFN (source-routing statistics), а не MoE/эксперты.

### Кондидат 3: Catalyzed Finetuning (arXiv:2612.34081) — https://arxiv.org/abs/2612.34081
Механизм: continual learning после post-training без replay нового домена: копия θ_post дообучается на pretraining-данных до θ_sim, затем на новых данных до θ_sim-ft, и обратно переносится только разность: θ = θ_post + λ(θ_sim-ft − θ_sim). Pretraining-данные работают «катализатором», не записываясь в апдейт. Заявлено 1.4–3.8× больший new-task gain без вреда post-trained задачам относительно model merging, replay, KL-регуляризации и grafting.
Множитель: ×1.4–3.8 на new-task gain в continual-протоколе (не LM BPB-множитель); прямой аналог нашего L4-гейта.
Гейт у нас: ≤2 GPU-ч. 25M/191M, 2 домена (математика/код или wiki→книги), θ_post после короткого SFT; сравнить с replay/naive finetune; kill если dOld > +0.02 или dNew > -0.05 (порог L4), плюс цена ≥1.5× шагов на new-task.
Почему не повтор закрытой линии: L4 continual только предложен в EXPONENT-HUNT и не запускался; ENGRAM — ассоциативная память адаптеров, здесь симметричный перенос update без памяти.

### Кондидат 4: BoolGPT — pure Boolean LMs (arXiv:2612.25444) — https://arxiv.org/abs/2612.25444
Механизм: все dense linear-слои заменены 4-входовыми Boolean-гейтами (LUT-4), integer/bitwise без множителей; forward/backward приближённые градиенты, перепрошивка gate wires и truth tables на месте; в транке 0 обучаемых float-параметров. Pretraining с нуля на FineWeb до 20M токенов и 155M гейтов, масштабируется с data/size; превосходит SGD и Adam на ранних шагах, снижает peak training memory.
Множитель: чисел BPB vs float в абстракте нет; только ранний выигрыш по compute и memory. Оценка: ×1.1–1.5 на раннем этапе, не подтверждено на нашем масштабе.
Гейт у нас: ≤2 GPU-ч. 25.4M byte LM, 4000 шагов, equal wall-clock/step и отдельно equal-bit-budget vs dense ternary baseline; kill если BPB > плотный baseline +0.03 на равном времени или кривая не масштабируется при 2× данных. Дорого в реализации (дискретные LUT), запускать только после первых трёх.
Почему не повтор закрытой линии: это E4/sub-1-bit ветка (Boolean LUT вместо ternary/nvfp4), не SG-Top1/HBS/SSB/rate-distortion post-hoc.

## Наблюдения / одна строка (новые, не закрытые)

- 2612.24932 Looped Delta N-gram: frozen Qwen3-8B, forward-pass запись в sparse 1-3-gram таблицу + autoregressive recitation как адрес; 499/1307 memory-QA, 53.4% full-context gain; 8B+3095 вопросов >2 GPU-ч, watch как идея чтения для n-gram PLE (PLE-линия PASS на 25M), не претрейн-механизм.
- 2612.29311 ReAdam: репараметризация моментов Adam (gradient scale + normalized update); на уровне качества как low-bit оптимизаторы, optimizer-state memory −5.3%; полезно для E2/E3 (память 10B), не BPB-множитель.
- 2612.36638 Layer-specific ternary thresholds: 4,610-параметровый hypernetwork + temperature-controlled differentiable quantizer, bilevel meta-opt; ImageNet 78.3% top-1 против ternary QAT baseline (только vision). Дешёвый follow-up к нашему ternary QAT, если понадобится — 25M LM screen.
- 2612.25687 Selective memory in linear attention: вопрос перед контекстом ухудшает recall (RWKV-7 7.2B, Qwen3.5 0.8B); LoRA на question-first данных включает selective retention за пределами контекста. Релевантно KDA+GQA long-context, но это adaptation-рецепт, не pretraining-экспонента.
- 2612.28608 How Hybrid LMs Use Attention and Recurrent State: в 1.3B гибридах вклад recurrent state в answer margin падает <0.5 уже после 2 softmax-слоёв; attention отвечает за точный retrieval. Диагностика для нашего KDA+GQA, не механизм.
- 2612.28906 MoE routing flexibility: точный feasibility-тест и polytime schedule для route-replication/alternate routing, memory floor при полном хранении экспертов; на OLMoE-1B-7B joint TV-schedules 0.00% нарушений vs 17.71% у naive. Это inference/serving балансировка, dead=0 в обучении не решает.
- 2612.29096 verifier diversity: разнообразие тестов/ограничений в RLVR поднимает pass@1 9.5→11.0% (pass@20 +0.4pp); полезно как правило отбора, но потолок ~1.16× и наш verifier self-play закрыт.
- 2612.30693 PRELUDE: learning-dynamics selection для recursive fine-tuning/GRPO, +28.37/+34.99 pp cumulative gain на Qwen3-4B/OLMo-3-7B; RSI-петля L1 закрыта 2 циклами на 650M (1.118×, 0.842×), повтор запрещён без смены постановки.
- 2612.28033 Matched-Outcome Paradox: success rate/variance/reward mix не определяют скорость policy gradient; важен порядок ввода примитивов (reward-leap order k, Θ(d^k)); теория для RLVR-куррикулума, не готовый рецепт.
- 2612.30115 Why rewriting pretraining data improves generalization: theory + controlled experiments, переписывание данных меняет решаемую задачу и информационную доступность; без чисел множителя, возможный дешёвый data-гейт позже.
- 2612.28498 Filter-Learn-Anchor: constructive verified transition amplification для recursive synthetic data (Othello, 7 seeds); сохранение покрытия 1.01 vs 0.64 у subtractive, но дрейф к end-game (0.37); не LM-претрейн.
- 2612.37458 Lightspeed: trustworthy feedback для агентных improvement loops (paired 3-sigma, pinned clocks, sandbox, 15 self-comparisons не приняты); инженерный рецепт для verifier/eval, не модель.
- 2612.37570 FocalRL: local action repair для long-horizon agentic RL; требует LLM-локатор и rubric-оценку, >2 GPU-ч на нашем 650M/50-task; agentic RL линия не открыта (gap 0).
- 2612.37605 partially corrected labels / 2612.26309 synthetic hardness / 2612.37620 quality+difficulty data selection: data curation-идеи без LM BPB-множителя; watch.
- 2612.36773 Sphota-Kosh (byte-level BPE 144k vocab для индийских языков), 2612.36753 HA-WAM (V-JEPA world-action), 2612.30448 PITA (raw pixel flow), 2612.23584 rank-1 MoE (уже был), 2612.25599 loops, 2612.35131 latent JEPA eval — вне бюджета/закрытые линии, не кандидаты.

## Отсев 2026-12-23: >16GB VRAM / >1B параметров / inference-only / vision-only (одной строкой)
- 2612.37744 Nested-MoE (memory budgets, inference), 2612.37545 Basil 1B (block diffusion, >89B tok), 2612.29460 quantum-inspired MoE control, 2612.33424 M^3MoE (multimodal inference), 2612.24263 Bienenelfe-Mini (11.9B), 2612.35428 Intellect-4 (284B), 2612.30758 WorldMirror 3 (3D reconstruction), 2612.37754 EgoUniVerse, 2612.37697 VoxWM (video world model), 2612.28528 A^2-JEPA / 2612.29520 post-training world models / 2612.35332 Language-Reasoning JEPA (vision/control JEPA), 2612.23861 Factorized Fast Memories (ViT), 2612.24651 multimodal detection, 2612.30448 PITA, 2612.36944 VGGT-Confluence, 2612.36549 CIPS (RLVR), 2612.29871 time-constrained reasoning RL, 2612.28238 Depth-MOPD (multi-teacher distillation).


## 2026-12-23 (вечер) — скан 2026-12-18..2026-12-23

Инструмент: arxiv MCP `search_papers` + `get_abstract` (10+ запросов по MoE/routing, memory layers, loops, JEPA, byte, long-context/SSM, self-improvement/verifier, data curation; `date_from=2026-12-18`, `date_to=2026-12-24`, cs.LG/CL/AI). Новых статей за 2026-12-23 в индексе ещё нет (последние записи 2026-12-22 18:59 UTC). Прошлые сканы 2026-12-22 и 2026-12-23 (день) не повторяю: ESC, Route-Aware FFN, Catalyzed Finetuning, BoolGPT, LLAL, Starved/attention, ENGRAM TTA, CIB-JEPA, SelfSCRIBE, L-IPG, StaVER, CoRed, closure-строки, PLE-скрин и список отсева уже учтены.
Итог: подтверждённого ≥×10 нет; кандидатов с гейтом ≤2 GPU-ч четыре. Первый — архитектура O(1)-памяти с Gated Delta-Rule; остальные — дешёвые аддоны к L4, self-improvement и low-bit MoE.

### Кандидат 1: Potato / PFD-Net v2.0 — O(1)-memory dynamic field (arXiv:2612.34778) — https://arxiv.org/abs/2612.34778
Механизм: строго каузальная O(1)-память: статическая идентичность токена в фоновом инварианте Z, дальнодействующее поле Φ_W обновляется чанк-параллельно через Gated Delta-Rule, локальное скользящее окно складывается в общий демпфированный SwiGLU-кор и итерируется T латентных шагов; attention и KV-кэш заменены целиком.
Множитель: явного ×N нет; 35M FineWeb-Edu на одной 8GB RTX 4060: лучше 8-layer SWA-TF на 512–4096, обгоняет Llama-TF 1× при 2–8× контексте, 1.08B токенов PPL 28.46, обнуление Φ_W даёт +101.2% PPL; MQAR 97.5–93.7% (K=4–16) против GLA 37.0–12.2%; zero-CoT iGSM масштабирует T на тесте; декод 2.9× быстрее и 30.5× меньше VRAM.
Гейт ≤2 GPU-ч: 25–35M token LM, 4000 шагов, равные train-FLOPs vs KDA+GQA+SWA-базлайн; eval-contract BPB + MQAR/длинный контекст; kill если dBPB > -0.02 или нет ≥5% выигрыша на длинном контексте / скорость шага хуже 1.5×.
Почему не повтор закрытой линии: закрытая петля была аддоном/итеративной глубиной к нашей архитектуре (11 механизмов, deadline 2026-12-09); здесь новая полная O(1)-field замена attention с фоновым инвариантом и Gated Delta-Rule, а не loop-wrapper. Оговорка: T-итерации внутри; если гейт провалится, это ещё одно подтверждение закрытой петли, а не её переоткрытие.

### Кандидат 2: Task Identity Lives in a Subspace — parameter-free subspace routing (arXiv:2612.34486) — https://arxiv.org/abs/2612.34486
Механизм: continual learning с frozen LM и адаптером-экспертом на задачу; каждый task занимает своё низкоранговое подпространство скрытых состояний, и подпространство выбирает задачу без обученного роутера (роутер не дрейфует и не забывается); те же подпространства предлагают sharing эксперта, два дешёвых чека проверяют совпадение ответов и пользу эксперта.
Множитель: не заявлен; 15-task text-classification benchmark: 98.3% правильных маршрутов без подсказки задачи, 82.3% avg accuracy, 0.2 забывания, 12 экспертов вместо 15 при sharing; выше published results, включая replay сгенерированных данных.
Гейт ≤2 GPU-ч: frozen 25–191M LM + 3–4 LoRA/row адаптера, 2 домена последовательно; subspace-роутер из hidden states vs обученный router и replay; L4-гейт dOld ≤ +0.02, dNew ≥ -0.05; kill если routing accuracy <90% или забывание >0.02 или стоимость > replay.
Почему не повтор закрытой линии: L4 continual только предложен в EXPONENT-HUNT и не запускался; ENGRAM — ассоциативная память адаптеров TTA, Catalyzed Finetuning (утренний кандидат) переносит разность весов через катализатор, здесь параметро-свободный геометрический роутер по подпространствам и sharing экспертов.

### Кандидат 3: Diagnose-Then-Repair (DTR) — один label для идентификации процедуры, не супервизии (arXiv:2612.37014) — https://arxiv.org/abs/2612.37014
Механизм: label-free self-improvement ломается на систематических ошибках (majority vote закрепляет ошибочную процедуру); DTR тратит label не на ответ, а на выбор правильной процедуры среди кандидатов (включая написанные моделью), затем награждает каждый пример ответом этой процедуры.
Множитель: нет; в pre-registered study vote ошибался во всех 14 model-task cells, DTR выходил из ошибки во всех 14 (>0.97 accuracy); с процедурами от модели 6/7 cells; pure RLVR на тех же размеченных примерах не выходил ни в одном; без label обошёл CoVerRL.
Гейт ≤2 GPU-ч: существующий 650M SFT ckpt + 50-task heldout; взять систематическую семью ошибок (shell/fix_test), потратить 1 label на идентификацию процедуры, сгенерировать цели, SFT 1024 шага (~16 мин), heldout pass@1; kill <1.15× над 34% или >1 регрессия.
Почему не повтор закрытой линии: L1/L2 закрыты на verifier self-play, plain SFT принятых траекторий и best-of-N; DTR меняет источник сигнала (один label идентифицирует процедуру, а не судит каждый ответ) и адресует majority lock-in, которого в тех циклах не было. Оговорка: нужен nameable-процедурный класс ошибок; на агентных задачах он может отсутствовать.

### Кандидат 4: FEED — калибровка MoE-квантования из самого роутера (arXiv:2612.29854) — https://arxiv.org/abs/2612.29854
Механизм: PTQ экспертов MoE страдает от expert starvation (неравномерный роутер даёт мало токенов) и corpus-bias калибровки; FEED генерирует синтетические калибрационные токены из разностей весов экспертов w_i - w_j (нормали границы решения роутера) с RMSNorm-коррекцией масштаба, без внешнего корпуса.
Множитель: не заявлен; на Mixtral, GPT-OSS, Qwen2/Qwen3 MoE при W3 стабильно лучше GPTQ и MoEQuant, крупнейший выигрыш на OOD C4.
Гейт ≤2 GPU-ч: существующий 650M MoE ckpt (SG-Top1 E128 или moe_latent), W3/W2 PTQ: GPTQ-калибровка vs FEED-токены из роутера; eval-contract BPB + OOD-срез; kill если dBPB vs GPTQ > -0.02 или нет OOD-улучшения; калибровка без обучения, только forward.
Почему не повтор закрытой линии: E4 rate-distortion был post-hoc codebook 650M dense/MoE-1, SG-Top1 закрыт по liveness роутера в обучении; FEED не меняет роутер/обучение, а чинит калибровку low-bit экспертов при starvation. Оговорка: мы обучаем ternary QAT с нуля, PTQ-аддон полезен только для E2/E3 post-hoc сжатия или W3-конвертации.

## Наблюдения / одна строка (вечер 2026-12-23)

- 2612.36998 Looping Can Improve LLM Self-Assessment: recurrent depth калибрует уверенность (снижает confidence на неверных), выгоднее CoT по compute; петля закрыта для pretraining, но как inference-режим self-assessment — watch.
- 2612.36453 When Does Looping Help?: теория, looped vs untied residual ReLU; глубину выбирать по validation; предупреждение к закрытой петле, не кандидат.
- 2612.32186 ReSink: в гибридных linear+softmax LM (9 семейств) перенос recurrent state через KV-eviction ломает attention sink и даёт repetition loops; training-free правило считать boundary-токен от нулевого linear state, <0.7% latency, до 1M токенов; для нашего KDA+GQA serving — watch.
- 2612.35664 What the Weights Say and What the Model Knows: doc-to-LoRA адаптеры — attribute-value memory; core в 180× меньше чисел проигрывает OOD; предупреждение для adapter/Engram памяти, не механизм.
- 2612.30389 Profile, Adapt, Lock (PAL): row-sparse fine-tuning верхних gated-FFN слоёв, профилирование по U-PROBE, lock строк, без replay; 3/4 ckpt лучше baselines. Это ДРУГОЙ PAL (имя совпало с закрытым rank-8 prefix LoRA PAL), L4-идея; не путать и не запускать под старым именем без нового гейта.
- 2612.30579 GRCT: rate-distortion residual-constrained training, адаптивная структура во время обучения; 93.8% layer pruning +1.50pp, train/infer до 1.53×/4.06×; не loss-vs-FLOPs экспонента, cheap efficiency follow-up.
- 2612.36359 Measure First: шум autonomous research loop (480 прогонов) доминирует accept rule; 5-run Welch 0.180 power при 0.5σ; рекомендация 10 re-runs неизменного пайплайна; релевантно нашим RSI-гейтам, процессная заметка.
- 2612.36051 End-to-End Scaling Ladders via Item-Response Scaling Laws: 470M–8B, IRT-capability log-linear in compute, MAE 1.7–2.5× лучше BPB-линка; SFT+GRPO = 1.84× compute vs SFT; методология scaling ladder, не архитектура.
- 2612.32032 WitnessPlay: self-play мутацией исполняемого verifier (переключение semantic switches, fault library, mixture model) вместо LLM-judge; 69.2→81.5% на 185 policy; verifier self-play у нас закрыт, но мутация checker — другая форма; >2 GPU-ч, watch.
- 2612.31822 Recursive Self-Deterioration:耦合 mechanisms могут ухудшать protected objective совместно, даже когда solo-абляции и eval показывают прогресс; caution для L1/RSI, не кандидат.
- 2612.31826 What Language Models Forget When They Train on Themselves: distillation with residual verifier weights сохраняет редкие ответы; self-training diversity caution для L1-подобных циклов.
- 2612.34209 DOVAS: динамический online optimizer-aligned data selection для multimodal instruction tuning, половина compute бюджета обгоняет full dataset; data-curation watch, не pretraining BPB.
- 2612.31559 NG-LoRA: closed-form natural-gradient LoRA через K-FAC + rank-r проекцию, без шагов тренировки после конструктора; полезно для L4-адаптеров, не экспонента.
- 2612.33774 block-permuted 2:4 pruning: per-block column permutation + sparse tensor core kernels, Llama-2-7B WikiText-2 PPL 7.9 vs 9.9–12.1; efficiency/kernel, не pretraining mechanism.

## Отсев 2026-12-23 (вечер): inference-only / >16GB / >1B / closed lines (одной строкой)

- 2612.37744 Nested-MoE (memory budgets inference; уже утренний отсев), 2612.34507 distributed DLM-MoE inference, 2612.33424 M³MoE inference, 2612.32635 MoE speculative decoding, 2612.32217 MoE-Suika offload, 2612.31103 on-device MoE, 2612.37542 GroupIndex sparse attention, 2612.37363 Info-Store long-context compression, 2612.37426 NTK memory long-context, 2612.37545 Basil 1B (block diffusion, >89B tok), 2612.33231 HALO / 2612.36030 SelfBlock (BD closed), 2612.36106 DiffuMamba-H-8B (8B diffusion), 2612.37536 memory writers agents, 2612.36436 State-Readout decoupling world models, 2612.35248 EVERA (multimodal 3-adapter self-evolution, >2 GPU-h), 2612.33050 FisherAcc 550B, 2612.37611 DeepSWE-Pro benchmark, 2612.37570 FocalRL (утренний), 2612.36549 CIPS (утренний), 2612.37709 FuseSpec speculative, 2612.36753 HA-WAM / 2612.36031 GP-JEPA / 2612.37399 PINT-JEPA (JEPA вне текстового LM/бюджета), 2612.33266 SSP / 2612.35527 StrideKV / 2612.34363 KV migration (serving), 2612.35304 Do World Models Simulate Time / 2612.35444 world-model planning (не LM pretraining).

## 2026-12-24 — скан 2026-12-22..2026-12-24 (приоритет 2026-12-23)

Инструмент: arxiv MCP `search_papers` + `get_abstract` (~20 запросов: MoE/routing, memory layers, loops/adaptive, JEPA/representation, byte/tokenization, long-context/SSM, agentic RL/verifier/self-improvement, data curation, low-bit). Окно `date_from=2026-12-22`, `date_to=2026-12-24`, cs.LG/CL/AI/CV. Новые записи за 2026-12-23 уже в индексе (последние 2026-12-23 18:56 UTC). Прошлые сканы 2026-12-22 и 2026-12-23 (утро/вечер) не повторяю: ESC, Route-Aware FFN, Catalyzed Finetuning, BoolGPT, LLAL, StaVER, CIB-JEPA, SelfSCRIBE, L-IPG, CoRed, ENGRAM TTA, Potato/PFD-Net, Task Identity Subspace, DTR, FEED, closure-строки, PLE-скрин и списки отсева уже учтены.
Итог: подтверждённого ≥×10 нет. 3 кандидата с гейтом ≤2 GPU-ч + 1 дешёвый L4-аддон. Первый — runtime-контроллер поверх n-gram PLE (прямо в текущую PASS-линию), второй — расширения delta-rule для KDA, третий — event-conditioned mixer/EGAM как более дешёвая замена KDA.

### Кандидат 1: Context-Demand-Aware Control for N-gram Transformers (arXiv:2612.37972) — https://arxiv.org/abs/2612.37972
Механизм: N-gram ветка используется не только как вход, а как token-level runtime-контроллер: learned certainty score управляет attention-output gating и embedding recall по глубине, а также attention span и locality bias по последовательности; shared predictive-reactive controller обновляет score по layerwise attention statistics. 1.3B, 3 seed: held-out PPL 13.79→12.75 (−7.5% rel) при 3.1% train-time overhead, ниже BPB на WikiText-103; на 350M четыре actuator'а с learned constants держат 68% прироста, per-token certainty +24%, refinement +8%; опциональный certainty-driven skipping даёт 10.7% speedup при +0.16 PPL и 90% downstream-прироста; single-seed 2.8B/3.93B подтверждают порядок.
Множитель: явного ×N нет; 7.5% rel PPL ≈ 0.113 bits/token эквивалент, не экспонента; поверх уже PASS n-gram PLE это дешёвая надстройка.
Гейт ≤2 GPU-ч: 25.4M byte LM (или 191M token LM), 4000 шагов, 2 seed; n-gram PLE baseline vs PLE+controller при равных nominal FLOPs и отдельно equal-step; eval-contract BPB + context-removal/long-context probe; kill если dBPB > -0.02 vs PLE (или < -0.03 vs dense_small), либо step overhead >1.5× без speedup на eval.
Почему не повтор закрытой линии: наша n-gram PLE линия PASS на статической таблице + gates; здесь n-gram certainty становится runtime-контроллером глубины/attention/recall, а не новой таблицей или frozen prior (ENA). Не HBS/SG-Top1.

### Кандидат 2: Gated and Higher-Rank Delta Learning (arXiv:2612.38228) — https://arxiv.org/abs/2612.38228
Механизм: из weighted ridge regression выводятся GDL (ridge penalty масштабирует входящее состояние на γ_l = 1 − η_l λ_l), DDL-2 (совместная коррекция r последних KV-предсказаний, update rank ≤ r) и GDL-2 (оба). При фикс. pretraining-бюджете GDL-2 даёт лучший LAMBADA PPL, когда learned window weights изначально в пользу текущего ключа; равная инициализация — лучший BABILong QA1–QA5; rank-1 GDL лидирует на MQAR и StateBench. Диагностика: ведущая сингулярная компонента несёт 95.8–98.7% энергии коррекции, но её одной недостаточно; gating уменьшает удержание записи через 6 слоёв.
Множитель: численного ×N в абстракте нет; заявлены лучшие PPL/accuracy при фикс. бюджете и MQAR/StateBench.
Гейт ≤2 GPU-ч: 25–60M token LM (KDA+GQA, AttnRes), 3000–4000 шагов, 2 seed; KDA baseline vs GDL-2 (r=2) и rank-1 GDL; equal FLOPs; eval-contract BPB + MQAR/StateBench-style probe; kill если dBPB > -0.01 и нет прироста на probe, либо step >1.5×.
Почему не повтор закрытой линии: KDA уже в стеке; это расширение delta-rule (gated/rank-r коррекция состояния), не TTT (fast weights закрыты), не петля и не новая memory layer. Оговорка: гиперпараметр окна и инициализация критичны.

### Кандидат 3: Pay at the Event: FLINT + EGAM (arXiv:2612.38664) — https://arxiv.org/abs/2612.38664
Механизм: event-conditioned recurrent block разделяет дешёвый diagonal carry на каждом токене и экспрессивные Householder-преобразования только на выбранных событиях; при известных заранее event gates рекуррентность переорганизуется вокруг событий, стоимость растёт с числом событий, не с длиной. EGAM — fixed-size associative memory: binary addressing, gated additive writes, normalized slot reads; memory-проекции заменены на additive/bitwise. 1.2× быстрее forward vs Gated DeltaNet-2 на density 0.1, len 2048; mixer MACs 0.865M→0.469M/токен/слой; WikiText-103 PPL 26.705→26.709 (3 seed); FineWeb-Edu 122.54M/1.007B токенов val PPL 29.355→29.366 при mixer MACs 1.838M→1.047M; state независим от длины, ~1/8 KV-кэша attention на 1024.
Множитель: не ×N; равное качество при ~1.76× меньше mixer-MACs и 1.2× speed плюс меньше состояние. Для 16 GB — efficiency-рычаг, не loss-vs-FLOPs экспонента.
Гейт ≤2 GPU-ч: 25–60M token LM, 4000 шагов, 2 seed; KDA baseline vs FLINT-EGAM mixer при равных train-FLOPs и отдельно equal-step; eval-contract BPB + MQAR/long-context probe; kill если dBPB > -0.02 на равных FLOPs или ускорение шага <1.15×; отдельный kill на некаузальность/невоспроизводимость event gates (должны считаться из прошлого контекста).
Почему не повтор закрытой линии: замена/удешевление recurrent mixer в long-context линии (KDA+GQA), не петля, не Binder/VSA, не memory слои поверх attention; EGAM — fixed-size associative state, а не внешняя таблица PLE.

### Кандидат 4 (L4-аддон): Less Precision, Less Forgetting (arXiv:2612.39602) — https://arxiv.org/abs/2612.39602
Механизм: precision хранения weights/gradients/optimizer state во время fine-tuning существенно влияет на forgetting: хранение в bf16 вместо fp32 при той же precision вычислений снижало forgetting до 16.3 пунктов в среднем во всех full-SFT конфигурациях, без обязательной потери new-task accuracy; часть обновлений слишком мала, чтобы изменить веса после округления. Эффект хранения может быть больше выбора алгоритма и переворачивать ранжирование алгоритмов; LR и storage precision надо настраивать совместно.
Множитель: не заявлен; retention/forgetting-эффект (до 16.3 pp), прямой вход в L4-гейт.
Гейт ≤2 GPU-ч: 25–191M, 2 домена последовательно (wiki→код/математика или 650M SFT ckpt + 50-task), bf16-storage vs fp32-storage fine-tuning при равном числе шагов и equal new-task loss; L4-гейт dOld ≤ +0.02, dNew ≥ -0.05; kill если нет снижения forgetting ≥30% или new-task падает >0.02 BPB / >1 задача. Проверить на ternary/nvfp4: мастер-веса и optimizer state в bf16 vs fp32.
Почему не повтор закрытой линии: L1/L2 verifier self-play закрыты, L4 continual proposed не запускался (катализатор/подпространства/ENGRAM — другие механизмы); это не память и не replay, а режим численной точности хранения. Оговорка: авторы — bf16/fp32 полный SFT, не ternary QAT; переносимость на наш стек — часть гейта.

## Наблюдения / одна строка (2026-12-24)

- 2612.39723 Marlin: recurrent KV memory для looped LMs (parameter-free soft decoding на embedding manifold + virtual prefix KV slots; 4 looped модели, 95.5–99.6% на unseen two-hop без CoT). Петля закрыта для pretraining, но как inference-механизм памяти/recall — watch.
- 2612.39608 Polyphase Looped LMs, 2612.38938 RefractLoop (ранний halting ломает KV будущих токенов), 2612.39444 rank-one update in frozen looped LM (Ouro-1.4B), 2612.36453 When Does Looping Help?: всё про закрытую петлю/adaptive depth; не кандидаты.
- 2612.38260 Threshold Kernels: для dense binary/ternary training rounding-градиенты дают реверс ранжирования и T·loss → явный предел; предупреждение/теория для нашего ternary QAT (на 4-bit digits loss предсказан в 2%, gradient inner products недооценивают на ~55%).
- 2612.38774 LevUCB: learning-free sample-level joint data selection (quality + leverage score UCB), 1.1B/100B токенов: +0.62% avg general tasks, −0.003 BPB code, −0.001 BPB math vs DCLM-fastText — прирост крошечный для нашего 32–60M бюджета; watch, не гейт.
- 2612.38090 TASK: kernel-based task-aware selection весов сэмплов, top-2 на многих задачах, масштаб >1e8; data curation watch, пост-тренинг/мультимодальность.
- 2612.39124 The Data Foundations of Multimodal Intelligence Part 1: обзор/таксономия текстовых и визуальных корпусов для pretraining/mid-training (таблицы, синтетика, длинный контекст, траектории); процессная заметка, не механизм.
- 2612.39510 S1bylSense: recursive verifier improvement через S1-as-compute-investor + adversarial probing; AutomationBench 6 доменов; verifier self-play линия закрыта, нужен sandbox/S2 и >2 GPU-ч — watch.
- 2612.38168 β-Bregman Policy Optimization (βBPO) для RLVR/GRPO: сохраняет diversity, pass@1 competitive, pass@k растёт; RL/GRPO на 650M не запускался (gap 0), post-training, не pretraining-множитель.
- 2612.36912 Anchored comparative feedback (anchored GRPO): 80.1% vs 43.7% imitation на TripTailor, 5× на TravelPlanner; нужен LLM-judge сравнения планов, >2 GPU-ч на 650M/50-task; agentic post-training watch.
- 2612.39101 Learning at the Frontier: перезапись query+rubric после освоения задачи для deep-research RL (Qwen3-8B); >бюджета, watch.
- 2612.37934 STODA: MoE expert collapse лечат через Hurwitz-Radon orthogonal adapters; проверено только в PEFT diffusion, не LM pretraining; идея для MoE-разнообразия, далеко от стека — watch.
- 2612.39353 Multivac-RSI: платформа unified loop/gate для RSI; не механизм, RSI-петля L1 закрыта.
- 2612.39507 Goodhart mirage: official verifiers 20 benchmarks / 17 models ~50k rollouts искажают ранжирования; методологическое предупреждение для L1/L2-гейтов.
- 2612.38051 Are Multiple AI Agents Smarter than One?: multi-agent критика/солвер не превосходит single reasoning model на равном compute; подтверждение нашего выбора соло-цикла.
- 2612.39655 Synthesized Intelligence: теоретическая позиция про детерминизм/фабрикацию; не механизм.

## Отсев 2026-12-24: >16GB / inference-only / >1B / closed lines (одной строкой)

- 2612.38926 Profiling Batch-1 Serving 552B MoE (serving), 2612.38535 ProFiMoE (inference), 2612.38243 DynAI (simulator), 2612.39343 FlashAdapter-KV / 2612.38596 KVQSA / 2612.38347 Skipped Tokens / 2612.38268 Edit-Path Cache / 2612.38234 DASH / 2612.38217 GVR / 2612.37542 GroupIndex (inference/serving), 2612.37744 Nested-MoE (inference, вчера), 2612.38334 FormaMem (text-image memory compression), 2612.38583 Reversal Blocking (CoT/интерпретация), 2612.38319 context-induced functional states (интерпретация), 2612.38070 decompilation (анализ), 2612.36285 ADIS-Law (CPT annealing scaling laws, domain injection, без архитектуры/гейта), 2612.39669 TriCycleJEPA / 2612.39384 SAIL-JEPA / 2612.39328 LeWM action JEPA / 2612.39254 MV-JEPA / 2612.38630 ERP-JEPA / 2612.37926 DreamJEPA (vision/robot JEPA), 2612.39741 DESA (merging RL experts), 2612.39059 production debiasing MoE, 2612.36334 many-to-many feature routing (interpretability), 2612.39523 Guarani tokenization benchmark.

## 2026-12-24 late — скан 2026-12-23..2026-12-24 (вечер)

Инструмент: arxiv MCP `search_papers` + `get_abstract` (~35 запросов по MoE/routing, memory layers, loops/adaptive, JEPA/representation, byte/tokenization, long-context/SSM, agentic RL/verifier/self-improvement, data curation, low-bit). Окно `date_from=2026-12-23`, `date_to=2026-12-24`, cs.LG/CL/AI/CV. Записей с датой 2026-12-24 нет (последняя 2026-12-23 18:59:57 UTC); это догон записей 18:56–18:59 и статей, не попавших в утренний скан 2026-12-24. Прошлые сканы (2026-12-22, 2026-12-23 утро/вечер, 2026-12-24 утро) не повторяю: ESC, Route-Aware FFN, Catalyzed Finetuning, BoolGPT, LLAL, StaVER, CIB-JEPA, SelfSCRIBE, L-IPG, CoRed, ENGRAM TTA, Potato/PFD-Net, Task Identity Subspace, DTR, FEED, Context-Demand-Aware N-gram Control, GDL/DDL, FLINT+EGAM, Less Precision Less Forgetting, Threshold Kernels, LevUCB, TASK, S1bylSense и все отсевы уже учтены.
Итог: подтверждённого ≥×10 нет. 1 сильный кандидат на нашем масштабе (активационная разреженность) + 2 agentic-рецепта с оговорками (короткие задачи/многоходовая среда).

### Кандидат 1: SymbolicLight V3 — native activation-sparse dual-path LM (arXiv:2612.38845) — https://arxiv.org/abs/2612.38845
Механизм: UnitRMSNorm ($\mathbb{E}[\gamma_{\mathrm{eff}}^2]\equiv 1$) + continuous $2\times$ FirmShrink даёт аналитическую гауссову точку разреженности без L1 и без STE-mismatch; три сайта активационно-разреженных линейных слоёв опускают нулевые входы из арифметики и трафика памяти. Блок: параллельно causal softmax local attention ($W=256+4$ anchors) и causal Conv1d(k=4) + output-gated Griffin RG-LRU ($O(1)$ state), 17 tied-embedding слоёв, 197.45M параметров. 50B токенов WSD + 80M chat SFT на 48K токенизаторе: пропускает 59.94% весов backbone (64.26 MB/токен активного INT8 чтения) и побивает matched-recipe dense GPT-2 194M на 50B: PPL 35.53 vs 37.82, BPB 1.3612 vs 1.3763, commonsense 39.25 vs 38.88%, procedural 35.81 vs 32.55%; zero-cal NVFP4-дрейф +2.38% vs +308.63% после 253× overtraining. Co-designed kernels: 4.50× на 4K у GTX 1060, 9.26× у RTX 5090 (1.5B backbone).
Множитель: явного ×N нет; 59.94% skip ≈ 2.5× меньше активных весов/трафика, kernel speedup 4.50×/9.26× на своих GPU плюс +0.015 BPB и сильная NVFP4-устойчивость. Оценка: efficiency-рычаг ×1.5–2.5 при равных FLOPs, не экспонента.
Гейт ≤2 GPU-ч: 25.4M byte LM и/или 191M token LM (KDA+GQA, AttnRes), 4000 шагов, 2 seed; dense ternary/nvfp4 baseline vs активационно-разреженный вариант (UnitRMSNorm + 2×FirmShrink + masked/gathered linear), считать реальную долю нулевых входов и wall-clock (dense-маска ≠ speedup), сравнение при равных активных FLOPs. Kill: dBPB > -0.02 при равных активных FLOPs, или доля нулей <30%, или gathered-путь не быстрее 1.15× на шаге.
Почему не повтор: threshold-kernel/ternary линия — про весовую квантизацию и STE; здесь разреженность активаций с гауссовой фиксированной точкой через UnitRMSNorm+FirmShrink, не MoE/HBS/PLE/петля. Оговорка: выигрыш включает dual-path mixer, sparsity-часть надо изолировать.

### Кандидат 2: CDUP — bottleneck upsampling для environment-free агентного обучения (arXiv:2612.38896) — https://arxiv.org/abs/2612.38896
Механизм: LM-агент сегментирует траектории по стадиям задачи, находит bottleneck (стадию, куда доходит меньше всего эпизодов) и апсемплит шаги с неё и дальше с фиксированным ratio; применяется в context distillation и on-policy context distillation (teacher = та же модель с summary опыта), без RL и без пересборки среды. WebShop success vs CD: +16.4pp (Llama-3.2-3B), +3.1pp (Qwen2.5-3B); ScienceWorld +16.9/+9.9; работает также с OPCD и внешним teacher.
Множитель: не ×N; data-composition для agentic post-training. Оценка: потолок — доля потерь из-за недостижимых поздних стадий; на наших коротких 50-task может быть 0.
Гейт ≤2 GPU-ч: существующий 650M SFT ckpt + 50-task heldout + архив траекторий L1-циклов; назначить стадии (вручную или по шагам/подзадачам), апсемплировать поздний bottleneck, SFT 1024 шага (~16 мин); heldout pass@1. Kill: <1.15× над baseline 34% или >1 регрессия; если на задачу 1–2 шага и стадии не выделяются — kill сразу без GPU.
Почему не повтор: L1/L2 закрыты на verifier self-play и plain SFT принятых траекторий; CDUP меняет распределение шагов внутри уже собранных траекторий, не добавляет verifier/циклы/среду. Оговорка: наши задачи (shell/fix_test) короткие, bottleneck-эффект может отсутствовать; авторы — длинные WebShop/ScienceWorld.

### Кандидат 3: PREACT — pre-commitment teacher guidance для agentic on-policy distillation (arXiv:2612.38783) — https://arxiv.org/abs/2612.38783
Механизм: на каждом ходе student предлагает несколько кандидатов, фиксированный teacher выбирает один до исполнения в среде; только выбранный ответ дистиллируется и добавляется в историю с наблюдением, то есть teacher формирует и цель, и будущие состояния для обучения. Student остаётся единственным источником ответов. ALFWorld/ScienceWorld/WebShop: улучшение task performance на нескольких масштабах и инициализациях.
Множитель: чисел ×N в абстракте нет; качественный agentic-gain от выбора до действия, а не пост-фактум скоринга.
Гейт ≤2 GPU-ч: 650M SFT ckpt как student; teacher — тот же ckpt с checker/опытом в контексте (или более сильный ckpt); на 50-task наборе K=4 кандидата на ход, teacher выбирает до исполнения, затем SFT 1024 шага (~16 мин) + rollout. Kill: <1.15× heldout pass@1, или teacher-choice не лучше случайного/student-likelihood выбора; если задача одноходовая — сводится к закрытому L2 best-of-N, не запускать.
Почему не повтор: L1/L2 самопетли закрыты; здесь teacher выбирает среди student-кандидатов до среды и меняет распределение будущих состояний, а не verifier-скоринг после действия. Оговорка: нужен многоходовый env и teacher; на 650M teacher может быть не сильнее student → нулевой сигнал.

### Наблюдения / одна строка (2026-12-24 late)

- 2612.39043 SERESA: training-free ограничение рекуррентности по головам SSD (Mamba-2/Nemotron-H) по Effective Recurrence Length; 78–83% голов ограничены, PPL/accuracy в норме, SSD core 1.75–2.02×, prefill 1.06–1.29×; inference/prefill, watch для long-context KDA/GQA serving.
- 2612.38796 Locating the Errors That Matter in a Quantized KV Cache: в FP8 KV ошибка первого слоя объясняет 89% vs 5.3% accuracy на 100 math; KeepL0 держит только ключи слоя 1 в FP32 (+512 байт/ток), 98.25% FP8 capacity, throughput ±1% на 4 workload; полезно для nvfp4 KV, не pretraining.
- 2612.38482 ENIGMA: LLM-guided поиск эквивалентных неизоморфных computation graphs для обучения; median 1.408× speedup (6 model families, RTX A6000, 83 timed comparisons), 2 workload влезли только после переписывания; tooling/efficiency, не loss-vs-FLOPs механизм.
- 2612.39703 EditRL (coding agents: static type-check + synthesized execution test, 71.7→85.4% pass both, +8.9 над Muse Spark 1.3), 2612.39594 Async RL queueing (balance node ratio before bounding staleness, 1.8–2.15× throughput на Qwen3), 2612.38937 ATP KV eviction (training-free adaptive top-p, ~25% cache при 50% cap), 2612.39528 PURL (continual RL formal forgetting bound): post-training/serving/RL-теория, вне нашего pretraining-бюджета и закрытых линий.
- 2612.38166 AF-JEV (audio JEV + prosody-contrast replay, +5.2pp stress pairs), 2612.38161 CM² multimodal dataset distillation, 2612.38800 ASR-verifier TTS self-training, 2612.39582 Intuit-WAM, 2612.39633 L²WM, 2612.38351 AdaMem, 2612.38416 LongViM: вне текстового LM-бюджета/vision-audio/agent-memory, не кандидаты.


## 2026-12-26 (скан 2026-12-24..26)

Инструмент: arxiv MCP `search_papers` + `get_abstract` (~35 запросов: MoE/routing/load-balancing, memory/FFN, loops/adaptive depth, JEPA/predictive objectives, byte/tokenization, long-context/SSM, agentic RL/verifier/self-improvement, data curation, optimizer/pretraining). Окно `date_from=2026-12-24`, `date_to=2026-12-26`, cs.LG/CL/AI/NE/CV. Записей за 2026-12-25..26 в индексе нет (`total=0`), есть все записи 2026-12-24 (последняя 18:59 UTC); прошлый скан 2026-12-24 late их не видел. Прошлые сканы не повторяю: ESC, Route-Aware FFN, Catalyzed FT, BoolGPT, Potato/PFD-Net, Task Identity Subspace, DTR, FEED, Context-Demand-Aware N-gram Control, GDL/DDL, FLINT+EGAM, Less Precision Less Forgetting, SymbolicLight, CDUP, PREACT, PLE n-gram и закрытые линии EXPONENT-HUNT (SurprisePatch, HBS-FFN, loops, block diffusion, Binder, SG-Top1, ENA/ECRD/CGW, SSB/PAL/DRR, verifier self-play, TTT/JEPA v5, CODI и др.) учтены.

Итог: подтверждённого ≥×10 нет; свежих архитектур/FFN/memory/loops/byte-токенизации на 24 дек нет. Три кандидата с гейтом ≤2 GPU-ч: contrastive self-distillation EpiC, low-bit PTQ DuetQ, data-curation depth-vs-breadth. Первый — единственный, который бьёт в агентную/self-improvement линию статическим сигналом без верификатора.

### Кандидат 1: Epistemic Contrastive Self-Distillation / EpiC (arXiv:2612.40749) — https://arxiv.org/abs/2612.40749
Механизм: On-Policy Self-Distillation с privileged context (решения/фидбек среды) нестабилен и может ухудшать модель. Авторы находят Epistemic Contrast Law: до обучения разность уровня рефлексии между teacher (deliberative context) и student (direct context) предсказывает прирост после обучения; важен contrast, а не содержание решения. EpiC строит статическую цель, противопоставляя замороженную модель в deliberative и direct контекстах, без reference-решений и верификаторов; теория даёт строгую выпуклость/единственный оптимум и closed-form target без итеративного repulsive drift. На 14 конфигурациях (6 моделей, 3 семейства, 4 режима) EpiC стабильно лучше базлайна и стандартного OPSD, обходит native thinking на competition math и переносится между reasoning-доменами.
Множитель: явного ×N нет; заявлен consistent post-training/reasoning gain, не loss-vs-FLOP экспонента. Оценка: ×1.1–1.3 на reasoning/agentic pass@1 при удачном contrast, иначе 0.
Гейт ≤2 GPU-ч: существующий 650M SFT ckpt (fix3) + 50-task heldout. Построить direct vs deliberative контексты на train-пуле (direct = задача; deliberative = задача + checker/experience summary); до обучения измерить epistemic contrast (если ≈0 — kill без GPU); сформировать static contrast-target и SFT/дистилляция 1024 шага (~16 мин), затем heldout pass@1. Kill: <1.15× над baseline 34% (ниже ~39/50) или >1 регрессия; суммарно <2 GPU-ч.
Почему не повтор закрытой линии: verifier self-play (1.118×→0.842×) и L2 best-of-N (1.00×) закрыты; EpiC не требует верификатора, reference-решений и итеративного цикла, а проверяет именно epistemic contrast как статический target. Оговорка: доказано на math-рассуждениях; на наших coding/shell задачах deliberative-контекст должен реально быть сильнее direct, иначе contrast=0 — это и проверяет дешёвый pre-gate.

### Кандидат 2: DuetQ — совместная оптимизация codebook и assignments для low-bit PTQ (arXiv:2612.41241) — https://arxiv.org/abs/2612.41241
Механизм: PTQ на предельно низких битах страдает от ошибки дискретизации. DuetQ эквивалентным преобразованием отделяет непрерывный layer-wise reconstruction loss от дискретной квантизации; обе подзадачи (codebook и assignments) решаются точно для affine-квантизаторов и nonuniform scalar codebooks, с доказанной сходимостью и R-linear скоростью. На LLM 1B–14B лучше PTQ-базлайнов по PPL и zero-shot accuracy; расширяется на diffusion transformers.
Множитель: не loss-vs-FLOP, а качество при фиксированных битах/параметр; прямой вход в E2/E3/E4 (0.1 bit/param через sparse slots + low-bit codebook). Оценка: улучшение floor на 1.5–2 b/w, не экспонента.
Гейт ≤2 GPU-ч: существующий 650M ckpt; W2/W3 (и/или 1.5–2 bit nonuniform scalar codebook) DuetQ vs GPTQ и наш E4 VQ baseline; eval-contract BPB (только forward/квантование, <1 GPU-ч). Kill: dBPB vs лучшего baseline > -0.02 или нет выигрыша в bits/param при равном BPB.
Почему не повтор закрытой линии: E4 rate-distortion проверял статический VQ/ternary codebook и дал knee ~1.5 b/w; FEED калибрует MoE-экспертов из роутера; DuetQ меняет оптимизацию codebook+assignments (точные подзадачи, nonuniform scalar/affine) и ортогонален FEED. Оговорка: PTQ ≠ наш ternary QAT с нуля; трансфер на ternary/nvfp4 — часть гейта.

### Кандидат 3: Depth beats Breadth — композиция данных depth-vs-breadth (arXiv:2612.40846) — https://arxiv.org/abs/2612.40846
Механизм: при фиксированном бюджете данных, как только грубые области домена покрыты, выгоднее тратить токены на меньшее число концептов с большим числом различных примеров на концепт, а не балансировать breadth. На iNaturalist 2024 и ImageNet-21K-P, четырёх SSL архитектурах (DINOv3, VISReg, iBOT, MAE) depth-аллокация улучшает in-domain, held-out концепты и близкие датасеты; какие концепты включать, зависит от близости к покрытым. Теория hidden uniform cluster prior.
Множитель: явного ×N нет; data-efficiency, не loss-vs-FLOP; доказано только на vision SSL.
Гейт ≤2 GPU-ч: 25.4M byte/token LM, 4000 шагов, 2 seed (~0.1–0.3 GPU-ч на arm); кластеризовать train-корпус по темам/эмбеддингам, сравнить breadth-сбалансированный vs depth-корпус (меньше кластеров, больше сэмплов на кластер) при равных токенах; eval-contract BPB + held-out кластерный probe. Kill: dBPB > -0.02 vs breadth или деградация на широком eval-contract (распределение шире vision-домена).
Почему не повтор закрытой линии: прошлые data-гейты проверяли per-sample приор/вес (ENA/ECRD/CGW), selection/UCB (LevUCB/TASK/DOVAS) и n-gram таблицы; здесь состав корпуса по концептам при фиксированном числе токенов. Оговорка: текст ≠ vision SSL; гейт проверяет перенос на LM.

## Наблюдения / одна строка (2026-12-26)

- 2612.41057 NPO: off-policy RLVR через policy mirror descent с Nesterov-обновляемым anchor (slow averaging + lookahead), ratio-free; стабилизирует stale/mismatched rollouts под FP4 async, держит general-text PPL; сильный кандидат в agentic RL, но у нас нет RL-пайплайна (gap 0) и >2 GPU-ч на 650M/50-task — watch.
- 2612.40955 CREMA: score-centred REINFORCE + token-KL к EMA-reference, без importance ratios и router replay; 93.2±0.7% held-out Pass@1 на Reasoning Gym, без компонентов коллапс до 0–1.4%; релевантно RL на MoE (SG-Top1/PLE), watch.
- 2612.40728 GAIPO: иерархический credit assignment — дискретный verifier задаёт знак, continuous PRM масштабирует величину; убирает verifier suppression; post-training RL watch.
- 2612.40502 The 2KB Token: 64–72× сжатие KV всех слоёв в общий int4-код 2KB/токен, linear encoder/decoder обучаются offline за несколько GPU-ч, 98.8–99.3% LongBench, 32k RULER match, 2–5.25× throughput; serving/long-context watch, не pretraining-множитель.
- 2612.40952 Omega Tide: 2.56M-параметровая система с 512B persistent state, BPB 2.2381 vs Transformer 2.8209, 120/120 digit recall через 4096 токенов; в отчёте нет архитектуры и смешана task-specific обработка, выводы нельзя изолировать — watch за отдельной статьёй Tranquillitatis.
- 2612.41268 Beyond Full Rank: Gaussianized LeJEPA density-score может ранжировать OOD назад (AUROC до 0.02) из-за view invariance; предупреждение для закрытой JEPA-линии, не механизм.
- 2612.40980 SURCO: training-free survivor compensation для pruning recurrent state Mamba-3 — closed-form reweighting readouts после 50% удаления состояния, +2–6% accuracy; идея для KDA state pruning/inference, watch.
- 2612.41191 COET: continual RL через orthogonal equivalence transform (сохраняет сингулярные значения, без spectral penalty, выравнивает величину апдейтов); control-задачи, не LM BPB — watch рядом с L4.
- 2612.41318 PCLI: progressively compensated linear indexer для sparse attention; error 0.162%→0.035% при том же scoring budget на LongBench v2 (GLM-5.3); long-context serving watch.
- 2612.40731 Does Sparse Attention Fail the Heads That Copy?: shared indexer теряет 20–30 pp на copying-задаче при почти неизменном PPL; добавление копирующим головам нескольких десятков своих токенов даёт +13 pp; диагностика для sparse attention.
- 2612.40441 NormProxy: top-5% токенов по gradient norm несут >90% net OPD-апдейта, 1% токенов соизмерим с полным on-policy distillation; полезно, если появится teacher/OPD, watch.
- 2612.40227 ACE: self-evolving reasoning с замороженным Coder — execution consensus даёт pseudo-labels, step reweighting и curriculum; 4 бэкбона, multi-round; пересекается с закрытой verifier self-play/DTR и >2 GPU-ч — watch.
- 2612.40763 A⁴: tree-разложение дисперсии по шагам и адаптивное распределение sampling budget на высоко-неопределённые действия; +11.7% relative на 3 интерактивных средах; agentic RL watch (наши задачи короткие).
- 2612.40958 CoLES: continual-learning suite (6 задач, 520K примеров); shared LoRA учится меньше и забывает больше full FT, sequential full FT дал +1.31 pp backward transfer на Qwen3-4B, format hijacking маскирует забывание; полезно для дизайна L4-гейта.
- 2612.40487 Same Trace, Opposite Outcomes: counterfactual-инструмент аудитит успешные траектории агента; 4 из 7 «impossible» деклараций имели solvable-двойника с тем же логом; data curation для агентных траекторий — watch.
- 2612.40269 TraceCraft: синтетические верифицированные multi-turn траектории в executable-средах (8k+ траекторий, 90k+ ходов) с правилами/инвариантами; генерация и SFT дороже 2 GPU-ч на нашем стеке — watch.
- 2612.40924 RL from outcomes: награда за исход не стимулирует проверку evidence и withholding при редких отказах; вставка checks из peer-эпизодов чинит 8/32 GRPO-ранов; reward-design watch.
- 2612.40886 CoT trajectory geometry: геометрия порядка предложений предсказывает корректность (0.754 balanced acc vs 0.589 length); сигнал для дешёвого verifier/курикула, но пока только анализ.
- 2612.41450 RSIBench / 2612.41368 RSI-Galaxy: эволюция harness без обновления весов; RSIBench лучший +8.33 pp held-out, но у GPT-5.5 +0.55 и −8.33 pp; RSI-Galaxy +6.33/+5.51/+4.79 pp на DeepSeek; RSI-линия закрыта, >2 GPU-ч — watch.
- 2612.40754 Probe, Predict, Plan: hardware-aware test-time scaling на Apple Silicon; 8 сэмплов стоят 2.7–6.1× одного, на равном wall-clock larger model/longer CoT бьют majority voting; inference-политика, не pretraining.
- 2612.41022 Self Decision Distillation: LLM дистиллирует своё reasoning в Jev-like single-pass student с lightweight scoring head + option-conditioned next-token loss; System-1 decision задачи, не LM pretraining — watch.
- 2612.40182 Godwit: сжигание весов модели nested sub-configs ради KV-cache в одной генерации (Gemma 3n E4B); serving/offload идея, вне pretraining-бюджета.
- 2612.41432 Looped Weight-Space Programming: LLM пишет веса looped-трансформера под алгоритм (Maze-Hard 100% vs GD 0%); петли закрыты, полезно как интерпретируемость/проверка оптимизаторов, не кандидат.
- 2612.40371 CDLM / 2612.41338 CDLM-Solver: continuous diffusion LM (Flow Mixture-of-Transformers) и training-free 16-NFE сэмплер (1024 токена за 16 шагов, 45× быстрее native); block-diffusion линия закрыта, inference/diffusion watch.

## Отсев 2026-12-26: >16GB / inference-only / >1B / vision-audio-medical / closed lines (одной строкой)

- 2612.41283 HyLin (long-context VLM), 2612.40837/2612.41051/2612.41064 (Mamba/SSM applications), 2612.41157 SAT, 2612.41174/2612.41145 (medical JEPA/dataset), 2612.41252 MoEarths, 2612.40933 radar MoE, 2612.40315 GLUQuant (2-bit diffusion MoE), 2612.40477 KVSteer (MoE KV cache), 2612.40254 MoE speculative decoding, 2612.41054 DualGate (early stopping), 2612.40324 SIEVE (sparse attention), 2612.41137 recommendation, 2612.41447 video world model, 2612.40796/2612.40588/2612.40732/2612.41456/2612.41454 (physical AI/world models/VLM), 2612.40610 selective post-training systems, 2612.40318 reward-model debiasing, 2612.41428 MO-GEPA (prompt search), 2612.41207/2612.40671/2612.41406/2612.40242/2612.41020 (agent memory/skills/context selection), 2612.41320 PCRR benchmark, 2612.40504 static embeddings, 2612.40214 unlearning, 2612.40340 spacecraft RSI, 2612.40394/2612.40267/2612.41405/2612.40812/2612.40909/2612.41032/2612.41081/2612.41123/2612.41394/2612.41423 vision/medical/audio applications.

## 2026-12-26 late — скан 2026-12-25..26: пусто

- arXiv за 25–26 дек пуст: `search_papers` по `cat:cs.LG` и `cat:cs.CL` с `date_from=2026-12-25, date_to=2026-12-27` → **0 записей**; тематические запросы (MoE routing/load-balancing/sparsity, memory/FFN, loops/adaptive compute, JEPA/predictive, byte/patch tokenization, long context/linear attention, agentic RL/verifier, data curation) с `date_from=2026-12-24` возвращают только 24 дек — всё разобрано в разделах выше (EpiC 2612.40749, DuetQ 2612.41241, Depth beats Breadth 2612.40846 + watch-лист).
- Новых кандидатов с гейтом ≤2 GPU-ч нет. Повторно всплыли, но вне: 2612.40254 (online error compensation + dynamic precision для MoE speculative decoding — inference), 2612.40732 LS-JEPA (latent planning/control, не LM), 2612.41245 (KV retention), 2612.41435 Ramulus (multi-agent research), 2612.41323 (clinical corpus).

## 2026-12-26 — VRAM-скан (по запросу: экономия VRAM без потери скорости и качества)

Запросы: memory-efficient training / activation checkpointing, fp4/fp8 training / stochastic rounding, optimizer memory / 4-bit optimizer / Adafactor, gradient compression, offloading, memory-efficient attention (2026-01..12, relevance).

Кандидаты с гейтом ≤2 GPU-ч (по приоритету):
1. **ZIP-SR — 4-битные состояния AdamW через preconditioner-space stochastic rounding (arXiv:2610.12444)**. Механизм: ошибка квантования моментов распространяется через рекурренцию и портит preconditioner; авторы показывают, что ошибка в state-space ≠ ошибка в preconditioner-space, и делают SR в координатах preconditioner с zero-inclusive codebook. Множитель: ×~2 меньше optimizer-state (у нас 4-бит дал −0.58 ГиБ/652M, −1.8 ГиБ/2B, но +0.236 BPB — наивный). Гейт: 200-шаг BPB 650M ≤0.01 Δ, затем 2B. Почему не повтор: наш M2 был наивный block-absmax 4-bit / factored v — ZIP-SR меняет именно пространство округления.
2. **SkewAdam — разные состояния для популяций MoE (arXiv:2607.19058)**. Dense backbone (5%): fp32 momentum + factored v; experts (95%): только factored v; router: exact v. State 2.6% от AdamW (81.4→31.3 GB peak на 6.78B). Гейт: 200-шаг BPB. Оговорка: наш m8+factored-v провалился (+0.254), но SkewAdam без momentum у экспертов и на 6.78B/больших токенах.
3. **NVFP4-рецепты: Quartet II / MS-EDEN (arXiv:2601.22813), «What Matters for NVFP4 Training» (arXiv:2610.24343), transposition-invariant 2D-block FP4 (arXiv:2607.24953)**. MS-EDEN — unbiased gradient quantizer 2× точнее SR; transposition-invariant scaling лечит bias 1D per-16 шкал после transpose (наша причина, почему `both` на MoE не прошёл 200-шаг BPB). Гейт: 200-шаг BPB для fp4 `both`; выигрыш −40 мс/шаг (aten::mm/cutlass → ~25 мс).
4. Reference для long-context: **OOMB (arXiv:2602.02108)** chunk-recurrent training O(1) activation memory + paged KV + sparse attention; **TapeSAC (2611.04897)** авто-SAC; **Know What You Need (2611.09614)** approximate rematerialization unbiased; **State-Aware Activation Recomputation (2611.00590)** replay contracts (релевантно — наш recompute уже ловил «другое состояние при реплее»).
Не берем: GeoFP8 (comms-only), «Half a Bit per Parameter» (восстановление состояния после падения GPU), offloading-системы (5250 GPU), stochastic-rounding RL, KV-eviction (serving).

## 2026-12-26 late-2 — скан 2026-12-25..27: пусто

- `search_papers` `cat:cs.LG` / `cat:cs.CL` с `date_from=2026-12-25, date_to=2026-12-27` → 0 записей; с `date_from=2026-12-24` → 129 (все 24 дек, уже разобраны в разделах выше). Тематические запросы (MoE routing/sparsity, sparse attention/long context, activation quantization training, KV cache, agentic RL, data curation) за 26–27 дек — 0.
- Новых кандидатов нет. Следующий содержательный скаут — когда arXiv возобновит публикации после праздников.

## 2026-12-27 — скан 2026-12-25..28: пусто (продолжение)

- `cat:cs.LG`, `cat:cs.CL`, `all:LLM` за 25–28 дек → 0 записей; последние доступные — 24 дек (разобраны). arXiv не публикует (праздники). Кандидатов нет.

## 2026-12-28 — скан 2026-12-27..29: пусто

- `cat:cs.LG` / `cat:cs.CL` за 27–29 дек → 0 записей; последние доступные — 24 дек (129, разобраны). arXiv не публикует. Кандидатов нет.

## 2026-12-29 — скан 2026-12-28 (cs.LG 134, cs.CL 75): 4 кандидата

### 1. ReDAPT: Recurrent Depth Adaptation for Large Reasoning Models — arXiv:2612.44397 (28 дек 2026)
- **Механизм**: двухстадийный пост-трейн конвертирует полностью обученный (post-trained) не-рекуррентный трансформер в луповый: 3 прохода через средние слои; стадия 1 — SFT адаптирует модель к рекуррентности; стадия 2 — on-policy distillation (OPD) по фидбеку на собственных ответах. 6 моделей (Qwen3, OLMo 3, Ministral 3; 1.7B dense — 30B MoE): +13.4 пп competition math, +19.3 code, +17.1 multi-turn tool use; лупнутые бьют не-рекуррентные версии с тем же рецептом.
- **Множитель**: качество при том же числе параметров (3× эффективная глубина), без роста памяти; инференс ×3 compute на токен.
- **Гейт ≤2 GPU-ч**: наш post-SFT 650M → loop middle layers (3 pass) → SFT 2000–3000 шагов (не 1000/lr 1e-5, как в нашем UpLoop-скрине — там гейты не сдвинулись) → замер BPB/задач на R=1 vs R=3. Если + — OPD стадия.
- **Почему лучше прошлого**: наш UpLoop NO GO был 1000 шагов lr 1e-5 без SFT/OPD; ReDAPT показывает, что SFT нужен именно чтобы научить модель пользоваться рекуррентностью, затем OPD.

### 2. KV-Kashin: Codebook-Free Two-Bit KV-Cache Compression — arXiv:2612.44913 (28 дек 2026)
- **Механизм**: 2-битный key-квантизатор без lookup-таблиц: 2 знаковые вектора + packed scalar gains в фиксированных random-DCT базисах (2.125 бит/элемент при d=128); query-weighted sign-refinement энкодер + closed-form обновление per-head transform по attention-weighted ошибке. SGLang на 1×H200: KV capacity ×6.9 vs BF16, throughput ×1.3, decode ×1.35–2.26; лучший 32K WikiText-2 PPL среди 2-битных, лидирует RULER-13 на 7+ пп.
- **Множитель**: KV ×6.9 (против нашего iso3 ×4.92) без потери качества; decode без lookup.
- **Гейт ≤2 GPU-ч**: наш eval-contract BPB при 8k/32k с 2-бит KV vs iso3 (Δ ≤ +0.002), память KV ×6.9, decode tok/s не хуже.
- **Почему лучше**: iso3 (3-бит, ×4.9) уже в проде; Kashin даёт 2 бита с DCT-базисом и sign-refinement — следующий шаг к 1M контексту (1M KV ~0.37 ГБ).

### 3. SparseOPD: Learn from Your Better Self — On-Policy Recovery for Sparse Language Models — arXiv:2612.45180 (28 дек 2026)
- **Механизм**: разреженное внимание даёт sparse reasoning drift; on-policy distillation использует dense-исполнение исходного чекпойнта как privileged teacher для next-token распределений на траекториях sparse-студента; LowP-40 — супервизия только 40% наименее вероятных токенов. Qwen3-4B/14B, Ministral-3-14B: восстанавливает/превышает dense accuracy на AIME 2026, ×1.73 request speedup.
- **Множитель**: восстановление качества после перехода dense→sparse (наш GQA→MSA2 дрейф) за small SFT.
- **Гейт ≤2 GPU-ч**: 650M dense-attention → MSA2 (sparse) → sparse-OPD (dense teacher = GQA-версия) vs обычный SFT; BPB/задачи, Δ ≤ −0.01.
- **Почему лучше**: у нас при GQA→MSA2 качество нейтрально, но retrieval/NIAH не проверен; SparseOPD даёт рецепт против drift при разреживании.

### 4. SpliceServe: Making Position-Independent KV Caching Pay Off — arXiv:2612.45125 (28 дек 2026)
- **Механизм**: position-independent KV cache (PIC) — переиспользование KV документа в любой позиции (не только префикс), с «ремонтом» нескольких токенов; делит ремонт на layer-groups, перемешанные с decode-шагами; host-memory KV shared по репликам; контроллер выбирает PIC vs prefix cache по цене.
- **Множитель**: prefix-cache hit → PIC hit для RAG/агентов с переставляемыми документами; +prefill savings.
- **Гейт ≤2 GPU-ч**: на нашем RadixPrefixCache — PIC-расширение: документ в другой позиции; замер hit-rate и качества (argmax parity) на синтетике с перестановкой 2–4 документов.
- **Почему лучше**: наш prefix cache ловит только общий префикс; агентские документы переставляются.

### Отсеяно
- Obscura (2612.44469) — cross-server эксперты на 64 GPU, не для одной карты.
- LEND (2612.45079) — speculative decoding для 1M контекста (draft читает KV target через frozen heads) — watch (у нас draft 1 токен/forward из-за KDA).
- Остальное (ReDAPT-абляции, Shortcut Learning 2612.44395) — фон.

## 2026-12-29 late — скан 2026-12-29..31: пусто
- `cat:cs.LG` / `cat:cs.CL` за 29–31 дек → 0 записей (новые листинги не появились). Кандидаты от 28 дек — в разделе выше (ReDAPT, KV-Kashin, SparseOPD, SpliceServe).

## 2026-12-30 — скан 2026-12-29 (cs.LG 168, cs.CL 84): 4 кандидата

### 1. TetraBack: Identifying and Correcting Optimization Bias in Microscaled 4-bit Training — arXiv:2612.45839 (29 дек 2026)
- **Механизм**: в W4A4 QAT (MXFP4) активационная квантизация через conventional STE **игнорирует градиент от per-group scale** → биасит градиенты, идущие в предшествующий RMSNorm; наблюдается устойчивый рост амплитуд активаций и весов Pre-FFN RMSNorm (этого нет без квантизации активаций). TetraBack восстанавливает этот градиентный вклад **без изменения forward**; на 3B–94B MoE улучшает качество и сокращает loss gap.
- **Множитель**: качество при том же 4-битном forward (наш nvfp4 — per-16 E4M3 scale + STE!).
- **Гейт ≤2 GPU-ч**: наш 650M nvfp4 (per-16 E4M3) с TetraBack-градиентом scale (dscale через сумму по блокам) vs текущий STE — 200-шаговый heldout BPB (Δ ≤ −0.005) + мониторинг роста RMSNorm-весов/амплитуд активаций.
- **Почему лучше**: наш nvfp4-форвард уже 4-бит; фикс бэкварда бесплатен по forward и прямо лечит «рост Pre-FFN RMSNorm» — кандидат на бесплатный BPB.

### 2. ZeroLattice: Running a 95B Language Model at 2M Context on a Single 32 GB RTX 5090 — arXiv:2612.47041 (29 дек 2026)
- **Механизм**: C++20/CUDA движок; 95.2B Mistral 5 Nano (58 ГБ в 4-бит) целиком в 32 ГБ без host-offload: mixed-precision compression, two-stream execution, fast vocabulary screening, **2-битное sparse KV-сжатие с hugepage + NVMe tiers**, compressed speculative drafter с exact recurrent rollback. 320–333 tok/s decode, 10k tok/s prefill, 1 830 tok/s bit-exact code edits, **2M-token resident context на одной карте**; находит, что 87.7% байт/токен — non-MoE.
- **Множитель**: 2M контекст на одной карте; 2-бит sparse KV + NVMe tier.
- **Гейт ≤2 GPU-ч**: наш 650M на 1M: KV iso3 в RAM/NVMe tier (2.1 ГБ → 0.37 ГБ при 2-бит) + sparse KV; замер decode tok/s и памяти; или 2-бит KV-Kashin (2612.44913) + NVMe tier.
- **Почему лучше**: подтверждает наш путь (state-passing+MSA2+iso3) и даёт рецепт «2-бит sparse KV + NVMe» для 2M.

### 3. Toner: Improving Muon and AdamW with Input Geometry — arXiv:2612.47176 (29 дек 2026)
- **Механизм**: layer inputs анизотропны; Toner — лёгкое прекондиционирование: running input second moment → обновления в преобразованных координатах (инверсные степени second moment до/после ортогонализации для Muon; для AdamW равные экспоненты) + weight decay, сформированный outer-фактором. MuonT до 1.2B, AdamT до 520M — match/improve.
- **Множитель**: качество optimizer'а без доп. стоимости.
- **Гейт ≤2 GPU-ч**: наш AdamW8Bit/Toner (AdamT) на 650M 200 шагов BPB (Δ ≤ −0.005).
- **Почему лучше**: Muon у нас FAIL (+0.168), но AdamT — расширение именно нашего AdamW.

### 4. LeapStep / ROLM (looped inference) — 2612.45988, 2612.46794
- LeapStep: предсказание остаточного смещения по раннему residual → пропуск лупов (Huginn 3.5B).
- ROLM: Read Once, Loop Many — KV-чтение один раз на много лупов (chunks как эксперты MoE; 3/32 лупов — все эксперты, остальные — 1 выбранный), ×3.3 decode на Huginn, ×1.7 на Dory2.0-4B@128K, без обучения. Релевантно, если лупы пойдут в прод (ReDAPT-путь).

## 2026-12-31 — скан 30–31 дек: пусто
- `cat:cs.LG` / `cat:cs.CL` за 30–31 дек → 0 записей. Последние разобранные — 29 дек (TetraBack, ZeroLattice, Toner, LeapStep/ROLM).

## 2026-12-31 — скан 2026-12-30 (cs.LG 193, cs.CL 118): 4 кандидата

### 1. When a Load-Balancing Loss Rewards Dead Experts — arXiv:2612.49105 (30 дек 2026)
- **Механизм**: для top-1 MoE Switch-aux $L_{sw}=N\sum f_iP_i$ минимум НЕ при равномерной маршрутизации: точная нижняя грань $N/\lfloor(N+1)^2/4\rfloor \approx 4/N$, достигается маршрутизацией на ~половину экспертов (остальные мёртвые); при этом routing probabilities распределены равномерно по назначенному и всем мёртвым экспертам. Для top-k бывают случаи, когда loss падает без изменения назначений.
- **Множитель**: прямо объясняет наши dead experts и «aux loss обманывает»; policy для контроллера/выбора loss.
- **Гейт ≤2 GPU-ч**: 191M e64_l192 4000 шагов: наш sign-controller vs Switch-aux (разные N-эквиваленты) — dead_frac, load ratio, BPB; проверка на нашем распределении (у нас aux-free bias).
- **Почему лучше**: у нас dead experts — известная проблема (dead 1–6/128 на 650M); понимание геометрии даёт, что aux может «любить» мёртвых.

### 2. Reprise: Adapting Post-Trained Reasoning Language Models for Looping — arXiv:2612.48999 (30 дек 2026)
- **Механизм**: конвертация post-trained (reasoning) LM в looped: (1) **Loop Residual Injection** — архитектурный механизм для лупов внутри существующей модели, (2) **Initial-policy Distillation** — дистилляция на собственных траекториях; первая работа, где looped post-trained модель превосходит исходную на reasoning.
- **Множитель**: качество при том же числе параметров (более глубокая эффективная модель).
- **Гейт ≤2 GPU-ч**: наш 650M v6 → Loop Residual Injection + дистилляция 1000–2000 шагов vs UpLoop-провал (там SFT не было); замер BPB/задач R=1 vs R=3.
- **Почему лучше**: наш UpLoop NO GO был 1000 шагов lr 1e-5 без SFT/дистилляции; Reprise + ReDAPT (2612.44397) оба говорят: post-train адаптация лупов работает только с правильной тренировкой.

### 3. MambaMolt: Low-Rank Recurrent State Truncation with Iterative SVD Update — arXiv:2612.48579 (30 дек 2026)
- **Механизм**: рекуррентные state'ы (Gated DeltaNet/Mamba-гибриды) доминируют память при большом батче; энергия state'а в нескольких сингулярных направлениях, которые эволюционируют при декодировании. MambaMolt обновляет low-rank факторы инкрементальным SVD (скалярный распад + rank-one write, без dense reconstruction), Readout-Weighted Truncation (важность будущего readout) + Head-Wise Rank Calibration; mean rank 4–8; readout-first kernel fusion.
- **Множитель**: память рекуррентного state ↓ в разы (наш KDA state 1.55 MiB O(1), но при batch × seq — растёт), decode быстрее.
- **Гейт ≤2 GPU-ч**: наш KDA state (20 голов × 64×64) при decode B=32/128 — сжать low-rank (rank 4–8), замер decode tok/s × batch и BPB/parity на 2048.
- **Почему лучше**: у нас 10 KDA-слоёв; state per request = 1.55 MiB, при batch 64 = 100 MiB — прямой кандидат на сжатие после iso3 KV.

### 4. Foresighter: Thinking Beyond the Next Token — arXiv:2612.47510 (30 дек 2026)
- **Механизм**: «look one token further ahead»: soft draft следующего токена → второй проход через тот же backbone, обусловленный драфтом, предсказывает, что последует; рефайнер использует прогноз дважды (выбор токена и предсказание следующего); foresight-проход переиспользует prefix KV, временный KV отбрасывает. Qwen3.5-2B SFT: +0.97 пп к SFT, +1.48 к looping-with-shared.
- **Множитель**: качество + MTP-подобный сигнал без отдельной головы (2-й проход тем же backbone).
- **Гейт ≤2 GPU-ч**: наш 650M SFT/продолжение 1000 шагов с foresight-проходом vs обычный; BPB/задачи, ms/шаг.
- **Почему лучше**: связано с «MTP»-идеей (предсказание следующего-следующего токена); проще, чем отдельная MTP-голова.

### Отсеяно/заметки
- FaP — Three Bits Are Enough: training-free transform coding KV (PC-базисы per layer, 0–8 bits per coef) — альтернатива iso3 (у нас 3-bit Lloyd-Max ×4.9); гейт: BPB 8k/32k vs iso3.
- EchoQuant (2612.48228): low-bit reuse between loops for looped models — только если лупы пойдут.
- WaveFit (2612.48034): INT4 decode attention kernel, 2.87× kernel speedup over FOSCAR on mixed-length batches — kernel-level, для длинного контекста.
- Binary Attention (2612.48556): binary-search attention — ранняя стадия.

## 2026-12-31 late — скан 2026-12-31..2027-01-02: пусто
- `cat:cs.LG`, `cat:cs.CL`, `all:LLM` за 31 дек – 2 янв → 0 записей (arXiv не публикует на праздниках). Последние разобранные — 29–30 дек (TetraBack, ZeroLattice, Toner, LeapStep/ROLM, Switch aux loss, Reprise, MambaMolt, Foresighter).

## 2027-01-01 — скан 2026-12-31 (cs.LG 211, cs.CL 100): 4 кандидата

### 1. Spark-Regroup: From Adjacency to Similarity — mitigating periodic weak spots in compressed sparse attention indexers — arXiv:2612.50290 (31 дек 2026)
- **Механизм**: компрессия соседних ключей в один index-key даёт периодические слабые места: качество зависит от того, где внутри чанка лежит критичная информация (промахи у конца чанка). Причина — signal dilution (двусторонние границы для within-group logit variance). Spark-Regroup группирует ключи по query-aware сходству (nested temporal + feature-space bisections в полностью видимых query-key прямоугольниках), группы могут пересекать границы чанков. Qwen3.6-35B-A3B, NIAH 256K.
- **Множитель**: качество sparse-attention/indexer на длинном контексте без обучения; прямо про наш MSA2-lite softmax-pool ключей (сейчас позиционное 4× пулирование).
- **Гейт ≤2 GPU-ч**: 191M MSA2-lite: позиционный pool (текущий) vs similarity-regroup pool; замер BPB на 8192 и NIAH-успех на 32k.
- **Почему лучше**: наш MSA2-lite пулирует позиционно (4×); это ровно тот источник периодических промахов, что описан в статье.

### 2. HyBridge: Share the Cache, Rewrite the State — Early-Exit Prefill for Hybrid Linear-Attention LLMs — arXiv:2612.50393 (31 дек 2026)
- **Механизм**: в гибридах (linear attention + full attention) prefill прогоняет все токены через все слои. Cross-layer cache sharing для early-exit prefill: full-attention слои делят KV-кэш (билинейный readout absorbs KV-разницу), а linear-attention слои независимо переписывают своё состояние (lossy compression — делиться нельзя). SGLang: 1.95× prefill на 1M контексте, 1.83× online throughput, 1B–… модели.
- **Множитель**: prefill ×1.8–2 на длинном контексте.
- **Гейт ≤2 GPU-ч**: наш 650M (10 KDA + 5 MSA2), prefill 8192/32k: разделить KV верхних MSA2-слоёв и ранний выход prefill; сравнить ms и BPB/argmax-паритет.
- **Почему лучше**: наш префикс-кэш и state-passing уже считают prefill узким местом; 10 KDA слоёв — линейное внимание (их состояние не шарится), 5 MSA2 — full-attention-подобные (KV шарится).

### 3. FactorGrad: Two Vectors per Token: Exact Gradient Accumulation for Mixture-of-Experts — arXiv:2612.50278 (31 дек 2026)
- **Механизм**: MoE хранит градиенты для всех экспертов, хотя токен идёт в немногие. В SwiGLU выбранные эксперты делят вход токена и получают масштабированные копии одного выходного градиента. FactorGrad хранит эти два вектора на токен на слой + routing choices/weights и восстанавливает градиенты послойно; lower bound доказывает минимальность. Вариант для точного клиппинга: до 6.8× меньше инкрементальной GPU-памяти на dense accumulation. Fine-tune Qwen3-30B на одной GPU (4 микро-батча по 512 токенов), 2.45× к two-slot pinned CPU offloading.
- **Множитель**: память градиентов MoE ↓ (~6.8×), возможность microbatch-бэка.
- **Гейт ≤2 GPU-ч**: наш 650M MoE-Latent: замерить пик памяти градиентов экспертов при micro-batch 2–4 с FactorGrad vs текущий direct-grad; паритет градиентов (rel ≤1e-6) и ms.
- **Почему лучше**: для 2B E216 пик памяти — главный блокер (13.12 ГиБ при pack_docs=2); exact без аппроксимации.

### 4. BPEByte: Reusing BPE Vocabulary Priors for Robust Patching in Hierarchical Byte-Level LM — arXiv:2612.49633 (31 дек 2026)
- **Механизм**: byte-level LM без токенизаторной зависимости; парсер границ патчей OnlineBPE ходит по byte-trie из BPE-словаря и принимает границы каузально за O(1) CPU на байт; BPE-словарь — только статистический prior границ, без нейросети на forward. 1B-масштаб: наименьшая деградация под byte-level перturbations.
- **Множитель**: робастность byte-модели (наш wt-byte byte_patch использует learned/эвристические границы).
- **Гейт ≤2 GPU-ч**: наш byte_patch (191M): заменить boundary parser на OnlineBPE, BPB/робастность vs current.
- **Почему лучше**: сейчас byte_patch границы — learned (нужен forward) или эвристика; BPEByte O(1) без обучения.

### Отмечено (watch)
- LoFaR (2612.50938): low-frequency far-field RoPE — выкинуть высоко/среднечастотные полосы для дальних токенов, training-free расширение контекста; гейт: BPB на 8k/32k с LoFaR vs текущий RoPE.
- Sapience (2612.51130): внешний versioned store фактов (гиппокамп) — 700 токенов из стора вместо 959K окна, 3-hop 34.4%→66.7%; направление за рамками 2 GPU-ч.

## 2027-01-01 late — скан 2027-01-01..02: пусто
- `cat:cs.LG`, `cat:cs.CL` за 1–2 янв → 0 записей. Последние разобранные — 31 дек (Spark-Regroup, HyBridge, FactorGrad, BPEByte).

## 2027-01-02 — скан 2027-01-02: пусто
- `cat:cs.LG`, `cat:cs.CL` за 2 янв → 0 записей. Последние разобранные — 31 дек.
