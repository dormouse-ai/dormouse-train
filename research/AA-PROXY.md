# AA-PROXY: локальный прокси Artificial Analysis Intelligence Index v5.1

Дата: 2026-12-21. Задача: собрать публичные бенчмарки, максимально близкие к AA v5.1 (18.12.2026), и раннер к ним. GPU не использовался, модели не запускались, коммитов нет.

Источник методологии: https://artificialanalysis.ai/methodology/intelligence-benchmarking (v5.1, декабрь 2026), артикул https://artificialanalysis.ai/articles/artificial-analysis-intelligence-index-v5-1. Скоры из брифа (не перепроверялись): Claude Fable 5.2 (max) 61.6, GPT-6.3 Astra (max) 61.5, Gemini 4 Neon 59.1, Kimi K3.1 Pro 43.1, DeepSeek V4.1 Flash 38.

## 1. AA v5.1: 9 оценок, 4 категории по 25%

| Категория | Оценка | Вес |
|---|---|---:|
| Knowledge Work | AA-Briefcase v1.1 | 15% |
| Knowledge Work | AutomationBench-AA v1.5 | 5% |
| Knowledge Work | GDP.pdf v1.1 | 5% |
| Coding | FrontierCode-AA 2.0 | 15% |
| Coding | Terminal-Bench 4.1 | 10% |
| Science | Terminal-Bench-Science 0.1 | 15% |
| Science | FrontierPhysics | 10% |
| General | AA-Omniscience v1.1: accuracy | 10% |
| General | AA-Omniscience v1.1: non-hallucination | 5% |
| General | HLE-Diamond | 10% |

Около 60% набора приватные. Точные частные сплиты и промпты судей не публикуются.

## 2. Публичность по каждому бенчмарку (проверено 2026-12-21)

| Оценка AA | Публичный статус | Источник (URL) | Размер | Лицензия | Вердикт |
|---|---|---|---|---|---|
| AA-Briefcase v1.1 (15%) | приватный полный (4 сценария, 91 задача); публичен `AA-Briefcase-Lite` (1 неделя 5-го сценария, 4 задачи, 63 check) | https://huggingface.co/datasets/ArtificialAnalysis/AA-Briefcase-Lite | 104.4 МБ (198 файлов) | Apache-2.0 | public sample; полный private |
| AutomationBench-AA v1.5 (5%) | приватный 100-задачный held-out сплит AA; публичен upstream Zapier | https://github.com/zapier/AutomationBench | 10.9 МБ | MIT | public upstream; AA split private |
| GDP.pdf v1.1 (5%) | полные 100 задач не публичны; публичны harness + 2 sample-задачи на GitHub; HF `surgeai/GDP.pdf-v1.1` отдал 401 | https://github.com/surge-ai/gdp-pdf | 8.4 МБ (репо) | Apache-2.0 | sample (2 задачи); full private/gated |
| FrontierCode-AA 2.0 (15%) | публичного датасета нет; 132 задачи у Cognition | https://cognition.com/blog/frontier-code-2.0 | n/a | n/a | private → proxy LiveCodeBench/Terminal-Bench |
| Terminal-Bench 4.1 (10%) | публичен полностью, 66 задач | https://github.com/harbor-framework/terminal-bench (tag v4.1.0) | 595 МБ checkout (tarball 488 МБ) | Apache-2.0 | public, скачан |
| Terminal-Bench-Science 0.1 (15%) | публичен, 70 задач | https://github.com/harbor-framework/terminal-bench-science (tag v0.1.0) | полный blobs 1143.9 МБ; репо 1.7 ГБ | Apache-2.0 | public; скачаны только метаданные (бюджет) |
| FrontierPhysics (10%) | у AA 54 приватные задачи (9 доменов, arXiv 2611.06910); публичный репо содержит 2 задачи | https://github.com/wenjun-ke/FrontierPhysics | 3.8 МБ | Apache-2.0 | public subset (2 задачи) |
| AA-Omniscience v1.1 (10%+5%) | публичны 300 из 3000 (10% стратифицированная выборка); 2700 private | https://huggingface.co/datasets/ArtificialAnalysis/AA-Omniscience-Public-v1.1 | 0.08 МБ CSV | Apache-2.0 | public subset; скачан |
| HLE-Diamond (10%) | official `cais/hle-diamond` gated=auto (1000 Q, 224.2 МБ, MIT), HTTP 401 без токена; `cais/hle` gated=auto (274.3 МБ, MIT) | https://huggingface.co/datasets/cais/hle-diamond | 224.2 МБ | MIT | gated 401 → proxy HLE text-only |
| классика: GPQA Diamond | official `Idavidrein/gpqa` gated=auto, 401; зеркало `fingertap/GPQA-Diamond` открыто | https://huggingface.co/datasets/fingertap/GPQA-Diamond | 0.07 МБ (198 Q) | у зеркала нет метаданных; оригинал cc-by-4.0 | public mirror; скачан |
| классика: AIME 2024/2025 | публичны | https://huggingface.co/datasets/Maxwell-Jia/AIME_2024 ; https://huggingface.co/datasets/opencompass/AIME2025 | 0.05 МБ (30+30) | MIT | public; скачан |
| классика: LiveCodeBench | публичен `code_generation_lite`, но все релизы 4486.8 МБ; скачан только `test6.jsonl` (release_v6) | https://huggingface.co/datasets/livecodebench/code_generation_lite | 134.3 МБ (175 задач) | CC (HF card); GitHub MIT | public subset (бюджет) |
| классика: SciCode | публичен | https://huggingface.co/datasets/SciCode1/SciCode | 1.2 МБ (65 test + 15 dev) | Apache-2.0 | public; скачан |
| классика: IFBench | публичны датасет и официальный verifier | https://huggingface.co/datasets/allenai/IFBench_test ; https://github.com/allenai/IFBench | 0.1 МБ датасет + 6.3 МБ репо | код Apache-2.0, данные ODC-BY-1.0 | public; скачан |
| классика: AA-LCR v1.1 | публичен, удалён из индекса в v5.0 | https://huggingface.co/datasets/ArtificialAnalysis/AA-LCR | 4.2 МБ (100 Q + zip) | Apache-2.0 | public; скачан |

Примечание: GPQA, AIME, LiveCodeBench, SciCode, IFBench, AA-LCR не дают очков в AA v5.1 (legacy/standalone/removed). Они полезны как дешёвые текстовые прокси.

## 3. Что скачано

Корень: `/home/sehaxe/dormouse2/train/data-aa-proxy/`. Итого `du -sb`: **955,390,171 байт (911.1 MiB)**, бюджет 2 ГБ соблюдён (47.8% от 2 ГБ decimal). Свободно на `/home`: 5.8 ГБ после скачивания. Полный манифест с размерами, URL, лицензиями и sha256: `data-aa-proxy/MANIFEST.json`.

| Локальный путь | Размер | Содержимое |
|---|---:|---|
| `terminal-bench-4.1/` | 595.2 МБ | 66 задач v4.1.0 (env/tests/solutions) |
| `livecodebench/test6.jsonl` | 134.3 МБ | 175 задач release_v6 с тестами |
| `aa-briefcase-lite/` | 104.4 МБ | public Lite: tasks, source_files, grader, submissions |
| `hle-text-only/hle_text_only.parquet` | 78.1 МБ | 2370 HLE text-only с ответами (1810 exactMatch, 560 MCQ) |
| `automationbench/` | 10.9 МБ | upstream Zapier repo |
| `gdp-pdf/` | 8.4 МБ | harness + 2 sample Harbor-задачи |
| `ifbench/` | 6.6 МБ | `IFBench_test.parquet` + repo verifier |
| `aa-lcr/` | 4.2 МБ | 100 вопросов CSV + `AA-LCR_extracted-text.zip` |
| `frontierphysics/` | 3.4 МБ | 2 публичные задачи BenchFlow |
| `hle-public/hle_public_2500.csv` | 2.1 МБ | 2500 публичных промптов HLE без ответов |
| `gdpval/gdpval_train.parquet` | 1.9 МБ | 220 промптов/рубрик GDPval (это не GDP.pdf; медиа 2 ГБ не качались) |
| `terminal-bench-science-0.1/` | 1.3 МБ | 70 task.toml + 70 instruction.md + README (полные env не влезли) |
| `scicode/` | 1.2 МБ | 65 test + 15 dev задач |
| `aa-omniscience-v1.1/` | 0.09 МБ | 300 вопросов public v1.1 |
| `gpqa-diamond/` | 0.07 МБ | 198 вопросов + буквы ответов |
| `aime/` | 0.05 МБ | 60 задач (2024+2025) |
| `normalized/` | 6 JSONL | gpqa 198, aime 60, hle 2370, omniscience 300, lcr 100, ifbench 300 |

`normalized/*.jsonl` собраны скриптом `tools/aa_proxy_prepare.py` (запускать `train/.venv/bin/python tools/aa_proxy_prepare.py`, нужны pandas+pyarrow). Раннер читает только stdlib JSONL.

Приватно и не скачано: полный AA-Briefcase, AutomationBench-AA 100 задач, GDP.pdf 100 задач, FrontierCode-AA 2.0, HLE-Diamond, 54 задачи FrontierPhysics, 2700 задач AA-Omniscience, полные env Terminal-Bench-Science, полные релизы LiveCodeBench v1-v5.

## 4. Раннер `tools/aa_proxy.py`

OpenAI-compatible `/chat/completions`, только stdlib. Запуск из `train/`:

```bash
# список и план агентных путей
python3 tools/aa_proxy.py --list
python3 tools/aa_proxy.py --agentic-plan

# чат-бенчмарки, выборка N с фиксированным seed
python3 tools/aa_proxy.py \
  --base-url http://127.0.0.1:8000/v1 --model local-model --api-key "$KEY" \
  --timeout 180 --max-tokens 2048 --max-input-tokens 120000 \
  --bench gpqa,aime,hle,omniscience --n 50 --seed 0 \
  --out runs/aa_proxy_local.json

# AA-LCR (контекст ~100k токенов; лимит входа задаётся --max-input-tokens)
python3 tools/aa_proxy.py --base-url ... --model ... --bench lcr --n 10 --max-input-tokens 128000

# IFBench (нужны зависимости verifier: absl-py langdetect nltk immutabledict spacy emoji syllapy;
# без них бенчмарк честно помечается SKIPPED)
python3 tools/aa_proxy.py --base-url ... --model ... --bench ifbench --n 20
```

Флаги: `--base-url` (env `OPENAI_BASE_URL`), `--model` (env `OPENAI_MODEL`), `--api-key` (env `OPENAI_API_KEY`), `--timeout` секунд, `--max-tokens` лимит генерации, `--max-input-tokens` лимит входа (грубая оценка chars/4; длинный промпт обрезается по центру), `--temperature`, `--retries`, `--bench` (`gpqa,aime,hle,omniscience,lcr,ifbench` или `all`), `--n` (0 = все), `--seed`, `--out` JSON.

Что считает:
- `gpqa`: извлечение буквы A-D, точное совпадение.
- `aime`: извлечение целого, точное совпадение.
- `hle`: для `multipleChoice` буква; для `exactMatch` нормализованное сравнение (lowercase, пунктуация, числа, containment). Это прокси для HLE-Diamond, а не официальный LLM-судья.
- `omniscience`: промпт из README public v1.1; эвристика: CORRECT / INCORRECT / NOT_ATTEMPTED (abstain-фразы). Считает `accuracy_pct`, `non_hallucination_pct = 1 - incorrect/total`, `aa_omniscience_index = 100*(correct-incorrect)/total`. Официальный судья GPT-5.6 Luna и класс PARTIAL_ANSWER не воспроизводятся.
- `lcr`: собирает тексты документов из zip по `document_set_id`, обрезает под лимит входа, сравнивает ответ эвристикой (containment + 80% покрытие токенов gold).
- `ifbench`: только при установленных зависимостях verifier; использует `evaluation_lib.test_instruction_following_loose` из `data-aa-proxy/ifbench/repo`.

Сводка в JSON и stdout: `macro_mean_pct` (среднее по запущенным текстовым бенчам), `public_subset_weighted_points_max25` = `omniscience_acc*0.10 + omniscience_non_halluc*0.05 + hle_proxy*0.10` (максимум 25 из 100 очков AA). Это не AA v5.1 Index: 75% веса приходится на приватные и sandbox-оценки, а грейдинг эвристический.

Смоук раннера против локального mock OpenAI-сервера (не оценка модели): `--bench gpqa,aime,hle,omniscience,ifbench --n 3` отработал, `ifbench` вернул `SKIPPED: ifbench verifier deps missing (No module named 'absl')`; `--bench lcr --n 1 --max-input-tokens 3000` отработал с обрезкой контекста. `py_compile` и unit-проверки извлечения ответов прошли.

## 5. Агентный путь для Terminal-Bench (и остальных sandbox-оценок)

`aa_proxy.py` не запускает агентные и code-execution бенчмарки: у них нет ответа из одного chat-вызова. Отдельный путь:

1. **Terminal-Bench 4.1** (`data-aa-proxy/terminal-bench-4.1/`): задачи в формате Harbor (`task.toml`, `instruction.md`, `environment/`, `tests/`, `solution/`). Нужны Docker/Modal и Harbor CLI + агент mini-swe-agent (как у AA). Схема: `harbor run -d terminal-bench/terminal-bench@4.1 --agent mini-swe-agent --model <model> ...` или локальный tasks-dir; на задачу отдельный контейнер агента и отдельный контейнер verifier; лимит 500 шагов; pass@1, среднее по 3 повторам; таймаут verifier = fail.
2. **Terminal-Bench-Science 0.1** (`terminal-bench-science-0.1/`): тот же Harbor/mini-swe-agent, лимит 1000 шагов, 3 повтора, 70 задач. Для запуска нужен sparse checkout полных `tasks/` (1143.9 МБ, не влезли в бюджет).
3. **AA-Briefcase-Lite**: Stirrup/E2B sandbox на 500 ходов, shell + finish tools, без сети, затем rubric/pairwise судьи.
4. **AutomationBench**: multi-turn REST-симулятор приложений, 50 ходов, 3 повтора, нарушение guardrail = 0.
5. **GDP.pdf sample**: Harbor/OpenHands sandbox с PDF-toolchain и rubric-судьёй.
6. **FrontierPhysics**: BenchFlow CLI + Docker, verifier + rubric.
7. **FrontierCode**: приватный, публичного прокси-датасета нет; ближайшие публичные прокси - LiveCodeBench и Terminal-Bench.
8. **LiveCodeBench / SciCode**: генерация кода через тот же endpoint, затем исполнение встроенных тестов в изолированном контейнере. В `aa_proxy.py` исполнение кода намеренно отсутствует (небезопасно запускать сгенерированный код на хосте).

## 6. Честное соответствие AA v5.1

| Компонент AA (вес) | Что есть локально | Насколько это прокси |
|---|---|---|
| AA-Briefcase 15% | Lite (1 неделя, 4 задачи) | другой, более лёгкий сценарий; не входит в лидерборд; нужен sandbox + judge |
| AutomationBench-AA 5% | upstream Zapier repo | другие задачи (не приватный 100-задачный сплит AA) |
| GDP.pdf 5% | 2 sample-задачи + harness | 2 из 100 задач, rubric-судья не запускался |
| FrontierCode-AA 2.0 15% | нет | полностью приватный; LiveCodeBench/Terminal-Bench только как грубый coding-сигнал |
| Terminal-Bench 4.1 10% | полный датасет 66 задач | совпадает датасет; нужен Harbor/mini-swe-agent (не chat) |
| Terminal-Bench-Science 15% | метаданные 70 задач | совпадает набор, но env не скачаны; нужен sandbox |
| FrontierPhysics 10% | 2 публичные задачи | у AA 54 приватные задачи; несопоставимо по объёму |
| AA-Omniscience 10%+5% | 300 public v1.1 (10% full) | репрезентативность заявлена AA (r=0.991); грейдер эвристический, не GPT-5.6 Luna |
| HLE-Diamond 10% | HLE text-only 2370 (не Diamond) | другой набор (Diamond 1000, 272 image); ответы из зеркала; грейдер без LLM-судьи |
| GPQA/AIME/LCB/SciCode/IFBench/AA-LCR | скачаны | 0 веса в v5.1; legacy/standalone сигналы |

Ограничения:
- LLM-судья AA не воспроизводится; эвристика штрафует длинные/синонимичные ответы и может завышать короткие.
- HLE text-only зеркало (MIT) и GPQA зеркало неофициальные; official gated наборы требуют HF-токен и принятия соглашения.
- `terminal-bench-4.1` включает GPU-задачи; на одной карте без sandbox их не запускать.
- `gdpval` metadata - это другой бенчмарк (OpenAI GDPval), не GDP.pdf; включён только потому, что был в списке задания.
- Никаких выводов о качестве модели не делалось: запусков на GPU/моделях не было, коммитов нет.
