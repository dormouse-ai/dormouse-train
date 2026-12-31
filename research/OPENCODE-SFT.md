# OPENCODE-SFT — Track A (agentic trace distillation)

Дата: 2026-12-22. Источник: `/home/sehaxe/.local/share/opencode/opencode.db` (5,520,609,280 B), только чтение `mode=ro`, `PRAGMA temp_store=MEMORY`, база не копировалась. GPU и git не трогались. Скрипт: `train/tools/distill_opencode.py`.

## Выход

`train/data-opencode-sft/` — primary variant **v0 strict** (`finish=stop`, 0 error-status tool calls):

| файл | bytes | tokens | documents | sessions | supervised | sha256 |
|---|---:|---:|---:|---:|---:|---|
| `train.bin` | 103,588,356 | 51,794,178 | 31,286 | 1,695 | 19,724,506 (38.08%) | `30ded3f7946a3e94a39a32b6fdd5a8dadff3461ea64b89ec118c6ac63b9d4632` |
| `heldout.bin` | 2,846,622 | 1,423,311 | 864 | 76 | 519,549 (36.50%) | `28ac9e995f311fc993904f5c81cf436ab08c976d8d0374393e0f9ba1afe68957` |
| `manifest.json` | 9,851 | — | — | — | — | — |

Всего 53,217,489 токенов, 106.4 MB бинов (≤150 MB). `uint16`, tokenizer `tokenizer32k_special.json` (`sha256 0eaa43c92f155dde98041a768be28beab0c689e8509f5886e78293e295c9ba77`), `render_chat`, `assistant_mask` (`bytes_per_token` 2.872 train / 3.366 heldout). `SFTBin.from_tokenizer` загрузил оба файла; маска и supervised совпали с manifest.

Попытка v1 (`<=2` error-status tool calls) посчитана, но **не записана**: 100,074,018 train + 2,198,313 heldout = 102,272,331 токенов (204.5 MB бинов) не влезает в лимит 150 MB; counts и sha256 потоков лежат в `manifest.json` (`variants.v1_le2`).

Формат: `render_chat`; user prompt; assistant = `[<|think|>reasoning<|/think|>]text[\n<tool_call>{"name":...,"arguments":...}</tool_call>]`; результат tool — user turn `Tool result (exit N):\n<output>` (протокол `tools/agentic/protocol.py`). System-turn не синтезировался (в источнике его нет). Tool args приведены к схеме 650M (`path/filePath` → `filePath`, `startLine/endLine` → `offset/limit`); multi-edit edit сведён к первой паре `oldString/newString`.

## Фильтры и что выкинуто

- Просмотрено 5081 сессий (`session_v2`; живая БД меняется, в плане было 5078). Хранилище частей: inline `data.content` 229,086; `session_part` 106,599; пустых 1,115.
- До privacy: 3,826 сессий (v0-candidates 2,314, v1-only 1,512). Дропы: `final_not_stop_text` 316, `lt2_supported_calls` 343, `errors_gt2` 496, `no_assistant` 90, `no_messages` 10. Правило успеха — proxy: финальный `finish=stop`, непустой финальный текст, ≥2 поддержанных вызова; «error» = `status=error`, ненулевые exit shell (7,123) не считались ошибкой (shell exit 1 — обычное восстановление).
- Поддержано 212,731 вызов (`shell/read/write/edit/glob/grep`); `bash` (старый алиас), `bash_*`, `ctx_*`, `aft_*`, `subagent`, `webfetch/websearch`, `execute` и прочие выброшены. `call_drops`: `bad_args:edit` 1,375 (`appendContent`, `content+symbol` и пр.), `bad_args:write` 118, `read` 27, `shell` 43, прочие 7.
- Privacy drops (805 сессий): `password_word` 287, `secret_assign` (`API_KEY=`, `PASSWORD=`…) 159, `sensitive_path` (args читают `auth.json`, `opencode.db`, `.ssh`, key stores, `.env`) 118, `card` Luhn 135, `env_file` 39, `subagent_duplicate` 47, `url_credentials` 16, `sk_token` 2, `ghp_token` 2. После privacy осталось 3,021.
- Редакции: emails → `<email>` (2,122 замены в кандидатах; в финальных bins 654 placeholder в train, 12 в heldout), пути `/home/sehaxe/...` и каталог сессии → относительные/`.` (251,630 замен), username → `user` (11,853), hostname → `host` (63).
- Кэпы: reasoning 4,000 tok (обрезано 3,921 turn из 17,471 проверенных), text 2,000 tok (423 из 2,498), tool output 4,000 chars; `metadata.truncated` помечен суффиксом `[output truncated]` (4,158 вызовов, 1,328 сессий). Документы резались по границам turn на unit ≤2,048 tok.
- Дропы внутри вариантов (v0): `oversize_unit` 17,465 (суммарно 66,668,825 потенциальных токенов, из них 17,080 — unit с tool result), `drop_near_dup` 1,837, `drop_exact_dup` 10, `drop_no_chunks` 11. Итог 1,771 сессия / 32,150 документов. Для v1: oversize 31,444 (120,474,021 tok), near_dup 4,190, exact 18, dup_user_prompt 1, no_chunks 15; 3,005 сессий / 61,822 документов.
- Dedup: sha256 нормализованного `render_chat` + MinHash (5-gram, 24 хеша, 4×6 bands, agreement ≥0.70) + sha256 первого user prompt + проверка subagent prompt против prompt'ов предков (включая `subagent/task` input). Eval-пересечение проверялось по нормализованным хэшам и 100-char префиксам AIME 2024/2025 и agentic-special heldout — совпадений 0.
- Split: group = `project_id + NUL + root-directory` (дочерние наследуют root), группы упорядочены sha256, heldout = hash-prefix, ближайший к 10% токенов. Вышло 4 heldout-группы (11 train), но из-за крупности следующей группы это только 1.42M токенов = 2.68% (76 сессий, 864 документа).

## Проверки

- `sha256` бинов совпали с manifest; размеры кратны 2; max token id 32772 ≤ vocab; `assistant_mask` пересчитан из бинов: supervised train 19,724,506, heldout 519,549 — совпало.
- Декодированный полный текст обоих бинов: вхождений `/home/sehaxe` 0, `sehaxe` 0, hostname 0, email-regex 0 (после фикса `\n@app`-ложняков), `password` 0, `sk-`/`ghp_`/PRIVATE KEY/URL credentials 0.
- Additive encode check (`sum turn ids == encode_chat(text)`) прошёл для 20/20 документов в каждом варианте.
- `SFTBin.from_tokenizer`: train 51,794,178 tok / 45,485 assistant turns; heldout 1,423,311 tok / 1,176 turns.

## Риски

1. **Proxy-успех, не verifier**: `finish=stop` и 0 `status=error` не гарантируют корректную задачу; nonzero exit shell не отсеивались; v1 (с восстановленными ошибками) не записан из-за диска.
2. **Потеря длинных turn'ов**: 17,465 unit'ов v0 (66.7M токенов) выкинуты из-за `unit > 2048 tok` (длинный reasoning упирается в кэп 4k, крупные write/edit args и tool results). Это смещает данные к коротким шагам и иногда разрывает цепочку assistant→result. Улучшение: seq_len/doc cap 4096 или подрезать reasoning под бюджет turn и резать большие tool args.
3. **Остаточная приватность**: фильтр эвристический; дроп по слову `password`/`.env` консервативен, но возможны пропущенные форматы секретов/токенов, внутренние IP/URL/имена и PII в коде/логах. Ручная проверка 50 случайных документов (требование плана) **не выполнена** — сделать до обучения. В тексте остаются literal-плейсхолдеры `<email>`.
4. **Несовершенства реконструкции**: `bash`-алиас отброшен; multi-edit сведён к первой правке; unsupported-сообщения удалялись целиком; tool outputs обрезаны до 4k chars, `[output truncated]` — синтетический маркер, которого live-harness не шлёт; файлы только `manifest.json` (sidecar `train.bin.json` не создавался — `SFTBin` грузит и так).
5. **Split**: heldout мал (76 сессий, 4 группы, 2.7% токенов) и не изолирован по времени; распределение heldout-директорий (Downloads/bsuir-platform/bulbaos) может отличаться от train. Дочерние сессии наследуют группу корня.
6. **Дедуп приближённый**: MinHash по подписям, subagent-дубли по хэшу prompt'а; семантические дубли и перефразировки могли остаться. Живая БД (WAL) меняется между запусками — воспроизводимость счётчиков ±единицы.

Обучение не запускалось; датасет — только данные.
