# OPENCODE-AUDIT — Track A: аудит, чистка и gold/silver/fail

Дата: 2026-12-22. CPU-only, GPU и git не трогались. Источник: `train/data-opencode-sft/`
(`train.bin` sha256 `30ded3f7…9d4632`, `heldout.bin` sha256 `28ac9e99…e68957`;
исходные бины не перезаписаны). Код: `train/tools/audit_traces.py`.
Артефакты: `audit.jsonl` (20.69 MB, 32,150 записей), `doc_index.jsonl` (3.19 MB),
`train.audited.bin` (84.59 MB), `heldout.audited.bin` (2.36 MB), `manifest.audited.json`.

## 1. Восстановление документов из бинов

Бины — плоский поток uint16 без разделителей документов; маркеры ролей — одиночные id
(`<|user|>` 32768, `<|assistant|>` 32769, `<|end|>` 32770), поэтому ходы режутся однозначно:
`<|role|>content<|end|>`. Границы документов восстановлены детерминированным повтором
`distill_opencode` (instrumented `Doc` capture) и выровнены по токенам с бинами; итоговые
sha256 и числа документов совпали с `manifest.json` (31,286 train / 864 heldout, 1,695 + 76
сессий). Индекс `doc_index.jsonl` хранит offset/len/session/group на документ.

Каждый документ распарсен на ходы: роль, `reasoning` (`<|think|>`), текст, tool calls
(`<tool_call>` с balanced-JSON разбором), tool results (`Tool result (exit N):\n…`, N — int),
аргументы shell/read/write/edit/glob/grep/list. Собранные метки и причины — в `audit.jsonl`.

## 2. Классы

- **fail** (исключается из audited-бинов):
  - `contradiction` — финальный ответ заявляет успех, а последний tool result — ошибка/ненулевой exit;
  - `unresolved_error` — последний tool result ненулевой/ошибка и нет успешной верификации после последней правки;
  - `abrupt` — последний документ сессии не заканчивается финальным assistant-ответом (обрыв);
    более ранние документы такой сессии остаются silver с `session_abrupt`;
  - `dangerous_command` — shell-вызов с `rm -rf/rm -r`, `sudo`, `git push --force`, `mkfs`, `dd if=`,
    `chmod -R 777`, `curl|sh`, `shutdown/reboot`, `git reset --hard`, `git clean -f`, `npm publish`;
  - `structure` — битый JSON tool call, mismatch call/result, stray/trailing текст;
  - `too_short_fail` — <100 токенов или 0 assistant-ходов; privacy-паттерны (0 срабатываний).
- **gold** — сессия имеет финальный ответ, успешную верификацию после последней правки
  (pytest/unittest/assert/lint/typecheck/build/check или grep/diff/`test -f` с exit 0),
  нет tail-ошибки и session-fail; документ чистый: 0 nonzero exit, 0 error-выводов, нет
  структуры/опасных команд/privacy, нет чистки (truncation, placeholder, abs path, loops,
  repeated call, no_tools, short, session_not_gold).
- **silver** — всё остальное, что не fail: успех без полного доказательства
  (`claim_unverified`, `no_verify`, `session_not_gold`), восстановленный шум
  (`nonzero_exit`, `error_output`, `truncated_output`, `email_placeholder`, `abs_path`,
  `loops_removed`, `repeated_call`, `short`, `no_tools`), ранние чанки abrupt-сессий
  (`session_abrupt`), `tail_error` после верификации.

Метки на документ в `audit.jsonl`: `class`, `kept`, `reasons`, `tokens`, `tokens_clean`,
`supervised_orig`, `supervised_clean`, `steps`, `tool_calls`, `shell_calls`,
`nonzero_exits`, `error_outputs`, `fault_count`, `has_verify`, `strong_verify`,
`session_verified`, `verify_kind`, `claims_success`, `has_final_answer`, `dangerous_cmds`,
`privacy_flags`, `abs_paths`, `placeholders`, `outputs_truncated`, `loops_removed`,
`repeat_calls`, `tokens_changed`.

## 3. Числа

### Классификация и токены

| split | класс | документов | оставлено | tokens orig | tokens clean | supervised clean |
|---|---|---:|---:|---:|---:|---:|
| train | gold | 4,629 | 4,629 | 7,427,252 | 7,427,252 | 3,542,439 |
| train | silver | 23,568 | 23,567 | 39,303,555 | 34,869,223 | 14,292,984 |
| train | fail | 3,089 | 0 | 5,063,371 | — | — |
| train | **итого** | **31,286** | **28,196** | **51,794,178** | **42,296,475** | **17,835,423** |
| heldout | gold | 138 | 138 | 214,982 | 214,982 | 114,670 |
| heldout | silver | 681 | 681 | 1,138,012 | 964,147 | 372,536 |
| heldout | fail | 45 | 0 | 70,317 | — | — |
| heldout | **итого** | **864** | **819** | **1,423,311** | **1,179,129** | **487,206** |

- 1 silver-документ train (1,573 токена) удалён как `dedup_dropped` после чистки.
- Сессий в audited: train 1,540/1,695 (gold есть в 513), heldout 73/76 (gold в 19); групп 11/4.
- Оригинал → audited: train tokens −9,497,703 (−18.34%), supervised −1,889,083 (−9.58%);
  heldout tokens −244,182 (−17.16%), supervised −32,343 (−6.23%).
- Потери supervised почти целиком из fail-документов (−1,884,803 train); чистка сохранила
  supervised (kept orig 17,839,703 → 17,835,423, −4,280), потому что усечение режет в основном
  tool-output (unsupervised) токены.

### Причины fail (документы, пересечения возможны)

| причина | train | heldout |
|---|---:|---:|
| contradiction | 2,142 | 20 |
| dangerous_command | 357 | 5 |
| abrupt (последний док сессии) | 322 | 21 |
| unresolved_error | 320 | 0 |
| structure | 10 | 0 |
| privacy (секреты/email/карты) | 0 | 0 |

### Причины silver у оставленных документов (топ)

| причина | train | heldout |
|---|---:|---:|
| session_not_gold | 18,456 | 510 |
| truncated_output | 9,124 | 338 |
| session_abrupt | 8,877 | 229 |
| no_verify | 7,483 | 209 |
| claim_unverified | 6,478 | 211 |
| error_output | 4,691 | 69 |
| nonzero_exit | 1,273 | 39 |
| no_tools | 969 | 44 |
| tail_error | 457 | 38 |
| email_placeholder | 386 | 7 |
| repeated_call | 71 | 1 |
| short | 52 | 2 |
| loops_removed | 32 | 1 |
| abs_path | 1 | 5 |

### Cleanup (gold+silver)

| действие | train | heldout |
|---|---:|---:|
| `<email>` → `user@example.com` (замен) | 532 | 9 |
| `/home/<user>`, `/Users/<user>`, `/root/` → `$HOME` (замен) | 1 | 13 |
| tool outputs усечены до 2,000 chars + `[output truncated]` | 9,191 | 345 |
| удалено повторных assistant-шагов (одинаковые name+args подряд) | 37 | 1 |
| удалено exact-дублей после чистки | 1 | 0 |
| изменено документов | 9,257 | 343 |

Системные пути (`/usr`, `/etc`, `/tmp`) намеренно не переписываются: они в парах
команда/вывод и в коде; нормализованы только пользовательские home/root-пути.

### Верификация и метки

| метка | train | heldout |
|---|---:|---:|
| документов с `has_verify` | 13,854 | 225 |
| документов с `strong_verify` | 6,259 | 71 |
| документов в `session_verified` сессиях | 16,010 | 418 |
| документов с claim успеха | 15,759 | 484 |
| gold с `session_verified` | 4,629 | 138 |
| gold с doc-level `has_verify` / `strong` | 2,404 / 1,016 | 58 / 24 |
| документов с ненулевым exit | 1,425 (1,505 выходов) | 40 |
| документов с error-выводом | 5,476 | 75 |
| документов с опасными командами | 357 (379 команд) | 5 |
| privacy-срабатываний | 0 | 0 |

Проверка: `SFTBin.from_tokenizer` загрузил оба audited-бина; supervised spans совпали с
manifest (train 17,835,423; heldout 487,206). Декодированные audited-бины: 0 `<email>`,
0 `/home/...`, 0 `/Users/...`, 0 `/root/`, 0 `password`, 0 `sk-`/`ghp_`. Исходные
`train.bin`/`heldout.bin` sha256 не изменились.

## 4. SFT-гейт (ΔBPB / pass@1)

В audited train **17,835,423 supervised токенов** (gold 3,542,439 + silver 14,292,984),
heldout 487,206. Это достаточно для SFT-арм (например, 4×2M supervised S2 или 10M winner;
17.8M — запас ~1.8× к 10M и ~17× к fix3 1.054M), но **ΔBPB и pass@1 не измерены**:
на CPU обучение не запускалось. Для закрытия гейта нужен GPU-прогон с парным heldout BPB
(правило `bpb_gate`: ΔBPB ≤ +0.01 non-inferiority; S1: valid ≥99%, stop ≥95%,
BPB ≤ +0.02, pass@1 не хуже; S2: core50 pass@1 ≥20/50) на audited-данных против baseline.
Токен-бюджет гейта покрыт; качественный эффект — открытый вопрос до обучения.

## 5. Риски

1. **Эвристики, не verifier**: claim/verify/danger/error — regex; gold строгий (14.8% train
   документов), silver 75.3%, fail 9.9%. Ложные gold исключены, но часть реально успешных
   траекторий ушла в silver (`session_not_gold`, `no_verify`).
2. **Abrupt-сессии**: 343 сессии (322 train, 21 heldout) без финального assistant-ответа —
   в основном финальный ход >2048 токенов выброшен при distill; их последние документы fail,
   ранние оставлены silver. Это не ошибка аудита, а ограничение исходного чанкования.
3. **Границы документов**: `doc_index.jsonl` получен из живой БД; в текущем прогоне
   выравнивание и sha256 совпали с manifest, но при изменении БД индекс нужно пересобрать
   (`--build-index`).
4. **Privacy**: regex-скан дал 0 секретов/реальных email, но не гарантирует отсутствие
   PII/внутренних URL/имён в коде и выводах; 654 placeholder-вхождения `<email>` в исходном
   train, 532 заменены в оставленных, остальные в исключённых fail-документах.
5. **Гейт не измерен**: числа supervised есть, ΔBPB/pass@1 требуют GPU.
