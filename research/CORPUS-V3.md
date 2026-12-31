# CORPUS-V3: hard 550M-token mix + manifest

**Дата:** 2026-12-22. **Статус:** собран, манифест проверен, git не трогал.
**Путь:** `/home/sehaxe/dormouse2/train/data-corpus-v3/`
**Сборщик:** `tools/build_corpus_v3.py` (стадии `component <name>`, `manifest`), forbidden-шинглы: `tools/build_forbidden_v3.py`.
**Старый `data-corpus-v2/` удалён** после копирования и проверки v3 (явное разрешение задачи).

## Итог

| компонент | токены | байты | док-ты | доля | bytes/tok | sha256 |
|---|---:|---:|---:|---:|---:|---|
| web | 82,501,461 | 165,002,922 | 75,461 | 15.000% | 4.4016 | `8e584aaaaa891be3ddb8e0b66692fcd24f4ee5e0194b98c0da0995d67c0c9165` |
| rus | 33,001,668 | 66,003,336 | 26,382 | 6.000% | 6.8677 | `687db7fbc8e58fcfc74593a7f8990b0e5eb9761f59b79105b0fdc3d816ecf69f` |
| math_openmath | 104,506,322 | 209,012,644 | 16,654 | 19.000% | 2.7915 | `cf85a2bc22111ce536314a5954a8d01c34386cdef29852a3ab296f9487050171` |
| math_openr1 | 49,512,838 | 99,025,676 | 11,009 | 9.002% | 2.8400 | `3944789540b66cbef7abbf0d787eaf7e39fc594598ba5cd6a7158d1adce74cf0` |
| math_finemath | 27,500,244 | 55,000,488 | 18,854 | 5.000% | 3.3113 | `5b135f581da2d49c03d61ff19369b84b465116d777786752a2fb01e43bf71d9e` |
| code | 88,002,025 | 176,004,050 | 46,331 | 16.000% | 2.8849 | `9808c81f573995107947877561a15bd8426326682f2a3ac59d357c36a25d5866` |
| wiki | 66,000,904 | 132,001,808 | 93,473 | 12.000% | 3.8112 | `a2a3f615e1c387060be8fe179043b829318c2c13491439b5f7c671d69ccc5918` |
| cosmopedia | 55,000,501 | 110,001,002 | 73,387 | 10.000% | 4.9300 | `462835b5cf71630757713c583964d708e39c115462d34f52ea8e4b90cb92e8e8` |
| chat | 22,000,140 | 44,000,280 | 22,968 | 4.000% | 4.2831 | `b1b6ada44778d0e38f861a4ac264ad017cac3d32c53d71c7465ceda2a40085ed` |
| agent | 22,000,386 | 44,000,772 | 11,527 | 4.000% | 3.5912 | `956c8a2e7d2fbb9c026db8b33c9bbdd0833cf12c9f16202324ee4fd3e2513785` |
| **итого** | **550,026,489** | **1,100,052,978** | **396,046** | **100%** | 3.7507 | combined `f3da1d43e5bc94518edb52579782340450496c47f4ca4bddd993fd4da36e9b2c` |

`uint16`, tokenizer `tokenizer32k_special.json`, `tokenizer_sha = 0eaa43c92f155dde98041a768be28beab0c689e8509f5886e78293e295c9ba77`, vocab 32,773.
1,100,052,978 байт = 1.100 GB decimal (1.0245 GiB), лимит 1.2 GB соблюдён. Сумма долей = 1.0.
Группы фактические: web 15.00%, rus 6.00%, math 33.00% (19.00 + 9.00 + 5.00), code 16.00%, knowledge 22.00% (wiki 12.00 + cosmopedia 10.00), chat/agent 8.00% (4.00 + 4.00).

## Источники и лицензии

| комп | источник | config/split | лицензия | repo sha | использованные шарды |
|---|---|---|---|---|---|
| web | HuggingFaceFW/fineweb-edu | sample-10BT / train | ODC-BY-1.0 | `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9` | `sample/10BT/000_00000.parquet` |
| rus | HuggingFaceFW/fineweb-2 | rus_Cyrl / train | ODC-BY-1.0 | `af9c13333eb981300149d5ca60a8e9d659b276b9` | `data/rus_Cyrl/train/001_00020.parquet` |
| math_openmath | nvidia/OpenMathReasoning | cot / train | CC-BY-4.0 | `d3d08664755704f422af97d43a7ff0ded4bd95df` | `data/cot-00072..00076-of-00144.parquet` |
| math_openr1 | open-r1/OpenR1-Math-220k | all / train | Apache-2.0 | `e4e141ec9dea9f8326f4d347be56105859b2bd68` | `all/train-00000..00003-of-00020.parquet` |
| math_finemath | HuggingFaceTB/finemath | finemath-4plus / train | ODC-BY-1.0 | `e92b25a616738fe95dc186b64dfb19f9c8525594` | `finemath-4plus/train-00032-of-00064.parquet` |
| code | codeparrot/codeparrot-clean | default / train | нет тега на карточке; per-row SPDX, отфильтровано к permissive | `35a59fb025bc0a102f7d96eac09d145b896d487b` | `file-000000000001..0003.json.gz` |
| wiki | wikimedia/wikipedia | 20231101.en / train | CC-BY-SA-3.0 + GFDL | `b04c8d1ceb2f5cd4588862100d08de323dccfbaa` | `20231101.en/train-00020-of-00041.parquet` |
| cosmopedia | HuggingFaceTB/cosmopedia-v2 | cosmopedia-v2 / train | ODC-BY-1.0 | `3ba9d605774198c5868892d7a8deda78031a781f` | `cosmopedia-v2/train-00050-of-00104.parquet` |
| chat | HuggingFaceTB/smoltalk | all / train | README: новые подмножества Apache-2.0, старые под исходными лицензиями; верхнего тега нет | `5feaf2fd3ffca7c237fc38d1861bc30365d48ffa` | `data/all/train-00000-of-00009.parquet` |
| agent | nvidia/Nemotron-SFT-Agentic-v4 | default / tool_calling | OpenMDW-1.1 | `18b60c5a9925a85b6c45a6b6ca53e57a18701a51` | `data/tool_calling.jsonl` (стрим префикса) |

В `MANIFEST.json` у каждого использованного шарда записан `shard_lfs_sha256`; все значения непустые. Для code отфильтровано 117,029 строк по per-row лицензии; полные `license_counts_raw` лежат в `code.bin.json`.

## Что не вышло / замены

- `nvidia/Nemotron-CC-Math-v1` (config `4plus`, repo sha `f0fd1110231866c0b74b45b7d372994a019cae12`) недоступен: resolve URL даёт HTTP 401, датасет gated (auto), HF_TOKEN в окружении нет. Слот 19% закрыт `nvidia/OpenMathReasoning` config `cot` (тот же класс: длинные CoT-решения задач).
- `the-stack-dedup` metadata API даёт HTTP 401; для code использован доступный `codeparrot/codeparrot-clean` с per-row SPDX-фильтром, как в v2.
- Первые шарды многих источников уже сидели в `train.bin` (cosmopedia/wiki/rus/finemath/openmath давали 60-99% train_shingle дропов). Сборщик начал с более поздних шардов: rus `001_00020`, finemath-4plus `00032`, wiki `00020`, cosmopedia `00050`, OpenMath `cot-00072..76`; OpenR1 `00000..03` и web `00000` прошли с приемлемыми долями потерь (фактические `shards_used` в манифесте).

## Дедуп и фильтры

Метод: exact sha256 UTF-8 документа + 64-байтовые шинглы от начал строк (включая начало документа), как в v2; дедуп внутри каждого компонента (межкомпонентного дедупа нет, как и в v2).
Forbidden: `train.bin` 14,905,666 шинглов; `data-eval-contract/heldout.bin` 2,324 шингла. Правило для train/internal: >=2 совпадений, или >=1 при <=2 шинглах или размере <1 KiB. Для heldout: >=1 совпадение. Exact sha256 против уже принятых в компоненте.
Базовые фильтры: strict UTF-8, min 200 B (plain/code) или 100 B (chat/agent), max 1 MB plain/code или 2 MB chat/agent, NUL, U+FFFD, control-char flood, литералы спецтокенов в plain-тексте; code: `autogenerated=True` и non-permissive SPDX отброшены. Chat/agent рендерятся `<|role|>...<|end|>`; у agent tool results `<|tool|>`, tool calls `<tool_call>...</tool_call>`.

Скипы по компонентам (сырые строки -> принятые док-ты):

| комп | raw_rows | train_shingle | internal_shingle | heldout_shingle | exact_dup | прочее | docs |
|---|---:|---:|---:|---:|---:|---|---:|
| web | 78,336 | 203 | 2,521 | 11 | 5 | replacement_char 40, special_marker 1 | 75,461 |
| rus | 28,672 | 251 | 1,890 | 0 | 0 | replacement_char 23, max_len 2 | 26,382 |
| math_openmath | 97,792 | 33,783 | 47,341 | 0 | 0 | replacement_char 12 | 16,654 |
| math_openr1 | 44,032 | 6,776 | 26,194 | 0 | 0 | нет | 11,009 |
| math_finemath | 27,648 | 2,808 | 5,493 | 7 | 0 | replacement_char 61, min_len 97, control_chars 5 | 18,854 |
| code | 299,520 | 13,284 | 122,696 | 0 | 0 | license_filter 117,029, replacement_char 35, special_marker 96, null_byte 2, max_len 1, control_chars 3 | 46,331 |
| wiki | 141,312 | 7,709 | 30,651 | 0 | 2 | min_len 9,195, replacement_char 3 | 93,473 |
| cosmopedia | 83,968 | 7,654 | 2,381 | 0 | 19 | min_len 58, special_marker 34, replacement_char 22 | 73,387 |
| chat | 32,768 | 807 | 8,925 | 0 | 1 | render_error 3, min_len 1, replacement_char 2 | 22,968 |
| agent | 15,872 | 49 | 4,112 | 0 | 0 | нет | 11,527 |

## Проверка

- `dormouse_train.data.manifest.check_manifest(bin, tokenizer=tokenizer32k_special.json)` для всех 10 bin: `ok=True`, `violations=()`. Перепроверено уже в `/home/.../data-corpus-v3/`.
- Независимый пересчёт: сумма токенов `550,026,489`, сумма байт `1,100,052,978`, `sha256(concat)` совпал с `f3da1d43...b2c`; суммарная доля 1.0.
- Roundtrip tokenizer на первых и последних 4000 ids каждого bin: exact (10/10 оба конца).
- max token id по бинам = 32771 (`<|tool|>` в agent); retired `<|result|>` id 32772 = 0 везде. Marker counts: plain-бины имеют ровно по одному `<|end|>` (32770) на документ; chat: user 45,932, assistant 45,930, end 95,738; agent: user 13,687, assistant 32,612, end 66,198, tool 19,899.
- `MANIFEST.json` содержит `sources[].share`, `components[*].bytes_per_token`, skipped, лицензии, repo sha, shard LFS sha256, `attempted_sources` и полный dedup-блок.

## Ограничения

- Дедуп приближённый: 64-байтовые line-start шинглы + sha256, не MinHash/LSH; на math-трейсах высокий `internal_shingle` (шаблонные строки), это осознанно оставлено как в v2.
- OpenR1 и OpenMathReasoning рендерятся в plain text с `\n\nSolution:\n` и `Answer:`; статистика считается по фактическим токенам после фильтров.
- `data-corpus-v2/` удалён; резервная копия не оставлялась.
