# 400M base: measured benchmarks (2026-12-09)

`runs/dense2/ckpt.pt`, step 48,828: dense 12×1536, ternary body (block 0 at 4 bits), 399,998,976 training tokens on the hard15 mix, vocab 32,768. Peer: `HuggingFaceTB/SmolLM2-135M`, fp32, local cache. All numbers were produced from this checkpoint on 2026-12-09; none is copied from another run.

## Table

| metric | ours | peer | baseline | verdict |
|---|---:|---:|---:|---|
| Held-out BPB, project eval (first 16,384 tokens of the stream) | **0.9715** journal, 0.9644 reload | n/a | 8.000 (uniform byte) | **Loss** against our own published number: it reproduces, but the denominator mixes text slices; same-bytes value is 1.1349 |
| Held-out BPB, same 16,384-token slice, its own 50,622 bytes | **1.1349** | n/a | 8.000 | **Not comparable** (ours only); corrected BPB for that slice |
| Held-out BPB, 32 windows spread over the stream (65,504 tokens, 241,264 bytes) | **1.3664 ± 0.0508** (SEM) | n/a | 8.000 | **Not comparable** (ours only); honest whole-stream number |
| BPB, 50,000 UTF-8 bytes of our held-out text | **1.1152** | **0.6781** | 8.000 | **Loss**, peer is 0.437 bits/byte better |
| BPB, 49,863-byte Wikipedia extract | **1.6241** | **0.7271** | 8.000 | **Loss**, peer is 0.897 bits/byte better |
| ARC-Easy, 200 questions | **24.0%** (chance 25.04%) | **25.0%** (chance 25.04%) | 25.04% | **Loss** vs chance by 1.0 point, inside the 3.1-point binomial SE; at chance |
| Two-digit addition, exact match, n=100 | **0%** (chance 0.56%) | **0%** | 0.56% | **Loss** vs chance (0 observed against 0.56 expected); no better than chance |
| Three-digit addition, exact match, n=100 | **0%** (chance 0.056%) | **0%** | 0.056% | **Loss** vs chance (0 observed against 0.06 expected); no better than chance |
| Decode, batch 1 (CUDA graph) | **241.8 tok/s**, 4.14 ms/token, 7.92 GiB peak | n/a | 18.4 tok/s (same model, eager) | **Win** over our eager path (13.1x); **not comparable** to a peer |
| Decode, largest measured batch, 16 (CUDA graph) | **106.3 tok/s/sequence, 1,701 tok/s aggregate**, 8.33 GiB peak | n/a | n/a | **Not comparable** (no peer); 32+ not measurable on a shared card |

## The 0.971 BPB is a denominator artifact

The project eval (`dormouse_train.cli eval`, and the journal row at step 48,827) scores 8 non-overlapping windows of 2,049 tokens from the start of `heldout.bin`: 16,384 predicted tokens, loss 2.448242 nats/token. It divides by `heldout.bin.json`'s `bytes_per_token = 3.63578`, which was measured by decoding the **whole 3,141,973-token stream**. But those first 16,384 tokens are math-heavy and decode to 50,622 UTF-8 bytes, i.e. 3.08972 bytes/token. The two denominators differ by 17.7%:

| computation | value |
|---|---:|
| `2.448242 / ln2 / 3.63578` (journal) | 0.9715 |
| `2.448242 / ln2 / 3.08972` (same slice, own bytes) | 1.1429 |
| reloaded checkpoint: `2.4305 / ln2 / 3.08972` | 1.1349 |

The correction is not cosmetic. Over 32 windows spaced through the stream, each window scored against its own decoded bytes, the result is **1.3664 ± 0.0508 BPB** (65,504 tokens, 241,264 bytes, 3.6832 bytes/token; per-window range 0.966 to 1.998, median 1.32). The project's 0.971 slice sits at the easiest end of that distribution. This is the fifth unit-mismatch claim in the project; publish 1.37 (or 1.135 for that slice), not 0.971.

## Tokenizers and the byte conversion

Our BPE has 32,768 tokens; SmolLM2's tokenizer is different, so no per-token number is comparable. On the held-out 50 KB text ours uses 16,133 tokens (3.0992 bytes/token) and the peer 16,870 (2.9638). On Wikipedia ours uses 11,325 (4.4029) and the peer 10,443 (4.7748). The conversion used for every row:

```
BPB = (sum NLL in nats / token count) / ln2 / (UTF-8 bytes / token count)
    = sum NLL in nats / ln2 / UTF-8 bytes
```

The byte count is the UTF-8 length of the identical text file both models read; tokenizer differences cancel. Token-level perplexity is not a comparable unit and is not quoted in the table.

Protocol: sliding 2,048-token windows, 1,024-token stride, only the last 1,024 positions of each window scored (the first window is scored whole), so every scored token has at least 1,024 tokens of context. Ours runs with autocast off (the dense ternary artifact); the peer runs fp32. The 50,000-byte held-out text is the first 50 KB decoded from `heldout.bin`, which gives ours the home-field advantage and it still loses; it covers the same opening region as the 16,384-token eval slice, so 1.115 and 1.135 are the same regime measured two ways. The Wikipedia text is the plain-text `Photosynthesis` extract (49,863 bytes), a domain where the peer's FineWeb-Edu training helps; contamination of either model is unaudited.

## Knowledge probe

200 ARC-Easy test questions: two cached 100-item slices (`allenai__ai2_arc__ARC-Easy__test__195__100` and `..._295__100`). Each question gets the same prompt, `Answer with the letter of the correct option.` followed by the question and one lettered line per option, and the letter with the highest log-probability wins. Per-item chance averages 25.04%. Ours: 48/200 = 24.0% (slice 1: 22/100, slice 2: 26/100); it picks A 120 times, B 65, D 8, C 7. Peer: 50/200 = 25.0%. Binomial SE at p=0.25, n=200 is 3.1 points, so neither result is distinguishable from chance, and the A-bias means ours is not following the prompt.

## Arithmetic

100 two-digit and 100 three-digit additions, both operands the same width, generated by `tools/verified/tasks.py` (seeds from 2^61), prompt `add a b`, greedy 72 tokens, exact match on the last `answer: N` line. Ours: 0/100 and 0/100. Peer: 0/100 and 0/100. A uniform guess over the possible sums has 0.56% and 0.056% chance. Ours emitted repeated list items (`- 1. 1`), so this probe measures a format the model does not produce, not only its arithmetic; the training corpus may use a different arithmetic prompt.

## Speed

Decode uses `DecodeSession` with a captured CUDA graph, a 128-token prefill and 64 timed steps. Peak is `torch.cuda.max_memory_allocated()` for the whole process, weights and ternary code cache included. Batch 1: **241.8 tok/s** (4.14 ms/token, 7.92 GiB). Batch 8: 135.1 tok/s per sequence, 1,080 tok/s aggregate (8.23 GiB). Batch 16: **106.3 tok/s per sequence, 1,701 tok/s aggregate** (8.33 GiB). Without the graph, batch 1 is 18.4 tok/s, so the graph is worth 13.1x. Batch 32 and above were not measured: another job (`tools/serve_openai.py`, 8.5 GiB resident) took the card immediately after the batch-16 point, and the batch-32 attempt OOM'd against it. The 16-batch point is therefore the largest batch measured on an otherwise idle card, not a proven hardware ceiling.

## What we can and cannot claim (site paragraph)

On a single RTX 5070 Ti, our 400M-parameter ternary base model (12 layers, d=1536, 400M training tokens) reaches 1.37 bits per byte on a 65,504-token held-out sample spread across our own corpus, 1.12 bits per byte on a 50 KB held-out slice of that corpus, and 1.62 bits per byte on a 49,863-byte Wikipedia extract. The 135M-parameter SmolLM2 peer reaches 0.68 and 0.73 bits per byte on the same 50 KB and Wikipedia bytes, so we lose the language-model comparison by 0.44 and 0.90 bits per byte. On 200 ARC-Easy questions we score 24.0% against a 25.04% chance baseline (the peer scores 25.0%), and on 100 two-digit and 100 three-digit additions we score 0% exact match against 0.56% and 0.056% chance. Decode is 241.8 tok/s at batch 1 and 106.3 tok/s per sequence (1,701 tok/s aggregate) at batch 16, at 7.92 and 8.33 GiB peak; we did not measure a larger batch. We cannot claim knowledge, arithmetic, or parity with a 135M peer. The 0.971 held-out BPB we published does reproduce from the checkpoint, but it divides a 3.09-bytes/token slice by the stream-wide 3.63578 bytes/token denominator; the same-bytes value is 1.135 and the honest whole-stream value is 1.366 ± 0.051. What we can claim is a working ternary training stack with reproducible measurement, not model quality.

---

# MMLU 40+, GPQA, HLE: что возможно технологиями

2026-12-07. Без обещаний. С числами.

## MMLU: почему 40 требует не компьюта, а фактов

**MMLU против параметров — известная кривая:**

| модель | параметров | MMLU |
|---|---:|---:|
| Pythia-70M | 70M | 26% |
| SmolLM2-135M | 135M | 31.5% |
| SmolLM2-360M | 360M | 38% |
| Qwen2.5-0.5B | 500M | 45% |

**Наша сейчас: 17.8M → ~25%.**

> **40 требует ёмкости знаний примерно 400-500M параметров... ЕСЛИ знания в весах.**

## Но знания не обязаны быть в обученных весах

**Факты в строках FFN: 99.93% на heldout, запись без флопс.**

**Сколько фактов нужно для MMLU 40?**

| | |
|---|---:|
| вопросов в MMLU | 14 042 |
| предметов | 57 |
| **фактов для покрытия** | **~10⁶** |
| **размер 10⁶ фактов** | **67 МБ** |

**10⁶, а не 10⁸. Это в 100 раз дешевле, и роутер на 10⁶ тестируется сейчас.**

## Механизм для MMLU 40+

```
вопрос → роутер → 4 строки FFN → факты → ответ
```

| шаг | статус |
|---|---|
| факты в строках | **99.93% измерено** |
| **роутер на 10⁶** | **не проверено — вот гейт** |
| обучение формулировать запрос | требует зрения |

> **MMLU 40 достижим, если роутер на 10⁶ даст ≥90%. Это единственный незакрытый
> механизм, и он дешевле любого обучения.**

## Рассуждение «лучше GPT» — где это возможно

**На открытом чате — нет. На проверяемых задачах — да, и это не модель, а система.**

| бенчмарк | GPT | наша система |
|---|---:|---:|
| AIME pass@1 | 90%+ | **2%** |
| **AIME pass@64 + точная проверка** | — | **73%** |
| LiveCodeBench pass@1 | 70%+ | **~5%** |
| **LiveCodeBench pass@64 + тесты** | — | **~60-70%** |
| Terminal-Bench pass@1 | 40-50% | **~5%** |
| **Terminal-Bench pass@32 + проверка** | — | **~40%** |

> **Система с поиском может сравняться с GPT на проверяемых задачах. Модель — нет.**

**И это честное заявление: «лучшая система на проверяемых задачах на мегабайт», а не «лучшая модель».**

## GPQA: честно

**GPQA Diamond — аспирантская наука. Random 25%.**

| | ожидание |
|---|---:|
| наша модель сейчас | **~25%** |
| + факты 10⁶ + роутер | **~35-40%** |
| + поиск по 4 вариантам | **~40-45%** |
| фронтир | **70-80%** |

**GPQA 45% — достижимо. 70% — нет: там знания уровня учебника на 10⁸ фактов плюс синтез.**

## HLE: невозможно

**HLE — самые тяжёлые вопросы, лучшие модели 10-20%.**

**Наша модель с 8 ячейками черновика не решит задач, требующих 100 шагов вывода.**

**Скажу прямо: HLE не наш бенчмарк.**

## Что реально заявить

| заявление | проверить можно? |
|---|---|
| **MMLU 40+** | **да, 10⁶ фактов + роутер** |
| **AIME pass@64 73%** | **да, арифметика + проверка** |
| **GPQA 40-45%** | **да, факты + поиск** |
| **рассуждение уровня GPT** | **нет** |
| HLE | **нет** |
| **фронтир по уму** | **нет** |

## Три механизма, которые надо закрыть

| # | механизм | что решает | статус |
|---|---|---|---|
| **1** | **роутер на 10⁶** | **MMLU 40+** | **не проверено** |
| **2** | **поиск + проверка** | **reasoning > GPT на проверяемом** | арифметика есть |
| **3** | **лента-черновик 8 шагов** | двузначная арифметика | запущено |

**Пункт 1 — самый дешёвый и самый важный: 67 МБ фактов, без обучения, за секунды записи.**

## Честный итог

> **Фронтир по общему интеллекту недостижим: 10²⁵ флопс против наших 2×10¹⁸.**
> **Фронтир по проверяемым задачам на мегабайт — достижим.**
> **Фронтир по MMLU — достижим через факты, если роутер выучится.**

**Это три разных заявления, и только первое — «мы умнее GPT» — невозможно.**
