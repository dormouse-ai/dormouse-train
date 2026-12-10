# Atomic tokenizer: 32773 → 32778

**Date:** 2026-12-10. Decision, not a review. The live `tokenizer32k_special.json` stays byte-identical (8 added rows, max id 32772, sha256 `0eaa43c9…9cba77`); tonight's SFT and every checkpoint keep 32773 rows. `tokenizer32k_atomic.json` is for the next pretrain.

## Markers

| marker | live | atomic |
|---|---|---|
| `<\|user\|>` | 32768 | 32768 |
| `<\|assistant\|>` | 32769 | 32769 |
| `<\|end\|>` | 32770 | 32770 |
| `<\|tool\|>` | 32771 | 32771 |
| `<\|result\|>` | 32772, dead | 32772, dead |
| `<tool_call>` | 6 BPE | **32773** |
| `</tool_call>` | 6 BPE | **32774** |
| `<\|system\|>` | 5 BPE | **32775** |
| `<\|think\|>` | 4 BPE | **32776** |
| `<\|/think\|>` | 6 BPE | **32777** |

`<|thinking|>` is not a marker (the corpus spells `<|think|>`); `<|result|>` is retired, its row stays dead and the id is never reused.

## Build

`STRUCTURAL_MARKERS` in `tools/agentic/protocol.py` is the only list. Its order is the append order, so existing ids never move; adding a marker is one tuple edit plus `python tools/build_tokenizer.py`.
A throwaway marker landed on 32778, and reverting the tuple rebuilt the atomic file to the same sha256.

## Delta

Vocabulary 32773 → 32778 (+5). One call costs 2 ids instead of 12; the rebuilt agentic corpus drops from 253 929 to 236 401 tokens (−17 528: 1 562 calls and 477 system prompts).

## Checkpoint

`python tools/grow_vocab.py --src <ckpt.pt> --dst <grown.pt> --vocab 32778` (add `--check` to prove it). Rows 0-32772 copy bit for bit, rows 32773-32777 are zero, and the optimizer is reset because its moments index rows by position.
`--check` proves old logits unchanged and every new logit exactly 0.0.

## Open hypothesis

A fresh row gets gradient only from its own occurrences. The stop-row experiment showed one row learns a strong prior but not a reliable boundary.
The five rows must be trained by pretraining on hundreds of millions of tokens; SFT on a few hundred steps moves them far less than it moves the rest of the table.
