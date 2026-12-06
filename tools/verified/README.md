# Verified procedural corpus

Four generators with exact verifiers. A document is a prompt, a newline, and the worked
target; the target is the trace of the rule, never a copy of the prompt.

```bash
cd train
PYTHONPATH=tools /home/sehaxe/dormouse2/app/.venv/bin/python -m verified.build \
  --out /mnt/e43497ab-0ff2-45b4-b45f-28de3339a53e/verified
```

Outputs: `train.bin` (uint16, one zero after each document), `heldout.bin`,
`train.bin.json`, `heldout.bin.json`, `anti_shortcut.json`, `samples.jsonl`.

| family | prompt | target | verifier |
|---|---|---|---|
| arithmetic | `add 4837 926` | every column, carry/borrow, partial product, sum | Python ints and column replay |
| sorting | `insertion-sort 5 2 9 ...` | comparisons and swaps | reference insertion-sort trace |
| strings | reverse, palindrome, RLE encode/decode, balanced brackets | per-step swaps, comparisons, runs, stack | reference implementations and replay |
| programs | bounded-loop integer program | assignment/loop/output trace | parse and execute with a 200-step limit |

Every generated document is verified before tokenization. The held-out split uses seeds
with bit 62 set; train uses bit 62 clear. Held-out prompts are also checked against every
train prompt and colliding train candidates are rejected, so no held-out instance can
appear in train. `train.bin.json` records the realized token shares, `bytes_per_token`,
the tokenizer SHA, the seed ranges, and the anti-shortcut counts.

Tests: `pytest tests/test_verified_corpus.py`.
