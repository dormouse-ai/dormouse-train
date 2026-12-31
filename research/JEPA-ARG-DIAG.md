# JEPA argument-only pooling: no signal beyond turn level

Verdict: **fail by the pre-declared gate.** Pooling only argument-value
tokens raises consecutive cosine distance 3.5x over the full tool-call
span (0.0115 vs 0.0033 measured), recovering roughly turn-level
separation, but it does not exceed the turn baseline by any margin that
matters: 0.0115 vs turn 0.0131, against a gate of >= 0.04 and >= 3x turn.
Best segmentation measured here is turn-minus-template at 0.0145. Per
the charge, JEPA-on-agent-steps claims stop here; no argument-only
design goes forward.

All runs CPU (`CUDA_VISIBLE_DEVICES=`), no production code touched,
nothing committed. New files only: `tools/jepa_arg_diag.py`, this report.

## Source and protocol

Corpus: `data-posttrain/train.bin` (manifest `data-posttrain/train.bin.json`:
1012 documents, 734134 tokens; sources agentic-special 477 documents /
253929 tokens and chat 535 documents / 480205 tokens), tokenizer
`tokenizer32k_special.json`. Windows: `SFTBin.batch_masked(step, 4, 1024,
seed=7)`, 164 rows until 180 consecutive tool pairs were met (181 pairs,
255 tool segments). Backbone `runs/cont_v1_init.pt` loaded into the
`step_jepa_b2_arm.toml` config with `step_jepa_weight=0` (missing keys on
load: 3 `head.*`, unused by `_hidden`); one freshly seeded production
`StepJepaHead` (seed 20261211, K=2 x 64) applied to every arm;
mean-pool of `model._hidden`; same `_seg_stats` definitions as
`tools/step_jepa_seg_proto.py` / `tools/jepa_para_diag.py`.

Argument mapping (exact, no approximation): decode the span ids to text;
parse the JSON between `<tool_call>` and `</tool_call>` (object or list
of objects); walk each call's `arguments` value in document order and
take its string leaves; locate each leaf as a JSON string literal that
is not a key (a literal followed by `:`) and lies at or after its
`arguments` value start, consuming literals in order; convert char
spans to byte spans (per-char UTF-8 lengths) and token byte spans via
stored-token byte lengths (`len(id_to_token)`, the `token_bytes`
invariant); a token is an argument token iff its byte span overlaps a
literal's content inside the quotes. All 255 spans parsed and mapped
(0 parse failures, 0 map failures); 3 non-string scalar leaves excluded
and counted; 7 of 8579 argument tokens partially overlap a value
boundary and are included. Replication controls land on the published
baselines: turn 0.0120 vs 0.0131 published, full span 0.0033 vs 0.0029.

## Results (slot latents, fresh head)

| Arm | seg / pairs | slot std | consec cosdist mean / median | random cosdist | identity MSE | len mean / median |
|---|---|---|---|---|---|---|
| turn (control) | 548 / 384 | 0.127 | 0.0120 / 0.0059 | 0.0184 | 0.0240 | 124.0 / 68 |
| (a) full tool-call span | 255 / 181 | 0.059 | 0.0033 / 0.0020 | 0.0043 | 0.0066 | 67.0 / 57 |
| (b) arguments only | 255 / 181 | 0.103 | 0.0115 / 0.0060 | 0.0132 | 0.0230 | 33.6 / 22 |
| (c) turn minus scaffold | 548 / 384 | 0.131 | 0.0145 / 0.0078 | 0.0195 | 0.0291 | 108.5 / 33 |

Published comparators: turn 0.0131 / 0.134 / 0.0263; tool-call full span
0.0029 / 0.057 / 0.0058; paragraph 0.0277 / 0.248 / 0.0554.

Scaffold dilution: of 17079 full-span tokens across the 255 parsed
spans, 8579 are argument tokens. Token-weighted scaffold fraction
**0.498**, argument fraction 0.502; per-span argument fraction mean
0.403 / median 0.392. Half the span tokens are template, which explains
the (a)-to-(b) recovery, but the remaining half still pools to
turn-level latents: causal hidden states at argument positions encode
the shared preceding scaffold and trajectory context, and consecutive
arguments in these trajectories are mostly short reads of the same few
files (see quotes). (b) random-pair cosdist 0.0132 is barely above its
consecutive 0.0115, so consecutive argument latents are nearly as
separated as random ones yet absolutely small.

## Audit quotes: first three consecutive (b) segments (row 5, verbatim, truncated)

1. arguments `["data.csv"]`, argument-token text `data.csv` (4 of 34 tokens):

```
<tool_call>{"name": "read", "arguments": {"path": "data.csv"}}</tool_call>
```

2. arguments `["summary.txt", "rows: 5\nqty: 25\nvalue: 1717.23\n"]`,
   argument-token text `summary.txtrows: 5\nqty: 25\nvalue: 1717.23\n` (26 of 62 tokens):

```
<tool_call>{"name": "write", "arguments": {"path": "summary.txt", "content": "rows: 5\nqty: 25\nvalue: 1717.23\n"}}</tool_call>
```

3. arguments `["config.json"]`, argument-token text `config.json` (3 of 33 tokens):

```
<tool_call>{"name": "read", "arguments": {"path": "config.json"}}</tool_call>
```

## Gate

| Clause | Required | Measured (b) | Pass |
|---|---|---|---|
| consecutive cosdist >= 0.04 | >= 0.04 | 0.0115 | **no** |
| cosdist >= 3 x turn baseline 0.0131 | >= 0.0393 | 0.0115 (0.88x) | **no** |
| slot std >= 0.10 | >= 0.10 | 0.103 | yes |

Negative. Best segmentation found in this measurement: (c)
turn-minus-template, 0.0145 / std 0.131 / MSE 0.0291, still far below
the 0.04 gate and below the paragraph comparator (0.0277). No further
JEPA-on-agent-steps claims follow from this line; production
`step_jepa_weight` stays 0.

## Command

```
cd /home/sehaxe/dormouse2/train
CUDA_VISIBLE_DEVICES= .venv/bin/python tools/jepa_arg_diag.py
# 164 rows, internal 257.5 s, wall 264 s; DIAG_JSON line in output
```

## Deliberately not done

- Last-token / end-of-span pooling for (b): causal end hidden may encode
  arguments better than the argument-token mean. Untested; the charge
  specified mean-pool over argument tokens.
- Dedup of repeated identical calls (`ls`, `cat config.json` recur
  verbatim), conditioning on tool results between calls, and any
  production head change. All out of scope here.
