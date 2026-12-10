# Chat fallback: what runs if the continuation still cannot stop

2026-12-10. The 0.7B-token mixed continuation (5% chat) owns the card until about
02:30, so the fallback commands below are written, not run. The probe is measured; the
3,000-step cost in Fallback A comes from the row run that was on the card at 15:50.

## The probe decides it: the representation already exists

Frozen base `runs/train138m/ckpt.pt`, `h` after the final norm, 256-token context, one
linear probe (logistic regression, train half / held-out half, balanced):

| pair | held-out accuracy |
|---|---:|
| assistant turn end vs random positions | **0.9964** |
| assistant turn end vs user/system turn end (same id 32770) | **0.9969** |
| assistant end vs random, on `h @ b.T` (the 128-dim class an `embed.a` row can express) | **0.9891** |
| assistant end vs user/system end, on `h @ b.T` | **0.9969** |
| nearest centroid, mean-difference direction | 0.0580 |

1802 train / 138 held-out assistant ends (all held-out ends have a full 256-token
window; one or two training positions fall before it and are dropped), 2231 / 182
user+system ends. Raw: `runs/stop_mech/probe.json`, states `probe_states.pt`.

**Implication.** A linear head can win: "assistant turn end" is linearly decodable, and
it survives the factored restriction `logit = a_row · (h @ b.T)`, so the five new
`embed.a` rows are not the blocker. The centroid row says the classes are separable but
not by the raw mean difference; a learned direction (or a learned head) is required.
Arithmetic leaves room: held-out `base_max` logit median 6.65 (max 12.96), while
`||h @ b.T||` median 25.56 times a unit-norm row already bounds the achievable logit at
25.6 at the median, so a row norm around 0.3-0.5 clears the typical base max. What the
old 3,000-step row run lacked was checkpoint selection and a cosine decay to 1e-4, not
capacity.

## Fallback A: head only, base fully frozen (first step)

Trains the five new `embed.a` rows (32768..32772) through the existing
`tools/stop_mechanism.py train`: CE over the SFT mask, only those rows receive gradient,
AdamW, cosine 1e-2 -> 1e-4, best checkpoint by held-out mean rank, two seeds.

```
cd /home/sehaxe/dormouse2/train
uv run --no-sync python tools/stop_mechanism.py train --seed 0 --steps 3000 --lr 1e-2 --min-lr 1e-4
uv run --no-sync python tools/stop_mechanism.py train --seed 1 --steps 3000 --lr 1e-2 --min-lr 1e-4
```

Cost: measured 560 s for 3,000 steps at batch 2 x 256 on the 138M (~9.3 min per seed,
~20 min for two). The rank check is 138 forwards every 100 steps, already inside the
run. Do not reuse this as a full-table run: every row except the five is gradient-zeroed
in the script.

Success criterion: held-out `top1_frac >= 0.90` on the 138 measurable assistant ends
(and mean rank < 1.5) at the best checkpoint. If rank stalls above 10, go to B.

Equivalent variant, if the rows themselves are the obstacle: the same probe direction
lives in `FormatHead` (`rank=64`, `up` zero-init, base table frozen; prototype
`tools/format_head_probe.py`), which owns a full-vocabulary output row instead of
five `embed.a` rows. Same lr cosine, same selection rule, same 138-end criterion; it
has no scripted best-checkpoint trainer yet, so the rows are the first attempt.

Deliverable checks (both fallbacks):
(a) base held-out loss <= 2.435 (2.385 + 2%) - unchanged by construction in A;
(b) model emits 32770 at >= 90% of held-out assistant ends, greedy, no harness stop;
(c) generated 16-grams: no more than 20% repeats;
(d) five prompts from `data-merged/chat_heldout.jsonl` answered coherently, model emits
its own end token.

## Fallback B: last block + final norm + FormatHead, lr 1e-5, 10% replay, gate

Only if A stalls. The trainer already has the pieces (`train.trainable`,
`data.replay`, `data.base_heldout`, `train.gate_every`; `src/dormouse_train/train/gate.py`).
Copy `configs/sft_format.toml` to `configs/sft_chat_fallback.toml` and change exactly:

| key | value |
|---|---|
| `train.trainable` | `"format_frozen"` (last block + norm + `head.*`, table frozen) |
| `train.lr` | `1e-5` |
| `train.warmup` | `0.05` |
| `train.schedule` | `"cosine"` |
| `train.tokens` | `8000000` |
| `train.gate_every` | `20` |
| `data.replay` | the base stream, `/mnt/e43497ab-.../data-token-hard15/train.bin` |
| `data.replay_fraction` | `0.10` |
| `data.base_heldout` | `/mnt/e43497ab-.../data-token-hard15/heldout.bin` |

The gate aborts on the first 20-step check with base held-out loss > 2.435, a 1.5x
jump, or a 1% tied-table norm move (the table is frozen, so only the first two can fire).

```
uv run --no-sync dorm-train plan --config configs/sft_chat_fallback.toml
uv run --no-sync dorm-train train --config configs/sft_chat_fallback.toml
```

Cost: one 8M-token pass is ~15 min at 8.9k tok/s on this card, plus ~97 gate checks
(8 x 4096-token forwards each, ~2 min) and the 4,096-token window the format config
already uses. One pass, ~18-20 min; a second pass only if the gate holds and stop rank
has not reached 1.5.

Success criterion: same four checks; additionally every journaled `gate` event has
`ok=true` and `loss <= 2.435`, final <= 2.40. The run's own `run.jsonl` is the trace.

## Order and stop rule

1. When the card frees, run Fallback A seed 0 and seed 1 (~20 min).
2. If best `top1_frac >= 0.90`: run the four deliverable checks, ship the checkpoint.
3. If not: Fallback B (~20 min). If B's gate trips, or stop rank stays > 10 at the end,
   report the failure with the probe number and the logit gap (`base_max` vs the head's
   logit for 32770) - that is the real diagnosis, not a harness truncation.

No prompt suffix, no fixed budget, no forced token: the checkpoint either puts 32770 on
top at the turn end or it does not.
