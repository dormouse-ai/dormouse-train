# The one-expert router is inert

2026-12-10. `configs/train138m.toml` and `train-frozen/configs/cont_v2.toml` (38,000 /
85,449 steps at the time of writing) set `moe_experts=1`, `moe_topk=1`, `moe_shared=1`.
That builds `MoEFFN` with one shared SwiGLU, one routed SwiGLU of the same size, and a
router `Linear(d_model, 1)`. The router cannot choose anything: it always picks expert 0
with weight 1.0. This file records the proof, the missing measurement, and the decision
for the next model. Nothing here changes the live run, and no config was touched.

## 1. The router is inert, and it is arithmetic, not a statistic

The routing weight is `softmax(logits, dim=-1).topk(1) / sum`. A softmax over a
one-element dimension is the constant 1.0 for every input, and top-1 renormalised by its
own sum is still 1.0. The combine weight in `MoEFFN.forward` is therefore the constant
1.0, `router.weight` appears nowhere else in the function, and its derivative is
identically zero (not small, not decayed: zero).

Measured on the built production model, `configs/train138m.toml`, 12 MoE blocks, CPU:

| check | result |
|---|---|
| top-1 weights per token | exactly `[1.0]`, every token |
| chosen expert per token | exactly `[0]`, every token |
| router logits across 64 random input rows | −1.209 to 1.405 (it does compute) |
| module output after `router.weight ~ N(0, 10²)` | bit-identical, `max\|diff\| = 0.000e+00` |
| `router.weight.grad` after one backward, per block | `None` (no gradient) in 12 of 12 since the one-expert fast path; 0.000e+00 norm before it |
| `experts_list[0]` grad norm, per block | 6.88 to 32.48 |
| `shared` grad norm, per block | 8.26 to 22.81 |

The logits move with the input while the output does not: the router is wired to a
quantity the function discards. Randomising its weights 500× wider leaves the output
bit-identical, which no live parameter can do.

The second path is inert too. `update_balance` computes `load = pending_hits / total`;
with one expert every token lands on expert 0, so `load = 1.0` and
`1/experts − load = 0`. `balance_bias` stays exactly zero forever.

Cost of the dead part: 9,227 parameters (0.0048% of the model), a 768-vector of weights
and one scale in 11 blocks after `native_ternarize`, plus the capacity dispatch work
(`argsort`, `cumsum`, fixed-slot gather) that sorts one expert's assignments every step.

## 2. What the second FFN is, and what backs it

Measured from the built model:

| component | params | share |
|---|---:|---:|
| `blocks.mlp` (shared FFN + routed FFN + router) | 169,878,605 | 88.8% |
| — shared SwiGLU | 84,934,689 | |
| — routed SwiGLU | 84,934,689 | |
| — router | 9,227 | |
| `blocks.attn` | 17,160,879 | 9.0% |
| embedding (factored, rank 128) | 4,292,608 | 2.2% |
| total | 191,351,292 | |

Two SwiGLUs of `d_ffn=3072` are parameter-identical to one SwiGLU of `d_ffn=6144`
(`3·768·6144 = 14,155,776` per block). So the question "is the second FFN worth it" is
the question "does this stack want one wide FFN or two sequential ones", and the repo has
not measured it.

**Measured basis for two FFNs at equal compute: none.** `research/` contains one MoE
comparison, and it is a 16-expert top-2 mixture, not a second dense FFN:

- `SHIPPABLE-MECHANISMS.md:34` — MoE: −0.0011 BPB for ×1.7 step time.
- `SPEED-FIX-DENSE.md:7` — 16 experts: −0.0011 BPB, gather/scatter ×1.5–2 time.
- `MEMORY-HALF-WORKS.md:10` — 16 experts top-2, 1.7429 versus dense 1.7440.

Those numbers say a 16-way mixture is a loss at this scale, not that a second FFN is.
No arm in `research/` disables one of the two SwiGLUs at fixed tokens and steps. The
85M is therefore paid on architecture grounds (more FFN capacity per block) that this
repository has never checked.

## 3. Decision for the next model: remove the router, keep the two FFNs as `ffn2`

Recommended:

1. Delete the router, `balance_bias`, the hit counters and the `eager`/`capacity`
   dispatch from the one-expert path. A plain `ffn2` submodule in `Block` is the same
   function with less code.
2. Rename the config surface: `moe_experts`/`moe_topk`/`moe_shared`/`moe_dispatch`
   become a single `ffn2 = true` (or `ffn_layers = 2`). A key called `moe_*` that can
   only take `1` is a name that lies.
3. Count the model from the build, not from a comment: two FFNs are 88.8% of the
   parameters and the deck must say 191.4M, not 138.4M.

Why this over "use it": the only routing measurement in the repo is 16 experts at
−0.0011 BPB for ×1.5–2 step time, already classified as a loss and already removed from
the dense 400M plan (`SPEED-FIX-DENSE.md`). Turning the router on costs that again.

Why this over "rename only": renaming leaves the dispatch sort, the unused capacity
slots and a dead 768-vector per block. Removing them is free at one expert.

Why keep the second FFN at all: it is read, it is 85M of real capacity, and deleting it
now would change the function of a checkpoint that 38,000 steps have shaped. But it is a
second FFN, and the next run should say so with `ffn2`, not `moe`.

If the next model does not want 2× FFN FLOPs, the parameter-equal alternative is one
FFN at `d_ffn=6144`. That is a different function (one nonlinearity instead of two) and
this repo has no measurement separating them; pick it explicitly, do not inherit it.

## 4. The test that keeps it visible

`tests/test_router_inert.py`, two tests on a one-expert `MoEFFN`:

- `test_one_expert_topk_weight_is_exactly_one_after_a_balance_step`: the router logits
  have nonzero spread, the top-1 weight is exactly 1.0, the chosen id is 0, and a
  `update_balance()` step does not change the weight.
- `test_router_weights_cannot_change_the_output_and_receive_no_gradient`: the output
  is bit-identical after `router.weight ~ N(0, 10²)`, `router.weight.grad` is `None`
  after one backward (the one-expert fast path keeps the router out of the graph; the
  pre-fast-path gradient was exactly zero), and the chosen expert's parameters do
  receive a nonzero gradient (so the missing gradient is not vacuous).

The second assertion is the one that cannot be fooled. A contrast run with
`experts=2, top_k=2` on the same module gives weights that are not 1.0, an output that
changes with the router, and 128 nonzero router gradient entries. If a future edit gives
the one-expert router a live path (a learned scale on the expert output, a residual
gate), the bit-identity fails and the config must be decided, not inherited.

A counter firing was never the evidence here. The absent gradient is.

## 5. Hand-computed parameter counts

Every place a count is written by hand instead of summed from the built model:

| place | what it says | status |
|---|---|---|
| `configs/train138m.toml:8-11` | `4*768^2 + 3*768*3072` per layer, total `~ 138,412,032` | stale: one FFN per block and a 25,165,824 dense embedding. Measured build: 191,351,292 (+52,939,260). The embedding is factored (4,292,608) and there are two FFNs. |
| `configs/cont_v1.toml:11` | `21.7 tok/param at 138,412,032 params` | corrected in place 2026-12-10: `9.9 tok/param at 191,351,292 params` |
| `train-frozen/configs/cont_v2.toml:11` | same line | live run, frozen on purpose; do not edit |
| `research/AGENT-SIZE.md:7,24` | `138.4M` for the 6·N·rate FLOP and Chinchilla figures | stale by 38% |
| `research/BEAT-SMOLLM.md:34` | `138.4M` in the parameter comparison | stale |
| `research/FEWER-TOKENS-BETTER.md:7,19` | `138M` in the FLOP and optimum arithmetic | stale |
| `tests/test_declared_params.py:25` | `MEASURED = 191_351_292` | correct, and the guard that pins the build |

Tools are honest:

- `tools/plan_model.py:55-66` builds on `meta` and sums `model.parameters()`. Its
  `active = total − (experts − top_k) * per` assumes equal expert size; at
  `experts = top_k = 1` the subtraction is zero and the result is right.
- `tools/convert_tsct.py:74`, `tools/adaptive_bench.py:164`,
  `tools/decode_bench.py:282`, `tools/fact_store_experiment.py:473` all sum from the
  constructed module.
- `tools/graph_arms.py:53`, `tools/fuse_probe.py:42`, `tools/fuse_attrib.py:111` compute
  FLOPs and block applications by hand, not parameter counts.
