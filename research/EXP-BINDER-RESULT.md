# EXP-BINDER-RESULT — L3 Binder (VSA) layer screen

Date: 2026-12-21. Worktree: `/home/sehaxe/dormouse2/wt-v3` (HEAD `ed9e76d`, no commits made).
Files: `tools/binder_screen.py` (standalone prototype), `research/binder_lm_baseline.json`,
`research/binder_lm_binder.json`, `research/binder_role_baseline.json`,
`research/binder_role_binder.json`.

**VERDICT (v1): FAIL / DROP Binder layer (VSA) for the L3 gate.**
**Follow-up Binder v2 is appended at the bottom: role gate PASS, LM gate still FAIL.**
Gate: `BPB_binder <= BPB_baseline - 0.02` at equal FLOPs AND role-task > baseline.
Measured at equal params/FLOPs:
- LM heldout BPB at 3000 steps: baseline `1.9933`, binder `2.9174` (binder is `+0.9241` WORSE).
- Role-binding accuracy at 10000 steps: baseline `1.0000`, binder `0.9614` (binder lower at every
  checkpoint; at 2000 steps baseline `0.9807` vs binder `0.2534`).

## Implementation

`tools/binder_screen.py`: standalone PyTorch, no engine imports. Both arms use the same backbone:
token embedding + learned absolute positional embedding, pre-RMSNorm, GELU MLP, final RMSNorm,
tied output head.

- **baseline** block: causal multi-head self-attention via
  `F.scaled_dot_product_attention(is_causal=True)` + residual + MLP.
- **binder** block: HRR in rFFT domain. From normalized hidden `h`:
  `role = L2norm(W_r h)`, `value = L2norm(W_v h)`, `query = L2norm(W_q h)` (all `d -> D`);
  `bind_t = rfft(role_t) * rfft(value_t)`;
  `state_t = decay * state_{t-1} + bind_t` with learnable per-frequency real decay, initialized
  `sigmoid(4.0) = 0.982`;
  `read_t = irfft(conj(rfft(query_t)) * state_t)`; `RMSNorm(read) -> Linear(D,d)` cleanup;
  residual; MLP. No softmax over history; state is `D/2+1` complex frequencies (`D=2048` LM,
  `D=256` role).
- The recurrence is computed by a chunk-32 prefix scan; checked against the sequential loop in
  float32 at `T=256` (`max_abs_err = 1.066e-6`).
- Equal-compute matching is analytic MACs/token (counted below; includes causal average keys,
  FFT `~5*D*log2(D)` MACs, complex pointwise bind/unbind, tied head). Params are also matched
  within 4%.

## 1. Byte LM screen (20M scale)

Data: `/home/sehaxe/dormouse2/train/data-bytes-v3/train.bytes`, random windows `T=256`,
batch 32 = 8192 bytes/step, 3000 steps = 24,576,000 bytes seen. Heldout:
`eval-contract-heldout.bytes`, 2351 non-overlapping 256-byte windows = 601,856 bytes.
AdamW lr 3e-4, betas (0.9,0.95), wd 0.01, 100-step warmup + cosine to 0.1x, grad clip 1.0,
fp32, seed 0. No checkpoints written.

Commands (GPU, sequential):

```
.venv/bin/python tools/binder_screen.py lm --arm baseline --steps 3000 --batch 32 --lr 3e-4 \
  --log-every 500 --eval-at 1000 2000 3000 --out research/binder_lm_baseline.json
.venv/bin/python tools/binder_screen.py lm --arm binder --steps 3000 --batch 32 --lr 3e-4 \
  --log-every 250 --eval-at 1000 2000 3000 --out research/binder_lm_binder.json
```

Matched config and cost (from JSON / stdout):

| arm | config | params | analytic MACs/token |
|---|---|---:|---:|
| baseline | 4L, d=512, 8 heads, mlp=3584 | 19,141,120 | 19,531,776 |
| binder | 4L, d=512, D=2048, mlp=512 | 19,153,412 (+0.06%) | 19,505,152 (-0.14%) |

Heldout BPB (`ce_nats` in parentheses; ppl = exp(ce)):

| step | baseline BPB | binder BPB | binder - baseline |
|---:|---:|---:|---:|
| 1000 | 2.4755 (ce 1.7159, ppl 5.562) | 3.2511 (ce 2.2535, ppl 9.521) | +0.7756 |
| 2000 | 2.1057 (ce 1.4595, ppl 4.304) | 3.0269 (ce 2.0981, ppl 8.151) | +0.9212 |
| 3000 | 1.9933 (ce 1.3817, ppl 3.981) | 2.9174 (ce 2.0222, ppl 7.555) | +0.9241 |

Binder layer-0 decay mean stayed near init: `0.9812 -> 0.9805 -> 0.9803`. Train CE at 3000 was
`1.3228` (baseline) vs `1.9133` (binder), so the gap is capacity/optimization of the block, not an
eval-only artifact. Gate threshold was `<= 1.9733`; binder missed by `0.944` BPB. **LM gate FAIL.**

## 2. Role-binding task (one-shot association)

Task: multi-query associative recall, no answers fed as input (teacher-forced answer tokens were
removed after a preliminary run showed the model could use the elimination shortcut: answering all
n roles with answers in context yields chance `1/4+1/3+1/2+1 = 0.52`).
Tokens: `[r1,v1,...,r4,v4,SEP,q1,q2,q3,q4]`, 4 distinct roles from 32-role vocab, 4 distinct values
from 32-value vocab (disjoint IDs, `SEP`); all 4 roles queried in random order; target is each
query's paired value read directly from the output at that query position. Sequence length 13,
chance 0.25. Train 10,000 steps, batch 64 episodes (2.56M answer predictions), AdamW lr 1e-3,
cosine to 0.1x, seed 0. Eval uses 1024 fresh episodes per checkpoint (plus OOD n=8 note below).

Commands (GPU, sequential):

```
.venv/bin/python tools/binder_screen.py role --arm baseline --steps 10000 --batch 64 --lr 1e-3 \
  --log-every 1000 --eval-at 1000 2000 4000 6000 8000 10000 --out research/binder_role_baseline.json
.venv/bin/python tools/binder_screen.py role --arm binder --steps 10000 --batch 64 --lr 1e-3 \
  --log-every 1000 --eval-at 1000 2000 4000 6000 8000 10000 --out research/binder_role_binder.json
```

Matched config and cost (2 layers, d=128, 4 heads, seq_len=13):

| arm | config | params | analytic MACs/token |
|---|---|---:|---:|
| baseline | mlp=512 | 408,320 | 405,120 |
| binder | D=256, mlp=224 | 392,706 (-3.8%) | 408,704 (+0.9%) |

Heldout accuracy (1024 episodes = 4096 answer predictions):

| step | baseline acc | binder acc |
|---:|---:|---:|
| 1000 | 0.2498 | 0.2439 |
| 2000 | 0.9807 | 0.2534 |
| 4000 | 0.9929 | 0.7192 |
| 6000 | 0.9998 | 0.8430 |
| 8000 | 1.0000 | 0.9146 |
| 10000 | 1.0000 | 0.9614 |

The binder does learn the task (above 0.25 chance from 4000 steps, 0.961 at 10k), so the HRR
bind/unbind/cleanup path is functional, but it is ~3-4x slower in sample efficiency than attention
and is below baseline at every checkpoint. OOD n=8 queries (seq len 25, beyond training positions)
at 10000: baseline 0.5134, binder 0.1748; reported as diagnostic only, not part of the gate.
**Role gate FAIL (binder not above baseline).**

## Diagnosis: why the idea fails here

1. **No local causal mixing / previous-token path.** The binder layer projects only the current
   position's hidden `h_t` (plus the decayed global state read) into role/value/query. In the role
   task, a value token cannot see the preceding role token without relying on a learned
   constant-direction exponential moving average through the state; this is why pure binder takes
   4000 steps to leave chance while causal attention learns role matching by 2000 steps. A hybrid
   with a causal depthwise conv / token shift (or interleaved short attention) is the minimum
   change that could give the VSA memory adjacent-pair access; this screen does not test that
   different mechanism.
2. **State compression vs full attention.** At D=2048 the binder state is ~2050 real degrees of
   freedom vs attention's full per-position cache; under equal params/FLOPs the 19.1M binder layer
   spends 4.19M params/layer on projections+cleanup and only mlp=512 (vs baseline mlp=3584), and
   still trails by ~0.92 BPB at 3000 steps with the gap flat/slightly widening
   (+0.78 -> +0.92 -> +0.92). Reaching D=8192 would multiply projection FLOPs 4x and force even
   smaller MLP at equal compute, so scaling D is not a cheap rescue.
3. Cleanup was a linear layer (allowed by spec); cosine-dictionary cleanup was not tested, but
   train loss is already much worse, so cleanup alone is unlikely to close the gap.

## Risks / limits

- One seed per arm, single byte-level LM size (19.1M, bottom of the 20-40M band), 3000 LM steps
  (within the 1000-4000 screen range), D=2048 (bottom of 2048-8192).
- Role model is a small 0.4M 2-layer probe, not the 20M LM; it is a mechanism test.
- No checkpoints saved; JSON files contain full args, params, MACs/token, and eval arrays.
- GPU co-tenancy: RTX 5070 Ti 16GB had foreign wave jobs (`SG-Top1` configs ~5 GB, blockdiff)
  active; waited in 5-60 s loops, then ran our arms sequentially under the same co-tenant load.
  Wall times in JSON are therefore not clean isolated timings; both arms of each comparison ran
  under the same protocol and exact eval math.
- Verdict is DROP for this pure binder formulation. If revisited, test a hybrid with local causal
  convolution/token-shift or short sliding window, and report the hybrid separately.

---

## Binder v2 (follow-up, 2026-12-21)

Same worktree, same data/eval protocol, same baseline JSONs, seed 0, no commits, no checkpoints.
New modes added to `tools/binder_screen.py` (`--arm conv|mapbinder|mapbinder_noconv|hybrid|
hybrid_roll|parallel|parallel_roll`); old `baseline`/`binder` paths are unchanged.
New JSONs: `research/binder_v2_{lm,role}_<arm>.json`.

**VERDICT v2: role gate PASS (all v2 arms solve 1.000 by step 1000, faster than baseline, OOD
much higher); LM gate FAIL (best v2 hybrid is 2.2794 BPB vs baseline 1.9933, i.e. +0.2861 worse;
gate required <= 1.9733). Overall gate FAIL / DROP for the 20M byte LM; the role mechanism is fixed.**

### What was implemented

- `MAPBinderBlock` (MAP/VSA, no FFT): shared fixed bipolar codebook `(vocab+1, D)` seeded 12345;
  `role = codebook[prev_token_id]` (token-shift local role), `value = W_v * causal_local(h)`,
  `bind = role * value` elementwise, real-vector decay state scan, `query = codebook[token_id]`,
  `read = query * state`. Cleanup uses BOTH linear `D -> d` and a cosine dictionary (K=64 LM /
  K=32 role, learned keys/values, cosine softmax with learnable temperature). D=1024 LM, D=512
  role (parallel role probe D=256 to fit equal params).
- Local mixing: causal depthwise conv `k=4` (left-padded) before projections; `mapbinder_noconv`
  removes conv but keeps the token-shift role codebook. Positional binding check: `pos_bind=roll`
  adds a cyclic-roll positional memory channel (`roll(base, pos) * value` stored; query
  `roll(base, pos-1)` reads previous position); tested on role as `hybrid_roll`.
- Hybrids: `hybrid` = interleaved `[attn, map, map, map]` LM / `[attn, map]` role (1 attention
  layer + binder layers); `parallel` = attention + MAP binder in parallel inside every layer,
  sharing conv/norm/MLP. `conv` = attention blocks + causal conv, no binder (control).
- Params/analytic MACs/token matched within ~2% of baseline in every arm (tables below).

### LM screen (3000 steps, batch 32, T=256, 24,576,000 bytes, heldout 601,856 B)

Commands: same CLI as v1 with `--arm <arm> --steps 3000 --batch 32 --lr 3e-4 --eval-at 1000
2000 3000 --out research/binder_v2_lm_<arm>.json` (log files `/tmp/opencode/v2_lm_<arm>.log`).

| arm | params | MACs/token | BPB@1k | BPB@2k | BPB@3k | delta vs baseline@3k |
|---|---:|---:|---:|---:|---:|---:|
| baseline (v1 JSON) | 19,141,120 | 19,531,776 | 2.4755 | 2.1057 | 1.9933 | 0 |
| conv-only (attn+conv) | 19,149,312 | 19,539,968 | 2.5565 | 2.1544 | 2.0322 | +0.0389 |
| mapbinder_noconv (binder-only, no conv) | 19,280,388 | 19,152,896 | 2.8864 | 2.6395 | 2.5468 | +0.5535 |
| mapbinder (binder+conv) | 19,288,580 | 19,161,088 | 2.8762 | 2.6211 | 2.5302 | +0.5369 |
| hybrid (1 attn + 3 map + conv) | 19,253,763 | 19,255,808 | 2.8051 | 2.4171 | 2.2794 | +0.2861 |
| parallel (attn + binder each layer + conv) | 19,026,436 | 19,425,280 | 2.6855 | 2.4314 | 2.3352 | +0.3419 |
| v1 FFT binder (reference) | 19,153,412 | 19,505,152 | 3.2511 | 3.0269 | 2.9174 | +0.9241 |

Best v2 LM is `hybrid` at 2.2794 BPB: MAP+conv improves over FFT v1 by 0.638 BPB, and the
1-attn+3-binder hybrid improves over binder-only by 0.251 BPB, but it is still +0.2861 worse
than baseline and misses the `<= 1.9733` gate by 0.3061 BPB. `conv-only` itself is +0.0389 worse
than baseline, so conv does not create headroom for binder. Binder decay means stayed ~0.979-0.980
(init 0.982); little adaptive forgetting. Train CE@3k: baseline 1.3228, hybrid 1.5440,
mapbinder 1.7012, parallel 1.5547, conv 1.3592.

### Role-binding screen (10,000 steps, batch 64, n_pairs=4, seq_len=13, heldout 1024 episodes)

Commands: `tools/binder_screen.py role --arm <arm> --steps 10000 --batch 64 --lr 1e-3
--eval-at 1000 2000 4000 6000 8000 10000 --out research/binder_v2_role_<arm>.json`.

| arm | params | MACs/token | acc@1k | acc@2k | acc@10k | OOD n=8@10k |
|---|---:|---:|---:|---:|---:|---:|
| baseline (v1 JSON) | 408,320 | 405,120 | 0.2498 | 0.9807 | 1.0000 | 0.5134 |
| conv-only | 409,344 | 406,144 | 0.9990 | 0.9993 | 1.0000 | 0.9272 |
| mapbinder | 407,298 | 402,560 | 1.0000 | 1.0000 | 1.0000 | 0.9990 |
| mapbinder_noconv | 406,274 | 401,536 | 1.0000 | 1.0000 | 1.0000 | 0.9998 |
| hybrid | 408,321 | 404,352 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| hybrid_roll (pos roll) | 408,321 | 406,400 | 1.0000 | 0.9995 | 1.0000 | 0.9849 |
| parallel | 402,178 | 400,000 | 1.0000 | 1.0000 | 1.0000 | 0.9976 |
| v1 FFT binder (reference) | 392,706 | 408,704 | 0.2439 | 0.2534 | 0.9614 | 0.1748 |

Role gate PASSES for every v2 arm: all reach 1.000 by step 1000 (baseline needs 2000 for 0.9807,
8000 for 1.0), and OOD n=8 is 0.927-1.000 vs baseline 0.5134. Token-shift role codebook plus
MAP unbind is the key fix; conv is not needed on the role task (noconv also 1.0 at 1k). Positional
roll check: `hybrid_roll` still 1.0 in-distribution but OOD 0.9849 < 1.0000 for no-roll, i.e. no
benefit from absolute cyclic-roll position channel; LM roll was not run.

### Why v2 still fails the LM gate

1. Attention+conv control already costs +0.039 BPB at equal FLOPs; adding MAP binder either
   replaces attention layers (`hybrid` +0.286) or shares the layer budget (`parallel` +0.342)
   and loses more than it gains. MAP binder is much better than FFT v1 (+0.39 BPB) but still a
   fixed-vector memory competing against full causal attention on byte prediction.
2. Token-shift + MAP solves role binding (pure association is a clean key-value lookup) but byte
   LM needs exact contextual computation, not just token-match memory; cosine dictionary cleanup
   and decay do not recover the gap at 19M/3000 steps.
3. Conv k=4 contribution on LM is small: mapbinder_noconv 2.5468 vs mapbinder 2.5302 (-0.0166),
   and on role zero (both 1.0).

### Not done / risks

- Not done: linear-only vs cosine-only cleanup ablation; LM positional-roll run; pure
  conv-only-without-attention/binder control; multi-seed runs; token-level (BPE) LM; D>1024.
- One seed per arm; extra conv/modules consume global RNG differently across arms, so init differs
  between arms (conv-only +0.039 may include seed/init noise; still far from gate).
- GPU co-tenancy: foreign `SG-Top1` job held ~6 GB for >2.6 h; initial check was 6535 MiB > 2500,
  waiting did not clear it; v2 arms ran sequentially under the same co-tenant load (~38 min total
  GPU active, <2 h budget). No foreign processes killed; no checkpoints; no commits.
