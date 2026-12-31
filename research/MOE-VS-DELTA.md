# MoE vs widened dense vs dense+DeltaExperts at 191M — audit + queued 800-step arms

2026-12-12. No production source edited. Variant configs:
`runs/moe_vs_delta/{a,b,c}.toml` (out dirs `runs/moe_vs_delta/{a,b,c}/`).
Builds and grad probes ran on CPU. Training did **not** run: at queue start
(00:50 +03) the RTX 5070 Ti held 11.0 GiB at 90% util under five other jobs
(step_jepa2/litmatch/loop_inject protos, 22-28 min elapsed); after the 10-min
queue-wait (01:00) it still held 11.4 GiB at 66%. No process was killed.
Section 4 gives the exact queued commands; every BPB cell below is QUEUED,
not measured. The recommendation in section 5 is provisional for that reason.

## 1. Audit

### MoE path (arm A)

- `src/dormouse_train/model/moe.py:65` — shared expert is a full `SwiGLU`
  when `shared` is set; `:66-68` — `experts_list` is a `ModuleList` of full
  `SwiGLU`s, one per expert, all at `d_ffn`; `:69-70` — router is
  `Linear(d_model, experts, bias=False)`, init N(0, 0.02²).
- `moe.py:111-145` forward: `weights, chosen = softmax(logits).topk(top_k)`
  (`:115-117`), then `weights /= weights.sum` (`:118`). With
  `experts=top_k=1` the softmax is the constant 1.0, so the combine weight
  is exactly 1.0 and `router.weight.grad` is identically 0 — the proof and
  measurements are in `research/ROUTER-INERT.md` (§1-2, tests in
  `tests/test_router_inert.py`), re-confirmed by the probe in §3 below.
  The second inert path is `update_balance` (`moe.py:92-109`): load is 1.0
  on the single expert, so `balance_bias` never moves.
- `src/dormouse_train/model/block.py:162-173` — `if config.moe_experts:`
  builds `MoEFFN(d_model, d_ffn, experts, top_k, shared, dispatch,
  capacity)`; else (`:175-181`) a single dense `SwiGLU` at
  `rank=ffn_tsct_rank`. Block forward `:251` is `x + mlp(norm2(x))`: the
  shared and routed SwiGLUs read the same normed input and their outputs
  add in parallel (`moe.py:125-138`), they are not sequential.
- Dispatch in arm A is `capacity` (`moe.py:155-197`): sort assignments,
  read a fixed slot count per expert. At one expert it sorts one bucket
  every step for no routing benefit (`ROUTER-INERT.md:38-40`).
- Arm A numbers: 12 blocks × 2 SwiGLU(768→3072) = 169,878,605 mlp params
  (88.8% of the model), routers 9,216. `ffn_tsct_rank` is dead in this
  branch: `MoEFFN` takes no rank argument (`moe.py:37-49`).

### Delta path (arm C)

- `src/dormouse_train/model/delta.py:47-49` — `DeltaExperts` is one
  model-level module: `router = Linear(d_model, experts, bias=False)`,
  `down[E, d_model, rank]`, `up[E, rank, d_model]`. Init (`:50-52`) is
  `down ~ N(0, 0.02²)`, `up ~ N(0, (0.02/√rank)²)`; the `:40` docstring
  "branches start at zero" is stale against the code.
- `delta.py:54-69` forward: softmax → top-k, **without** renormalisation
  (arm A's `moe.py:118` renormalises; delta uses the raw top-1
  probability as the gate, typically ≪1 at init). The down-projection is
  computed for **all** experts (`einsum "bsd,edr->bse r"`, `:63-65`), then
  the picked expert's low vector is gathered and up-projected (`:66-68`).
  So per-token cost is O(E·d·r) whether or not the expert is picked.
- `delta.py:72-76` `load_balance_loss` (Switch-style) is appended to the
  loss at `model/model.py:912` with coeff `delta_balance` (default 0.01,
  `config.py:180`). It touches only the router probabilities.
- Placement: built once at `model.py:224-228`
  (`self.experts = DeltaExperts(...) if config.delta_experts`), applied
  once in `_tail` (`model.py:902-913`): after the whole block stack,
  `h = h + correction`, then final norm, then head. It is not per-block.
  Both loop and scan paths share `_tail` (`model.py:903-908`).
- Grad flow: correction path gives router grad through the prob gate
  (`delta.py:62`), down/up grads only for picked experts (gather,
  `:66-67`); aux path gives router grad through probabilities. Probe in
  §3 confirms both. Delta params are plain `nn.Parameter`s — never
  ternarised (`native_ternarize` runs only inside `Block`,
  `block.py:211-213`), so export bytes per param differ from the ternary
  body even at equal param counts (not measured here).

### Configs (exact values)

| key | `configs/train138m.toml` (191M) | `configs/production.toml` |
|---|---|---|
| layers / d_model / d_ffn | 12 / 768 / 3072 (`:18-23`) | 3 / 768 / 3072 (`:9-14`) |
| `ffn_tsct_rank` | 0 (`:34`) | 256 (`:28`) |
| `moe_experts` / `moe_topk` / `moe_shared` / `moe_dispatch` | 1 / 1 / 1 / capacity (`:35-38`) | unset → 0 / 2 / 1 / eager (`config.py:122,133,135,128`; `config_load.py:182-184`) |
| `delta_experts` / `delta_rank` | unset → 0 / 32 (`config_load.py:449-452`) | 32 / 32 (`:47-48`) |
| `delta_topk` / `delta_balance` | unset → 1 / 0.01 (`config_load.py:453-455`) | unset → 1 / 0.01 |
| `embed_rank`, `weight_qat` | 128, ternary_native (`:33,29`) | 128, ternary_native (`:8,22`) |
| `lowbit_mode` / `activation_store` | nvfp4 / bf16 (`:30,45`) | off / fp4 (`:26-27`) |
| train lr / warmup / eval_every | 1e-5 / 0.02 / 200 (`:59-66`) | 6.25e-5 / 0.01 / 100 (`:59-65`) |

## 2. Equal-param variants (built on CPU, `sum(p.numel())`)

Skeleton for all three arms is `train138m.toml` verbatim except the FFN
keys below. Train recipe for the queued runs is the production short-run
recipe (as in `research/RANK-CHOICE.md:70-77`): lr 6.25e-5 WSD, warmup 1%,
seed 7, batch 1 × seq 2048 × pack 4 = 8,192 tok/step, eval_batches 8,
grad checkpoint + cuda_graph on, param_clip 4.0/0.99, weight_average
0.995 from 0.5, grad_clip 1.0 — with `eval_every=200`, `ckpt_every=800`,
`min_lr_ratio=0.1`, `shadow_dtype=bf16`, `optimizer=adamw8bit` kept from
train138m. `ffn_tsct_rank=0` in all arms (production's 256 is a different
FFN parameterisation and is dead in arm A's branch anyway).

| arm | FFN subsystem | total params | Δ vs A | mlp (12 blocks) | delta module |
|---|---|---:|---:|---:|---:|
| A control | shared SwiGLU 3072 + 1 routed SwiGLU 3072 + router, per block | 191,351,292 | — | 169,878,605 | 0 |
| B widened dense | single SwiGLU 6144 per block (`3·768·6144` = 2×3072) | 191,342,032 | −9,260 (−0.005%) | 169,869,345 | 0 |
| C dense + delta | single SwiGLU 3072 per block + `DeltaExperts(E=256, r=216, topk=1)` once after stack | 191,538,640 | +187,348 (+0.098%) | 84,934,689 | 85,131,264 |

All within ±2%. Arm A reproduces the measured 191,351,292 in
`ROUTER-INERT.md` and `tests/test_declared_params.py`.

Delta sizing: arm C must replace the second FFN stack
(84,934,656 params) plus 12 MoE routers (9,216) = 84,943,872.
Delta params = `2·E·768·r + 768·E`. Grid search over
E ∈ {32,64,128,256,512,1024}, r ∈ {32,54,64,108,128,216,256,432,864,1728}
— every exact match has E·r = 55,296:

| E × r | delta params | Δ vs target | note |
|---|---:|---:|---|
| 32 × 1728 | 84,959,232 | +15,360 | r > d_model, not low-rank |
| 64 × 864 | 84,983,808 | +39,936 | r > d_model |
| 128 × 432 | 85,032,960 | +89,088 | r = 56% of d_model |
| **256 × 216 (chosen)** | **85,131,264** | **+187,392** | r = 28% of d_model |
| 512 × 108 | 85,327,872 | +384,000 | r = 14% of d_model |
| 1024 × 54 | 85,721,088 | +777,216 | router alone 786,432 |

Chosen 256×216 is the middle of the exact-product family: total built
Δ +0.098% vs A. Factorisation does not change the cost: E·r is fixed at
55,296 by the param target, so the [8192 tokens × E × r] activation
(453M elements per step at pack 4) and the all-experts down-projection
FLOPs are identical for every row of the grid. Only gathering before the
down-projection (a code change, out of scope here) would change that.

## 3. Grad probes (CPU, one backward, tiny batch [1, 64], untrained models)

- A: router.weight.grad norm 0.0 in 12/12 blocks (exact, not small);
  shared-expert grad min-norm across blocks 4.79, routed-expert min 5.16,
  so the zeros are not vacuous. Block 0 `expert_hits` = [64]: every token
  on expert 0.
- B: block 0 mlp parameter grad norms all nonzero (min 4.41).
- C: delta router grad norm 1.32e-3 with 196,608/196,608 entries nonzero;
  down 6.43e-3, up 9.55e-2. Re-run with `delta_balance=0` (probe only):
  router grad still 4.80e-4 nonzero, down/up unchanged — the correction
  path alone trains the router, so the mechanism is not decoration.
  But its grad scale is ~3 orders of magnitude below FFN grads (~5), and
  on 64 random tokens only 11 of 256 delta experts were ever picked
  (top expert 19/64).
- Probe losses 10.83 (A) / 10.95 (B) / 10.94 (C) on an untrained random
  batch: sanity only, not a quality signal at 64 tokens.

## 4. Queued training — not run, GPU never freed

Recipe: production short-run (lr 6.25e-5 WSD, warmup 1%, seed 7,
batch 1 × seq 2048 × pack 4 = 8,192 tok/step, 800 steps = 6,553,600
tokens/arm, eval_batches 8, eval_every 200, grad checkpoint +
cuda_graph on) on the train138m skeleton; configs
`runs/moe_vs_delta/{a,b,c}.toml`.

Exact queued commands:

```
cd /home/sehaxe/dormouse2/train
for a in a b c; do uv run --no-sync python -m dormouse_train.cli train --config runs/moe_vs_delta/$a.toml --steps 800; done
```

Eval rows journal at done=200/400/800 (journal step = done−1, i.e.
199/399/799); read `bpb`, step `tok_s`, eval `peak_gib` from
`runs/moe_vs_delta/{a,b,c}/run.jsonl`. Prior context only: the live
train138m journal runs ~25k tok/s at this size — not a measurement of
these arms.

Queue attempts, nothing killed:

- 00:50–01:00 (+03): 11.0 GiB used / 90% util at start, 11.4 GiB / 66%
  at the 10-min stop.
- 01:01–01:16 (+03), second attempt: polled every 60 s for ≥8 GiB free
  (used ≤ 8,111 MiB of 16,303). Never reached. Used MiB trace:
  11428, 13858, 11684, 11695, 11595, 11492, 10275, 10720, 11556, 14789,
  14543, 11311, 9852 (peak free 6,451 MiB at 01:13), 10097, 11475, 14679.
  At 01:16: 14,661 MiB used, 100% util. Holders throughout: two
  `step_jepa2_action_test` jobs (3,144 MiB each; 47 min elapsed at
  01:16), `litmatch_proto jepa` (1,890 MiB, 42 min), `loop_inject_proto`
  (630 MiB, 41 min); transient `pytest test_fp4_pair_pack` (330 MiB),
  a litmatch tape job (1,184 MiB, finished inside the window), and a
  new 4,576 MiB job present at 01:16.

No arm started: `runs/moe_vs_delta/` still contains only the three
toml files, no journals. Arm C peak VRAM / OOM is therefore still
unknown; when it runs, do not shrink the batch to fit — a C OOM at
production batch is itself the decision datum.

## 5. Recommendation (provisional — BPB unmeasured)

Pre-stated rule: pick by BPB@800 at equal params; tie within 0.01 →
simpler; MoE A only if it wins by >0.01 BPB; delta C only if it beats
both. With no BPB measured, the provisional pick is **B, widened dense**:

1. A is B's param twin plus a router proven inert (grad exactly 0,
   100% expert 0) and capacity-dispatch overhead. A's only possible edge
   is two nonlinearities instead of one — unmeasured, and it must clear
   +0.01 BPB to survive. If it does, keep the two FFNs as a routerless
   `ffn2` per `ROUTER-INERT.md` §3, not as MoE.
2. C's param-matched form is strained: E·r = 55,296 in a single
   post-stack correction, raw-probability (unnormalised) gating, grads
   ~1e-3–1e-2 vs FFN ~5, and an all-experts einsum whose activation does
   not shrink under any factorisation. Production delta (32×32, 1.6M
   params) is a cheap add-on, a different and smaller intervention —
   it is not evidence for the 85M-param form.
3. B changes nothing else in the skeleton, has no dead parameters, and
   its grads are ordinary FFN grads.

This flips only on the queued numbers: A wins by >0.01 → two-FFN;
C beats both at 800 (and fits) → delta; otherwise B stands.

## 6. Run 2 results: A/B measured, C fixed and queued again

Arms A and B ran (800 steps, same protocol; journals
`runs/moe_vs_delta/{a,b}/run.jsonl`, eval step = done−1):

| arm | BPB@200 | BPB@400 | BPB@600 | BPB@800 | peak_gib (eval) | wall (journal t span) |
|---|---:|---:|---:|---:|---:|---:|
| A MoE 1+1 | 3.8130 | 3.6766 | 3.3108 | **3.6053** | 3.036 | 273 s |
| B dense 6144 | 3.4395 | 3.7045 | 3.2922 | **3.1078** | 3.066 | 258 s |

B beats A by 0.4975 BPB@800, far past the 0.01 rule: A is out.

Arm C failed instantly on the file budget (90 MB): computed 203.6 MB.
Diagnosis verified in code: `DeltaExperts.down/up` were plain 3-D
`nn.Parameter`s (`model/delta.py:47-49` pre-fix) read raw by einsum;
`native_ternarize` ran only inside `Block` (`model/block.py:212-214`)
and swaps only `nn.Linear`, while `DeltaExperts` is model-level
(`model/model.py:225-229` pre-fix); `model/bits.py` bucketing recognised
low-rank factors only by `.u`/`.v` names and 2-D tensors as ternary, so
the 3-D factors priced at 16-bit `other`: before, `ternary=102,250,496`,
`low_rank=0`, `other=84,995,536` (of which down+up = 84,934,656),
`file_size_mb = 203.631`.

Fix (no commit):

- `model/delta.py`: under `weight_qat="ternary_native"` with
  `factor_bits=2`, each expert's factor slice gets its own threshold
  (absmean, or the Gaussian boundary in gaussian mode) and its own
  learnable scale `[E, 1, 1]` sized to restore that expert's RMS
  (`_expert_codes`/`_expert_scale`); the forward reads
  `cached_ternarized` codes, never the shadow. The router swaps to
  `NativeTernaryLinear`. At `factor_bits=4` (or `int4_native`) the
  factors read per-row INT4 as `NativeFactorLinear` does. Dense arm
  unchanged. `down`/`up` keys unchanged in every arm; new keys are
  `experts.down_scale`, `experts.up_scale`, `experts.router.scale`.
- `model/quant.py`: `_TernarySTE` and `scale_grads` now reduce the
  scale gradient to a broadcast scale shape (`_sum_to_shape`), and a
  slot may register its own code builder (`_register(..., codes_fn=)`)
  used by `cached_ternarized`, `prepare` and `scale_grads`. Scalar-scale
  slots are unchanged.
- `model/bits.py`: `experts.down`/`experts.up` bucket as `low_rank`
  (priced at `factor_bits`); the `[E, 1, 1]` scales stay in `other`.
- `model/model.py`: passes `weight_qat`/`factor_bits` to `DeltaExperts`.

After: `ternary=102,250,496`, `low_rank=84,934,656`, `other=61,393`
(norms, scales, conv), `file_size_mb = 50.54` ≤ 90 MB budget. Remaining
16-bit tensors are only norms/scales/biases (61,393 params, ~0.12 MB);
nothing else is unquantized in the delta path.

Tests: `tests/test_delta_ternary.py` (9 tests: per-expert code read
parity, threshold isolation, shadow-scaling invariance, STE grads to
router/factors/scales, deferred `scale_grads` parity, int4/dense arms,
checkpoint round-trip + dense→ternary missing-key set, model loss +
STE counter, file-size manual accounting + arm-C-under-budget).
Run with `test_quant.py`, the adaptive delta tests and `test_loops.py`:
72 passed. `test_bits.py`/`test_config_budget.py`/`test_checkpoint.py`
pass; `test_flipopt.py::test_the_adamw_arm_matches_torch` failed on
CUDA OOM while other agents held the card (environmental, rerun queued
with the training slot). Ruff and mypy clean on touched files.

Flagged, not changed: the up-projection einsum
(`delta.py`, `bsr,erd->bsd`) sums over the expert axis, so every
token's picked low vector is multiplied by the sum of all experts'
`up` matrices, and `up` receives gradient for every expert on every
token (measured: all 256 experts nonzero `up` grad on 64 tokens, while
`down` grads touch only the 2 picked experts). Ternarizing does not
change that semantics; judging C as-is is the point of the arm.

Arm C training: NOT run. Queue polls 15:24–15:45 (+03) never saw
the card idle (11–14 GiB used at 99–100% util; the budget-gate fix
was verified on CPU in the meantime, file size 50.54 MB ≤ 90 MB).
At 15:45 the memory freed to 5,542 MiB used, but the launch was
refused by the GPU lock (`train/gpulock.py`): pid 3670090
(`configs/looprt_deep.toml`, claimed 15:37) holds one-card-one-job.
That run is 8,000 steps (65,536,000 tokens); at step 1,029 after
9.4 min it needs roughly 55 more minutes, past this task's budget.
Nothing was killed and `DORMOUSE_ALLOW_SHARED=1` was not used
(serialization was explicit). `runs/moe_vs_delta/c/` is still
empty — no journal, no checkpoint. C BPB@800, peak VRAM and wall
remain unmeasured; the command does not change:

```
cd /home/sehaxe/dormouse2/train
uv run --no-sync python -m dormouse_train.cli train --config runs/moe_vs_delta/c.toml --steps 800
```

Recommendation update pending C: B (3.1078) beats A (3.6053) by
0.4975, so B stands unless C beats 3.1078 at 800 steps and fits.
...[truncated 5916 chars]
## 7. Arm C measured on GPU1 (RTX 5060 Ti): B stands

2026-12-12, GPU1 only (`CUDA_VISIBLE_DEVICES=1`, 27 MiB idle before
each run; tok/s below are GPU1 numbers, not comparable to GPU0 A/B).

Budget re-verified on the current tree before training: C builds at
191,539,153 params (doc §2 said 191,538,640; +513 = `down_scale`/
`up_scale` 512 + router scale), buckets `ternary=102,250,496`,
`low_rank=84,934,656`, `other=61,393`, `file_size_mb=50.54` <= 90 MB
(trainer gate replica, CPU build). `tests/test_delta_ternary.py`:
9 passed. Seed 7 in all three arm configs (same `TokenBin` seed
mechanism as A/B).

First launch (config verbatim, `cuda_graph=true`) died before step 0:
exit 139 at 18:43:14 +03, kernel `Xid 31, MMU Fault ... FAULT_PDE
ACCESS_TYPE_VIRT_READ` (pid 33256, `libcuda.so` segfault), journal
held only `start`+`code_identity`. GPU1 handle recovered immediately
(`nvidia-smi` ok, 27 MiB). One bounded eager probe (3 steps,
`cuda_graph=false`, separate out) then ran clean at ~14.8k tok/s, so
the crash is graph-capture x delta-ternary, not the card. The full
800-step run below is therefore eager on GPU1 (only deviation from
A/B, whose GPU0 runs used graph); the crashed journal was moved
aside to `/tmp/opencode/g1_c_dw/c_graphcrash_run.jsonl` per the
trainer's own preflight escape.

| arm | BPB@200 | BPB@400 | BPB@600 | BPB@800 | peak GiB | wall | tok/s median |
|---|---:|---:|---:|---:|---:|---:|---:|
| A MoE 1+1 (GPU0) | 3.8130 | 3.6766 | 3.3108 | 3.6053 | 3.036 | 273 s span | 26,248 (GPU0) |
| B dense 6144 (GPU0) | 3.4395 | 3.7045 | 3.2922 | **3.1078** | 3.066 | 258 s span | 28,338 (GPU0) |
| C delta 256x216 (GPU1, eager) | 7.3285 | 4.4920 | 3.7634 | **3.5774** | 3.734 | 461 s span (470 s process) | 14,764 (GPU1) |

Eval step = done-1 (199/399/599/799), read from journal `bpb`/
`peak_gib`; journal `runs/moe_vs_delta/c/run.jsonl`.

Verdict (pre-declared rule, thresholds unmoved): C 3.5774 > B
3.1078 + 0.01 by 0.4697, so **B stands (widened dense)**. C also
trails badly early (7.3285 @200 vs B 3.4395) and only reaches A's
level by 800 (A 3.6053). Caveat stated, not used to move the
goalposts: C ran eager on a different card than graph-on GPU0 A/B;
the 0.47 gap is far larger than the same-device noise seen in
`SPEED-100K.md`, but the comparison is cross-device as run.

Commands (GPU1 pinned, per-device claim
`DORMOUSE_GPU_CLAIM=/tmp/opencode/g1fix/gpu1.holder`):

```
cd /home/sehaxe/dormouse2/train
CUDA_VISIBLE_DEVICES=1 uv run --no-sync python -m dormouse_train.cli \
  train --config runs/moe_vs_delta/c.toml --steps 800   # graph attempt: Xid 31, exit 139, 0 steps
CUDA_VISIBLE_DEVICES=1 uv run --no-sync python -m dormouse_train.cli \
  train --config /tmp/opencode/g1_c_dw/c_eager.toml --steps 800  # only cuda_graph=false differs
```

No commit. The graph-capture x delta failure is open: C cannot run
under `cuda_graph=true` until that path is fixed; eager is the
workaround used here.
