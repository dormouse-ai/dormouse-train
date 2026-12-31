# NO-BF16 census: FP4-default dtype elimination (train engine)

2026-12-12. Scope: `src/dormouse_train/**` ("engine src"). `tools/` and
`tests/` counted separately, never banned. CPU only; no src edits.

Owner hierarchy (final, supersedes all earlier amendments): **FP4 default**
for bulk storage; **INT8/FP8 secondary** (master, grads, states, scales that
need range); **BF16 rare ledgered exception**, target <0.1% of params
(<191,351 elems at 191,351,292 params); **FP32 storage banned** except
negligible scalars (≤1e6 elems/tensor ledger) and in-kernel registers
(`tl.float32` tiles); **FP16 banned outright**.

Deltas vs superseded versions, explicitly:

| version | rule | delta to final |
|---|---|---|
| FP8-ceiling (§25) | nothing above FP8 storage | bf16 ledger re-admitted for scale tensors FP8 measurably zeroes (probe §3); bulk targets move FP8→FP4 (6 sites, §9) |
| bf16-first (§42) | replace fp32 with bf16 | reversed: default is now FP4, bf16 only where FP8/FP4 insufficient on evidence |
| FP8-first (§47) | FP8 default, bf16 exceptions | 6 sites moved FP8→FP4 (§9); actstore scales FP8→INT8-scaled (FP8 scale zeroing measured); bf16 budget tightens <1%→<0.1% params |

Production shapes used for all element counts (verified this session by
instantiating `configs/train138m.toml` on CPU): 191,351,292 params / 395
tensors, `d_model=768, d_ffn=3072, vocab=32768, seq=2048, pack_docs=4`
→ **8192 tok/step**, 12 layers, block0 int4 + 11 ternary blocks,
`lowbit_mode=nvfp4`, `lowbit_backward=off`, `activation_store=bf16`
(train138m.toml:45), `shadow_dtype=bf16`, `optimizer=adamw8bit`,
`cuda_graph=true`, `weight_average=0.995` (EMA on).
T=8192: `[T,768]=6,291,456` elems, `[T,3072]=25,165,824`,
`[2048,32768]=67,108,864`, `[8192,32768]=268,435,456`.

## 1. Census (script-measured)

Audit: `tools/dtype_audit.py` (stdlib, tokenize-based code/comment split;
hot = per-step modules, rule in script docstring). Run output this session:

```
code hits: 324 (hot 285 / cold 39); non-code hits: 5   [tree dirty with concurrent work; counts drift ±10 between runs]
  fp32_storage     193        (hot 175 / cold 18)
  fp32_string        5
  fp32_register     53        (tl.float32 tiles: ALLOWED class, not banned)
  fp16              11        (hot 9 / cold 2)
  bf16              61        (hot 47 / cold 14)
  autocast_bf16      1        (graph.py:310; step.py:117-121 spans lines, counted at :119 under bf16)
gate (no allowlist): 271 unallowlisted banned hits, exit 1
```

Broad prose-inclusive counts (grep, for reference): bf16/fp16 tokens on
184 lines / 34 files; fp32 tokens on 250 lines / 50 files. Overlap: a line
can hit two classes (e.g. graph.py:310 hits bf16 + autocast_bf16).
`tools/`: 280 code hits (fp32_storage 239, bf16 28, fp16 6) — not banned,
reference/bench use only. `tests/`: 158 code hits — not banned.

Per-file code hits (top): optim/eightbit.py 31, eightbit_triton.py 20,
train/paramtail_triton.py 20, model/lowbit_mm.py 17, model/fp4_bwd.py 15,
optim/galore.py 15, optim/ternarymaster.py 13, optim/factored.py 12,
model/slots.py 11, model/actstore.py 10, model/decode.py 10,
model/kda.py 9, model/keystore.py 9, config_validate.py 8, model/packed.py 8,
optim/int8master.py 8. Full table: script `--json`.

Occurrence classes (bf16/fp16, from the 184-line broad dump):
autocast enabled ×2 (`train/step.py:117`, `train/graph.py:310`; five
`enabled=False` guards §6); `.bfloat16()/to(torch.bfloat16)` casts
(actstore.py:99,104; parallax.py:107; int8master.py:49; trainer.py:181
`model.to(torch.bfloat16)`); dtype gates (lowbit_mm.py:713, kda.py:429,
decode.py:54,296, parallax.py:31 `_KERNEL_DTYPES=(bf16,fp16)`);
config `shadow_dtype`/`activation_store` (config.py:85,554 — defaults
`bf16`/`fp32`, production toml pins bf16/bf16); checkpoint storage =
param dtype via `state_dict` (checkpoint.py:190, no explicit cast);
optimizer bf16 paths (eightbit.py:503,511,581,582,696 stochastic rounding;
eightbit_triton.py `round_bf16` :64,83,137,166-168,186,249,327,361;
paramtail.py:44 `_CODE={bf16:0,fp32:1}` + parmtail_triton bf16 pointers
:100,195,228-229); fp16 slots scales (slots.py:147,386,390,428,432);
test fixtures are in tests/ (158 hits, out of gate scope).

FP16 code sites (11, all →delete or →bf16/fp8 kernel): slots.py:147
(4,194,304-elem fp16 scale buffer, slots OFF in prod — slot_dim=0),
slots.py:386,390,428,432; decode.py:54,296 (inference guards);
kda.py:379,429; lowbit_mm.py:713 (lowbit input gate); parallax.py:31.

## 2. Hot-path replacement map (per big site)

Verdicts: FP4 = e2m1 packed (2/elem-byte) unless INT8/FP8 named secondary.
Traffic at prod shapes; "now" = production arm (autocast bf16, bf16 shadow).

| site file:line | tensor @prod | elems | now (bytes) | replacement | risk / evidence |
|---|---|---|---|---|---|
| train/trainer.py:181 + config.py:554 (shadow) | master params | 191,351,292 | bf16 382.7MB | **INT8 codes** (Tier-2 owns) | stochastic rounding from int8 states; existing int8master/ternarymaster arms. 2× saving, removes bf16 ulp freeze (config_validate.py:500) |
| grads (autograd, shadow dtype) | grad buffers | 191,351,292 | bf16 382.7MB | **INT8** (+fp8? no: int8 codes w/ per-param scale from gradclip ref) | gradquant.py:35 arm exists (int8+bf16 residual 3B/p today → int8-only w/ stochastic residual). Small grads underflow int8 linear scale: per-tensor scale required |
| train/ema.py:61 (EMA flat) | EMA copy | 191,351,292 | bf16 382.7MB; update traffic 3×382.7=1,148MB/step | **INT8-stochastic** (Tier-2) or drop EMA | FP4/FP8 impossible: per-step EMA delta =0.5% of value (decay .995) ≪ fp8 ulp 6.25% / fp4 ulp ~25% → frozen. Stochastic int8 rounding preserves expectation. Dropping EMA measured: +1.7% speed, −0.018 BPB (SPEED-100K.md) |
| lowbit_mm.py:414 `_dtype_codes` cache + :507 dx dense `g@code.to(bf16)` | code cache 187,043,584 weight-named elems; dx outputs ≈1.23B elems/step (ESTIMATE: FFN 905M + attn ~320M; 117 calls/step MEASURED) | bf16 374MB cache; dx write ≈2.46GB/step | **FP4 dx** (`_scaled_mm`, exists) — BLOCKED under graph (§8) | dx fp4 rel err 0.116–0.120 MEASURED (SPEED-100K G1). Graph segfault is the blocker, not precision |
| lowbit_mm.py:532 dw dense `g.t()@xf` (when dw off) | dt per proj ≤2,359,296; Σ≈187M/step | bf16 374MB/step write | **FP4 dw** (exists, 117/117 MEASURED when enabled) | dw rel 0.135 MEASURED. Deferred-scale stash fix proven (SPEED-100K later §). Prod default off = the bf16 residual |
| lowbit_mm.py:526 dw `out_dtype=fp32` | dt [3072,768] max | 2,359,296/call; Σ748MB/step fp32 | **INT8 out** (secondary) | FP4 dt would stack ~10% on existing 13.5% dw err (ESTIMATE ~17% combined); int8 dt ~0.4% mantissa-class error, safe. fp32 compute stays in epilogue registers |
| model/loss.py:91,55 CE logits chunk | [2048,32768] | 67,108,864/chunk | bf16 operand 134.2MB (repo accounts fp32 268.4MB=256MiB, loss.py:21) | **FP4 vocab-chunks + online softmax**, §5 | peak live →4.2MB. CE math in fp32 registers per row |
| model/model.py:450 forward() full logits | [8192,32768] | 268,435,456 | bf16 536.9MB (inference/eval paths only) | chunked/vocab-chunked same as CE | cold (training uses loss path) |
| train/graph.py:310 + train/step.py:117 autocast bf16 | all dense GEMM operands | — | bf16 | **remove last** (§7) | breaks lowbit gate :713 + head until widened (§6) |
| model/fused.py:166,185 norm `xf=.to(fp32)` | [8192,768]/call, ~25 calls/step | 6,291,456 | fp32 25.2MB/call eager (1.26GB/step r+w if eager; CUDA fused kernel = registers only ✓) | **FP4 store** when feeding quantised GEMM; register reduction kept | probe §3: norm-out fp4 rel 0.085–0.101 ≈ accepted nvfp4 quantiser err 11.5% (config.py:70). Residual-stream output: FP8 secondary (compounding, §3) |
| model/kda.py:378-379 autocast-off `x.float()` | [8192,768] ×8 KDA blocks | 6,291,456/call | fp32 25.2MB/call | FP4/FP8 chunk input; fp32 only inside ChunkKDA registers | KDA solve already fp32-internal (kda.py:454-488); storage copy is the waste |
| model/actstore.py:97 `rows.float()`, :120-123 load fp32 | [8192,768] ×12 segments | 6,291,456/call | fp32 25.2MB/call | bucketize/levels in triton registers; store **already FP4** | store is the proven arm (config.py:80-83: 200 finite steps, 4.05 vs 5.13 GiB); the fp32 tensors are pack/unpack staging |
| model/actstore.py:99,104 scales `to(bf16)` | [8192,24] ×12 alive | 196,608/call; 2,359,296 alive | bf16 | **INT8-scaled scales** (per-tensor fp32 scalar in ledger) | MEASURED §3: fp8 scales zero whole groups at amp≤1e-3 (rel=1.0); int8×tensor-scale keeps range. bf16 would be 1.23% of params — over budget |
| optim/eightbit.py:571-573,686-688 eager `_lay_out` fp32 m/v/grad/new | full model | 191,351,292 | fp32 765MB×several (eager/CPU fallback only; triton prod = registers ✓) | delete eager fp32 materialisation; triton batched kernel is the path | CPU fallback must chunk ≤1e6-elem tiles (register class) |
| optim/eightbit.py:254 quantize `rows.to(fp32)` | per param | ≤4,194,304 | fp32 ≤16.8MB/call | register-tile quantise (triton kernel exists) | eager fallback only |
| optim/eightbit.py:128-134,674-675 m/v scales fp32 | per-2048-block | 93,641×2=187,282 total | fp32 749KB | **BF16 LEDGER** (see §4) | MEASURED: fp8 zeroes v≤1e-4 (rel 1.0); bf16 rel 0.2% |
| train/gradclip.py:88-90 block_max fp32 | blocks | 93,641 | fp32 375KB | INT8-scaled (per-tensor fp32 scalar) | clip reference only; int8 rel ≤0.4% of tensor max — factor error tolerable (ESTIMATE) |
| model/fp4_bwd.py:328 `_seed x.float()` | max [8192,3072] | 25,165,824 one-time/module | fp32 100.7MB once | register amax kernel | cold: `seeded` guard :326 returns after first call — NOT per-step |
| model/lowbit_mm.py:358,363 per-row scales fp32 | [8192] | 8,192/call | fp32 32KB | FP8 scales (values O(0.1–10), no underflow class) | ledger-class size anyway |
| model/gqa.py:116-117 RoPE freq/pos fp32 + cos/sin buffers | [2048], [32]; cos/sin [2048,32]×8=524,288 elems MEASURED | fp32 | **INT32 pos + fp32[32] inv_freq scalars; cos/sin in registers** | exact: cos/sin recomputed, no storage error |
| optim/int8master.py:38,65,76 / ternarymaster.py:50,89,104 `.float()` decode | per matrix | ≤4,194,304 | fp32 ≤16.8MB/call | register dequant in GEMM epilogue (Tier-2) | these arms are the Tier-2 vehicles; float() is their staging bug |
| optim/factored.py:178, galore.py:188 grad32; muon.py:131 | per matrix | ≤2,359,296 | fp32 | register tiles / drop arm | non-prod optimizers (prod = adamw8bit) |
| model/packed.py:127 `.to(fp32)` | [8192,K] | ≤25,165,824 | fp32 (gate :102 fp32-only) | FP4 packed read | packed arm off under bf16 autocast today |
| model/slots.py:147 fp16 scales; :218 fp32 zeros | slots off in prod | 4,194,304 (fp16) | fp16 8.4MB | INT8-scaled scales or drop arm | cold/non-prod; fp16 ban forces decision |
| train/checkpoint.py:190 state_dict save | all params | 191,351,292 | bf16 382.7MB file (prod) | INT8 master file (Tier-2 format bump) | cold (every 2000 steps); resume.py:165 bf16-shadow branch dies with Tier-2 |

Cold/non-prod grouped (factored/galore/muon optimizers, slots, keystore,
parallax, packed, step_jepa*, decode/generate, vision): same verdicts —
no per-step prod traffic, but gate still bans their fp32/fp16 lines;
migration = register-tile or delete arm. Sizes above where prod shapes fix them.

## 3. CPU probe (MEASURED this session, torch CPU, seed 7)

Norm-output rounding, rel L2 vs fp32 source:

| tensor | bf16 | fp8 e4m3 | fp4 group-32 |
|---|---:|---:|---:|
| gauss [8192,768] (rmsnormed) | 0.00166 | 0.02654 | 0.10111 |
| heavy-tail (×100 one channel) | 0.00150 | 0.02557 | 0.08487 |
| tiny scale 1e-4 | 0.00166 | 0.02650 | 0.10110 |
| [2048,4096] logits-like | 0.00165 | 0.02641 | 0.10110 |

Scale storage (actstore-type, per-32 amax/6): fp8 scale **zeroes 100% of
groups** at activation amp 1e-4–1e-3 (scale ≈4e-4 < e4m3 subnormal step
1.95e-3; rel err 1.0); at amp 0.01 fp8 scale rel err 0.137 vs bf16 0.0017.
Adam v-scale-like values: fp8 → 0 for v≤1e-4; bf16 rel ≈0.002 throughout.

Conclusions: (a) FP4 norm-output storage error (~10%) is the same order as
the already-accepted nvfp4 activation quantiser (11.5% L2, config.py:70)
and dw fp4 grad error (13.5%, SPEED-100K G1) — **safe where the consumer
quantises to FP4 anyway** (all ternary projections). (b) FP4 residual
*stream* storage is the classic risk site: ~10% of stream norm injected
per save ×12 saves ≈ √12·10% ≈ 35% random-walk (ESTIMATE, mechanism) —
residual stream gets FP8 secondary storage (2.65% → ~9% compounded,
ESTIMATE) with FP4 only at checkpoint boundaries (proven arm, and there
the segment recomputes from the FP4 input exactly as the GEMM quantiser
would). (c) FP8 *scales* are measurably insufficient at small magnitudes;
scale tensors go INT8-scaled or bf16-ledger.

## 4. Exception ledgers (element counts, prod-verified)

FP32 persistent storage today (bf16-shadow steady state): cos/sin buffers
524,288 (8×[2048,32], MEASURED top buffers) + levels ~164 + optimizer
m/v scales 187,282 + gradclip block_max 93,641 + quant scale params
156×1 + stash accumulators 156 ≈ **805,700 elems = 0.42% of params**
(budget 0.1% = 191,351 — exceeded today, mostly RoPE buffers).

FP32 scalar ledger (≤1e6 elems/tensor, allowed): loss.py:49,51,116
(scalars), model_loss.py:378,435 ([8192] mask weights),447 ([8192] ones),
step.py:105 masses, quant.py:484,486 stash [1], eightbit.py:726,730
coeff [2,3], fp4_bwd.py:315,343,369 ([2] state), gradclip.py:95 worst,
mtp.py:139-141, patch.py:82,191, flip.py:194-195, lowbit_mm.py:358,363
row scales [8192]. ≈25 lines post-migration (ESTIMATE).

BF16 ledger (post-migration, the ONLY bf16 storage):

| site | elems | % params | justification |
|---|---:|---:|---|
| eightbit.py:128-134,674-675 m_scale+v_scale (→bf16) | 187,282 | 0.098% | MEASURED §3: fp8 zeroes v≤1e-4 and m at init scales; int8 needs per-block exponent = bf16 by another name. Range 1e-12..1e2, bf16 rel 0.2% |
| **total** | **187,282** | **0.098%** | headroom 4,069 elems — any new bf16 tensor >4k elems breaks the <0.1% target |

Everything else bf16 today → FP4/INT8/FP8/int16: actstore scales→INT8-scaled
(2,359,296 elems alive, measured fp8-insufficient but int8×tensor-scale
sufficient); gradclip block_max→INT8-scaled; RoPE→int32 angles (524,288
elems → 0 float storage); _weight_scale tiles→FP8 (derived cache, ternary
scales O(0.1–10)); master/grads/EMA→INT8 (Tier-2).

Projected post-migration totals: **fp32 persistent <1,000 elems** (scalar
params/stash/loss only, <0.001%); **bf16 187,282 (0.098%)**; FP8: residual
stream transient + scales + weight-scale tiles; FP4: all checkpoint
activations, GEMM operands, CE chunk staging, norm→GEMM activations;
INT8: master 191.35M, grads 191.35M, opt states 382.7M codes, EMA 191.35M.

## 5. CE / logits

Current: token-chunked (2048) + checkpoint-recompute (loss.py:97-134) —
never full-window in training loss, but each chunk materialises
`[2048,V]` logits and cross_entropy reads them; backward recomputes.

| size | fp32 | bf16 | fp4 |
|---|---:|---:|---:|
| chunk [2048,32768] 67,108,864 | 268.4MB (256MiB, repo loss.py:21) | 134.2MB | 33.6MB |
| full [8192,32768] 268,435,456 | 1,073.7MB | 536.9MB | 134.2MB |
| chunk [2048,65536] 134,217,728 | 536.9MB | 268.4MB | 67.1MB |
| full [8192,65536] 536,870,912 | 2,147.5MB | 1,073.7MB | 268.4MB |

Replacement (vocab-chunked online softmax, fused CE epilogue): per
2048-token chunk, loop vocab blocks of 4096: GEMM block `[2048,4096]`
(consumed in registers, optionally FP4-staged 4.2MB), update per-row
running max `m` and sumexp `s` (fp32 register/scalar class, [2048] elems),
extract target logit. Backward recomputes blocks from FP4 checkpoint
input (already stored) using stored `m,s` — no logits tensor ever stored.
Traffic: current ≈ fwd write 537MB bf16 + CE read + bwd recompute write
537MB + read ≈1.6GB/step (ESTIMATE); vocab-chunked ≈ 2 passes over
FP4-staged blocks ≈ 268MB/step staging + GEMM reads unchanged; peak
256MiB→4.2MB live (61×). Other logits sites: loops.py:505 `.float()`
(span-chunk probe, cold), step_jepa2.py:450 (non-prod), generate.py:68
([32768] vector, ledger), model.py:450 forward() (inference, cold).

## 6. Autocast audit

Enabled: `train/step.py:117-121` (eager), `train/graph.py:310` (graph).
Disabled guards (delete with autocast): eval/bpb.py:103, model/decode.py:297,
model/kda.py:378, model/kda.py:454, model/mor.py:81.
Removal breaks: lowbit input gate lowbit_mm.py:713 (bf16/fp16 only →
widen to any float; triton quantisers already convert in registers,
fp4_bwd.py:338); head GEMM (embed.py:55 factored / model.py:315 dense)
runs in storage dtype — needs FP4/FP8 CE path (§5) first.

GEMM coverage vs residual bf16 (SPEED-100K.md MEASURED): forward ternary
117/step FP4 ✓; backward dw 117/117 FP4 when enabled (prod `off` → dense);
backward dx FP4 arm exists but **refused under CUDA graph**
(config_validate.py:105-112, train/graph.py:165-172: cuGraphLaunch
segfault at prod shapes) → graph-prod dx = dense bf16 ×117.
Residual bf16/fp32 GEMM sites by name: dx dense (lowbit_mm.py:507),
dw dense when off (:532), head/CE GEMMs, router (moe.py:153, [8192,1]),
KDA a_down/a_up/beta autocast-off small-K dense (kda.py:352 region),
q_lat/kv_lat (fwd admitted post-%64 fix, SPEED-100K; dx still dense).

## 7. Ban gate + migration order

Gate (script `--gate`, exit 1 verified today: 271 hits pre-migration):

| pattern (regex) | class | before (code hits) | after |
|---|---|---:|---:|
| `torch\.float16\|\.half\s*\(\|torch\.half\|tl\.float16\|['"]fp16['"]` | fp16 | 11 | **0, no allowlist** |
| `torch\.float32\|\.float\s*\(` | fp32 storage | 193 | 0 outside ledger (~25 lines) |
| `['"]fp32['"]` | fp32 string | 5 | 0 outside ledger |
| `torch\.bfloat16\|\.bfloat16\s*\(\|tl\.bfloat16\|['"]bf16['"]` | bf16 | 61 | 0 outside ledger (2 sites, 187,282 elems) |
| `autocast\([^)]*bfloat16` | autocast | 1 (+step.py multi-line) | 0 |
| `tl\.float32` | registers | 53 | allowed, not gated |

Allowlist process: file `research/NO-BF16.allowlist`, one `path:line`
per entry + element count + reason + expiry; CI runs
`python tools/dtype_audit.py --gate --allowlist research/NO-BF16.allowlist`.
`verify/`+bench scripts outside engine src are out of gate scope.

Migration order: (1) RoPE int angles + actstore scales INT8-scaled +
gradclip block_max INT8 (pure storage, no kernels change class);
(2) `shadow_dtype`→INT8 master + grads INT8 + EMA int8-stochastic
(Tier-2 agent owns; kills trainer.py:181, eightbit bf16 rounding,
paramtail bf16 codes); (3) activation store bf16→FP4 default
(train138m.toml:45 flip; actstore staging registers);
(4) CE vocab-chunking (§5); (5) eager fp32 fallbacks→register/chunked
(fused.py eager norm, eightbit eager step, CPU paths);
(6) fp16 sites deleted (slots decision, parallax bf16-kernel-or-drop);
(7) **autocast removal last** (needs 2+4+dx-graph fix).

## 8. Non-GEMM 55% → ~10% fusion map

Basis MEASURED: 718ms profile shares (fwd GEMM 3.1%, fwd non-GEMM 20.6%,
bwd GEMM 31.5%, bwd non-GEMM 34.5%, Adam 3.6%, data 6.5% — non-GEMM 55.1%);
eager 802ms self-CUDA rows (AdamW8Bit 28.1ms, ChunkKDA 39.0, elementwise
12.3, copy 11.6, Memcpy 11.1, Glu 10.4, named GEMM ~243ms, tail ~418ms
unattributed). MoE dispatch already fused (MEASURED ×1.046); Adam
395→2 launches already done (395 Memcpy/step explains the 11.1ms row).

| cluster | measured ms/step | fused into | residual (ESTIMATE) |
|---|---:|---|---:|
| quantise/pack | ~18 (eager profile) | producer/GEMM epilogues write FP4 packs | 2 |
| norms/RoPE/elementwise | 12.3 named + tail share | residual_norm kernel (exists) + RoPE in proj prologue; FP4 store | 3 |
| ternary rebuild (`prepare`) | step.py:111/graph:308 per step | optimizer write-back epilogue (weights in registers) | 1 (+94MB FP4 pack traffic, bandwidth ~0.2ms) |
| dispatch copies | 11.6 copy + 11.1 Memcpy (eager) | single-expert identity (done) + batched Adam (done) | 1 |
| CE logits materialise+recompute | ~1.6GB traffic (§5) | vocab-chunked fused CE epilogue | 2 |
| optimizer | 28.1 (eager) / 25.8 (718-basis 3.6%) | batched int8 kernel: ~0.76GB traffic ≈1.3ms bw + overhead | 3 |
| Glu/act | 10.4 | down-proj prologue | 4 |
| ChunkKDA glue (RoPE/beta/a_down) | part of 39.0 | into ChunkKDA prologue; kernel compute stays | ~31 if counted non-GEMM* |
| unattributed tail | ~418 (eager) | epilogue/prologue fusion per above clusters | 42 @90% fused / 10 @98% |

Arithmetic: named non-GEMM 141ms → ~47ms; total non-GEMM at 90% tail
fusion ≈89ms vs GEMM ~243ms(eager bf16-bwd basis) ≈ **26% (conservative)**.
Headline **~10%** obtains iff (a) tail ≥98% fusible elementwise/pack work
and (b) ChunkKDA scan counted as attention compute, not non-GEMM:
(2+3+1+1+2+3+4+10)=26ms vs FP4 GEMM ~170–240ms → 10–13%. Label: **ESTIMATE,
conditional** — the 418ms tail is unattributed in the eager profile;
a named graph-step profile is the gate for the 10% claim. Current clean
graph step is 323ms total (SPEED-100K), so absolute ms above are
profile-basis, shares are the transferable part.

Blocker interaction: dx-under-graph segfault (config_validate.py:105,
graph.py:165 refusal) keeps dx dense-bf16 in graph prod — it inflates
GEMM ms (helps the % denominator) but blocks FP4 dx and autocast removal
in the shipping graph path. Eager dx works; dw-only graph is the measured
safe configuration (117/117 dw, dx dense).

## 9. Deltas vs FP8-first version

Moved FP8→FP4 (6 sites): norm→GEMM activations, CE logits staging,
checkpoint-boundary activations (already FP4, extended to default),
activation chain between blocks, packed-read output, Glu output feeding
down-proj. Stayed INT8 (secondary): master, grads, EMA, dw dt output,
actstore scales (INT8-scaled), gradclip block_max. BF16 exceptions:
**1 site class, 187,282 elems, 0.098%** (§4) — down from FP8-first draft's
actstore-scales+rope+optimizer-scales ≈0.86M elems (0.45%).

Traffic, activation chain `[8192,768]` per block-boundary tensor:
bf16 12.58MB → fp4 3.15MB + int8 scales 0.20MB = 3.35MB (**−73%**);
×12 checkpoint inputs alive: 151.0MB → 40.1MB (codes 37.7 + scales 2.4),
saving 110.9MB footprint and ~222MB/step write+read traffic (ESTIMATE).
Norm outputs ×25 calls: 314.6MB → 78.6MB write traffic (−236MB/step).
Logits chunk peak: 256MiB (fp32 acct) → 4.2MB FP4 vocab-block.

## 10. Verification commands (this session, CPU)

```
cd /home/sehaxe/dormouse2/train
python3 tools/dtype_audit.py            # 324 code hits, hot 285/cold 39
python3 tools/dtype_audit.py --gate     # exit 1, 271 unallowlisted
python3 tools/dtype_audit.py --scope tools   # 280 hits, not banned
# prod instantiation (62s CPU): params 191,351,292/395 tensors;
#   fp32 buffers 524,452; adam blocks 93,641; weight-named 187,043,584
# rounding probe §3: fp4 norm rel 0.085-0.101; fp8 scales zero at amp<=1e-3
```

Skipped: GPU measurement (CPU-only brief); graph-step named profile
(needed to confirm §8 tail); Tier-2 int8 master design (sibling task).
