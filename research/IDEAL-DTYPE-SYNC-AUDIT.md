# IDEAL-WAVE dtype/sync census audit (read-only recount, 2026-12-13)

Scope: 10 v3 src trees — `wt-v3/src` (111 py) + `wt/v3-m{2..10}-*/src`
(107 py each, m10 111). 1,074 file instances, 111 unique relative paths.
CPU greps only, threads<=2, no edits to any tree. Line refs are wt-v3 unless
a tree is named. Prod shapes: `wt-v3/configs/train138m.toml` (191,351,292
params measured there, d_model 768, 12 layers = 8 KDA + 4 GQA, seq 2048,
pack 4 -> 8,192 tok/step, `shadow_dtype=bf16`, `activation_store=bf16`,
`lowbit_mode=nvfp4`, `lowbit_backward` off, `cuda_graph=true`,
`optimizer=adamw8bit`, `weight_average=0.995`, `param_clip=4.0`).

Hierarchy audited (NO-BF16.md header): FP4 bulk default; INT8/FP8 second
tier; bf16 rare ledgered exception <0.1% of params (191,351 elems); fp32
storage banned except register accumulators + negligible scalars
(<=1e6 elems/tensor ledger); fp16 banned outright; ternary 2-bit weights.
Sync rule: zero per-step blocking host reads on production graph/unmasked
paths; boundary/setup reads OK.

## Method (regexes, stated)

RAW counts = occurrence regex over whole file text (comments/strings in):

- bf16: `\b(?:bfloat16|bf16)\b` ; fp16: `\b(?:float16|fp16)\b` ;
  fp32_tok: `\b(?:float32|fp32)\b` ; float_call: `\.float\(\s*\)` ;
  to_float: `\.to\(\s*(?:torch\.)?(?:float32?)\b` ;
  dtype_float: `dtype\s*=\s*(?:torch\.)?(?:float32?)\b` ;
  autocast: `\bautocast\b` ; fp8/fp4/int8/ternary supplementary as in script.
- Sync: float_builtin `(?<![\w.])float\s*\(` ; item `\.item\(\s*\)` ;
  tolist `\.tolist\(\s*\)` ; cpu `\.cpu\(\s*\)` ; sync `\bsynchronize\s*\(` ;
  bool_builtin `(?<![\w.])bool\s*\(` ; numpy_sync `\.numpy\(\s*\)` ;
  to_device `\.to\([^)]*(?:device|cuda|...)` + manual `.to(self.device)` list.
- CODE-only counts = same tokens after `tokenize` dropping COMMENT/STRING
  (whitespace-tolerant `. float ( )` for float_call). Storage scan patterns:
  `register_buffer(`, `(nn\.)?Parameter(`, `self.x = torch.(zeros|ones|empty|
  full|arange|randn|tensor)(`, `zeros_like` state allocs, `dtype=<float>` lines.

## 1. Whole-tree census (RAW | CODE-only bf16/fp16/fp32/float_call/autocast)

| tree | files | RAW bf16 fp16 fp32tok | RAW .float() .to(f) dtype=f autocast | CODE bf16 fp16 fp32tok .float() autocast |
|---|---:|---|---|---|
| wt-v3 | 111 | 85 16 229 | 48 22 47 17 | 25 10 127 48 10 |
| m10-conveyor | 111 | 123 22 259 | 49 18 43 20 | 26 11 119 49 10 |
| m2-data | 107 | 123 22 259 | 49 18 43 20 | 26 11 119 49 10 |
| m3-attn | 107 | 119 21 255 | 48 19 43 16 | 26 11 120 48 10 |
| m4-stack | 107 | 121 22 258 | 49 18 44 20 | 26 11 120 49 10 |
| m5-quant | 107 | 110 17 244 | 50 20 47 20 | 28 10 127 50 10 |
| m6-optim | 107 | 122 22 256 | 48 19 43 20 | 26 11 120 48 10 |
| m7-trainer | 107 | 123 22 259 | 49 18 43 20 | 26 11 119 49 10 |
| m8-config | 107 | 114 22 257 | 49 18 43 20 | 26 11 119 49 10 |
| m9-serve | 107 | 122 22 259 | 49 18 43 20 | 26 11 119 49 10 |

Top RAW holders (wt-v3): bf16 `config_validate.py` 15 (string names),
`train/paramtail_triton.py` 11, `optim/eightbit.py` 9; fp32tok
`optim/eightbit.py` 34, `model/lowbit_mm.py` 18, `train/paramtail_triton.py`
18; `.float()` `model/slots.py` 7, `model/actstore.py` 6, `train/selfmod.py` 6.
In m2-m10 trees `model/lowbit_mm.py` bf16 RAW=16 (mostly comments; code=2:
`torch.bfloat16` gate at old :411 and dtype tuple :687).

Sync RAW totals: wt-v3 float( 205, item 5, tolist 12, cpu 3, sync 4,
bool( 38; m* trees float( 205-216, item 6-7, tolist 9-10, cpu 2-3, sync 4,
bool( 38-40. Most float(/bool( are python-config scalars, not tensor reads
(see §3 classification of hot files).

## 2. Per-module-file census (RAW own-tree | CODE own-tree; files named)

| module set (own tree) | RAW bf16 fp16 fp32 .float() autocast | CODE bf16 fp16 fp32 .float() autocast |
|---|---|---|
| M1 step+graph+eightbit (wt-v3) | 12 0 40 1 3 | 4 0 15 1 2 |
| M2 data/{bin,sft,tokenizer} (m2) | 0 0 0 0 0 | 0 0 0 0 0 |
| M3 model/kda.py (m3) | 2 2 8 0 4 | 2 2 5 0 4 |
| M4 model/{model,block}.py (m4) | 3 0 2 0 0 | 0 0 1 0 0 |
| M5 quant8 (m5) | 15 0 53 9 0 | 6 0 43 9 0 |
| M6 optim5+gradclip (m6) | 0 0 11 3 0 | 0 0 7 3 0 |
| M7 trainer+step+graph (m7) | 12 0 11 0 2 | 3 0 1 0 2 |
| M8 config4 (m8) | 18 0 11 0 0 | 2 0 1 0 0 |
| M9 decode+bpb+sft (m9) | 3 2 7 4 4 | 2 2 3 4 3 |
| M10 conveyor4 (m10) | 0 0 0 0 0 | 0 0 0 0 0 |

Same sets in wt-v3 RAW differ only for manual entries: M5 wt-v3 RAW bf16 9 /
CODE 3 (fp32 49/41, .float() 9 both trees); M7 wt-v3 RAW bf16 10, fp32tok 9,
autocast 3. All other sets identical RAW/CODE in own tree vs wt-v3.

### DISAGREE list vs debugger/module claims

- D1 (M5 bf16): claim "bfloat16 tokens 3 (actstore:67,72, lowbit_mm:364)"
  (V3-M5-OPTIMIZER.md). Recount: wt-v3 actstore+lowbit_mm `torch.bfloat16`=3
  at actstore:67,72 + lowbit_mm:351 (line 364 matches neither tree) — claim
  fits wt-v3 only. m5 tree: RAW bf16=15, CODE=6 (`tl.bfloat16` actstore:90,105
  + `torch.bfloat16` actstore:118,127,132 + lowbit_mm:351), `torch.bfloat16`=4.
  DISAGREE in m5 tree (+1 torch, +2 tl code sites from the Triton store);
  .float()=9 agrees both trees, fp16 code=0 agrees (gate widened).
- D2 (M1 trainer sync): M1-B claim trainer harness-sync=3 fits old m* trainer
  (float2 + comment-item1). wt-v3/m7 trainer RAW harness count=10 (float(
  x9 + comment `.item()` trainer.py:71). All 8 real float sites are
  `is_boundary`-guarded (trainer.py:700-735) or eval-only (:944); semantics
  agree with M7 census, raw count does not.
- D3 (M9 decode lines): claim decode.py:421 cpu + capture sync x3. Recount
  m9 tree decode.py:439 cpu, sync :474,480,487; wt-v3 :440, :475,481,488.
  Counts agree (cpu1 sync3, item/tolist/bool 0), lines drifted.
- D4 (M1 dtype 122->121 / 39->38): that scope is the compare_engines registry
  subset, not whole-tree (wt-v3 whole-tree RAW fp32tok 229/bf16 85, CODE
  127/25). Not reproducible from tree grep alone — scope mismatch, flagged.
- Agree: M4 model.py float(11)/bool(5, block.py all-zero (all init/config
  python, 0 tensor syncs); M2 three files zero dtype tokens + zero tensor
  float/item/bool (only host `starts.tolist()` bin.py:37,107 and CPU
  `.numpy()` sft.py:215); M6 gradclip bool( at gradclip.py:94 is in cold
  `average()`/`state()` path, not `_loop`; M3 kda bool( byte-identical.

## 3. Persistent fp32/bf16 storage inventory (prod ESTIMATES, formulas)

Params P=191,351,292. "Declared" = construction dtype; trainer.py:199
`model.to(torch.bfloat16)` casts all floating params/buffers post-build in
bf16-shadow prod, so declared-fp32 model tensors run bf16 steady-state.
Post-cast survivors were created after the cast or force fp32 explicitly.

Train path (live in prod config):

| tensor | dtype (declared -> steady) | elems ESTIMATE | site |
|---|---|---|---|
| master params | fp32-declared -> bf16 | 191,351,292 (100% P) | nn.Linear/Parameter defaults; cast trainer.py:199 |
| grads (autograd) | bf16 | 191,351,292 transient/step | shadow dtype |
| EMA flat copy | param dtype (bf16) | 191,351,292 + float buffers | train/ema.py:54-63 `sum(value.numel())` |
| RoPE cos+sin buffers | fp32 -> bf16 post-cast | 524,288 = 4x2x2048x32 | model/gqa.py:33-35,111-112 |
| 8bit m/v scales | fp32 forced | ~187k = 2*sum(ceil(n_i/2048)) | optim/eightbit.py:43,112-115 |
| 8bit m/v codes | int8 (tier-2 OK) | 2x191.35M padded | optim/eightbit.py:112-113 |
| gradclip block_max | fp32 forced | ~47k = sum(ceil(n_i/4096)) | train/gradclip.py:58-60, parmtail BLOCK=4096 |
| gradclip ref/factors | table dtype (bf16) | ~395 rows/tensor-group | train/gradclip.py:56-57 |
| quant scale params | fp32-declared -> bf16 | 1/tensor (~156) ESTIMATE | model/quant.py:404,430 |
| block norm weights | fp32-declared -> bf16 | 12x768=9,216 | model/block.py:45 |
| pass/loop params (passes=1) | fp32-declared -> bf16 | ~768-1,536 | model/model.py:175-179 |
| 8bit device coeff cache | fp32 + fp64 scalars | [rows,3]~1,185 + 4 fp64 | optim/eightbit.py:515-520 (wt-v3 only) |
| misc scalars (worst etc) | fp32 | <10 | train/gradclip.py:65, optim/flip.py:106-107 (off) |

Forced-fp32 train-path total post-cast ~187k+47k+1k ≈ 235k ESTIMATE (0.12% P);
declared-fp32 aggregate pre-cast ~767k ESTIMATE (0.40% P, mostly RoPE).
Per-tensor each <=1e6 ledger cap passes; aggregate exceeds 0.1% target.

Serve/decode path (per session, batch 1):

| tensor | dtype | elems ESTIMATE | site |
|---|---|---|---|
| KDA state S | fp32 (forced for bf16/fp16 models) | 393,216 = 8x12x64x64 | model/decode.py:44-47 |
| KDA conv state | model dtype | 8x1x3x768=18,432 | model/decode.py:48-50 |
| GQA KV pool k+v | model dtype (default fp32) | 2,097,152 = 4x2x2x2048x64 | model/decode.py:62-66 |

Dormant arms in code, OFF in prod config (slot_dim=0, keystore_bits=0,
memory_ffn_rows=0, delta_experts=0, ffn_tsct_rank=0, parallax off):
slots fp16 scales [1<<slot_bits or vocab*n_attr] model/slots.py:118,147
(+ frozen fp32 addr/key tables :131-140); MemoryFFN fp32 frozen keys
2x4096x64=524,288 model/memory_ffn.py:47-51,147-148 + fp32-declared values;
CodedFacts scale fp32 [n] model/coded_facts.py:79 (no prod builder found);
DeltaExperts fp32 params model/delta.py:48-49; keystore cells at param dtype
sized batch*pack*seq x key_dim model/keystore.py:105-110,333+ (key_dim
call-site dependent) + forced gate_stat[3]/gate_grad fp32 :117-119,162-170.

Transient (not persistent storage, register/staging class): actstore
`.float()` staging [8192,768]=6,291,456 fp32 per segment in wt-v3 and
m2/m3/m4/m6-m10 (model/actstore.py:65 `rows.float()`), eliminated on CUDA
in m5 Triton store (tl.float32 registers only, bf16 scales kept);
lowbit_mm fp32 accumulators (`out_dtype=torch.float32`, dscale sums
[8192] vectors, model/lowbit_mm.py:444-501 wt-v3) = register class.

## 4. Hierarchy violations (prod paths; known = already in module/NO-BF16 reports)

- V1 KNOWN bf16 volume: master+grads+EMA bf16 = 191.35M elems each copy
  (100% of P, ledger budget 191,351). INT8-master migration is Tier-2 pending
  (NO-BF16 §2). `shadow_dtype=bf16` prod config train138m.toml:75.
- V2 KNOWN bf16 activation store: `activation_store=bf16` (toml:45);
  actstore bf16 scales alive ~2,359,296 elems ESTIMATE (196,608/segment x12,
  model/actstore.py:67,72 wt-v3; m5 :118,127,132 + tl scales :90,105).
  Alone 12x the <0.1% ledger. FP4 codes themselves conform.
- V3 KNOWN bf16 compute: autocast bf16 ENABLED train/step.py:138-141 and
  train/graph.py:242; dense bf16 backward when `lowbit_backward=off`
  (prod default, NO-BF16 §6 dx dense x117 under graph). Disabled-guard
  autocast sites (kda.py:239,301, decode.py:235, eval/bpb.py:78, mor.py:81)
  conform. CODE autocast total 10/tree, enabled-bf16 = 2 sites.
- V4 KNOWN fp32 persistent scales: RoPE 524,288 declared-fp32 (bf16 steady),
  eightbit scales ~187k forced fp32, gradclip block_max ~47k forced fp32.
  Aggregate declared ~767k (0.40% P) > 0.1% aggregate target; NO-BF16 §4
  counted 805,700 (0.42%) with BLOCK=2048-era gradclip count — same class.
- V5 KNOWN fp16 banned tokens, CODE=10 wt-v3 / 11 in m* (old lowbit gate):
  storage slots.py:147,386,390,428,432 (dormant arm); dtype-gate tuples
  model/kda.py:240,277, model/decode.py:44,234 (live code, no fp16 tensor
  created in prod), model/parallax.py:31 (dormant). No live fp16 storage in
  prod config; ban is token-level violated.
- V6 KNOWN fp32 staging: actstore full-tensor `.float()` per segment in all
  trees except m5-CUDA (above). M5 report Q2 already queues it.
- V7 serve-only: decode fp32 KDA recurrence S 393,216 elems/session
  (model/decode.py:44) — deliberate fp32 recurrence, outside training ledger;
  flagged here because it is persistent fp32 storage on a production path.
- NOTHING NEW in dtype class beyond D1 count drift: no new bf16/fp32 storage
  site in any module tree vs wt-v3 + module reports (storage-scan diffs are
  line/rename only: 41 regbuf, 33-35 Parameter, 31-37 self-allocs per tree).

## 5. Sync sites (hot files; per-step vs boundary classification)

### wt-v3 (post-M1 integration) — production graph arm

Graph body (`train/graph.py` `_body`): float( 0, item 0, tolist 0, cpu 0,
synchronize 0 inside replay; bad-step decision device-side
(graph.py:263-272 in old numbering; wt-v3 cast/scrub on device). Findings:

- NOTHING NEW per-step on graph/unmasked prod path. Known conditional sites:
  - train/step.py:122 `float(masses.sum())` — masked-eager ONLY (mask=None
    skips; comment :114-118). 1/step before forward on SFT-masked eager.
  - train/step.py:176 `bool(torch.isfinite(loss_sum))` — `sync_checks`
    bench arm only (default False; default path device mask :188-193).
  - model/kda.py:180 `bool(self._alpha_floor_hit)` — eager per-forward,
    1 per KDA layer; skipped during capture (:178-183), sticky flag read at
    eval boundary by trainer. Known BLOCKED-BY-CONTRACT (M3 debugger).
  - train/trainer.py:740 `float(model.keystore.last_gate_grad)` + keystore
    gate_stats tolist (model/keystore.py:193) — per-step ONLY if keystore
    arm built (prod off). Known debt (M7 census, Phase1 F3).
  - optim/flip.py:114 `.item()`x2 in take_stats — called per-step from
    trainer.py:639 ONLY for FlipOpt (`hasattr` guard); prod adamw8bit has
    no take_stats. Known (M6).
  - optim/rowlr.py:103 `float(norm)` in scale_rows — per eightbit step ONLY
    grown-vocab arm (row_table+row_lr, eightbit.py:347 call). Known (M6).
  - model/loss.py:59,66 `float(weights...sum())` per chunk and
    model/model_loss.py:376,387 `float(chunk_weights.sum())` per chunk —
    masked-eager ONLY (weights None on unmasked prod). NOT in M1/M4 module
    sync censuses (scope gap) — minor finding, masked class only.
    model_loss.py:109,365 `float(piece)` gated by loop_log_pass_loss
    (graph-refused config, graph.py _refuse list).
- Boundary/setup/cold (OK): graph.py:368 tolist in boundary_values() called
  only at `is_boundary` (trainer.py:700-703, every eval_every=200 steps);
  trainer.py:710-735 float/tolist all inside is_boundary; :944
  float(clip.worst) eval-journal only; :857 bool(alpha_clamped) eval block;
  graph.py:67 `_to_host` cpu clone + :301 synchronize = capture setup;
  decode.py:440 cpu/numpy = 1 per prefill_cached call (not per token,
  decode.py:426-440 comment), :475,481,488 synchronize = capture() setup;
  eval/bpb.py:98 + eval/sft.py:40 float(loss) per eval batch (eval loop,
  boundary by definition); gradclip.py:94 bool in cold average()/state();
  gradclip.py:185 cpu in state() checkpoint; model/model.py float(11)/
  bool(5) all init/config python scalars (0 tensor reads, agrees M4);
  optim/eightbit.py float(12) = group/lr/eps python scalars + 1 `.float()`
  cast param.detach().float() (:401, weight-decay normalize, no host read).

### m2-m10 module trees (pre-M1 step/graph snapshots) — stale-tree finding

All nine m* trees retain old train/step.py + train/graph.py (m7 tree has new
trainer.py but old step/graph):

- Eager default unmasked per-step: step.py:170 `bool(torch.isfinite(...))`
  host branch + :187 `float(loss_sum)` + :188 `float(norm)` = 3 blocking
  reads/step; masked adds :106 float(masses.sum()), :131 float(masses[micro])
  per micro, int(mask.sum()) counter.
- Graph arm per replay: graph.py:510-511 `float(self.loss)`/`float(self.norm)`
  in StepResult return + _last_loss :432 (2/step). Fixed device-tensor
  StepResult + boundary_values exists ONLY in wt-v3.
- Pre-existing in both: kda bool(:278 old / :180 new), flip itemx2,
  rowlr float(norm), decode cpu per prefill, trainer keystore float/step.
These are not NEW vs the M1 report (it measured and fixed wt-v3 to
step1/graph1/eightbit13) but they ARE live per-step syncs if any m* tree is
run as-is. Sync harness counts (float(|item|synchronize): wt-v3 step1
graph1 eightbit13 vs m* step5-sites/7-occurrences graph prop.

### 6. Load-boundary .to(device) in hot loops

- train/trainer.py:630-633 eager per-step H2D x/y/mask `.to(self.device)`
  (default-stream, load boundary, every step; graph arm instead stages via
  pinned host_x/host_y + `copy_(non_blocking=True)` graph.py:217-235).
- train/trainer.py:670 slots.write x.to(device) only if slot_corpus_write.
- eval/bpb.py:97 x,y `.to(target)` per eval batch. Setup-only: trainer.py:189
  model.to(device), :199 model.to(bf16) once at build.
- No other `.to(device)` in ordered hot files (step/graph/decode) — all
  remaining `.to(` there are dtype casts (device-side).

## Verdict per class

- Dtype hierarchy: violations V1-V7 above, ALL previously reported
  (NO-BF16/M5/M6/M7/M9); no new storage site found in any tree. Largest
  holders: bf16 master/EMA/grads 191.35M each; bf16 actstore scales ~2.36M;
  fp32 declared RoPE 524,288; fp32 eightbit scales ~187k (largest forced-fp32).
- Sync, wt-v3 graph/unmasked: NOTHING NEW (only known conditional
  masked/eager/arm-gated sites; loss.py masked-chunk floats are the one
  scope-gap minor, masked-only).
- Sync, m2-m10 trees: FINDING — pre-M1 step/graph per-step host reads live
  in 9 of 10 trees (eager 3/step unmasked, graph 2/replay).
- fp16: code-token ban violated at 10-11 sites/tree (no live prod storage).

Coverage: 1,074 py files grepped (10 trees), RAW + CODE-only token censuses,
storage-declaration scan (regbuf/Parameter/self-alloc/state-alloc), hot-file
sync classification with caller traces above. No GPU run, no imports of
torch (grep/tokenize only), threads<=2.
