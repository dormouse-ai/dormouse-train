# ENGINE-V3-BLUEPRINT: final v3 engine (single-path, zero-sync, verified)

Date: 2026-12-12. Docs only; no code edits, no commit. CPU/read-only synthesis.

Inputs read this session (all on disk in `research/`):
`ENGINE-PRO.md` (349 lines, incl. single-path R8/R9 amendment),
`MINIMAL-ENGINE.md` (349 lines), `CI-AUDIT.md` (234 lines),
`SPEED-100K.md` (1065 lines), `STABLE-SCALE.md` (173 lines),
`TRAIN-UNDERSTANDING.md` (290 lines), `NEXT-MODEL-ARCH-v3.md` (386 lines,
incl. v3.1 amendment), `PR1-PREPARATION.md` (PR1 sequencing).

Absent at read time (verified by `ls`, 2026-12-12): `research/DEEPSEEK-STACK.md`,
`research/VRAM-LEAN.md`, `research/ENGINE-COMPILE.md`. Sections depending on
them are marked PENDING with the exact questions/decisions owed. Nothing
about their contents is invented here. Re-read trigger: when any of the
three lands, update the marked section before its phase dispatches.

## Headlines

| quantity | value | basis |
|---|---|---|
| src budget (final) | **6,800 code lines** (`core` 1000 + `data` 650 + `model` 2200 + `kernel` 1200 + `train` 1300 + `serve` 450) | MINIMAL-ENGINE counter method (`MINIMAL-ENGINE.md:14`); ENGINE-PRO §8.3 total 6,800 (`ENGINE-PRO.md:329-337`), allocation adjusted in §1 |
| src today | 24,385 code lines / 29,361 physical, 115 files | `MINIMAL-ENGINE.md:18` |
| prod throughput today (clean, 191M, 8192 tok/step) | 25,340 tok/s median, step 0.3233 s, peak 3.045 GiB | `SPEED-100K.md:18-20` |
| booked v3 speed (zero-sync only) | **+0.5-3% ESTIMATE** (25.5k-26.1k tok/s @191M); <5% plainly | `ENGINE-PRO.md:100-102` |
| measured kernel wins folded in (not booked on top) | Adam bucket 21.0->9.0 ms isolated (~3.7% of step if exposed); MoE E=1 fastpath x1.046 graph | `SPEED-100K.md:821-827`, `SPEED-100K.md:281-284` |
| 100k tok/s verdict | not reachable as configured; 55% non-GEMM wall, free-GEMM ceiling x1.54 (~38k) | `SPEED-100K.md:31-37`, `SPEED-100K.md:194-200` |
| CI | Phase-0 fixes (7 P0 items, §5.3) -> fast/parity/check per PR -> nightly -> release | `CI-AUDIT.md:155-177`, `ENGINE-PRO.md:247-257` |
| verification | Lean L1-L5 + runtime mirrors + sync gate + import-boundary + `verify/run_all.sh` | `ENGINE-PRO.md:205-220`, `ENGINE-PRO.md:297-307` |

## 1. Module map (final)

Topology (arrows = "is imported by"):

```
core <- data <-+
core <- kernel <- model <- train <- serve
core <- data <-+        ^        ^
            train <----+        serve imports core+model+kernel, never train
verify/bench/sandbox -> engine   (one-way; engine imports none of them)
```

Rules, enforceable by `verify/import_boundary_test.py`:

- `data/` imports `core/` only. Never `model/`, `kernel/`, `train/`.
- `kernel/` imports `core/` only (registry/counter types). Never `model/`, `train/`, `data/`.
- `model/` imports `core/` + `kernel/`. Never `data/`, `train/`, `serve/`.
- `train/` imports `core/` + `data/` + `model/` + `kernel/`.
- `serve/` imports `core/` + `model/` + `kernel/`. Never `train/` (decode session is independent of the trainer), never `data/` (callers supply token ids; tokenizer types live in `core/` config).
- `verify/`, `sandbox/`, `research/` are imported by nothing in `src/`. `verify/` and `sandbox/` may import the engine freely (arrow one-way, ENGINE-PRO R9, `ENGINE-PRO.md:312-317`).
- This refines the simple chain `core<-data<-model<-train<-serve`: `kernel/` sits below `model/` because model ops call kernels, and `serve/` must not depend on `train/`. The existing repo rule "data does not import model, model does not import train" is preserved.

### 1.1 Packages, responsibilities, budgets

Budgets are code lines (MINIMAL-ENGINE counter: non-blank, non-comment-only;
`MINIMAL-ENGINE.md:14`), enforced by `tools/file-size.sh` ratchet + a
package-counter check in CI (Phase 4 gate, §7). One public class per module,
or `__concepts__` where two are unavoidable (repo convention;
`MINIMAL-ENGINE.md` Phase gates).

| package | budget | ENGINE-PRO | responsibility (only this) |
|---|---:|---:|---|
| `core/` | 1,000 | 900 (+100) | config dataclass tree (fields with readers only), config load+validate (refusals by name), CLI dispatch (thin), errors (`LoudError`/`MissingReport`), mechanism->counter registry, counters host shim over GPU tensor, journal ring writer |
| `data/` | 650 | 650 (0) | memmap token bins, pinned double-buffer pipeline, prebuilt GPU window indices, manifest/replay/SFT slices, tokenizer ids |
| `model/` | 2,200 | 2,400 (-200) | block composition by build-time layer pattern, ONE attention protocol, ONE FFN protocol, embed/factored embed, projections, clamp signal, CE loss (engine loss; aux losses are sandbox) |
| `kernel/` | 1,200 | 1,300 (-100) | exactly one implementation per op: quantise/pack, scaled_mm wrappers, RMSNorm, KDA chunk, Adam bucket update, clip/EMA epilogues, dw scale-grad stash |
| `train/` | 1,300 | 1,100 (+200) | THE compiled step composition, THE optimizer (Tier-2 or measured fallback, §2), trainer loop, boundary ops only: eval (BPB), checkpoint/resume/code-identity, schedule, capture, journal flush |
| `serve/` | 450 | 450 (0) | one decode session, persistent state pools per attention kind, captured decode step, device argmax/RNG |
| **src total** | **6,800** | 6,800 | delta vs ENGINE-PRO is allocation-only (net 0), reasons below |
| `verify/` (outside src) | ~2,500 | ~2,500 | references, parity runners, sync/import gates, bench rigs (`ENGINE-PRO.md:338`) |
| `sandbox/` (outside src) | uncounted | uncounted | experiments; not shipped, not imported (`ENGINE-PRO.md:339`) |
| `lean/` (top-level) | ~150 + proofs | n/a | Std-only Lean spec layer; 0 runtime cost, never imported (`ENGINE-PRO.md:134-138`) |

Delta vs ENGINE-PRO §8.3 (`ENGINE-PRO.md:329-337`), each item a real bottom-up
need MINIMAL-ENGINE measured:

- `core` +100: ENGINE-PRO §2 lists counters+journal+registry under `core`
  but its 900 does not itemize CLI/preflight. MINIMAL-ENGINE budgets config
  trio + cli + preflight alone at 1,091 (`MINIMAL-ENGINE.md:254`). +100 covers
  cli + preflight fold-in (`dorm plan` prints from the validated config;
  preflight logic collapses into `config_validate` + `cli`).
- `train` +200: checkpoint+resume+code_identity trimmed bottom-up is
  320+160+160=640 (`MINIMAL-ENGINE.md:259`) before trainer/compiled-step/
  schedule/EMA/clip. ENGINE-PRO 1,100 cannot hold the boundary set; +200
  taken from `model`/`kernel`.
- `model` -200: quantise/STE math (ternary scale, deferred stash) moves to
  `kernel/` as ops (MINIMAL-ENGINE quant budget 300 + packed/dup paths,
  `MINIMAL-ENGINE.md:257`); no loop runner in engine (§2), so the trimmed
  loops budget (170, `MINIMAL-ENGINE.md:256`) leaves `model/`.
- `kernel` -100: optimizer bucket descriptors (param-group metadata) live in
  the `train/` optimizer builder; `kernel/` holds pure launch math only.

Reconciliation vs MINIMAL-ENGINE pre-single-path budget 9,729
(`MINIMAL-ENGINE.md:250-262`): 9,729 - 2,929 = 6,800. The 2,929 is budget
allocation removed by single-path (ENGINE-PRO §8), not measured savings per
cut; Phase 4 proves it with the counter script, not with this table:

| MINIMAL component | v3 home | budget delta | mechanism |
|---|---|---:|---|
| config+cli+preflight 1,091 | `core` 1,000 | -91 | guard blocks for sandbox mechanisms die with the mechanisms (MINIMAL kept guards for kept-but-flagged modules; `MINIMAL-ENGINE.md:240-248`) |
| data 728 | `data` 650 | -78 | one pinned pipeline; sync memmap path to sandbox |
| model attn+quant 3,704 | `model` 2,200 + `kernel` share | part of -704 below | quant ops counted once in `kernel/` |
| optim 818 | `kernel` bucket + `train` builder | included below | eager/offloaded Adam arms deleted (dup pair 3, `MINIMAL-ENGINE.md:200-202`) |
| train 2,756 + eval 167 | `train` 1,300 | included below | eager step to `verify/` references; single compiled step |
| serve 465 | `serve` 450 | -15 | one serve entry (dup pair 2, `MINIMAL-ENGINE.md:197-199`) |
| **itemized single-path deltas** | | **-2,929** | eager step+graph variants to `verify/` (~445); duplicate Adam arms (~400); second lineage `production.toml` delta/tsct arm to sandbox (~350, `MINIMAL-ENGINE.md:342-344`); train boundary extras (gate/freeze/health/stopflag/gpulock/wiring) to sandbox/core (~600); deduped quantise paths (dup pairs 6,7,10, `MINIMAL-ENGINE.md:207-214`, ~300); second serve path (~200); config guard collapse beyond MINIMAL (~300); checkpoint/resume single-journal trim (~379). Sum 2,929 (allocation estimate) |

Dissolved packages: `optim/` -> `kernel/` (bucket kernel) + `train/`
(builder/descriptors). `eval/` -> `train/` boundary (BPB only; abstention/
verifier are DELETE class, `MINIMAL-ENGINE.md:93-96`, to sandbox).
`posttrain/` DELETE class (3 files, `MINIMAL-ENGINE.md:163-165`) -> sandbox.
`tools/*_proto.py` (~40 files) -> sandbox, never counted.

### 1.2 Public interface sketches (signatures are the contract)

```python
# core/
class Counters:  # one GPU int64 tensor behind a host shim (R3)
    def count(self, key: str, n: int | Tensor) -> None: ...
    def check(self) -> None: ...            # host ints only; boundary reads
    def snapshot(self) -> dict[str, int]: ...  # 1 D2H copy; boundary only
class Journal:
    def enqueue(self, record: Mapping) -> None: ...  # pinned ring, no IO
    def flush(self) -> None: ...                     # boundary only (R5)
class LoudError(Exception): ...        # refusals name the offending key
class MissingReport(LoudError): ...    # enabled-but-unrun mechanism raises

# data/
class TokenPipeline:
    def next_batch(self, step: int) -> tuple[Tensor, Tensor]: ...
    # already on GPU; non_blocking copy issued >=1 step ahead; depth >=2 (R4)
    def window_starts(self, seed: int, step: int) -> Tensor: ...  # pure fn

# model/  (pure tensor functions; no hidden Python state read mid-step)
def attn(x, state, counters_gpu) -> tuple[Tensor, Tensor]: ...
    # ONE protocol for KDA/GQA/CSA/HCA; state = explicit tensor bundle
def ffn(x, counters_gpu) -> Tensor: ...
    # ONE protocol for dense/MoE/TSCT/delta; kind chosen at build time
def build_model(cfg: Config) -> Model: ...   # pattern composition, static
def forward(model, x) -> Tensor: ...         # logits; CE in train loss

# kernel/ (one impl per op; every scalar input is a device tensor, R2)
def quantise(x, scale_t) -> Tensor: ...
def scaled_mm(a, b, *, direction: Literal["fwd", "dx", "dw"]) -> Tensor: ...
def rmsnorm(x, w, eps_t) -> Tensor: ...
def kda_chunk(state, x, decay_t, ctx) -> tuple[Tensor, Tensor]: ...
def adam8bit_bucket_step(params_t, grads_t, state_t, coeff_t) -> None: ...
def clip_epilogue(grads_t, threshold_t, ceilings_t) -> Tensor: ...  # -> norm_t

# train/  (THE step; boundary ops listed exhaustively in §3)
def compiled_step(x, y, scalars_t) -> tuple[Tensor, Tensor, Tensor]: ...
    # (loss_t, norm_t, counters_t); captured graph body; no Python value branch
def train_loop(cfg: Config) -> None: ...  # eval/checkpoint/capture/flush only

# serve/
class DecodeSession:
    def prefill(self, ids: Tensor) -> None: ...        # .cpu() boundary kept
    def step(self, token_t: Tensor) -> Tensor: ...     # argmax/RNG on device
```

## 2. Single-path execution (R8 binding)

Every op has exactly one implementation, always active. Compiled form is the
execution mode. Experiments become engine behavior only by replacement inside
their own OpenSpec change, old implementation deleted in the same change
(`ENGINE-PRO.md:265-290`). No runtime flags, no env switches, no debug
branches in `src/` (gate patterns in §3.2).

**Compiled step is THE step.** There is no eager engine step; the eager
composition survives only as a `verify/references/` oracle
(`ENGINE-PRO.md:274-275`). `research/ENGINE-COMPILE.md` is absent at read
time, so the compile/graph composition is decided by procedure, not by
assertion:

- Candidates: (A) capture the hand-written step body (today's `graph.py`
  form); (B) `torch.compile` the step, then capture the compiled callable;
  (C) `torch.compile` without capture. Exactly one survives.
- Gate (all must pass, same config, clean card or bracketed same-window
  ratios per `SPEED-100K.md:15-17`): whole-step tok/s >= incumbent prod
  (25,340 @191M/8192); paired 200-step loss trajectory delta <= 0.02 vs the
  pre-change tree; replay determinism (bitwise-identical state after N
  replays on fixed input); capture-safety (no member of the dx-segfault
  class, §4; refusals stay at load); compile/capture wall <= 10 min.
- Decision recorded in OpenSpec change `compiled-step-composition`; losers
  deleted in that change. Until it lands, candidate (A) is the interim THE
  path because it is the measured prod form (graph-on clean reference,
  `SPEED-100K.md:18-20`). No eager engine variant is added meanwhile.

**Tier-2 optimizer is THE optimizer, pending its gates.**
`research/VRAM-LEAN.md` is absent at read time, so Tier-2's economy numbers
(bytes/param, peak GiB by rung) are PENDING (§4.3 questions). Fallback rule,
binding either way: the engine always has exactly one optimizer, chosen by
gate, never by runtime switch.

- If Tier-2 passes (parity vs reference at fixed shapes within spec
  tolerance; peak VRAM <= incumbent 3.045 GiB @191M or its stated tier
  budget; whole-step tok/s >= incumbent same-window; resume behavior stated
  and tested; 2000-step one-sided quality gate Δeval <= +0.02, §4): Tier-2
  replaces the optimizer in its OpenSpec change; incumbent code deleted.
- If Tier-2 fails any gate: the winning measured variant today, fused-bucket
  AdamW8Bit (395->2 launches, bitwise parity vs per-param launch,
  21.0->9.0 ms isolated, `SPEED-100K.md:805-827`), becomes THE optimizer by
  the same replacement mechanism, still single-path (bf16-dw default, §4).
  Tier-2 code moves to `sandbox/` unshipped. There is no "optimizer=..."
  runtime choice in either branch.

**One attention protocol.** `attn(x, state, counters_gpu) -> (out, state')`
for KDA/GQA/CSA/HCA (`ENGINE-PRO.md:69-71`). Kinds differ by build-time layer
pattern only: period-4 `["kda","kda","csa","hca"]` tiled over distinct
layers (A12: 6K/3C/3H; C600: 10K/5C/5H), DECISION in
`NEXT-MODEL-ARCH-v3.md:25-28`. CSA/HCA do not exist in the builder yet
(`ATTENTION_KINDS = ("gqa","kda","parallax")`, `NEXT-MODEL-ARCH-v3.md:252-253`);
their P2 file list is carried in §7 Phase 3/4. GQA stays as a kind while
warm-start from GQA checkpoints is supported; new builds compose CSA/HCA
slots by replacement change, never by a runtime kind flag. Every token is a
query and (for KDA) updates state every layer; only the KV side of CSA/HCA
is compressed (`NEXT-MODEL-ARCH-v3.md:30-38`).

**One FFN protocol.** `ffn(x, counters_gpu) -> out` for dense/MoE/TSCT/delta
(`ENGINE-PRO.md:70`). Base recipe FFN is widened dense single SwiGLU
(v3.1 D1, `NEXT-MODEL-ARCH-v3.md:303-310`); MoE is out of the base shape
pending the delta-C verdict (`NEXT-MODEL-ARCH-v3.md:284-285`). The E=1
identity fastpath is the shipped MoE form at E=1 (exact, bitwise,
`SPEED-100K.md:386-400`); E>1 capacity dispatch is a build-time kind that
ships only behind the router gates in §6.

**Loops / JEPA / multimodal / tape / keystore: sandbox seams, not hardcoded
out.** The engine composition points (pattern list in `build_model`, loss
list, token-id input) are exactly where these enter by promotion. Until
promotion, configs naming them refuse by name at load (template:
`graph.py` refusal list, `ENGINE-PRO.md:71`). Promotion gates are already
measured mostly-closed: JEPA weight 0, params removed (v3.1 D5,
`NEXT-MODEL-ARCH-v3.md:322-334`; every JEPA gate MEASURED FAIL,
`TRAIN-UNDERSTANDING.md:184-190`); loops NOT in pretrain base (v3.1 D2/D3,
`NEXT-MODEL-ARCH-v3.md:312-320`; real-text rejection
`TRAIN-UNDERSTANDING.md:31-34`); multimodal learning gate FAILED at smoke
budget, seam kept (v3.1 D11, `NEXT-MODEL-ARCH-v3.md:345-354`); tape
in-distribution working memory only, flag experimental (v3.1 D6,
`NEXT-MODEL-ARCH-v3.md:336-343`). Pretrain floor is token CE 100% with any
latent loss at weight 0 (`TRAIN-UNDERSTANDING.md:36-41`, `:192-197`).

**Quantization is a dtype policy at projection boundaries only** (ternary/
int4/fp4 in/out dtypes), never a Python branch on values
(`ENGINE-PRO.md:70-71`). Structural variation (loop passes, routing shape,
cascade windows) only at recapture boundaries (R7, §3).

## 3. Zero-sync hot path

### 3.1 Rules R1-R7 (enforceable restatement)

Hard rule for every module: Python control flow branches on shapes/config
(static), never on values (`ENGINE-PRO.md:53-56`). Census basis: prod graph
path today has 2 blocking waits + 1 blocking 24 B copy + host-serial batch
build + journal open/write/close per step (`ENGINE-PRO.md:30`); eager adds
~3 blocking syncs + ~12k launches (`ENGINE-PRO.md:28`, `SPEED-100K.md:382`).

- **R1 (no host sync in hot files).** Banned in `train/`, `model/` hot files
  and `kernel/` launchers: `.item(`, `.cpu(`, `.tolist(`, tensor `float()/bool()`,
  `torch.cuda.synchronize`, stream `synchronize`. Gate §3.2, allowlist =
  boundary files only, per line with reason (`ENGINE-PRO.md:88`).
- **R2 (scalars are tensors).** lr, clip threshold, decays, step index, NaN
  mask travel as device tensors end-to-end; host writes pinned staging
  before the step, double-buffered async. Kills the blocking 24 B coeff copy
  (S3, `ENGINE-PRO.md:23`, `ENGINE-PRO.md:89`).
- **R3 (counters on GPU).** One GPU int64 tensor; kernels/`add_` increment on
  device. Host `snapshot()` = 1 D2H copy (<=8 KB) at eval/checkpoint/flush
  boundaries only. `enable/check` discipline unchanged: one mechanism per
  counter, enabled-but-unrun raises (`ENGINE-PRO.md:90`).
- **R4 (data depth >=2).** >=2 pinned batches in flight; window indices
  prebuilt per epoch on GPU; step path issues at most one `non_blocking`
  copy. No `np.stack` of per-row slices, no pageable->pinned copy, no RNG
  draw inside the step (`ENGINE-PRO.md:66`, `ENGINE-PRO.md:91`).
- **R5 (journal async).** One fd at run start; records staged in a pinned
  ring; background thread flush every N=50 steps; fsync only at
  checkpoint/end. Stated trade: <=50 records lost on kill (checkpoint bounds
  loss to `ckpt_every` anyway) (`ENGINE-PRO.md:92`).
- **R6 (RNG on device).** Philox/counter-based with per-step offset tensor;
  host never draws in the step. Data-window RNG is host-side but precomputed
  per epoch under R4 (`ENGINE-PRO.md:93`).
- **R7 (static shapes).** Mid-step shapes static; structural variation only
  at recapture boundaries; value-dependent mechanisms are sandbox-only and
  refused at load (`ENGINE-PRO.md:94`).

Boundary-only operations, exhaustive: eval, checkpoint, capture,
`counters.check()` host read / `snapshot()`, journal flush, serve prefill
and token-on-request (`ENGINE-PRO.md:79-84`). Keep today's correct boundary
patterns: device-flag OR-reduce read only at eval (exemplar,
`ENGINE-PRO.md:44`), fused EMA/clip with no sync (`ENGINE-PRO.md:38-39`).

Async design summary: step = pure tensor composition
`step(x,y) = optimizer(clip(ema_guard(backward(forward(x,y)))))` with NaN
scrubbed arithmetically on device, never branched on (`ENGINE-PRO.md:78`).
Host work per step shrinks to: issue prebuilt batch copy (R4), write scalar
staging (R2, off critical path), launch replay, enqueue journal record
(R5). Loss/norm/counters reach the host only as one batched D2H copy of a
small staging tensor every N steps at flush (`ENGINE-PRO.md:80`).

Expected gain, labelled: graph mode +0.5-3% ESTIMATE (host gap 2-10 ms of
323 ms, unmeasured per-component; `<5%` plainly); deleting the eager variant
is worth +5-15% ESTIMATE vs historical eager but is a deletion, not a mode
(`ENGINE-PRO.md:98-102`). 600M same-MFU projection ~8.1k tok/s ESTIMATE,
formula only (`ENGINE-PRO.md:103`).

### 3.2 CI gate patterns (`verify/sync_gate.py`, §5)

AST-based (regex alone over-matches `float(dict)` config reads,
`ENGINE-PRO.md:6-7`). Applied to engine `src/` hot files; boundary files
allowlisted per line with reason (discipline of `tools/anti_slop.py`,
which today bans only `.item()`/`data_ptr` with 6 entries at
`eightbit_triton.py:269-274`, `ENGINE-PRO.md:233`):

```
R1:  \.item\s*\(            \.cpu\s*\(           \.tolist\s*\(
     float(<tensor-expr>)   bool(<tensor-expr>)  (AST: arg not literal/config)
     torch\.cuda\.synchronize        \.synchronize\s*\(\s*\)  (stream)
R8:  _mode\s*=\s*["'](eager|fallback|legacy|offload|resident|shadow)
     if\b[^:\n]*_mode\s*==  getattr\([^,]+,\s*["'][^"']*_mode["']\)
     os\.environ\.get | os\.getenv   (outside allowlisted startup device boundary)
     if\s+(DEBUG|verify)\b
```

Gate exit criteria: 0 hits in hot files; every allowlist entry names its
boundary reason. Census first (`tools/sync_audit.py`, 598 raw candidates,
69 hot, hand-classified; `ENGINE-PRO.md:6`), gate wired in Phase 1.

## 4. Kernel layer

### 4.1 Layout and parity contract

`src/dormouse_train/kernel/`, one file per op-family, one implementation
each. Repo-root `kernels/rmsnorm.py` (today's only root-kernel file) merges
in during Phase 3 and the root dir is removed; the external
`dormouse-kernels` wheel/sibling is a dependency, not engine src, and stays
outside the 6,800 budget. Pure-Python/torch references live in
`verify/references/`, never beside kernels (`ENGINE-PRO.md:74`).

Parity requirement per op (v3-compare style): fixed inputs, bitwise compare
where the spec says bitwise else stated tolerance read from the OpenSpec
spec delta (runner refuses without `TOLERANCE:`), counter fires per call
(`ENGINE-PRO.md:300-302`). Promotion proof standard is already met once in
tree: Adam bucket bitwise (max rel err 0.0, `SPEED-100K.md:805-806`), MoE
fastpath bitwise 0.0 (`SPEED-100K.md:396-398`).

### 4.2 Per-op implementation decisions (from SPEED-100K profile at read time)

Profile basis: named GEMM ~243 ms, named non-GEMM ~141 ms of 802 ms
self-CUDA eager; ~418 ms long tail <10 ms/row (quantise/pack, norms, RoPE,
ternary rebuild); ChunkKDA 39 ms; AdamW8Bit 28.1 ms + 395 launches;
`copy_` [2048,32768] 11.6 ms; elementwise tail 12.3 ms
(`SPEED-100K.md:366-382`). Shares (older step): fwd GEMM 3.1%, fwd non-GEMM
20.6%, bwd GEMM (bf16) 31.5%, bwd non-GEMM 34.5%, Adam 3.6%, data 6.5%
(`SPEED-100K.md:50-51`).

| op | implementation | decision + evidence |
|---|---|---|
| GEMM fwd (fp4) | vendor `scaled_mm` (cuBLAS/cutlass) | **Adopt vendor, reject hand Triton GEMM.** Measured 483 TFLOP/s, 87% of fp4 peak (~555 TFLOP/s implied); no headroom for a hand kernel, parity risk only (`SPEED-100K.md:26-29`) |
| GEMM bwd dx | bf16 dense (cuBLAS) in engine | **fp4 dx rejected under graph.** Bisected `cuGraphLaunch` segfault (dx-only, checkpointed capture, >=3584 tok); refused at load for `dx`/`both`+graph (`SPEED-100K.md:307-341`). fp4 dx eager = sandbox only; re-entry needs a driver-level repro, not a flag (`SPEED-100K.md:351-353`) |
| GEMM bwd dw | Triton `quantise_pair` (fused row+dw tpack, one pass) + fp4 `scaled_mm`; deferred-scale stash identity | **Adopt kernel, default flip gated.** Pack reuse already existed (`SPEED-100K.md:66-67`); stash fix: dw scale-grad rel err median 0.278->0.0044, no sign flips, cliff gone @500 where pre-fix onset was 359 (`SPEED-100K.md:612-623`, `:665-674`). But whole-step gates fail today: G2 x1.03@8192 / x1.075@16384 vs >=1.2 (`SPEED-100K.md:154`); 2000-step gate FAIL on \|Δeval\|, no cliff (`SPEED-100K.md:676`); 4000-step literal FAIL in dw-better direction, attribution confounded by ctrl excursion (`SPEED-100K.md:890-907`). Blueprint gate: one-sided Δeval <= +0.02 AND no cliff over >=2000 steps + one clean ctrl rerun; flip by replacement change only |
| quantise/pack (ternary, fp4 rows/pair) | Triton fused kernels | **Adopt.** Chunked `quantise_pair` for K>1024 byte-identical dw pack (`SPEED-100K.md:88-99`); padded dw fp4 coverage 56->89/step at 16384 (`SPEED-100K.md:95-99`). Single quantise impl kills dup pairs 6/10 (`MINIMAL-ENGINE.md:207-214`) |
| KDA chunk/recurrence | Triton ChunkKDA | **Adopt, Lean-gated.** 39 ms/step eager (`SPEED-100K.md:372`); chunk=64 exact form (`NEXT-MODEL-ARCH-v3.md:72`). Capability `kda-recurrence` blocked on Lean L5 (§5), engine work does not block on it (`ENGINE-PRO.md:216-218`) |
| RMSNorm | Triton fused (absorbs root `kernels/rmsnorm.py`) | **Adopt.** Precedent `rmsnorm-kernel` OpenSpec change (`ENGINE-PRO.md:160-163`); norms sit in the 418 ms tail (`SPEED-100K.md:378-380`) |
| masked softmax | compiled epilogue inside compiled step (torch-generated) | **Adopt compile-generated; no standalone Triton in v3.** No profile row names softmax separately; a Triton softmax earns its place only if Phase-3 profiling names it. Lean L1/L2 gate the attention protocol either way (§5) |
| Adam bucket update | Triton `_update_batched` (pointer-table buckets) | **Adopt as THE optimizer kernel.** 395->2 launches at prod shape, bitwise parity fp32+bf16, 21.0->9.0 ms isolated (`SPEED-100K.md:763-787`, `:805-827`); eager/offloaded duplicates deleted (dup pair 3) |
| clip + EMA epilogues | Triton descriptor-table kernels | **Adopt (keep).** Already zero-sync, fused (`ENGINE-PRO.md:38-39`); PerParamClip keeps `nan_to_num_` + ceilings (must-not-delete, `MINIMAL-ENGINE.md:326-338`) |
| MoE expert GEMMs + dispatch | cuBLAS expert linears; dispatch = compiled torch ops; E=1 identity fastpath is THE E=1 path | **Adopt fastpath, sandbox E>1 capacity path.** Fastpath exact (router grad `None` vs zeros stated), x1.046 graph (`SPEED-100K.md:386-400`, `:281-284`); capacity sort/gather/pad/scatter was the top non-GEMM cluster pre-fix (`SPEED-100K.md:270-275`) |
| embedding / CE logits chunk | chunked torch (exists) | **Keep; no custom kernel in v3.** `copy_` [2048,32768] 11.6 ms/step is a tail row (`SPEED-100K.md:374`); revisit only if Phase-3 profile promotes it |

Non-GEMM attack order for Phase 3 profiling (measured ranking, eager):
MoE dispatch cluster (removed by fastpath) > AdamW8Bit 24.6-28.1 ms >
ChunkKDA ~31-39 ms > glu ~17 ms > quantise ~18 ms (`SPEED-100K.md:301-303`,
`:366-377`). The 55% non-GEMM wall is kernel work, not config
(`SPEED-100K.md:33-36`); batch/EMA/ckpt levers together <=x1.1
(`SPEED-100K.md:198-199`).

### 4.3 DeepSeek steals: PENDING (doc absent at read time)

`research/DEEPSEEK-STACK.md` did not exist at read time (verified `ls`).
No adopt/reject below is decided; each row states the exact question the
doc must answer and the measurement that decides. Do not fill these in from
general knowledge when the doc lands; fill from its cited evidence.

| candidate steal | status | exact question for DEEPSEEK-STACK.md | deciding measurement here |
|---|---|---|---|
| FP8 GEMM patterns (block scaling layouts) | PENDING | What scaling layout (per-tile/per-row, block sizes) and what measured whole-step speedup vs nvfp4 `scaled_mm` (ours: 483 TFLOP/s fwd, `SPEED-100K.md:26-27`) on sm-class hardware comparable to RTX 5070 Ti? | Micro-bench at prod shapes + parity vs `verify/references` + G2-style whole-step gate >=1.15x same-window |
| MLA (multi-head latent attention) KV lessons | PENDING | What latent KV compression (ratio, dequant error) at train window 4096, and does MLA replace or complement our CSA/HCA compressed-KV roles (`NEXT-MODEL-ARCH-v3.md:59-66`)? | Needle/retrieval gate on a compression-trained checkpoint; plug-in mean-pool HCA already FAILS 4/4 (`NEXT-MODEL-ARCH-v3.md:54-57`), so only trained-from-scratch comparisons count |
| MoE balancing (aux-loss-free bias etc.) | PENDING | Measured router behavior at E=8..36/k=2 vs our `balance_bias` step 0.001 clamp +-1 (`STABLE-SCALE.md:74`): assignment entropy, dropped fraction, router grad norm? | `moe-router` script gates (§6): grad>0, entropy journalled, `dropped=0`. E=1 prod shape is inert by design and unaffected |
| PD disaggregation (prefill/decode split) at 1-2 GPUs | PENDING | Prefill:decode measured ratio in our serve path, and transfer cost/benefit with no NVLink-class fabric on 1-2 consumer GPUs? | Serve profile (prefill `.cpu()` boundary cost, `ENGINE-PRO.md:49`); default reject at 1-2 GPUs unless bench shows a named >10% win |

Related pending docs: `VRAM-LEAN.md` absent, economy Tier-2 status PENDING.
Questions it must answer: Tier-2 bytes/param and peak GiB at 191M/600M vs
incumbent 3.045 GiB (`SPEED-100K.md:20`); which state is offloaded (Adam
offload arm syncs today, `ENGINE-PRO.md:37`); quality parity evidence at
>=2000 steps. Until then §2 fallback governs.

## 5. Verification stack

### 5.1 Lean statements (spec layer, 0 runtime cost)

Seed exists: `wt-v3/v3/lean/V3.lean` 106 lines proves ternary clamp/round
idempotence, masked-sum empties, scalar RMSNorm zero, KDA linearity
(`ENGINE-PRO.md:187-194`). Extensions owed (statement -> runtime mirror;
both gates required: Lean proves spec, numeric tests prove kernel matches
spec; total ~15-28 agent-days, L1+L2 first, L5 last and non-blocking for
engine work except its own capability):

| id | statement | runtime mirror |
|---|---|---|
| L1 causal mask | masked softmax output at `i` depends only on scores `<=i` (`ENGINE-PRO.md:210`) | prefix-invariance: perturbing future tokens changes no past logits (exact) |
| L2 softmax | defined iff >=1 unmasked; probs >=0, sum 1 (`ENGINE-PRO.md:211`) | property test: random logits sum=1+-1e-6; all-masked row refused/NaN per spec |
| L3 RMSNorm bound | `s^2=mean(x^2)+eps`, `eps>0` => \|rmsRow x_i\| <= w_i*sqrt(n) (`ENGINE-PRO.md:212`) | reference test + bound assert on random rows |
| L4 ternary error | nearest-even+clamp: \|s*code(x/s)-x\| <= s/2 unsaturated, stated bound else (`ENGINE-PRO.md:213`) | `test_ternary`-style error-bound sweep over scales/shapes |
| L5 KDA invariants | (a) chunk-parallel step = sequential fold; (b) \|a\|<=1 => geometric state bound (`ENGINE-PRO.md:214`) | chunk-vs-recurrent parity + state-norm bound assert |

CI gate: `lake build 2>&1 | tee lean.log; ! grep -q sorryAx lean.log` plus
`grep sorry` over sources (wt-v3 `check.sh` prints axioms but never asserts;
`ENGINE-PRO.md:195-203`). Pin `lean-toolchain` explicitly (absent in wt-v3);
Std-only keeps builds <1 min target (`ENGINE-PRO.md:216-220`). Every kernel
capability spec names its Lean id + mirror test (OpenSpec rule,
`ENGINE-PRO.md:156-159`).

### 5.2 Runtime gates and `verify/run_all.sh` order

```
verify/run_all.sh:  sync-gate -> import-boundary -> openspec-validate
                    -> lean_check -> parity (vs verify/references/) -> bench smoke
```
(`ENGINE-PRO.md:307`.) Red verify stage blocks merge like a red test stage.
Parity measured before/after every migration phase against pre- and
post-change trees (`ENGINE-PRO.md:318-322`). Gates:

- sync gate: §3.2 patterns, 0 hits in hot files.
- import-boundary test: engine imports nothing from `verify/sandbox/research`;
  internal direction per §1 (`ENGINE-PRO.md:314-317`).
- conventions: one public class/module or `__concepts__`; file-size ratchet
  (660 cap, growth rule) green.
- OpenSpec: `openspec validate --all --strict`; archive only with tasks done
  + evidence, 2-debugger gate (implementer + 2 verifiers, distinct written
  angles), Lean green where touched (`ENGINE-PRO.md:176-183`).
- runtime mirrors: L1-L5 table above; counters fire per kernel call;
  NaN-guard and clamp-signal tests are must-not-delete
  (`MINIMAL-ENGINE.md:326-338`).

### 5.3 CI stages and Phase-0 (P0) fixes

Stages (target pipeline, `ENGINE-PRO.md:247-257`; audit gaps
`CI-AUDIT.md:94-153`):

| stage | trigger | exact gate | notes |
|---|---|---|---|
| fast (<=2 min goal) | PR | ruff check+format, mypy src, file-size ratchet, anti-slop/sync census, openspec validate, lean build+no-sorryAx, import-boundary | split from full `check.yml` today (`ENGINE-PRO.md:232-237`) |
| parity | PR (`verify` stage) | `verify/run_all.sh` parity + bench smoke | blocks merge (§5.2) |
| check | PR+push | `make check` = ratchets -> ruff -> mypy -> full pytest+cov -> repro, one command local==CI | today order/install differ local vs CI (`CI-AUDIT.md:63-92`) |
| GPU smoke | nightly/on-merge, self-hosted | `pytest -m gpu` gated `GPU_RUNNER_ONLINE` | card-bound by design; never per-PR blocking (`CI-AUDIT.md:113-123`) |
| nightly | cron | full suite at unified cov floor + `make regression` band + GPU smoke + auto-issue | regression step broken today (P0-2) |
| release | tag `vX.Y.Z` | full tests -> `uv build` -> clean-venv install + `dorm-train` entrypoint smoke -> artifact SHA256 -> GH release; build job secret-free, publish in protected env | credential split absent today (`CI-AUDIT.md:125-133`) |

Phase-0 P0 fixes (from `CI-AUDIT.md:155-177`, `ENGINE-PRO.md:230-245`;
Phase 0 in §7):

1. **Ratchet rebaseline.** Red on clean `origin/main` (19 FAILs; dirty HEAD
   25): split-or-cap-raise `config_validate/loops/lowbit_mm/model/trainer`
   under 660 cap (5 cap FAILs), rebaseline growth files same PR. Verify:
   `bash tools/file-size.sh` exits 0 on a clean `origin/main` worktree.
2. **Regression target.** `nightly.yml:44-45` calls `make regression`; no
   such target exists, nightly cannot pass that step. Add seeded 200-step
   band target (or delete step+claims). Verify: `make -n regression` exit 0.
3. **Frozen sync on main.** `origin/main` still `sed`+`uv add` + non-frozen
   sync; fix exists only unmerged. Land `siblings`+`uv sync --frozen` hunks
   in all 4 syncing workflows. Verify: `grep -rn 'uv add' .github/workflows/`
   empty.
4. **Required checks + protection reality.** Only `check` is a required
   context; 0 approvals, `enforce_admins:false`, triage script only comments
   (never `setFailed`). Add `affected`+`review` contexts once green,
   `enforce_admins:true` (owner decision), triage `core.setFailed`.
   Verify: `gh api .../branches/main/protection` re-probe.
5. **CODEOWNERS.** Absent today. Add by module (`kernel/`, `lean/`,
   `openspec/specs/`, `train/` step -> owner; `.github/` human-only); flip
   `require_code_owner_reviews` GitHub-side (owner UI action, not a file).
6. **Coverage unify.** Config floor 80 vs nightly CLI 93: measure once on a
   clean tree, set one number in `pyproject.toml` + `nightly.yml` (80 until
   Phase-4 deletions land, then 93; `ENGINE-PRO.md:238`).
7. **Artifact hashes + secrets on PR.** Publish SHA256 of `dist/*` in release
   notes; add `pull_request:` trigger to the `security.yml` secrets job
   (today weekly+main only, so PR-branch secrets scan only after merge).
   Quick win with these: `timeout-minutes` + concurrency groups on
   deps/security/triage (no timeout today = 360 min default,
   `CI-AUDIT.md:145-153`).

## 6. Scaling rules baked in (STABLE-SCALE)

Each rule ships in `core` config validation + `train` journal counters + a
named gate. Width breaks first, already at d=768 (final/emb 5.67, token
signal ~3% of final variance; depth rule `0.02/sqrt(2L)` measured correct)
(`STABLE-SCALE.md:10-12`, `STABLE-SCALE.md:27-50`).

| axis | baked rule | gate |
|---|---|---|
| init fan-in | `std_nonwrite = 0.02*sqrt(768/fan_in)`; `write_std = 0.02*sqrt(768/fan_in)/sqrt(2L)`; emb stays `1/sqrt(d)`; KDA `proj` calibrated separately (2.8x delta anomaly at d=256, unverified at `c_lat=64`) (`STABLE-SCALE.md:69`) | width grid: `delta_mean(d2048)/delta_mean(d768)` in [0.8, 1.25]; judge absolute delta RMS, not final/emb |
| muP LR table (d_ref=768, to be fitted) | embed/head + hidden AdamW8Bit matrices + router: x(768/d); Muon hidden: x1 in RMS terms (sandbox only); vectors/norms/biases/`.scale`/`a_bias`: x1 (`STABLE-SCALE.md:79-88`) | width sweep 768/1024/1536/2048, L12, ternary shipping arm, 1500 steps/cell, LR cells {const, mup x0.3/1/3}: fit log-log slope (expected ~-1 Adam; slope ~0 falsifies transfer) (`STABLE-SCALE.md:95-108`) |
| KDA decay init | per-channel log half-life grid H in [16, max(4096, target)]: bias = `ln(ln2/H)` (small-softplus branch); chunk=64, state carried across chunks; floor `alpha>=max(repr(chunk), backward(gamma))` kept (min half-life 0.51 tok at floor 0.258) (`STABLE-SCALE.md:72`) | `kda-state` script: state RMS flat over >=32 carried chunks (done at init; trained/long-stream unverified, `STABLE-SCALE.md:160-162`) |
| RoPE / context claim | base 1e4 fixed; table built only at train window (4096); seq>max refused loudly (today). 4M claim verbatim: KDA state + CSA fp8 off-GPU + HCA latents, "no exact attention beyond the trained 4,096-token RoPE range" (`NEXT-MODEL-ARCH-v3.md:229-235`). Extension needs NTK-aware scaling `theta' = theta*s^(d/(d-2))` + retrain at new window, never a 4M table (1.024 GB/layer fp32) (`STABLE-SCALE.md:73`) | `seq_len` <= trained window enforced; accounting script rope bytes |
| router liveness | init std propto 1/sqrt(d); E=1 inert by design (fastpath, grad None stated); E>1 gates: router grad >0, assignment entropy journalled, `dropped=0` (capacity overflow silently shrinks output today); 35B E=36 top-2 shared=1 staged only (`STABLE-SCALE.md:74`) | `moe-router` script (E1 grad None vs E8/k2 25.3 done); per-run dropped/entropy journal |
| ternary scale guards | clamp `.scale >= 0.25*scale_RMS(shadow)` after each step (or log-parameterise); journal min/max scale; canary abort below 0.25x init (spike precedent 1.36e33 on `beta.scale`) (`STABLE-SCALE.md:75`) | `scale-init` script (done); per-run min-scale>0 assert |
| grad clip / EMA | global clip as RMS ceiling `rms_ref*sqrt(N_grad)` (fixed norm 1.0 clips ~4x harder at 3B); PerParamClip ceilings kept; EMA token-window decay or off >=3B, never promote without live-vs-average W1 gate (`STABLE-SCALE.md:77`) | journal grad RMS vs clip fraction per rung |
| optimizer routing | by name class, not ndim: `*.conv.weight`, `a_bias`, delta factors -> AdamW (Muon `route()` REFUSES 3D KDA conv today; no shipped config uses Muon); embed/head excluded from Muon; 8-bit beta2=0.999 default, choice journalled (`STABLE-SCALE.md:76`) | builder test: every named param of KDA+MoE+Delta stack has a route, zero refusals |
| resume identity | `_RESUME_KEYS` += `rope, attn_parallax, kda_chunk, kda_gamma, factor_bits, hi_precision_blocks, delta_*, moe_dispatch, moe_capacity, loop_gqa_every` + new `csa_m/hca_m/csa_topk/swa_window/indexer_*` + `attn_pattern` (misses today are same-shape function changers maskable by `load_state_dict`) (`STABLE-SCALE.md:77`, `NEXT-MODEL-ARCH-v3.md:274-275`) | unit: resume with `kda_chunk` 64->128 refuses by name |

Norm placement carried: pre-norm RMSNorm only in pretrain; loop `pure`+post-LN
form is a labelled research arm, never pretrain default (`STABLE-SCALE.md:70`).

## 7. Migration plan

Sequencing vs PR1-PREPRED pipeline, binding: **PR1 infra first.** PR1
(`infra/freeze-drift-allowances`: freeze patterns, `code_identity`,
`--allow-code-drift`, fla pin; minimal self-contained port in
`PR1-PREPARATION.md:32-100`) merges to `origin/main` before any engine
phase; Phase 0 lands as PR1 tranche 2 on the same base (frozen-sync hunks
are explicitly "the first PR off origin/main", `CI-AUDIT.md:170-174`).
Reason: Phase 1 rewrites journal/counters adjacent to PR1's checkpoint
ports, and Phase 4 deletes/moves modules PR1's freeze patterns name
(`keystore./loop_gates./step_jepa./tape.` patterns become inert regexes,
harmless; `PR1-PREPARATION.md:37-40`). No engine phase touches checkpoint
identity before PR1 is on main.

Each phase: OpenSpec change first (tasks = flag+counter first where a flag
survives at all; under R8 most phases are pure replacements) ->
implement replacement in place -> `verify/` parity before/after -> delete
old impl same change -> archive after 2-debugger gate -> `git revert`
rollback (clean precisely because no runtime flag holds the old path,
`ENGINE-PRO.md:343-349`).

| phase | OpenSpec change | files touched | src LOC delta (alloc.) | test gate (exact) | rollback |
|---|---|---|---:|---|---|
| 0 CI fixes + ratchet | `ci-frozen-gates` | `.github/workflows/{check,pr-fast,nightly,release,security,deps,triage}.yml`, `Makefile`, `pyproject.toml`, `tools/file-size.sh` baseline, `CONTRIBUTING.md`, `.github/CODEOWNERS`, PR template (OpenSpec/Lean lines) | 0 (tools/CI only) | `bash tools/file-size.sh` exit 0 (clean tree); `make -n regression` exit 0; `uv lock --check`; `grep -rn 'uv add' .github/workflows/` empty; `openspec validate --all --strict`; coverage floors grep-equal | revert change commit |
| 1 sync elimination | `zero-sync-step` | `core/` counters+journal, `train/{trainer,step,graph->compiled}` composition, optimizer coeff staging (R2 double-buffer), delete S2 duplicate `float(loss)` | -150 | `python verify/sync_gate.py` hot=0; paired 200-step Δloss<=0.02 + counters identical at eval reads; tok/s within noise of baseline | revert |
| 2 data pinned pipeline | `pinned-data-pipeline` | `data/bin.py`, trainer batch site, `train/` host buffers | -78 | batch-identity test bitwise per `(seed,step)`; warm-step host-gap timer <1 ms; `make check` | revert |
| 3 kernel consolidation | `kernel-consolidation` + per-op: `ternary-quant-kernel`, `rmsnorm-kernel`, `masked-softmax-kernel`, `kda-recurrence-kernel`, `lowbit-mm`, `adam8bit-bucket`, `clip-epilogue` | `model/{lowbit_mm,fp4_bwd,quant,kda}.py` -> `kernel/`; root `kernels/rmsnorm.py` -> `kernel/`; refs -> `verify/references/`; new `model/csa_hca.py` (P2 list `NEXT-MODEL-ARCH-v3.md:259-278`) | -300 | `verify/parity/` all green (bitwise/tolerance per spec); `tests/test_fp4_pair_pack.py tests/test_quant.py` green; graph replay test passes; dx+graph refusal tests green; Lean L1/L2 for attention capability | revert per op change |
| 4 module split + dead deletion | `engine-module-split` (+ MINIMAL batches a-e as sub-changes) | whole tree per MINIMAL-ENGINE order: (1) DELETE-CANDIDATE 21 files 3,551 lines, (2) never-enabled mod/mor/tape/scratch/vision 689, (3) remaining FLAG batches 4,946, (4) config prune 106 fields + AntiHalluc, (5) dedupe/trim kept files, (6) serve trim (`MINIMAL-ENGINE.md:267-324`) | to <=6,800 total (~-2,400 this phase) | counter script <=6,800 (§8.1); `make check` full green; conventions test; import-boundary test; 20-step logits diff 0 on `train138m.toml`; cont_v2 `warm_start` CPU load; `dorm plan` unchanged on prod configs; configs naming deleted keys refuse `LoudError` | revert per sub-change; moved experiments land in `sandbox/` same commit |

Phase gates that must not weaken (MINIMAL-ENGINE must-not-delete list,
`MINIMAL-ENGINE.md:326-338`): NaN guard one-host-read design, PerParamClip
`nan_to_num_` + ceilings, `alpha_clamped` eval journal, MissingReport
wiring counters, resume overwrite refusal + code_identity, CUDA-graph+fp4dx
load refusal pattern. Coverage floor stays 80 until Phase 4, then 93
(§5.3 item 6). PR1-coupled deferrals in `PR1-PREPARATION.md:102-125`
(checkpoint-hardening tests, identity-block tests) schedule inside their
own changes, not smeared into Phase 1.

## 8. Acceptance: "v3 engine done"

All criteria measured by the named command; no criterion waived by prose.
Count: 14.

1. **LOC:** `src/` code lines <= 6,800 by the MINIMAL-ENGINE counter
   (non-blank, non-comment-only per `*.py`; `MINIMAL-ENGINE.md:14`), with
   per-package budgets of §1.1 (ratchet-enforced).
2. **Sync gate:** `python verify/sync_gate.py` exit 0, 0 hits in hot files
   (§3.2 patterns incl. R8 alternate-path forms); allowlist entries all
   boundary-reasoned.
3. **Import boundary:** `python verify/import_boundary_test.py` exit 0
   (engine imports nothing from `verify/sandbox/research`; direction §1).
4. **Ratchet:** `bash tools/file-size.sh` exit 0 on clean tree.
5. **Throughput:** compile bench (`verify/bench/`, clean card or bracketed
   same-window) tok/s >= prod incumbent at same config (25,340 @191M/8192
   reference, `SPEED-100K.md:18-20`); zero-sync component reported
   separately as ESTIMATE range, not booked as measured.
6. **Parity:** `verify/parity/` all ops green vs `verify/references/`
   (bitwise where spec'd); replay determinism check green.
7. **Lean:** `lake build` green + `! grep -q sorryAx` + no `sorry` in
   sources; L1-L5 statements present with mirrors (§5.1).
8. **OpenSpec:** `openspec validate --all --strict` green; no unarchived
   change older than its phase; specs populated by archive only.
9. **CI:** required checks (fast, parity/verify, check, openspec, lean,
   sync-gate, import-boundary) green on `main`; `enforce_admins:true`;
   CODEOWNERS present. Nightly green incl. regression band.
10. **Full suite:** `make check` exit 0, coverage >= unified floor (93 after
    Phase 4), 0 skipped beyond pre-existing GPU-only skips named in the PR;
    no test deleted/weakened without its module dying in the same change
    (counts reported per `MINIMAL-ENGINE.md:344-346`).
11. **Regression band:** `make regression` within +-0.10 of baseline, or
    baseline rebaselined in the same commit with stated reason.
12. **Safety refusals:** dx/both+graph load-refusal tests green; configs
    naming sandbox mechanisms refuse by name; resume-identity unit
    (`kda_chunk` 64->128 refuses) green (§6).
13. **Scaling gates:** init width-grid flatness assert
    (`delta_mean(d2048)/delta_mean(d768)` in [0.8,1.25]) green; muP sweep
    run and slope adopted or transfer falsified in writing (§6).
14. **Single-path proof:** grep for §3.2 R8 patterns = 0 in `src/`;
    exactly one optimizer, one serve path, one attention/FFN protocol per
    kind in tree (module census vs §1.1); `sandbox/` promotion log shows
    every engine behavior change as a replacement change.

Skipped by design (add when measured): standalone Triton softmax/GEMM
(§4.2), PD disaggregation (§4.3), L5 proof blocking engine merge (gates
`kda-recurrence` capability only). Upgrade paths are the named gates, not
flags.

## Appendix: pending inputs and re-read triggers

| doc | absent at read time | blocks | exact owed content |
|---|---|---|---|
| `research/DEEPSEEK-STACK.md` | yes | §4.3 decisions only | FP8 layout+speedup vs nvfp4; MLA ratio/error/interaction with CSA-HCA; MoE balancing measurements at E>=8; PD applicability at 1-2 GPUs with transfer costs |
| `research/VRAM-LEAN.md` | yes | Tier-2 branch choice in §2 | Tier-2 bytes/param + peak GiB @191M/600M vs 3.045 GiB incumbent; offloaded state list; >=2000-step quality evidence |
| `research/ENGINE-COMPILE.md` | yes | candidate choice (A/B/C) in §2 | bench-gate table per composition (tok/s same-config, parity, replay determinism, capture cost) in its §-gate form; blueprint gate in §2 is the fallback spec until it lands |

Non-blocking carried debt (nothing above waits on it): CSA/HCA builder kinds
P2 (`NEXT-MODEL-ARCH-v3.md:251-278`), vocab-65536 validator extension,
three-block 3-seed confirmation, delta-C FFN verdict, tape second seed
(`NEXT-MODEL-ARCH-v3.md:280-292`).
