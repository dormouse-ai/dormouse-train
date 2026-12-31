# SPEED-100K: path from ~25k to 100k tok/s at 191M (RTX 5070 Ti, 16 GB)

2026-12-12. Production config unless stated: `configs/train138m.toml`
(191,351,292 params, seq 2048, pack_docs 4 = 8,192 tok/step, ternary weights,
`lowbit_mode="nvfp4"` forward, `lowbit_backward="off"` (bf16 backward),
`grad_checkpoint=true`, `cuda_graph=true`, `optimizer="adamw8bit"`,
`weight_average=0.995`, seed 7). Arm configs: `configs/speed100k/*.toml`
(production defaults untouched). Runner + raw logs:
`research/speed100k_data/{run_arms.py,summary.jsonl,arms*.log,g1_out.txt,fwd_parity.log}`.
Journals: `runs/speed100k/<arm>/run.jsonl`.

**Measurement condition (load-bearing).** The card was never free: after a
~10 min queue-wait, co-tenant jobs (step_jepa/litmatch/loops protos, 4–11 GB)
shared the GPU for every run below (`shared_gpu=true` in every summary row).
Identical-config control reruns moved 15,641 → 19,751 tok/s across windows
(±20%). Only **within-window ratios** (same busy set, bracketed by controls)
are decision-grade; absolute tok/s below are shared-depressed and labelled.
Clean reference (unshared): `runs/train138m/run.jsonl` median 25,340 tok/s
(all 146,487 steps), last-5,000 median 24,709 tok/s, step_s median 0.3233,
peak 3.045 GiB.

## Ceiling arithmetic (verdict first)

- 100k tok/s × 191.35M × 6 = **114.8 TFLOP/s useful**. bf16 peak on this card
  ~90.5 TFLOP/s ⇒ a bf16-GEMM path cannot reach 100k at any MFU. Confirmed.
- Forward is already fp4: measured 483 TFLOP/s forward GEMM, 87% of fp4 peak
  (`research/SPEED-LEVERS-FINAL.md`); bf16 backward measured 81 TFLOP/s there.
  Implied fp4 peak ≈ 555 TFLOP/s. At 100k tok/s the backward needs
  76.5 TFLOP/s (4·N·D of the 6·N·D) — GEMM-wise feasible on fp4 (~14% MFU),
  impossible on bf16 backward if backward alone used the whole peak.
- **But GEMMs are not the wall.** Retraction-era profiling
  (`research/PACK-FIGURE-RETRACTED.md`, 2026-12-09): backward GEMM 226 ms of a
  718 ms step (31.5%), forward+backward **non-GEMM 396 ms (55%)**; even free
  GEMMs cap the step at ×1.54 ⇒ ~38k tok/s clean. 100k needs the non-GEMM
  backward (norms/activations/KDA/MoE kernels) mostly eliminated plus full
  fp4 coverage — kernel work, not config. **100k as configured: not reachable.**
  Measured best stack (below) projects to ~29k clean.

## Step 1 profile (production config)

From `runs/train138m/run.jsonl` (146,487 steps, verified this session):
step_s median 0.3233 s / 8,192 tok = 25,340 tok/s; p90 step_s 0.4386;
eval-boundary steps median 0.3234 vs non-eval 0.3233 ⇒ **eval is outside
`step_s`** (trainer journals before eval; `trainer.py` step window
573→661 includes data read, step, EMA update). Counters at eval:
`lowbit_bwd_dx_dense`+`lowbit_bwd_dw_dense` 20,600 each per 200 steps,
`lowbit_fp4` (forward) 41,200, `lowbit_gemm_share` 0.3047, peak 3.045 GiB.
Phase shares are **not** in the journal; the repo's measured split
(`research/PACK-FIGURE-RETRACTED.md`, older 718 ms step, same model shape):
forward GEMM 3.1%, forward non-GEMM 20.6%, **backward GEMM (bf16) 31.5%**,
backward non-GEMM 34.5%, AdamW8Bit 3.6%, data 6.5%. Current clean step is
323 ms (graph capture era), so absolute ms do not transfer; shares are the
citeable profile. EMA/clip/optimizer tails have no separate journal timing;
clip is inside the captured graph, EMA update is inside `step_s`
(`trainer.py:641-653`), measured by arm below (+2.5%, not the historical
+17.5% of `research/SPEED-HONEST.md`'s different step).

## fp4 forward+backward: audit, implementations, gates (owner priority)

### Audit findings

- Plumbing is complete: `lowbit_backward∈{off,dx,dw,both}`
  (`config.py:79`, `config_load.py:147`, validate `config_validate.py:100`) →
  `trainer.py:162` / `model.py:87` `lowbit_mm.set_backward`
  (`lowbit_mm.py:89-109`). Default `off` in every shipped config.
- Forward pack reuse **already existed**: `fp4_bwd.quantise_pair`
  (`fp4_bwd.py:376`) writes row pack + dw tpack in one pass, published via
  `put_tpack` (`fp4_bwd.py:428`) and taken in backward
  (`lowbit_mm.py:515-521`, counter `bwd_dw_fused`). It was gated to
  `k ≤ 1024` (`fp4_bwd.py:389` old), so every **down-projection (K=3072)**
  repacked its activation in the backward (`bwd_dw_pack`). The brief's
  "packing = 73%" is the **retracted projection**: `research/PACK-FIGURE-RETRACTED.md`
  (6fe9073, 2026-12-09) measured the pack at 0.28% of step, fusion saving
  25.8 µs/site. Packing is not the whole-step lever; GEMM coverage is.
- Coverage gaps at 8,192 tok/step (200-step journal counters, pre-fix):
  dx fp4 fired 89/103 projections/step, **dw fp4 only 56/103**; dw fell back
  to dense on every padded window (`lowbit_mm.py` old `:509` `and not padded`),
  `bwd_pad` fired 33/step (MoE ragged expert shapes).
- Ragged correctness pre-existed `648×768` bitwise-vs-padded for dx
  (`tests/test_fp4_pair_pack.py:190-222`) but dw took dense there.
- Harness `tools/fp4_bwd_ab.py` present and reused as designed (dry-run:
  four arms validated; gate both/off ≥1.2×, max|Δloss|≤0.02/50 steps,
  `bwd_pad==0` hard refuse). Direct production-geometry arms were used for
  G2 (harness is SFT/4,096-shape; owner allows either).

### Implementations (this session, behind existing flags, defaults unchanged)

1. **Chunked quantise_pair for K>1024** — `fp4_bwd.py` `_quant_pair_kernel`
   gets a second grid axis (one program per 1024-column chunk); the old
   `k > 1024` refusal is removed. Row scale is per-chunk above 1024 (each
   chunk's amax, written into the per-16-group slots the GEMM already reads);
   dw pack is per-column so it stays **byte-identical** (new test
   `test_wide_rows_chunk_the_pair_without_changing_the_dw_pack`, K=3072).
   Result: down-projections now take `bwd_dw_fused` instead of repacking.
2. **Padded dw runs fp4** — removed `and not padded` from the dw condition
   (`lowbit_mm.py:506-516`): `g`/`xf` already carry zero pad rows, which
   contribute nothing to `gᵀ·x`. Test updated: 648-row window now asserts
   `bwd_dw_fp4==1`, `bwd_dw_dense==0`, dw grad rel ≤0.01 vs aligned
   reference. Effect at 16,384 tok/step: dw_fp4 56→89/step, dw_dense 47→14/step.
3. Tests: `tests/test_fp4_pair_pack.py` 7/7 pass (incl. byte-identity over
   100 shapes ≤1024 unchanged). Ruff check+format clean on touched files.

### G1 correctness (fixed batch, grads vs dense bf16 backward, rel err)

| shape | dx-only | dw-only | both | ragged 648 |
|---|---:|---:|---|---|
| 8192×768→3072 | 0.1196 | 0.1346 | 0.1196 / 0.1346 | — |
| 8192×3072→768 | 0.1162 | 0.1345 | same | — |
| 648×768→128 | 0.1108 | dense 3e-5 | dx pad=1 | dw now fp4, rel ≤0.01 vs aligned |

Counters fire per arm as claimed (pre-fix K=3072: `bwd_dw_pack=1,quantise_pair=0`;
post-fix test + 500-step arm: `bwd_dw_fused` = all dw_fp4 calls).
Forward parity at step 0, fixed batch: nvfp4 vs bf16-forward loss
11.125 vs 11.125, **Δ=0.000** (bf16 loss scalar; `fwd_parity.log`).

### G2 whole-step speed (direct 200-step arms, shared, bracketed)

| arm (8192 tok) | tok/s median | vs control (same window) | peak GiB |
|---|---:|---:|---:|
| control A / B | 18,998 / 19,751 | bracket | 2.98 |
| fp4 dx | 16,555* | *different window, invalid ratio | 3.20 |
| fp4 dw | 19,283* | *window lightened mid-sequence | 3.21 |
| **fp4 both** | **19,996** | **×1.03** (interp. control 19,374) | 3.43 |
| control 16384 / both 16384 | 19,882 / 21,372 | **×1.075** | 3.95 / 5.05 |

**G2 FAILS the ≥1.2× gate by a wide margin (×1.03 @8192, ×1.075 @16384).**
Implied backward premium: bf16 backward 81 TFLOP/s (repo, isolated) vs
whole-step-implied fp4 backward premium only ×1.03–1.08 — the isolated
pair ratios (dx 2.22×, dw 1.65×, both 1.89×, `SPEED-LEVERS-FINAL.md`) do not
survive contact with the step (pack kernels, unscale/step launches, and the
55% non-GEMM step). Packing share of step post-fix: counters now show zero
`bwd_dw_pack` calls; the pre-existing fused pair already made pack 0.28% of
step (retraction doc) — the chunked extension removes the K=3072 repack
(~1% of step, inside shared noise; counter-verified, not tok/s-verified).

### G3 quality (300-step paired runs, same seed/windows)

- Paired train-loss Δ (both−control) by window: steps 90–99 **+0.085**,
  190–199 **+0.096**, 290–299 **+0.100**; all deltas in late windows positive.
  **Fails the ≤0.02 literal gate.**
- Held-out eval Δ@299: 7.125 vs 7.102 = **+0.023**, inside the identical-config
  rerun spread (±0.04–0.08 across three control evals @199: 7.594/7.621/7.543).
  No NaN; counters fire every step (300-step both: dx 89/step, dw 89/step
  post-fix equivalent, dense fallbacks 14+14/step).
- Verdict: G3 fails as written (train-window Δ), passes on held-out eval
  within noise. Trajectory divergence (nondeterministic kernels) makes the
  paired-train Δ partly a random-walk offset; not evidence of a quality gain.

### G4 combined (below) and gate summary

| gate | result |
|---|---|
| G1 correctness | **PASS** (dx 0.116–0.120, dw 0.135 rel; ragged exact for dx, dw fp4 ≤0.01) |
| G2 speed ≥1.2× | **FAIL** ×1.03 @8192, ×1.075 @16384 |
| G3 Δloss ≤0.02 @300 | **FAIL** train +0.100; eval +0.023 (noise ±0.04) |
| G4 combined | measured (next section) |

**No `configs/fp4fast.toml` promoted** (G2+G3 fail, per instructions).
Experiment configs remain under `configs/speed100k/`; production defaults
unchanged. **Single next engineering fix:** the remaining dense fallbacks
(14 dx + 14 dw projections/step, shape-condition refusals in
`lowbit_mm.py:697` / `:506-516`) and, bigger, the 55% non-GEMM step —
fuse backward pack+unscale into producer epilogues only after the non-GEMM
kernels (319 ms of the old 718 ms step) are profiled on the current graph step.

## Lever table (200 steps, shared; Δloss = train last-20 mean vs same-window control)

| lever | tok/s median (shared) | peak GiB | Δloss@200 | verdict |
|---|---:|---:|---:|---|
| control 8192 (bracketed) | 18,998–19,751 | 2.98 | — | baseline |
| (c) fp4 both 8192 | 19,996 | 3.43 | −0.03±noise | ×1.03, keep-off |
| (c) fp4 both 16384 | 21,372 vs ctrl 19,882 | 5.05 | −0.03 | ×1.075, best ratio |
| (c) fp4 dx / dw only | 16,555 / 19,283 | 3.20/3.21 | ±0.07 noise | windows invalid for ratio |
| (a) no-ckpt 8192 | **OOM shared** (10.2 GiB footprint + tenants) | — | — | clean fit unproven |
| (a) no-ckpt 4096 | 16,793 (heavier window) | 7.08 | — | fits shared; no win shown |
| (b) batch 16384 ctrl | 19,882 | 3.95 | — | ≈8192 ±5% |
| (b) batch 32768 ctrl | 17,513* | 5.88 | — | *heavier window; no gain |
| (b) fp4 both 32768 | **OOM shared** (10.5 GiB footprint) | — | — | not measured |
| (d) EMA off 8192 | 17,841 vs EMA-on 17,540 (same window) | 2.63 | train n/a (eval-side) | +1.7% median, +2.5% tail; −0.018 BPB known cost |
| (d) eval_every huge | 17,540 | 2.98 | — | step_s excludes eval by construction |
| (e) Muon NS iters | — | — | — | N/A: production is adamw8bit; NS steps=5 hardcoded (`optim/muon.py:282`), no config knob |

Loss noise floor: identical control reruns differ by ±0.07 train last-20
and ±0.04 eval — all Δloss@200 above are inside it.

## Combined best (G4) + projection

fp4 both + 16,384 tok/step (checkpointing on; no-ckpt unproven) + pair/pad
fixes, **500 steps**: tok/s median **22,985** (shared-light window, one
4 GiB tenant), step_s median 0.7128, peak **5.047 GiB**, eval@499 loss
6.461, no NaN, counters dx_fp4=dw_fp4=89/step, dw_dense=dx_dense=14/step,
dw_fused=all. Clean projection (shared→clean factor 24,712/19,374=1.276
from the bracket): **~29,300 tok/s PROJECTED clean** (33.7 TFLOP/s useful).
Gap to 100k: ×3.4. Closing it needs, in order: (1) non-GEMM backward/forward
kernel fusion (the 55% wall; ×1.54 ceiling even with free GEMMs → ~38k);
(2) fp4 coverage of the last 28 dense-fallback projections/step; (3) algo-
rithmic flop reduction per token (local losses / MTP-class, `SPEED-TECH.md`
— PROJECTED there, unmeasured here). Batch/EMA/ckpt levers together are
≤×1.1. **100k tok/s on this card at this model/config: not reachable; the
honest measured ceiling stack is ~29–38k.**

## Retroactive accounting: the bf16-backward premium

Backward share: bf16 backward GEMMs are 31.5% of the profiled step
(retraction doc above); journal counters confirm dense dx+dw = 41,200 calls
per 200 steps vs fp4 forward 41,200. Premium factor measured this session
(whole-step, bracketed): **R = 1.032 @8192, 1.075 @16384**; isolated-pair
upper bound R=1.175 (pair 1.89× × 31.5% share) is **PROJECTED, labelled
upper bound** per repo rule (PACK-FIGURE-RETRACTED.md).

Journal-verified tokens (this session, summed `tokens` over step rows):

| run | journal | steps | tokens | tok/s (journal median) |
|---|---|---:|---:|---:|
| train138m | `runs/train138m/run.jsonl` | 146,487 | 1,200,021,504 | 25,340 (last5k 24,709) |
| cont_v2 | `../train-frozen/runs/cont_v2/run.jsonl` | 85,449 | 699,998,208 | 25,366 (last5k 24,672) |
| sft_posttrain_full_r2 | `runs/sft_posttrain_full_r2/run.jsonl` | 3,584 | 14,680,064 | 7,938 |
| sft_posttrain_full_r2cont | `runs/sft_posttrain_full_r2cont/run.jsonl` | 2,048 | 8,388,608 | 6,528 |

Wasted GPU-hours = tokens × (1/tok_actual − 1/(tok_actual·R)), tok_actual =
24,712 tok/s clean (both pretrain runs' late median), executed arithmetic:

| R | train138m (full) | cont_v2 (full) | total 1.90B | after-proof tokens only |
|---|---:|---:|---:|---:|
| 1.032 (measured @8192) | 0.42 h | 0.24 h | 0.66 h | 0.59 h |
| 1.075 (measured @16384) | 0.94 h | 0.55 h | 1.49 h | 1.33 h |
| 1.175 (GEMM-only upper bound) | 2.01 h | 1.17 h | 3.18 h | 2.83 h |

SFT runs add ≈0.04 h at R=1.075 (23.1M tokens — negligible, different geometry).

**Verdict.** bf16 backward was legitimate as the correctness reference until
the fused-pair proof landed: `fp4_bwd.quantise_pair` + byte-identity tests
commit 6fe9073, **2026-12-09 17:57 UTC**. train138m started 2026-12-09
14:49 UTC (3.1 h before proof — justified at launch); but 990,101,504 of its
1,200,021,504 tokens (82%) ran **after** the proof, and cont_v2
(2026-12-10 13:50 UTC, all 699,998,208 tokens) ran after the proof and
5.4 h before the whole-step gate harness landed (247612d, 2026-12-10
19:14 UTC). The avoidable waste after proof is **0.6–1.3 GPU-hours**
(measured R range; 2.83 h at the GEMM-only upper bound) — real but small,
because the whole-step gain fp4 backward actually delivers is ×1.03–1.08,
not ×1.2: it still fails the project's own speed gate today, so production
correctly stayed bf16. The expensive mistake was never the bf16 backward;
it was believing isolated GEMM ratios (×1.89 pair, "packing 73%") projected
to the step — retracted in-repo on 2026-12-09, re-confirmed here.

## 2026-12-12 (later): dense-fallback coverage + MoE single-expert fusion

### Fallback audit (fp4-both, production shapes, journal-verified)

Entered `_LowBitLinear` projections/step: 103 pre-fix (89 fp4 + 14 dense dx,
47 dense dw at 8192 tok incl. 33 padded-MoE sites). Post pad-fix dw dense
14/step. The 14 counted fallbacks are exactly 7 ternary KDA blocks
(block 0 is int4, excluded) x {`q_up` [768x64], `kv_up` [256x64]}: both
dx (`lowbit_mm.py:694` old) and dw (`:510` old) gated on `k % 128`, K=64 is
`c_lat`. Flop identity check: dense-flop sum/step 1.503e10 at 16384 tok =
2*16384*(768*64+256*64)*7 exactly. Two further classes never enter
`_LowBitLinear` (no counter): `q_lat`/`kv_lat` (N=64 <128 forward refusal,
`lowbit_mm.py:678` old) — now admitted (below); `a_down`/`a_up` (fp32 input
in the autocast-off decay region, `kda.py:352`), `beta` (bias, N=12),
MoE router (N=1) — structurally refused, left dense.

### Fixes (behind existing flags, defaults unchanged)

1. Coverage: relax %128 gates to %64 — dx pack gate (`lowbit_mm.py:694`),
   dw gate (`:510`), `prepare` mirror (`:416`), forward refusal admits
   N=64 (`:678`). No padding needed: `_scaled_mm` serves K=64/N=64
   (harness rel-err dx 0.108-0.120, dw 0.135 vs dense; ragged 648 incl.).
   dw at K=64 repacks in subtraction (`bwd_dw_pack`, 14/step) because
   `quantise_pair` still refuses k%128 (`fp4_bwd.py:400`) — kept, tiny.
2. Non-GEMM fusion (single biggest measured cluster): MoE capacity
   dispatch at experts=1/topk=1 is sort+gather+pad+scatter around a row-wise
   expert at weight 1 — an identity. Fast path in `moe.py:135` runs the
   expert on the rows (exact; guard: no row can be dropped). Bitwise-equal
   vs `_forward_capacity` in check (max diff 0.0); profiler copy_/memcpy/
   IndexAdd cluster was the top non-GEMM share (eager profile, shared).

### Measurements (200 steps, seed 7, shared-light, bracketed)

| arm | tok/s median | peak GiB | note |
|---|---:|---:|---|
| graph control, old code | 20,024 | 3.036 | adjacent pair |
| graph control, new (MoE) | 20,943 | 3.011 | x1.046 net |
| eager control A/B | 9,742 / 9,796 | 2.853 | bracket stable |
| eager fp4both (new) | 10,210 | 3.518 | x1.048 vs eager ctrl |

Eager fp4both counters/step: dx_fp4=dw_fp4=117, dense=0, pad=0,
dw_fused=103, dw_pack=14 — zero counted fallbacks remain.
Dloss@200 (train last-20, interp. control): +0.096; eval +0.029.
Identical-config rerun spread this window: train +/-0.083, eval +/-0.106.
Gates (speed >=1.2x AND Dloss<=0.02@500): FAIL both. No
`configs/fp4fast.toml` promoted; 500-step combined run skipped (gates fail
at 200; brief threshold Dloss>0.05). Wider coverage costs the same
~+0.1 train drift as the previous 89-site stack.

### Blocker found (pre-existing, not this change)

fp4both under CUDA graph segfaults in `cuGraphLaunch` replay.
Reproduces with this session's changes fully reverted/disabled (4 runs);
eager fp4both and graph control both run clean. Dirty-tree fp4-backward
capture validity must be fixed before any graph-mode fp4both measurement
or promotion. Non-GEMM ranking (eager profile, 3 steps, shared):
copy_/MemcpyD2D+IndexAdd (MoE dispatch) > AdamW8Bit.step 24.6 ms/step >
ChunkKDA fwd+bwd ~31 ms/step > glu ~17 ms/step > quantise kernels ~18 ms/step.

## 2026-12-12 (later still): the dx graph segfault, bisected and refused at load

Reproduced on a free card through the real trainer (exit 139, journal
stops at `code_identity`, faulthandler frames inside `cuGraphLaunch`):
`fp4both8192` and `fp4dx8192` segfault; `fp4dw8192` and `control8192`
(identical config, `lowbit_backward` the only diff) run clean. The
offender is the fp4 **dx** backward (`lowbit_mm.py` backward, `dx` arm:
`quantise_rows` + `_scaled_mm(g, dx_pack.t())`), only inside a
grad-checkpointed captured step at production scale (12 layers,
>=3584 tokens/step; 12L/3072 and checkpoint-off replayed clean).

Bisect (GraphStep harness, CUDA, RTX 5070 Ti):

| variant at the segfault cell | replay |
|---|---|
| dx, quantise_rows launches (own kernel / forward kernel / torch-native) | segfault |
| dx, quantise_rows launches removed (stale cached codes) | clean |
| dx, kernel launches into persistent buffers | clean at M=4096, segfault at M=8192 |
| dx replaced by dense | clean |
| dw-only (same graph, same checkpoint) | clean |
| single dx GEMM op-level capture, M=8192 | clean |

`compute-sanitizer` memcheck on the eager dx step: 0 errors. No kernel
fault reproduces; the crash moves when pool allocation placement
changes (fresh pack allocations crash at M=4096 and pass at M=8192 in
small-vocab cells; persistent buffers invert it). That is a
capture/pool-layout interaction in the driver graph path, not a code
defect a kernel fix can retire, so it is refused at load instead of
being captured into a segfault:

- `config_validate.py`: `cuda_graph` + `lowbit_backward in (dx, both)`
  raises `LoudError` at config load (escape: `dw`/`off` with graph, or
  dx/both eager). `GraphStep._refuse` (`train/graph.py`) carries the
  same refusal for direct construction.
- Verified: `load_config` refuses fp4both8192/fp4dx8192, loads
  control8192/fp4dw8192; trainer exits 1 with the refusal text (no
  core dump); trainer dw8192 still trains (3 steps, exit 0).
- Tests: `tests/test_config.py` +2 (dx/both refused, dw loads);
  `test_fp4_pair_pack.py`+`test_quant.py` 47 passed;
  `test_graph_moe.py` passed. One pre-existing GPU-only failure in
  `test_graph.py::test_a_captured_replay_rebuilds_the_four_bit_pack_for_each_batch`
  (empty `lowbit_per_replay`): `DormouseModel.__init__` resets the
  global mode from config (`model.py:87`, identical at HEAD), so the
  test's global `set_mode("fp4")` at `test_graph.py:175` never reaches
  capture; skipped in CI (no GPU), unrelated to this refusal.

Next step if dx-under-graph is wanted: capture the pool layout that
segfaults under compute-sanitizer's graph launch path and file it
against the driver/Triton combination; do not re-enable by config flag.

## 2026-12-12 (later still): fresh eager profile + MoE router-skip; combined stack blocked by tenant

### Fresh profile (production config, eager, clean card)

`train138m.toml` with only `cuda_graph=false` and a scratch `out=`
(`runs/speed100k/nongemm_eager3/`), 35 steps, profiler on steps 6-25
(CPU+CUDA, shapes on). Journal: non-profiled steps 11,658 tok/s median,
profiled steps 7,627 tok/s (profiler overhead −35%), peak 2.854 GiB.
Clean graph reference unchanged: 25,344 tok/s. Self-CUDA total
802 ms/step (profiled). Top rows (ms/step):

| kernel/op | ms/step | count/step | group |
|---|---:|---:|---|
| cutlass bf16 GEMM 64x64 | 76.7 | 116 | GEMM (bwd dense) |
| aten::mm rows (4 shapes) | 111.5 | 176 | GEMM |
| cutlass bf16 256x128 + fp4 scaled_mm | 26.3 | 258 | GEMM |
| AdamW8Bit.step (triton, 395 params) | 28.1 | 1 | optimizer |
| ChunkKDA fwd+bwd | 39.0 | 24 | attention |
| elementwise_kernel (generic) | 12.3 | 164 | misc elementwise |
| aten::copy_ [2048,32768] | 11.6 | 12 | embedding/CE chunk |
| Memcpy DtoD | 11.1 | 395 | misc copy (= param count) |
| _Glu | 10.4 | 48 | activation |

Named GEMM rows ≈243 ms (30% of self-CUDA); named non-GEMM ≈141 ms;
the remaining ≈418 ms is a long tail <10 ms/row (quantise/pack, norms,
RoPE, ternary rebuild). No MoE dispatch copy_/IndexAdd cluster remains
in the top 15: the single-expert identity path already removed it.
CPU side eager: 12k kernel launches/step (found under graph capture).

### Fix implemented (exact parity, no flag needed)

`moe.py:131-151`: for experts=1/topk=1 with no droppable row, skip the
router GEMM + softmax/topk/renorm, both `_counts` histograms (now one
scalar `add_` on the [1] buffer each) and the `weights*read` multiply
(weights are exactly 1.0); `out = out + read`. Also removes the dead
`new_zeros` overwritten by the shared expert on every path
(`moe.py:162-166`). Fallback is structural: any other expert/topk/
capacity shape takes the previous code untouched. One intentional
difference: `router.weight.grad` is now `None` instead of exactly
zeros (its value cannot reach the output when experts=1; loss and all
other grads bit-identical, verified below). `moe_route` counter and
`pending_hits`/`expert_hits` values unchanged. Parity test
`tests/test_moe_dispatch.py:89` (fwd max diff 0.0, grads 0.0, tight
capacity still drops+counts): 6/6 pass, ruff clean. Expected graph
gain is small (remaining router/histogram/mul kernels were outside
the top 15); the top non-GEMM row is now AdamW8Bit at 28.1 ms/step.

### Combined stack (graph + fp4dw + fix + 16384/ckpt decision): BLOCKED

Not measured. The night run's 800 steps finished 13:12, then
`vision_smoke.py --steps 2000` (pid 3641091) took the card at 13:20
(13.0-15.2 GiB, 96-100% util, still running at 13:41, elapsed 20:46).
Queue-wait budget (≤10 min) exhausted twice over; free VRAM peaked at
2.8 GiB, below the 3.0 GiB control footprint, so even a shared control
run OOMs. Configs are prepared at `/tmp/opencode/nongemm_{ctrlA,ctrlB,\
stack16384,stack8192,probe}.toml` (fp4dw16384 + ckpt-off probe with
eval_every=10 for peak). No `configs/fp4fast.toml` written: gates
(speed ≥1.15× AND Δloss≤0.02@500) are unmeasured, not passed.
Implied-clean projection therefore also unmeasured this session.

### Next single fix

AdamW8Bit triton step: 28.1 ms/step self-CUDA + 24 ms/step CPU for
395 per-parameter launches, plus an unattributed 395/step MemcpyDtoD
(11.1 ms) with the same count. Fuse small parameters into one kernel
per dtype/group (preserve per-element Philox draws by keeping
offs+salt semantics, or accept a stated stochastic-rounding rel-err)
and profile `eightbit_triton._update` by name. Then rerun the
prepared combined stack when the card is free.

## 2026-12-12 (later still): combined stack measured (graph + fp4dw + MoE fix + 16384)

Configs: `/tmp/opencode/nongemm_{ctrlA8192,ctrlB8192,stack16384,probe}.toml`
(production untouched). Stack = `fp4dw16384` (graph on,
`lowbit_backward="dw"`, pack 8 = 16,384 tok/step, ckpt on) + the MoE
single-expert extension above. Same seed 7/data. The ckpt-off probe at
16,384 OOM'd in the first forward (14.93 GiB in use, graph capture) —
ckpt-off rejected by the ≥1.5 GiB headroom rule; stack keeps ckpt on.

Windows: ctrlA ran clean (172 s). A `looprt_deep` 50-step run and two
`step_jepa2_action_test` tenants (2000 steps, 2×3.0 GiB) then held the
card; stack (483 s) and ctrlB (321 s) ran shared with that same tenant
pair (`shared_gpu=true`). First stack attempt OOM'd on a transient
4.77 GiB tenant and was rerun. Bracket check: ctrlA vs ctrlB eval@499
loss identical (6.40625) — sharing moves tok/s only, not the math.

| arm | tok/s median | step_s | peak GiB | eval@499 | train last-20@500 |
|---|---:|---:|---:|---:|---:|
| control A (clean) | 28,007 | 0.2925 | 2.998 | 6.406 | 7.634 |
| **stack (shared)** | **18,013** | 0.9095 | 4.429 | 7.020 | 8.371 |
| control B (shared rerun) | 13,972 | 0.5863 | 2.945 | 6.406 | 7.635 |

Same-window ratio (stack vs ctrlB, tenants constant): **×1.289**.
Implied clean at journal median: 25,344 × 1.289 = **32,672 tok/s
PROJECTED**. Direct clean estimates this session: stack 36.1k
(18,013/0.499 depression) vs control 28.0k — same ratio.

Counters (stack, per step): dw_fp4 **117**, dw_fused 103, dw_pack 14
(K=64 sites), dw_dense **0**, dx_dense 117 (expected: dx off in dw
arm), fp4 fwd 234. Zero dw fallbacks.

Quality: Δtrain@200 = −0.04..−0.10 (stack better), Δtrain@500 =
**+0.74**, Δeval@499 = **+0.61**. Divergence opens between steps
200-500. Gates: speed ≥1.15× **PASS** (×1.29); Δloss ≤0.02@500
**FAIL** by 37×. **No `configs/fp4fast.toml` written.** Batch (16384)
and dw are confounded in this stack by design; the binding gate is
Δloss and the next single diagnostic is fp4dw at production batch
8192 (existing `configs/speed100k/fp4dw8192.toml`), 500 steps vs
control — if Δloss@500 is clean there, batch 16384 is the breaker
(LR-per-token at 2× batch); if not, the dw quantise path at large M
(`lowbit_mm.py` dw arm + `fp4_bwd.quantise_pair` scales) is. dw-only
is not cleaner than both at 500 steps on this evidence: worse
(+0.74 vs the earlier both-arm +0.10@300, different batch/window).

## 2026-12-12 (later still): fp4-dw isolation — GPU1 arm blocked by Xid 79; verdict from journals + code audit

### GPU1 (RTX 5060 Ti) arms: ctrl8192 done, dw8192/ctrl16384 not run

PIN was `CUDA_VISIBLE_DEVICES=1` throughout; GPU0 untouched (its
trainer, `runs/looprt_deep`, held the global gpulock claim — the GPU1
arms used a per-device claim file, `DORMOUSE_GPU_CLAIM=/tmp/opencode/
g1dw/gpu1.holder`, since `gpulock.py` otherwise claims one card
machine-wide). GPU1 was shared with a tape probe job (1.09 GiB, under
the <2 GiB free rule) for the completed arm, so tok/s below are
same-device shared ratios only. Configs: `speed100k` configs with
only `out=` renamed (`g1_*`) and `eval_every` 200→100; seed 7, 500
steps. Driver + logs: `/tmp/opencode/run_g1.py`, `/tmp/opencode/g1dw/`.

| GPU1 arm | tok/s median | step_s | peak GiB | evals @99/199/299/399/499 | status |
|---|---:|---:|---:|---|---|
| ctrl8192 | 11,564 | 0.7084 | 2.998 | 8.324 / 7.480 / 8.430 / 7.266 / 6.621 | done, exit 0 |
| dw8192 | — | — | — | — | BLOCKED (below) |
| ctrl16384 | — | — | — | — | BLOCKED (below) |

At 16:46:59 GPU1 fell off the bus (kernel: `Xid 79, GPU has fallen
off the bus`, recovery action `0x2 OS Reboot`; GSP RPC failures
follow). `nvidia-smi` now reports `Unknown Error` for the 5060 Ti
and CUDA returns error 46 on init; the tape job on GPU1 died with
it. Ctrl8192 had completed seconds earlier; dw8192 died at model
load (`cudaErrorDevicesUnavailable`), ctrl16384 never started.
GPU1 needs a reboot, so the remaining GPU1 arms and the on-GPU
diagnostic below are prepared but unrun (`/tmp/opencode/diag_dw.py`:
deferred-vs-non-deferred scale-grad rel err, chunk-seam byte
identity at M=16384/K=3072, amax saturation). Note the GPU1 ctrl
trajectory itself bumps at steps 250–299 (train window +0.35 vs
trend, eval@299 8.430) vs the smooth GPU0 ctrlA — cross-device
kernel nondeterminism; same-device Δloss is the only usable read.

### The isolation answer already in the GPU0 journals (pre-fix code)

`nongemm_dw8192` (blob `lowbit_mm.py` 30230647, before the 16:09
dscale change) vs `nongemm_ctrlA`, and `nongemm_ctrl16384` vs
ctrlA, step-matched, seed 7:

| arm (GPU0, pre-fix) | Δeval@199 | Δeval@399 | Δeval@499 | ΔtrainL20@499 | onset |
|---|---:|---:|---:|---:|---|
| dw8192 vs ctrlA | −0.086 | +1.188 | +0.648 | +0.657 | raw cliff step 359 |
| stack16384 vs ctrlB | −0.125 | −0.141 | +0.613 | +0.736 | sustained from ~475 |
| ctrl16384 vs ctrlA | −0.137 | −0.211 | −0.008 | +0.059 | none |

- **Batch 16384 is exonerated**: ctrl16384 is clean at every eval
  and train window step-matched (Δeval@499 −0.008). The
  `alpha_clamped` rows at steps 200/400/500 appear in ctrl16384
  too — a 16384/eval-boundary artifact, not dw.
- **dw at 8192 diverges**: clean through step 358 (rolling-20
  Δ within ±0.05), then step 359 loss gap +1.36 in one step,
  grad_norm 6.2→39.5, sustained +0.66…+0.87 to 499. Damage lands
  in the step-358 update. Stack16384 cliffs later in updates
  (step 470 grad_norm spike, sustained gap from ~475; raw gap
  +2.51 at 473) — 359 updates×8192 tok = 2.94M tok vs 470×16384
  = 7.70M tok, so the trigger counts updates, not tokens.
- Counters do not correlate with onset: dw8192 eval rows give
  dw_fp4=117, dw_fused=103, dw_pack=14, dw_dense=0 per step at
  @199, @399 and @499 alike. The 14 fused/pack gap is the K=64
  pack sites from step 0, constant throughout.

### Mechanism (code audit): the dscale fix bypasses production

The tree's current `lowbit_mm.py` (blob 5ce83512, the 16:09 change
tested by the stopped-at-109 `nongemm_dw8192fix` run, which proves
nothing — the original was also clean at 109) returns a dense-
identity dscale, `sum(g * (x @ code^T))`, when the dw arm ran fp4
(`lowbit_mm.py:540-541`), fixing the cancellation in
`sum(dt * code)` for the per-node path. But production training
never takes that path: both step paths run backward under
`quant.deferred_scale()` (`train/step.py:115`, `train/graph.py:312,316`),
so `_LowBitLinear.backward` returns `dscale=None`
(`lowbit_mm.py:538-539`) and the scale gradient instead comes from
`quant.scale_grads` (`quant.py:464`): `sum(shadow.grad * code)`
over the whole weight, scalar per projection, where `shadow.grad`
is the accumulated fp4-dw `dt` (≈13% elementwise error). That is
exactly the cancelling sum the fix was written to avoid: AdamW
turns sign-flipped scale gradients into full-size steps on every
ternary scale, scales random-walk until codes flip en masse — a
one-step loss cliff at a stochastic update count (359 @8192,
~470 @16384), grad_norm spiking the step after damage lands.

### Verdict and next fix

**dw quantisation at scale is the cause; batch 16384 and the
M=16384 chunk seams are not** (dw8192 cliffs at production batch;
ctrl16384 clean; chunk-seam test moot until the scale path is
fixed — `diag_dw.py` will run it for completeness once a GPU1 is
back). **Next single fix**: accumulate the dense-identity dscale
in `_LowBitLinear.backward` even under `deferred_scale()` (stash
per `(module, slot)`) and have `quant.scale_grads` prefer it over
`sum(shadow.grad * code)`; keep the per-node path as is. Proof:
`diag_dw.py` deferred-vs-dense scale rel err on a fixed batch
(predicted ≫1/sign flips under deferred, <0.35 non-deferred),
then dw8192 500 steps post-reboot with Δeval@499 ≤0.02 and no
cliff (onset step is the canary: any cliff ≤500 = fix incomplete).
No `configs/fp4fast.toml` written; production defaults unchanged.

## 2026-12-12 (later still): deferred-scale stash fix implemented and rerun on GPU1 — cliff gone

The "next single fix" above was implemented in the same tree at 16:52 (blobs
`lowbit_mm.py` 3210882, `quant.py` 4050811) and proven here. GPU1 (RTX 5060 Ti)
was back: `nvidia-smi` healthy, 27 MiB idle at first poll; a 1.25 GiB tape probe
(`tools/tape_inmodel.py`, pid 8430) then shared the card for all three arms
below, so tok/s are same-device shared ratios only (labelled; never compared
to GPU0 numbers). GPU0 untouched (loops training). PIN
`CUDA_VISIBLE_DEVICES=1`, per-device claim `DORMOUSE_GPU_CLAIM=/tmp/opencode/
g1fix/gpu1.holder`. Configs: `configs/speed100k/{control8192,fp4dw8192}.toml`
copied to `/tmp/opencode/g1fix/` with only `out=` renamed and `eval_every` 200->100
(the two base configs differ only by the `lowbit_backward="dw"` line, verified
by diff). 500 steps each, seed 7. Journals: `runs/speed100k/g1fix_{ctrl8192,
ctrl8192b,dw8192}/run.jsonl`; code_identity blobs in the dw journal match the
working tree exactly.

### The fix (already in tree; verified here, no new code needed)

- `lowbit_mm.py:543-553`: under `quant.deferred()`, when `dw_fp4` fired, the
  backward now stashes the dense identity `sum(g * (x @ code^T))` per
  `(module, slot)` via `quant.stash_dscale` instead of returning `dscale=None`
  (the non-deferred arm at `:554-555` and the `dw_fp4` gate are unchanged;
  non-fp4-dw callers keep the old deferred semantics).
- `quant.py:438-455` `stash_dscale`: one fp32 accumulator per (module, slot),
  keyed on the scale's `data_ptr`.
- `quant.py:494-504` `scale_grads`: a stashed scale takes the stash (clone,
  then `zero_()`), never the `sum(shadow.grad * code)` fallback. Cost: one
  extra bf16 GEMM (`x @ code^T`, M*K*N) per dw_fp4 projection in the backward
  — the same GEMM the accepted per-node dense-identity fix already pays.
- Residual risks noted, not hit in these runs: a stash whose `shadow.grad`
  is `None` at consumption is neither consumed nor zeroed (frozen-weight
  edge); a scale used by both the fp4-dw arm and the dense STE path in one
  step would lose the STE contribution (every production use takes one path
  by fixed shape; stated in `quant.py:487-493`).

### Unit proof (diag recreated at `/tmp/opencode/diag_dw.py`, + `diag_dw2.py`)

"Before" = the pre-fix production arithmetic `sum(shadow.grad * code)` over
fp4 `dt`; "want" = independent fp64 dense identity `sum(g * (x @ code^T))`;
"after" = `quant.scale_grads` consuming the stash. GPU1, stochastic rounding
on. Regression test already in tree:
`tests/test_fp4_pair_pack.py::test_the_deferred_scale_gradient_survives_the_fp4_dw`
(passed; see below).

| condition | before rel err | after rel err | sign flips (before -> after) |
|---|---|---|---|
| iid activations, 5 shapes x 4 seeds (n=20) | median 0.278, max 1.083, >1: 1/20 | median 0.0044, max 0.0202 | 0 -> 0 |
| iid, 3 shapes x 6 seeds (n=18) | median 0.127, max 0.67 | median 0.0020, max 0.0545 | 0 -> 0 |
| heavy-tailed activations, n=18 | median 0.211, max 1.80, >1: 3/18 | median 0.0028, max 0.0666 | 2 -> 0 |

So the mechanism is real but its iid magnitude is ~0.1-0.3 median, not the
quoted "38x" (that figure does not reproduce under iid draws; heavy tails
recover >1 errors and sign flips, which at 117 scales x 500 steps = 58,500
scale updates is routine). After: 30-70x smaller error, no sign flips in any
condition; one heavy-tail case at 0.067 (small-|want| cancellation in the
fp64 reference itself).

### GPU1 rerun (500 steps, shared with tape tenant throughout)

| arm | tok/s median (GPU1 shared) | eval@99/199/299/399/499 | peak GiB |
|---|---|---|---|
| ctrl8192 | 9,194 | 8.469 / 7.492 / 7.219 / 6.863 / 6.352 | 2.998 |
| ctrl8192b (noise floor) | 11,447 | 8.426 / 7.617 / 7.305 / 6.902 / 6.348 | — |
| **dw8192 (fix)** | **8,336** | **8.523 / 7.676 / 7.356 / 6.938 / 6.414** | **3.116** |

- **Cliff: gone.** Pre-fix onset was step 359 (sustained +0.66). Post-fix worst
  rolling-20 Δtrain (dw-ctrl) is +0.11 at steps 200-219, decaying to +0.03 at
  480-499; ΔtrainL20 by window: +0.040/+0.080/+0.039/-0.015/+0.030. Grad-norm
  max identical (105.0 both arms; dw never exceeds 2x ctrl max, ratio 1.00).
  Single-step loss spikes (+4.2 dw @23, +5.1 ctrl @407) are batch noise present
  in both arms. Counters/step in dw: `dw_fp4=117, dw_fused=103, dw_pack=14,
  dw_dense=0` (dx_dense=117 expected, dx off) — the stash path ran under graph
  capture for all 500 steps.
- **Δeval@499 = +0.063** (dw 6.414 vs ctrl 6.352; +0.066 vs ctrlb). The literal
  ≤0.02 gate is **not met** on the point estimate. Identical-config ctrl-vs-ctrl
  on the same device/window spreads Δeval by -0.004..+0.125 across checkpoints
  (@199 +0.125, @299 +0.086, @499 -0.004) and ΔtrainL20 by up to ±0.09, so the
  gate sits inside same-device noise at most checkpoints; dw's Δtrain is
  positive in every window (+0.03..+0.08) while ctrlb-ctrl mixes signs, i.e.
  a small systematic dw drift remains — consistent with the inherent fp4 `dt`
  quantisation of the shadow gradient itself (13% elementwise; the stash fixes
  only the scale gradient), the same +0.10@300 train drift the eager fp4both
  arm showed at G3 when its scale grads were already dense-exact.
- tok/s: dw 8,336 vs ctrl 9,194 vs ctrlb 11,447 (all GPU1 shared; tenant load
  varied between arms, ctrlb ran fastest). The stash's extra identity GEMM is
  part of dw's step cost; no speed claim is made from these windows.

### Tests (GPU1 pinned)

`tests/test_fp4_pair_pack.py` + `tests/test_quant.py`: **49 passed**.
`tests/test_graph_moe.py` + `tests/test_graph.py`: 22 passed, 1 failed —
`test_a_captured_replay_rebuilds_the_four_bit_pack_for_each_batch`
(empty `lowbit_per_replay`), the pre-existing failure already documented
above (model `__init__` resets the global mode), unrelated to this fix.

### Verdict

**Cliff mechanism fixed and proven** (unit: after rel err ≤0.02 iid, no sign
flips, vs before max 1.80 with flips under heavy tails; rerun: no cliff in
500 steps where pre-fix onset was 359, Δtrain decaying +0.11 -> +0.03).
**Δeval@499 ≤0.02 gate: not met as a point estimate (+0.063)** and not
resolvable at this window — same-device ctrl noise reaches +0.125 eval. The
remaining drift is the fp4 `dt` quantisation itself, not the scale path.
Next if the 0.02 gate must be decided: a longer same-device paired run
(≥2,000 steps) averaging eval noise down, or accept the ~+0.05 eval cost as
the price of fp4 dw. No `configs/fp4fast.toml` written; production defaults
unchanged; no commit made.

## 2026-12-12 (later): fp4-dw 2000-step paired gate on GPU1 — gate fails on |Δeval|, no dw cliff

Paired run asked for by the 500-step verdict above: ctrl8192 (dw off)
vs dw8192 (deferred-scale stash fix, verified present at
`lowbit_mm.py:546` / `quant.py:438`), 2000 steps each, GPU1 (RTX
5060 Ti) sequential, `CUDA_VISIBLE_DEVICES=1`, per-device claim
`/tmp/opencode/g1fix/gpu1.holder`, GPU1 idle at 27 MiB before each
arm (clean card; tok/s are GPU1 numbers, not comparable to GPU0).
Configs derived from repo `configs/speed100k/{control8192,
fp4dw8192}.toml` in `/tmp/opencode/g1_c_dw/{ctrl8192_2k,dw8192_2k}.toml`:
only `out=` renamed (`runs/speed100k/g1fix2k_{ctrl,dw}8192`) and
`eval_every` 200->100; the two derived configs differ from each
other only by `lowbit_backward = "dw"` and `out=`. Seed 7, same
data files, lr 1e-5 both arms. Journals:
`runs/speed100k/g1fix2k_{ctrl8192,dw8192}/run.jsonl`.

| arm (GPU1) | tok/s median | wall (process) | peak GiB | grad_norm max |
|---|---:|---:|---:|---:|
| ctrl8192 | 15,342 | 1123 s | 2.998 | 112.0 |
| dw8192 (fix) | 13,873 | 1260 s | 3.116 | 112.0 |

dw counters/step (last-100 diff): `dw_fp4=117, dw_fused=103,
dw_pack=14, dx_dense=117` — stash path ran under graph capture for
all 2000 steps, zero dw_dense fallbacks.

Δeval (dw - ctrl), eval `loss` / `bpb` at step `done-1`:

| checkpoint | Δloss | dw loss | ctrl loss | Δbpb |
|---|---:|---:|---:|---:|
| @499 | -0.7891 | 6.6211 | 7.4102 | -0.3131 |
| @999 | -2.4727 | 5.7266 | 8.1992 | -0.9812 |
| @1499 | -0.2578 | 5.2930 | 5.5508 | -0.1023 |
| @1999 | **-0.1738** | 4.8926 | 5.0664 | -0.0690 |

Direction is dw-better at every checkpoint from @499 on, but the
pair is contaminated: ctrl itself excursions @999-1199 (eval loss
5.906 @899 -> 8.199 @999 -> 8.441 @1099 -> 7.031 @1199 -> 6.020
@1299; ctrl rolling-20 train loss rises +1.99 over 20 steps @958).
Single-checkpoint eval noise at `eval_batches=8` is of order
+/-0.5-1.0 loss in this regime (ctrl @499 7.4102 vs neighbors
6.9258/6.4141), so a |Δ|<=0.02 gate at one checkpoint was not
resolvable as designed.

Cliff check (per-step loss dump, both arms): no sustained dw cliff.
Top raw single-step jumps are 1-step batch spikes in both arms
(dw +26.04 @1091, back next step; ctrl +30.64 @1371, back next
step; shared spike @1212 in both). Rolling-20 Δtrain (dw-ctrl)
max +0.84 @1072-1091 is that single dw spike's window; median
Δtrain per 100-step window is <= +0.042 in every window and
negative in every window from step 500 on (strongest -1.506 median
@1100-1199, i.e. ctrl worse). dw rolling-20 max rise +1.81 @1070
vs ctrl +1.99 @958: both arms noisy in 950-1100, dw never sustains
a gap above ctrl. Grad norm: overall max ratio dw/ctrl = 1.00
(both 112.0); per-step ratio median 1.033, p99 3.734, max 5.843
(spike steps).

### Gate verdict: FAIL (blocker named, no candidate config)

Pre-declared gate: `|Δeval@1999| <= 0.02` AND no cliff. No-cliff
holds. `|Δeval@1999| = 0.1738` loss (0.0690 BPB) does not, in the
dw-better direction, with a ctrl excursion @999-1199 contaminating
the pair. Per the gate as written, dw is **not promoted**:
`configs/fp4fast-candidate.toml` was **not** written; production
defaults unchanged. What this run does establish at 2000 steps:
the pre-fix cliff mechanism does not recur (no sustained dw gap in
2000 steps, where pre-fix onset was step 359), and dw's remaining
difference vs ctrl at this window is dominated by ctrl-side
excursion/eval noise, not dw damage. Deciding the 0.02 gate needs
a less noisy eval (larger `eval_batches`) or a ctrl rerun that
does not excursion; neither was run here (no goalpost moves, no
retry loop). No commit.

Commands:

```
cd /home/sehaxe/dormouse2/train
CUDA_VISIBLE_DEVICES=1 DORMOUSE_GPU_CLAIM=/tmp/opencode/g1fix/gpu1.holder \
  uv run --no-sync python -m dormouse_train.cli train \
  --config /tmp/opencode/g1_c_dw/ctrl8192_2k.toml --steps 2000   # exit 0, 1123 s
CUDA_VISIBLE_DEVICES=1 DORMOUSE_GPU_CLAIM=/tmp/opencode/g1fix/gpu1.holder \
  uv run --no-sync python -m dormouse_train.cli train \
  --config /tmp/opencode/g1_c_dw/dw8192_2k.toml --steps 2000     # exit 0, 1260 s
```


## 2026-12-12 (later still): AdamW8Bit launch fusion (395 launches -> 2)

### Design (launch fusion, no layout change)

Chosen approach: keep the per-parameter state layout and `state_dict`
byte-for-byte (int8 codes padded to 2048-blocks, fp32 scales). Only the
launching changes. `eightbit_triton._update_batched` is `_update` with the
pointer arithmetic moved host-side: one program per 2048-block loads its
parameter's row of an i64 pointer table `[w, g, m, v, m_scale, v_scale]`
plus per-block metadata (param index, local block, numel, salt), then runs
the identical per-element math on that parameter's own allocations. No
concatenated buffers, no copies of weights/grads/moments. Bucket key:
(param-group index, dtype, device, betas, eps, decay-applies, block size);
the group's coefficient row still carries lr/bias-correction/`1-lr*decay`
per group, and the salt is still the parameter's position in its group, so
the Philox rounding stream is unchanged. Production shape (2 groups x bf16
x cuda) = 2 launches/step. Fallback to the old per-parameter `launch` for
params the batched kernel cannot address: non-CUDA, dtype not fp32/bf16,
grad dtype != weight dtype, non-contiguous weight/grad, block != 2048.
Zero-element params launch nothing. Grad-less (incl. frozen, excluded by
`build_8bit`/`decay_groups` upstream) params are skipped before any state
is allocated, identically to before. Buckets are built on the warmup call
(the contract `_ready` already had) and cached by a membership signature;
per step only the pointer table is rechecked (grad reallocations, resumed
state) and recopied if it moved (one small pinned->device copy per bucket).
`AdamW8Bit.step` signature and modes unchanged; `_launch_fused` remains
the capturable unit (existing CUDA-graph replay test passes).

### Resume fix this exposed (pre-existing, all arms)

`torch.optim.Optimizer.load_state_dict` casts state tensors to the weight
dtype: int8 codes arrive fp32/bf16, fp32 scales of bf16 weights arrive
bf16. The old kernel inferred pointer types from the tensors so it
survived; typed pointers would read widened storage as codes (NaN on
resume, reproduced). `AdamW8Bit.load_state_dict` now casts m/v back to
int8 and scales back to fp32 after the base load (codes are exact small
integers in either dtype; bf16-rounded scale values are kept widened, as
every arm already read them). A resumed bf16 run therefore cannot match a
continuous one at 1e-6 (scale rounding at load, pre-existing); fp32 resume
is exact (test below).

### Parity (fixed synthetic params/state, 3 steps, 2 groups with different
lr/wd/eps, shapes incl. (), (2049,), (768,64))

Old per-parameter launch vs fused buckets, weights and m/v/scales:
**bitwise identical (max rel err 0.0)** in both fp32 and bf16. Tests:
`tests/test_eightbit_bucket.py` (parity fp32+bf16, frozen/grad-less skip,
fp32 resume, bf16 load dtypes). CPU: eightbit+adana suites 18 passed,
6 CUDA-only skipped; checkpoint suite 28 passed. CUDA (GPU1, shared):
bucket+arms+recipe 10 passed incl. the captured-replay test. Ruff/mypy
clean on touched files; `data_ptr` uses allowlisted per-line in
`tools/anti_slop.py` (host-side metadata, no sync).

### Micro-bench (optimizer step alone, RTX 5070 Ti GPU0 clean, util 0%)

395 bf16 params, 207M elements (production-like d768 shapes), two groups,
30 reps sync-per-step, median of two rounds each arm:

| arm | ms/step median | min |
|---|---:|---:|
| per-parameter (395 launches) | 21.0 | 19.9 |
| fused buckets (2 launches) | 9.0 | 8.3 |

2.33x on the optimizer step in isolation. Against the profiled production
step (28.1 ms CUDA + ~24 ms CPU for the old path; clean step 323 ms at
25,340 tok/s), the isolated wall saving is ~12 ms/step, i.e. **~3.7% of
step** if fully exposed; the CPU launch saving alone (393 fewer Python
Triton launches) is up to ~24 ms/step where launch is serial (eager
optimizer at step end). Coverage in production geometry: all params meet
the bucket criteria (bf16, cuda, contiguous, block 2048) = 2 launches;
fallbacks only for exotic cases above. Whole-step tok/s gain not measured
(no trainer run commissioned); bench script left at
`/tmp/opencode/bench_eightbit.py`. No commit.


### 4000-step decisive paired gate (GPU1, 2026-12-12)

Configs `/tmp/opencode/g1_c_dw/{ctrl8192_4k,dw8192_4k}.toml` (copies of the
2k pair, only `out=` renamed to `runs/speed100k/g1fix4k_{ctrl,dw}8192`;
the pair differs only by `lowbit_backward = "dw"` and `out=`). Seed 7,
same data order, `eval_every=100`, `eval_batches=8`. GPU1 (RTX 5060 Ti)
verified free (27-30 MiB, 0%) before each arm via
`nvidia-smi -i 1`; `CUDA_VISIBLE_DEVICES=1`, claim
`/tmp/opencode/g1fix/gpu1.holder`. Both arms exit 0.

| arm (GPU1) | tok/s median | wall (process) | peak GiB | grad_norm max |
|---|---:|---:|---:|---:|
| ctrl8192 | 15,235 | 2269 s | 2.998 | 119.0 |
| dw8192 (fix) | 14,198 | 2420 s | 3.116 | 120.5 |

dw costs ~7% throughput on GPU1. Counters/step (last-100 diff):
dw `dw_fp4=117, dw_fused=103, dw_pack=14, dx_dense=117`,
`dw_dense=0` fallbacks in 4000 steps (graph capture held throughout).

Δeval (dw - ctrl), `loss`:

| checkpoint | Δloss | dw loss | ctrl loss | Δbpb |
|---|---:|---:|---:|---:|
| @999 | +0.0469 | 6.3789 | 6.3320 | +0.0186 |
| @1999 | **-0.9336** | 5.3516 | 6.2852 | -0.3705 |
| @2999 | **-0.4141** | 4.8438 | 5.2578 | -0.1643 |
| @3999 | **-0.3262** | 4.4219 | 4.7480 | -0.1294 |

Δeval is negative at 39 of 40 checkpoints from @1099 on (only @2599
positive, +0.043). Δtrain rolling-20 median per 500-block: +0.06,
+0.25, -0.01, **-1.10, -0.79, -0.63, -0.45, -0.52** (blocks 0..3999);
dw better in every block from 1500 on, parity in 1000-1499. Cliff
scan: no sustained dw cliff. Max 1-step jumps are single-batch
spikes both arms (dw +29.47 @1941, ctrl +31.83 @2784, back next
step). One shared-data spike window @620-670 jumps both arms
(roll20 ctrl 7.5->9.0, dw ->11.2; dw-ctrl roll20 delta peaks +2.43
@655, back to ~0 by step 670): dw transiently amplifies a shared
spike for ~30 steps, no sustained gap. The pair's dominant event is
ctrl-side: ctrl train roll20 excursions 7.5->9.4 @1360-1400 and
stays ~8.5 through 1500+ while dw is flat ~7.7->6.9 (delta -1.6 to
-2.2); ctrl never fully recovers the gap within 4000 steps. Grad
norm: max ratio 1.01 (120.5/119.0); per-step ratio median 1.266,
p99 5.83 (dw grad norms run ~27% higher median, correlated with its
lower loss regime; no blow-up steps beyond the shared spikes).

Split-half noise (post-hoc, final ckpts, real instrument
`heldout_loss` batches=4 vs 8 vs 16 on GPU1): ctrl mean8 4.7741
(logged @3999 live 4.7480), dw mean8 4.4461 (logged 4.4219);
mean16 Δ = -0.298. Paired halves agree: Δhalf1 (windows 0-3) =
-0.313, Δhalf2 (windows 4-7, derived 2*mean8-mean4) = -0.344. The
@3999 Δ is not heldout-window noise. It is, however, causally
confounded by the ctrl excursion @1360+ (train medians track it):
this pair cannot separate "dw helps" from "ctrl hiccuped".

### Gate verdict: literal FAIL in the dw-better direction; NOT promoted

Pre-declared gate: `|Δeval@3999| <= 0.02` AND no cliff. No-cliff
holds (no sustained dw gap in 4000 steps; pre-fix onset was step
359). `|Δeval@3999| = 0.3262` does not hold, dw-better. Per the
gate as written dw is **not promoted**:
`configs/fp4fast-candidate.toml` was **not** written; production
defaults unchanged. What the run establishes: the fixed dw path
survives 4000 steps with no cliff and evaluates 0.33 loss below
ctrl in this pair, with both split halves agreeing; the remaining
uncertainty is attribution (ctrl excursion), not eval noise.
Recommendation to the manager (not applied here): replace the
two-sided 0.02 gate with a one-sided non-inferiority gate (promote
if Δeval@final <= +0.02 AND no cliff), since the harm question is
"does dw damage training", and a two-sided 0.02 bound at
`eval_batches=8` demands resolving checkpoint swings of ±0.3-0.5
early in training. Deciding promote-vs-not on attribution alone
still wants one clean ctrl rerun without an excursion. No commit.

Commands:

```
cd /home/sehaxe/dormouse2/train
CUDA_VISIBLE_DEVICES=1 DORMOUSE_GPU_CLAIM=/tmp/opencode/g1fix/gpu1.holder \
  uv run --no-sync python -m dormouse_train.cli train \
  --config /tmp/opencode/g1_c_dw/ctrl8192_4k.toml --steps 4000   # exit 0, 2269 s
CUDA_VISIBLE_DEVICES=1 DORMOUSE_GPU_CLAIM=/tmp/opencode/g1fix/gpu1.holder \
  uv run --no-sync python -m dormouse_train.cli train \
  --config /tmp/opencode/g1_c_dw/dw8192_4k.toml --steps 4000     # exit 0, 2420 s
CUDA_VISIBLE_DEVICES=1 uv run --no-sync python /tmp/opencode/g1_c_dw/splithalf.py
python3 /tmp/opencode/g1_c_dw/analyze4k.py   # CPU, journal analysis
```


### Attribution rerun: fresh ctrl8192 vs paired dw (GPU1, 2026-12-12)

Rerun config `/tmp/opencode/g1_c_dw/ctrl8192_4k_b.toml` = the paired
run's `ctrl8192_4k.toml` with only `out=` changed to
`runs/speed100k/g1fix4k_ctrl8192b` (file diff verified; paired ctrl
journal untouched). Seed 7, same data order. GPU1 free at start
(30 MiB, no compute apps) and unshared throughout (single tenant at
mid-run peek); exit 0.

| arm (GPU1, unshared) | tok/s median | wall (process) | eval@3999 loss |
|---|---:|---:|---:|
| ctrl8192b (fresh) | 15,311 | 2343 s | 4.4434 |
| ctrl8192a (paired) | 15,235 | 2269 s | 4.7480 |
| dw8192 (paired) | 14,198 | 2420 s | 4.4219 |

Δeval dw - ctrl_b: @999 **+0.3906**, @1999 -0.1016, @2999 -0.2539,
@3999 **-0.0215** (Δbpb -0.0085). One-sided non-inferiority
Δ<=+0.02 passes at 3999; the ±0.05 numeric bound also holds. But
the clean-ctrl precondition fails: ctrl_b excursioned again.
Max 100-step roll20 train rise +3.21 ending @1110 (ctrl_b roll20
7.9 @1000 -> 10.57 @1100, volatile 1050-1150); 226 end-steps have
rise >1.0 (incl. the shared spike @627). Elevated again @1450-1500
(roll20 8.5 vs dw ~7.0), recovering by 1600; plus an eval-only
spike @1899 (eval 8.83 while train roll20 flat ~7.0). Δtrain
rolling-20 median per 500-block (dw-ctrl_b): +0.01, +0.45, -0.28,
-0.23, -0.33, -0.27, -0.05, -0.06. Onset counters unremarkable:
per-step `clip=1.0, dw_dense=117, dx_dense=117, nan_check=1.0` at
999->1099 (identical profile at ctrl_a's 1299->1399 onset);
`param_clip_scaled` cumulative is high in all three arms
(25k/30k/27k), grad-norm max in the onset window 116 @1091 (global
max 120.5). No discrete counter flip marks onset. Same-seed reruns
are not bitwise reproducible here (ctrl_b-ctrl_a eval already
-0.34 @999), so onset step differs; BOTH ctrl runs excursion in
the 1000-1600 region, the dw run in neither window. Grad ratio
dw/ctrl_b median 1.045 (the paired 1.266 was regime-dependent).

### Verdict: branch 3 (shared-path instability), dw not worse in either pair

Pre-declared rule 1 (clean ctrl + |Δ|<=0.05) does not fire: ctrl_b
is not clean. Rule 2 (dw better >0.10) does not fire: Δ@3999 vs
ctrl_b is -0.0215. Rule 3 fires: excursion recurred in the fresh
ctrl at the same region (1000-1600; largest rise ending @1110),
with no counter anomaly at onset. Instability sits in the shared
training path, not in fp4-dw: dw excursioned in neither run, and
dw's final eval beats or matches both ctrls (-0.326 vs ctrl_a,
-0.022 vs ctrl_b). Recommend a stability investigation separate
from fp4 (excursion region 1000-1600 in ctrl path, onset counters
above). Gate reformulation (one-sided non-inferiority) is supported
by both pairs on Δ@3999, but promotion should wait for the
stability question or an explicit manager decision to accept it.
No candidate config written. No commit.

Commands:

```
cd /home/sehaxe/dormouse2/train
CUDA_VISIBLE_DEVICES=1 DORMOUSE_GPU_CLAIM=/tmp/opencode/g1fix/gpu1.holder \
  uv run --no-sync python -m dormouse_train.cli train \
  --config /tmp/opencode/g1_c_dw/ctrl8192_4k_b.toml --steps 4000   # exit 0, 2343 s
python3 /tmp/opencode/g1_c_dw/analyze4kb.py   # CPU, journal analysis
```


### Shared-path excursion investigation (CPU/log analysis, 2026-12-12)

Journals aligned step-by-step: ctrl_a `g1fix4k_ctrl8192`, ctrl_b
`g1fix4k_ctrl8192b`, dw4k `g1fix4k_dw8192`, dw2k `g1fix2k_dw8192`,
ctrl2k `g1fix2k_ctrl8192` (analysis:
`/tmp/opencode/g1_c_dw/analyze_excursion.py`).

Onset alignment (train roll20, steps 900-1800): ALL arms spike in
950-1150 (peaks roll20 8.65-10.75) and recover from that first
event within 10-70 steps. The pathology is a SECOND sustained
elevation (roll20 > 8.0) that only dense-dw arms enter:
ctrl_a 184 steps @1359-1543 (+36 @1546, +53 @1607), ctrl_b 54 steps
@1449-1503 (+49 @1126), ctrl2k 166 steps @1097-1263. dw4k: longest
run 20 steps @991; dw2k: 45 steps @1020 (its primary spike only).
Sustained plateau (>=49 steps >8.0): **3/3 ctrl runs, 0/2 dw runs**.

Hypothesis tests:
- **H1 schedule milestone: REJECTED.** Logged lr is flat 1e-5 from
  step 80 to 3600 in all arms (WSD warmup 0.02, stable to 0.9; no
  transition at 1000-1600). The excursion region is absolute-step,
  not fractional: it appears at the same steps in 2000-step runs
  (total=2000) and 4000-step runs, and weight-average EMA start
  (0.5 fraction: step 1000 vs 2000 by total) does not track it.
  `alpha_clamped` journal events fire every 100 steps in all arms
  from step 200/300 — routine, not onset-marking.
- **H2 data shard transition: REJECTED as stated; batch-trigger
  version supported.** `TokenBin._starts` draws windows by
  `default_rng([seed, step])` (`data/bin.py:43-47`): random windows
  per step, identical batches across arms at the same step (per-step
  loss correlation 0.990-0.996 over steps 0-500, same corpus digest
  `724e49327568` in every journal). There is no sequential offset or
  shard boundary at steps 1000-1600 (8.2-13.1M tokens is not a file
  position; each step samples anywhere in the 2e9-token file). But
  the same hard batches hit all arms: every arm spikes @950-1150.
- **H3 clip saturation: WEAK-MODERATE correlate, not clean.**
  `param_clip_scaled` rate (per-step, eval diffs) rises pre-onset
  in both 4k ctrls (ctrl_a 14->36->41 @899-1099; ctrl_b 12->33->38)
  while dw4k is flat (29->31->25); but dw2k also rises (27->38)
  without a sustained plateau, and extreme worst-factors (~0.05)
  occur in dw arms too. `param_clip_decay=0.99` is the PerParamClip
  EMA rate (~100-step horizon, `gradclip.py:203`), so a saturating
  reference during the high-grad regime remains mechanistically
  plausible but unproven. Open.
- **H4 nondeterminism amplification: SUPPORTED as realization
  mechanism.** Same-seed ctrl_a vs ctrl_b track within ~0.09
  through step ~300 (first single-step |d|>0.05 @66; sampled diffs
  <=0.09), then diverge macroscopically at the shared spike:
  first 20-consecutive |d|>0.05 run @616, |d| reaches 2.15 @640.
  After divergence each ctrl excursiones independently in the same
  1000-1600 region — the region is intrinsically unstable, the
  exact onset/plateau realization is chaotic. Grad-norm regime
  @1000-block (median): ctrls 25.8-27.0, dw4k 18.3, dw2k 27.9 —
  dw2k breaks a pure grad story.

Root-cause statement: the trigger is shared (hard per-step batch
draws @950-1150 under the seeded sampler, high-grad regime, all
arms spike and recover); the sustained-plateau failure-to-recover
segregates perfectly by backward path in the available runs
(dense-dw 3/3, fp4-dw 0/2). From logs alone the recovery mechanism
(dense-dw dynamics vs clip-EMA saturation vs fp4 quantization
noise) is NOT decidable. Discriminating probe queued, NOT RUN
(no free GPU window; onset is absolute-step so <=600 steps cannot
reach it): `/tmp/opencode/g1_c_dw/probe_excursion.sh` —
P1 ctrl with `param_clip=8.0` (H3 toggle), P2 ctrl with `seed=8`
(batch-draw toggle), 1600 steps each on a free card (~15 min;
caveat: `--steps 1600` moves WSD decay to step 1440, judge onset
@1350-1450). Success criterion: sustained roll20>8.0 run >=49
steps in 900-1800 = plateau present.

Gate implication: adopt the one-sided rule (promote if
Δeval@final <= +0.02 AND no sustained dw cliff). Numbers: both
pairs pass Δ (dw-ctrl_a -0.326, dw-ctrl_b -0.022, dw2k pair
earlier -0.174 with Δtrain medians <=+0.042); dw shows no sustained
cliff in 2000+4000 steps (longest >8.0 run 45 steps, its primary
spike). The two-sided 0.02 gate was unresolvable by construction
(checkpoint eval swings ±0.3-0.5 early; ctrl excursion lottery
moves Δ by ~0.3). Track the excursion as a separate shared-path
stability bug (probe above); it is not evidence against fp4-dw.
No candidate config written by this investigation. No commit.

## 2026-12-12 (later still): fresh kernel profile (GPU1) + step-scoped ternary rebuild elimination

### Re-profile (GPU1 RTX 5060 Ti, clean window 30 MiB/0%, eager `fp4dw8192`
### skeleton, 8192 tok/step, synthetic fixed batch, 4 warm + 12 profiled)

Script `/tmp/opencode/profile_stack.py` (Trainer.build objects, `train_step`
loop, torch.profiler CPU+CUDA, shapes on; trace
`/tmp/opencode/profile_dw8192_eager_gpu1.json`). Kernel-level parse of the
trace (op-level `key_averages` double-counts autograd nodes, so kernels were
aggregated from trace events): **1,105 ms/step profiled kernel time**
(profiler-inflated; shares are the usable output). Peak 3.230 GiB.

| kernel | ms/step | cnt/step | group |
|---|---:|---:|---|
| cutlass bf16 GEMM nn (64x64) | 161.0 | 117 | GEMM bwd dx dense (dw arm) |
| cutlass bf16 GEMM tn | 143.0 | 145 | GEMM |
| cutlass bf16 GEMM nt | 23.7 | 26 | GEMM |
| fp4 `_scaled_mm` f32-out (dw dt) | 26.8 | 66 | GEMM fp4 |
| fp4 `_scaled_mm` bf16-out (fwd) | 24.9 | 234 | GEMM fp4 |
| elementwise Mul bf16 | 50.8 | 187 | non-GEMM |
| glu_bwd + glu_fwd | 53.7 | 24+48 | activation |
| cast bf16->fp32 | 31.5 | 136 | cast (CE/norm/rebuild) |
| cast fp32->bf16 | 27.3 | 399 | cast |
| ChunkKDA wy/h/intra/dAv fwd+bwd | ~85.8 | 8-24 ea | attention |
| Memcpy DtoD | 24.9 | 501 | copy |
| direct_copy elementwise | 22.4 | 164 | copy |
| `_quant_pair_kernel` | 19.6 | 96 | quantise |
| `_pack_t_kernel` | 16.6 | 131 | quantise pack |
| AdamW8Bit `_update_batched` (2 launches) | 16.7 | 2 | optimizer (fused, was 28.1 pre-fusion on GPU0) |
| flash_attn bwd | 16.1 | 4 | attention |
| ArgMin reduce | 15.3 | 30 | misc |
| Abs bf16 | 13.8 | 897 | ternary rebuild (threshold) |
| Add bf16 | 12.9 | 223 | elementwise |

GEMM (named) ≈379 ms = **34%**; **non-GEMM ≈66%** of kernel time on this
device/window (prior GPU0 eager read: ~55% of a 718 ms step — same conclusion,
different device/step definition). Adam fusion verified in-profile: 2 launches,
16.7 ms on the slower card. CPU side: 7,616 ms/step summed (overlaps CUDA);
`aten::to` 3,537 calls, `copy_` 2,627, `abs` 1,796, `__lshift__` 1,053 —
the rebuild signature: **897 Abs kernels/step against 103 weight slots**
(`code_builds`=103/step in journals). Per-call builders rebuild every pack at
every projection call because `Trainer.build` turns `_code_cache` off under
gradient checkpointing and `quant.cached_read` then bypasses its cache
entirely (forward calls + checkpoint recompute in backward).

### Pilot implemented: step-scoped ternary rebuild elimination (flag-gated)

- `quant.py`: step generation + `_step_cache` (env `DORMOUSE_STEP_CODE_CACHE=1`,
  default off; setter for tests). `cached_read` entries stamp the generation;
  a same-generation entry hits even with `_code_cache` off (version stamps
  still guard in-place updates). `lowbit_mm.prepare` bumps the generation once
  per step and force-builds; per-call builders then hit it — builds per step
  drop from ~400-900 to 103 (one per slot) in eager and in captured replay.
- `lowbit_mm.weight_codes` fp4 arm: boolean masked assigns replaced by the
  arithmetic nibble build `((t!=0)<<1) | ((t<0)<<3)` (bitwise identical;
  caught and fixed a missing `<<1` bit on `-1` via the parity test).
- bf16 traffic delta (profile arithmetic, labelled estimate): each eliminated
  build re-reads the bf16 shadow ~4 passes (~13 MB at the 1.65M-element mean
  weight) plus casts/packs; ~700 eliminated builds/step ≈ **~10 GB/step of
  bf16 shadow traffic removed**, plus ~2,500 fewer small launches/step eager.
  No activation tensor changes dtype; the win is not touching bf16 at all.
- CPU parity: `tests/test_step_code_cache.py` 5/5 (generation hit/invalidation,
  off-path unchanged, checkpointed Function saving the cached tensor has
  identical output+grads cache-on vs off, fp4 pack bitwise vs masked reference
  incl. full-range int8). `test_quant` + `test_lowbit_scale_floor` pass;
  ruff/mypy clean. `test_fp4_pair_pack`/`test_graph_moe` GPU tests OOM'd on
  busy GPU0 this session (environmental; card held by vision_smoke) — rerun
  queued with the stack below. GPU bitwise parity of a full step NOT MEASURED.

### Combined stack: NOT MEASURED (window closed)

Configs + driver ready at `/tmp/opencode/stack2k/{ctrlA16384,stack16384,
ctrlB16384}.toml` + `run_stack.sh` (GPU1, `DORMOUSE_STEP_CODE_CACHE=1` only on
the stack arm; stack = graph + fp4dw + Adam fusion + MoE fastpath + step-cache
+ batch 16384 — 16384 chosen because ctrl16384 was clean step-matched
(Δeval@499 −0.008) and the ×1.289 stack measured before was at 16384).
GPU1 freed mid-session (profile above) then a tenant retook it (10.5 GiB,
100%) before the 500-step arms could run. Gates (≥1.15× same-window, Δeval@499
≤0.02, no cliff, peak) therefore **unmeasured, not passed**; no
`configs/fp4fast.toml` written. Queue-ready command:

```
cd /home/sehaxe/dormouse2/train
GPU1 <2GiB other: bash /tmp/opencode/stack2k/run_stack.sh   # ctrlA -> stack -> ctrlB, 500 steps ea
```

### VRAM (measured peaks + static bytes/param, 191.35M params)

| item | bytes/param | MB |
|---|---:|---:|
| shadow bf16 | 2.00 | 383 |
| grad bf16 | 2.00 | 383 |
| AdamW8Bit int8 m+v (+fp32 scales/2048) | ~2.00 | 383 |
| EMA average bf16 | 2.00 | 383 |
| persistent static total | ~8.00 | ~1,531 |

Measured peaks: ctrl8192 graph 2.998 GiB, dw8192 graph 3.116 GiB (prior
sessions, GPU0/GPU1), dw8192 eager profiled 3.230 GiB (this session, GPU1),
stack16384 dw graph 4.429 GiB (prior, shared). Step-cache holds int8 code +
bf16 code + fp4 pack per ternary slot for the step (~3.5 B/ternary-param
transient, already allocated transiently per call pre-pilot; peak delta to be
read off the stack arm journal).

### Share after pilot + next two fusions (binding ≤10% non-GEMM target)

Projected: removing ~700 rebuilds/step takes Abs 13.8→~1.6 ms and the rebuild
share of cast/copy/shift rows (~25-40 ms total) → non-GEMM share ≈66%→~62%
of kernel time. Still ≫10%. Next two, by addressable ms/step (this profile):
(1) **norm+quantise_pair epilogue writing fp4 directly** — `_quant_pair_kernel`
19.6 + `_pack_t_kernel` 16.6 ms plus the norm write/read of bf16 normed
[8192×768] it makes redundant (~12.6 MB × ~96 pairs/step bf16 traffic);
(2) **chunked CE without fp32 logits** — cast rows 31.5+27.3 ms/step carry the
`[2048,32768]` fp32 materialisation per chunk (fwd + checkpoint recompute);
a bf16 logsumexp-minus-target-logit chunk removes that copy and its backward.
ChunkKDA elementwise chains (~86 ms kernels + Mul/Add rows around `_project`)
are the runner-up after those two. dx-under-graph stays refused at load
(unchanged); dw+graph is the fp4 backward path.

## 2026-12-12 (later still): norm+quantise epilogue + fp32-free CE implemented; bench blocked

### Fusion 1: norm+quantise_pair epilogue (`fp4_bwd._norm_quant_kernel`)

One 16-row Triton tile loads the raw row once (optionally `x+delta`), computes
RMSNorm in fp32 registers, rounds to bf16, stores the bf16 normed tensor, and
writes BOTH fp4 packings (row pack + dw tpack, `_quant_pair_kernel` math copied
verbatim) from the rounded values. `_NormQuantise`/`_ResidualNormQuantise`
autograd Functions (torch-ops backward recomputing row stats) register the packs
via `lowbit_mm.register_fused_pack` + `put_tpack`, so `_quantised` hits them at
the first projection. Wired single-path in `fused.norm`/`fused.residual_norm`
(structural gate only: CUDA, contiguous, grad-enabled, width %128 ≤1024,
rows %64, bf16/fp32, fp4 mode on — decode/eval/CPU keep the library path).
Removes per site: lib norm write + autocast cast pass + quantise read of normed.
GPU parity (GPU1 clean window, 8192x768): normed bf16 99.9995% bitwise vs manual
norm (31 of 6.29M differ by 1 ulp, reduction order), row codes/scales/tscales
BITWISE vs `quantise_pair(manual_norm)`, dw codes differ in <1e-6 of bytes,
codes-from-same-normed bitwise identical, backward grad rel err 5.1e-8,
`_quantised` registration hit verified. CPU: `tests/test_norm_quantise.py` 2/2.

### Fusion 2: chunk CE without fp32 logits (`loss.chunk_ce`)

`_ChunkCE` Function: streaming Triton kernels (online logsumexp fwd; softmax-minus-
one-hot bwd replaying saved per-row lse), fp32 accumulators, bf16 logits in/out;
`grad_ce` is materialised contiguous first (autograd delivers it stride-0 from a
sum — caught by GPU parity, rows past the first read garbage scales). Wired into
`_chunk_sum` and `chunked_slice_loss` (single path; CPU takes the torch formulation
inside the same Function). GPU parity (2048x32768 bf16 chunk): loss rel err 2.4e-8,
grad rel err 9.4e-7 vs fp32-cast ATen CE; peak chunk working set **128 MiB fused vs
768 MiB ATen** (bf16 logits 128 MiB retained either way; the fp32 cast + fp32
softmax copies are gone). CPU: `tests/test_ce_fused.py` 7/7 incl. CUDA regression.

### Combined bench: NOT MEASURED (window closed twice)

GPU1 freed for the parity runs above, then a tenant retook it (4.5-5.4 GiB, 100%)
through an 8-min poll. Queue-ready: `/tmp/opencode/stack2k2/run_stack2.sh`
(ctrlA8192 -> stack8192 -> ctrlB8192 @500, then ctrl/stack32768 @200; per-arm
<2 GiB check; `PYTHONSAFEPATH=1` required — the train-root `kernels/` dir shadows
the `kernels` package FLA imports, without it KDA raises LoudError).
Control = production config on the fused base (both fusions active in both arms);
stack adds fp4dw + step-cache env. batch32768 activation estimate (ckpt on):
static 1.53 GiB + ~4x the 8192 over-static (~1.6 GiB) + CE/workspace ≈ 6.7 GiB
< 14 GiB — launchable when a window opens; prior ctrl32768 journal peak 5.88 GiB.

### 100k budget arithmetic + verdict

100k tok/s = 81.9 ms/step at 8192 tok; useful work 6·191.35M·8192 ≈ 9.40 TFLOP/step
→ 115 TFLOP/s effective needed. Clean graph step today 323 ms. Profile shares
(eager GPU1, kernel-level) applied to the clean step (labelled approximation):

| cluster | clean-equiv ms | required at 82 ms total | plausible floor |
|---|---:|---:|---|
| bf16 dx GEMM (dw arm: dx dense) | ~96 | ≤30 | ~43 with dx-fp4 (isolated 2.22x) |
| fp4 GEMM fwd+dw | ~15 | ≤15 | ~15 (already there) |
| non-GEMM total | ~213 | ≤24 | ~60-80 after all named fusions |
| of which: rebuild+casts (fused now) | ~45 | — | ~10 |
| KDA kernels+project epilogue | ~45 | — | ~25 |
| glu fwd+bwd | ~16 | — | ~10 (epilogue fusion) |
| quantise/pack | ~11 | — | ~8 |
| Adam fused | ~5 | — | ~5 |

Traffic floors are not binding (activation chain at fp4 storage ≈ 0.5-1 GB/step
≈ 1 ms at card bandwidth); kernel-count/latency and GEMM throughput are.

**100k reachable: NO at 191M on 5070Ti-class; binding constraint = bf16 dx GEMM
(~96 ms clean-equiv alone exceeds the 82 ms budget) with dx-under-graph refused.**
Realistic ceiling on the dw-only path with every named fusion: step ≈260 ms ≈
31-33k tok/s clean (matches the earlier ×1.289 stack projection 32,672).
Closing beyond that requires, in order: (1) dx-under-graph fix (driver/pool
capture bug, refused at load today) → GEMM ~58 ms, step ~150-180 ms ≈ 45-55k;
(2) non-GEMM ≤10% via glu-epilogue and KDA-project fusions; (3) batch/launch
amortisation. Next two clusters after this pass (not implemented): glu epilogue
(104 ms profiled incl. Mul rows around it) and KDA `_project` epilogue
(normalize/softplus/sigmoid/repeat_interleave, est. ~40 ms addressable).
Non-GEMM share after both fusions (profile arithmetic): 66% → ~63% of kernel
time. No commit; production defaults unchanged (step-cache remains env-gated
pending the queued bench; removal plan: flip default on after that measurement).


### Excursion probe results P1/P2 (GPU1, 2026-12-12)

Setup verified against `probe_excursion.sh`: ctrl8192 lineage
(`ctrl8192_4k_b.toml` = paired ctrl config, only `out=`/`out` name
changed). P1 `probe_ctrl_clip8.toml`: `param_clip 4.0 -> 8.0`
(`train/gradclip.py` PerParamClip `multiple`, consumed at
`trainer.py:216`) + `out=`. P2 `probe_ctrl_seed8.toml`: `seed 7 ->
8` + `out=`. 1600 steps each. Launch incidents, honestly: P1
attempt 1 died at step ~99 eval with CUDA OOM after other tenants
flooded GPU1 mid-run (4.55+2.54+3.69 GiB foreign processes); two
further attempts died at startup on a concurrent venv mutation
(`transformers` now eagerly imports HF `kernels`, shadowed by local
`train/kernels/` — fixed for these launches with
`PYTHONSAFEPATH=1`, verified by control below). POLL discipline:
60s polls, first card <2 GiB pinned, never killed.

Plateau table (900-1600 window; roll20>8.0 criterion unless noted):

| arm | device/wall | >8.0 steps | sustained runs | max 100-step rise | eval@99 / @1599 |
|---|---|---:|---|---:|---|
| ctrl_b (ref, clip4 seed7) | GPU1 clean, 4000 st | 192 | 27/20/49/54 | +3.21 @1110 | 8.66 / (4000) |
| ctrl_a (ref, clip4 seed7) | GPU1 clean, 4000 st | 246 | 184 @1359 | +2.50 @1380 | 8.73 / (4000) |
| dw4k (ref) | GPU1 clean, 4000 st | 55 | 20 @991 only | +3.51 @651 (shared spike) | 8.76 / (4000) |
| P1 clip8 (seed7) | GPU1, 1088 s | n/a* | none (eval proxy) | max eval rise +0.006 | 10.18 / 7.85 |
| P2 seed8 (clip4) | GPU1 shared†, 1408 s | 21 | none | +1.71 @1459 | — / — |
| replica clip4 seed7 (SAFEPATH control) | GPU1, 1022 s | n/a* | eval bump +1.93 @899 | — | 8.69 / 5.42 |

*SAFEPATH launches log step loss only at eval steps (16/1600
non-None) in BOTH P1 and replica — scoring for those two arms uses
the eval trajectory. †P2 tok/s median 14,041 (shared window).

Validity control: the replica (clip4 seed7 under the same
PYTHONSAFEPATH launch) matches references at step 99 (eval 8.69 vs
8.66-8.76) and REPRODUCES the excursion in eval space
(6.02@799 -> 7.95@899 -> 8.54@999 -> 6.92@1099). So P1's launch
mode is not the confound; clip8's divergence from step 99
(eval@99 10.18, +1.49 vs replica) is the toggle's own effect.

### Probe verdict: P1 branch (clip binding) with a hard caveat; P2 batch-trigger confirmed

P1: clip8 removes the excursion completely (monotone eval descent,
max consecutive rise +0.006 vs replica +1.93 and ctrl +3.21
roll20) AND degrades training everywhere (eval@1599 7.85 vs
replica 5.42; clip rate ~0-2/step vs 12-41 — the 8x ceiling almost
never binds). Per the pre-declared rule, clip saturation is
binding for the plateau; but simply raising `param_clip` trades
the plateau for permanently worse loss. Recommend a per-param
clip redesign as a separate fix (candidates from logs: EMA decay
0.99 reference lag during the high-grad regime, or a
phase-dependent multiple — early steps need the tighter ceiling,
the 950-1600 window is where saturation bites). Production
default NOT changed here. P2: seed8 shows no plateau (21 steps
>8.0, no sustained runs, max roll20 8.36) — seed-7 batch draws
are a necessary trigger. Mechanism, both probes combined: the
seed-7 hard-batch window @950-1150 spikes every dense-dw arm;
with `param_clip=4` the EMA-reference saturation prevents
recovery into the sustained plateau; fp4-dw arms recover from the
same batches without intervention. Eval loss was logged in all
probe arms (16 evals each). No commit.

Commands:

```
cd /home/sehaxe/dormouse2/train
CUDA_VISIBLE_DEVICES=1 DORMOUSE_GPU_CLAIM=/tmp/opencode/g1fix/gpu1.holder \
  uv run --no-sync python -m dormouse_train.cli train \
  --config /tmp/opencode/g1_c_dw/probe_ctrl_seed8.toml --steps 1600   # P2 exit 0, 1408 s shared
PYTHONSAFEPATH=1 CUDA_VISIBLE_DEVICES=1 DORMOUSE_GPU_CLAIM=/tmp/opencode/g1fix/gpu1.holder \
  uv run --no-sync python -m dormouse_train.cli train \
  --config /tmp/opencode/g1_c_dw/probe_ctrl_clip8.toml --steps 1600   # P1 exit 0, 1088 s
PYTHONSAFEPATH=1 CUDA_VISIBLE_DEVICES=1 DORMOUSE_GPU_CLAIM=/tmp/opencode/g1fix/gpu1.holder \
  uv run --no-sync python -m dormouse_train.cli train \
  --config /tmp/opencode/g1_c_dw/probe_ctrl_replica.toml --steps 1600 # control exit 0, 1022 s
```
