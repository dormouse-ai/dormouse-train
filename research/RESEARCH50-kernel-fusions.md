# RESEARCH50 — kernel fusion map for the whole training step

2026-12-13. Production geometry: `configs/train138m.toml` (191.35M params,
12 blocks = 8 KDA + 4 GQA, `d_model=768`, `d_ffn=3072`, vocab 32768,
4×2048 = 8,192 tok/step, ternary + nvfp4 forward, bf16 backward except the
fp4-dw arm, grad checkpointing on, CUDA graph on). Sources: profile sections
of `research/SPEED-100K.md` (GPU0 eager profile lines 357-382; GPU1 profiled
step lines 1067-1100; 100k budget lines 1229-1258), `research/ENGINE-PRO.md`
(zero-sync rules R1-R7, migration phases), in-tree kernels
(`model/fused.py`, `model/loss.py`, `model/kda.py`, `model/block.py`,
`model/moe.py`, `model/projections.py`), primaries in
`dormouse-kernels/research/KR5-fused-design.md` (Liger/ComFuse/PipeLink).

Traffic arithmetic convention: a fusion's saving is the eliminated HBM
round-trip (intermediate write + its later read), bf16 = 2 B/elem, fp32 =
4 B/elem, fp4 pack = 0.5 B/elem. Calls/step count the forward pass plus the
checkpoint recompute in backward (×2 evaluations) where the site sits inside
a checkpointed block. All GB/step figures are ESTIMATE from shapes; profiled
ms are the measured anchors. SPEED-100K's own warning binds the ranking:
"traffic floors are not binding … kernel-count/latency and GEMM throughput
are" (lines 1246-1247), so read the ms column next to the GB column.

Profile anchors (measured): eager kernel time is 55-66% non-GEMM (GPU0 old
step lines 48-52; GPU1 profiled lines 1101-1102). GPU1 top non-GEMM rows:
ChunkKDA ~85.8 ms, glu fwd+bwd 53.7 ms (48+24 calls), casts 31.5+27.3 ms,
Mul 50.8 ms, quantise/pack 19.6+16.6 ms, Adam fused 16.7 ms (lines
1086-1096). Clean-step equivalents: glu ~16 ms, KDA+project ~45 ms,
quantise ~11 ms, Adam ~5 ms; floors after fusion ~10 / ~25 / ~8 / ~5 ms
(lines 1235-1244).

## Ranked fusions (bytes saved × calls/step @ 8,192 tok)

| # | fusion | saved per call | calls/step | GB/step (ESTIMATE) | profile anchor | parity gate |
|---|---|---|---|---|---|---|
| 1 | Step-scoped ternary code cache — kills per-call rebuilds (Abs/copy/cast/shift kernels) | ~14 MB shadow re-reads/build (SPEED est.) | ~700 builds eliminated | ~10 (SPEED line 1125-1126) | Abs 13.8 ms, casts ~59 ms | cache-on vs off identical fwd+grads, GPU bitwise pending (CPU 5/5 done) |
| 2 | GLU epilogue: packed gate+up GEMM writes only `silu(g)*u` | 201.3 MB (gate+up writes 100.7 + glu reads 100.7) | 24 first-pass (48 incl. recompute*) | 4.83 (9.66*) | glu 53.7 ms profiled; clean ~16→~10 ms | fp64 numpy anchor + gradcheck 1e-6 rel (KR5 L7); bf16 tol atol 1e-3/rtol 1e-2 |
| 3 | Chunk CE without fp32 logits — DONE in tree (`loss._ChunkCE`) | 536.9 MB/chunk-eval (fp32 write+read) | 8 chunk evals (4 fwd + 4 recompute) | 4.29 | cast rows 58.8 ms; working set 768→128 MiB/chunk | measured: loss rel 2.4e-8, grad rel 9.4e-7 vs fp32 ATen |
| 4 | Head-GEMM epilogue CE fwd + CE-bwd in dx-GEMM prologue (logits never materialise) | fwd 268.4 MB/chunk-eval; bwd 201.3 MB… per chunk: grad write 134.2 + bwd logits read-side | 8 fwd evals + 1 bwd | 3.22 | copy_ [2048,32768] 11.6 ms + casts | vs fp32 ATen CE: loss rel ≤1e-6, grad rel ≤1e-5, edge rows (target=argmax, max-logit) |
| 5 | KDA `_project` alpha epilogues: silu into `a_down` epi; bias+softplus+exp+clamp into `a_up` epi; sigmoid into `beta` epi; drop the `x.float()` cast (`NO-BF16.md:97`) | 100.7-151.0 MB + cast 37.7 MB per block-eval | 16 (8 blocks ×2) | 2.2-3.0 + 0.60 | KDA project epilogue est. ~40 ms addressable (SPEED 1257) | vs torch `_project` fixed batch grad rel ≤1e-6 fp32; `alpha_clamped` counter still fires |
| 6 | Norm+quantise_pair epilogue — DONE in tree (`fp4_bwd._norm_quant_kernel`, `fused.py:179-209`) | 25.17 MB (normed bf16 write + quantise read) | 50 (25 sites ×2 evals: 12 norm1 + 12 residual_norm + 1 final) | 1.26 | quantise_pair 19.6 + pack_t 16.6 ms | measured: row codes/scales bitwise vs `quantise_pair(manual_norm)`, bwd grad rel 5.1e-8 |
| 7 | Param tail single pass: clip factor computed in AdamW8Bit bucket kernel; EMA update in same kernel | 3 passes × 382.7 MB (clip write, Adam grad re-read, EMA param re-read) | 1/step | 1.15 | Adam fused 16.7 ms/2 launches; clip+EMA ≈+2.3% under graph (ENGINE-PRO §4) | bitwise vs sequential clip→Adam→EMA, synthetic 3-step, both dtypes (bucket-test pattern) |
| 8 | KDA `_project` tail: conv+SiLU+split+L2-normalize(q,k) in one kernel | ~63 MB/block-eval (conv-out, silu r/w, norm r/w passes) | 16 | 1.01 | ChunkKDA cluster ~85.8 ms profiled | vs eager chain rel ≤1e-6 fp32; causal-seam test with `packed_hist`; chunk≡recurrent (Eq.1 anchor) |
| 9 | dx pack into producer epilogues (glu_bwd / norm bwd write fp4 pack directly) | 25.17 MB @768-wide, 100.66 MB @3072-wide | ~117 dx sites (dw arm) | ~4.4 ESTIMATE (mix from arch counts; row-local producers only) | quantise kernels 36.2 ms combined | codes bitwise vs `quantise_rows(g)`; dx rel vs dense in G1 band 0.116-0.120; graph replay clean (dx-under-graph segfault refusal stands until proven) |
| 10 | Residual-add epilogues: down-GEMM epi adds residual; expert-down epi adds shared-out (MoE) | 25.17 MB/add | 48 (2 sites × 12 blocks × 2 evals) | 1.21 | inside Mul/Add rows (50.8+12.9 ms) | bitwise vs separate add (same accumulation) |
| 11 | KDA `_write` fusion: head-RMSNorm + sigmoid(gate) mul written once (sigmoid in gate-GEMM epi) | 50.3 MB/block-eval | 16 | 0.80 | part of KDA ~45 ms clean-equiv | vs eager `_write` rel ≤1e-6 fp32, finite-check |
| 12 | `repeat_interleave` k,v (2→12 heads) removed: chunk kernel strides kv-heads | 25.17 MB writes/block-eval | 16 | 0.40 | in KDA cluster | chunk out bitwise vs materialised-input run |
| 13 | RoPE into q/k-proj epilogues (GQA) | 29.36 MB/block-eval | 8 (4 blocks ×2) | 0.23 | tail rows | vs `_rotate` rel ≤1e-6; prefix invariance (future-token perturbation) |

* GLU epilogue legality fork: variant (b), recommended — packed-GEMM epilogue
in the first forward only; the checkpoint recompute materialises gate/up so
`glu_bwd` stays a fused pointwise kernel with in-place grads and silu
recompute from saved operands (Liger pattern, KR5 S1-code). Zero extra
FLOPs, 4.83 GB/step. Variant (a) also epilogues the recompute and recomputes
gate+up GEMMs inside backward: 9.66 GB/step saved but +1.86 TFLOP/step
(≈3.8 ms at the measured 483 TFLOP/s fp4 forward rate) — traffic is not the
binding constraint, so (b) is the fastest legal form. Primaries: PipeLink
GEMM+SwiGLU documents 1.2× vs cuBLAS on Blackwell (KR5 S5); Liger SwiGLU is
speed *parity* fwd with the win in memory and backward recompute (KR5 S1) —
plan for launch/memory win, not GEMM speedup. Trap from Liger code: an fp64
scalar silently promotes silu to fp64 and halves throughput (KR5 line 50);
the parity test must pin fp32 accumulation.

Not ranked (measured dead ends / already eliminated): MoE dispatch
sort+gather+pad+scatter at experts=1/topk=1 — identity fast path already in
tree, cluster gone from top-15 (SPEED lines 270-275, 380-381); AdamW8Bit
395→2 launch fusion DONE, bitwise-identical, 21.0→9.0 ms isolated
(lines 761-833); router skip at experts=1 DONE (lines 384-400).

Micro-item: final norm's quantise packs have no dw consumer — skip pack
writes there (~6.3 MB × 2 evals/step). Legal because `_pair_ok` is
structural; gate the skip on "no registered consumer", not on a flag.

## **Fastest legal step decomposition**

Legal = static shapes only (ENGINE-PRO R7), zero host reads in-step (R1-R3,
Phase-1 implementation already landed: boundary-only loss read, device
NaN scrub, async journal), checkpoint recompute retained (ckpt-off OOMs at
16,384 and is unproven at 8,192), dx-fp4 refused under graph (driver/pool
capture segfault, SPEED lines 305-353) so backward GEMMs are bf16-dx +
fp4-dw until that refusal is retired by evidence — this alone caps the step
(bf16 dx ≈96 ms clean-equiv vs the 82 ms budget for 100k, lines 1237,1249).

Per step (~18 kernels/block fwd, mirrored bwd, ≈650 launches total vs ~12k
eager today — launch count matters only for capture validity, not wall):

1. Pinned double-buffer batch: one `index_select` issue (ENGINE-PRO R4).
2. Embed lookup + rank-128 up-projection, one fused kernel.
3. Per block:
   - `fused.norm` (norm+quantise epilogue, DONE) → normed + packs for dw.
   - KDA branch: `q_lat`+`kv_lat` GEMMs → `q_up`+`kv_up` GEMMs → one
     conv+SiLU+split+normalize(q,k) kernel → alpha branch (`a_down` GEMM
     with silu+cast-in-tile epilogue, `a_up` GEMM with
     bias+softplus+exp+clamp epilogue, `beta` GEMM with sigmoid epilogue)
     → FLA chunk kernel reading k/v at kv-head stride → `_write` fused
     kernel (head RMSNorm × sigmoid(gate), sigmoid in gate-GEMM epi) →
     `proj` GEMM. GQA branch instead: q/k/v GEMMs with RoPE epilogues →
     flash-attn → o-proj.
   - `residual_norm_quantise` (DONE): reads x and attn_out once, writes
     residual + normed + both fp4 packs.
   - FFN ×2 (shared + expert): packed gate+up GEMM with SwiGLU epilogue →
     down GEMM whose epilogue adds the residual (expert down adds
     shared-out first). MoE at experts=1/topk=1 runs both on the rows
     (already the in-tree identity path).
4. Final norm (packs skipped, no consumer) → head GEMM per 2,048-row chunk
   with online-logsumexp CE epilogue, target-logit gathered in-kernel,
   per-token CE summed on device; backward recomputes one chunk at a time.
5. Backward mirror: CE-bwd inside head-dx prologue; dw via the fused packs
   (DONE, zero `dw_dense`); dx bf16 (legal arm under graph); fused glu_bwd
   (recompute silu, in-place grads); KDA bwd fused with `_write` bwd and
   `_project` bwd epilogues (normalize+silu+conv in one kernel per tensor);
   norm bwds recompute row stats in-register (already the in-tree form).
6. Param tail, one bucket pass per dtype/group: global-norm clip factor →
   AdamW8Bit update → EMA update, all scalars as device tensors
   (ENGINE-PRO Phase 3). Two launches at production shape.

Realistic ceiling with every fusion above on the dw-only legal arm:
≈260 ms/step ≈ 31-33k tok/s clean (SPEED lines 1251-1252, measured ×1.289
stack ratio agrees) — non-GEMM clean-equiv falls ~213→~60-80 ms, still far
from ≤10% and far from 100k. The binding wall is not traffic: it is the
bf16 dx GEMM plus kernel-launch latency inside ~650 small kernels.

## Parity-gate discipline (applies to every row)

Repo rules, non-negotiable (SPEED-100K G1-G4 pattern; ENGINE-PRO §7-8):
external anchor (fp64 numpy formula or dense bf16 reference), never a
golden hash of our own earlier run; stated tolerance in the spec before the
kernel lands; counter fires per call (`MissingReport` otherwise); fixed
-`batch` fwd+bwd rel-err at production shapes incl. ragged 648-row and
K=64/K=3072 sites; CUDA-graph replay clean (the dx segfault is the standing
warning); 200-step paired run vs same-window control, Δeval ≤ 0.02
one-sided non-inferiority (two-sided 0.02 was unresolvable at
`eval_batches=8`, SPEED lines 905-907) and no sustained cliff. Measured
status today: rows 3, 6, 7(partial), 1(CPU) pass their unit gates; rows
2, 4, 5, 8-13 are unimplemented — traffic figures above are the sizing
argument, not a speed claim. Whole-step tok/s for any combination remains
unmeasured until a bracketed same-window A/B runs on a free card.

## GLU epilogue implementation (variant b, probe)

Implemented 2026-12-13 in the integrated tree (`wt-v3`): `glu_packed` /
`glu_gate_up` in `src/dormouse_train/model/fused.py`, tests in
`tests/test_glu_epilogue.py`. Not committed; `block.py` wiring untouched (separate
gate/up `nn.Linear` modules stay the callers' problem until a packed weight
layout lands).

Mechanism (variant (b) legality form): one packed operand pair — packed weight
`[2*d_ffn, d_model]` in `nn.Linear` layout (gate rows first) for `glu_packed`, or
separate `[d_ffn, d_model]` gate/up weights for `glu_gate_up` — through a custom
`torch.autograd.Function` tiled over `d_ffn` (default tile 1024 columns). First
forward: per tile, `silu(x@Wg_tile.T) * (x@Wu_tile.T)` in the work dtype (fp32;
fp64 inputs stay fp64, pinning the RESEARCH50 fp64-promotion trap shut) written
straight into the output tile; gate/up tiles are transient registers/buffers,
never written to HBM at full `[rows, d_ffn]` size. Saved for backward: only the
operands `x`, `gate_w`, `up_w` (asserted structurally in test via
`grad_fn.saved_tensors`). Backward (recompute materialises): per tile it
recomputes gate/up from the saved operands, applies the fused pointwise adjoint
(`dg = d*u*sig*(1+g*(1-sig))`, `du = d*g*sig`, the same formulas as the kernels
lib's `glu_bwd`), and accumulates `dx`, `dgate_w`, `dup_w` tile-wise. So what
still materialises, exactly: in forward, one transient `[rows, tile]` gate and up
per pass (plus a work-dtype cast of `x`, never of a gate/up tensor); in backward,
the same one-tile-at-a-time recompute. No full gate/up intermediate exists in
either pass; no extra FLOPs vs variant (a)'s backward-recompute-in-GEMM would
cost. `DORMOUSE_TRAIN_FUSED=off` selects the materialising reference (two full
GEMMs, or one packed GEMM for `glu_packed`) counted on `fused_eager`. There is
no Triton packed-GEMM kernel yet (the kernels lib has only the pointwise
`glu`/`glu_bwd`), so this tiled torch Function is the implementation on every
device and counts `fused_glu_packed_fwd`/`_bwd` per output element. Dense weight
tensors only: the nvfp4/ternary dw arm dequantises through its own readers and
is out of scope here. Odd `d_ffn`/odd rows work via the tile remainder; odd
packed row count, width mismatch, and `tile < 1` are `LoudError`s. No host reads
(`.item()`/`.cpu()`/`tolist()`/sync) anywhere in `fused.py`.

Parity (hard gate, CPU; oracle is the unfused chain written in the test):
fp32 fwd+grads `atol=1e-5/rtol=1e-5` (probe maxdiff 2.4e-7 fwd, ≤1.9e-6 grads);
fp64 `gradcheck(eps=1e-6, atol=1e-4)` passes and forward is exact at probe
shapes; bf16 forward `atol=1e-3/rtol=1e-2` vs the fp32 chain cast down (the bf16
torch chain rounds differently and is not the oracle), gradients by relative
norm ≤1e-2. Production shape `[8192,768] -> [8192,3072]` forward matches the
reference at fp32 tolerance (probe maxdiff 4.7e-10). Suites:
`tests/test_glu_epilogue.py` 12 passed + 1 GPU-skipped; existing
`tests/test_fused.py` 16 passed + 3 GPU-skipped; ruff check + format and mypy
clean on both touched files.

Bench: NOT_RUN_UNITS. No CUDA-capable torch exists in any interpreter on this
host (`torch 2.15.0+cpu`, `cuda.is_available() == False`), and both GPUs carried
other tenants above the free-window bar during the probe (GPU0 3.65 GiB, GPU1
1.92 GiB used by others). Exact command once a CUDA torch + free pinned GPU
exist: `CUDA_VISIBLE_DEVICES=<free> PYTHONPATH=src python -m pytest
tests/test_glu_epilogue.py -q -m gpu` for parity, plus a 50-run median
packed-vs-unfused timing at `[8192,768] -> [8192,3072]` — neither was run here.
Labels: CPU parity PASS; GPU parity + microbench NOT_RUN.

## RE-DEBUGGER B (scope) - GLU epilogue variant-b
Verdict: PASS B-glu (scope/API/flags/bench-honesty; parity not re-run here).
Recount vs 9877ebc (section states no base hash): GLU = fused.py +180/-0, 236->416 LOC, identical vs HEAD 1162481; + untracked tests/test_glu_epilogue.py 233 LOC, 13 tests.
Landed 9877ebc..1162481 (not GLU): a4423a8 M1, cf601c2 M2, 1162481 M6 = 10 files, 563+/47- (data/bin, data/sft, optim/adana|flip|muon, train/gradclip|graph|step, tests/test_wave1b_m1|m6), none fused/test_glu; security 567aecd and M9 df70930/2d9a17f are ancestors of 9877ebc.
Parallel dirty vs HEAD (separate): 16 tracked excl. fused.py (config_validate, conveyor/core|manifest, model/actstore|decode|loops|model|quant, optim/eightbit, tools/pass_sweep|serve_openai, train/graph|steering, tests/test_fp4_pair_pack|test_v3_m4_stack|test_wave1b_m1); untracked excl. test_glu: openspec/, v3/, train/dist.py, tests/test_cli_lazy_dispatch|test_decode|test_dist_t1|test_eightbit_resume_cast|test_wave1b_m9|test_wave1b_m10.
API/flags: 0 deletions, existing defs unchanged; additions only _work_dtype/_GluPacked/_check_glu_weights/glu_gate_up/glu_packed + GLU_PACKED_* exports; block.py untouched. No new env/mode: DORMOUSE_TRAIN_FUSED pre-existing at 9877ebc fused.py:57; new code branches only `_MODE=="off"` (fused.py:362,391), else always tiled (tile=1024 kwarg default).
Bench honesty: GLU section grep tok/s + digit-ms = 0 hits; states NOT_RUN_UNITS, GPU parity/microbench NOT_RUN, CPU parity only.
Lint spot: ruff check + format --check PASS on fused.py+test_glu_epilogue.py; mypy fused.py PASS exit 0.
## RE-DEBUGGER A audit (2026-12-13) — GLU packed epilogue variant-b, wt-v3 integrated tree

- Verdict: PASS A-glu (parity/semantics, tasks 1-4 all verified; scope notes below). Fixer section at lines 138-191 claims test_glu 12p+1 GPU-skip and test_fused 16p+3 GPU-skip on a CPU-only torch; my recount in wt-v3 venv (CUDA visible) differs — see suites line. `tests/test_glu_epilogue.py` exists only in wt-v3 (untracked), `fused.py` glu diff = +180 lines vs 9877ebc.
- Suites (CPU, threads≤2): `test_glu_epilogue.py` 13 passed (incl. cuda-marked test passing incidentally on shared GPU0; bench NOT_RUN, GPU poll: GPU0 3429 MiB / GPU1 3136 MiB used by others, >2 GiB threshold); `test_fused.py` 18 passed, 1 skipped (19 defs, same as baseline at 9877ebc; glu tests at test_fused.py:55,137).
- Own CPU probes (torch unfused oracle, seed 123): [2048,768]->[3072,768] tile256 fwd max 0.0, grad rel ≤1.9e-7 (gx/ggw/guw); [8192,192]->[8192,768] fwd rel 1.0e-7, grad rel ≤2.0e-7; odd [11,5]->[11,7] grad rel ≤1.2e-7; bf16 odd [13,7]->[13,9] fwd rel 3.6e-3, grad rel ≤6.0e-3 (<1e-2 gate); packed odd-ffn grad rel ≤1.1e-7; fp64 vs numpy max 4.4e-16; odd packed rows / mismatched weights / tile=0 raise LoudError (fused.py:323-343,385-389); non-contiguous x exact.
- Variant-b trace: fwd fused.py:271-275 computes gate/up per tile into output, discards tiles; fused.py:278 saves only x+weights (packed path: views into packed storage, fused.py:397). Bwd fused.py:299-310 recomputes gate/up/silu-deriv per tile from saved operands; full-size grads only (fused.py:296-298). No full gate/up tensor in either pass.
- Sync grep: no `.item/.cpu/.tolist/synchronize` in epilogue diff lines (test harness .item() at test_glu_epilogue.py:78-79 only).
- Notes (disclosed scope, INFO): (1) unwired: no src call site for glu_gate_up/glu_packed; block.py:88 still materialises via fused.glu — fixer discloses at lines 142-144, step traffic unchanged until wiring. (2) no kernel: tiled torch Function (fused.py:18-22, fixer lines 165-167 admit no Triton packed GEMM), gate/up tiles materialise per tile, so 4.83 GB/step traffic saving not realised, retention only. (3) LOW double-backward wrong (rel 0.87 vs reference); outside stated first-order contract, untested.

## GLU epilogue wiring (2026-12-13, wt-v3, uncommitted)

Site: `SwiGLU.forward` (`block.py:83-100`, was the materialising `:88`). Block stores
separate gate/up `nn.Linear` modules (rank=0 arm; no packed `[2*d_ffn]` tensor), so
the wire is `fused.glu_gate_up(x, gate.weight, up.weight, counters)` straight into
`down(...)` — no `cat`/repack per forward. MoE shared/expert FFNs are `SwiGLU`
instances (`moe.py:69-71`) and wire through the same site. No flag or mode switch:
dense weights always take the epilogue (single path; `DORMOUSE_TRAIN_FUSED=off`
still materialises inside `glu_gate_up`, counted on `fused_eager`).

Gate (structural only, per-forward Python checks, no tensor host read):
`act == "swiglu"` AND `type(gate) is nn.Linear` AND `type(up) is nn.Linear` AND
`gate.bias is None` AND `up.bias is None`. Exact-type excludes the class-swapped
`NativeTernaryLinear`/`NativeInt4Linear` arms (fp4/ternary dw keeps its readers)
and `FactorLinear`/`NativeFactorLinear` (rank>0 has no single dense weight);
`act != "swiglu"` (`situ`) is excluded because `glu_gate_up` implements silu only.
Every excluded arm keeps the previous chain (`gate(x)`, `up(x)`, `fused.glu`,
`down`). `type(...) is` also tracks the QAT class swaps applied after construction
in `Block.__init__`, so no cached flag can go stale.

Parity (CPU, threads<=2): wired `SwiGLU` vs the pre-wiring formula (two
`F.linear`, silu product, down) in fp32 — forward maxdiff 0.0 at (16,24) and
(64,256); grad maxdiff gx <=2.9e-11, g_gate <=2.3e-10, g_up <=4.7e-10, g_down 0.0.
Full-model logits by saved-logits subprocess (`PYTHONPATH` archive-first from
`git archive HEAD` 669b1f2 vs `wt-v3/src`, seed 42, SMALL 2L/d64/vocab512, inputs
generator seed 7; `block.__file__` printed per build): maxdiff 0.0 at d_ffn=256 and
again at d_ffn=1536 (two epilogue tiles). State-dict keys unchanged, asserted
(`gate.weight`, `up.weight`, `down.weight`; strict load roundtrip).

Tests: 5 wiring tests appended to `tests/test_glu_epilogue.py` (dense fwd+grads
with counters, state-dict keys, factorised arm, situ arm, ternary+int4 arms).
Path proof by counters: dense counts `fused_glu_packed_fwd/bwd == rows*d_ffn` with
`fused_eager == 0`; every excluded arm counts `fused_eager == rows*d_ffn` and no
packed counter. Suites (threads<=2): `test_glu_epilogue.py` 18 passed (incl. the
cuda-marked test), `test_model.py` 35 passed (53 combined in one run),
`test_moe_split.py`+`test_moe_dispatch.py` 12 passed. Ruff check+format and mypy
clean on touched files; sync grep on `block.py` (`.item/.cpu/.tolist/sync`): none.

Bench: RUN pinned free GPU. Poll before bench: GPU1 30 MiB used (<=2 GiB free bar),
`CUDA_VISIBLE_DEVICES=1`, RTX 5060 Ti, fwd-only fp32 `[8192,768] -> [8192,3072]`,
median of 50 CUDA-event runs after 10 warmup: `glu_gate_up` 8.207 ms vs unfused
two-GEMM+silu reference 7.614 ms; GPU fwd maxdiff 0.0. No speed win claimed: the
tiled torch Function has no Triton kernel yet, so the fwd-only packed path is
~8% slower; the wiring gain is retention (operands only saved, per variant (b))
plus counter attribution. Unchanged and out of scope: `MemoryFFN`/`HybridFFN` glu
path, `glu_packed` (no packed layout exists in block), the known double-backward
LOW, and `--graph` CUDA capture (counters=None there; custom-Function capture
NOT_RUN here). Labels: CPU parity PASS; GPU parity PASS; GPU bench measured.

## RE-DEBUGGER A (parity/gate/bench) - GLU wiring, wt-v3
Verdict: PASS A-glu-wiring (suites, parity, gate exclusions, bench honesty; no issues).
Suites rerun (`taskset -c 0,1`, OMP/MKL threads=2): `tests/test_glu_epilogue.py` 18 passed, `tests/test_model.py` 35 passed — matches wiring section lines 243-244 (53 combined claimed; rerun separate).
Gate re-read at `block.py:89-96`: `act=="swiglu"` AND `type(gate) is nn.Linear` AND `type(up) is nn.Linear` AND both biases `None` -> `fused.glu_gate_up(x, gate.weight, up.weight, counters)` into `down` (`block.py:100`); else old chain `gate(x)`/`fused.glu`/`down` (`block.py:97-99`). No `.item/.cpu/.tolist/sync` in `block.py`.
Own probe (CPU fp32, threads=2, unwired oracle `down(silu(x@gate.T)*(x@up.T))`): (16,24) fwd 0.0 gx/ggate 5.7e-14 gup 3.6e-12; (32,37) fwd 0.0 grads <=5.8e-11; (64,256) fwd 0.0 grads <=4.7e-10, gdown 0.0 all shapes; dense counters packed fwd/bwd == rows*d_ffn, eager 0.
Exclusions probe (all: packed absent, eager == rows*d_ffn, output == old chain maxdiff 0.0): factorised `FactorLinear` rank=4, `situ`, `quant.native_ternarize` -> `NativeTernaryLinear`, `lowbit.native_int4ize` -> `NativeInt4Linear` (swapped=3 each), and biased-`Linear` gate arm (my probe; no shipped bias test, gate at `block.py:93-94` still excludes it) — INFO coverage gap only.
Bench audit (lines 248-254): states fwd-only fp32 `[8192,768]->[8192,3072]`, median-50 packed 8.207 ms vs ref 7.614 ms (7.8% slower, section "~8% slower" accurate), "No speed win claimed"; `tok/s` grep in wiring section (210-257) = 0 hits. No edits to wt-v3 beyond this append; parallel dirty `train/steering.py` unrelated.
