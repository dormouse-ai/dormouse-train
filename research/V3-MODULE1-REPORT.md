# V3 Module 1 report: step + graph + eightbit coeffs (zero-sync)

Worktree: brief named `/home/sehaxe/dormouse2/wt/v3` (does not exist); actual
worktree is `/home/sehaxe/dormouse2/wt-v3`, branch `v3` @
`2baf6a34aef781f5f96a0cd83dd689ca733a1425`, untracked `openspec/` + `v3/`
untouched. All work done there; nothing created at `wt/v3`. Oracle: train
tree committed `f9c22f5` via `git show` / harness `git archive` (dirty tree
read only for Phase-1 dirty semantics, per function below). No commit made.

## Files rewritten (wt-v3/src, raw LOC old f9c22f5 -> new; harness code LOC)

| file | raw old->new | code LOC old->new | sync census old->new | verdict |
|---|---|---|---|---|
| train/step.py | 188 -> 206 | 148 -> 172 (+16.2%) | 7 -> 2 | NEW-BETTER |
| train/graph.py | 513 -> 457 | 409 -> 400 (-2.2%) | 8 -> 5 | NEW-BETTER |
| optim/eightbit.py (coeff path only) | 652 -> 683 (wt-v3 base 674) | 533 -> 564 (+5.8%) | 13 -> 13 | EQUAL |

Semantics: StepResult loss/grad_norm are 0-d device tensors, bad_steps a
0-d int64 tensor; GraphStep.boundary_values() is the single stacked
loss+norm+NaN-delta host read (eval boundaries only); eager finite mask and
scrub are device arithmetic (nan_to_num_ then mask multiply, mask decided
before scrub); eightbit _scalars allocates _coeff/_seed/_k64 once on the
param device, prepare(k) does one _k64.fill_(k) plus device-computed
coefficients (no pinned staging, no per-step H2D).

Near-identical forced functions (declared): step._grads_finite (per-param
flag stack), train_step micro-batch loop (order is the contract; fresh
_scrub helper + F1 order below), graph._to_host/_restore_in_place (in-place
snapshot semantics), graph._refuse messages (error strings are API),
graph._capture warmup/restore sequence and set_lr/_rate (capture protocol),
eightbit prepare formulas (algebra forced; CPU bitwise vs host formula).
eightbit.py beyond the coeff path is retained wt-v3 base, not rewritten:
M1 scope is the coeff path.

## F1/F2/F5 decisions (Debugger A addendum, research/PHASE1-DEBUGGER-A.md)

- F1 Option A (preserve rescue): order in BOTH arms is backward -> seeded
  param_clip -> finite mask -> scrub -> clip_grad_norm_ -> step. A seeded
  cap maps inf to 0 per-parameter (gradclip loop `mul_(factor).nan_to_num_`),
  so an inf-grad step steps with healthy params updated; an unseeded first
  step only measures, so its inf is bad. Rationale: rescue is per-parameter
  and seeded, loss-NaN still zeroes the step via the loss mask term.
  Tests: test_seeded_param_clip_rescues_an_inf_gradient_and_steps,
  test_unseeded_param_clip_does_not_rescue_a_first_step_inf (CPU tiny).
  This differs from dirty Phase1 (mask-before-cap) deliberately.
- F2 unified producer: bad iff loss non-finite OR any post-cap gradient
  non-finite, in both arms (graph changed from HEAD/dirty loss-only; cost
  is the grad finite fold the graph already computed). StepResult.bad_steps
  exposes it per step; M7/trainer sums eager bad_steps on device at the
  boundary, and for graph reads boundary_values() delta before next replay
  (graph result tensors alias static buffers; eager tensors are fresh).
  Tests: test_grad_only_bad_step_counts_in_eager_bad_steps +
  test_cap_before_mask_order_pinned_in_both_arms (graph CPU-impossible:
  GraphStep refuses non-CUDA by design, as at HEAD).
- F5: journal null-off-boundary is trainer-owned (M7). M1 pins its side:
  test_step_result_contract_is_device_tensors_for_one_boundary_read and
  test_graph_boundary_values_is_the_single_stacked_read.

## Tests (CPU, OMP/MKL threads=2, CUDA hidden)

`tests/test_module1_zero_sync.py` (new, 9 tests: grep census with named
allowlist, F1 x2, F2 eager + source order, F5 x2, eightbit bitwise coeffs
k={1,2,7,50}, allocate-once + zero pinned-source copy_ via dispatch
counting, triple-anchor trajectory) + adapted test_step (2),
test_step_syncs (2), test_eightbit (1), test_eightbit_arms CPU subset:
**17 passed, 2 skipped** (CUDA-only triton/graph arms, CUDA hidden).
Ruff check + format clean on all 7 touched files. Finite-step behaviour:
existing masked-accumulation test vs independent full backward passes;
scrub is identity on finite post-cap grads.

## Compare harness (tools/compare_engines.py, old=f9c22f5 frozen archive)

Run: `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python3 tools/compare_engines.py
--old-ref f9c22f5 --new-root /home/sehaxe/dormouse2/wt-v3 --out
/tmp/opencode/v3m1-compare/out2` -> SWAP NOT-READY (20/39 required pass;
remaining failures are tests_green NOT_RUN x10, quant/lowbit + journal
pre-existing, checkpoint roundtrip, bench x4). Headline pair rows:
step sync 7->2 NEW-BETTER, graph 8->5 NEW-BETTER, eightbit 13->13 EQUAL,
sync_total_paired 39->32 PASS, dtype fp32 122->121 / bf16 39->38 PASS.
Untouched pairs unchanged: trainer sync 3->3 EQUAL (code LOC 808->804 is
the pre-existing f9c22f5..2baf6a3 delta), gradclip/kda/checkpoint EQUAL
0.0%, config EQUAL sync. Bench rows: NOT_RUN / NOT_RUN (see blockers).

## Triple anchor (eightbit coeff/update)

- vs-old (f9c22f5): coeff values CPU-bitwise identical to HEAD host
  formula for k={1,2,7,50} (test_prepare_coefficients_match_the_formula_bitwise_on_cpu).
- vs torch.optim.AdamW (fp32): healthy-magnitude grads, n=4096, RMS rel
  err k=1: 0.0, k=2: 1.2e-5, k=7: 7.9e-5, k=50: 5.8e-4 (gate <=1e-3 RMS
  PASS); max-elem rel-to-RMS at k=50: 2.4e-3. On zero-mean random grads
  RMS rel err at k=50 is 8.4e-3 with single-element spikes: a near-zero
  grad element quantizes v to code 0 while m keeps a code, spiking that
  update (measured element: v_deq=0.0 vs true 1.2e-5). Pre-existing arm
  behaviour, unchanged by the coeff path (update math untouched).
- vs paper (Loshchilov & Hutter, numpy float64 re-derivation in test):
  paper-vs-torch RMS <=1.2e-6 at all k (formula fidelity); eightbit-vs-paper
  same RMS numbers as vs torch (gate PASS on healthy grads).
- bitsandbytes anchor VISITED (raw main: optim/optimizer.py
  Optimizer2State): blockwise absmax quantization, blocksize 256, uint8
  state1/state2 with dynamic qmaps (signed m, unsigned v), per-block
  absmax1/absmax2; ours is signed int8 both moments, blocksize 2048,
  scale=absmax/127 -- same definition family, different block/sign choice.
- CUDAGraph guarantees relied on (docs.pytorch.org 2.15 notes/cuda,
  CUDA Graphs): (1) replay runs same kernels/args at same addresses, fill
  static input before replay and read static output after -- boundary_values
  reads static loss/norm/_nan_steps, valid only until next replay;
  (2) sync ops (.item()) and dynamic control flow are prohibited in
  capture -- hence device mask/scrub arithmetic in the body, no host branch;
  (3) capture allocations live in a graph-private pool until graph/tensors
  die -- static buffers allocated pre-capture in _build persist.

## C++-where-faster verdict (M1 scope only)

Reference C++ paths exist: bitsandbytes `bitsandbytes/functional.py`
optimizer_update_8bit_blockwise -> native `csrc/kernels.cu`/`csrc/ops.cu`
(+ `csrc/cpu_ops.cpp`); torch `torch/include/ATen/native/cuda/fused_adamw_impl.cuh`
(wheel-verified). Both implement the per-parameter UPDATE kernel, not
coefficients. Verdict: Python/Triton stays -- coeff path is 3 device
scalars per group (no kernel to move) and our update is already the
Triton-fused arm; no measured C++-faster evidence on decode-class shapes
in M1 scope (bench NOT_RUN below).

## Deviations and blockers

- Deviations from dirty Phase1: F1 Option A above; F2 graph bad definition
  unified; StepResult.bad_steps has a zero default (3-field construction
  compat); dirty-only hunks NOT ported: graph lowbit_backward dx refusal,
  eightbit offload_states + fused-bucket launch rewrite (other agents'
  work, not Phase1 zero-sync).
- BLOCKER (FAIL per brief item 4): wt-v3 trainer imports fine
  (`from dormouse_train.train.trainer import Trainer` OK) but crashes at
  runtime on the first step journal write: `round(result.loss, 6)` at
  trainer.py:668-669 raises `TypeError: type Tensor doesn't define
  __round__ method` (probed; trainer left untouched per scope). M7 owns
  the trainer boundary-read port.
- Bench verbatim: NOT_RUN. GPU1 was free (30 MiB used, GPU0 15390 MiB at
  final check) but paired same-config bench is impossible: wt-v3 has no
  phase1_bench/new runner and its Trainer hits the round(tensor) crash
  above; harness bench rows therefore stay NOT_RUN both sides. No bench
  job was started, nothing killed.
