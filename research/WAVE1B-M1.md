# WAVE1B M1 deep audit — branch v3-m1-step @81b3dbf (READ-ONLY)

Method: `git show v3-m1-step:<path>` snapshots to /tmp/opencode/wave1b-m1/ (wt-v3 working
files never read), `git grep` on the ref for callers/context. No tests run: load1 was
34.0 at start, 35.5-44.6 during audit (>35 threshold). No worktree edits. Disk 73G free.

Scope: the M1 commit touches 3 source files (step.py 215 lines, graph.py 459, eightbit.py
707 on the ref) + 4 test files (366+589+110+100). Context files spot-read on the ref:
model_loss.py, loss.py, trainer.py (953), wiring.py (186), config_validate.py (1048),
hbit.py (136), muon.py betas. Total snapshot lines read/grepped: 3086 + context greps.

Sync census on the ref (grep `float(|.item(|synchronize|.tolist(|.cpu(|bool(|int(`):
- step.py: `float(masses.sum())` :122 (masked only), `bool(torch.isfinite(loss_sum))`
  :176 (sync_checks bench arm only), `int(x.numel())` :199 (host metadata), `int(total_mass)`
  :207 (reuses :122 read). No `.item(`, no `.tolist(`.
- graph.py: `torch.cuda.synchronize` :301 (capture setup), `.tolist()` :368
  (boundary_values, by design), `.cpu().clone()` :67 (capture snapshot helper).
  No `float(`, no `.item(`.
- eightbit.py: 13 `float(` sites incl. `.float()` :401 — all host-config scalars
  (`group["lr"/"eps"/"weight_decay"]`, row fields) plus `int(state["step"])` sites
  :389,439,440,620 and `int(group["block_size"])`. No `.item(`, no synchronize.
  Zero tensor reads hold only while lr is a Python float and step is a Python int
  (see F8/F9).

## Findings

### F1 MEDIUM — graph replay never counts hbit_act; hbit arm not refused
train/graph.py:374-431 `_report_replay` counts fwd/bwd/clip/graph_replay/keystore/
ckpt/loop/nan_check/ste/param_clip/eightbit/code_builds/fp4/lowbit/fused — but not
`hbit_act`. Eager counts it every step (train/step.py:161 `hbit.take_rotations()`).
wiring.py:67-71 enables `hbit_act` whenever `config.model.hbit_bits` is set, so a
graph+hbit run has the counter enabled and permanently at zero (the
flag-on/counter-grew invariant fails silently), and the `hbit._rotations` global
(model/hbit.py:30,113) is never drained on the graph path — stale increments leak
into the next eager step in the same process. `_refuse` (graph.py:88-127) does not
refuse `hbit_bits>0` either. Fix direction: refuse hbit in `_refuse`, or measure
rotations at capture like `ste_per_replay` and count per replay. No test covers
graph+hbit (test_graph.py has zero hbit hits).

### F2 MEDIUM (pre-existing, in M1 file) — bnb arm silently uses different betas
optim/eightbit.py:656 `_bnb` builds `bnb.AdamW8bit(..., betas=BETAS)` where
`BETAS=(0.9,0.95)` (optim/muon.py:62); the builtin arm at eightbit.py:705 builds
with `betas=ADAMW_BETAS=(0.9,0.999)` (muon.py:65). Same config, different beta2
depending on whether the bitsandbytes wheel loads on CUDA — the recipe changes
with wheel availability, contrary to build_8bit's own docstring (eightbit.py:661-666,
"a different beta2 ... would make the comparison measure the recipe"). Identical
in parent 81b3dbf^ (:623 vs :672) — not an M1 regression, but it lives in an M1 file
and the doc's "eightbit EQUAL" row does not mention it. AdamW8Bit's own default
(eightbit.py:230) is also BETAS, so direct construction differs from build_8bit too.

### F3 LOW — clip=NaN passes every guard and poisons grads after the scrub
train/step.py:97 `if clip <= 0.0` and train/graph.py:170 same — NaN compares false
both ways, as does config_validate.py:380 `train.grad_clip <= 0`. A YAML
`grad_clip: .nan` reaches `clip_grad_norm_` (step.py:197, graph.py:270) AFTER the
finite scrub (step.py:196, graph.py:267-269), so NaN clip_coef multiplies scrubbed
grads by NaN and the optimizer steps on them — violating step.py:28-29 ("What must
never happen is a non-finite value reaching a parameter or a moment").
`clip=inf` is intended (step.py:100); only NaN is the hole. One-line fix at the
shared guard: `if not clip > 0.0 and clip != inf` i.e. refuse `math.isnan(clip)`.

### F4 LOW — one all-zero micro-batch (total>0) kills the masked run mid-accumulation
train/step.py:154-156 gives an empty micro `share_t = 0/total = 0`, then calls
model.loss with an all-False mask, which raises LoudError "the assistant mask
selects no targets" (model/loss.py:129-133 `float(supervised) <= 0.0`) — after
earlier micros already ran backward. The run dies instead of the empty micro
contributing zero. Inherited from parent (parent step.py:131 same path), not an M1
regression. Note loss.py:129 is also a per-micro host read (`float(weights.sum())`)
on the masked path — outside the M1 files, so the doc's "masked host reads 3->1"
(step.py scope only) does not cover the whole masked step. No test for per-micro
zero mask.

### F5 LOW (known in commit msg) — masked mass is fp32; sft_tokens inexact >2^24
train/step.py:119 masses in fp32, :122 `float(masses.sum())`, :207
`counters.count("sft_tokens", int(total_mass))`. The comment at :117-118 claims
"exact: token counts fit fp32 integers" — false above 16,777,216 supervised tokens
in one step. Parent used `int(mask.sum())` (int64, exact). Also only `== 0.0` is
validated (:123): a NaN/fractional/negative mask (impossible via SFTBin bool masks,
possible via direct API) yields NaN shares; with counters on, `int(nan)` at :207
raises ValueError. Committed message already records the <2^24 caveat as LOW.

### F6 LOW — GraphStep.step() validates nothing about x/y
train/graph.py:447-448 `host_x.copy_(x)` / `host_y.copy_(y)` with no shape/dtype/
device check (eager step validates ndim at step.py:107-111). copy_ silently
broadcasts a broadcastable wrong shape (e.g. [1,seq] into [batch,seq]) and casts
dtypes; only non-broadcastable shapes raise. Trainer always passes correct shapes
(trainer.py:587), so production-safe today; API-level silent-wrong-batch risk. No test.

### F7 LOW — set_lr reaches only param_group 0's tensor
train/graph.py:149-164,344-355: only `param_groups[0]["lr"]` is kept/filled; the
device-mismatch rebind (:163-164) overwrites every group's lr with group 0's. A
multi-group optimizer with distinct tensor lrs would replay all groups at group 0's
schedule, others frozen at capture value. Unreachable via trainer —
`_graph_optimizer` (trainer.py:59-67) builds a single group sharing one tensor lr.
Direct-API contract edge only.

### F8 LOW — body_only + tensor lr reintroduces a per-step sync; wrong-optimizer refusal is late
train/graph.py:150-152 body_only skips the tensor-lr refusal, but the eager
post-replay step reads `float(group["lr"])` (optim/eightbit.py:373,424,557) — on a
CUDA tensor lr that is a synchronising host read per parameter group per step,
inside the path sold as zero-sync. Also `body_only` with a non-AdamW8Bit optimizer
is only caught by `assert` at graph.py:305 inside _capture, AFTER warmup steps
already ran (AssertionError, not LoudError, and warmup side effects not yet undone
at that point). Trainer builds float lr for adamw8bit (trainer.py:443), so
unreachable in production. Refuse/assert at __init__ instead.

### F9 LOW/INFO — int(state["step"]) syncs if a checkpoint stored step as a tensor
optim/eightbit.py:439,620 `int(state["step"])`, :388 `state["step"] += 1`. Builtin
state keeps step as Python int, so zero reads normally. A state_dict originating
from torch AdamW (capturable tensors, cf. trainer.py:56) loaded into AdamW8Bit
would make these per-parameter synchronising reads every step. `load_state_dict`
(:295-303) also mutates row_* fields before `super().load_state_dict` can fail —
half-loaded on error. Foreign-checkpoint only.

### F10 INFO — _fp4_store frozen at capture (checked, probably harmless)
train/graph.py:247 reads `model.fp4_store_used` inside `_body` (warmup/capture
only; replay never re-executes _body). The flag is set in the `mode=="fp4"` branch
(model/model.py:812-815), which is checkpoint-mode (config-static), so the frozen
value is almost certainly correct for every replay. Listed for completeness; no
action unless fp4 mode becomes data-dependent.

### Checked OK (no finding)
- eightbit counter gating: wiring.py:154-162 enables `eightbit_steps` only when
  engine=="AdamW8Bit"; bnb arm is journaled via optimizer_engine instead. The
  classic enabled-but-never-grows hole does not exist here.
- _step_fused mixed-step fallback (eightbit.py:612-623): params without grad keep
  old step; next joint step has |steps|>1 and falls back to _step_batched with
  per-parameter bias correction. Correct by inspection; untested (see T4).
- _quantise_into/quantize NaN/inf inputs: unreachable under train_step/graph
  contracts (grads scrubbed before step); direct-API only.
- stochastic_round_bf16_ (eightbit.py:67-85) and batched twin (:484-493): pick
  probability low/65536 correct; fp32-max input would round to inf — weights are
  O(1), unreachable in practice.
- _capture fresh-optimizer else-branch (graph.py:332-336) zeroes tensor state
  (incl. capturable step tensors); mixed case (some params with pre-existing
  state, some fresh) would keep warmup moments for the fresh ones — resumed runs
  load full state, so unreachable via trainer. INFO at most.
- sync_checks (step.py:173-184) is production-dead by design (bench arm; no src
  caller passes True — verified by grep) and intentionally kept. Not a leftover.
- No dead float-fallback branches in step/graph: remaining `float(` sites are the
  classified masked/boundary ones above. eightbit `float()` casts on config
  scalars are no-ops on Python floats, not fallbacks.

## V3-M1-OPTIMIZER.md claims vs code (spot 5)

1. Edit 1 (masked shares device-divided by one host total; LoudError on all-zero;
   sft_tokens reuses read): VERIFIED. step.py:119-127,154,207. Parent had per-micro
   `float(masses[micro])` (81b3dbf^ step.py:131) and `int(mask.sum())` (:186), and
   all-zero gave ZeroDivisionError on `float/total_mass` — doc accurate. Caveat F5.
2. Edit 2 (_grads_finite inlined): VERIFIED. No `_grads_finite` symbol on ref; stack
   expression at step.py:188-192. LOC 172->178 not verifiable (pre-edit tree was
   uncommitted wt-v3); raw ref count 215 incl. docstring.
3. Edit 3 (graph sync 5->1, "remaining = synchronize in _capture setup only"):
   PARTIAL. `float(` count in graph.py is now 0 and synchronize is exactly 1
   (:301) — verified. But the boundary `.tolist()` read (:368) also remains; it is
   the documented single boundary read (and the census test pins exactly one), so
   the sentence understates by one benign site.
4. Edit 4 (eightbit prepare fp64 scratch out=, sync 13->13 "0 tensor reads"):
   VERIFIED with caveats. Scratch buffers eightbit.py:517-520, out= chain
   :555-568, device fill :555. `float(` census = 13 incl. `.float()` :401 —
   matches. "0 tensor reads" holds for float-lr/int-step storage; F8/F9 are the
   storage-shape exceptions. Bitwise-coeff claim is pinned by
   test_module1_zero_sync.py:250 on CPU.
5. After-rows (harness 39->27, tests 17p/2s, prepare -30% CPU): NOT RE-VERIFIED.
   Census test exists (test_module1:68 test_production_step_source_has_no_blocking_
   host_reads) and pins the named sites; bench/microbench/test counts were not
   re-run here (load >35). Doc itself marks bench NOT_RUN. No contradiction found
   by inspection; treat numbers as unverified. Doc's own correction note (:15-18)
   already retracts the "9 tests" prose and scopes the dtype row to the harness
   registry subset — consistent with this audit.

## Test gaps (critical paths without a test)

- T1 train/step.py:123-127 all-zero-mask LoudError (new in M1): no test on the ref
  (grep 'all-zero mask'/'no supervised tokens' in tests/ = 0 hits). The masked-mean
  happy path is covered (tests/test_step.py:57).
- T2 graph+hbit_bits counter path (F1): no test; test_graph.py mentions hbit 0 times.
- T3 GraphStep.step() wrong-shape/broadcast input (F6): no test.
- T4 eightbit _step_fused mixed-step fallback to _step_batched
  (eightbit.py:621-623): no test references _step_fused on the ref (triton/CUDA-only
  path; CPU suite cannot reach it — needs a CUDA test or a stubbed-launch test).
- T5 prepare() param-group-count change realloc (eightbit.py:512-513): covered only
  for stable count (test_module1:282 test_prepare_allocates_once_and...).
- T6 boundary_values() functional delta accumulation across multiple replays
  without an intermediate boundary call (graph.py:369-372): the only test is
  source-text (test_module1:220); no functional/CUDA test calls boundary_values
  (grep on ref: all hits are the definition, docstrings, and that one source test).
- T7 clip=NaN refusal (F3): no test anywhere on the guard chain.
- T8 per-micro zero mask LoudError (F4): no test.

## Verdict

No HIGH/CRITICAL. Two MEDIUMs: F1 (graph+hbit counter contract, M1-introduced
surface: _report_replay enumerates counters and omits hbit_act while _refuse
doesn't refuse the arm) and F2 (bnb beta2 silently differs from builtin arm,
pre-existing). Rest LOW/INFO, mostly unreachable via the trainer wiring.
Optimizer-pass claims (step/graph/eightbit sync reductions) are accurate at the
source level with the tolist-wording nit in claim 3; perf numbers unverified
(load-gated, bench admitted NOT_RUN in the doc).

Coverage: 3 M1 source files read in full (1381 lines), 4 test files (1165 lines),
parent diff for step masked path, git-grep sweeps on the ref for sync sites,
callers (sync_checks/GraphStep/body_only/prepare/boundary_values), wiring enables,
config validation, betas constants, hbit/fp4 flags. Files grepped on ref beyond
snapshots: trainer.py, wiring.py, config_validate.py, model_loss.py, loss.py,
hbit.py, muon.py, model.py (targeted). Probes: none executed (load1 34->44 > 35
threshold for the single allowed tiny test; zero tests run, none claimed).

## wave1b fix (integrated wt-v3, CPU-only, no commit)

Files: `src/dormouse_train/train/step.py`, `train/graph.py`,
`optim/eightbit.py`, new `tests/test_wave1b_m1.py` (11 tests).

- F1 COUNT (not refuse): rotations are a Python counter like STE, so
  `_capture` drains warmup rotations and measures
  `rotations_per_replay = hbit.take_rotations()` after the captured body;
  `_report_replay` credits `hbit_act` with that constant. Replay runs no
  Python forward, so the global stays drained (no leak into eager).
  `_refuse` unchanged for hbit. Tests: `_refuse` accepts `hbit_bits=4`,
  drain primitive, `_report_replay`==7 via a fake GraphStep.
- F2: `_bnb` now passes `betas=ADAMW_BETAS` (0.9, 0.999) from muon.py, the
  same constant `build_8bit` passes the builtin arm; config exposes no
  betas (verified). Test: fake `bitsandbytes.optim` in sys.modules captures
  kwargs; builder groups on the archive config all carry ADAMW_BETAS.
  Skipped with reason: `AdamW8Bit` direct-construction default stays
  `BETAS=(0.9,0.95)` — `test_module1_zero_sync` pins that legacy default
  in its bitwise coeff formula, and that test file is outside the fix
  allowlist; the production builder (both arms) is unified.
- F3: `math.isnan(clip)` LoudError at step.py and graph.py clip guards
  (graph guard moved first in `__init__`); `clip=0` message unchanged,
  `clip=inf` still means none (tested).
- F4: per-micro masses read once off the just-synchronised stream at the
  existing total-read site (masked path only; unmasked adds no read);
  an empty micro is refused before any backward with its index. Stronger
  than the in-loop placement: no partial accumulation. Per-micro
  supervised counting stays boundary-only (`sft_tokens` counts the total
  once; loss.py already reads `float(supervised)` per micro) — documented
  in a code comment at the guard.
- F6: `GraphStep.step` refuses x/y shapes != (batch, seq_len) before
  `set_lr`/`copy_`. Test: broadcastable [1,16] refused, host buffers untouched.
- F7: implemented (safe, ~9 lines): every param group's tensor lr is
  validated/rebound per-group (no longer clobbered with group 0's) and
  `set_lr` fills all group tensors; trainer shares one tensor, so its
  trajectory is unchanged. Test: two distinct tensors both take the rate.
- F8: load-time LoudError for body_only + tensor lr, and for body_only +
  non-AdamW8Bit (was a post-warmup assert in `_capture`; trainer's
  body_only+bnb arm already died there, so no working path changes).
- F5/F9: not in the mandatory set; untouched.

Gates (CPU, threads<=2, app venv + PYTHONPATH to wt-v3/src):
`test_wave1b_m1 + test_step + test_graph + test_step_syncs + test_eightbit
+ test_module1_zero_sync` = 37 passed, 10 skipped (baseline subsets
26 passed, 10 skipped; +11 new). Ruff check/format and mypy clean on the
4 touched files.

Sync census after: step.py `float(masses`==1, no `.item(`/`.tolist(`,
+1 tiny `[accum]` masses `.cpu()` copy on the masked path only, off the
already-synchronised total read (no new sync point); graph.py float==0,
synchronize==1 (capture), tolist==1 (boundary), cpu==1 (snapshot helper);
eightbit.py float(==13 unchanged. No new per-step host reads on the
unmasked/CUDA paths; all new refusals are load-time or boundary-time.

## RE-DEBUGGER B (scope/census) M1 Wave1b fixes
Verdict: PASS B-m1fix (wording nit in census line only; no scope, signature, BETAS, F5/F9 violation). No tests run (loadavg 27.28; prefer-none per brief).
Scope vs `2d9a17f` recount: committed-in-range scoped diff empty; worktree step.py `train/step.py:128` +21/-0, graph.py +68/-21, eightbit.py +2/-3 = 91/24, plus untracked-new `tests/test_wave1b_m1.py` 252 lines/11 `test_` defs (absent at base, excluded from `git diff`).
Census own grep, regex `float\(` substring incl. `.float(`: step `float(masses`==1 at `train/step.py:128` unchanged, but raw `float(`==3 occ/3 lines (128 exec, 140 comment, 143 exec `float(value)` for new F4 loop) vs base 1 — literal claim true, total-count reading false; `.item(`==0/`.tolist(`==0 pre/post, no added item/tolist lines, new `.cpu()`==1 at `train/step.py:143` as disclosed.
Graph after: `float(`==0, `synchronize`==1 at `train/graph.py:328` (capture), `.tolist(`==1 at `train/graph.py:404` in `boundary_values` boundary, `.cpu()`==1 at `train/graph.py:68` snapshot helper (all unchanged vs base). Eightbit `float(`==13 occ/13 lines unchanged vs base (12 bare `float(` + 1 `.float(` at `optim/eightbit.py:401`).
Skipped items: `AdamW8Bit` direct default unchanged — `betas: tuple[float,float]=BETAS` at `optim/eightbit.py:230`, `BETAS=(0.9,0.95)` at `optim/muon.py:42` identical to base (diff only `_bnb` arm -> `ADAMW_BETAS` at `optim/eightbit.py:656`); F5 executable sites unchanged (`masses` fp32 `train/step.py:125`, `int(total_mass)` `train/step.py:228`; only a comment mentions `sft_tokens`); F9 no +/- lines for `int(state["step"])`/`load_state_dict` (`optim/eightbit.py:295,389,439,620`).
Signatures: ordered def/class lists identical base vs worktree (step 3, graph 13, eightbit 32; no added/removed def/class lines in scoped diff), so no subcommand/API signature change in scope.
Other dirty (parallel, excl. scoped 4; status 45 M + 12 ?? entries): 42 other modified tracked incl. cli.py, config_validate.py, conveyor/{core,manifest}.py, data/{bin,sft}.py, model/{actstore,decode,loops,model,quant}.py, optim/{adana,flip,muon}.py, tools/{pass_sweep,serve_openai}.py, train/{checkpoint,gradclip,steering,trainer}.py, tests/{test_fp4_pair_pack,test_trainer,test_v3_m4_stack}.py, tools/{agentic/tasks,bench,chat_eval,chat_probes,coded_facts_measure,convert_tsct,decode_ab,decode_bench,decode_regress,depth_reason,depth_reason_eval,eval_ckpt,eval_sources,evolve,eyes,fact_store_experiment,migrate_checkpoint,readbill,written_weights2}.py; untracked-other: openspec/, v3/, train/dist.py, tests/test_{cli_lazy_dispatch,decode,dist_t1,security_fixlist,wave1b_m6,wave1b_m8,wave1b_m9,wave1b_m10}.py (53 files under untracked entries).

## RE-DEBUGGER A (semantics) — M1 Wave1b fix recheck, integrated wt-v3 vs 2d9a17f
- Counts (cwd=wt-v3, PYTHONPATH=wt-v3/src:core/src, threads<=2): test_wave1b_m1 11p; subsets test_step 2p + test_graph 11p/10s + test_step_syncs 2p + test_eightbit 1p + test_module1_zero_sync 10p = 26p/10s; combined 37p/10s = claim. Envs: venv-core-only gives 35p/2f/10s (stale site-packages dormouse_core lacks code_identity, test_graph trainer tests, not M1); cwd=dormouse2 root gives 10p/1f on relative config path tests/test_wave1b_m1.py:196 (LOW test-cwd fragility).
- F1 PASS (trace + eager analogue, CUDA capture not executed): graph.py:330 drains warmup, :350 rotations_per_replay=hbit.take_rotations() after captured body, :454-455 credits hbit_act per replay; eager step.py:182 drains/counts per step. Own probe tiny hbit model: eager hbit_act=2/step, one fwd+bwd rotations=2, drain-after=0; named test_report_replay_counts_rotations_per_replay/test_rotation_counter_drains/test_graph_does_not_refuse_the_hbit_arm PASS. Graph==eager equality is trace-only (same STE capture-measure pattern), not CUDA-proven.
- F2 PASS (production builder): own /tmp probe with sys.modules fake bitsandbytes.optim calling _bnb captured betas is ADAMW_BETAS (identity+value (0.9,0.999)); builtin build_8bit groups both == and is ADAMW_BETAS. Lines eightbit.py:656 (_bnb), :704 (builtin), muon.py:43. Residual LOW (disclosed in fix): direct AdamW8Bit default eightbit.py:230 still BETAS=(0.9,0.95).
- F3 PASS: step.py:98 / graph.py:149 math.isnan(clip) LoudError precedes clip<=0 and scrub/clip; own probe eager+graph NaN -> LoudError, named test confirms clip=inf still steps.
- F4 PASS: step.py:128 total read, :143-148 per-micro masses.cpu() emptiness with micro index before any backward (:150+); own probe micro-batch 1 empty-mask LoudError, params untouched=True.
- F6 PASS (shape): graph.py:484-492 shape refusal before set_lr/copy_ (:493-495); own probe [1,16] into [2,16] LoudError with host sums 0. INFO residual: dtype/device still unchecked (copy_ casts), only shape was claimed.
- F7 PASS: graph.py:179-191 validates/rebinds each group's own tensor (never group 0's), :207 lr_tensors, :390-391 set_lr fills all; own probe two distinct tensors both take 0.003, named test_set_lr_fills_every_group_tensor PASS.
- F8 ISSUE LOW: graph.py:160-164 body_only tensor-lr refusal checks only group 0; own probe AdamW8Bit groups [float, Tensor] slips past it (stopped only by CPU-device refusal graph.py:195, would capture then sync in eager step on CUDA). Production paths PASS (single-group trainer / build_8bit float lr; named tensor-lr and non-AdamW8Bit tests + own probes LoudError correctly). Fix: refuse if any group lr is a Tensor.
- Verdict: ISSUES A-m1fix (LOW only; no production-path failure, all claimed counts verified).

## F8 microfix (integrated wt-v3, body_only any-group tensor lr)

- Change: `src/dormouse_train/train/graph.py` body_only tensor-lr refusal now iterates all `optimizer.param_groups` (was group 0 only); same LoudError message and hint verbatim, still ordered before the non-AdamW8Bit refusal (comment at the site). Non-body_only path untouched (F7 per-group tensor validation/rebind).
- Tests: +2 in `tests/test_wave1b_m1.py` (13 passed, was 11): AdamW8Bit body_only [float, Tensor] and [Tensor, float] refuse with the float-lr message; all-float AdamW8Bit body_only passes both refusals (stops at the CPU CUDA check); non-body_only [Tensor, Tensor] passes lr validation (stops at the CUDA check) and [float, Tensor] is still refused by the F7 per-group tensor rule — behavior unchanged (the brief shorthand "still allowed" does not match the code; the test pins the actual unchanged behavior).
- Gates (app venv, CPU torch, `PYTHONPATH=wt-v3/src:core/src`, threads<=2): combined `test_wave1b_m1 + test_step + test_graph + test_step_syncs + test_eightbit + test_module1_zero_sync` = 39 passed, 10 skipped (subsets alone 26p/10s unchanged; `test_graph` 11p/10s; delta is only the 2 new tests in `test_wave1b_m1.py`). Ruff check+format clean on `graph.py` and the test file. Mypy on `graph.py`: 0 errors in graph.py (4 pre-existing errors in imported `model/gqa.py`/`model/kda.py`, identical with the fix stashed).
- Sync census: `graph.py` `float(` == 0 (whole-file grep); the refusal reads only Python objects (`isinstance` on lr objects), no new host reads or syncs. No commit.
