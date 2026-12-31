# Phase 1 zero-sync — Debugger A (semantics), read-only audit

Tree: train @f9c22f5 dirty + core dirty. Scope: Phase 1 hunks only
(step.py, graph.py, eightbit prepare/kit, trainer journal/counters hunks,
core journal additive API, named tests). Clip-reporting fields
(`param_clip_top8/groups/frac`, `snapshot_window`) are another agent's work,
audited only where they intersect Phase 1 lines (F1). Spec:
`research/ENGINE-PRO.md` §351-434 (Phase1-implementation).

## Verdict: ISSUES (semantics angle)

Zero-sync claim holds for the default production paths. Two semantics
findings need a fix or a documented decision (F1, F2). No GPU re-verification
(cards busy; implementer's GPU claims labelled unverified below).

## 1. Sync census — zero-sync claim

Production graph path (`GraphStep.step`, graph.py:473-557): **0 blocking
`float()`/`.item()`/`.cpu()`/synchronize**. Remaining per-replay ops are
async/device only: `host_x.copy_(x)` host memcpy (graph.py:482-483),
`x.copy_(host_x, non_blocking=True)` inside the replay (graph.py:302-303),
`set_lr` scalar `fill_` (graph.py:454), device-device `copy_` in body
(graph.py:334,348-349). `float(self.loss)`/`_last_loss` deleted (verified
absent). Eager default path (`train_step`, unmasked): 0 host reads of
device scalars — finite mask stacks on device (step.py:174-181), return
tensors detached on device (step.py:205-206).

Boundary read verified: `boundary_values` (graph.py:456-471) is the single
stacked read — `torch.stack([loss.double(), norm.double(),
_nan_steps.double()]).tolist()` (graph.py:465-467) — one D2H, contents
loss+norm+NaN-delta (cumulative minus `_nan_reported`). Single call site:
trainer.py:715, inside `is_boundary` (trainer.py:706,730). Eager boundary
is likewise one stacked read (trainer.py:721-724).

Remaining sync sites (all classified):

| Site | Class | Note |
|---|---|---|
| step.py:117 `float(masses.sum())`, :142 per-micro `float(masses[micro])`, :204 `int(mask.sum())` | per-step, SFT-mask only | pre-existing, unchanged; acknowledged debt ENGINE-PRO §434. Trainer passes mask only for SFT/replay bins. |
| step.py:165,168 `bool(tensor)` / truthiness per parameter | per-step, bench arm only | `sync_checks=True` only; trainer never passes it (trainer.py:641-650). Test counts it (test_step_syncs). |
| graph.py:386 `torch.cuda.synchronize` | setup only | capture warmup (`_capture`). |
| graph.py:103 `.cpu().clone()` (`_to_host`) | setup/boundary snapshots | capture-time state snapshot/restore (graph.py:355-360,415-423). |
| eightbit.py:643 `torch.cuda.synchronize()` | per-step, offloaded arm only | `_step_offloaded` when `offload_states=True` (incompatible with triton/graph, eightbit.py:317-318); not the graph arm. **Other agent's feature**, listed for census completeness. |
| eightbit.py:247-249 `_to_host` `copy_`/`to("cpu")` | checkpoint/restore boundary | load path (eightbit.py:408). |
| eightbit.py `float(group["lr"])` etc. (480,531,622,764) | not a sync | host config floats, no tensor read. |
| trainer.py:734 `float(model.keystore.last_gate_grad)` | per-step when keystore enabled | PRE-EXISTING (HEAD trainer:663, moved only). Conditional: 1 blocking read/step for keystore configs, 0 for default config. Intersects journal writer, not a Phase 1 regression. |

## 2. Semantics changes

### (a) Eager NaN guard → device scrub: VERIFIED, with F1 exception

Code: mask decided before scrub (step.py:180-181), then `nan_to_num_` +
`mul_(finite_mask)` per grad (step.py:187-189), optimizer always steps
(step.py:195). Finite steps bitwise unchanged by trace: `nan_to_num_` is
identity on finite values, mask is exactly 1.0, `*1.0` is exact (incl.
-0.0/subnormal), so grads entering clip/step are identical to HEAD.
Pinned by `test_a_non_finite_loss_is_scrubbed_on_device_without_poisoning`
(tests/test_step.py:1-53): bad step → `bad_steps==1`, params finite and
decay-only (`p *= 1-lr*wd`), follow-up finite step runs. Sync-arm
agreement pinned by test_step_syncs second test.

Consequences vs HEAD (all consistent with "steps on zero grads", but only
the first is called out in ENGINE-PRO §364-368):

- **F4 (LOW, info):** bad steps now also count `optim_steps`, `clip`,
  `fwd`/`bwd`, `eightbit_steps`, `param_clip` (step.py:190-204 run
  unconditionally; HEAD early-returned before them). Physically correct
  under new semantics (the step runs); undocumented. `grad_norm` on a bad
  step is now 0.0 (HEAD: NaN); `loss` still NaN. Journal at a bad-step
  boundary writes `loss: NaN` (json `NaN` token) — same class as HEAD.

**F1 (MEDIUM): param_clip rescue path lost in eager, undocumented.**
HEAD order was cap-then-guard (HEAD step.py, comment "it zeroes what it
cannot cap, so the guard below sees a usable step"). Seeded `PerParamClip`
does rescue an inf grad: probe (CPU, threads=2) seeded reference then inf
grad → after clip finite, absmax 0.0 (gradclip.py:261 `mul_(factor).
nan_to_num_(0.0)`). New order decides mask on uncapped grads (step.py:
174-181) and caps after scrub (step.py:190-193): an inf-grad step becomes
`bad_steps==1` (probe: hook-injected inf grad → `bad_steps=1`, all params
decay-only) and the whole step is zeroed instead of updating the healthy
parameters. Graph path always had mask-before-cap, so eager now matches
graph — but ENGINE-PRO states only the loss-NaN case, no test pins the
inf-grad+param_clip case, and step.py module docstring still contracts
"per-parameter cap goes first" (step.py:5,11-14) which is now false for
eager. Fix options: decide mask after `param_clip()` (restores rescue,
finite steps still identical), or document + test the graph-aligned
choice and fix the docstring. Intersects the clip agent's gradclip work;
the ordering line is in Phase 1's step.py hunk.

**F2 (MEDIUM-LOW): `bad_steps` field semantics differ by producer.**
Contract at step.py:40-44 says bad_steps is "1 when loss **or any
gradient** was non-finite" (eager: step.py:181, loss-or-grad — matches
HEAD eager nan_guard). Graph producer returns loss-only bad
(graph.py:291,333-334,556 — matches HEAD graph nan_guard). Trainer is
safe today because it reads each path's own channel (trainer.py:715
graph delta vs 719-729 eager sum), but the shared `StepResult.bad_steps`
field has producer-dependent meaning; any consumer summing graph
`bad_steps` to report `nan_guard` will undercount grad-bad steps vs
eager. Graph result tensors also alias static buffers overwritten by the
next replay (documented graph.py:549-551; eager tensors are fresh).
Recommend: document producer-dependence on the field or align graph `_bad`
to loss-or-grad.

### (b) Journal loss/norm only at boundaries: VERIFIED in code

`boundary_loss/boundary_norm` stay `None` off-boundary (trainer.py:
711-712); step record writes `round(...)` or `None` (trainer.py:757-758)
→ JSON null. Selfcost `task_loss`/`objective` same rule (trainer.py:
746-753). `step_s`/`tok_s` remain per-step launch intervals (stated,
ENGINE-PRO §392-394).

**F5 (LOW, coverage):** no test pins null-at-non-boundary or deferred
MissingReport. test_graph works around it with `eval_every=1`
(tests/test_graph.py:504-510 diff). Writer code verified by read; a
trainer test with default `eval_every` asserting null step loss would
pin it.

### (c) counters.check deferred: VERIFIED

Single site trainer.py:731, inside `if is_boundary:` (trainer.py:706:
`done % eval_every == 0 or done == total`), after nan_guard delta counted
(717/728). HEAD called it every step (HEAD trainer.py:643). Deferred
semantics as stated: mid-interval missing counter surfaces at next
boundary; signalled stop before any boundary returns at trainer.py:
538-555 without check (accepted per R3, ENGINE-PRO §395-399). Enables
paired with same-step counts (trainer.py:577-581,670-676) do not
false-positive at boundary by inspection.

### (d) Kill loses ≤50 unflushed records: VERIFIED

Core cadence: `_since_flush` increments per record, flush at
`>= flush_every` (journal.py:91-95) → max unflushed after a flush is 49
records (claim ≤50 correct, conservative). All flush points: cadence
(journal.py:94), stop-save (trainer.py:539, before `save`), checkpoint
save (trainer.py:1021, before `save`), `close()` in `finally`
(trainer.py:1107-1108 → journal.py:121-129 flush+close). Records are
counted across kinds, so ≤50 records ≈ ≤50 steps. Note the `stop` record
itself (trainer.py:554) is written after the pre-save flush and reaches
disk via `close()` on return (or cadence) — a kill-9 during stop-save
loses only that record. Python buffer drains at 8 KiB independently,
which only lowers loss. `records` list still grows unbounded in RAM
(pre-existing, acknowledged ENGINE-PRO §432-434).

## 3. Eightbit device coefficients: VERIFIED

`_scalars` allocates `_coeff/_seed/_k64` once, early-returns when group
count unchanged (eightbit.py:726-736; CPU probe: buffer ptr stable across
`prepare` calls). `prepare(k)` (eightbit.py:739-770): `_k64.fill_(float(k))`
once per call — `k` is a host Python int (state step count), int→float
conversion, **no tensor read, not per parameter**; per-group (not
per-param) device `copy_` of device-computed `(1-beta**_k64)` expressions
(eightbit.py:767-768) and scalar `fill_` for keep-factor/seed (769-770).
No H2D copy, no blocking wait; old pinned `_host_coeff` staging deleted
(HEAD diff). CPU values match host fp32 rounding (probe k∈{1,2,7,50}:
coeffs equal fp32(host formula)). Called per eager step from
`_step_fused` (eightbit.py:862); in body-only graph mode that eager step
runs after each replay (graph.py:485-487), so coefficients stay fresh.
CUDA fp64 pow ulp caveat stated by implementer — not re-verified (no GPU).

## 4. Core journal additive API: VERIFIED

Legacy path unchanged when `begin` unused: validation/record construction
identical (journal.py:80-90), else-branch is the old open/write/close
per record (journal.py:96-98). New fields are `repr=False, compare=False`
(journal.py:66-68); `close()` then write falls back to legacy (tested).
`begin()` is idempotent-while-open (a second call's `flush_every` is
ignored — trainer calls once, trainer.py:335; INFO only). `api.txt`
diff is signature-line only: 1 line, `journal.Journal(...)` gains the
three private fields (verified in diff). The `KINDS` +`preflight`/
`code_identity` journal.py hunks vs HEAD are the pre-existing dirty core
changes declared untouched in ENGINE-PRO §420-421 (widenings,
out of Phase 1 scope); test_journal +1 buffered-lifetime test present.

## 5. Tests rerun (CPU, threads≤2, OMP_NUM_THREADS=2)

- core `tests/test_journal.py`: **9 passed** (incl. new buffered test).
- train `tests/test_step_syncs.py` + `tests/test_step.py`: **4 passed**
  (sync growth, sync-arm agreement, rewritten NaN scrub test, masked
  accumulation).
- Implementer's full claimed CPU set (test_step, test_step_syncs,
  test_trainer, test_reproducibility, test_replay, test_adana,
  test_selfcost, test_freeze, test_packing): **76 collected, 75 passed,
  1 failed** — the failure is `test_no_leak_through_the_fused_kda_kernel_
  on_cuda` (tests/test_packing.py:107) dying on the FLA→transformers
  import chain in this venv, which the implementer explicitly excluded.
  Delta vs claimed 74 explained: **+1 test added since by parallel work**
  (test_trainer clip-window test in the dirty tree) → 75 non-FLA passes
  today. No Phase 1-related failures, 0 skipped in this run.
- GPU claims (test_graph + eightbit arms, 28 passed / 2 pre-existing
  fails per ENGINE-PRO §409-413): **NOT re-verified** (cards busy,
  out of scope for this audit).

## Findings summary

- F1 MEDIUM — eager param_clip-before-guard rescue lost (step.py:174-193
  vs HEAD order; gradclip.py:261). Probe-reproduced. Undocumented beyond
  the loss-NaN statement; docstring contract stale.
- F2 MEDIUM-LOW — `bad_steps` producer-dependent semantics (step.py:
  40-44 contract vs graph.py:333-334,556). Safe in trainer today.
- F3 LOW — conditional per-step syncs outside default config (trainer.py:
  734 keystore, pre-existing; SFT mask floats step.py:117,142,204).
- F4 LOW — bad-step counter accounting + grad_norm 0-vs-NaN (step.py:
  190-204). Consistent with new semantics, undocumented.
- F5 LOW — no test pins null loss off-boundary / deferred check.
