# V3 M7 optimizer audit — trainer/checkpoint/resume (2026-12-13, audit only)

Scope: `wt/v3-m7-trainer` @2baf6a3 + uncommitted M7 diff (trainer/checkpoint
only; resume untouched). No code edited for this audit. CPU probes threads=2,
loadavg 39.7/20 cores (<60 gate). No GPU, no long runs, no commit.

## Baseline rows

| Item | Value | Method |
|---|---|---|
| trainer.py | raw 1048 / code 866 | MINIMAL counter (non-blank, non-comment) |
| checkpoint.py | raw 574 / code 450 | same |
| resume.py | raw 289 / code 221 | same |
| M7-3 total | code 1537 (base was 1468) | whole `train/` code = 4592 vs blueprint budget 1300 |
| ckpt save (tiny proxy) | 2.51 ms median, 23,933 B file (layers=1,d=16) | 5 saves, CPU; fixed cost ≈ 4 fsyncs+lock+rename, scale by state bytes at prod |
| journal write buffered | 17.9 µs/write (1000 step records, `flush_every=50`) | core dirty `Journal.begin`; tail flush 0.002 ms |
| journal write legacy | 44.1 µs/write (200 records) | per-record open/write/close, same core |
| counters.check | 19 µs/call (60 enabled) | 1000 calls, host-dict Counters |

## Sync census (trainer.py, step-adjacent)

Boundary-only claim verified for the default config. Per-step sites that
remain, all conditional or host-only:

- `slot_before/slot_after = counters.snapshot()` (617, 674): only if
  `slot_bits`. Host-dict copy today; 2 D2H/step under future GPU counters (R3).
- `float(model.keystore.last_gate_grad)` (740): per step only if keystore.
  Pre-existing debt (Phase1 debugger F3), 1 blocking read/step for that arm.
- `counters.counts.get` ×3 unconditional (618-620) and cascade deltas
  (779-789, short-circuited by config flags): host dict today, would sync
  under GPU counters. No device read in current core.
- `round(model.last_*)`, `round(model.last_cascade_entropy)` etc. in the
  step record: host floats attributed by the model; any sync is paid inside
  model code (M1/M2), not trainer.
- `float(clip.worst)` (944): eval boundary only.
- Everything else per step is host arithmetic: `time.perf_counter` ×2, lr
  schedule floats, journal `json.dumps`+append.

## Queue (ranked)

### 1. `round(tensor)` crash — fix exists in M7 diff, integration risk

Crash proven tiny-CPU: `round(torch.tensor(1.234567), 6)` →
`TypeError: type Tensor doesn't define __round__ method`.
wt-v3 trainer (M1 tensor `StepResult` dirty-landed there, trainer untouched)
crashes at: 663 `round(result.loss - last_penalty)`, 664
`round(result.loss)`, 668 `round(result.loss, 6)`, 669
`round(result.grad_norm, 6)` — all per step, first hit at 668 in default
config (663/664 only with selfcost).
M7 trainer consumers 751/756/761/762 round `boundary_loss` (float|None):
conversions happen only inside `is_boundary` — graph fallback
`float(result.loss)` (710-711), eager tensor stacked `.tolist()`→floats
(725-727), eager float branch (734-735). Design to keep at integration:
take the M7 trainer, not wt-v3's; once M1's tensor API is the only producer,
delete the float-fallback branches (~10 lines) and keep one boundary
conversion per producer. Add the tensor-result probe as a persistent test.
Residual contract risk (M1): wt-v3 `StepResult.bad_steps` defaults to a CPU
zero tensor; a 3-field construction on a CUDA step would mixed-device-stack
at the trainer boundary. Trainer-side guard when integrating:
`bad_total.to(loss_t.device)` before stacking, or M1 requires explicit
device `bad_steps`.

### 2. LOC: 1537 → 1300 cannot be reached inside M7 files

M7-3 alone (1537) exceeds the whole-`train/` budget (1300); whole package is
4592 code lines. Counting deletions must come from other modules (blueprint
§1.1/§106): step+graph 557 (M1, eager→verify/single compiled path),
selfmod 463, boundary extras gate/freeze/health/stopflag/gpulock/wiring 617
(→sandbox/core), spectral 172 + steering 154 + paramtail(_triton) 363
(M1/kernel owners), code_identity 209 (trim target with checkpoint+resume:
640 for the trio vs current 880). M7-internal safe trims are small:
gemm-share computed twice in trainer (eval + end ≈ 15 lines), flip-stats
formatting ×3 (≈10), float-fallback removal after M1 (≈10). Realistic
M7-only: −35±15 with zero behavior change. The rest is cross-module.

### 3. Journal per-step host work (buffered already)

Remaining per-step cost is `json.dumps` of a ~40-field record plus
`Journal.records.append` (core keeps every record in RAM for the run:
unbounded growth, pre-existing). Probe: 17.9 µs/write buffered vs 44.1 µs
legacy on tiny records; at prod the win is fewer syscalls, not CPU. Against a
~300 ms step this is <0.05% even at 3× wider records. Only real lever if it
ever matters: stop retaining `records` in the trainer-lifetime handle
(core change, not M7). Flush points cost one Python-buffer flush each
(no fsync; checkpoint fsyncs its own file).

### 4. Checkpoint save frequency/atomicity cost

`save()` = `torch.save` + fsync(file) + rename + fsync(dir) + stamp
write/fsync + fsync(dir) + 2 hardlink backups (+ optional copy). Tiny proxy
2.51 ms is fixed-overhead floor; prod cost ≈ state bytes/disk BW + dirty-page
flush on fsync. Journal flush before save is negligible by comparison.
Frequency drivers (config): `ckpt_every`, final step, signalled stop.
Cheaper options, in order: raise `ckpt_every` (loses resume granularity —
config decision, not code), `copy_to` off by default already (env-gated).
No code change recommended; do not drop the pre-save journal flush.

### 5. counters.check placement

19 µs/call at 60 enabled mechanisms (host scan). Boundary placement makes it
irrelevant (<0.01% of an eval interval); even per-step it was 0.006% of a
300 ms step. Keep at boundary for the R3 reason: if Counters become a GPU
tensor, `check()` needs the one snapshot D2H, and boundary-only placement
bounds that to 1 per `eval_every` steps instead of per step.

## Verdict

AUDIT-DONE-QUEUED. Item 1 is the only correctness item and its fix is
already written in the M7 worktree (uncommitted); items 2-5 are costed
non-issues at current scale except the cross-module LOC budget, which no
M7-file edit can satisfy alone.
