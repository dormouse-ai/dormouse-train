# PR0 debugger A (semantics) — verdict PASS with findings

Worktree `/home/sehaxe/dormouse2/wt/pr0-replay-gate`, read-only review.
Env: `PYTHONPATH=wt/src:/home/sehaxe/dormouse2/core/src`, main-tree venv python, threads 4.

## Verified correct

- Replay version: `diff` vs train `f9c22f5` byte-identical for `data/replay.py` and
  `train/gate.py`. `4962a6a` had `mask[rows] = 0` (`replay.py:76` there); worktree has
  `mask[rows] = 1` at `src/dormouse_train/data/replay.py:90`. Not the mask=0 bug.
- Decisive probe rerun: `test_replay_text_reaches_the_loss_and_the_gradient`
  (swap replay text -> loss and grads differ) PASS, plus counters/mask tests (3 passed).
- Counter arithmetic correct: `replay_loss_mass = rows * seq_len` (`replay.py:95`) equals
  `mask[rows].sum()` (all-ones rows, mask width = `seq_len` per `data/sft.py:245` and
  `data/bin.py:108`); pinned by `test_the_counters_see_the_replay_mass`.
- Gate: cadence `done % gate_every == 0`, 1-indexed steps (`trainer.py:655-656`).
  Ratio limit 1.02x baseline = hardcoded `GATE_TOLERANCE = 0.02` (`gate.py:29,127`),
  jump 1.5x (`gate.py:32`), table-norm tolerance 1% (`gate.py:35`); trainer passes no
  config override (`trainer.py:304-312`). Fail = journal `gate` event written first
  (`gate.py:132-143`), then `LoudError` (`gate.py:145-165`). Kinds `gate`, `gate_base`,
  `lipschitz` all in core `KINDS` (`core/src/dormouse_core/journal.py:37-39`, resolved
  via the stated PYTHONPATH). Gate writes only `gate`/`gate_base`.
- Validator reproduced by probe: `gate_every>0` + no `base_heldout` -> `LoudError`
  (`config_validate.py:421-426`); negative `gate_every` -> `ValueError` (:419-420).
- Trainer hunk correct: `counters=counters` (`trainer.py:424`) is the same `Counters`
  from `wire(...)` (`trainer.py:344`); `ReplayMix.__init__` accepts it (`replay.py:56`).
  Called once per micro-batch (`trainer.py:504-507`); cuda_graph+sft refused
  (`trainer.py:240-245`), so no graph bypass. No double-count path found.
- Tests: `test_replay + test_base_gate + test_config + test_freeze` = **93 passed,
  0 failed, 0 skipped** (23.72s, exit 0). Matches port claim exactly.

## Findings

- MEDIUM (pre-existing seam, probe-reproduced): replay counters are never `enable()`d.
  Trainer enables only `sft_mask -> sft_tokens` (`trainer.py:426-431`); `sft_tokens`
  counts `mask.sum()` including replay rows (`train/step.py:186`). `counters.check()`
  (`trainer.py:572`, `core/.../counters.py:90-94`) therefore cannot catch silently
  absent replay (`counters=None` is the API default, `replay.py:56`). Probe: check()
  passes with `replay_rows` absent. Mitigant: trainer passes counters and snapshots
  them into the eval journal (`trainer.py:796`). Fix needs care: per-step enable would
  false-trip on quota-zero steps (small batch/fraction).
- MEDIUM (pre-existing seam, trace-proven, UNPROVEN-BY-RUN): resume rebases the gate.
  `restore()` loads checkpoint weights (`train/resume.py:236`) before `gate.start`
  (`trainer.py:280-313`), so baseline = already-fine-tuned model, contradicting the
  comment at `trainer.py:293-294`. Forgetting before resume is invisible to the gate.
- LOW (HEAD wart preserved, probe-reproduced): bound mismatch. Validator refuses
  `replay_fraction >= 1.0` (`config_validate.py:398`, [0,1); probe: 1.0 -> ValueError,
  0.99 loads) while `ReplayMix` allows `(0, 1]` (`replay.py:58`; probe: 1.0 constructs,
  0.0/1.01 refused). Pure replay reachable only via direct API, not config.
- LOW SUSPECTED-UNPROVEN: mass counted at batch load (`replay.py:94-95`) before the
  step; the NaN-skip path (`train/step.py:171-175`) makes the comment "counter moves
  only when the gradient does" (`replay.py:92-93`) inaccurate. Code-traced only.
- LOW: zero guards `gate.py:129-130` (`previous==0` -> change 1.0; `base_norm==0` ->
  norm_change 0.0) disable jump/norm rules on degenerate models only.
- INFO SUSPECTED-UNPROVEN: no trainer-level replay/gate integration test exists
  (grep: only unit/config tests). End-to-end trainer replay is code-traced, not run.

No CRITICAL/HIGH findings. Ported semantics match f9c22f5 as claimed.
