# SWAP FULLSUITE gate — integrated v3 HEAD snapshot

- Snapshot: `git -C /home/sehaxe/dormouse2/wt-v3 archive HEAD` (669b1f24d13e68425dc5fcd87998dedfd6d79619) -> `/tmp/v3-suite-snap-2026-12-13` (23M). Working tree wt-v3 had local edits; snapshot isolates HEAD.
- Env: venv `/home/sehaxe/dormouse2/wt-v3/.venv` (python3.15); `PYTHONPATH=/tmp/v3-suite-snap-2026-12-13/src:/home/sehaxe/dormouse2/core/src:/home/sehaxe/dormouse2/dormouse-kernels/src` (verified `dormouse_train.__file__` = snapshot); threads=4 (`OMP/MKL/OPENBLAS_NUM_THREADS=4`); load1 at start 10.55 (<60, proceeded); `pytest -p no:cacheprovider -q --tb=line -ra tests/`; NO-COVERAGE (coverage gate separate).
- Result (290.19s, exit 1): collected 1716 = 1380 passed + 311 failed + 25 skipped + 0 errors.
- Full output: `/home/sehaxe/dormouse2/train/runs/swap-fullsuite.log`
- Lint: `ruff check .` PASS (All checks passed); `ruff format --check .` PASS (636 files already formatted).
- Mypy: `mypy src` FAIL, 6 errors in 4 files (112 checked): model/gqa.py:127 no-untyped-def; model/kda.py:47,54 no-any-return; model/kda.py:202 no-untyped-call; train/trainer.py:210 unused-ignore; cli.py:173 unused-ignore.

## Classification of 311 failures (conservative)

- CUDA-illegal-memory-access (env/cascade bucket; root of first occurrence UNCLASSIFIED): 296. First: `tests/test_graph.py::test_a_graph_step_reports_gradient_checkpointing_and_the_loop` — `RuntimeError: Triton Error [CUDA]: an illegal memory access was encountered`; subsequent CUDA tests cascade with `torch.AcceleratorError: CUDA error: an illegal memory access was encountered` (295 torch + 1 Triton first-E).
- Absent data bins (env, snapshot lacks untracked data): 6, all `tests/test_config_budget.py::test_a_shipped_config_points_at_data_that_exists[...]` — `names data that is not on this machine` (data-agentic, data-agentic-clean, data-agentic-special x3 params, data-chat .bin).
- Absent import (env): 1, `tests/test_gpu_cpu_parity.py::test_the_default_checkpoint_scores_the_same_on_gpu_and_cpu` — `ModuleNotFoundError: No module named 'fla'` / LoudError `flash-linear-attention is not installed`.
- REAL-UNCLASSIFIED: 8 (below).

## REAL-UNCLASSIFIED (8)

- `tests/test_adana.py::test_accumulation_matches_one_large_batch` — `TypeError: iteration over a 0-d tensor` (torch/_tensor.py:1217)
- `tests/test_code_identity.py::test_a_run_writes_code_identity_as_the_second_record` — `AssertionError: assert ''` (test_code_identity.py:89)
- `tests/test_fp4_pair_pack.py::test_a_ragged_window_matches_the_aligned_reference` — `AssertionError: {'quantise_fp4': 1, 'calls': 1, 'flops': 127401984, 'fp4': 1, ...}` (test_fp4_pair_pack.py:222)
- `tests/test_graph.py::test_a_captured_replay_rebuilds_the_four_bit_pack_for_each_batch` — `AssertionError: assert 0 > 0` (test_graph.py:190)
- `tests/test_invariants.py::test_no_hand_written_parameter_count` — `AssertionError: unsourced parameter counts: ... research/REPO-STRUCTURE.md:100: 1,021,212`
- `tests/test_loops.py::test_the_scan_still_runs_the_tail` — `assert False` (test_loops.py:416)
- `tests/test_lsh_ffn.py::test_the_finite_check_holds_no_growing_cache_when_the_grad_set_moves` — `AttributeError: module 'dormouse_train.train.step' has no attribute '_grads_finite'` (test_lsh_ffn.py:85)
- `tests/test_security_fixlist.py::test_np_load_sites_pin_allow_pickle_false` — `AssertionError: src/dormouse_train/train/steering.py` (test_security_fixlist.py:193)

## Failed grouped by file, top 20 (count, first failed nodeid, first-line error)

- 28 `tests/test_quant.py::test_forward_equals_the_manual_ternary_read` — CUDA illegal memory access
- 23 `tests/test_model.py::test_forward_returns_logits_for_every_position` — CUDA illegal memory access
- 21 `tests/test_trainer.py::test_two_steps_write_journal_checkpoint_and_bpb` — CUDA illegal memory access
- 18 `tests/test_v3_m4_stack.py::test_tiny_forward_finite[dense]` — CUDA illegal memory access
- 16 `tests/test_loops.py::test_a_wide_open_gate_is_a_second_explicit_pass` — CUDA illegal memory access (1 of the 16 is REAL above)
- 15 `tests/test_kda.py::test_a_collapsed_decay_is_clamped_to_the_floor` — CUDA illegal memory access
- 11 `tests/test_pass_signals.py::test_each_arm_is_bit_identical_to_the_control_at_step_zero[embed]` — CUDA illegal memory access
- 10 `tests/test_production_defaults.py::test_the_built_model_has_ternary_weights_and_the_pure_norm` — CUDA illegal memory access
- 10 `tests/test_reference_kernels.py::test_ternary_matmul_matches_the_dense_fp64_product` — CUDA illegal memory access
- 9 `tests/test_packing.py::test_a_document_cannot_change_the_next_document` — CUDA illegal memory access
- 8 `tests/test_wave1b_m1.py::test_all_zero_mask_is_refused` — CUDA illegal memory access
- 7 `tests/test_packed.py::test_ternary_gemv_equals_dense_read` — CUDA illegal memory access
- 7 `tests/test_steering.py::test_the_hook_moves_the_output_and_counts_every_forward` — CUDA illegal memory access
- 7 `tests/test_v3_m5_quant.py::test_ste_and_deferred_scale_grads_vs_fp64_dense` — CUDA illegal memory access
- 7 `tests/test_wave1b_m9.py::test_swap_without_checkpoint_change_needs_explicit_invalidate` — CUDA illegal memory access
- 6 `tests/test_config_budget.py::test_a_shipped_config_points_at_data_that_exists[sft_agent.toml]` — absent data bins (all 6)
- 6 `tests/test_keystore.py::test_read_selects_the_marked_cell` — CUDA illegal memory access
- 6 `tests/test_mtp.py::test_shared_head_scores_every_shift_on_the_same_logits` — CUDA illegal memory access
- 6 `tests/test_security_fixlist.py::test_payload_shapes_round_trip_weights_only_true[shape0]` — CUDA illegal memory access (1 of the 6 is REAL above)
- 6 `tests/test_slots.py::test_empty_slots_are_the_model_without_slots` — CUDA illegal memory access

56 files with failures total. NO commit made.

## Cascade isolation (2026-12-13, subagent rerun)

- Snapshot `/tmp/v3-suite-snap-2026-12-13` existed, HEAD verified `669b1f24d13e68425dc5fcd87998dedfd6d79619` (no re-export needed). GPU: other procs 41+736MiB = 774MiB < 2GiB, proceeded `CUDA_VISIBLE_DEVICES=0`, env as above.
- Confounder found during isolation: `/tmp` tmpfs 32G at 100% (816K free, `/tmp/opencode` 25G). First solo attempt failed at checkpoint save, NOT CUDA: `RuntimeError: basic_ios::clear: iostream error` then `unexpected pos 684992 vs 684880` (torch zipfile) via `src/dormouse_train/train/checkpoint.py:236` <- `trainer.py:965`, test_graph.py:507. Reruns set `TMPDIR=/home/sehaxe/.tmp-v3-solo` (disk-backed); code/env otherwise unchanged.
- Solo `test_a_graph_step_reports_gradient_checkpointing_and_the_loop`: FAIL. No Triton illegal access; capture+2 replays+checkpoint completed. Verbatim: `tests/test_graph.py:511: assert all(math.isfinite(float(r["loss"])) ...` -> `TypeError: float() argument must be a string or a real number, not 'NoneType'`. Root: `_tiny_config` sets `eval_every=99` (tests/test_graph.py:428); steps=2, so step 0 is off-boundary (`done % eval_every == 0 or done == total`, src/dormouse_train/train/trainer.py:696) and carries null loss by design (trainer.py:700,754). Test asserts both steps finite — deterministic mismatch, unrelated to CUDA graph.
- Cascade poisoner (preceding FAILED #10 in suite order): `test_a_captured_replay_rebuilds_the_four_bit_pack_for_each_batch` (tests/test_graph.py:163; HYBRID + `weight_qat=ternary_native` :177, `lowbit_mm.set_mode("fp4")` :175, `GraphStep` capture :180). Solo fresh: FAIL `assert 0 > 0` at test_graph.py:190 (`lowbit_per_replay` = {}), no illegal access reported in-process, also under `CUDA_LAUNCH_BLOCKING=1`.
- Pair in one process (#10 then #11) reproduces the suite exactly: `RuntimeError: Triton Error [CUDA]: an illegal memory access was encountered` (triton/compiler/compiler.py:483) on #11, exit shows sticky `Returning 700 (CUDA_ERROR_ILLEGAL_ADDRESS) from cuStreamIsCapturing`. So #10 launches an async illegal access at capture time (fp4 pack path records nothing per replay) that surfaces at the next CUDA test and sticks for the process life.
- Branch 2 (per-file fresh reruns of test_quant/test_model/test_trainer/test_v3_m4_stack/test_loops/test_kda) NOT RUN: solo failed, branch 3 applies per instructions.
- True failure total estimate: 311 = 15 non-CUDA-bucket failures (8 REAL incl. poisoner #10, 6 absent-data, 1 fla) + #11 loss-None (real, hidden inside the 296 CUDA bucket) + 295 sticky-cascade bucket failures of unknown isolated outcome. Bounded estimate [16, 311]; the 295 are one poison event's blast radius, not 295 independent defects. NO commit made.
