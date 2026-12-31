# V4 Baseline - wt-v3 (branch `v3` @ `ed9e76d`)

Measured 2026-12-19 on the dirty worktree as-is: 40 porcelain entries = 23 modified + 17 untracked, incl. 8 modified src files (`config.py`, `config_validate.py`, `model/{block,lowbit_mm,model,quant}.py`, `preflight.py`, `train/resume.py`), 11 modified tools, `pyproject.toml`; untracked `openspec/`, `research/refute-artifacts/`, `tests/test_ffn_wide_swiglu.py`, `v3/`. No CUDA used (`CUDA_VISIBLE_DEVICES=""`).

## 1. Size

`cd wt-v3 && find src/dormouse_train -name '*.py' | sort | xargs wc -l` -> **83 files, 16,983 lines total (confirmed)**.

| subpackage | files | lines |
|---|---:|---:|
| model | 30 | 7,147 |
| train | 18 | 4,352 |
| optim | 6 | 1,290 |
| data | 9 | 1,079 |
| conveyor | 4 | 949 |
| eval | 4 | 277 |
| serve | 0 | 0 (no serve/ pkg; `tools/serve_openai.py` = 137 lines) |
| top-level cli/config/preflight | 6 | 1,422 |
| posttrain | 3 | 257 |
| tools (in-package) | 3 | 210 |

Tests: 124 files, 23,644 lines (`find tests -name '*.py' | xargs wc -l`). Tools dir: 153 files, 29,151 py lines, 1,209,719 bytes. Sandbox dir: 63 files, 10,961 py lines, 466,434 bytes.

## 2. Dead code / duplication / complexity

- `ruff check .` -> All checks passed (0 findings). `ruff format --check .` -> 1 file would be reformatted (`tests/test_eightbit_resume_cast.py:157`), 693 already formatted (694 total).
- `.venv/bin/mypy src` -> Success, 0 issues in 83 source files.
- `vulture src --min-confidence 60` (vulture 2.16 in /tmp venv) -> 74 findings: 4 @100% (redundant if: `model/fp4_bwd.py:39`, `model/lowbit_mm.py:149`; unused vars: `optim/muon.py:108 total_steps`, `train/trainer.py:81 flush_every`), 70 @60% (40 unused methods, 16 attrs, 8 funcs, 5 vars, 1 property). Unused funcs include `actstore.fp8_error`, `actstore.fp4_error`, `ce_fused.linear_ce`, `quant.set_threshold_mode`, `checkpoint.current_text`, `checkpoint.plan_shards`.
- `radon cc -s -j src` -> 762 blocks, avg 4.23, max 97; ranks A=609 B=97 C=45 D=3 E=2 F=6. F: `train/trainer.py:302 _run_loop` 97, `config_validate.py:55 validate` 61, `train/checkpoint.py:208 plan_shards` 61, `preflight.py:163 preflight` 51, `conveyor/core.py:241 run_conveyor` 43, `data/manifest.py:112 check_manifest` 41. E: `train/step.py:63 train_step` 39, `conveyor/manifest.py:229 validate_manifest` 38.
- Duplicate defs: 51 names / 198 defs (mostly `__init__` x43, `forward` x25, `backward` x8); identical AST bodies: 0. Cross-module name dupes: `load_config`, `validate_run`, `merge_journals`, `tree_sha256`, `eval_batch`, `_git`, `prepare`.
- Duplicate 8-line windows across files: 16 total; pairs: fp4_bwd<->lowbit_mm 5, eval/bpb<->eval/sft 3, train/graph<->train/step 3, lowbit<->quant 2, model<->model_loss 2, kda<->projections 1.
- `git grep -n -E "TODO|FIXME|XXX"`: 0 in `src`, 0 in `tests`; 3 text lines in `tools/agentic/tasks.py` (862/864/867) + 4 binary PNG matches.

## 3. Tests baseline

- Collect: `CUDA_VISIBLE_DEVICES="" .venv/bin/python -m pytest tests -q -m "not gpu" -x --co` -> **1365/1395 collected, 30 deselected in 1.28s**.
- Full CPU: `CUDA_VISIBLE_DEVICES="" timeout 600 .venv/bin/python -m pytest tests -q -m "not gpu"` -> **57 failed, 1271 passed, 37 skipped, 30 deselected, 2 warnings in 169.85s** (exit 1).
- Top failing files: `test_config_budget.py` 18, `test_production_defaults.py` 9, `test_freeze.py` 8, `test_wave1b_m8.py` 5, `test_wave1b_m1.py` 3, `test_declared_params.py` 3, `test_moe_split.py` 2, `test_cli_eval.py` 2, then 7 files x1 (`test_checkpoint`, `test_cli_doctor`, `test_delta`, `test_eightbit`, `test_invariants`, `test_lowbit_scale_floor`, `test_v3_m4_stack`).
- Failure causes: 35 `ValueError: data.train does not exist: /mnt/e434.../...`; 11 data-path assertions on missing `/mnt/...` or local `data-*`; 5 `test_wave1b_m8` optional-handler tests; rest regex/assert mismatches (`body_only`, `int4 block arm`).
- Test funcs: 1,033 `test_*` in 124 files. Largest: `test_config.py` 40, `test_serve_openai.py` 37, `test_quant.py` 33, `test_kda.py` 31, `test_checkpoint.py` 29, `test_model.py` 23, `test_sharded_checkpoint.py` 22, `test_sft.py` 21, `test_dist_t1.py` 20.
- Modules with zero mention in `tests/`: `src/dormouse_train/eval/sft.py` (44 lines), `src/dormouse_train/model/model_loss.py` (123 lines). Only 64/83 src modules are directly imported by tests.

## 4. External tool sweep: proofline `lint-triton`

Command per kernel: `cd wt-v3 && PYTHONPATH=/tmp/opencode/proofline:src CUDA_VISIBLE_DEVICES="" .venv/bin/python -c "from proofline.cli import main; import sys; sys.argv=['proofline','lint-triton','<module>:<kernel>']; main()"`.
18 `@triton.jit` kernels found; **18/18 exit 0**. All report `RTX5090-measured (bf16) grid=128 (1 waves, fill=75.3%)`; verdict tail is `SMEM/AI-vs-ridge/floor (binding)`.
Totals: 21 HIGH (13 Z3-INT32-OFFSET, 7 Z3-LOOP-NONTERM, 1 TRITON-NAN-NEGINF), 1 MEDIUM (TRITON-ATOMIC), 14 LOW TRITON-MASK calls in 7 kernels; 3 kernels clean.

| kernel | verdict tail | findings |
|---|---|---|
| `model/actstore.py:_store_fp4_kernel` | SMEM 0.2/100, AI 0.5/63.0, floor 0.93 us launch | HIGH INT32-OFFSET |
| `model/actstore.py:_load_fp4_kernel` | 0.2/100, 0.4/63.0, 0.93 launch | HIGH INT32-OFFSET; LOW MASK(1) |
| `model/ce_fused.py:_ce_fwd_kernel` | 0.2/100, 17.0/63.0, 0.93 launch | HIGH LOOP-NONTERM, INT32-OFFSET, NAN-NEGINF |
| `model/ce_fused.py:_ce_bwd_kernel` | 0.2/100, 3.2/63.0, 0.93 launch | HIGH LOOP-NONTERM, INT32-OFFSET; LOW MASK(3) |
| `model/ce_fused.py:_linear_ce_fwd_kernel` | 48.0/100, 10.7/129.8, 8.34 memory | HIGH INT32-OFFSET |
| `model/ce_fused.py:_linear_ce_du_kernel` | 48.0/100, 23.3/129.8, 30.59 memory | HIGH INT32-OFFSET, LOOP-NONTERM |
| `model/ce_fused.py:_linear_ce_dw_kernel` | 48.0/100, 23.3/129.8, 30.59 memory | HIGH INT32-OFFSET, LOOP-NONTERM |
| `model/fp4_bwd.py:_ceiling` | 0.2/100, 0.2/63.0, 0.93 launch | none |
| `model/fp4_bwd.py:_codes` | 0.2/100, 0.2/63.0, 0.93 launch | none |
| `model/fp4_bwd.py:_quant_rows_kernel` | 0.2/100, 0.4/63.0, 0.93 launch | HIGH INT32-OFFSET; LOW MASK(1) |
| `model/fp4_bwd.py:_pack_t_kernel` | 0.2/100, 0.9/63.0, 0.93 launch | MEDIUM TRITON-ATOMIC; LOW MASK(1) |
| `model/fp4_bwd.py:_quant_pair_kernel` | 0.2/100, 0.5/63.0, 0.93 launch | none |
| `model/fp4_bwd.py:_step_shift_kernel` | 0.2/100, 5.5/63.0, 0.93 launch | HIGH LOOP-NONTERM |
| `model/lowbit_mm.py:_quant_fp4_kernel` | 0.2/100, 0.5/63.0, 0.93 launch | HIGH INT32-OFFSET |
| `model/lowbit_mm.py:_fill_scale_kernel` | 0.2/100, 0.2/63.0, 0.93 launch | HIGH INT32-OFFSET; LOW MASK(1) |
| `model/packed.py:_ternary_gemv_kernel` | 0.2/100, 2.5/63.0, 0.93 launch | HIGH INT32-OFFSET, LOOP-NONTERM; LOW MASK(1) |
| `model/packed.py:_int4_gemv_kernel` | 0.2/100, 2.4/63.0, 0.93 launch | HIGH INT32-OFFSET, LOOP-NONTERM |
| `optim/eightbit_triton.py:_update` | 0.2/100, 0.6/63.0, 0.93 launch | HIGH INT32-OFFSET; LOW MASK(6) |

## 5. Top 10 files to shrink or delete

1. `src/dormouse_train/train/trainer.py` 856 - radon F97 `_run_loop`, C26 `Trainer`, unused `flush_every`; split loop phases.
2. `src/dormouse_train/train/checkpoint.py` 802 - F61 `plan_shards`, C16 `save`; vulture flags `current_text`/`plan_shards`.
3. `src/dormouse_train/optim/eightbit.py` 749 - largest optim file; vulture unused `_flat`, only 1 triton kernel (separate 130-line file).
4. `src/dormouse_train/model/model.py` 696 - D27 `_hidden`; 2 dup windows with `model_loss.py` (123 lines, untested).
5. `src/dormouse_train/model/decode.py` 639 - largest model file after model.py; unused property `bytes_used` (246).
6. `src/dormouse_train/model/lowbit_mm.py` 559 - 5 duplicate windows with `fp4_bwd.py`; redundant if at :149; dirty.
7. `src/dormouse_train/train/graph.py` 530 - 3 dup windows with `step.py`; C19 `__init__`/`_capture`; unused attrs `scales_per_replay`, `_pinned`.
8. `src/dormouse_train/config_validate.py` 437 - F61 monolithic `validate`; dirty.
9. `src/dormouse_train/conveyor/core.py` 436 - F43 `run_conveyor`; duplicate names `validate_run`/`merge_journals` with `conveyor/manifest.py` (374).
10. `src/dormouse_train/model/fp4_bwd.py` 387 - 5 duplicate windows with `lowbit_mm.py`; 6 triton jit entries (2 trivial helpers).

Also over-size: `tools/` 29,151 lines (1.7x src) and `sandbox/` 10,961 lines - candidate archive/deletion; `model/ce_fused.py` 397 (5 triton kernels) and `preflight.py` 350 (F51) next on the list.
